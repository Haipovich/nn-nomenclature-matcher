"""Веб-интерфейс MVP на Streamlit для поиска и сравнения номенклатур труб."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from nomenclature_matcher.config import ProjectConfig
from nomenclature_matcher.pipeline.inference import (
    MatcherService,
    df_to_csv_bytes,
    df_to_xlsx_bytes,
)


@st.cache_resource(show_spinner="Загрузка моделей и каталога...")
def _load_service() -> tuple[MatcherService, pd.DataFrame, dict[str, Any]]:
    return MatcherService.from_artifacts(ProjectConfig(), load_backbone=True)


def _build_benchmark_table(report: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, splits in report["models"].items():
        for split_name, label in (("train", "Train"), ("val", "Val"), ("test", "Test")):
            ov = splits[split_name]["overall"]
            rows.append(
                {
                    "Модель": model_name,
                    "Выборка": label,
                    "N": ov["n_queries"],
                    "Top-1 (EM)": round(ov["top1_accuracy"], 3),
                    "Recall@5": round(ov["recall_at_5"], 3),
                    "MRR@5": round(ov["mrr_at_5"], 3),
                    "D×S Top-1": round(ov["top1_size_match"], 3),
                }
            )
    out_df: pd.DataFrame = pd.DataFrame(rows)
    return out_df


def main() -> None:
    st.set_page_config(
        page_title="Поиск номенклатур — MVP",
        page_icon="🔍",
        layout="wide",
    )
    st.title("Поиск номенклатур и сравнение позиций клиента с каталогом поставщика")
    st.caption("MVP по курсу «Математические основы ИНС» · Хисматов Егор (ИПО-3)")

    try:
        service, splits_df, report = _load_service()
    except FileNotFoundError as exc:
        st.error(
            f"Артефакты не найдены: {exc}. Запустите python -m nomenclature_matcher.pipeline.train"
        )
        st.stop()

    mode_map = {
        "Hybrid Bi-Encoder + Attribute Reranker": "hybrid",
        "Contrastive Bi-Encoder (RuBERT + InfoNCE)": "biencoder",
        "TF-IDF Baseline (word + char_wb)": "tfidf",
    }

    with st.sidebar:
        st.header("Параметры поиска")
        mode_label = st.selectbox("Режим сопоставления", list(mode_map.keys()), index=0) or next(
            iter(mode_map.keys())
        )
        mode = mode_map[str(mode_label)]
        cat_filter = (
            st.selectbox("Категория каталога", ["Все", "НГП", "ОБС, НКТ"], index=0) or "Все"
        )
        top_k = st.slider("Количество кандидатов (Top-K)", min_value=1, max_value=10, value=5)

    tab_single, tab_batch, tab_bench = st.tabs(
        ["Одиночный запрос", "Пакетное сопоставление (CSV / XLSX)", "Сравнение моделей (бенчмарк)"]
    )

    with tab_single:
        test_df = splits_df.loc[splits_df["split"] == "test"].reset_index(drop=True)
        src = (
            st.radio(
                "Источник запроса",
                ["Тестовый пример (со сверкой)", "Ввести вручную"],
                horizontal=True,
            )
            or "Тестовый пример (со сверкой)"
        )
        gt_ids: set[int] = set()
        if src.startswith("Тестовый") and not test_df.empty:
            options = test_df["norm_query"].tolist()
            selected_q = st.selectbox("Запрос из отложенной тестовой выборки", options, index=0)
            query_text = str(selected_q or options[0])
            row = test_df.loc[test_df["norm_query"] == query_text].iloc[0]
            gt_ids = {int(x) for x in str(row["gt_catalog_ids"]).split(",") if x.strip()}
            gt_preview = service.catalog[min(gt_ids)].norm_text if gt_ids else ""
            st.info(f"Категория: **{row['category']}** · Эталонная замена: {gt_preview}")
        else:
            query_text = st.text_area(
                "Введите наименование МТР из запроса клиента",
                value="Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80",
                height=80,
            )

        if query_text.strip():
            candidates = service.match(
                query_text,
                mode=mode,
                category_filter=str(cat_filter),
                top_k=int(top_k),
            )
            if not candidates:
                st.warning("Подходящих позиций не найдено.")
            else:
                st.subheader(f"Топ-{len(candidates)} рекомендаций поставщика")
                for cand in candidates:
                    is_hit = cand.catalog_id in gt_ids
                    hit_badge = " · ✅ Эталон" if is_hit else ""
                    title = (
                        f"#{cand.rank} · Score: {cand.score:.3f} · "
                        f"[{cand.category}]{hit_badge} — {cand.text[:110]}"
                    )
                    with st.expander(title, expanded=(cand.rank == 1)):
                        st.markdown(f"**Полное наименование:** {cand.text}")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Итоговый Score", f"{cand.score:.3f}")
                        c2.metric("Нейросеть (Bi-Encoder)", f"{cand.neural_sim:.3f}")
                        c3.metric("Лексика (TF-IDF)", f"{cand.tfidf_sim:.3f}")
                        c4.metric("Инженерные атрибуты", f"{cand.attr_score:.3f}")
                        st.dataframe(
                            pd.DataFrame(cand.comparison),
                            use_container_width=True,
                            hide_index=True,
                        )

    with tab_batch:
        st.subheader("Загрузка списка позиций клиента")
        uploaded = st.file_uploader(
            "Файл CSV или XLSX (первый столбец — запросы)", type=["csv", "xlsx"]
        )
        if uploaded is not None:
            if uploaded.name.lower().endswith(".csv"):
                try:
                    in_df = pd.read_csv(uploaded, sep=";")
                    if in_df.shape[1] == 1:
                        uploaded.seek(0)
                        in_df = pd.read_csv(uploaded)
                except Exception:
                    uploaded.seek(0)
                    in_df = pd.read_csv(uploaded)
            else:
                in_df = pd.read_excel(uploaded, engine="openpyxl")

            col_name = st.selectbox("Столбец с наименованием МТР", list(in_df.columns), index=0)
            if st.button("Подобрать замены", type="primary") and col_name is not None:
                q_list = in_df[col_name].dropna().astype(str).tolist()
                with st.spinner(f"Обработка {len(q_list)} позиций..."):
                    res_df = service.match_batch(q_list, mode=mode, category_filter=str(cat_filter))
                st.dataframe(res_df, use_container_width=True, hide_index=True)
                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Скачать результат (.xlsx)",
                    data=df_to_xlsx_bytes(res_df),
                    file_name="matched_nomenclatures.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                dl2.download_button(
                    "Скачать результат (.csv)",
                    data=df_to_csv_bytes(res_df),
                    file_name="matched_nomenclatures.csv",
                    mime="text/csv",
                )

    with tab_bench:
        st.subheader("Сравнение моделей (Train / Val / Test — без утечки запросов)")
        st.dataframe(_build_benchmark_table(report), use_container_width=True, hide_index=True)
        th = report["thresholds"]
        st.info(
            f"Пороги ТЗ (зафиксированы до обучения): "
            f"Recall@5 ≥ {th['recall_at_5']:.2f}, MRR@5 ≥ {th['mrr_at_5']:.2f}, "
            f"Top-1 Accuracy ≥ {th['top1_accuracy']:.2f}, "
            f"совпадение D×S в Top-1 ≥ {th['top1_size_match']:.2f}."
        )


if __name__ == "__main__":
    main()
