"""CLI обучения, перебора гиперпараметров и сохранения артефактов Проекта 3."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from nomenclature_matcher.config import ProjectConfig
from nomenclature_matcher.data.loader import (
    CatalogItem,
    QueryRecord,
    load_catalog_and_queries,
    stratified_query_split,
)
from nomenclature_matcher.models.hybrid_ranker import (
    build_attribute_matrix,
    combine_scores,
    rank_from_matrix,
    tune_hybrid_weights,
)
from nomenclature_matcher.models.metrics import evaluate_rankings
from nomenclature_matcher.models.neural_biencoder import (
    ContrastiveBiEncoder,
    RuBertBackbone,
)
from nomenclature_matcher.models.tfidf_retriever import TfidfRetriever


def _get_versions() -> list[dict[str, str]]:
    pkgs = [
        ("Python", "runtime", platform.python_version()),
        ("Численные массивы", "numpy", ""),
        ("Таблицы", "pandas", ""),
        ("Чтение Excel", "openpyxl", ""),
        ("Parquet", "pyarrow", ""),
        ("TF-IDF / сходство", "scikit-learn", ""),
        ("Трансформеры", "transformers", ""),
        ("Нейросеть (PyTorch)", "torch", ""),
        ("Конфигурация", "pydantic", ""),
        ("Сериализация", "joblib", ""),
        ("Веб-интерфейс", "streamlit", ""),
        ("Графики", "plotly", ""),
    ]
    rows: list[dict[str, str]] = []
    for comp, lib, fixed in pkgs:
        if fixed:
            ver = fixed
        else:
            try:
                ver = importlib.metadata.version(lib)
            except importlib.metadata.PackageNotFoundError:
                ver = "not-installed"
        rows.append({"component": comp, "library": lib, "version": ver})
    return rows


def _save_catalog_and_splits(
    catalog: list[CatalogItem],
    train_q: list[QueryRecord],
    val_q: list[QueryRecord],
    test_q: list[QueryRecord],
    cfg: ProjectConfig,
) -> None:
    cat_df = pd.DataFrame(
        [
            {
                "catalog_id": c.catalog_id,
                "raw_text": c.raw_text,
                "norm_text": c.norm_text,
                "category": c.category,
            }
            for c in catalog
        ]
    )
    cat_df.to_parquet(cfg.catalog_path, index=False)

    split_rows: list[dict[str, Any]] = []
    for split_name, bucket in (("train", train_q), ("val", val_q), ("test", test_q)):
        for q in bucket:
            split_rows.append(
                {
                    "split": split_name,
                    "query_id": q.query_id,
                    "raw_query": q.raw_query,
                    "norm_query": q.norm_query,
                    "category": q.category,
                    "gt_catalog_ids": ",".join(str(x) for x in sorted(q.gt_catalog_ids)),
                }
            )
    pd.DataFrame(split_rows).to_parquet(cfg.splits_path, index=False)


def _sample_examples(
    test_q: list[QueryRecord],
    catalog: list[CatalogItem],
    score_mat: np.ndarray,
    n_ok: int = 3,
    n_err: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    ranked = rank_from_matrix(score_mat, top_k=5)
    ok_list: list[dict[str, Any]] = []
    err_list: list[dict[str, Any]] = []
    for i, (ids, q) in enumerate(zip(ranked, test_q, strict=True)):
        top1_id = ids[0]
        rec = {
            "category": q.category,
            "query": q.norm_query,
            "predicted_top1": catalog[top1_id].norm_text,
            "predicted_score": round(float(score_mat[i, top1_id]), 4),
            "gt_example": catalog[next(iter(sorted(q.gt_catalog_ids)))].norm_text,
            "in_top5": any(cid in q.gt_catalog_ids for cid in ids),
        }
        if top1_id in q.gt_catalog_ids and len(ok_list) < n_ok:
            ok_list.append(rec)
        elif top1_id not in q.gt_catalog_ids and len(err_list) < n_err:
            err_list.append(rec)
        if len(ok_list) >= n_ok and len(err_list) >= n_err:
            break
    return {"hits": ok_list, "errors": err_list}


def run_training(config: ProjectConfig | None = None) -> dict[str, Any]:
    """Полный цикл обучения, перебора гиперпараметров, оценки и сохранения артефактов."""
    cfg = config or ProjectConfig()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Загрузка Excel 2022–2023 гг. и разбиение по уникальным запросам...", flush=True)
    catalog, queries, total_rows = load_catalog_and_queries(cfg.raw_data_dir)
    train_q, val_q, test_q = stratified_query_split(
        queries, val_ratio=cfg.val_ratio, test_ratio=cfg.test_ratio, seed=cfg.random_seed
    )
    _save_catalog_and_splits(catalog, train_q, val_q, test_q, cfg)
    print(
        f"  Строк всего={total_rows} | Каталог={len(catalog)} | "
        f"Уник. запросы={len(queries)} "
        f"(train={len(train_q)}, val={len(val_q)}, test={len(test_q)})",
        flush=True,
    )

    cat_texts = [c.norm_text for c in catalog]
    tr_texts = [q.norm_query for q in train_q]
    va_texts = [q.norm_query for q in val_q]
    te_texts = [q.norm_query for q in test_q]

    # 1. TF-IDF baseline (word + char_wb n-grams).
    print("[2/5] Обучение TF-IDF (word + char_wb)...", flush=True)
    tfidf = TfidfRetriever()
    tfidf.fit(cat_texts, extra_train_texts=tr_texts)
    tfidf.save(cfg.tfidf_path)
    tr_tfidf = tfidf.score_queries(tr_texts)
    va_tfidf = tfidf.score_queries(va_texts)
    te_tfidf = tfidf.score_queries(te_texts)

    # 2. Предобученный RuBERT-tiny2 (zero-shot).
    print(f"[3/5] Кодирование текстов через {cfg.biencoder.backbone_name}...", flush=True)
    backbone = RuBertBackbone(
        model_name=cfg.biencoder.backbone_name,
        max_length=cfg.biencoder.max_length,
    )
    cat_embs = backbone.encode(cat_texts, batch_size=64)
    tr_embs = backbone.encode(tr_texts, batch_size=64)
    va_embs = backbone.encode(va_texts, batch_size=64)
    te_embs = backbone.encode(te_texts, batch_size=64)

    zs_tr = np.asarray(tr_embs @ cat_embs.T, dtype=np.float32)
    zs_va = np.asarray(va_embs @ cat_embs.T, dtype=np.float32)
    zs_te = np.asarray(te_embs @ cat_embs.T, dtype=np.float32)

    # 3. Contrastive Bi-Encoder с перебором гиперпараметров на валидации.
    print("[4/5] Обучение Contrastive Bi-Encoder (InfoNCE) и перебор сетки...", flush=True)
    grid: list[dict[str, Any]] = [
        {"hidden_dim": 256, "lr": 1e-3, "temperature": 0.07},
        {"hidden_dim": 384, "lr": 1e-3, "temperature": 0.07},
        {"hidden_dim": 384, "lr": 5e-4, "temperature": 0.05},
        {"hidden_dim": 256, "lr": 5e-4, "temperature": 0.05},
    ]
    best_bi: ContrastiveBiEncoder | None = None
    best_val_mrr = -1.0
    tuning_history: list[dict[str, Any]] = []

    for hp in grid:
        model = ContrastiveBiEncoder(
            input_dim=cat_embs.shape[1],
            hidden_dim=int(hp["hidden_dim"]),
            proj_dim=cfg.biencoder.proj_dim,
            dropout=cfg.biencoder.dropout,
            temperature=float(hp["temperature"]),
            lr=float(hp["lr"]),
            weight_decay=cfg.biencoder.weight_decay,
            epochs=cfg.biencoder.epochs,
            patience=cfg.biencoder.patience,
            batch_size=cfg.biencoder.batch_size,
            random_seed=cfg.biencoder.random_seed,
        )
        info = model.fit(cat_embs, tr_embs, train_q, va_embs, val_q)
        va_scores = model.score_queries(va_embs, cat_embs)
        va_m = evaluate_rankings(rank_from_matrix(va_scores, 5), val_q, catalog, cfg.thresholds)
        ov = va_m["overall"]
        tuning_history.append(
            {
                "params": hp,
                "val_mrr5": ov["mrr_at_5"],
                "val_recall5": ov["recall_at_5"],
                "val_top1": ov["top1_accuracy"],
                "epochs_ran": info.epochs_ran,
                "best_epoch": info.best_epoch,
                "train_seconds": info.train_seconds,
                "device": info.device,
            }
        )
        if float(ov["mrr_at_5"]) > best_val_mrr:
            best_val_mrr = float(ov["mrr_at_5"])
            best_bi = model

    assert best_bi is not None
    best_bi.save(cfg.biencoder_path)
    np.savez_compressed(
        cfg.embeddings_path,
        catalog_raw=cat_embs,
        catalog_proj=best_bi.project(cat_embs),
    )

    bi_tr = best_bi.score_queries(tr_embs, cat_embs)
    bi_va = best_bi.score_queries(va_embs, cat_embs)
    bi_te = best_bi.score_queries(te_embs, cat_embs)

    # 4. Гибридное переранжирование (Bi-Encoder + TF-IDF + инженерные атрибуты).
    print("[5/5] Подбор весов гибридного переранжирования на валидации...", flush=True)
    tr_attr = build_attribute_matrix(train_q, catalog)
    va_attr = build_attribute_matrix(val_q, catalog)
    te_attr = build_attribute_matrix(test_q, catalog)

    best_w, best_val_obj = tune_hybrid_weights(bi_va, va_tfidf, va_attr, val_q)
    hyb_tr = combine_scores(bi_tr, tr_tfidf, tr_attr, best_w)
    hyb_va = combine_scores(bi_va, va_tfidf, va_attr, best_w)
    hyb_te = combine_scores(bi_te, te_tfidf, te_attr, best_w)

    def _eval_all(tr_m: np.ndarray, va_m: np.ndarray, te_m: np.ndarray) -> dict[str, Any]:
        return {
            "train": evaluate_rankings(rank_from_matrix(tr_m, 5), train_q, catalog, cfg.thresholds),
            "val": evaluate_rankings(rank_from_matrix(va_m, 5), val_q, catalog, cfg.thresholds),
            "test": evaluate_rankings(rank_from_matrix(te_m, 5), test_q, catalog, cfg.thresholds),
        }

    models_report: dict[str, Any] = {
        "TF-IDF (word + char_wb)": _eval_all(tr_tfidf, va_tfidf, te_tfidf),
        "RuBERT-tiny2 (zero-shot)": _eval_all(zs_tr, zs_va, zs_te),
        "Contrastive Bi-Encoder (InfoNCE)": _eval_all(bi_tr, bi_va, bi_te),
        "Hybrid Bi-Encoder + Attribute Reranker": _eval_all(hyb_tr, hyb_va, hyb_te),
    }

    for name, m in models_report.items():
        te_ov = m["test"]["overall"]
        print(
            f"  -> {name}: Test Top-1={te_ov['top1_accuracy']:.3f}, "
            f"R@5={te_ov['recall_at_5']:.3f}, MRR@5={te_ov['mrr_at_5']:.3f}, "
            f"DxS={te_ov['top1_size_match']:.3f}",
            flush=True,
        )

    bi_info = best_bi.train_info
    report: dict[str, Any] = {
        "project": (
            "Поиск номенклатур и сравнение позиций запроса клиентов с номенклатурами поставщика"
        ),
        "author": "Хисматов Егор, группа ИПО-3",
        "version": "v1.0",
        "dataset": {
            "total_rows": total_rows,
            "catalog_size": len(catalog),
            "unique_queries": len(queries),
            "train_queries": len(train_q),
            "val_queries": len(val_q),
            "test_queries": len(test_q),
        },
        "thresholds": cfg.thresholds.model_dump(),
        "hardware": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": platform.os.cpu_count() if hasattr(platform, "os") else None,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "versions": _get_versions(),
        "backbone_name": cfg.biencoder.backbone_name,
        "biencoder_training": {
            "best_params": best_bi.params,
            "device": bi_info.device if bi_info else None,
            "epochs_ran": bi_info.epochs_ran if bi_info else None,
            "best_epoch": bi_info.best_epoch if bi_info else None,
            "best_val_mrr5": bi_info.best_val_mrr5 if bi_info else None,
            "loss_fn": bi_info.loss_fn if bi_info else None,
            "optimizer": bi_info.optimizer if bi_info else None,
            "train_seconds": bi_info.train_seconds if bi_info else None,
            "tuning_history": tuning_history,
        },
        "hybrid_weights": best_w.to_dict(),
        "hybrid_val_objective": best_val_obj,
        "models": models_report,
        "examples_test_hybrid": _sample_examples(test_q, catalog, hyb_te),
    }

    Path(cfg.metrics_report_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Готово! Артефакты сохранены в {cfg.artifacts_dir}", flush=True)
    return report


def main() -> None:
    """Точка входа CLI."""
    run_training()


if __name__ == "__main__":
    main()
