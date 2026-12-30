"""Загрузка Excel-файлов 2022–2023 гг., дедупликация и стратифицированное разбиение."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nomenclature_matcher.data.attributes import PipeAttributes, extract_attributes, normalize_text

DATA_FILES: tuple[str, ...] = ("2022год_НГП.xlsx", "2023год_НГП.xlsx")
SHEETS: tuple[str, ...] = ("НГП", "ОБС, НКТ")


@dataclass(frozen=True)
class CatalogItem:
    """Уникальная нормализованная позиция замен поставщика."""

    catalog_id: int
    raw_text: str
    norm_text: str
    category: str
    attrs: PipeAttributes


@dataclass(frozen=True)
class QueryRecord:
    """Уникальный нормализованный запрос клиента с множеством эталонных замен."""

    query_id: int
    raw_query: str
    norm_query: str
    category: str
    gt_catalog_ids: frozenset[int]
    attrs: PipeAttributes


def load_catalog_and_queries(raw_dir: Path) -> tuple[list[CatalogItem], list[QueryRecord], int]:
    """Читает все рабочие листы, строит каталог поставщика и уникальные запросы."""
    frames: list[pd.DataFrame] = []
    for fname in DATA_FILES:
        xlsx_path = raw_dir / fname
        if not xlsx_path.exists():
            continue
        for sheet in SHEETS:
            df = pd.read_excel(xlsx_path, sheet_name=sheet, engine="openpyxl")
            sub = df.iloc[:, :2].copy()
            sub.columns = ["query", "target"]
            sub["category"] = sheet
            frames.append(sub)

    if not frames:
        raise FileNotFoundError(f"В каталоге {raw_dir} не найдены файлы {DATA_FILES}")

    raw_df = pd.concat(frames, ignore_index=True).dropna(subset=["query", "target"])
    total_rows = len(raw_df)

    catalog_map: dict[str, CatalogItem] = {}
    query_raw_map: dict[str, tuple[str, str]] = {}
    query_targets: dict[str, set[int]] = defaultdict(set)

    for row in raw_df.itertuples(index=False):
        q_raw = str(row.query).strip()
        t_raw = str(row.target).strip()
        cat = str(row.category)
        q_norm = normalize_text(q_raw)
        t_norm = normalize_text(t_raw)
        if not q_norm or not t_norm:
            continue

        t_key = t_norm.lower()
        if t_key not in catalog_map:
            cid = len(catalog_map)
            catalog_map[t_key] = CatalogItem(
                catalog_id=cid,
                raw_text=t_raw,
                norm_text=t_norm,
                category=cat,
                attrs=extract_attributes(t_norm),
            )
        cid = catalog_map[t_key].catalog_id

        q_key = q_norm.lower()
        if q_key not in query_raw_map:
            query_raw_map[q_key] = (q_raw, cat)
        query_targets[q_key].add(cid)

    catalog = [catalog_map[k] for k in catalog_map]
    queries: list[QueryRecord] = []
    for qid, (q_key, (q_raw, cat)) in enumerate(query_raw_map.items()):
        q_norm = normalize_text(q_raw)
        queries.append(
            QueryRecord(
                query_id=qid,
                raw_query=q_raw,
                norm_query=q_norm,
                category=cat,
                gt_catalog_ids=frozenset(query_targets[q_key]),
                attrs=extract_attributes(q_norm),
            )
        )

    return catalog, queries, total_rows


def stratified_query_split(
    queries: list[QueryRecord],
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[QueryRecord], list[QueryRecord], list[QueryRecord]]:
    """Делит уникальные запросы на (train, val, test) без утечек со стратификацией."""
    by_cat: dict[str, list[QueryRecord]] = defaultdict(list)
    for q in queries:
        by_cat[q.category].append(q)

    rng = random.Random(seed)
    train: list[QueryRecord] = []
    val: list[QueryRecord] = []
    test: list[QueryRecord] = []

    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n = len(bucket)
        n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, round(n * val_ratio)) if n - n_test >= 2 else 0
        test.extend(bucket[:n_test])
        val.extend(bucket[n_test : n_test + n_val])
        train.extend(bucket[n_test + n_val :])

    return train, val, test
