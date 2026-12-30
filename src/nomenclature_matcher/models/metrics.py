"""Метрики ранжирования: Top-1 Accuracy, Recall@5, MRR@5 и совпадение D×S."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from nomenclature_matcher.config import RetrievalThresholds
from nomenclature_matcher.data.attributes import sizes_match
from nomenclature_matcher.data.loader import CatalogItem, QueryRecord


@dataclass(frozen=True)
class RetrievalMetrics:
    """Сводка метрик качества поиска и ранжирования."""

    n_queries: int
    top1_accuracy: float
    recall_at_5: float
    mrr_at_5: float
    top1_size_match: float
    passes_recall_at_5: bool
    passes_mrr_at_5: bool
    passes_top1: bool
    passes_size_match: bool

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def _compute_group(
    ranked_ids: list[list[int]],
    queries: list[QueryRecord],
    catalog_by_id: dict[int, CatalogItem],
    thresholds: RetrievalThresholds,
) -> RetrievalMetrics:
    n = len(queries)
    if n == 0:
        return RetrievalMetrics(
            n_queries=0,
            top1_accuracy=0.0,
            recall_at_5=0.0,
            mrr_at_5=0.0,
            top1_size_match=0.0,
            passes_recall_at_5=False,
            passes_mrr_at_5=False,
            passes_top1=False,
            passes_size_match=False,
        )

    top1_hits = 0
    rec5_hits = 0
    rr_sum = 0.0
    size_total = 0
    size_hits = 0

    for ids, q in zip(ranked_ids, queries, strict=True):
        top5 = ids[:5]
        if top5 and top5[0] in q.gt_catalog_ids:
            top1_hits += 1
        if any(cid in q.gt_catalog_ids for cid in top5):
            rec5_hits += 1
        for rank, cid in enumerate(top5, start=1):
            if cid in q.gt_catalog_ids:
                rr_sum += 1.0 / rank
                break

        if q.attrs.diameter_mm is not None and q.attrs.wall_mm is not None and top5:
            size_total += 1
            if sizes_match(q.attrs, catalog_by_id[top5[0]].attrs):
                size_hits += 1

    top1_acc = top1_hits / n
    rec5 = rec5_hits / n
    mrr5 = rr_sum / n
    size_rate = (size_hits / size_total) if size_total > 0 else 0.0

    return RetrievalMetrics(
        n_queries=n,
        top1_accuracy=round(top1_acc, 4),
        recall_at_5=round(rec5, 4),
        mrr_at_5=round(mrr5, 4),
        top1_size_match=round(size_rate, 4),
        passes_recall_at_5=rec5 >= thresholds.recall_at_5,
        passes_mrr_at_5=mrr5 >= thresholds.mrr_at_5,
        passes_top1=top1_acc >= thresholds.top1_accuracy,
        passes_size_match=size_rate >= thresholds.top1_size_match,
    )


def evaluate_rankings(
    ranked_ids: list[list[int]],
    queries: list[QueryRecord],
    catalog: list[CatalogItem],
    thresholds: RetrievalThresholds | None = None,
) -> dict[str, Any]:
    """Считает общие метрики и разбивку по категориям (НГП, ОБС, НКТ)."""
    cfg = thresholds or RetrievalThresholds()
    catalog_by_id = {item.catalog_id: item for item in catalog}
    overall = _compute_group(ranked_ids, queries, catalog_by_id, cfg)

    cat_ids: dict[str, list[list[int]]] = defaultdict(list)
    cat_qs: dict[str, list[QueryRecord]] = defaultdict(list)
    for ids, q in zip(ranked_ids, queries, strict=True):
        cat_ids[q.category].append(ids)
        cat_qs[q.category].append(q)

    return {
        "overall": overall.to_dict(),
        "by_category": {
            cat: _compute_group(cat_ids[cat], cat_qs[cat], catalog_by_id, cfg).to_dict()
            for cat in sorted(cat_qs.keys())
        },
    }
