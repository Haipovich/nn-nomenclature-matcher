"""Гибридное переранжирование: Bi-Encoder + TF-IDF + инженерные атрибуты."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt

from nomenclature_matcher.data.attributes import attribute_compatibility_score
from nomenclature_matcher.data.loader import CatalogItem, QueryRecord

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class HybridWeights:
    """Веса линейной комбинации сигналов релевантности."""

    w_neural: float = 0.35
    w_tfidf: float = 0.30
    w_attr: float = 0.35

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def build_attribute_matrix(
    queries: list[QueryRecord],
    catalog: list[CatalogItem],
) -> FloatArray:
    """Вычисляет матрицу совместимости инженерных атрибутов ``(n_queries, n_catalog)``."""
    mat = np.empty((len(queries), len(catalog)), dtype=np.float32)
    for i, q in enumerate(queries):
        for j, c in enumerate(catalog):
            mat[i, j] = attribute_compatibility_score(q.attrs, c.attrs)
    return mat


def combine_scores(
    neural_sims: FloatArray,
    tfidf_sims: FloatArray,
    attr_scores: FloatArray,
    weights: HybridWeights,
) -> FloatArray:
    """Объединяет нейросетевое, лексическое и атрибутное сходства."""
    combined: FloatArray = (
        weights.w_neural * neural_sims + weights.w_tfidf * tfidf_sims + weights.w_attr * attr_scores
    ).astype(np.float32)
    return combined


def rank_from_matrix(score_mat: FloatArray, top_k: int = 5) -> list[list[int]]:
    """Преобразует матрицу скоров в отсортированные списки индексов каталога."""
    k = min(top_k, score_mat.shape[1])
    out: list[list[int]] = []
    for i in range(score_mat.shape[0]):
        order = np.argsort(-score_mat[i])[:k]
        out.append([int(idx) for idx in order])
    return out


def tune_hybrid_weights(
    val_neural: FloatArray,
    val_tfidf: FloatArray,
    val_attr: FloatArray,
    val_queries: list[QueryRecord],
) -> tuple[HybridWeights, float]:
    """Подбирает оптимальные веса строго на валидации по 0.5*MRR@5 + 0.5*Recall@5."""
    grid: list[HybridWeights] = [
        HybridWeights(w_neural=0.20, w_tfidf=0.30, w_attr=0.50),
        HybridWeights(w_neural=0.25, w_tfidf=0.25, w_attr=0.50),
        HybridWeights(w_neural=0.30, w_tfidf=0.20, w_attr=0.50),
        HybridWeights(w_neural=0.30, w_tfidf=0.30, w_attr=0.40),
        HybridWeights(w_neural=0.40, w_tfidf=0.20, w_attr=0.40),
        HybridWeights(w_neural=0.20, w_tfidf=0.20, w_attr=0.60),
        HybridWeights(w_neural=0.35, w_tfidf=0.35, w_attr=0.30),
        HybridWeights(w_neural=0.15, w_tfidf=0.25, w_attr=0.60),
    ]
    best_w = grid[0]
    best_obj = -1.0
    for w in grid:
        mat = combine_scores(val_neural, val_tfidf, val_attr, w)
        ranked = rank_from_matrix(mat, top_k=5)
        rec5 = 0.0
        mrr5 = 0.0
        for ids, q in zip(ranked, val_queries, strict=True):
            if any(cid in q.gt_catalog_ids for cid in ids):
                rec5 += 1.0
            for rank, cid in enumerate(ids, start=1):
                if cid in q.gt_catalog_ids:
                    mrr5 += 1.0 / rank
                    break
        n = max(1, len(val_queries))
        obj = 0.5 * (rec5 / n) + 0.5 * (mrr5 / n)
        if obj > best_obj:
            best_obj = obj
            best_w = w
    return best_w, round(best_obj, 4)
