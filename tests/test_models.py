"""Тесты TF-IDF, Contrastive Bi-Encoder и гибридного переранжировщика."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nomenclature_matcher.data.attributes import extract_attributes
from nomenclature_matcher.data.loader import CatalogItem, QueryRecord
from nomenclature_matcher.models.hybrid_ranker import (
    build_attribute_matrix,
    combine_scores,
    rank_from_matrix,
    tune_hybrid_weights,
)
from nomenclature_matcher.models.neural_biencoder import ContrastiveBiEncoder
from nomenclature_matcher.models.tfidf_retriever import TfidfRetriever


def test_tfidf_and_hybrid_save_load(tmp_path: Path) -> None:
    cat_texts = [
        "Труба бесшовная 159х6 К52 ТУ 1",
        "Труба электросварная 820х10 К52 ТУ 2",
        "Труба обсадная ОТТМ-114х7,4-Е ГОСТ 632-80",
    ]
    q_texts = ["Труба электросварная 159х6 К52 ГОСТ 10704-91"]

    tfidf = TfidfRetriever()
    tfidf.fit(cat_texts)
    sims = tfidf.score_queries(q_texts)
    assert sims.shape == (1, 3)

    save_path = tmp_path / "tfidf.joblib"
    tfidf.save(save_path)
    loaded = TfidfRetriever.load(save_path)
    assert np.allclose(sims, loaded.score_queries(q_texts))

    catalog = [CatalogItem(i, t, t, "НГП", extract_attributes(t)) for i, t in enumerate(cat_texts)]
    queries = [
        QueryRecord(
            0, q_texts[0], q_texts[0], "НГП", frozenset({0}), extract_attributes(q_texts[0])
        )
    ]
    attr_mat = build_attribute_matrix(queries, catalog)
    w, obj = tune_hybrid_weights(sims, sims, attr_mat, queries)
    assert obj >= 0.5
    ranked = rank_from_matrix(combine_scores(sims, sims, attr_mat, w), top_k=2)
    assert ranked[0][0] == 0


def test_contrastive_biencoder_fit_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    cat_embs = rng.normal(size=(6, 16)).astype(np.float32)
    cat_embs /= np.linalg.norm(cat_embs, axis=1, keepdims=True)
    tr_embs = (cat_embs[:4] + 0.05 * rng.normal(size=(4, 16))).astype(np.float32)
    tr_q = [
        QueryRecord(i, f"q{i}", f"q{i}", "НГП", frozenset({i}), extract_attributes(""))
        for i in range(4)
    ]
    va_embs = (cat_embs[4:] + 0.05 * rng.normal(size=(2, 16))).astype(np.float32)
    va_q = [
        QueryRecord(i, f"v{i}", f"v{i}", "НГП", frozenset({4 + i}), extract_attributes(""))
        for i in range(2)
    ]

    model = ContrastiveBiEncoder(
        input_dim=16, hidden_dim=32, proj_dim=16, epochs=5, patience=3, batch_size=4, device="cpu"
    )
    info = model.fit(cat_embs, tr_embs, tr_q, va_embs, va_q)
    assert info.epochs_ran >= 1

    scores = model.score_queries(tr_embs, cat_embs)
    assert scores.shape == (4, 6)

    save_path = tmp_path / "bi.pt"
    model.save(save_path)
    loaded = ContrastiveBiEncoder.load(save_path, device="cpu")
    assert np.allclose(scores, loaded.score_queries(tr_embs, cat_embs), atol=1e-5)
