"""Тесты метрик ранжирования (Top-1, Recall@5, MRR@5, D×S)."""

from __future__ import annotations

from nomenclature_matcher.data.attributes import extract_attributes
from nomenclature_matcher.data.loader import CatalogItem, QueryRecord
from nomenclature_matcher.models.metrics import evaluate_rankings


def test_evaluate_rankings_exact_values() -> None:
    catalog = [
        CatalogItem(
            0,
            "c0",
            "Труба бесшовная 159х6 К52",
            "НГП",
            extract_attributes("Труба бесшовная 159х6 К52"),
        ),
        CatalogItem(
            1,
            "c1",
            "Труба бесшовная 219х8 К52",
            "НГП",
            extract_attributes("Труба бесшовная 219х8 К52"),
        ),
        CatalogItem(
            2,
            "c2",
            "Труба обсадная ОТТМ-114х7,4-Е",
            "ОБС, НКТ",
            extract_attributes("Труба обсадная ОТТМ-114х7,4-Е"),
        ),
    ]
    queries = [
        QueryRecord(
            0,
            "q0",
            "Труба электросварная 159х6 К52",
            "НГП",
            frozenset({0}),
            extract_attributes("Труба электросварная 159х6 К52"),
        ),
        QueryRecord(
            1,
            "q1",
            "Труба обсадная ОТТМ-114х7,4-Е",
            "ОБС, НКТ",
            frozenset({2}),
            extract_attributes("Труба обсадная ОТТМ-114х7,4-Е"),
        ),
    ]
    # q0: верный ответ на 1 месте; q1: верный ответ на 2 месте (RR = 0.5).
    ranked = [[0, 1, 2], [1, 2, 0]]
    res = evaluate_rankings(ranked, queries, catalog)
    ov = res["overall"]
    assert ov["top1_accuracy"] == 0.5
    assert ov["recall_at_5"] == 1.0
    assert ov["mrr_at_5"] == 0.75
    assert ov["top1_size_match"] == 0.5
    assert set(res["by_category"].keys()) == {"НГП", "ОБС, НКТ"}
