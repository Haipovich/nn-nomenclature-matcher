"""Тесты сервисного слоя MatcherService и экспорта CSV/XLSX."""

from __future__ import annotations

from nomenclature_matcher.data.attributes import extract_attributes
from nomenclature_matcher.data.loader import CatalogItem
from nomenclature_matcher.models.hybrid_ranker import HybridWeights
from nomenclature_matcher.models.tfidf_retriever import TfidfRetriever
from nomenclature_matcher.pipeline.inference import (
    MatcherService,
    df_to_csv_bytes,
    df_to_xlsx_bytes,
)


def test_matcher_service_single_and_batch() -> None:
    texts = [
        ("НГП", "Труба бесшовная 159х6 09Г2С-В ГОСТ 8732-78"),
        ("НГП", "Труба электросварная 820х10 К52 ТУ 24.20"),
        ("ОБС, НКТ", "Труба обсадная ОТТМ-114х7,4-Е ГОСТ 632-80"),
    ]
    catalog = [CatalogItem(i, t, t, cat, extract_attributes(t)) for i, (cat, t) in enumerate(texts)]
    tfidf = TfidfRetriever()
    tfidf.fit([t for _, t in texts])
    svc = MatcherService(catalog=catalog, tfidf=tfidf, weights=HybridWeights())

    cands = svc.match(
        "Труба электросварная 159х6 ГОСТ 10704-91 09Г2С",
        mode="hybrid",
        category_filter="НГП",
        top_k=2,
    )
    assert len(cands) == 2
    assert cands[0].catalog_id == 0
    assert all(c.category == "НГП" for c in cands)

    batch_df = svc.match_batch(["Труба обсадная ОТТМ-114х7,4-Е"], mode="tfidf")
    assert len(batch_df) == 1
    assert "Top-1 Замена" in batch_df.columns
    assert df_to_csv_bytes(batch_df).startswith(b"\xef\xbb\xbf")
    assert len(df_to_xlsx_bytes(batch_df)) > 100
