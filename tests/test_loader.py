"""Тесты загрузки Excel, дедупликации и стратифицированного split без утечек."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nomenclature_matcher.data.loader import load_catalog_and_queries, stratified_query_split


def test_load_and_split_no_query_leakage(tmp_path: Path) -> None:
    rows_ngp = pd.DataFrame(
        {
            "Полное наименование МТР": [
                f"Труба электросварная {d}х10 К52" for d in (530, 630, 720, 820, 1020, 1220, 1420)
            ]
            + ["Труба электросварная 530х10 К52"],  # дубликат
            "Замены": [
                f"Труба электросварная И2-{d}х10-К52 ТУ 1"
                for d in (530, 630, 720, 820, 1020, 1220, 1420)
            ]
            + ["Труба электросварная И4-530х10-К52 ТУ 2"],
        }
    )
    rows_obs = pd.DataFrame(
        {
            "Полное наименование МТР": [
                f"Труба обсадная ОТТМ-{d}х7,4-Е" for d in (114, 146, 168, 178, 245)
            ],
            "Замены": [
                f"Труба обсадная ОТТМ-{d}х7,4-Е ГОСТ 632-80" for d in (114, 146, 168, 178, 245)
            ],
        }
    )
    with pd.ExcelWriter(tmp_path / "2022год_НГП.xlsx", engine="openpyxl") as writer:
        rows_ngp.to_excel(writer, sheet_name="НГП", index=False)
        rows_obs.to_excel(writer, sheet_name="ОБС, НКТ", index=False)

    catalog, queries, total_rows = load_catalog_and_queries(tmp_path)
    assert total_rows == 13
    assert len(queries) == 12
    assert len(catalog) == 13
    q530 = next(q for q in queries if "530х10" in q.norm_query)
    assert len(q530.gt_catalog_ids) == 2

    tr, va, te = stratified_query_split(queries, val_ratio=0.15, test_ratio=0.25, seed=42)
    tr_set = {q.norm_query for q in tr}
    va_set = {q.norm_query for q in va}
    te_set = {q.norm_query for q in te}
    assert tr_set.isdisjoint(va_set)
    assert tr_set.isdisjoint(te_set)
    assert va_set.isdisjoint(te_set)
    assert len(tr) + len(va) + len(te) == len(queries)


def test_load_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_catalog_and_queries(tmp_path)
