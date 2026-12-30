"""Тесты нормализации, парсинга атрибутов и доменных правил замены труб."""

from __future__ import annotations

from nomenclature_matcher.data.attributes import (
    attribute_compatibility_score,
    compare_attributes,
    extract_attributes,
    normalize_text,
    sizes_match,
)


def test_normalize_text_cleans_artifacts() -> None:
    raw = "'Труба б/ш 1 219*14 К60 ТТТ-01.02 .04-01, гра д.С, , "
    norm = normalize_text(raw)
    assert "бесшовная" in norm
    assert "219х14" in norm
    assert "ТТТ-01.02.04-01" in norm
    assert "град.С" in norm
    assert not norm.startswith("'")
    assert not norm.endswith(",")


def test_normalize_splits_glued_year_truba() -> None:
    raw = (
        "Труба электросварная И2-720х8-К52 ТУ 24.20.21-016-53570464-2020Труба электросварная 720х8"
    )
    assert "2020 или Труба" in normalize_text(raw)


def test_extract_attributes_variants() -> None:
    a1 = extract_attributes(
        "Труба бесшовная группа 1-219-14-К60 с наружным эпоксидным покрытием ТТТ-01.02.04-01"
    )
    assert a1.pipe_kind == "бесшовная"
    assert a1.diameter_mm == 219.0
    assert a1.wall_mm == 14.0
    assert a1.group_no == "1"
    assert a1.strength_class == "К60"
    assert a1.ext_coating is True
    assert a1.int_coating is False

    a2 = extract_attributes("Труба обсадная ОТТМ-114х7,4-Е ГОСТ 632-80 А")
    assert a2.pipe_kind == "обсадная"
    assert a2.diameter_mm == 114.0
    assert a2.wall_mm == 7.4
    assert a2.thread_type == "ОТТМ"
    assert a2.strength_class == "Е"


def test_domain_swap_rule_small_diameter() -> None:
    q = extract_attributes("Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80")
    good = extract_attributes("Труба бесшовная 159х6 09Г2С-В ГОСТ 8732-78, ГОСТ 8731-74")
    bad = extract_attributes("Труба электросварная 820х10 ГОСТ 10704-91 В-09Г2С ГОСТ 10706-76")

    assert sizes_match(q, good) is True
    assert sizes_match(q, bad) is False
    assert attribute_compatibility_score(q, good) > attribute_compatibility_score(q, bad)

    comp = compare_attributes(q, good)
    kind_row = next(r for r in comp if r["Параметр"] == "Тип трубы")
    assert "Допустимая замена" in kind_row["Статус"]
