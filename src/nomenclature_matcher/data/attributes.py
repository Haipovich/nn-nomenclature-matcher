"""Нормализация наименований МТР, парсинг инженерных атрибутов и бизнес-правил замены."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Шаблоны извлечения ключевых параметров трубной продукции.
SIZE_XS_RE = re.compile(r"(?<!\d)(\d{2,4}(?:[.,]\d{1,2})?)\s*х\s*(\d{1,2}(?:[.,]\d{1,2})?)(?!\d)")
SIZE_DASH_RE = re.compile(
    r"(?:группа|тип)\s*\d\s*-\s*(\d{2,4}(?:[.,]\d{1,2})?)\s*-\s*(\d{1,2}(?:[.,]\d{1,2})?)",
    re.IGNORECASE,
)
GROUP_RE = re.compile(
    r"(?:группа|тип)\s*([1-4])|\bИ([1-4])-|-([1-4])\s*-?\s*ТУ\b",
    re.IGNORECASE,
)
STRENGTH_K_RE = re.compile(r"\b[КK](\d{2})\b", re.IGNORECASE)
STRENGTH_CASING_RE = re.compile(
    r"(?:ОТТМ|ОТТГ|ОТБТ|БТС|НКТ)?[\s\-]*\d{2,4}(?:[.,]\d+)?\s*х\s*\d{1,2}(?:[.,]\d+)?"
    r"\s*[-–]\s*([ДЕКЛМР][сc]?)\b",
    re.IGNORECASE,
)
EXCLUDED_STEEL_RE = re.compile(r"\(\s*исключая[^)]*\)", re.IGNORECASE)
STEEL_GRADE_RE = re.compile(
    r"\b(10Г2ФБЮ|09Г2С|17Г1С|13ХФА|08Х18Н10Т|20А|20К|20Ф|15Х5М)\b",
    re.IGNORECASE,
)
THREAD_RE = re.compile(r"\b(ОТТМ|ОТТГ|ОТБТ|БТС)\b", re.IGNORECASE)
EXT_COAT_RE = re.compile(r"наружн|51164|нпэп|60н3|60нпн|полиэтилен|полимерн|эпоксид", re.IGNORECASE)
INT_COAT_RE = re.compile(r"внутренн|стандарт[\s\-]*80", re.IGNORECASE)
IMPACT_RE = re.compile(r"\bkcv\b|\bkcu\b|ударн\w*\s+вязкост", re.IGNORECASE)

# Очистка артефактов ввода.
CODE_GAP_RE = re.compile(r"(ТТТ-\d{2}\.\d{2})\s+(\.\d{2}-\d{2})", re.IGNORECASE)
GLUED_YEAR_TRUBA_RE = re.compile(r"(\d{4})(Труба\b)")
DIM_SEP_RE = re.compile(r"(\d)\s*[xXхХ*×]\s*(\d)")


def normalize_text(text: str) -> str:
    """Канонизирует строку наименования МТР или предложения замены."""
    s = str(text).strip()
    s = s.replace("\r", " ").replace("\n", " ")
    s = s.lstrip("'\"` ").strip()
    # Исправление типичных разрывов и опечаток из Excel.
    s = CODE_GAP_RE.sub(r"\1\2", s)
    s = re.sub(r"гра\s+д\.С", "град.С", s, flags=re.IGNORECASE)
    s = re.sub(r"ТТТ\s*[^\w\d\s]\s*01\.02", "ТТТ-01.02", s, flags=re.IGNORECASE)
    s = GLUED_YEAR_TRUBA_RE.sub(r"\1 или \2", s)
    # Унификация сокращений.
    s = re.sub(r"\bб/ш\b", "бесшовная", s, flags=re.IGNORECASE)
    s = re.sub(r"\bэ/с\b", "электросварная", s, flags=re.IGNORECASE)
    s = re.sub(r"\bэ/св\b", "электросварная", s, flags=re.IGNORECASE)
    # Унификация разделителя типоразмера DхS.
    s = DIM_SEP_RE.sub(r"\1х\2", s)
    # Удаление хвостовых пустых запятых и лишних пробелов.
    s = re.sub(r"(\s*,\s*){2,}", ", ", s)
    s = re.sub(r"[\s,;]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _parse_float(value: str) -> float | None:
    try:
        return float(value.replace(",", "."))
    except ValueError:
        return None


def _extract_pipe_kind(lower: str) -> str:
    if "нкт" in lower:
        return "нкт"
    if "обсадн" in lower:
        return "обсадная"
    if "бесшовн" in lower or "б/ш" in lower:
        return "бесшовная"
    if "электросвар" in lower or "э/с" in lower:
        return "электросварная"
    return ""


@dataclass(frozen=True)
class PipeAttributes:
    """Структурированные инженерные параметры трубной позиции."""

    pipe_kind: str = ""
    diameter_mm: float | None = None
    wall_mm: float | None = None
    group_no: str = ""
    strength_class: str = ""
    steel_grade: str = ""
    thread_type: str = ""
    ext_coating: bool = False
    int_coating: bool = False
    has_impact_req: bool = False


def extract_attributes(text: str) -> PipeAttributes:
    """Извлекает ключевые технические параметры из нормализованной или сырой строки."""
    norm = normalize_text(text)
    lower = norm.lower()

    pipe_kind = _extract_pipe_kind(lower)

    diameter: float | None = None
    wall: float | None = None
    m_size = SIZE_XS_RE.search(norm) or SIZE_DASH_RE.search(norm)
    if m_size:
        diameter = _parse_float(m_size.group(1))
        wall = _parse_float(m_size.group(2))

    group_no = ""
    m_grp = GROUP_RE.search(norm)
    if m_grp:
        group_no = m_grp.group(1) or m_grp.group(2) or m_grp.group(3) or ""

    strength_class = ""
    m_k = STRENGTH_K_RE.search(norm)
    if m_k:
        strength_class = f"К{m_k.group(1)}"
    else:
        m_c = STRENGTH_CASING_RE.search(norm)
        if m_c:
            strength_class = m_c.group(1).upper().replace("С", "").replace("C", "")

    # Удаляем скобки вида «(исключая марку стали 09Г2С...)», чтобы не извлечь запрещённую сталь.
    steel_clean = EXCLUDED_STEEL_RE.sub(" ", norm)
    m_steel = STEEL_GRADE_RE.search(steel_clean)
    steel_grade = m_steel.group(1).upper() if m_steel else ""

    m_thr = THREAD_RE.search(norm)
    thread_type = m_thr.group(1).upper() if m_thr else ""

    return PipeAttributes(
        pipe_kind=pipe_kind,
        diameter_mm=diameter,
        wall_mm=wall,
        group_no=group_no,
        strength_class=strength_class,
        steel_grade=steel_grade,
        thread_type=thread_type,
        ext_coating=bool(EXT_COAT_RE.search(norm)),
        int_coating=bool(INT_COAT_RE.search(norm)),
        has_impact_req=bool(IMPACT_RE.search(norm)),
    )


def sizes_match(q: PipeAttributes, c: PipeAttributes, wall_tol: float = 0.15) -> bool:
    """Проверяет совпадение диаметра и толщины стенки с малым допуском."""
    if q.diameter_mm is None or c.diameter_mm is None:
        return False
    if q.wall_mm is None or c.wall_mm is None:
        return False
    return abs(q.diameter_mm - c.diameter_mm) < 0.25 and abs(q.wall_mm - c.wall_mm) <= wall_tol


def _is_domain_allowed_kind_swap(q: PipeAttributes, c: PipeAttributes) -> bool:
    """Бизнес-правило: для диаметров ≤ 530 мм э/с труба может заменяться на бесшовную."""
    if {q.pipe_kind, c.pipe_kind} != {"электросварная", "бесшовная"}:
        return False
    if q.diameter_mm is not None and q.diameter_mm <= 530.0:
        return True
    # В 2022–2023 встречаются и обратные замены на 530–630 мм для труб НГП.
    return q.pipe_kind == "бесшовная" and q.diameter_mm is not None and q.diameter_mm >= 530.0


def attribute_compatibility_score(q: PipeAttributes, c: PipeAttributes) -> float:
    """Вычисляет инженерную совместимость пары запрос-каталог в диапазоне [-1.0, 1.0]."""
    score = 0.0

    # 1. Диаметр и толщина стенки (главный инженерный признак).
    if q.diameter_mm is not None and c.diameter_mm is not None:
        if abs(q.diameter_mm - c.diameter_mm) < 0.25:
            score += 0.35
        else:
            score -= 0.55

    if q.wall_mm is not None and c.wall_mm is not None:
        diff = abs(q.wall_mm - c.wall_mm)
        if diff <= 0.15:
            score += 0.25
        elif diff <= 1.0:
            score -= 0.15
        else:
            score -= 0.35

    # 2. Тип трубы с учётом бизнес-правила замены э/с ↔ бесшовная.
    if q.pipe_kind and c.pipe_kind:
        if q.pipe_kind == c.pipe_kind:
            score += 0.12
        elif _is_domain_allowed_kind_swap(q, c):
            score += 0.04
        elif {q.pipe_kind, c.pipe_kind} & {"нкт", "обсадная"}:
            score -= 0.40
        else:
            score -= 0.08

    # 3. Группа, класс прочности, резьба.
    if q.group_no and c.group_no:
        score += 0.10 if q.group_no == c.group_no else -0.14
    if q.strength_class and c.strength_class:
        score += 0.10 if q.strength_class == c.strength_class else -0.12
    if q.thread_type and c.thread_type:
        score += 0.08 if q.thread_type == c.thread_type else -0.15

    # 4. Покрытия и требования по ударной вязкости.
    score += 0.05 if q.ext_coating == c.ext_coating else -0.09
    score += 0.05 if q.int_coating == c.int_coating else -0.10
    score += 0.03 if q.has_impact_req == c.has_impact_req else -0.06

    return float(max(-1.0, min(1.0, score)))


def _fmt_dim(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:g}"


def _fmt_bool(val: bool) -> str:
    return "Да" if val else "Нет"


def compare_attributes(q: PipeAttributes, c: PipeAttributes) -> list[dict[str, str]]:
    """Формирует таблицу сравнения инженерных параметров для отображения в UI."""
    if not q.pipe_kind and not c.pipe_kind:
        kind_status = "—"
    elif q.pipe_kind == c.pipe_kind:
        kind_status = "✅ Совпадает"
    elif _is_domain_allowed_kind_swap(q, c):
        kind_status = "🔄 Допустимая замена"
    else:
        kind_status = "⚠️ Отличается"

    q_ds = f"{_fmt_dim(q.diameter_mm)}×{_fmt_dim(q.wall_mm)}"
    c_ds = f"{_fmt_dim(c.diameter_mm)}×{_fmt_dim(c.wall_mm)}"
    if q.diameter_mm is None or c.diameter_mm is None:
        ds_status = "—"
    elif sizes_match(q, c):
        ds_status = "✅ Совпадает"
    else:
        ds_status = "⚠️ Отличается"

    def _str_status(a: str, b: str) -> str:
        if not a and not b:
            return "—"
        return "✅ Совпадает" if a == b else "⚠️ Отличается"

    return [
        {
            "Параметр": "Тип трубы",
            "Запрос клиента": q.pipe_kind or "—",
            "Кандидат поставщика": c.pipe_kind or "—",
            "Статус": kind_status,
        },
        {
            "Параметр": "Диаметр × стенка, мм",
            "Запрос клиента": q_ds,
            "Кандидат поставщика": c_ds,
            "Статус": ds_status,
        },
        {
            "Параметр": "Группа качества",
            "Запрос клиента": q.group_no or "—",
            "Кандидат поставщика": c.group_no or "—",
            "Статус": _str_status(q.group_no, c.group_no),
        },
        {
            "Параметр": "Класс прочности",
            "Запрос клиента": q.strength_class or "—",
            "Кандидат поставщика": c.strength_class or "—",
            "Статус": _str_status(q.strength_class, c.strength_class),
        },
        {
            "Параметр": "Марка стали",
            "Запрос клиента": q.steel_grade or "—",
            "Кандидат поставщика": c.steel_grade or "—",
            "Статус": _str_status(q.steel_grade, c.steel_grade),
        },
        {
            "Параметр": "Тип резьбы",
            "Запрос клиента": q.thread_type or "—",
            "Кандидат поставщика": c.thread_type or "—",
            "Статус": _str_status(q.thread_type, c.thread_type),
        },
        {
            "Параметр": "Наружное покрытие",
            "Запрос клиента": _fmt_bool(q.ext_coating),
            "Кандидат поставщика": _fmt_bool(c.ext_coating),
            "Статус": "✅ Совпадает" if q.ext_coating == c.ext_coating else "⚠️ Отличается",
        },
        {
            "Параметр": "Внутреннее покрытие",
            "Запрос клиента": _fmt_bool(q.int_coating),
            "Кандидат поставщика": _fmt_bool(c.int_coating),
            "Статус": "✅ Совпадает" if q.int_coating == c.int_coating else "⚠️ Отличается",
        },
        {
            "Параметр": "Требования KCV/KCU",
            "Запрос клиента": _fmt_bool(q.has_impact_req),
            "Кандидат поставщика": _fmt_bool(c.has_impact_req),
            "Статус": "✅ Совпадает" if q.has_impact_req == c.has_impact_req else "⚠️ Отличается",
        },
    ]
