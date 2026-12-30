# Поиск номенклатур и сопоставление позиций клиента с каталогом поставщика (MVP)

Проект 3 по курсу «Математические основы искусственных нейронных сетей и их системная реализация» (Хисматов Егор, группа ИПО-3).

Реализует:
- загрузку и нормализацию справочника трубной продукции (`2022год_НГП.xlsx`, `2023год_НГП.xlsx`, листы `НГП` и `ОБС, НКТ`) с разбиением строго по **уникальным запросам** без утечек;
- парсер инженерных атрибутов (`тип трубы`, `диаметр × стенка`, `группа`, `класс прочности / сталь`, `резьба`, `покрытия`, `KCV/KCU`) и учёт бизнес-правила замены `электросварная ↔ бесшовная` при `D ≤ 530 мм`;
- сравнение 4 подходов:
  1. `TF-IDF (word + char n-grams)` (лексический baseline),
  2. `RuBERT-tiny2 Bi-Encoder (zero-shot)`,
  3. `Contrastive Bi-Encoder` (`RuBERT-tiny2` + обучаемый PyTorch MLP-адаптер с `InfoNCE / Hard Negatives` и перебором гиперпараметров),
  4. `Hybrid Bi-Encoder + Attribute Reranker` (подбор весов строго на валидации);
- веб-интерфейс на **Streamlit** с одиночным поиском, подсветкой совпавших/отличающихся параметров, пакетной загрузкой `.csv/.xlsx`, выгрузкой результатов и таблицей сравнения моделей;
- автотесты (`pytest`), линтер/форматтер (`ruff`), строгую типизацию (`mypy --strict`), `pre-commit` и GitHub Actions CI.

## Быстрый старт

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Обучение моделей (при наличии сырых данных в `data/raw/`)

```powershell
python -m nomenclature_matcher.pipeline.train
```

### Запуск веб-интерфейса Streamlit

```powershell
streamlit run src/nomenclature_matcher/app/streamlit_app.py
```

## Проверки качества кода

```powershell
ruff check .
ruff format --check .
mypy src
pytest --cov=nomenclature_matcher --cov-report=term-missing
```
