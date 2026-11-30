# Состояние проекта и дорожная карта (`eu-national-interests-nlp`)

**Автор**: Захар  
**Текущий этап**: `TICKET-01` (Базовый каркас репозитория)

## Активный тикет

### `TICKET-01` — Каркас, конфигурация, схемы, CLI и документация
- **Статус**: `done`
- **Состав работ**: `pyproject.toml` (`uv` + `pytorch-cu126`), `.env.example`, `.gitignore`, `LICENSE`, `AGENTS.md`, `.agents/rules/*`, `docs/*`, `README.md`, `src/eu_interests/{config,schemas,cli}.py`, стабы модулей, `tests/test_schemas.py`.
- **Критерий готовности**: `uv sync` устанавливает PyTorch CUDA, `uv run pytest` (4/4) и `uv run ruff check .` проходят без ошибок, `uv run python -m eu_interests.cli --help` выводит все 8 команд, `torch.cuda.is_available()` возвращает `True`.

---

## Запланированные тикеты

### `TICKET-02` — Загрузка макроданных и бюджета ЕС (`fetch-macro`)
- **Статус**: `pending` · **Спецификация**: [TICKET-02.md](specs/TICKET-02.md)
- **Состав работ**: `http_client.py`, `eurostat.py` (9 датасетов JSON-stat 2.0 + население 27 стран ЕС для QMV), `worldbank.py` (5 индикаторов), `budget.py` (Excel-отчёт Еврокомиссии 2000–2025, операционное сальдо за 2015–2025).
- **Критерий готовности**: Сырые файлы атомарно кэшируются в `data/raw/`, нормализованные таблицы выгружены в `outputs/tables/`, тесты `tests/test_eurostat_parser.py` проходят.

### `TICKET-03` — Голосования и коалиции (`fetch-votes`)
- **Статус**: `pending` · **Спецификация**: [TICKET-03.md](specs/TICKET-03.md)
- **Состав работ**: `europescope.py` (сводка Совета ЕС, матрица альянсов 27×27, статистика по странам, пагинированные голосования, CSV ЕП 10-го созыва, расчёт весов QMV 55% государств / 65% населения).
- **Критерий готовности**: Построены таблицы коалиционных сетей Совета ЕС и сплочённости делегаций ЕП10 без пропущенных кодов стран (включая `EL -> GR`).

### `TICKET-04` — Загрузка текстовых корпусов (`fetch-corpus`)
- **Статус**: `pending` · **Спецификация**: [TICKET-04.md](specs/TICKET-04.md)
- **Состав работ**: `plenary_ep.py` (потоковое чтение архива Zenodo + `schema_probe` + стратифицированная выборка 400–500 речей по 4 доменам для `FR, IE, BE, AT, EE`) и `cellar.py` (SPARQL-запрос + извлечение преамбул и рециталов 100–120 актов ЕС в XHTML).
- **Критерий готовности**: `data/raw/plenaryep_subset.jsonl` и `data/raw/cellar_acts.jsonl` на 100% проходят валидацию `CorpusDocument`.

### `TICKET-05` — CUDA-эмбеддинги, LLM-разметка и статистическая валидация (`embed`, `classify`, `analyze`)
- **Статус**: `pending` · **Спецификация**: [TICKET-05.md](specs/TICKET-05.md)
- **Состав работ**: `embedder.py` (эмбеддинги `Harrier-0.6B` строго на CUDA + `embeddings.parquet`), `classifier.py` (OpenRouter API / опциональный Ollama + `AnnotationRecord` в `llm_annotations_raw.jsonl`), `anchors.py`, `clustering.py` (UMAP + HDBSCAN + c-TF-IDF), `stats.py` (корреляции Спирмена/Пирсона, 1 000 бутстрап-ДИ, Краскел–Уоллис / Манн–Уитни + Холм–Бонферрони), `aggregator.py`.
- **Критерий готовности**: Сформированы `outputs/validation_metrics.json`, `outputs/summary_report.json`, `outputs/tables/evidence_quotes.csv` и проходят тесты `tests/test_anchors_stats.py`.

### `TICKET-06` — Публикационные графики и витрина GitHub (`plot`)
- **Статус**: `pending` · **Спецификация**: [TICKET-06.md](specs/TICKET-06.md)
- **Состав работ**: `theme.py` и `plots.py` — генерация 6 графиков `01`..`06` в `outputs/figures/` (PNG 300 DPI + SVG, русские подписи, источники в футере), сборка `outputs/PERPLEXITY_BRIEF.md` и обновление таблицы эмпирических результатов в `README.md`.
- **Критерий готовности**: Все 6 пар PNG+SVG отрисованы корректно, сформирован `outputs/PERPLEXITY_BRIEF.md`, а `README.md` содержит актуальные вычисленные метрики.
