# Журнал изменений (Changelog)

Все значимые изменения в проекте `eu-national-interests-nlp` фиксируются в этом файле.

## [0.2.1] - 2026-12-01

### Улучшено и добавлено
- **Академический стандарт визуализации (*Political Analysis* / *Nature* / Okabe–Ito)**:
  - `theme.py`: colorblind-safe палитра Okabe–Ito, двойное кодирование (`COUNTRY_LINESTYLES` + `COUNTRY_MARKERS`), редактируемый векторный текст в SVG (`svg.fonttype = "none"`), `pdf.fonttype = 42`, `axes.unicode_minus = True`.
  - `plots.py`: переработаны графики `01`–`06` (`adjustText` для подписей без наложений, backbone $w \ge q_{0.85}$ для графа Совета ЕС, структурные сдвиги Brexit/COVID-19 и инфляционного шока на графике бюджета), добавлены 3 новых графика (`07_nlp_validation`, `08_council_clustermap` в `cividis`, `09_country_parallel_profile`).
- **Документация и витрина**:
  - Создан [docs/FINDINGS.md](FINDINGS.md) с полным русскоязычным разбором гипотез H1/H2, профилей стран, коалиций Совета ЕС и цитат.
  - Переработан `README.md`: добавлены реальные эмпирические метрики, превью графиков и навигация по репозиторию.
  - В `outputs/PERPLEXITY_BRIEF.md` добавлен раздел 7 с описанием CSV-таблиц для самостоятельной генерации графиков.

## [0.2.0] - 2026-11-30

### Добавлено — полный сквозной пайплайн (TICKET-02–TICKET-06)

#### TICKET-02 (`fetch-macro`)
- `http_client.py` — HTTP-клиент с ретраями и атомарным кэшированием
- `eurostat.py` — 9 датасетов JSON-stat 2.0 + население 27 стран ЕС (EL→GR)
- `worldbank.py` — 5 индикаторов Мирового банка
- `budget.py` — бюджет ЕС 2000–2025, операционное сальдо 2015–2025
- Выходные таблицы: `eurostat_macro.csv`, `eurostat_eu27_population.csv`, `worldbank_indicators.csv`, `eu_budget_balance.csv`

#### TICKET-03 (`fetch-votes`)
- `europescope.py` — матрица альянсов Совета ЕС 27×27, ~645 голосований, веса QMV, сплочённость ЕП10 (209 голосований)
- Выходные таблицы: `council_alliances.csv`, `council_country_stats.csv`, `ep10_cohesion.csv`

#### TICKET-04 (`fetch-corpus`)
- `plenary_ep.py` — потоковая выборка 500 речей из архива Zenodo (FR, IE, BE, AT, EE, 4 домена)
- `cellar.py` — SPARQL + XHTML, 115 актов EUR-Lex CELLAR
- Выходные файлы: `plenaryep_subset.jsonl` (500 записей), `cellar_acts.jsonl` (115 записей)

#### TICKET-05 (`embed` / `classify` / `analyze`)
- `embedder.py` — эмбеддинги `microsoft/harrier-oss-v1-0.6b` на CUDA fp16 (615 документов → `embeddings.parquet`, 1.5 МБ)
- `classifier.py` — LLM-разметка через `nvidia/nemotron-3.5-super-vl:free` (OpenRouter, 612 аннотаций)
- `anchors.py`, `clustering.py` — UMAP + HDBSCAN, 4 кластера, 2.44% шума; c-TF-IDF метки
- `stats.py` — корреляции Спирмена (ρ≈0.44–0.49, p<1e-29), Краскел-Уоллис по axis_y (p=3.5e-5), Манн-Уитни + Холм-Бонферрони
- `aggregator.py` — сводные отчёты; H1=partially_supported, H2=supported
- Выходные файлы: `validation_metrics.json`, `summary_report.json`, `country_nlp_profile.csv`, `umap_clusters.csv`, `evidence_quotes.csv`

#### TICKET-06 (`plot`)
- `theme.py`, `plots.py` — 6 публикационных графиков PNG 300 DPI + SVG с русскими подписями и источниками в футере
- `outputs/PERPLEXITY_BRIEF.md` — дайджест исследования с 20 цитатами
- `README.md` обновлён с актуальными эмпирическими метриками

### Тесты
- `pytest` 52/52 тестов пройдено, `ruff check` без ошибок

## [0.1.0] - 2026-11-30

### Добавлено
- Инициализирован базовый каркас репозитория (`TICKET-01`): `pyproject.toml` (`uv` + `pytorch-cu126`), конфигурация `AppSettings` (`config.py`), Pydantic-схемы (`schemas.py`), CLI на базе Typer (`cli.py`) со стабами модулей, многоуровневые правила и комплект русскоязычной документации.
