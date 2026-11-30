# TICKET-04: Загрузка реальных текстовых корпусов (`fetch-corpus`)

**Статус**: `pending` · **Автор**: Захар · **Ветка**: `feat/ticket-04-fetch-corpus`

---

## 1. Контекст, базовое состояние и цель

- **Базовое состояние**: В [`plenary_ep.py`](../../src/eu_interests/ingestion/plenary_ep.py) и [`cellar.py`](../../src/eu_interests/ingestion/cellar.py) находятся заглушки. Схема [`CorpusDocument`](../../src/eu_interests/schemas.py#L39-L51) уже определена.
- **Цель**: Сформировать реальный двуслойный корпус текстов (без единого мока):
  1. `plenary_ep`: 400–500 стратифицированных речей депутатов ЕП (2019–2026, $\ge 80$ слов) для `FR, IE, BE, AT, EE` (~80–100 на страну).
  2. `cellar_eu_law`: 100–120 законодательных и программных актов ЕС с `2020-01-01` из EUR-Lex CELLAR.

---

## 2. Форензика данных, точные эндпоинты и RCA

### Слой 1: PlenaryEP v2 (Zenodo, CC BY 4.0)
- **Прямая ссылка**: `https://zenodo.org/api/records/24506727/files/plenaryep_26-10-20.jsonl.zip/content` (426.4 MB).
- **Резерв**: `RJuro/eu_debates` (HuggingFace) или EP REST API v2 (`<= 500 req / 5 min`).
- **Риск памяти**: Загрузка всего zip в RAM приведёт к переполнению памяти. Обязательны потоковое скачивание на диск (`data/raw/plenaryep_26-10-20.jsonl.zip` через `atomic_write_*`), затем потоковое чтение через `zipfile.ZipFile.open()` построчно и `schema_probe` на первой строке (логирование реальных ключей JSON).

### Слой 2: EUR-Lex CELLAR (SPARQL + XHTML)
- **Запрещено**: скрейпить `eur-lex.europa.eu` (WAF JS-защита возвращает HTTP 202).
- **SPARQL-эндпоинт**: `https://publications.europa.eu/webapi/rdf/sparql` (точная формула запроса зафиксирована в [`docs/CONTEXT.md`](../CONTEXT.md#L39-L59)).
- **Полный текст**: `GET https://publications.europa.eu/resource/celex/{CELEX}` с заголовками `Accept: application/xhtml+xml` и `Accept-Language: eng`.

---

## 3. Целевая архитектура, контракты и Edge Cases

### Стратификация и детерминированное сэмплирование (`plenary_ep.py`)
- Сигнатура: `fetch_plenary_speeches(settings: AppSettings, force: bool = False) -> str`.
- **Нормализация даты**: приводить `date` к ISO-8601 `YYYY-MM-DD`, фильтровать `>= "2019-01-01"`.
- **Тематические домены (`domain_hint`)** — ключевые слова (case-insensitive):
  - `tech_regulation_ai`: `artificial intelligence|digital|cyber|data act|gdpr|platform|semiconductor|algorithm|ai act|dma|dsa`
  - `migration_demography_identity`: `migration|asylum|border|schengen|frontex|refugee|demograph|birth|integration`
  - `economy_tax_competitiveness`: `tax|corporate tax|single market|competitiveness|budget|fiscal|inflation|subsid|state aid|capital market`
  - `sovereignty_institutions_foreign`: `sovereignty|strategic autonomy|china|united states|russia|defence|treaty|veto|subsidiarity|enlargement`
- **Reservoir Sampling (`RANDOM_SEED=42`)**: Для каждой пары `(country, domain_hint)` (5 стран × 4 домена = 20 страт) поддерживать резервуар размера `25` (итого до `500` речей, `~100` на страну) с `random.Random(settings.random_seed)` — это гарантирует $O(1)$ память и отсутствие временного перекоса.
- Выход: `data/raw/plenaryep_subset.jsonl` (валидация каждой строки через `CorpusDocument`).

### Извлечение актов ЕС (`cellar.py`)
- Сигнатура: `fetch_cellar_acts(settings: AppSettings, force: bool = False) -> str`.
- Запрос до `262` кандидатов через SPARQL, отбор первых `100–120` актов с валидным английским XHTML (троттлинг `0.2s` между запросами, пропуск `404`/`406`/PDF-only с логированием).
- Очистка `BeautifulSoup(html, "lxml")`: удаление `<script>/<style>`, извлечение заголовка и преамбулы/рециталов (первые `2 500–4 000` символов чистого текста; fallback на `<p>` блоки при нестандартной разметке).
- Значение `CorpusDocument.country = "EU27_2020"`, `source = "cellar_eu_law"`.
- Выход: `data/raw/cellar_acts.jsonl` (100% валидация `CorpusDocument`).
- Оба парсера обязаны использовать `try...finally` для закрытия `ZipFile` и `httpx.Client`.

### Тесты
- [`tests/test_corpus_parsers.py`](../../tests/test_corpus_parsers.py) (NEW): оффлайн-тесты `schema_probe`, детерминированного reservoir sampling по 4 доменам, парсинга SPARQL JSON и XHTML рециталов, валидации `CorpusDocument`.

---

## 4. Интерактивный чеклист приёмки

- [ ] `uv run pytest tests/test_corpus_parsers.py tests/test_schemas.py` проходит 100%.
- [ ] `uv run python -m eu_interests.cli fetch-corpus` создаёт `data/raw/plenaryep_subset.jsonl` (400–500 записей) и `data/raw/cellar_acts.jsonl` (100–120 записей).
- [ ] Все 5 стран (`FR, IE, BE, AT, EE`) представлены сбалансированно (~80–100 речей на страну), все даты в формате `YYYY-MM-DD`, `word_count >= 80`.
- [ ] `uv run ruff check .` проходит без ошибок.
