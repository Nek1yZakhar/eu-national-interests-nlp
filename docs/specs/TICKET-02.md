# TICKET-02: Загрузка макроданных и бюджета ЕС (`fetch-macro`)

**Статус**: `pending` · **Автор**: Захар · **Ветка**: `feat/ticket-02-fetch-macro`

---

## 1. Контекст, базовое состояние и цель

- **Базовое состояние**: В [`cli.py`](../../src/eu_interests/cli.py#L26-L33) команда `fetch-macro` вызывает заглушки в [`eurostat.py`](../../src/eu_interests/ingestion/eurostat.py), [`worldbank.py`](../../src/eu_interests/ingestion/worldbank.py) и [`budget.py`](../../src/eu_interests/ingestion/budget.py). Общий HTTP-клиент [`http_client.py`](../../src/eu_interests/ingestion/http_client.py) содержит только docstring. Флаг `--force` в CLI пока отсутствует.
- **Цель**: Реализовать идемпотентную, отказоустойчивую загрузку и нормализацию макроэкономических, демографических, инновационных и бюджетных данных для `FR`, `IE`, `BE`, `AT`, `EE`, `EU27_2020`, `USA`, `CHN`, `RUS` (и всех 27 стран ЕС для весов QMV) из официальных открытых API без ключей.

---

## 2. Форензика данных, точные эндпоинты и RCA

### Выявленные ловушки API (проверено в [`docs/CONTEXT.md`](../CONTEXT.md#L71-L98))
1. **Eurostat `migr_asyappctza`**: передача `applicant=FRST_APP` возвращает пустой результат; корректный код первого прошения об убежище — строго `applicant=FRST`.
2. **Eurostat ВНД (`B5GQ`)**: показатель `B5GQ` отсутствует в `nama_10_gdp`; он публикуется в `nasa_10_nf_tr` (`sector=S1&direct=PAID`). Без пары `B1GQ` + `B5GQ` невозможно измерить искажение ВВП/ВНД Ирландии (`IE`).
3. **Eurostat Греция (`EL` vs `GR`)**: Eurostat `demo_gind` кодирует Грецию как `EL`, а EuropeScope (`TICKET-03`) использует ISO-2 `GR`. Без явного маппинга `EL -> GR` Греция выпадает из расчёта 65% населения QMV.
4. **Eurostat язык метаданных**: всегда добавлять `lang=EN` к запросам Statistics API v1.0.
5. **World Bank API v2**: при ошибке или неверном коде API часто возвращает **HTTP 200** с JSON-объектом `[{"message": [...]}]` вместо массива данных `[metadata, records]`; также ответы могут быть многостраничными (`pages > 1`).

### Точные эндпоинты
- **Eurostat Statistics API v1.0** (`https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{DATASET}?{PARAMS}&lang=EN`):
  1. `demo_find`: `indic_de=TOTFERRT&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2010`
  2. `migr_pop3ctb`: `c_birth=TOTAL&c_birth=FOR&c_birth=NEU27_2020_FOR&c_birth=EU27_2020_FOR&sex=T&age=TOTAL&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&sinceTimePeriod=2015`
  3. `migr_asyappctza`: `applicant=FRST&citizen=TOTAL&sex=T&age=TOTAL&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  4. `rd_e_gerdtot`: `sectperf=TOTAL&unit=PC_GDP&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&geo=US&geo=CN_X_HK&sinceTimePeriod=2010`
  5. `gov_10a_taxag`: `sector=S13_S212&na_item=D2_D5_D91_D61_M_D995&unit=PC_GDP&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2010`
  6. `nasa_10_nf_tr`: `na_item=B1GQ&na_item=B5GQ&unit=CP_MEUR&sector=S1&direct=PAID&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  7. `nama_10_pc`: `unit=CP_PPS_EU27_2020_HAB&na_item=B1GQ&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  8. `demo_gind`: `indic_de=JAN&sinceTimePeriod=2020` (все 27 стран ЕС + `EU27_2020`; маппинг `EL -> GR`)
  9. `isoc_eb_ai`: `size_emp=GE10&nace_r2=C10-S951_X_K&indic_is=E_AI_TANY&unit=PC_ENT&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020`
- **World Bank API v2**:
  `https://api.worldbank.org/v2/country/FRA;IRL;BEL;AUT;EST;EUU;USA;CHN;RUS/indicator/{INDICATOR}?format=json&date=2010:2025&per_page=500`
  Индикаторы: `GB.XPD.RSDV.GD.ZS`, `SP.DYN.TFRT.IN`, `IP.PAT.RESD`, `TX.VAL.TECH.MF.ZS`, `NY.GDP.PCAP.CD` (маппинг `EUU -> EU27_2020`, `FRA -> FR`, `IRL -> IE`, `BEL -> BE`, `AUT -> AT`, `EST -> EE`).
- **Бюджет ЕС Excel (2000–2025)**:
  `https://commission.europa.eu/document/download/9f334bee-d097-4b68-8f93-2225eabeb631_en?filename=eu_budget_spending_and_revenue_2000-2025.xlsx`

---

## 3. Целевая архитектура, контракты и Edge Cases

### Модули и изменения
- [`src/eu_interests/cli.py`](../../src/eu_interests/cli.py): добавить опцию `--force: bool = typer.Option(False, "--force")` в `fetch-macro`, `fetch-votes`, `fetch-corpus` и прокидывать `force` в функции загрузки (`fetch_*(settings, force=force)`).
- [`src/eu_interests/ingestion/http_client.py`](../../src/eu_interests/ingestion/http_client.py):
  - `build_http_client(timeout: float = 30.0) -> httpx.Client` (таймауты `connect=10.0, read=60.0`, User-Agent `eu-national-interests-nlp/0.1`).
  - `fetch_with_retry(...)` с `tenacity` (`stop_after_attempt(5)`, `wait_exponential_jitter(initial=1.0, max=30.0)`, учёт заголовка `Retry-After` на HTTP `429`, ретраи на `429, 502, 503, 504` и сетевые исключения `httpx.TransportError`).
  - `atomic_write_bytes(path: Path, data: bytes)` / `atomic_write_text(path: Path, text: str)` — запись во временный файл `*.tmp` и атомарный `os.replace()` в `try...finally` (удаление осиротевшего `.tmp` при сбое).
- [`src/eu_interests/ingestion/eurostat.py`](../../src/eu_interests/ingestion/eurostat.py):
  - Декодер **JSON-stat 2.0**: декартово декодирование по `id` и `size`, обработка разреженного словаря `value` (ключи — строковые плоские индексы `"0"`, `"1"`, ...; пропуски сохраняются как `None`/пропускаются без падения).
  - Выходы:
    - `outputs/tables/eurostat_macro.csv` (`dataset: str, geo: str, time: str, indicator: str, value: float`)
    - `outputs/tables/eurostat_eu27_population.csv` (`geo: str, time: str, population: int`, с маппингом `EL -> GR`)
- [`src/eu_interests/ingestion/worldbank.py`](../../src/eu_interests/ingestion/worldbank.py):
  - Обработка пагинации (`page <= pages`), проверка API-ошибок при HTTP 200, фильтрация `value is not None`.
  - Выход: `outputs/tables/worldbank_indicators.csv` (`country_iso3: str, geo: str, year: int, indicator: str, value: float`).
- [`src/eu_interests/ingestion/budget.py`](../../src/eu_interests/ingestion/budget.py):
  - Парсинг листов операционного бюджетного сальдо (Operating Budgetary Balance, млн EUR и % ВНД) за 2015–2025 гг. для `FR, IE, BE, AT, EE`. Если `% ВНД` вычисляется из `balance / gni * 100`, применять явную проверку `gni != 0` (иначе `None`).
  - Выход: `outputs/tables/eu_budget_balance.csv` (`geo: str, year: int, operating_balance_meur: float, gni_share_pct: float | None`).
- [`tests/test_eurostat_parser.py`](../../tests/test_eurostat_parser.py) (NEW): юнит-тесты декодера JSON-stat 2.0 (разреженные индексы, `EL -> GR`, пустые ответы), парсера World Bank (HTTP 200 error payload) и парсера бюджета ЕС.

### Edge Cases
- При наличии валидного непустого файла в `data/raw/` и `force=False` сетевой запрос пропускается.
- Неполный `.tmp` файл никогда не подменяет целевой кэш.

---

## 4. Интерактивный чеклист приёмки

- [ ] `uv run pytest tests/test_eurostat_parser.py tests/test_schemas.py` проходит 100%.
- [ ] `uv run python -m eu_interests.cli fetch-macro` загружает реальные данные и создаёт `outputs/tables/eurostat_macro.csv`, `outputs/tables/eurostat_eu27_population.csv`, `outputs/tables/worldbank_indicators.csv`, `outputs/tables/eu_budget_balance.csv`.
- [ ] В `eurostat_eu27_population.csv` присутствуют все 27 стран ЕС (включая `GR`, а не `EL`) за последний доступный год (`2024`/`2025`).
- [ ] Повторный запуск `fetch-macro` без `--force` не делает сетевых запросов (идемпотентность).
- [ ] `uv run ruff check .` проходит без ошибок.
