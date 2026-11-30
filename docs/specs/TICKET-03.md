# TICKET-03: Голосования Совета ЕС и Европарламента (`fetch-votes`)

**Статус**: `pending` · **Автор**: Захар · **Ветка**: `feat/ticket-03-fetch-votes`

---

## 1. Контекст, базовое состояние и цель

- **Базовое состояние**: В [`europescope.py`](../../src/eu_interests/ingestion/europescope.py) находится заглушка. Сервис `data.consilium.europa.eu` закрыт, а `cadmus.eui.eu` возвращает HTTP 403.
- **Цель**: Загрузить реальные данные голосований Совета ЕС и Европарламента 10-го созыва из EuropeScope Open API (`ODC-By`, без ключа), рассчитать матрицу коалиций, статистику по странам и веса квалифицированного большинства (QMV).

---

## 2. Форензика данных, точные эндпоинты и RCA

### Эндпоинты EuropeScope Open API
- `GET https://api.europescope.eu/v1/council/summary`
- `GET https://api.europescope.eu/v1/council/alliances` (матрица согласия 27×27)
- `GET https://api.europescope.eu/v1/countries/{CODE}/council` (`CODE` из `FR, IE, BE, AT, EE`)
- `GET https://api.europescope.eu/v1/council/votes?limit=100&offset=0` (пагинация до пустой страницы или `offset >= total`)
- CSV ЕП 10-го созыва: `https://api.europescope.eu/v1/{countries,members,votes,positions,topic-votes,groups}.csv`
- **Резервные источники** (при недоступности EuropeScope, согласно [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md#L70-L72)):
  `https://api.github.com/repos/HowTheyVote/data/releases/latest`, `https://openrcv.eu/daten/votes.csv`, `https://openrcv.eu/daten/member_votes.csv`.

### Зависимость от `TICKET-02`
- Для расчёта 65% доли населения QMV используется [`outputs/tables/eurostat_eu27_population.csv`](../../outputs/tables/eurostat_eu27_population.csv) (создаётся в `TICKET-02`, код Греции уже нормализован в `GR`). Если файл отсутствует, `fetch-votes` должен падать с понятным `FileNotFoundError("Run 'eu-interests fetch-macro' first to generate eurostat_eu27_population.csv")`.

---

## 3. Целевая архитектура, контракты и Edge Cases

### Модули и формулы
- [`src/eu_interests/ingestion/europescope.py`](../../src/eu_interests/ingestion/europescope.py):
  - Сигнатура: `fetch_votes_and_coalitions(settings: AppSettings, force: bool = False) -> str`.
  - Кэширование сырых JSON/CSV в `data/raw/europescope/` через `atomic_write_*` из `http_client.py` с паузой/троттлингом при пагинации (`/v1/council/votes`).
  - **Математика QMV** (статья 16(4) TEU):
    - Порог государств: $\ge 55\%$ ($\lceil 0.55 \times 27 \rceil = 15$ государств).
    - Порог населения: $\text{pop\_share}_c = \frac{\text{pop}_c}{\sum_{i \in EU27} \text{pop}_i} \times 100$ (явная проверка $\sum \text{pop}_i > 0$, иначе `ValueError`). Порог прохождения $\ge 65\%$.
    - Выбирается последний доступный полный год в `eurostat_eu27_population.csv`.
  - **Сплочённость делегаций ЕП10 (Agreement Index, AI)**:
    $$\text{AI} = \frac{\max(Y, N, A) - \frac{1}{2}(Y + N + A - \max(Y, N, A))}{Y + N + A}$$
    где $Y, N, A$ — голоса *За / Против / Воздержался* депутатов национальной делегации в конкретном голосовании (строго при $Y + N + A > 0$; голосования с $0$ участников пропускаются). Усредняется по всем голосованиям страны.
- **Выходы в `outputs/tables/`**:
  - `council_alliances.csv` (`country_a: str, country_b: str, agreement_rate: float, shared_votes: int`)
  - `council_country_stats.csv` (`geo: str, total_votes: int, with_majority_pct: float, against_pct: float, abstain_pct: float, qmv_pop_share_pct: float`)
  - `ep10_cohesion.csv` (`geo: str, mep_count: int, votes_analyzed: int, mean_agreement_index: float`)
- [`tests/test_votes_qmv.py`](../../tests/test_votes_qmv.py) (NEW): юнит-тесты расчёта QMV (проверка 27 стран, сумма весов $= 100\%$, защита от `total_pop == 0`), расчёта Agreement Index (включая случай `0` голосов) и ошибки при отсутствии `eurostat_eu27_population.csv`.

---

## 4. Интерактивный чеклист приёмки

- [ ] `uv run pytest tests/test_votes_qmv.py tests/test_schemas.py` проходит 100%.
- [ ] `uv run python -m eu_interests.cli fetch-votes` загружает реальные данные Совета ЕС и ЕП10 и создаёт все 3 CSV в `outputs/tables/`.
- [ ] В `council_country_stats.csv` сумма `qmv_pop_share_pct` по 27 странам ЕС равна `100.0 ± 0.1%`, присутствуют `FR, IE, BE, AT, EE`.
- [ ] `uv run ruff check .` проходит без ошибок.
