# TICKET-06: Публикационные графики и витрина GitHub (`plot`)

**Статус**: `pending` · **Автор**: Захар · **Ветка**: `feat/ticket-06-plot-readme`

---

## 1. Контекст, базовое состояние и цель

- **Базовое состояние**: В [`theme.py`](../../src/eu_interests/viz/theme.py) и [`plots.py`](../../src/eu_interests/viz/plots.py) находятся заглушки. В [`README.md`](../../README.md#L118-L125) уже зафиксирован канон имён 6 графиков.
- **Цель**: Реализовать единую академическую тему оформления, отрисовать все 6 графиков (`300 DPI PNG` + `SVG`) с русскими подписями и обновить таблицу эмпирических результатов в `README.md` для агента Perplexity и читателей GitHub.

---

## 2. Форензика данных, маппинг таблиц и RCA

1. **Единый канон имён**: Имена файлов строго соответствуют [`README.md`](../../README.md#L120-L125).
2. **Кириллица в headless Matplotlib/SVG**: Без явной фиксации шрифта `DejaVu Sans` / `Liberation Sans` русские подписи в SVG и PNG могут превратиться в квадраты (`tofu`).
3. **Разделение ответственности**: Команда `cli.py plot` должна **только** генерировать файлы в `outputs/figures/` и не должна программно перезаписывать `README.md` (чтобы не затереть ручной текст); обновление таблицы результатов в `README.md` выполняется отдельно после верификации `summary_report.json`.

---

## 3. Целевая архитектура, контракты и Edge Cases

### Тема (`src/eu_interests/viz/theme.py`)
- Светлый фон (`#FFFFFF`), сетка `#E5E7EB`, шрифт `DejaVu Sans`, единая палитра стран:
  `FR: #2563EB`, `BE: #7C3AED`, `IE: #059669`, `EE: #0891B2`, `AT: #DC2626`, `EU27_2020: #4B5563`, `USA: #1D4ED8`, `CHN: #B91C1C`, `RUS: #92400E`.
- Единый хелпер `add_source_footer(fig, text)` для подписи источников в нижней части каждого графика.

### Маппинг 6 графиков (`src/eu_interests/viz/plots.py`)
1. `01_discursive_axes_scatter.{png,svg}` — Точечная диаграмма стран и актов CELLAR по осям X/Y (из `country_nlp_profile.csv` + `summary_report.json`) с 95% бутстрап-ДИ.
2. `02_umap_clusters.{png,svg}` — 2D UMAP-карта дискурсивных кластеров HDBSCAN с подписями c-TF-IDF (из `umap_clusters.csv`).
3. `03_council_coalitions_network.{png,svg}` — Граф коалиций Совета ЕС (27×27, NetworkX) с выделением `FR, IE, BE, AT, EE` и весов QMV (из `council_alliances.csv` и `council_country_stats.csv`).
4. `04_eu_budget_net_balances.{png,svg}` — Динамика чистого операционного сальдо бюджета ЕС за 2015–2025 гг. (из `eu_budget_balance.csv`).
5. `05_demography_migration_replacement.{png,svg}` — СКР (`demo_find`) vs. доля рождённых за рубежом (`migr_pop3ctb`) и прошения об убежище (`migr_asyappctza`) из `eurostat_macro.csv`.
6. `06_tech_tax_paradox.{png,svg}` — НИОКР (% ВВП) и искажение ВВП/ВНД (`B1GQ` vs `B5GQ` для `IE`) в сравнении `FR/IE/BE/AT/EE` с `EU27_2020`, `USA, CHN, RUS` (из `eurostat_macro.csv` и `worldbank_indicators.csv`).

### Дайджест для Perplexity (`outputs/PERPLEXITY_BRIEF.md`)
- Отдельная функция / шаг после генерации графиков собирает компактный Markdown-брифинг `outputs/PERPLEXITY_BRIEF.md` на русском языке из `outputs/summary_report.json`, `outputs/validation_metrics.json`, ключевых таблиц `outputs/tables/*.csv` и `outputs/tables/evidence_quotes.csv`:
  - Итоги проверки гипотез **H1** и **H2** (с точными p-value, Спирменом/Пирсоном и 95% бутстрап-ДИ).
  - Сводка макропоказателей и весов QMV / коалиций Совета ЕС для `FR, IE, BE, AT, EE` и `EU27_2020`, `USA, CHN, RUS`.
  - 15–20 репрезентативных дословных цитат политиков ЕП и актов CELLAR с `doc_id`, страной, датой и оценками осей.

### Тесты
- [`tests/test_plots_smoke.py`](../../tests/test_plots_smoke.py) (NEW): проверка инициализации темы, генерации непустых PNG + SVG и сборки `PERPLEXITY_BRIEF.md` (на синтетических минимальных фикстурах только в `tests/`).

---

## 4. Интерактивный чеклист приёмки

- [ ] `uv run pytest` (включая `tests/test_plots_smoke.py`) проходит 100%.
- [ ] `uv run python -m eu_interests.cli plot` создаёт все 12 файлов (6 PNG 300 DPI + 6 SVG) в `outputs/figures/` без предупреждений о шрифтах.
- [ ] Сформирован `outputs/PERPLEXITY_BRIEF.md` с реальными метриками и 15–20 цитатами с `doc_id`.
- [ ] Таблица эмпирических результатов в `README.md` заполнена точными числами из `outputs/summary_report.json` и `outputs/tables/*.csv`.
- [ ] `uv run ruff check .` проходит без ошибок.
