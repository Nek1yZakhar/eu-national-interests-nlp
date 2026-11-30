# Исследование национальных интересов в ЕС (`eu-national-interests-nlp`)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-управление%20зависимостями-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![CUDA](https://img.shields.io/badge/CUDA-PyTorch%20cu126-76B900?logo=nvidia&logoColor=white)](https://pytorch.org/)
[![Лицензия: MIT](https://img.shields.io/badge/Лицензия-MIT-yellow.svg)](LICENSE)

> **Аннотация**: `eu-national-interests-nlp` — полностью воспроизводимый количественный и NLP-пайплайн для анализа национальных интересов пяти государств-членов ЕС (**Франция, Ирландия, Бельгия, Австрия, Эстония**), агрегата `EU27_2020` и внешних ориентиров (`USA`, `CHN`, `RUS`). Проект объединяет законодательство ЕС (EUR-Lex CELLAR, `115` актов 2020–2026), стенограммы выступлений в Европарламенте (PlenaryEP v2, `500` речей), голосования в Совете ЕС (`645` актов) и ЕП 10-го созыва (`209` голосований), макроэкономическую и демографическую статистику Eurostat/World Bank, а также официальный бюджет ЕС (2000–2025).

---

## Навигация по репозиторию

| Документ / Раздел | Назначение |
| :--- | :--- |
| [docs/FINDINGS.md](docs/FINDINGS.md) | **Ключевые выводы исследования** (на русском, готово для доклада и статьи) |
| [outputs/PERPLEXITY_BRIEF.md](outputs/PERPLEXITY_BRIEF.md) | Аналитический дайджест с 20 дословными цитатами и описанием CSV-таблиц |
| [docs/STATE.md](docs/STATE.md) | Текущий статус тикетов (`TICKET-01`–`TICKET-06` выполнены) |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Журнал изменений и релизов (`v0.2.1`) |
| [docs/CONTEXT.md](docs/CONTEXT.md) | Схемы данных, формулы и методологические контракты |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Архитектура модулей и потоки данных |
| [outputs/tables/](outputs/tables/) | Нормализованные CSV-таблицы (Eurostat, World Bank, Бюджет ЕС, Совет ЕС, ЕП10, NLP) |
| [outputs/figures/](outputs/figures/) | 9 публикационных графиков (`300 DPI PNG` + векторные `SVG` в палитре Okabe–Ito) |

---

## Цель исследования и гипотезы (H1 / H2)

Проект подготовлен к научному докладу в ИГУ (направление «Международные отношения») и операционализирует расхождение национальных интересов внутри Европейского союза на пересечении дискурсивного (NLP), институционального (Совет ЕС / Европарламент / QMV) и макроэкономического (бюджет ЕС, НИОКР, ИИ, демография) измерений.

- **H1 (Регуляторная сверхдержава vs. Инновационный рост)** — **`partially_supported`**: Законодательные акты ЕС (`CELLAR`, ось X = `+0.621`) сильно смещены в регуляторный полюс, однако в речах депутатов ЕП различия между 5 странами по оси X статистически сглажены (Краскел–Уоллис `H = 4.35`, `p = 0.361`; ядро+CELLAR vs `IE/EE` Манн–Уитни `p = 0.0622`).
- **H2 (Дискурсивный раскол по миграции и суверенитету)** — **`supported`**: Подтверждена статистически значимая дифференциация по оси Y «суверенитет vs федерализм» (Краскел–Уоллис `H = 25.76`, `p = 3.54×10⁻⁵`). После поправки Холма–Бонферрони Ирландия (`IE`) значимо отличается от Австрии (`AT`, `p = 1.22×10⁻⁴`) и Эстонии (`EE`, `p = 7.47×10⁻⁵`). Кластеризация UMAP + HDBSCAN выделила 4 устойчивых тематических кластера (шум `2.44%`).

> Подробный разбор выводов и цитат см. в [docs/FINDINGS.md](docs/FINDINGS.md).

---

## Ключевые эмпирические результаты

| Страна / Корпус | Код | Ось X: Регулирование (+) / Рост (−) | Ось Y: Федерализм (+) / Суверенитет (−) | Сальдо бюджета ЕС (ср. 2015–2025) | Расходы на НИОКР (% ВВП, 2023) | С бол-вом в Совете ЕС | Сплочённость ЕП10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Франция | `FR` | `−0.116` (LLM `+0.102`) | `−0.352` (LLM `−0.069`) | `−7 277` млн EUR (`−0.29%` ВНД) | `2.18%` | `99.69%` | `0.485` |
| Ирландия | `IE` | `−0.113` (LLM `+0.087`) | `−0.600` (LLM `+0.042`) | `−368` млн EUR (`−0.09%` ВНД) | `1.59%` | `99.17%` | `0.563` |
| Бельгия | `BE` | `−0.197` (LLM `+0.058`) | `−0.377` (LLM `+0.105`) | `−375` млн EUR (`−0.10%` ВНД) | `3.27%` | `95.04%` | `0.571` |
| Австрия | `AT` | `−0.262` (LLM `+0.010`) | `−0.132` (LLM `+0.252`) | `−1 111` млн EUR (`−0.28%` ВНД) | `3.26%` | `92.87%` | `0.487` |
| Эстония | `EE` | `−0.027` (LLM `−0.080`) | `−0.121` (LLM `+0.173`) | `+650` млн EUR (`+2.22%` ВНД) | `1.84%` | `97.36%` | `0.701` |
| Законы ЕС (`CELLAR`) | `EU27_2020` | `+0.621` (LLM `+0.167`) | `+1.376` (LLM `+0.596`) | — | `2.26%` | — | — |

- **Конвергентная валидность (эмбеддинги `Harrier-0.6B` vs. LLM `nvidia/nemotron-3.5-super-vl:free`, `n = 612`)**:
  - Ось X: Спирмен $\rho = 0.436$ ($p = 8.03 \times 10^{-30}$), Пирсон $r = 0.477$.
  - Ось Y: Спирмен $\rho = 0.493$ ($p = 8.26 \times 10^{-39}$), Пирсон $r = 0.464$.

---

## Визуализации: 4 главных графика для доклада и 5 в Приложении

Все 9 графиков оформлены по академическому стандарту (*Political Analysis* / *Nature Research Figure Guide*: colorblind-safe палитра **Okabe–Ito / `cividis`**, `DejaVu Sans`, 300 DPI PNG + редактируемый SVG).

### Основные графики для доклада (Main Figures)

![Дискурсивная карта стран ЕС](outputs/figures/01_discursive_axes_scatter.png)
![Многомерный профиль 5 стран ЕС (Small Multiples)](outputs/figures/09_country_parallel_profile.png)

1. **[01_discursive_axes_scatter.png](outputs/figures/01_discursive_axes_scatter.png)** (`.svg`) — **Дискурсивная карта**: позиционирование 5 стран и законодательного ориентира `EU27` по осям H1/H2 (95% бутстрап-ДИ).
2. **[04_eu_budget_net_balances.png](outputs/figures/04_eu_budget_net_balances.png)** (`.svg`) — **Бюджет ЕС (2015–2025)**: чистое операционное сальдо (млн EUR и % ВНД) со структурными сдвигами `Brexit / COVID-19` и `2022`.
3. **[06_tech_tax_paradox.png](outputs/figures/06_tech_tax_paradox.png)** (`.svg`) — **Технологически-налоговый парадокс**: расходы на НИОКР (% ВВП) против цели ЕС-2030 и искажение ВВП/ВНД Ирландии (`1.40x`).
4. **[09_country_parallel_profile.png](outputs/figures/09_country_parallel_profile.png)** (`.svg`) — **Профиль 5 стран (Small Multiples)**: сводное сравнение по осям X/Y, LLM-регуляторности, НИОКР и сальдо бюджета.

### Приложение: диагностика и полные матрицы (Appendix)

5. **[02_umap_clusters.png](outputs/figures/02_umap_clusters.png)** (`.svg`) — Семантическая карта UMAP + HDBSCAN (4 тематических кластера, 2.44% шума) + метки c-TF-IDF.
6. **[03_council_coalitions_network.png](outputs/figures/03_council_coalitions_network.png)** (`.svg`) — Backbone-граф коалиций в Совете ЕС ($w \ge q_{0.85}$) и веса населения QMV.
7. **[05_demography_migration_replacement.png](outputs/figures/05_demography_migration_replacement.png)** (`.svg`) — Демографическое замещение: СКР против доли рождённых за рубежом и прошения об убежище.
8. **[07_nlp_validation.png](outputs/figures/07_nlp_validation.png)** (`.svg`) — Конвергентная валидация NLP-шкал (`n = 612`, $\rho = 0.436$) и скобки значимости Холма по оси Y.
9. **[08_council_clustermap.png](outputs/figures/08_council_clustermap.png)** (`.svg`) — Иерархическая тепловая карта коалиций Совета ЕС (27×27, Ward, `cividis`).

---

## Архитектура пайплайна

```mermaid
flowchart LR
    subgraph Sources["Верифицированные открытые источники"]
        S1["PlenaryEP v2 (Zenodo)"]
        S2["EUR-Lex CELLAR (SPARQL + XHTML)"]
        S3["EuropeScope API (Совет ЕС + ЕП10)"]
        S4["Eurostat + World Bank + Бюджет ЕС"]
    end

    subgraph Raw["data/raw/ (Идемпотентный кэш)"]
        R1["plenaryep_subset.jsonl (500)"]
        R2["cellar_acts.jsonl (115)"]
        R3["europescope/*.csv"]
        R4["eurostat / worldbank / budget"]
    end

    subgraph NLP["CUDA NLP & Статистика"]
        E1["Harrier-0.6B (CUDA fp16)"]
        L1["OpenRouter (:free LLM) + Pydantic"]
        M1["Якорные оси + UMAP + HDBSCAN + Статистика"]
    end

    subgraph Outputs["outputs/ (Артефакты для GitHub)"]
        T1["tables/*.csv и summary_report.json"]
        V1["validation_metrics.json"]
        F1["figures/01..09 (.png 300 DPI + .svg)"]
        B1["PERPLEXITY_BRIEF.md + docs/FINDINGS.md"]
    end

    S1 --> R1
    S2 --> R2
    S3 --> R3
    S4 --> R4
    R1 & R2 --> E1 & L1
    E1 & L1 --> M1
    R3 & R4 & M1 --> T1 & V1 & F1 & B1
```

---

## Быстрый старт и воспроизведение

> **Требования**: Python `3.12+`, [`uv`](https://docs.astral.sh/uv/), GPU NVIDIA с поддержкой **CUDA** (`REQUIRE_CUDA=true`) и ключ **OpenRouter API** (бесплатные `:free` модели, либо локальный [Ollama](https://ollama.com/) при `LLM_PROVIDER=ollama`).

1. **Клонирование и синхронизация зависимостей**:
   ```bash
   git clone https://github.com/Nek1yZakhar/eu-national-interests-nlp.git
   cd eu-national-interests-nlp
   cp .env.example .env
   uv sync
   ```
2. **Запуск полного воспроизводимого пайплайна или перерисовка графиков**:
   ```bash
   uv run python -m eu_interests.cli all
   # Или только генерация 9 графиков и брифинга:
   uv run python -m eu_interests.cli plot
   ```
3. **Проверка тестов и линтера**:
   ```bash
   uv run pytest
   uv run ruff check .
   ```

---

## Источники данных и библиография

1. **PlenaryEP v2 (CC BY 4.0)**: Zenodo [`24506727`](https://zenodo.org/records/24506727) · DOI: `10.5281/zenodo.24506727`.
2. **EUR-Lex CELLAR (2020–2026)**: [SPARQL-эндпоинт](https://publications.europa.eu/webapi/rdf/sparql) и XHTML Content Negotiation.
3. **EuropeScope Open API (ODC-By)**: [Спецификация OpenAPI](https://api.europescope.eu/openapi.json).
4. **Eurostat Statistics API v1.0 (JSON-stat 2.0)**: `demo_find`, `migr_pop3ctb`, `migr_asyappctza`, `rd_e_gerdtot`, `gov_10a_taxag`, `nasa_10_nf_tr`, `nama_10_pc`, `demo_gind`, `isoc_eb_ai`.
5. **World Bank Open Data API v2**: `GB.XPD.RSDV.GD.ZS`, `SP.DYN.TFRT.IN`, `IP.PAT.RESD`, `TX.VAL.TECH.MF.ZS`, `NY.GDP.PCAP.CD`.
6. **Европейская комиссия — Бюджет ЕС (2000–2025)**: [Официальный отчёт Excel](https://commission.europa.eu/document/download/9f334bee-d097-4b68-8f93-2225eabeb631_en?filename=eu_budget_spending_and_revenue_2000-2025.xlsx).

---

**Автор**: Захар · Лицензия: [MIT](LICENSE)
