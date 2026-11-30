# EU National Interests NLP (`eu-national-interests-nlp`)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![CUDA](https://img.shields.io/badge/CUDA-PyTorch%20cu126-76B900?logo=nvidia&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **English Abstract**: *eu-national-interests-nlp* is a fully reproducible quantitative and local-NLP research pipeline examining national interests of five EU member states (**France, Ireland, Belgium, Austria, Estonia**) alongside `EU27_2020` and external benchmarks (`USA`, `CHN`, `RUS`). Combining EUR-Lex CELLAR legislation (2020–2026), PlenaryEP parliamentary speeches, EuropeScope Council/EP10 voting networks (646 acts, 17,415 votes), Eurostat/World Bank macro-demographics, and European Commission budget balances (2000–2025), it tests two hypotheses: (**H1**) regulatory risk-control rhetoric dominates core EU law and `FR`/`BE` speeches versus deregulation/growth in `IE`/`EE`; (**H2**) embedding clusters (`Harrier` / `Qwen3` + `UMAP` + `HDBSCAN`) separate supranational federalism, tax/market pragmatism, and fiscal/migration skepticism, with convergent validation against local structured LLM annotations (`Ollama`).

---

## Оглавление
- [Цель исследования и гипотезы (H1 / H2)](#цель-исследования-и-гипотезы-h1--h2)
- [Архитектура пайплайна](#архитектура-пайплайна)
- [Быстрый старт и воспроизведение (3 шага)](#быстрый-старт-и-воспроизведение-3-шага)
- [Ключевые эмпирические результаты](#ключевые-эмпирические-результаты)
- [Визуализации (превью графиков)](#визуализации-превью-графиков)
- [Источники данных и библиография](#источники-данных-и-библиография)

---

## Цель исследования и гипотезы (H1 / H2)

Проект разработан для академического доклада в ИГУ (Международные отношения) и операционализирует расхождение национальных интересов внутри Европейского союза на пересечении дискурсивного (NLP), институционального (Совет ЕС / Европарламент / QMV) и макроэкономического (бюджет ЕС, R&D, ИИ, демография) измерений.

- **H1 (Регуляторная сверхдержава vs. Инновационный рост)**: В законодательстве ЕС (EUR-Lex CELLAR, 2020–2026) и выступлениях ядра ЕС (`FR`, `BE`) риторика регулирования, контроля рисков и комплаенса статистически доминирует над риторикой дерегулирования и экономического роста; обратный профиль ожидается для `IE` и `EE`.
- **H2 (Дискурсивный раскол по миграции и суверенитету)**: В пространстве текстовых эмбеддингов (UMAP + косинусные якорные оси) выступления депутатов ЕП образуют устойчивые кластеры, разделяющие наднациональный федерализм (`BE`, центристская `FR`), налогово-рыночный прагматизм (`IE`, `EE`) и фискально-миграционный скептицизм (`AT`, правая `FR`).

Дополнительно в пайплайне вычисляются сети коалиций в Совете ЕС (646 актов, 17 415 страновых голосований), сплочённость делегаций ЕП 10-го созыва, веса квалифицированного большинства QMV (55% государств / 65% населения), чистые сальдо бюджета ЕС (2000–2025), метрики демографического замещения (СКР vs. доля рождённых за рубежом и прошения об убежище) и технологически-налоговый парадокс ЕС (НИОКР, патенты, внедрение ИИ, искажение ВВП/ВНД Ирландии).

---

## Архитектура пайплайна

```mermaid
flowchart LR
    subgraph Sources["Верифицированные открытые источники (без API-ключей)"]
        S1["PlenaryEP v2 (Zenodo)"]
        S2["EUR-Lex CELLAR (SPARQL + XHTML)"]
        S3["EuropeScope API (Council + EP10)"]
        S4["Eurostat + World Bank + EC Budget"]
    end

    subgraph Raw["data/raw/ (Идемпотентный кэш)"]
        R1["plenaryep_subset.jsonl"]
        R2["cellar_acts.jsonl"]
        R3["votes_council_ep.json"]
        R4["macro_budget.json/.xlsx"]
    end

    subgraph NLP["Локальный Open-Source NLP (CUDA)"]
        E1["Embedder (Harrier / Qwen3-Emb)"]
        L1["Ollama LLM (qwen3 + Pydantic JSON)"]
        M1["Anchor Axes + UMAP + HDBSCAN + Stats"]
    end

    subgraph Outputs["outputs/ (Артефакты для GitHub)"]
        T1["tables/*.csv & summary_report.json"]
        V1["validation_metrics.json"]
        F1["figures/01..06 (.png 300 DPI + .svg)"]
    end

    S1 --> R1
    S2 --> R2
    S3 --> R3
    S4 --> R4
    R1 & R2 --> E1 & L1
    E1 & L1 --> M1
    R3 & R4 & M1 --> T1 & V1 & F1
```

---

## Быстрый старт и воспроизведение (3 шага)

> **Требования**: Python `3.12+`, менеджер пакетов [`uv`](https://docs.astral.sh/uv/), видеокарта NVIDIA с поддержкой **CUDA** (`REQUIRE_CUDA=true` по умолчанию) и локальный [Ollama](https://ollama.com/).

1. **Клонирование и синхронизация зависимостей (`uv` + PyTorch CUDA 12.6)**:
   ```bash
   git clone https://github.com/Nek1yZakhar/eu-national-interests-nlp.git
   cd eu-national-interests-nlp
   cp .env.example .env
   uv sync
   ```
2. **Загрузка локальной LLM в Ollama**:
   ```bash
   ollama pull qwen3:8b
   ```
3. **Запуск полного воспроизводимого пайплайна**:
   ```bash
   uv run python -m eu_interests.cli all
   ```

Отдельные этапы доступны через CLI (`fetch-macro`, `fetch-votes`, `fetch-corpus`, `embed`, `classify`, `analyze`, `plot`). Проверка тестов и линтера:
```bash
uv run pytest
uv run ruff check .
```

---

## Ключевые эмпирические результаты

> *Таблица будет заполнена автоматически после выполнения расчётных тикетов `TICKET-02` – `TICKET-06`.*

| Страна | Код | Ось X: Регулирование (+) / Рост (-) | Ось Y: Федерализм (+) / Суверенитет (-) | Чистое сальдо бюджета ЕС (2015–2025) | Расходы на НИОКР (% ВВП) | Примечание / Роль в ЕС |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Франция | `FR` | `TBD (TICKET-05)` | `TBD (TICKET-05)` | `TBD (TICKET-02)` | `TBD (TICKET-02)` | Регуляторное ядро, раскол центр/правые |
| Ирландия | `IE` | `TBD (TICKET-05)` | `TBD (TICKET-05)` | `TBD (TICKET-02)` | `TBD (TICKET-02)` | Налогово-инвестиционный хаб, парадокс ВВП/ВНД |
| Бельгия | `BE` | `TBD (TICKET-05)` | `TBD (TICKET-05)` | `TBD (TICKET-02)` | `TBD (TICKET-02)` | Наднациональный институциональный центр |
| Австрия | `AT` | `TBD (TICKET-05)` | `TBD (TICKET-05)` | `TBD (TICKET-02)` | `TBD (TICKET-02)` | Фискальный консерватизм и миграционный скепсис |
| Эстония | `EE` | `TBD (TICKET-05)` | `TBD (TICKET-05)` | `TBD (TICKET-02)` | `TBD (TICKET-02)` | Цифровой прагматизм и дерегулирование |

---

## Визуализации (превью графиков)

После завершения `TICKET-06` здесь отобразятся 6 публикационных графиков (`300 DPI PNG` + векторные `SVG`):

1. `outputs/figures/01_discursive_axes_scatter.png` — Позиционирование стран и актов ЕС по осям H1/H2 (эмбеддинги vs. LLM)
2. `outputs/figures/02_umap_clusters.png` — Карта дискурсивных кластеров UMAP + HDBSCAN + c-TF-IDF
3. `outputs/figures/03_council_coalitions_network.png` — Граф коалиций в Совете ЕС (27×27) и веса QMV
4. `outputs/figures/04_eu_budget_net_balances.png` — Чистое бюджетное сальдо стран в ЕС (2000–2025)
5. `outputs/figures/05_demography_migration_replacement.png` — Демографическое замещение: СКР vs. доля рождённых за рубежом и убежище
6. `outputs/figures/06_tech_tax_paradox.png` — Технологически-налоговый парадокс ЕС (`FR/IE/BE/AT/EE` vs. `USA/CHN/RUS`)

---

## Источники данных и библиография

Все данные получены исключительно из открытых верифицированных API и академических репозиториев без обхода защит и без API-ключей:

1. **PlenaryEP v2 (Речи в Европарламенте, CC BY 4.0)**: Zenodo Record [`24506727`](https://zenodo.org/records/24506727) · DOI: `10.5281/zenodo.24506727` · [Прямой архив JSONL](https://zenodo.org/api/records/24506727/files/plenaryep_26-10-20.jsonl.zip/content).
   - Fallback-корпусы: [`unimelb-nlp/EuroParlVote`](https://huggingface.co/datasets/unimelb-nlp/EuroParlVote), [`RJuro/eu_debates`](https://huggingface.co/datasets/RJuro/eu_debates), [EP REST API v2](https://data.europarl.europa.eu/api/v2), [SkatAI/eu-parliament-verbatim](https://github.com/SkatAI/eu-parliament-verbatim).
2. **EUR-Lex CELLAR (Законодательство ЕС 2020–2026)**: [SPARQL Endpoint](https://publications.europa.eu/webapi/rdf/sparql) и XHTML Content Negotiation (`https://publications.europa.eu/resource/celex/{CELEX}`).
3. **EuropeScope Open API (Голосования Совета ЕС и ЕП 10-го созыва, ODC-By)**: [OpenAPI Spec](https://api.europescope.eu/openapi.json) (`https://api.europescope.eu/v1/*`).
   - Fallback-источники: [HowTheyVote/data](https://api.github.com/repos/HowTheyVote/data/releases/latest), [OpenRCV](https://openrcv.eu/daten/votes.csv).
4. **Eurostat Statistics API v1.0 (JSON-stat 2.0)**: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{DATASET_CODE}` (`demo_find`, `migr_pop3ctb`, `migr_asyappctza`, `rd_e_gerdtot`, `gov_10a_taxag`, `nasa_10_nf_tr`, `nama_10_pc`, `demo_gind`, `isoc_eb_ai`).
5. **World Bank Open Data API v2**: `https://api.worldbank.org/v2/country/FRA;IRL;BEL;AUT;EST;EUU;USA;CHN;RUS/indicator/{INDICATOR}` (`GB.XPD.RSDV.GD.ZS`, `SP.DYN.TFRT.IN`, `IP.PAT.RESD`, `TX.VAL.TECH.MF.ZS`, `NY.GDP.PCAP.CD`).
6. **European Commission — EU Budget (2000–2025)**: [Официальный отчёт Excel](https://commission.europa.eu/document/download/9f334bee-d097-4b68-8f93-2225eabeb631_en?filename=eu_budget_spending_and_revenue_2000-2025.xlsx).

---

**Автор**: Захар (`Захар`) · Лицензия: [MIT](LICENSE)
