# Архитектура: `eu-national-interests-nlp`

## 0. Оглавление
1. [Обзор пайплайна](#1-обзор-пайплайна)
2. [Границы модулей](#2-границы-модулей)
3. [Журнал архитектурных решений (ADR)](#3-журнал-архитектурных-решений-adr)

---

## 1. Обзор пайплайна

```mermaid
flowchart LR
    subgraph Sources["Верифицированные открытые источники (без API-ключей)"]
        S1["PlenaryEP v2 (Zenodo)"]
        S2["EUR-Lex CELLAR (SPARQL + XHTML)"]
        S3["EuropeScope API (Совет ЕС + ЕП10)"]
        S4["Eurostat + World Bank + Бюджет ЕС"]
    end

    subgraph Raw["data/raw/ (Идемпотентный кэш)"]
        R1["plenaryep_subset.jsonl"]
        R2["cellar_acts.jsonl"]
        R3["votes_council_ep.json"]
        R4["macro_budget.json/.xlsx"]
    end

    subgraph NLP["Локальный Open-Source NLP (CUDA)"]
        E1["Эмбеддер (Harrier / Qwen3-Emb)"]
        L1["Ollama LLM (qwen3 + Pydantic JSON)"]
        M1["Якорные оси + UMAP + HDBSCAN + Статистика"]
    end

    subgraph Outputs["outputs/ (Артефакты для GitHub)"]
        T1["tables/*.csv и summary_report.json"]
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

## 2. Границы модулей

| Слой | Пакет | Зона ответственности |
| :--- | :--- | :--- |
| **Конфигурация и контракты** | `eu_interests.config`, `eu_interests.schemas` | `AppSettings` (`pydantic-settings`), `DocumentAnnotation`, `CorpusDocument`, константы стран |
| **CLI-оркестратор** | `eu_interests.cli` | Команды Typer (`fetch-macro`, `fetch-votes`, `fetch-corpus`, `embed`, `classify`, `analyze`, `plot`, `all`) |
| **Загрузка данных** | `eu_interests.ingestion` | Идемпотентный клиент `httpx` + `tenacity`, Eurostat JSON-stat 2.0, World Bank v2, бюджет ЕС Excel, EuropeScope, потоковый zip PlenaryEP, CELLAR SPARQL + XHTML |
| **Локальный NLP (CUDA)** | `eu_interests.nlp` | Эмбеддинги `sentence-transformers` / Ollama (строго CUDA), косинусная проекция на якорные оси, классификатор Ollama с JSONL-возобновлением |
| **Аналитика и статистика** | `eu_interests.analytics` | UMAP (`cosine`, `random_state=42`) + HDBSCAN + c-TF-IDF, конвергентная валидация Спирмена/Пирсона, 95% бутстрап-ДИ, тесты Краскела–Уоллиса/Манна–Уитни, расчёт QMV и коалиций |
| **Визуализация** | `eu_interests.viz` | Академическая светлая тема (`theme.py`), 6 публикационных графиков (`01`..`06`) в PNG 300 DPI + SVG с русскими подписями и источниками в футере |

---

## 3. Журнал архитектурных решений (ADR)

### ADR-001: EUR-Lex CELLAR SPARQL + XHTML Content Negotiation вместо скрейпинга `eur-lex.europa.eu`
- **Решение**: Запрашивать метаданные через `https://publications.europa.eu/webapi/rdf/sparql` и получать тексты через `https://publications.europa.eu/resource/celex/{CELEX}` (`Accept: application/xhtml+xml`, `Accept-Language: eng`).
- **Обоснование**: Сайт `eur-lex.europa.eu` защищён WAF JS-проверкой (HTTP 202), тогда как CELLAR является официальным стабильным Linked Open Data API без авторизации.

### ADR-002: EuropeScope Open API вместо `data.consilium.europa.eu`
- **Решение**: Использовать `https://api.europescope.eu/v1/*` (ODC-By) с резервными источниками `HowTheyVote/data` и `openrcv.eu`.
- **Обоснование**: Сервис `data.consilium.europa.eu` закрыт, а `cadmus.eui.eu` возвращает HTTP 403. EuropeScope предоставляет готовые матрицы альянсов 27×27, 646 актов / 17 415 голосований и CSV Европарламента 10-го созыва.

### ADR-003: Локальные CUDA-эмбеддинги и гибридная LLM-разметка (OpenRouter / Ollama)
- **Решение**: Запускать эмбеддер `microsoft/harrier-oss-v1-0.6b` (`fp16`, ~1.2 GB VRAM) строго на локальной видеокарте NVIDIA CUDA (`REQUIRE_CUDA=true`), а семантическую разметку `DocumentAnnotation` выполнять через воспроизводимый клиент OpenRouter / OpenAI-compatible API (`LLM_PROVIDER=openrouter`, с опциональным переключением на локальный `ollama`) и построчным сохранением в `data/processed/llm_annotations_raw.jsonl`.
- **Обоснование**: Эмбеддинги 0.6B идеально помещаются в 4 GB VRAM (RTX 3050 Laptop), тогда как запуск 8B LLM локально вызывает свопинг в RAM; внешний API со строгой JSON-схемой и JSONL-кэшем сохраняет воспроизводимость и устойчивость к сбоям.
