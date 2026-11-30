# Architecture: `eu-national-interests-nlp`

## 0. Table of Contents
1. [Pipeline Overview](#1-pipeline-overview)
2. [Module Boundaries](#2-module-boundaries)
3. [Architecture Decision Records (ADR)](#3-architecture-decision-records-adr)

---

## 1. Pipeline Overview

```mermaid
flowchart LR
    subgraph Sources["Verified Open Sources (No API Keys)"]
        S1["PlenaryEP v2 (Zenodo)"]
        S2["EUR-Lex CELLAR (SPARQL + XHTML)"]
        S3["EuropeScope API (Council + EP10)"]
        S4["Eurostat + World Bank + EC Budget"]
    end

    subgraph Raw["data/raw/ (Idempotent Cache)"]
        R1["plenaryep_subset.jsonl"]
        R2["cellar_acts.jsonl"]
        R3["votes_council_ep.json"]
        R4["macro_budget.json/.xlsx"]
    end

    subgraph NLP["Local Open-Source NLP Pipeline (CUDA)"]
        E1["Embedder (Harrier / Qwen3-Emb)"]
        L1["Ollama LLM (qwen3 + Pydantic JSON)"]
        M1["Anchor Axes + UMAP + HDBSCAN + Stats"]
    end

    subgraph Outputs["outputs/ (Git-Tracked Showcase)"]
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

## 2. Module Boundaries

| Layer | Package | Responsibility |
| :--- | :--- | :--- |
| **Config & Contracts** | `eu_interests.config`, `eu_interests.schemas` | `AppSettings` (`pydantic-settings`), `DocumentAnnotation`, `CorpusDocument`, country constants |
| **CLI Orchestrator** | `eu_interests.cli` | Typer commands (`fetch-macro`, `fetch-votes`, `fetch-corpus`, `embed`, `classify`, `analyze`, `plot`, `all`) |
| **Ingestion** | `eu_interests.ingestion` | Idempotent `httpx` + `tenacity` client, Eurostat JSON-stat 2.0, World Bank v2, EC Budget Excel, EuropeScope, PlenaryEP streaming zip, CELLAR SPARQL + XHTML |
| **NLP (CUDA)** | `eu_interests.nlp` | `sentence-transformers` / Ollama embeddings (CUDA mandatory), anchor axis cosine projection, Ollama structured JSON classifier with JSONL resume |
| **Analytics** | `eu_interests.analytics` | UMAP (`cosine`, `random_state=42`) + HDBSCAN + c-TF-IDF, Spearman/Pearson convergent validity, 95% bootstrap CIs, Kruskal-Wallis/Mann-Whitney U, QMV & coalition aggregation |
| **Visualization** | `eu_interests.viz` | Academic light theme (`theme.py`), 6 publication figures (`01`..`06`) in 300 DPI PNG + SVG with Russian labels and source footers |

---

## 3. Architecture Decision Records (ADR)

### ADR-001: EUR-Lex CELLAR SPARQL + XHTML Content Negotiation over `eur-lex.europa.eu` Scraping
- **Decision**: Query `https://publications.europa.eu/webapi/rdf/sparql` and fetch XHTML via `https://publications.europa.eu/resource/celex/{CELEX}` (`Accept: application/xhtml+xml`, `Accept-Language: eng`).
- **Rationale**: `eur-lex.europa.eu` enforces WAF JS challenges (HTTP 202), whereas CELLAR provides stable, official Linked Open Data without authentication.

### ADR-002: EuropeScope Open API over `data.consilium.europa.eu`
- **Decision**: Use `https://api.europescope.eu/v1/*` (ODC-By) with fallbacks to `HowTheyVote/data` and `openrcv.eu`.
- **Rationale**: `data.consilium.europa.eu` is discontinued and `cadmus.eui.eu` returns HTTP 403. EuropeScope exposes pre-structured 27×27 Council alliances, 646 acts / 17,415 votes, and EP 10th-term CSVs.

### ADR-003: Local CUDA Embeddings & Ollama Structured Output over Closed Cloud APIs
- **Decision**: Run `microsoft/harrier-oss-v1-0.6b` (or `Qwen/Qwen3-Embedding-*`) on local NVIDIA CUDA (`REQUIRE_CUDA=true`) and `qwen3:8b` via local Ollama `/api/chat` (`temperature=0.0`, `think=false`, `format=DocumentAnnotation.model_json_schema()`).
- **Rationale**: Ensures zero-cost full reproducibility for academic peer review, strict schema adherence, and crash-resumable JSONL persistence without external API lock-in.

