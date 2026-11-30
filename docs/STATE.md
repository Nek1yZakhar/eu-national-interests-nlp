# Project State & Roadmap (`eu-national-interests-nlp`)

**Author**: Zakhar (`Захар`)  
**Current Phase**: `TICKET-01` (Core Scaffolding)

## Active Ticket

### `TICKET-01` — Core Scaffolding, Config, Schemas, CLI & Docs
- **Status**: `done`
- **Scope**: `pyproject.toml` (`uv` + `pytorch-cu126`), `.env.example`, `.gitignore`, `LICENSE`, `AGENTS.md`, `.agents/rules/*`, `docs/*`, `README.md`, `src/eu_interests/{config,schemas,cli}.py`, module stubs, `tests/test_schemas.py`.
- **Done when**: `uv sync` succeeds with CUDA PyTorch, `uv run pytest` passes, `uv run ruff check .` passes with 0 errors, `uv run python -m eu_interests.cli --help` renders all 8 commands cleanly.

---

## Upcoming Tickets

### `TICKET-02` — Macro & Budget Ingestion (`fetch-macro`)
- **Status**: `pending`
- **Scope**: `http_client.py`, `eurostat.py` (9 JSON-stat 2.0 datasets + 27-state QMV population), `worldbank.py` (5 indicators), `budget.py` (EC 2000–2025 Excel Operating Budgetary Balance).
- **Done when**: Cached raw files populate `data/raw/` idempotently, normalized macro/budget CSVs export to `outputs/tables/`, and `tests/test_eurostat_parser.py` passes.

### `TICKET-03` — Voting & Coalitions Ingestion (`fetch-votes`)
- **Status**: `pending`
- **Scope**: `europescope.py` (Council summary, 27×27 alliances, country stats, paginated votes, EP10 CSVs, QMV 55%/65% weights).
- **Done when**: Council coalition networks and EP10 delegation cohesion tables are generated and validated without missing country codes.

### `TICKET-04` — Text Corpus Ingestion (`fetch-corpus`)
- **Status**: `pending`
- **Scope**: `plenary_ep.py` (streaming Zenodo zip + `schema_probe` + stratified 400–500 speeches across 4 domains for `FR, IE, BE, AT, EE`) and `cellar.py` (SPARQL + XHTML preamble/recitals extractor for 100–120 EU acts).
- **Done when**: `data/raw/plenaryep_subset.jsonl` and `data/raw/cellar_acts.jsonl` validate 100% against `CorpusDocument`.

### `TICKET-05` — Local CUDA NLP & Statistical Validation (`embed`, `classify`, `analyze`)
- **Status**: `pending`
- **Scope**: `embedder.py` (CUDA-enforced `sentence-transformers` / Ollama + `.parquet`/`.npy` cache), `classifier.py` (Ollama `qwen3:8b` + `llm_annotations_raw.jsonl`), `anchors.py`, `clustering.py` (UMAP + HDBSCAN + c-TF-IDF), `stats.py` (Spearman/Pearson, 1,000 bootstrap CIs, Kruskal-Wallis/Mann-Whitney U), `aggregator.py`.
- **Done when**: `outputs/validation_metrics.json`, `outputs/summary_report.json`, and `tests/test_anchors_stats.py` pass.

### `TICKET-06` — Publication Plots & GitHub Showcase (`plot`)
- **Status**: `pending`
- **Scope**: `theme.py` and `plots.py` generating `01`..`06` in `outputs/figures/` (300 DPI PNG + SVG, Russian labels, source footers) + populating `README.md` empirical summary table.
- **Done when**: All 6 PNG+SVG pairs render cleanly and `README.md` embeds verified results.

