# Domain Passport: eu-national-interests-nlp

Reproducible quantitative & NLP pipeline analyzing national interests of 5 EU member states (`FR`, `IE`, `BE`, `AT`, `EE`), `EU27_2020`, and external benchmarks (`USA`, `CHN`, `RUS`).

## Core Hypotheses
- **H1 (Regulatory Superpower vs. Innovation)**: Regulatory/compliance rhetoric dominates core EU legislation (CELLAR 2020–2026) and `FR`/`BE` speeches; deregulation/growth dominates `IE`/`EE`.
- **H2 (Discursive Cleavage on Migration & Sovereignty)**: Embedding clusters separate supranational federalism (`BE`, centrist `FR`), tax/market pragmatism (`IE`, `EE`), and fiscal/migration skepticism (`AT`, right-wing `FR`).

## Stack & Hardware Invariant
- **Python 3.12+**, `uv`, `Polars`/`Pandas`, `sentence-transformers` (CUDA mandatory, `REQUIRE_CUDA=true`), `Ollama` (`qwen3:8b` structured JSON), `UMAP`/`HDBSCAN`, `NetworkX`, `Matplotlib`/`Seaborn`.

## CLI & Verification Commands
- Pipeline steps: `uv run python -m eu_interests.cli <fetch-macro|fetch-votes|fetch-corpus|embed|classify|analyze|plot|all>`
- CLI help: `uv run python -m eu_interests.cli --help`
- Tests & Lint: `uv run pytest` | `uv run ruff check .`

## Environment Variables (`.env`)
- `EMBEDDING_MODEL`, `EMBEDDING_BACKEND`, `EMBEDDING_DEVICE`, `REQUIRE_CUDA`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OPENROUTER_API_KEY`, `RANDOM_SEED`

## Domain Rules & Roadmap
- Data ingestion & API prohibitions: `.agents/rules/data_pipeline.md`
- NLP methodology, CUDA & stats: `.agents/rules/nlp_methodology.md`
- Active roadmap & tickets: `docs/STATE.md`

