# Data Pipeline Rules & API Guardrails

## 1. Idempotent Disk Caching & Rate Limits
- Cache all downloaded raw responses in `data/raw/` before parsing; skip network calls if valid cached files already exist unless `--force` is passed.
- **EP REST API v2**: Strictly obey `<= 500 req / 5 min` with token-bucket or sleep throttling.
- **EUR-Lex CELLAR & Eurostat**: Use `tenacity` exponential backoff on HTTP `429`, `502`, `503`, `504`.
- **PlenaryEP v2 Zip**: Stream via `zipfile.ZipFile` + line-by-line `json.loads`; never load the full 426.4 MB compressed archive into memory. Always run `schema_probe` on the first line before sampling.

## 2. Hard Prohibitions (Verified Traps — NEVER USE)
- NEVER scrape `eur-lex.europa.eu` (WAF JS challenge HTTP 202). Use EUR-Lex CELLAR SPARQL + `publications.europa.eu/resource/celex/{CELEX}` with `Accept: application/xhtml+xml` and `Accept-Language: eng`.
- NEVER call `ec.europa.eu/commission/presscorner/api/*` (connection drop).
- NEVER use `data.consilium.europa.eu` (discontinued) or `cadmus.eui.eu` (HTTP 403).
- NEVER pass `applicant=FRST_APP` to `migr_asyappctza` (must use `applicant=FRST`).
- NEVER query `B5GQ` (GNI) in `nama_10_gdp` (it lives in `nasa_10_nf_tr`).
- Always append `lang=EN` to Eurostat Statistics API v1.0 requests.

## 3. Schema & Data Integrity
- Validate every parsed speech and legislative act with `CorpusDocument` (`src/eu_interests/schemas.py`).
- Enforce `encoding="utf-8"` on all file I/O.

