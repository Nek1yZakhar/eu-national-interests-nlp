# Research & API Context (`eu-national-interests-nlp`)

## 1. Hypotheses & Analytical Country Roles

- **H1 (Regulatory Superpower vs. Innovation)**: In EU legislation (EUR-Lex CELLAR, 2020–2026) and speeches of core states (`FR`, `BE`), regulatory/risk-control/compliance rhetoric statistically dominates deregulation/growth rhetoric; the inverse profile is expected for `IE` and `EE`.
- **H2 (Discursive Cleavage on Migration & Sovereignty)**: In embedding space (UMAP + cosine anchor axes), MEP speeches form distinct clusters separating supranational federalism (`BE`, centrist `FR`), tax/market pragmatism (`IE`, `EE`), and fiscal/migration skepticism (`AT`, right-wing `FR`).

| Code | Country / Entity | Analytical Role |
| :--- | :--- | :--- |
| `FR` | France | Core EU founder, industrial/strategic autonomy advocate, internal centrist vs. right-wing cleavage |
| `BE` | Belgium | Supranational federalist core, Brussels institutional anchor, net beneficiary/hub |
| `IE` | Ireland | Low-tax FDI hub, US tech capital gateway, GDP/GNI distortion (`B1GQ` vs. `B5GQ`) |
| `EE` | Estonia | Digital-first deregulation, venture/e-governance pragmatism, Baltic security alignment |
| `AT` | Austria | Fiscal conservatism ("Frugal Four" legacy), strict migration/asylum border stance |
| `EU27_2020` | EU-27 Aggregate | Internal baseline for macro, R&D, and demographic comparisons |
| `USA`, `CHN`, `RUS` | External Benchmarks | Global R&D, patent, high-tech export, and demographic benchmarks |

---

## 2. Verified Data Sources & Exact Endpoints

### Layer 1 — EP Speeches Corpus (Target N = 400–500 stratified speeches, 2019–2026, >= 80 words)
- **Primary — PlenaryEP v2 (Zenodo, CC BY 4.0, 426.4 MB compressed JSONL)**:
  - Metadata: `https://zenodo.org/records/24506727` (DOI: `10.5281/zenodo.24506727`)
  - Direct download URL: `https://zenodo.org/api/records/24506727/files/plenaryep_26-10-20.jsonl.zip/content`
  - Sampling: Stream via `zipfile` + line-by-line `json.loads` (`schema_probe` first). Stratify ~80–100 speeches per country across 4 domains: (a) tech/AI/digital/industry, (b) migration/asylum/borders/demography, (c) tax/single market/EU budget/fiscal, (d) strategic autonomy/US-China/sovereignty/EU institutions.
- **Fallback 1A (HuggingFace, no auth)**:
  - `https://huggingface.co/datasets/unimelb-nlp/EuroParlVote` (`train_set.csv`, `dev_set.csv`, `test_set.csv`)
  - `https://huggingface.co/datasets/RJuro/eu_debates` (`train.parquet`)
- **Fallback 1B (Official EP REST API v2, CC BY 4.0, <= 500 req / 5 min)**:
  - Base: `https://data.europarl.europa.eu/api/v2`
  - MEPs: `GET https://data.europarl.europa.eu/api/v2/meps/show-current?format=application/ld+json&country-of-representation={CODE}&limit=100`
  - Speeches: `GET https://data.europarl.europa.eu/api/v2/speeches?sitting-date=2025-01-21&sitting-date-end=2025-01-22&include-output=xml_fragment&format=application/ld+json&limit=50`
  - Reference parser: `https://github.com/SkatAI/eu-parliament-verbatim`

### Layer 2 — EU Legislation Corpus (EUR-Lex CELLAR, Target N = 100–120 acts from 262 returned)
- **SPARQL Endpoint**: `https://publications.europa.eu/webapi/rdf/sparql`
- **Exact SPARQL Query**:
  ```sparql
  PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
  SELECT DISTINCT ?celex ?date ?rt ?title WHERE {
    ?work cdm:resource_legal_id_celex ?celex .
    ?work cdm:work_date_document ?date .
    ?work cdm:work_has_resource-type ?rt .
    VALUES ?rt {
      <http://publications.europa.eu/resource/authority/resource-type/REG>
      <http://publications.europa.eu/resource/authority/resource-type/DIR>
      <http://publications.europa.eu/resource/authority/resource-type/PROP_REG>
      <http://publications.europa.eu/resource/authority/resource-type/PROP_DIR>
      <http://publications.europa.eu/resource/authority/resource-type/COM_COMMUNICATION>
    }
    ?exp cdm:expression_belongs_to_work ?work .
    ?exp cdm:expression_uses_language <http://publications.europa.eu/resource/authority/language/ENG> .
    ?exp cdm:expression_title ?title .
    FILTER(?date >= "2020-01-01"^^xsd:date)
    FILTER(REGEX(STR(?title), "artificial intelligence|digital|cyber|data act|platform|semiconductor|competitiveness|migration|asylum|border|taxation|corporate tax|strategic autonomy|industrial", "i"))
    FILTER NOT EXISTS { ?work cdm:do_not_index "true"^^xsd:boolean }
  } ORDER BY DESC(?date)
  ```
- **Full-text Content Negotiation**: `GET https://publications.europa.eu/resource/celex/{CELEX}` with `Accept: application/xhtml+xml` and `Accept-Language: eng`. Strip HTML with BeautifulSoup (`lxml`) and extract title + preamble/recitals (first 2,500–4,000 chars).

### Layer 3 — EU Council & EP Voting (EuropeScope Open API, ODC-By, no key)
- OpenAPI: `https://api.europescope.eu/openapi.json`
- Council summary: `GET https://api.europescope.eu/v1/council/summary`
- Council alliances (27×27): `GET https://api.europescope.eu/v1/council/alliances`
- Country council stats: `GET https://api.europescope.eu/v1/countries/{CODE}/council`
- Council votes (paginated): `GET https://api.europescope.eu/v1/council/votes?limit=100&offset=0`
- EP 10th term CSVs: `https://api.europescope.eu/v1/{countries,members,votes,positions,topic-votes,groups}.csv`
- Fallbacks: `https://api.github.com/repos/HowTheyVote/data/releases/latest`, `https://openrcv.eu/daten/votes.csv`, `https://openrcv.eu/daten/member_votes.csv`

### Layer 4A — Eurostat Statistics API v1.0 (JSON-stat 2.0, always append `lang=EN`)
- Base: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{DATASET_CODE}`
  1. `demo_find`: `indic_de=TOTFERRT&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2010`
  2. `migr_pop3ctb`: `c_birth=TOTAL&c_birth=FOR&c_birth=NEU27_2020_FOR&c_birth=EU27_2020_FOR&sex=T&age=TOTAL&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&sinceTimePeriod=2015`
  3. `migr_asyappctza`: `applicant=FRST&citizen=TOTAL&sex=T&age=TOTAL&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  4. `rd_e_gerdtot`: `sectperf=TOTAL&unit=PC_GDP&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&geo=US&geo=CN_X_HK&sinceTimePeriod=2010`
  5. `gov_10a_taxag`: `sector=S13_S212&na_item=D2_D5_D91_D61_M_D995&unit=PC_GDP&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2010`
  6. `nasa_10_nf_tr`: `na_item=B1GQ&na_item=B5GQ&unit=CP_MEUR&sector=S1&direct=PAID&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  7. `nama_10_pc`: `unit=CP_PPS_EU27_2020_HAB&na_item=B1GQ&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  8. `demo_gind`: `indic_de=JAN&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2020` (+ all 27 EU states for 2025/2026 QMV population shares: 55% states / 65% population)
  9. `isoc_eb_ai`: `size_emp=GE10&nace_r2=C10-S951_X_K&indic_is=E_AI_TANY&unit=PC_ENT&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020`

### Layer 4B — World Bank API v2
- URL template: `https://api.worldbank.org/v2/country/FRA;IRL;BEL;AUT;EST;EUU;USA;CHN;RUS/indicator/{INDICATOR}?format=json&date=2010:2025&per_page=500`
- Indicators: `GB.XPD.RSDV.GD.ZS`, `SP.DYN.TFRT.IN`, `IP.PAT.RESD`, `TX.VAL.TECH.MF.ZS`, `NY.GDP.PCAP.CD`

### Layer 4C — Official EU Budget (2000–2025)
- Direct Excel URL: `https://commission.europa.eu/document/download/9f334bee-d097-4b68-8f93-2225eabeb631_en?filename=eu_budget_spending_and_revenue_2000-2025.xlsx`
- Extract Operating Budgetary Balance (2015–2025) for `FR`, `IE`, `BE`, `AT`, `EE`.

---

## 3. Hard Prohibitions
- **NEVER** scrape `eur-lex.europa.eu` (WAF JS challenge HTTP 202).
- **NEVER** call `ec.europa.eu/commission/presscorner/api/*` (connection drop).
- **NEVER** use `data.consilium.europa.eu` (discontinued) or `cadmus.eui.eu` (HTTP 403).
- **NEVER** pass `applicant=FRST_APP` to `migr_asyappctza` (must be `applicant=FRST`).
- **NEVER** query `B5GQ` (GNI) in `nama_10_gdp` (it lives in `nasa_10_nf_tr`).

