# Исследовательский контекст и справочник API (`eu-national-interests-nlp`)

## 1. Гипотезы и аналитические роли стран

- **H1 (Регуляторная сверхдержава vs. Инновационный рост)**: В законодательстве ЕС (EUR-Lex CELLAR, 2020–2026) и выступлениях государств ядра (`FR`, `BE`) риторика регулирования, контроля рисков и комплаенса статистически доминирует над риторикой дерегулирования и экономического роста; обратный профиль ожидается для `IE` и `EE`.
- **H2 (Дискурсивный раскол по миграции и суверенитету)**: В пространстве текстовых эмбеддингов (UMAP + косинусные якорные оси) выступления депутатов ЕП образуют устойчивые кластеры, разделяющие наднациональный федерализм (`BE`, центристская `FR`), налогово-рыночный прагматизм (`IE`, `EE`) и фискально-миграционный скептицизм (`AT`, правая `FR`).

| Код | Страна / Группа | Аналитическая роль |
| :--- | :--- | :--- |
| `FR` | Франция | Страна-основатель, лидер повестки стратегической автономии, внутренний раскол между центристами и правыми |
| `BE` | Бельгия | Наднациональное федералистское ядро, институциональный центр ЕС (Брюссель), переход от нетто-донора в 2015–2021 гг. к чистому реципиенту в 2022–2025 гг. |
| `IE` | Ирландия | Низконалоговый инвестиционный хаб, ворота для американского бигтеха, искажение ВВП/ВНД (`B1GQ` vs. `B5GQ`) |
| `EE` | Эстония | Цифровой прагматизм и дерегулирование, стартап-экосистема, фокус на безопасности Балтии |
| `AT` | Австрия | Фискальный консерватизм («Экономная четвёрка»), жёсткая позиция по миграции и охране границ |
| `EU27_2020` | Агрегат ЕС-27 | Внутренний базовый ориентир для макроэкономических, НИОКР и демографических сравнений |
| `USA`, `CHN`, `RUS` | Внешние бенчмарки | Глобальные ориентиры по НИОКР, патентам, высокотехнологичному экспорту и демографии |

---

## 2. Верифицированные источники данных и точные эндпоинты

### Слой 1 — Корпус речей Европарламента (Цель N = 400–500 стратифицированных речей, 2019–2026, >= 80 слов)
- **Основной источник — PlenaryEP v2 (Zenodo, CC BY 4.0, сжатый JSONL 426.4 МБ)**:
  - Метаданные: `https://zenodo.org/records/24506727` (DOI: `10.5281/zenodo.24506727`)
  - Прямая ссылка на скачивание: `https://zenodo.org/api/records/24506727/files/plenaryep_26-10-20.jsonl.zip/content`
  - Правило загрузки: Потоковое чтение через `zipfile` + построчный `json.loads` (предварительно `schema_probe` на первой строке). Стратификация ~80–100 речей на страну по 4 доменам: (a) технологии/ИИ/цифра/индустрия, (b) миграция/убежище/границы/демография, (c) налоги/единый рынок/бюджет ЕС, (d) стратегическая автономия/США-Китай/суверенитет/институты ЕС.
- **Резерв 1A (HuggingFace, без авторизации)**:
  - `https://huggingface.co/datasets/unimelb-nlp/EuroParlVote` (`train_set.csv`, `dev_set.csv`, `test_set.csv`)
  - `https://huggingface.co/datasets/RJuro/eu_debates` (`train.parquet`)
- **Резерв 1B (Официальный EP REST API v2, CC BY 4.0, лимит <= 500 запросов / 5 мин)**:
  - Базовый URL: `https://data.europarl.europa.eu/api/v2`
  - Депутаты (MEPs): `GET https://data.europarl.europa.eu/api/v2/meps/show-current?format=application/ld+json&country-of-representation={CODE}&limit=100`
  - Речи: `GET https://data.europarl.europa.eu/api/v2/speeches?sitting-date=2025-01-21&sitting-date-end=2025-01-22&include-output=xml_fragment&format=application/ld+json&limit=50`
  - Референсный парсер: `https://github.com/SkatAI/eu-parliament-verbatim`

### Слой 2 — Корпус законодательства ЕС (EUR-Lex CELLAR, Цель N = 100–120 актов из 262 найденных)
- **SPARQL-эндпоинт**: `https://publications.europa.eu/webapi/rdf/sparql`
- **Точный SPARQL-запрос**:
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
- **Загрузка полного текста (Content Negotiation)**: `GET https://publications.europa.eu/resource/celex/{CELEX}` с заголовками `Accept: application/xhtml+xml` и `Accept-Language: eng`. Очистка HTML через BeautifulSoup (`lxml`), извлечение заголовка и преамбулы/рециталов (первые 2 500–4 000 символов).

### Слой 3 — Голосования Совета ЕС и Европарламента (EuropeScope Open API, ODC-By, без ключа)
- Спецификация OpenAPI: `https://api.europescope.eu/openapi.json`
- Сводка Совета ЕС: `GET https://api.europescope.eu/v1/council/summary`
- Альянсы в Совете (27×27): `GET https://api.europescope.eu/v1/council/alliances`
- Статистика страны в Совете: `GET https://api.europescope.eu/v1/countries/{CODE}/council`
- Голосования Совета (постранично): `GET https://api.europescope.eu/v1/council/votes?limit=100&offset=0`
- CSV Европарламента 10-го созыва: `https://api.europescope.eu/v1/{countries,members,votes,positions,topic-votes,groups}.csv`
- Резервные источники: `https://api.github.com/repos/HowTheyVote/data/releases/latest`, `https://openrcv.eu/daten/votes.csv`, `https://openrcv.eu/daten/member_votes.csv`

### Слой 4A — Eurostat Statistics API v1.0 (JSON-stat 2.0, всегда добавлять `lang=EN`)
- Базовый URL: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{DATASET_CODE}`
  1. `demo_find`: `indic_de=TOTFERRT&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2010`
  2. `migr_pop3ctb`: `c_birth=TOTAL&c_birth=FOR&c_birth=NEU27_2020_FOR&c_birth=EU27_2020_FOR&sex=T&age=TOTAL&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&sinceTimePeriod=2015`
  3. `migr_asyappctza`: `applicant=FRST&citizen=TOTAL&sex=T&age=TOTAL&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  4. `rd_e_gerdtot`: `sectperf=TOTAL&unit=PC_GDP&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&geo=US&geo=CN_X_HK&sinceTimePeriod=2010`
  5. `gov_10a_taxag`: `sector=S13_S212&na_item=D2_D5_D91_D61_M_D995&unit=PC_GDP&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2010`
  6. `nasa_10_nf_tr`: `na_item=B1GQ&na_item=B5GQ&unit=CP_MEUR&sector=S1&direct=PAID&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  7. `nama_10_pc`: `unit=CP_PPS_EU27_2020_HAB&na_item=B1GQ&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2015`
  8. `demo_gind`: `indic_de=JAN&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020&sinceTimePeriod=2020` (+ все 27 стран ЕС за 2025/2026 для точного расчёта долей населения QMV: 55% государств / 65% населения)
  9. `isoc_eb_ai`: `size_emp=GE10&nace_r2=C10-S951_X_K&indic_is=E_AI_TANY&unit=PC_ENT&geo=FR&geo=IE&geo=BE&geo=AT&geo=EE&geo=EU27_2020`

### Слой 4B — World Bank API v2
- Шаблон URL: `https://api.worldbank.org/v2/country/FRA;IRL;BEL;AUT;EST;EUU;USA;CHN;RUS/indicator/{INDICATOR}?format=json&date=2010:2025&per_page=500`
- Индикаторы: `GB.XPD.RSDV.GD.ZS`, `SP.DYN.TFRT.IN`, `IP.PAT.RESD`, `TX.VAL.TECH.MF.ZS`, `NY.GDP.PCAP.CD`

### Слой 4C — Официальный бюджет ЕС (2000–2025)
- Прямая ссылка на Excel: `https://commission.europa.eu/document/download/9f334bee-d097-4b68-8f93-2225eabeb631_en?filename=eu_budget_spending_and_revenue_2000-2025.xlsx`
- Извлечение операционного бюджетного сальдо (2015–2025) для `FR`, `IE`, `BE`, `AT`, `EE`.

---

## 3. Жёсткие запреты (проверенные ловушки)
- **ЗАПРЕЩЕНО** скрейпить `eur-lex.europa.eu` (WAF JS-защита возвращает HTTP 202).
- **ЗАПРЕЩЕНО** вызывать `ec.europa.eu/commission/presscorner/api/*` (сброс соединения).
- **ЗАПРЕЩЕНО** использовать `data.consilium.europa.eu` (отключён) или `cadmus.eui.eu` (HTTP 403).
- **ЗАПРЕЩЕНО** передавать `applicant=FRST_APP` в `migr_asyappctza` (использовать строго `applicant=FRST`).
- **ЗАПРЕЩЕНО** запрашивать `B5GQ` (ВНД) в `nama_10_gdp` (он находится в `nasa_10_nf_tr`).
