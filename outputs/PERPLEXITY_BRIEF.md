# Аналитический брифинг: национальные интересы стран ЕС (`eu-national-interests-nlp`)

- **Дата генерации (UTC)**: `2026-11-30T15:40:12Z`
- **Корпус документов**: всего **615** (эмбеддинги: **615**, LLM: **612**, ошибок LLM: **3**)
- **Источники корпуса**: `cellar_eu_law`: 115, `plenary_ep`: 500
- **Модели**: эмбеддер `microsoft/harrier-oss-v1-0.6b`, LLM `nvidia/nemotron-3.5-super-vl:free`, `random_seed=42`

## 1. Итоги проверки гипотез H1 и H2 и конвергентная валидация

- **H1 (Регуляторная сверхдержава vs. Инновационный рост)** — статус: **`partially_supported`**. Core/CELLAR Axis X mean=0.127 vs IE/EE mean=-0.070 (CELLAR=0.621, FR+BE=-0.157; KW p=0.3611, MW p=0.06219).
- **H2 (Дискурсивный раскол по миграции и суверенитету)** — статус: **`supported`**. HDBSCAN found 4 clusters (noise=2.44%); Axis Y Kruskal-Wallis H=25.756, p=3.545e-05; 2 Holm-significant Axis Y country pairs.

### Конвергентная валидность (эмбеддинг-якоря vs. LLM) и непараметрические тесты

- **Ось X (Регулирование vs. Рост)**: Спирмен $\rho = 0.4362$ ($p = 8.032e-30$), Пирсон $r = 0.4768$ ($p = 4.591e-36$), $n = 612$.
- **Ось Y (Федерализм vs. Суверенитет)**: Спирмен $\rho = 0.4931$ ($p = 8.259e-39$), Пирсон $r = 0.4641$ ($p = 5.145e-34$), $n = 612$.
- **Краскел–Уоллис по странам**: Ось X $H = 4.347$ ($p = 3.611e-01$); Ось Y $H = 25.756$ ($p = 3.545e-05$).
- **Кластеризация UMAP + HDBSCAN**: кластеров **4**, шум **15** (**2.44%**).

- **Метки кластеров (c-TF-IDF)**: `K0`: european_president_europe; `K1`: products_regulation_union; `K2`: european_union_council; `K3`: european_member_union

### Статистически значимые попарные различия (Манн–Уитни U, поправка Холма–Бонферрони, p_holm < 0.05)

| Ось | Группа A | Группа B | U-статистика | p (raw) | p (Holm) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `axis_y` | `IE` | `AT` | 3219.0 | 1.359e-05 | 1.223e-04 |
| `axis_y` | `IE` | `EE` | 3166.0 | 7.466e-06 | 7.466e-05 |

## 2. Профили стран и корпуса CELLAR (с 95% бутстрап-ДИ)

| Страна / Корпус | Источник | n | Ось X (среднее) | 95% ДИ Оси X | Ось Y (среднее) | 95% ДИ Оси Y | LLM Рег. | LLM Фед. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FR` (Франция (FR)) | `plenary_ep` | 100 | -0.116 | [-0.323; +0.081] | -0.352 | [-0.515; -0.186] | +0.102 | -0.069 |
| `IE` (Ирландия (IE)) | `plenary_ep` | 100 | -0.113 | [-0.322; +0.085] | -0.600 | [-0.729; -0.462] | +0.087 | +0.042 |
| `BE` (Бельгия (BE)) | `plenary_ep` | 100 | -0.197 | [-0.387; -0.001] | -0.377 | [-0.542; -0.201] | +0.058 | +0.105 |
| `AT` (Австрия (AT)) | `plenary_ep` | 100 | -0.262 | [-0.466; -0.063] | -0.132 | [-0.290; +0.019] | +0.010 | +0.252 |
| `EE` (Эстония (EE)) | `plenary_ep` | 100 | -0.027 | [-0.207; +0.147] | -0.121 | [-0.270; +0.044] | -0.080 | +0.173 |
| `EU27_2020` (ЕС-27 (ориентир)) | `cellar_eu_law` | 115 | +0.621 | [+0.477; +0.769] | +1.376 | [+1.301; +1.450] | +0.167 | +0.596 |

## 3. Сводка макроэкономических и бюджетных показателей

| Код | Страна / Регион | НИОКР WB (% ВВП) | НИОКР Eurostat (% ВВП) | Налоги (% ВВП) | ИИ в компаниях (%) | СКР (Eurostat / WB) | Рожд. за рубежом | ВВП/ВНД (B1GQ/B5GQ) | Сальдо бюджета ЕС |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `FR` | Франция (FR) | 2.18 (2023) | 2.19 (2025) | 46.00 (2025) | 18.16 (2025) | 1.61 (2024) | 14.0% (2025) | 0.983 (2025) | -5 372.3 млн EUR (2025  -0.18% ВНД; ср. -7 277.4) |
| `IE` | Ирландия (IE) | 1.59 (2023) | 1.49 (2025) | 22.70 (2025) | 19.64 (2025) | 1.47 (2024) | 23.3% (2025) | 1.401 (2025) | -511.6 млн EUR (2025  -0.12% ВНД; ср. -368.3) |
| `BE` | Бельгия (BE) | 3.27 (2023) | 3.34 (2025) | 44.70 (2025) | 34.54 (2025) | 1.44 (2024) | 20.2% (2025) | 0.986 (2025) | +622.1 млн EUR (2025  +0.10% ВНД; ср. -374.9) |
| `AT` | Австрия (AT) | 3.26 (2023) | 3.36 (2025) | 43.90 (2025) | 29.95 (2025) | 1.31 (2024) | 22.5% (2025) | 0.989 (2025) | -851.2 млн EUR (2025  -0.17% ВНД; ср. -1 111.4) |
| `EE` | Эстония (EE) | 1.84 (2023) | 2.08 (2025) | 36.60 (2025) | 23.40 (2025) | 1.18 (2024) | 17.8% (2025) | 1.010 (2025) | +573.0 млн EUR (2025  +1.41% ВНД; ср. +649.7) |
| `EU27_2020` | ЕС-27 (ориентир) | 2.26 (2023) | 2.26 (2024) | 40.70 (2025) | 19.95 (2025) | 1.53 (2021) | — | 1.002 (2025) | — |
| `USA` | США (USA) | 3.45 (2023) | 3.44 (2024) | — | — | 1.63 (2024) | — | — | — |
| `CHN` | Китай (CHN) | 2.58 (2023) | 2.69 (2024) | — | — | 1.01 (2024) | — | — | — |
| `RUS` | Россия (RUS) | 0.94 (2024) | — | — | — | 1.42 (2024) | — | — | — |

## 4. Голосования в Совете ЕС, веса QMV и сплочённость ЕП-10

- Охвачено государств Совета ЕС: **27**, сумма долей населения QMV: **100.00%**.

| Код | Страна | Всего голосований | С большинством, % | Против, % | Воздержались, % | Доля населения QMV, % |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `AT` | Австрия (AT) | 645 | 92.87% | 1.55% | 5.58% | 2.04% |
| `BE` | Бельгия (BE) | 645 | 95.04% | 0.15% | 4.81% | 2.65% |
| `EE` | Эстония (EE) | 645 | 97.36% | 0.62% | 2.02% | 0.30% |
| `FR` | Франция (FR) | 645 | 99.69% | 0.15% | 0.15% | 15.29% |
| `IE` | Ирландия (IE) | 601 | 99.17% | 0.33% | 0.50% | 1.22% |

### Матрица коалиций между целевыми странами в Совете ЕС

| Пара стран | Совпадение голосований | Общих актов |
| :---: | :---: | :---: |
| `FR` – `IE` | 0.988 | 601 |
| `EE` – `FR` | 0.971 | 645 |
| `EE` – `IE` | 0.963 | 601 |
| `BE` – `FR` | 0.947 | 645 |
| `BE` – `IE` | 0.940 | 601 |
| `BE` – `EE` | 0.932 | 645 |
| `AT` – `FR` | 0.929 | 645 |
| `AT` – `IE` | 0.927 | 601 |
| `AT` – `EE` | 0.915 | 645 |
| `AT` – `BE` | 0.896 | 645 |

### Сплочённость национальных делегаций в ЕП 10-го созыва (Agreement Index)

| Код | Депутатов (MEP) | Проанализировано голосований | Средний Agreement Index |
| :---: | :---: | :---: | :---: |
| `AT` | 20 | 209 | 0.487 |
| `BE` | 22 | 209 | 0.571 |
| `EE` | 7 | 209 | 0.701 |
| `FR` | 83 | 209 | 0.485 |
| `IE` | 14 | 209 | 0.563 |

## 5. Репрезентативные дословные цитаты (20 шт.)

1. **`ep_AT_201007-13-9`** (`AT`, `plenary_ep`, `2020-10-07`, домен `economy_tax_competitiveness`, `reg=+0.80`, `fed=+0.90`): «Without direct and uniform European supervision, the next accounting scandal won't be long in coming.»
2. **`ep_AT_260121-19-69`** (`AT`, `plenary_ep`, `2026-01-21`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-1.00`): «There is still no talk of effective external border protection, a real turnaround, a fortress Europe, as we demand.»
3. **`ep_AT_260211-22-17`** (`AT`, `plenary_ep`, `2026-02-11`, домен `other`, `reg=+0.00`, `fed=+0.20`): «A European education area must therefore ensure equal access to education and lifelong learning for everyone, regardless of social and economic conditions, place of residence, age or gender.»
4. **`ep_AT_260310-36-54`** (`AT`, `plenary_ep`, `2026-03-10`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=-1.00`): «Because defense is and remains a core competence of sovereign states.»
5. **`ep_AT_240917-3-41`** (`AT`, `plenary_ep`, `2024-09-17`, домен `tech_regulation_ai`, `reg=-0.90`, `fed=-0.80`): «This is one of the most anti-freedom and authoritarian laws in the history of the EU»
6. **`ep_BE_230509-4-43`** (`BE`, `plenary_ep`, `2023-05-09`, домен `economy_tax_competitiveness`, `reg=+0.70`, `fed=-0.80`): «It’s austerity 2.0, more power for the European Commission, easier sanctions and a permanent bargain between neoliberal reforms and budget cuts.»
7. **`ep_BE_260121-19-31`** (`BE`, `plenary_ep`, `2026-01-21`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-1.00`): «stop immigration and start remigration: that is the heart of the matter here. Europe is in an existential crisis. Our unique civilization is in danger of being wiped out.»
8. **`ep_BE_211005-13-3`** (`BE`, `plenary_ep`, `2021-10-05`, домен `other`, `reg=+0.00`, `fed=+0.00`): «it is important, and you said it, that we call for an immediate ceasefire, that we give humanitarian access to the people who need it most»
9. **`ep_BE_201123-21-1`** (`BE`, `plenary_ep`, `2020-11-23`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=+0.80`): «We need to reduce our dependency on third countries in strategic sectors.»
10. **`ep_BE_220119-16-29`** (`BE`, `plenary_ep`, `2022-01-19`, домен `tech_regulation_ai`, `reg=+0.80`, `fed=+0.60`): «Big tech will no longer be able to operate without rules and without accountability. Safety over economic profit.»
11. **`ep_EE_250709-4-27`** (`EE`, `plenary_ep`, `2025-07-09`, домен `economy_tax_competitiveness`, `reg=-0.80`, `fed=-0.90`): «own resources means new taxes. So, what very many of you want here is to have new taxes. So, it means to open the Treaties to more federalise the financial policy for the EU to get taxes directly from companies to the EU budget, not to Member States.»
12. **`ep_EE_221123-2-31`** (`EE`, `plenary_ep`, `2022-11-23`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-0.80`): «no, the border is closed. You are not refugees, you’re illegal migrants who are tried to enter the EU and there is no right for that.»
13. **`ep_EE_210915-11-6`** (`EE`, `plenary_ep`, `2021-09-15`, домен `other`, `reg=+0.00`, `fed=+0.50`): «This report asks for the inclusion of gender—based violence in the list of crimes under Article 83(1) TFEU.»
14. **`ep_EE_251216-38-17`** (`EE`, `plenary_ep`, `2025-12-16`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=+0.80`): «This is a conscious, hostile and cynical hybrid attack on the European Union.»
15. **`ep_EE_260616-2-42`** (`EE`, `plenary_ep`, `2026-06-16`, домен `tech_regulation_ai`, `reg=+0.20`, `fed=+0.80`): «Recent developments in artificial intelligence, including restrictions on access to the most advanced models, have shown how quickly Europe can become dependent on technology beyond our control.»
16. **`cellar_32022R2554`** (`EU27_2020`, `cellar_eu_law`, `2022-12-14`, домен `economy_tax_competitiveness`, `reg=+0.60`, `fed=+0.80`): «Having regard to the Treaty on the Functioning of the European Union, and in particular Article 114 thereof»
17. **`cellar_32024R1356`** (`EU27_2020`, `cellar_eu_law`, `2024-05-14`, домен `migration_demography_identity`, `reg=+0.60`, `fed=+0.40`): «Border control should help to reduce illegal migration, to combat the smuggling and trafficking of human beings, and to prevent any threat to the Member States’ internal security, public policy, public health and international relations.»
18. **`cellar_32024R1719`** (`EU27_2020`, `cellar_eu_law`, `2024-06-20`, домен `other`, `reg=+0.00`, `fed=+0.00`): «correcting the Spanish language version of Regulation (EU) No 142/2011»
19. **`cellar_32023R2844`** (`EU27_2020`, `cellar_eu_law`, `2023-12-13`, домен `sovereignty_institutions_foreign`, `reg=+0.30`, `fed=+0.70`): «In order to achieve a fully functional area of freedom, security and justice, it is important that all Member States seek to reduce any existing disparities regarding digitalisation of systems.»
20. **`cellar_32022R1925`** (`EU27_2020`, `cellar_eu_law`, `2022-09-14`, домен `tech_regulation_ai`, `reg=+0.80`, `fed=+0.90`): «A small number of large undertakings providing core platform services have emerged with considerable economic power that could qualify them to be designated as gatekeepers pursuant to this Regulation.»

## 6. Сформированные визуализации (`outputs/figures/`)

- `01_discursive_axes_scatter.{png,svg}` — Позиционирование стран и EU27 по осям X/Y
- `02_umap_clusters.{png,svg}` — Семантическая карта UMAP + HDBSCAN + метки c-TF-IDF
- `03_council_coalitions_network.{png,svg}` — Backbone-граф Совета ЕС (q >= 0.85)
- `04_eu_budget_net_balances.{png,svg}` — Операционное сальдо бюджета ЕС (2015–2025)
- `05_demography_migration_replacement.{png,svg}` — Демография, миграция и убежище
- `06_tech_tax_paradox.{png,svg}` — НИОКР (% ВВП) и искажение ВВП/ВНД Ирландии
- `07_nlp_validation.{png,svg}` — Конвергентная валидация и скобки Холма по оси Y
- `08_council_clustermap.{png,svg}` — Тепловая карта коалиций Совета ЕС (27×27, Ward)
- `09_country_parallel_profile.{png,svg}` — Параллельные координаты 5 стран (z-шкала)

## 7. Генерация дополнительных графиков по таблицам (для Perplexity)

Все вычисленные таблицы доступны в `outputs/tables/*.csv`. На их основе можно самостоятельно построить дополнительные визуализации:
- `outputs/tables/country_nlp_profile.csv` — профили стран по осям X/Y и LLM
- `outputs/tables/umap_clusters.csv` — 2D UMAP-координаты 615 документов и кластеры
- `outputs/tables/council_alliances.csv` — матрица коалиций Совета ЕС 27×27
- `outputs/tables/council_country_stats.csv` — доля QMV и % согласия с большинством
- `outputs/tables/ep10_cohesion.csv` — сплочённость делегаций в ЕП 10-го созыва
- `outputs/tables/eu_budget_balance.csv` — чистое сальдо бюджета ЕС (2015–2025)
- `outputs/tables/eurostat_macro.csv` и `outputs/tables/worldbank_indicators.csv` — макроэкономика, НИОКР и демография
