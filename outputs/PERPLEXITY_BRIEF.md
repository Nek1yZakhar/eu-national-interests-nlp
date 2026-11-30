# Аналитический брифинг: национальные интересы стран ЕС (`eu-national-interests-nlp`)

- **Дата генерации (UTC)**: `2026-11-30T17:00:13Z`
- **Корпус документов**: всего **615** (эмбеддинги: **615**, LLM: **612**, ошибок LLM: **3**)
- **Источники корпуса**: `cellar_eu_law`: 115, `plenary_ep`: 500
- **Модели**: эмбеддер `microsoft/harrier-oss-v1-0.6b`, LLM `nvidia/nemotron-3.5-super-vl:free`, `random_seed=42`

## 1. Итоги проверки гипотез H1 и H2 и конвергентная валидация

- **H1 (Регуляторная сверхдержава vs. Инновационный рост)** — статус: **`partially_supported`**. Core/CELLAR Axis X mean=0.127 vs IE/EE mean=-0.070 (CELLAR=0.621, FR+BE=-0.157; KW p=0.3611, MW p=0.06219).
- **H2 (Дискурсивный раскол по миграции и суверенитету)** — статус: **`supported`**. HDBSCAN found 5 clusters (noise=2.80%); Axis Y Kruskal-Wallis H=25.756, p=3.545e-05; 2 Holm-significant Axis Y country pairs.

### Конвергентная валидность (эмбеддинг-якоря vs. LLM) и непараметрические тесты

- **Ось X (полный корпус, Регулирование vs. Рост)**: Спирмен $\rho = 0.4362$ ($p = 8.032e-30$), Пирсон $r = 0.4768$ ($p = 4.591e-36$), $n = 612$.
- **Ось Y (полный корпус, Федерализм vs. Суверенитет)**: Спирмен $\rho = 0.4931$ ($p = 8.259e-39$), Пирсон $r = 0.4641$ ($p = 5.145e-34$), $n = 612$.
- **Ось X (только речи ЕП)**: Спирмен $\rho = 0.3990$ ($p = 1.894e-20$), Пирсон $r = 0.4533$ ($p = 1.333e-26$), $n = 498$.
- **Ось Y (только речи ЕП)**: Спирмен $\rho = 0.3302$ ($p = 3.928e-14$), Пирсон $r = 0.3134$ ($p = 8.173e-13$), $n = 498$.
- **Краскел–Уоллис по 5 странам ЕП**: Ось X $H = 4.347$ ($p = 3.611e-01$); Ось Y $H = 25.756$ ($p = 3.545e-05$).
- **Кластеризация UMAP + HDBSCAN (500 речей ЕП)**: кластеров **5**, шум **14** (**2.80%**).

- **Метки кластеров (c-TF-IDF)**: `K0`: tax | money | corruption; `K1`: energy | commissioner | climate; `K2`: ukraine | war | russia; `K3`: data | digital | artificial; `K4`: media | online | women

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
| `EU27_2020` | ЕС-27 (ориентир) | 2.26 (2023) | 2.26 (2024) | 40.70 (2025) | 19.95 (2025) | 1.34 (2024) | — | 1.002 (2025) | — |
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

### Позиции LLM по миграции и технологической зависимости от США

| Поле | Страна | Позиция (stance) | N | Доля (примен.), % |
| :--- | :---: | :--- | :---: | :---: |
| `migration_identity_stance` | `AT` | `security_border_control` | 7 | 53.9% |
| `migration_identity_stance` | `AT` | `humanitarian_open` | 3 | 23.1% |
| `migration_identity_stance` | `AT` | `restrictive_identity` | 2 | 15.4% |
| `migration_identity_stance` | `AT` | `economic_integration` | 1 | 7.7% |
| `migration_identity_stance` | `BE` | `security_border_control` | 8 | 44.4% |
| `migration_identity_stance` | `BE` | `humanitarian_open` | 5 | 27.8% |
| `migration_identity_stance` | `BE` | `restrictive_identity` | 3 | 16.7% |
| `migration_identity_stance` | `BE` | `economic_integration` | 2 | 11.1% |
| `migration_identity_stance` | `EE` | `security_border_control` | 10 | 62.5% |
| `migration_identity_stance` | `EE` | `restrictive_identity` | 3 | 18.8% |
| `migration_identity_stance` | `EE` | `humanitarian_open` | 2 | 12.5% |
| `migration_identity_stance` | `EE` | `economic_integration` | 1 | 6.2% |
| `migration_identity_stance` | `EU27_2020` | `security_border_control` | 25 | 92.6% |
| `migration_identity_stance` | `EU27_2020` | `economic_integration` | 1 | 3.7% |
| `migration_identity_stance` | `EU27_2020` | `humanitarian_open` | 1 | 3.7% |
| `migration_identity_stance` | `FR` | `restrictive_identity` | 8 | 42.1% |
| `migration_identity_stance` | `FR` | `security_border_control` | 7 | 36.8% |
| `migration_identity_stance` | `FR` | `humanitarian_open` | 4 | 21.1% |
| `migration_identity_stance` | `IE` | `humanitarian_open` | 8 | 57.1% |
| `migration_identity_stance` | `IE` | `security_border_control` | 5 | 35.7% |
| `migration_identity_stance` | `IE` | `economic_integration` | 1 | 7.1% |
| `us_tech_dependency_frame` | `AT` | `promotes_eu_autonomy` | 6 | 50.0% |
| `us_tech_dependency_frame` | `AT` | `warns_us_dependency` | 6 | 50.0% |
| `us_tech_dependency_frame` | `BE` | `warns_us_dependency` | 7 | 50.0% |
| `us_tech_dependency_frame` | `BE` | `promotes_eu_autonomy` | 6 | 42.9% |
| `us_tech_dependency_frame` | `BE` | `favorable_to_us_capital` | 1 | 7.1% |
| `us_tech_dependency_frame` | `EE` | `promotes_eu_autonomy` | 9 | 75.0% |
| `us_tech_dependency_frame` | `EE` | `warns_us_dependency` | 3 | 25.0% |
| `us_tech_dependency_frame` | `EU27_2020` | `promotes_eu_autonomy` | 9 | 100.0% |
| `us_tech_dependency_frame` | `FR` | `warns_us_dependency` | 12 | 57.1% |
| `us_tech_dependency_frame` | `FR` | `promotes_eu_autonomy` | 9 | 42.9% |
| `us_tech_dependency_frame` | `IE` | `warns_us_dependency` | 1 | 100.0% |

### Топ политических фракций ЕП по странам (`ep_political_group_profile.csv`)

| Страна | Фракция | N | Доля, % | Ось X (ЕП) | Ось Y (ЕП) | LLM Рег. | LLM Фед. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FR` | Renew Europe Group | 23 | 23.0% | +0.040 | +0.183 | +0.087 | +0.283 |
| `FR` | Identity and Democracy Group | 20 | 20.0% | -0.010 | -0.326 | +0.015 | -0.625 |
| `FR` | Group of the Greens/European Free Alliance | 15 | 15.0% | +0.026 | -0.084 | +0.347 | +0.233 |
| `IE` | The Left group in the European Parliament - GUE/NGL | 39 | 39.0% | +0.156 | -0.626 | +0.169 | -0.321 |
| `IE` | Group of the European People's Party (Christian Democrats) | 28 | 28.0% | -0.368 | +0.180 | -0.086 | +0.364 |
| `IE` | Renew Europe Group | 22 | 22.0% | +0.342 | -0.627 | +0.114 | +0.227 |
| `BE` | Group of the European People's Party (Christian Democrats) | 23 | 23.0% | +0.483 | -0.153 | +0.161 | +0.396 |
| `BE` | European Conservatives and Reformists Group | 22 | 22.0% | -0.378 | +0.267 | -0.018 | -0.009 |
| `BE` | Group of the Progressive Alliance of Socialists and Democrats in the European Parliament | 17 | 17.0% | +0.230 | -0.193 | +0.041 | +0.241 |
| `AT` | Group of the European People's Party (Christian Democrats) | 41 | 41.0% | -0.301 | +0.261 | -0.017 | +0.293 |
| `AT` | Group of the Progressive Alliance of Socialists and Democrats in the European Parliament | 28 | 28.0% | +0.075 | +0.388 | +0.243 | +0.521 |
| `AT` | Group of the Greens/European Free Alliance | 8 | 8.0% | -0.070 | +0.475 | +0.087 | +0.287 |
| `EE` | Renew Europe Group | 41 | 41.0% | +0.177 | +0.476 | -0.048 | +0.343 |
| `EE` | Group of the European People's Party (Christian Democrats) | 17 | 17.0% | -0.453 | +0.598 | -0.171 | +0.423 |
| `EE` | Identity and Democracy Group | 17 | 17.0% | -0.057 | -0.080 | -0.106 | -0.447 |

## 5. Репрезентативные дословные цитаты (24 шт.)

1. **`ep_FR_260428-36-11`** (`FR`, `plenary_ep`, `2026-04-28`, домен `tech_regulation_ai`, `reg=+0.70`, `fed=+0.40`): «Europe is not a digital colony of the United States, that neither Trump, nor Apple, nor Google, nor Meta, nor OpenAI and others are our masters.»
2. **`ep_IE_260429-36-41`** (`IE`, `plenary_ep`, `2026-04-29`, домен `tech_regulation_ai`, `reg=+0.80`, `fed=+0.60`): «Platforms cannot keep profiting from abuse while pretending they're powerless to stop it.»
3. **`ep_BE_220119-16-29`** (`BE`, `plenary_ep`, `2022-01-19`, домен `tech_regulation_ai`, `reg=+0.80`, `fed=+0.60`): «Big tech will no longer be able to operate without rules and without accountability. Safety over economic profit.»
4. **`ep_AT_240917-3-41`** (`AT`, `plenary_ep`, `2024-09-17`, домен `tech_regulation_ai`, `reg=-0.90`, `fed=-0.80`): «This is one of the most anti-freedom and authoritarian laws in the history of the EU»
5. **`ep_EE_260616-2-42`** (`EE`, `plenary_ep`, `2026-06-16`, домен `tech_regulation_ai`, `reg=+0.20`, `fed=+0.80`): «Recent developments in artificial intelligence, including restrictions on access to the most advanced models, have shown how quickly Europe can become dependent on technology beyond our control.»
6. **`cellar_32022R1925`** (`EU27_2020`, `cellar_eu_law`, `2022-09-14`, домен `tech_regulation_ai`, `reg=+0.80`, `fed=+0.90`): «A small number of large undertakings providing core platform services have emerged with considerable economic power that could qualify them to be designated as gatekeepers pursuant to this Regulation.»
7. **`ep_FR_251007-2-20`** (`FR`, `plenary_ep`, `2025-10-07`, домен `economy_tax_competitiveness`, `reg=+0.20`, `fed=+0.90`): «we must finalize the single market, because its standards are our best lever for establishing a balance of power, particularly vis-à-vis the United States.»
8. **`ep_IE_220623-3-17`** (`IE`, `plenary_ep`, `2022-06-23`, домен `economy_tax_competitiveness`, `reg=+0.20`, `fed=-0.80`): «Sinn Féin rejects centralisation of tax powers and defends unanimity on such crucial matters.»
9. **`ep_BE_230509-4-43`** (`BE`, `plenary_ep`, `2023-05-09`, домен `economy_tax_competitiveness`, `reg=+0.70`, `fed=-0.80`): «It’s austerity 2.0, more power for the European Commission, easier sanctions and a permanent bargain between neoliberal reforms and budget cuts.»
10. **`ep_AT_201007-13-9`** (`AT`, `plenary_ep`, `2020-10-07`, домен `economy_tax_competitiveness`, `reg=+0.80`, `fed=+0.90`): «Without direct and uniform European supervision, the next accounting scandal won't be long in coming.»
11. **`ep_EE_250709-4-27`** (`EE`, `plenary_ep`, `2025-07-09`, домен `economy_tax_competitiveness`, `reg=-0.80`, `fed=-0.90`): «own resources means new taxes. So, what very many of you want here is to have new taxes. So, it means to open the Treaties to more federalise the financial policy for the EU to get taxes directly from companies to the EU budget, not to Member States.»
12. **`cellar_32022R2554`** (`EU27_2020`, `cellar_eu_law`, `2022-12-14`, домен `economy_tax_competitiveness`, `reg=+0.60`, `fed=+0.80`): «Having regard to the Treaty on the Functioning of the European Union, and in particular Article 114 thereof»
13. **`ep_FR_230201-8-24`** (`FR`, `plenary_ep`, `2023-02-01`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-1.00`): «The only lasting and humane solution is to dissuade them from leaving, prevent them from entering and systematically expel them if they arrive.»
14. **`ep_IE_220308-9-77`** (`IE`, `plenary_ep`, `2022-03-08`, домен `migration_demography_identity`, `reg=+0.00`, `fed=+0.00`): «we must show solidarity in welcoming the people of Ukraine into our homes, our communities and into our nations»
15. **`ep_BE_260121-19-31`** (`BE`, `plenary_ep`, `2026-01-21`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-1.00`): «stop immigration and start remigration: that is the heart of the matter here. Europe is in an existential crisis. Our unique civilization is in danger of being wiped out.»
16. **`ep_AT_260121-19-69`** (`AT`, `plenary_ep`, `2026-01-21`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-1.00`): «There is still no talk of effective external border protection, a real turnaround, a fortress Europe, as we demand.»
17. **`ep_EE_221123-2-31`** (`EE`, `plenary_ep`, `2022-11-23`, домен `migration_demography_identity`, `reg=+0.00`, `fed=-0.80`): «no, the border is closed. You are not refugees, you’re illegal migrants who are tried to enter the EU and there is no right for that.»
18. **`cellar_32024R1356`** (`EU27_2020`, `cellar_eu_law`, `2024-05-14`, домен `migration_demography_identity`, `reg=+0.60`, `fed=+0.40`): «Border control should help to reduce illegal migration, to combat the smuggling and trafficking of human beings, and to prevent any threat to the Member States’ internal security, public policy, public health and international relations.»
19. **`ep_FR_210608-6-9`** (`FR`, `plenary_ep`, `2021-06-08`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=-1.00`): «the establishment of the European Union's own resources is a new example of the unabashed opportunism of those who want to free themselves from the treaties to install a federal system»
20. **`ep_IE_210209-10-7`** (`IE`, `plenary_ep`, `2021-02-09`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=-1.00`): «It’s for the people of Yemen to decide that, not the EU, Saudi Arabia or the UAE, not the US, not Russia, not China or anyone else.»
21. **`ep_BE_201123-21-1`** (`BE`, `plenary_ep`, `2020-11-23`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=+0.80`): «We need to reduce our dependency on third countries in strategic sectors.»
22. **`ep_AT_260310-36-54`** (`AT`, `plenary_ep`, `2026-03-10`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=-1.00`): «Because defense is and remains a core competence of sovereign states.»
23. **`ep_EE_251216-38-17`** (`EE`, `plenary_ep`, `2025-12-16`, домен `sovereignty_institutions_foreign`, `reg=+0.00`, `fed=+0.80`): «This is a conscious, hostile and cynical hybrid attack on the European Union.»
24. **`cellar_32023R2844`** (`EU27_2020`, `cellar_eu_law`, `2023-12-13`, домен `sovereignty_institutions_foreign`, `reg=+0.30`, `fed=+0.70`): «In order to achieve a fully functional area of freedom, security and justice, it is important that all Member States seek to reduce any existing disparities regarding digitalisation of systems.»

## 6. Сформированные визуализации (`outputs/figures/`)

- `01_discursive_axes_scatter.{png,svg}` — Позиционирование стран (общая + ЕП)
- `02_umap_clusters.{png,svg}` — Карта UMAP + HDBSCAN (500 речей ЕП, c-TF-IDF)
- `03_council_coalitions_network.{png,svg}` — Совет ЕС (QMV) vs сплочённость ЕП-10
- `04_eu_budget_net_balances.{png,svg}` — Операционное сальдо бюджета ЕС (2015–2025)
- `05_demography_migration_replacement.{png,svg}` — Демография (СКР 1.34) и убежище
- `06_tech_tax_paradox.{png,svg}` — Налоги, НИОКР (2025), ИИ и ВВП/ВНД Ирландии
- `07_nlp_validation.{png,svg}` — Конвергентная валидация и скобки Холма по оси Y
- `08_council_clustermap.{png,svg}` — Тепловая карта коалиций Совета ЕС (27×27)
- `09_country_parallel_profile.{png,svg}` — Профиль 5 стран (шкала ЕП и НИОКР 2025)
- `10_llm_stances_migration_tech.{png,svg}` — Позиции LLM (миграция и бигтех США)

## 7. Генерация дополнительных графиков по таблицам (для Perplexity)

Все вычисленные таблицы доступны в `outputs/tables/*.csv`. На их основе можно самостоятельно построить дополнительные визуализации:
- `outputs/tables/corpus_scored.csv` — пообъектные оценки 615 документов (без текста)
- `outputs/tables/llm_stances_by_country.csv` — позиции LLM (миграция и бигтех)
- `outputs/tables/ep_political_group_profile.csv` — профиль ЕП по фракциям
- `outputs/tables/country_nlp_profile.csv` — профили стран (общая + ЕП шкалы)
- `outputs/tables/umap_clusters.csv` — 2D UMAP-координаты 500 речей ЕП и кластеры
- `outputs/tables/council_alliances.csv` — матрица коалиций Совета ЕС 27×27
- `outputs/tables/council_country_stats.csv` — доля QMV и % согласия с большинством
- `outputs/tables/ep10_cohesion.csv` — сплочённость делегаций в ЕП 10-го созыва
- `outputs/tables/eu_budget_balance.csv` — чистое сальдо бюджета ЕС (2015–2025)
- `outputs/tables/eurostat_macro.csv` и `outputs/tables/worldbank_indicators.csv` — макроэкономика, НИОКР и демография
