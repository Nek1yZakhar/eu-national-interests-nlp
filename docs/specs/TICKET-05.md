# TICKET-05: CUDA-эмбеддинги, LLM-разметка и статистика (`embed`, `classify`, `analyze`)

**Статус**: `pending` · **Автор**: Захар · **Ветка**: `feat/ticket-05-nlp-stats`

---

## 1. Контекст, базовое состояние и цель

- **Базовое состояние**: В [`embedder.py`](../../src/eu_interests/nlp/embedder.py), [`classifier.py`](../../src/eu_interests/nlp/classifier.py), [`anchors.py`](../../src/eu_interests/nlp/anchors.py), [`clustering.py`](../../src/eu_interests/analytics/clustering.py), [`stats.py`](../../src/eu_interests/analytics/stats.py) и [`aggregator.py`](../../src/eu_interests/analytics/aggregator.py) находятся заглушки. Схема [`AnnotationRecord`](../../src/eu_interests/schemas.py#L39-L43) привязана к `doc_id`.
- **Цель**: Вычислить CUDA-эмбеддинги корпуса, выполнить структурированную разметку, построить якорные оси и кластеры, доказать конвергентную валидность и сформировать витрину данных для `TICKET-06` и агента Perplexity.

---

## 2. Форензика данных, точные контракты и RCA

1. **VRAM-лимит (RTX 3050 Laptop, 4096 MiB)**: Длинные акты CELLAR при отсутствии `max_seq_length` вызывают `torch.OutOfMemoryError` на механизме внимания. Жёсткое ограничение `max_seq_length = 512`, `fp16`, `batch_size = 8`, `torch.inference_mode()` и явная очистка VRAM (`del model; gc.collect(); torch.cuda.empty_cache()`) в `finally`.
2. **Один файл эмбеддингов**: Хранение в одном `data/processed/embeddings.parquet` (`doc_id: str`, `embedding: list[float32]`) исключает рассинхрон строк, возможный при дублировании `.parquet + .npy`.
3. **Resumable JSONL**: Строки в `data/processed/llm_annotations_raw.jsonl` валидируются как `AnnotationRecord` (`doc_id` + поля `DocumentAnnotation`), пишутся по одной с `flush()`. Повреждённая последняя строка после сбоя безопасно игнорируется при чтении кэша.

---

## 3. Целевая архитектура, контракты и Edge Cases

### 3.1. Эмбеддинги (`embedder.py`)
- Проверка `if settings.require_cuda and not torch.cuda.is_available(): raise RuntimeError(...)`.
- Модель `microsoft/harrier-oss-v1-0.6b`, `model_kwargs={"torch_dtype": torch.float16}`, `max_seq_length=512`, `normalize_embeddings=True`, `batch_size=8` (с fallback на `batch_size=4` при CUDA OOM).
- Выход: `data/processed/embeddings.parquet`.

### 3.2. LLM-разметка (`classifier.py`)
- Поддержка `settings.llm_provider == "openrouter"` (OpenAI-compatible `/chat/completions`, модель `settings.openrouter_model`, проверка непустого `OPENROUTER_API_KEY` до старта, без логирования заголовка `Authorization`, троттлинг и ретраи `tenacity` на `429/502/503`) и опционально `"ollama"`.
- Текст документа обрезается до `3 500` символов, промпт требует строгий JSON по схеме `DocumentAnnotation`. При невалидном JSON — до 2 повторных попыток с исправляющей подсказкой; при повторном провале — запись `doc_id` в `data/processed/llm_failed_ids.txt` без падения всего прогона.

### 3.3. Якорные оси (`anchors.py`)
По 8 якорных фраз на каждый полюс (зафиксированы в коде, без выдумывания):
- **Ось X (`axis_x_reg_vs_innov`)**:
  - `+` (*Regulatory Control*): `"Strict binding regulation and mandatory compliance audits for AI systems"`, `"Preventive risk assessment, algorithmic transparency, and fundamental rights protection"`, `"Harmonized EU supervisory authority with fines for non-compliance"`, `"Mandatory data governance, content moderation, and platform accountability"`, `"Precautionary principle over rapid market deployment"`, `"Strict antitrust enforcement and gatekeeper obligations"`, `"Mandatory sustainability reporting and supply chain due diligence"`, `"Public oversight and regulatory guardrails for digital markets"`.
  - `-` (*Deregulation & Growth*): `"Cut red tape and reduce regulatory burden on startups and SMEs"`, `"Pro-innovation deregulation to boost European competitiveness and productivity"`, `"Lower corporate taxes and flexible labor markets to attract foreign capital"`, `"Market-driven growth and light-touch governance for emerging technologies"`, `"Avoid overregulation that drives tech investment to the United States"`, `"Simplify licensing and accelerate industrial permitting"`, `"Entrepreneurial freedom, venture capital, and digital single market scale"`, `"Regulatory sandboxes instead of rigid ex-ante prohibitions"`.
- **Ось Y (`axis_y_fed_vs_sov`)**:
  - `+` (*Supranational Federalism*): `"Deeper European integration and qualified majority voting in the Council"`, `"Stronger European Parliament powers and federal fiscal capacity"`, `"Common EU industrial policy and joint European borrowing"`, `"European strategic autonomy through unified supranational institutions"`, `"EU-level solidarity mechanism for asylum and migration sharing"`, `"Abolish national veto in foreign and tax policy"`, `"Pooling sovereignty to act as a unified geopolitical power"`, `"Harmonized European Union rules superseding national fragmentation"`.
  - `-` (*National Sovereignty*): `"Protect national sovereignty and member state veto rights"`, `"Strict national border control and zero mandatory migrant quotas"`, `"Taxation and fiscal policy must remain strictly national competences"`, `"Subsidiarity and returning powers from Brussels to national parliaments"`, `"Prevent excessive EU centralisation and bureaucratic overreach"`, `"Defend national industrial interests and energy mix autonomy"`, `"Frugal budget discipline without EU-wide debt mutualisation"`, `"National constitutional identity takes precedence over supranational mandates"`.
- Проекция: `raw_score = cos(e_d, c_pos) - cos(e_d, c_neg)` (с проверкой `norm > 0`), затем z-стандартизация `(raw - mean) / std` с явной защитой `std == 0 -> 0.0`.

### 3.4. Кластеризация, статистика и витрина (`clustering.py`, `stats.py`, `aggregator.py`)
- **UMAP + HDBSCAN**: `UMAP(n_components=2, metric="cosine", n_neighbors=15, min_dist=0.1, random_state=42)` + `HDBSCAN(min_cluster_size=15, min_samples=5)`. Кластеры `-1` (шум) сохраняются в `umap_clusters.csv` с меткой `"noise"`, c-TF-IDF (с защитой деления на `0` при пустых кластерах) строится только для кластеров `>= 0`.
- **Статистика (`stats.py`)**:
  - Конвергентная валидация: корреляции Спирмена `rho` и Пирсона `r` (+ p-value) между `axis_x` и `regulatory_vs_innovation_score`, и между `axis_y` и `sovereignty_vs_supranational_score`.
  - 95% бутстрап-ДИ (`n=1000`, `seed=42`) по странам/корпусам.
  - Тест Краскела–Уоллиса по 5 странам + попарные тесты Манна–Уитни U с поправкой **Холма–Бонферрони** (10 пар).
- **Выходы (без `NaN`/`Infinity`)**:
  - `outputs/validation_metrics.json`
  - `outputs/summary_report.json` (включая агрегаты по странам, гипотезы H1/H2 и топ-цитаты)
  - `outputs/tables/country_nlp_profile.csv` (`country,source,n_docs,axis_x_mean,axis_x_ci_low,axis_x_ci_high,axis_y_mean,axis_y_ci_low,axis_y_ci_high,llm_reg_mean,llm_fed_mean`)
  - `outputs/tables/umap_clusters.csv` (`doc_id,source,country,umap_x,umap_y,cluster_id,cluster_label`)
  - `outputs/tables/evidence_quotes.csv` (`doc_id,source,country,date,primary_domain,regulatory_vs_innovation_score,sovereignty_vs_supranational_score,evidence_quote`)

### 3.5. Тесты
- [`tests/test_anchors_stats.py`](../../tests/test_anchors_stats.py) (NEW): тесты косинусных проекций, `std == 0` guard в z-score, бутстрап-ДИ, поправки Холма–Бонферрони и отсутствия `NaN` в JSON-выходах.

---

## 4. Интерактивный чеклист приёмки

- [ ] `uv run pytest tests/test_anchors_stats.py tests/test_schemas.py` проходит 100%.
- [ ] `uv run python -m eu_interests.cli embed` выполняется на CUDA (`RTX 3050`) и создаёт `data/processed/embeddings.parquet`.
- [ ] `uv run python -m eu_interests.cli classify` создаёт валидный `data/processed/llm_annotations_raw.jsonl` (все записи проходят `AnnotationRecord`).
- [ ] `uv run python -m eu_interests.cli analyze` формирует `outputs/validation_metrics.json`, `outputs/summary_report.json`, `country_nlp_profile.csv`, `umap_clusters.csv`, `evidence_quotes.csv`.
- [ ] `uv run ruff check .` проходит без ошибок.
