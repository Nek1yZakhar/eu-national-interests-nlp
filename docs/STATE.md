# Состояние проекта и дорожная карта (`eu-national-interests-nlp`)

**Автор**: Захар  
**Текущий этап**: `RELEASE-0.3.0` (`TICKET-07`: методологический и визуальный рефакторинг)

## Завершённые тикеты (последние 3)

### `TICKET-07` — Методологический и визуальный рефакторинг (`v0.3.0`) — `done`
Раздельная z-стандартизация (`z_all` vs `z_ep`), выгрузка `corpus_scored.csv` (615 строк), `llm_stances_by_country.csv` и `ep_political_group_profile.csv`, 24 стратифицированные цитаты (по 4 на группу), BERTopic UMAP+HDBSCAN строго на 500 речах ЕП (5 кластеров, 2.80% шума) с процедурными стоп-словами c-TF-IDF, переработка графиков `01`–`09` + добавлен `10_llm_stances_migration_tech`.

### `TICKET-06` — Публикационные графики и витрина GitHub — `done`
Пары PNG (300 DPI) + SVG в `outputs/figures/`, `outputs/PERPLEXITY_BRIEF.md`, `README.md` обновлён с эмпирическими метриками.

### `TICKET-05` — CUDA-эмбеддинги, LLM-разметка и статистическая валидация — `done`
Эмбеддинги `Harrier-0.6B` на CUDA (615 документов → `embeddings.parquet`), LLM-разметка (612 аннотаций), статистики Спирмена/Пирсона/Краскел-Уоллис/Манн-Уитни+Холм-Бонферрони. H1=partially_supported, H2=supported.

---

## Итоговый статус

| Тикет | Статус |
|---|---|
| TICKET-01 (каркас) | ✅ done |
| TICKET-02 (fetch-macro) | ✅ done |
| TICKET-03 (fetch-votes) | ✅ done |
| TICKET-04 (fetch-corpus) | ✅ done |
| TICKET-05 (embed/classify/analyze) | ✅ done |
| TICKET-06 (plot) | ✅ done |
| TICKET-07 (методологический и визуальный рефакторинг) | ✅ done |
