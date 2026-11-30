# Состояние проекта и дорожная карта (`eu-national-interests-nlp`)

**Автор**: Захар  
**Текущий этап**: `RELEASE-0.2.1` (9 академических графиков, `FINDINGS.md`, актуальный `README.md`)

## Завершённые тикеты (последние 3)

### `TICKET-05` — CUDA-эмбеддинги, LLM-разметка и статистическая валидация — `done`
Эмбеддинги `Harrier-0.6B` на CUDA (615 документов → `embeddings.parquet`), LLM-разметка через `nvidia/nemotron-3.5-super-vl:free` (612 аннотаций), кластеризация UMAP+HDBSCAN (4 кластера, 2.44% шума), статистики Спирмена/Пирсона/Краскел-Уоллис/Манн-Уитни+Холм-Бонферрони. H1=partially_supported, H2=supported.

### `TICKET-06` — Публикационные графики и витрина GitHub — `done`
6 пар PNG (300 DPI) + SVG в `outputs/figures/`, `outputs/PERPLEXITY_BRIEF.md` (20 цитат), `README.md` обновлён с эмпирическими метриками.

### `TICKET-01..04` — Каркас, макроданные, голосования, корпусы — `done`
Все базовые модули, тесты и выходные таблицы выполнены и закоммичены ранее.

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
