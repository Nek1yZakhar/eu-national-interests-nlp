"""Offline unit tests for M4 (TICKET-05): embeddings, classifier, anchors, clustering, stats."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest
import torch

from eu_interests.analytics.aggregator import aggregate_and_write_outputs, run_analysis_pipeline
from eu_interests.analytics.clustering import compute_ctfidf_labels, run_umap_hdbscan
from eu_interests.analytics.stats import (
    bootstrap_mean_ci,
    compute_convergent_validity,
    compute_kruskal_wallis_by_country,
    compute_pairwise_mann_whitney,
    holm_bonferroni,
)
from eu_interests.config import TARGET_COUNTRIES, AppSettings
from eu_interests.nlp.anchors import (
    AXIS_X_NEG_ANCHORS,
    AXIS_X_POS_ANCHORS,
    AXIS_Y_NEG_ANCHORS,
    AXIS_Y_POS_ANCHORS,
    compute_anchor_scores,
    zscore_standardize,
)
from eu_interests.nlp.classifier import (
    build_classification_messages,
    build_openrouter_payload,
    load_resumable_annotations,
    parse_document_annotation,
    run_llm_classification,
    strip_markdown_fences,
)
from eu_interests.nlp.embedder import (
    ensure_cuda_available,
    load_embeddings_parquet,
    run_embedding_pipeline,
)
from eu_interests.schemas import (
    AnnotationRecord,
    CorpusDocument,
    SummaryReport,
    ValidationMetricsReport,
)


def _make_doc(
    doc_id: str,
    country: str = "FR",
    source: str = "plenary_ep",
    text: str = "Strict binding regulation and compliance audits for European AI systems.",
) -> CorpusDocument:
    return CorpusDocument(
        doc_id=doc_id,
        source=source,  # type: ignore[arg-type]
        country=country,
        date="2024-05-01",
        title=f"Title {doc_id}",
        speaker="Speaker" if source == "plenary_ep" else None,
        political_group="Renew" if source == "plenary_ep" else None,
        domain_hint="tech_ai_digital",
        text=text,
        word_count=len(text.split()),
    )


def _write_corpora(settings: AppSettings, docs: list[CorpusDocument]) -> None:
    settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
    ep_lines = [d.model_dump_json() for d in docs if d.source == "plenary_ep"]
    ce_lines = [d.model_dump_json() for d in docs if d.source == "cellar_eu_law"]
    (settings.data_raw_dir / "plenaryep_subset.jsonl").write_text(
        "\n".join(ep_lines) + ("\n" if ep_lines else ""),
        encoding="utf-8",
    )
    (settings.data_raw_dir / "cellar_acts.jsonl").write_text(
        "\n".join(ce_lines) + ("\n" if ce_lines else ""),
        encoding="utf-8",
    )


def test_anchor_phrase_counts_and_cosine_projection() -> None:
    assert len(AXIS_X_POS_ANCHORS) == 8
    assert len(AXIS_X_NEG_ANCHORS) == 8
    assert len(AXIS_Y_POS_ANCHORS) == 8
    assert len(AXIS_Y_NEG_ANCHORS) == 8
    assert len({*AXIS_X_POS_ANCHORS, *AXIS_X_NEG_ANCHORS}) == 16
    assert len({*AXIS_Y_POS_ANCHORS, *AXIS_Y_NEG_ANCHORS}) == 16

    pos = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])
    neg = np.array([[0.0, 1.0, 0.0], [0.1, 0.9, 0.0]])
    docs = np.array(
        [
            [1.0, 0.0, 0.0],  # regulatory pole
            [0.5, 0.5, 0.0],  # neutral
            [0.0, 1.0, 0.0],  # innovation pole
            [0.0, 0.0, 0.0],  # zero-norm guard
        ]
    )
    scores = compute_anchor_scores(docs, pos, neg)
    assert scores.shape == (4,)
    assert np.all(np.isfinite(scores))
    assert scores[0] > scores[1] > scores[2]
    assert np.isclose(np.mean(scores), 0.0, atol=1e-12)


def test_zscore_standardize_zero_std_guard() -> None:
    constant = np.array([0.42, 0.42, 0.42, 0.42])
    out = zscore_standardize(constant)
    assert np.all(out == 0.0)
    assert np.all(np.isfinite(out))

    identical_docs = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    pos = np.array([[1.0, 0.0]])
    neg = np.array([[0.0, 1.0]])
    proj = compute_anchor_scores(identical_docs, pos, neg)
    assert np.all(proj == 0.0)


def test_ensure_cuda_available_and_embedder_oom_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = AppSettings(project_root=tmp_path, require_cuda=True)
    monkeypatch.setattr("eu_interests.nlp.embedder.torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        ensure_cuda_available(settings)

    docs = [_make_doc("ep_1", "FR"), _make_doc("ce_1", "EU27_2020", source="cellar_eu_law")]
    _write_corpora(settings, docs)

    call_batches: list[int] = []
    cache_clears = {"count": 0}

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str, device: str, model_kwargs: dict[str, Any]) -> None:
            self.model_name = model_name
            self.device = device
            self.model_kwargs = model_kwargs
            self.max_seq_length = 0

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
            show_progress_bar: bool,
        ) -> np.ndarray:
            assert self.max_seq_length == 512
            assert normalize_embeddings is True
            assert convert_to_numpy is True
            call_batches.append(batch_size)
            if batch_size == 8:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    monkeypatch.setattr("eu_interests.nlp.embedder.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        "eu_interests.nlp.embedder.torch.cuda.empty_cache",
        lambda: cache_clears.__setitem__("count", cache_clears["count"] + 1),
    )
    monkeypatch.setattr("eu_interests.nlp.embedder.SentenceTransformer", _FakeSentenceTransformer)

    msg = run_embedding_pipeline(settings)
    assert "Embedded 2 docs" in msg
    assert call_batches == [8, 4]
    assert cache_clears["count"] >= 2

    parquet_path = settings.data_processed_dir / "embeddings.parquet"
    assert parquet_path.exists()
    assert not parquet_path.with_name("embeddings.parquet.tmp").exists()
    loaded_ids, loaded_mat = load_embeddings_parquet(parquet_path)
    assert loaded_ids == ["ep_1", "ce_1"]
    assert loaded_mat.dtype == np.float32
    assert loaded_mat.shape == (2, 4)


def test_openrouter_payload_and_markdown_fences() -> None:
    msgs = [{"role": "user", "content": "test"}]
    p_nemotron = build_openrouter_payload("nvidia/nemotron-3.5-super-vl:free", msgs)
    assert p_nemotron["reasoning"] == {"enabled": False}
    assert p_nemotron["temperature"] == 0.0
    assert p_nemotron["max_tokens"] == 1200
    assert p_nemotron["response_format"] == {"type": "json_object"}

    p_ernie = build_openrouter_payload("baidu/ernie-5.5-flash-preview:free", msgs)
    assert p_ernie["reasoning"] == {"effort": "none"}

    p_particle = build_openrouter_payload("particle-ai/particle-1:free", msgs)
    assert "reasoning" not in p_particle

    fenced = (
        "```json\n"
        + json.dumps(
            {
                "primary_domain": "tech_regulation_ai",
                "regulatory_vs_innovation_score": 0.8,
                "sovereignty_vs_supranational_score": 0.5,
                "migration_identity_stance": "not_applicable",
                "us_tech_dependency_frame": "promotes_eu_autonomy",
                "evidence_quote": "Mandatory AI audits protect citizens.",
                "confidence": 0.9,
            }
        )
        + "\n```"
    )
    assert strip_markdown_fences(fenced).startswith("{")
    ann = parse_document_annotation(fenced)
    assert ann.primary_domain == "tech_regulation_ai"

    long_doc = _make_doc("ep_long", "FR", text="A" * 5000)
    built = build_classification_messages(long_doc)
    assert "A" * 3500 in built[1]["content"]
    assert "A" * 3501 not in built[1]["content"]


def test_classifier_resumable_fallback_retry_and_secret_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    secret_key = "sk-or-v1-supersecret-test-key"

    settings_no_key = AppSettings(
        project_root=tmp_path,
        llm_provider="openrouter",
        openrouter_api_key="",
    )
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        run_llm_classification(settings_no_key)

    settings = AppSettings(
        project_root=tmp_path,
        llm_provider="openrouter",
        openrouter_api_key=secret_key,
    )
    docs = [
        _make_doc("doc_done", "FR"),
        _make_doc("doc_retry_ok", "IE"),
        _make_doc("doc_exhaust", "AT"),
    ]
    _write_corpora(settings, docs)

    # Pre-seed resumable JSONL with 1 valid line + 1 corrupted trailing line
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = settings.data_processed_dir / "llm_annotations_raw.jsonl"
    valid_rec = AnnotationRecord(
        doc_id="doc_done",
        primary_domain="tech_regulation_ai",
        regulatory_vs_innovation_score=0.7,
        sovereignty_vs_supranational_score=0.4,
        migration_identity_stance="not_applicable",
        us_tech_dependency_frame="promotes_eu_autonomy",
        evidence_quote="Existing valid record.",
        confidence=0.9,
    )
    jsonl_path.write_text(
        valid_rec.model_dump_json() + "\n{broken truncated json",
        encoding="utf-8",
    )

    recovered = load_resumable_annotations(jsonl_path)
    assert list(recovered.keys()) == ["doc_done"]

    seen_models: list[str] = []
    retry_attempts = {"doc_retry_ok": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret_key}"
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        seen_models.append(model)
        user_msg = body["messages"][1]["content"]

        if "doc_retry_ok" in user_msg:
            if model == "nvidia/nemotron-3.5-super-vl:free":
                return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
            retry_attempts["doc_retry_ok"] += 1
            if retry_attempts["doc_retry_ok"] == 1:
                # Invalid score > 1.0 triggers corrective retry
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "primary_domain": "economy_tax_competitiveness",
                                            "regulatory_vs_innovation_score": 5.0,
                                            "sovereignty_vs_supranational_score": -0.2,
                                            "migration_identity_stance": "not_applicable",
                                            "us_tech_dependency_frame": "favorable_to_us_capital",
                                            "evidence_quote": "Lower corporate taxes.",
                                            "confidence": 0.85,
                                        }
                                    )
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "primary_domain": "economy_tax_competitiveness",
                                        "regulatory_vs_innovation_score": -0.7,
                                        "sovereignty_vs_supranational_score": -0.2,
                                        "migration_identity_stance": "not_applicable",
                                        "us_tech_dependency_frame": "favorable_to_us_capital",
                                        "evidence_quote": "Lower corporate taxes.",
                                        "confidence": 0.85,
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        # doc_exhaust always returns malformed JSON
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not valid json at all"}}]},
        )

    with (
        caplog.at_level(logging.DEBUG),
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
    ):
        summary = run_llm_classification(settings, client=client)

    assert "Classified 2/3 docs" in summary
    assert "particle-ai/particle-1:free" in seen_models
    final_records = load_resumable_annotations(jsonl_path)
    assert set(final_records.keys()) == {"doc_done", "doc_retry_ok"}
    failed_ids = (
        (settings.data_processed_dir / "llm_failed_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert failed_ids == ["doc_exhaust"]
    assert secret_key not in caplog.text


def test_ctfidf_and_umap_hdbscan_noise_handling() -> None:
    # c-TF-IDF must ignore -1 noise and survive empty/stopword-only clusters without NaN/div-by-zero
    texts = [
        "random noise document",
        "artificial intelligence regulation compliance audits",
        "artificial intelligence safeguards risk governance",
        "the and or",  # stopword-only cluster
    ]
    labels = compute_ctfidf_labels(texts, [-1, 0, 0, 1], top_k=2)
    assert "-1" not in labels
    assert "0" in labels
    assert "1" in labels
    assert "intelligence" in labels["0"] or "artificial" in labels["0"]
    assert labels["1"] == "cluster_1"

    assert compute_ctfidf_labels(["a", "b"], [-1, -1]) == {}

    # Synthetic 2-cluster + noise embeddings for UMAP+HDBSCAN
    rng = np.random.default_rng(42)
    c0 = rng.normal(loc=[1.0, 0.0, 0.0, 0.0], scale=0.05, size=(20, 4))
    c1 = rng.normal(loc=[0.0, 1.0, 0.0, 0.0], scale=0.05, size=(20, 4))
    embs = np.vstack([c0, c1]).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    cluster_texts = ["regulation compliance audits"] * 20 + ["deregulation growth startups"] * 20

    res = run_umap_hdbscan(embs, cluster_texts, random_seed=42)
    assert res.coords_2d.shape == (40, 2)
    assert res.summary.n_clusters >= 1
    assert 0.0 <= res.summary.noise_pct <= 100.0
    for cid, label in zip(res.cluster_ids, res.doc_labels, strict=True):
        if cid == -1:
            assert label == "noise"


def test_stats_bootstrap_kruskal_holm_bonferroni() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    conv = compute_convergent_validity(x, y, -x, -y)
    assert np.isclose(conv.axis_x_vs_llm_reg.pearson_r, 1.0)
    assert np.isclose(conv.axis_x_vs_llm_reg.spearman_rho, 1.0)

    # Constant array guard -> no NaN
    conv_const = compute_convergent_validity(np.ones(5), y, x, np.ones(5))
    assert conv_const.axis_x_vs_llm_reg.pearson_r == 0.0
    assert conv_const.axis_x_vs_llm_reg.spearman_p == 1.0
    assert conv_const.axis_y_vs_llm_fed.spearman_rho == 0.0

    mean_val, ci_low, ci_high = bootstrap_mean_ci(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        n_resamples=1000,
        seed=42,
    )
    assert ci_low <= mean_val <= ci_high
    assert bootstrap_mean_ci([], n_resamples=1000, seed=42) == (0.0, 0.0, 0.0)

    raw_ps = [0.0004, 0.02, 0.04, 0.5, 0.8]
    corrected = holm_bonferroni(raw_ps)
    assert np.isclose(corrected[0], 0.0004 * 5)
    assert np.isclose(corrected[1], 0.02 * 4)
    assert np.isclose(corrected[2], 0.04 * 3)
    assert corrected[3] == 1.0
    assert corrected[4] == 1.0

    countries = []
    axis_x = []
    axis_y = []
    for idx, code in enumerate(TARGET_COUNTRIES):
        countries.extend([code] * 10)
        axis_x.extend([float(idx)] * 10)
        axis_y.extend([float(4 - idx)] * 10)

    kw = compute_kruskal_wallis_by_country(countries, np.array(axis_x), np.array(axis_y))
    assert kw.axis_x_by_country.h_stat > 0.0
    assert kw.axis_x_by_country.p_value < 0.001

    mw = compute_pairwise_mann_whitney(countries, np.array(axis_x), np.array(axis_y))
    assert len(mw) == 20  # 10 pairs x 2 axes
    assert all(0.0 <= item.p_raw <= item.p_holm <= 1.0 for item in mw)


def test_aggregator_outputs_valid_non_nan_reports_and_csvs(tmp_path: Path) -> None:
    settings = AppSettings(project_root=tmp_path, openrouter_api_key="test-key")
    rng = np.random.default_rng(42)

    docs: list[CorpusDocument] = []
    annotations: dict[str, AnnotationRecord] = {}
    emb_rows: list[np.ndarray] = []
    axis_x_list: list[float] = []
    axis_y_list: list[float] = []

    country_profiles_seed = {
        "FR": (0.8, 0.3, "tech_regulation_ai"),
        "BE": (0.7, 0.8, "sovereignty_institutions_foreign"),
        "IE": (-0.8, -0.2, "economy_tax_competitiveness"),
        "EE": (-0.7, -0.1, "economy_tax_competitiveness"),
        "AT": (0.1, -0.8, "migration_demography_identity"),
    }

    for c_idx, (country, (x_base, y_base, domain)) in enumerate(country_profiles_seed.items()):
        center = np.zeros(8, dtype=np.float32)
        center[c_idx] = 1.0
        for i in range(10):
            doc_id = f"ep_{country}_{i}"
            docs.append(
                _make_doc(
                    doc_id,
                    country=country,
                    source="plenary_ep",
                    text=f"{country} debate {domain} policy governance market {i}",
                )
            )
            vec = center + rng.normal(0.0, 0.05, size=8).astype(np.float32)
            vec /= np.linalg.norm(vec)
            emb_rows.append(vec)
            x_val = x_base + float(rng.normal(0.0, 0.05))
            y_val = y_base + float(rng.normal(0.0, 0.05))
            axis_x_list.append(x_val)
            axis_y_list.append(y_val)
            annotations[doc_id] = AnnotationRecord(
                doc_id=doc_id,
                primary_domain=domain,  # type: ignore[arg-type]
                regulatory_vs_innovation_score=float(np.clip(x_val, -1.0, 1.0)),
                sovereignty_vs_supranational_score=float(np.clip(y_val, -1.0, 1.0)),
                migration_identity_stance="not_applicable",
                us_tech_dependency_frame="not_applicable",
                evidence_quote=f"Verbatim quote for {doc_id} on {domain}.",
                confidence=0.95 - 0.01 * i,
            )

    for i in range(10):
        doc_id = f"ce_{i}"
        docs.append(
            _make_doc(
                doc_id,
                country="EU27_2020",
                source="cellar_eu_law",
                text=f"Regulation on artificial intelligence compliance audits {i}",
            )
        )
        vec = np.zeros(8, dtype=np.float32)
        vec[0] = 1.0
        vec += rng.normal(0.0, 0.05, size=8).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_rows.append(vec)
        x_val = 0.9 + float(rng.normal(0.0, 0.05))
        y_val = 0.6 + float(rng.normal(0.0, 0.05))
        axis_x_list.append(x_val)
        axis_y_list.append(y_val)
        annotations[doc_id] = AnnotationRecord(
            doc_id=doc_id,
            primary_domain="tech_regulation_ai",
            regulatory_vs_innovation_score=0.9,
            sovereignty_vs_supranational_score=0.6,
            migration_identity_stance="not_applicable",
            us_tech_dependency_frame="promotes_eu_autonomy",
            evidence_quote=f"Binding EU regulation act {doc_id}.",
            confidence=0.98,
        )

    emb_matrix = np.vstack(emb_rows)
    val_report, sum_report = aggregate_and_write_outputs(
        settings,
        docs,
        [d.doc_id for d in docs],
        emb_matrix,
        annotations,
        failed_count=1,
        axis_scores=(np.asarray(axis_x_list), np.asarray(axis_y_list)),
    )

    assert val_report.n_total_docs == 60
    assert val_report.n_failed_classification == 1
    assert val_report.convergent_validity_ep is not None
    assert val_report.convergent_validity_ep.axis_x_vs_llm_reg.n == 50
    assert sum_report.hypotheses.H1.status == "supported"
    assert len(sum_report.top_quotes) == 24

    val_raw = (settings.outputs_dir / "validation_metrics.json").read_text(encoding="utf-8")
    sum_raw = (settings.outputs_dir / "summary_report.json").read_text(encoding="utf-8")
    for bad_token in ("NaN", "Infinity", "-Infinity"):
        assert bad_token not in val_raw
        assert bad_token not in sum_raw

    assert ValidationMetricsReport.model_validate_json(val_raw) == val_report
    assert SummaryReport.model_validate_json(sum_raw) == sum_report

    profile_df = pl.read_csv(settings.tables_dir / "country_nlp_profile.csv")
    assert profile_df.columns == [
        "country",
        "source",
        "n_docs",
        "axis_x_mean",
        "axis_x_ci_low",
        "axis_x_ci_high",
        "axis_y_mean",
        "axis_y_ci_low",
        "axis_y_ci_high",
        "axis_x_ep_mean",
        "axis_x_ep_ci_low",
        "axis_x_ep_ci_high",
        "axis_y_ep_mean",
        "axis_y_ep_ci_low",
        "axis_y_ep_ci_high",
        "llm_reg_mean",
        "llm_fed_mean",
    ]
    assert profile_df.height == 6

    clusters_df = pl.read_csv(settings.tables_dir / "umap_clusters.csv")
    assert clusters_df.columns == [
        "doc_id",
        "source",
        "country",
        "political_group",
        "primary_domain",
        "umap_x",
        "umap_y",
        "cluster_id",
        "cluster_label",
    ]
    assert clusters_df.height == 50
    assert set(clusters_df["source"].to_list()) == {"plenary_ep"}

    quotes_df = pl.read_csv(settings.tables_dir / "evidence_quotes.csv")
    assert quotes_df.height == 24
    for grp_code in ("FR", "IE", "BE", "AT", "EE", "EU27_2020"):
        assert quotes_df.filter(pl.col("country") == grp_code).height == 4

    corpus_scored_df = pl.read_csv(settings.tables_dir / "corpus_scored.csv")
    assert corpus_scored_df.height == 60
    assert "text" not in corpus_scored_df.columns
    assert "axis_x_z_ep" in corpus_scored_df.columns

    stances_df = pl.read_csv(settings.tables_dir / "llm_stances_by_country.csv")
    assert stances_df.columns == [
        "field",
        "country",
        "stance",
        "count",
        "share_all_pct",
        "share_applicable_pct",
    ]
    assert stances_df.height > 0

    pg_df = pl.read_csv(settings.tables_dir / "ep_political_group_profile.csv")
    assert pg_df.columns == [
        "country",
        "political_group",
        "n_docs",
        "share_country_pct",
        "axis_x_ep_mean",
        "axis_y_ep_mean",
        "llm_reg_mean",
        "llm_fed_mean",
    ]
    assert pg_df.height == 5


def test_run_analysis_pipeline_fails_fast_when_inputs_missing(tmp_path: Path) -> None:
    settings = AppSettings(project_root=tmp_path)
    with pytest.raises(FileNotFoundError):
        run_analysis_pipeline(settings)


def test_classifier_ollama_provider_path(tmp_path: Path) -> None:
    settings = AppSettings(
        project_root=tmp_path,
        llm_provider="ollama",
        ollama_model="qwen3:8b",
    )
    docs = [_make_doc("ol_1", "EE")]
    _write_corpora(settings, docs)

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen3:8b"
        assert body["format"] == "json"
        assert body["stream"] is False
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "primary_domain": "economy_tax_competitiveness",
                            "regulatory_vs_innovation_score": -0.6,
                            "sovereignty_vs_supranational_score": 0.1,
                            "migration_identity_stance": "not_applicable",
                            "us_tech_dependency_frame": "favorable_to_us_capital",
                            "evidence_quote": "Digital startups need simpler licensing.",
                            "confidence": 0.88,
                        }
                    )
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        msg = run_llm_classification(settings, client=client)

    assert "Classified 1/1 docs" in msg
    records = load_resumable_annotations(settings.data_processed_dir / "llm_annotations_raw.jsonl")
    assert records["ol_1"].primary_domain == "economy_tax_competitiveness"


def test_dual_anchor_scores_ep_vs_all() -> None:
    from eu_interests.nlp.anchors import build_dual_scores_from_raw

    raw_x = np.array([-0.2, 0.0, 0.2, 1.5, 1.7])
    raw_y = np.array([-0.1, 0.0, 0.1, 2.0, 2.2])
    ep_mask = np.array([True, True, True, False, False])
    dual = build_dual_scores_from_raw(raw_x, raw_y, ep_mask)

    assert np.isclose(np.mean(dual.z_all_x), 0.0, atol=1e-12)
    assert np.isclose(np.mean(dual.z_ep_x[ep_mask]), 0.0, atol=1e-12)
    assert np.all(np.isnan(dual.z_ep_x[~ep_mask]))
    assert np.all(np.isnan(dual.z_ep_y[~ep_mask]))


def test_ctfidf_filters_procedural_stopwords_and_bigrams() -> None:
    texts = [
        "European Parliament president thank dear colleagues artificial intelligence data",
        "European Parliament president thank dear colleagues artificial intelligence data",
        "European Union member states border asylum security migration control",
        "European Union member states border asylum security migration control",
    ]
    labels = compute_ctfidf_labels(texts, [0, 0, 1, 1], top_k=3)
    assert "european" not in labels["0"]
    assert "president" not in labels["0"]
    assert "colleagues" not in labels["0"]
    assert "artificial_intelligence" in labels["0"] or "data" in labels["0"]
    assert "migration" in labels["1"] or "asylum" in labels["1"]

