"""Unit tests for Pydantic schemas, AppSettings configuration, and HTTP/atomic helpers."""

from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from eu_interests.cli import app as cli_app
from eu_interests.config import (
    EU27_COUNTRIES,
    EU_AGGREGATE,
    EUROSTAT_GEO_MAP,
    EXTERNAL_BENCHMARKS,
    TARGET_COUNTRIES,
    WORLDBANK_TO_GEO,
    AppSettings,
)
from eu_interests.ingestion.http_client import (
    atomic_write_bytes,
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
    stream_download_atomic,
)
from eu_interests.schemas import (
    ClusteringSummary,
    ConvergentValidity,
    CorpusCounts,
    CorpusDocument,
    CorrelationMetric,
    CountryNLPProfile,
    DocumentAnnotation,
    EvidenceQuoteItem,
    HypothesesSummary,
    HypothesisEvaluation,
    KruskalWallisMetric,
    KruskalWallisSummary,
    PairwiseMannWhitneyResult,
    SummaryReport,
    ValidationMetricsReport,
)


def test_app_settings_defaults() -> None:
    settings = AppSettings()
    assert settings.random_seed == 42
    assert settings.embedding_device == "cuda"
    assert settings.require_cuda is True
    assert settings.embedding_backend == "sentence-transformers"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.openrouter_model == "nvidia/nemotron-3.5-super-vl:free"
    assert settings.openrouter_fallback_models == (
        "particle-ai/particle-1:free",
        "baidu/ernie-5.5-flash-preview:free",
    )
    assert settings.europescope_raw_dir == settings.data_raw_dir / "europescope"
    assert TARGET_COUNTRIES == ("FR", "IE", "BE", "AT", "EE")
    assert EU_AGGREGATE == "EU27_2020"
    assert EXTERNAL_BENCHMARKS == ("USA", "CHN", "RUS")


def test_eu27_countries_and_geo_maps() -> None:
    assert len(EU27_COUNTRIES) == 27
    assert len(set(EU27_COUNTRIES)) == 27
    assert "GR" in EU27_COUNTRIES
    assert "EL" not in EU27_COUNTRIES
    assert EUROSTAT_GEO_MAP == {"EL": "GR", "US": "USA", "CN_X_HK": "CHN"}
    assert WORLDBANK_TO_GEO["EUU"] == "EU27_2020"
    assert WORLDBANK_TO_GEO["FRA"] == "FR"
    assert WORLDBANK_TO_GEO["IRL"] == "IE"


def test_document_annotation_valid_and_json_schema() -> None:
    ann = DocumentAnnotation(
        primary_domain="tech_regulation_ai",
        regulatory_vs_innovation_score=0.75,
        sovereignty_vs_supranational_score=0.4,
        migration_identity_stance="not_applicable",
        us_tech_dependency_frame="promotes_eu_autonomy",
        evidence_quote="Europe must establish binding safeguards for high-risk AI systems.",
        confidence=0.92,
    )
    assert ann.primary_domain == "tech_regulation_ai"
    schema = DocumentAnnotation.model_json_schema()
    assert "properties" in schema
    assert "regulatory_vs_innovation_score" in schema["properties"]


def test_document_annotation_rejects_out_of_range_scores() -> None:
    with pytest.raises(ValidationError):
        DocumentAnnotation(
            primary_domain="economy_tax_competitiveness",
            regulatory_vs_innovation_score=1.5,
            sovereignty_vs_supranational_score=0.0,
            migration_identity_stance="not_applicable",
            us_tech_dependency_frame="favorable_to_us_capital",
            evidence_quote="Lower corporate taxes attract foreign capital.",
            confidence=0.8,
        )

    with pytest.raises(ValidationError):
        DocumentAnnotation(
            primary_domain="other",
            regulatory_vs_innovation_score=0.0,
            sovereignty_vs_supranational_score=0.0,
            migration_identity_stance="not_applicable",
            us_tech_dependency_frame="not_applicable",
            evidence_quote="x" * 251,
            confidence=0.5,
        )


def test_corpus_document_valid() -> None:
    doc = CorpusDocument(
        doc_id="ep_fr_001",
        source="plenary_ep",
        country="FR",
        date="2024-03-14",
        title="AI Act Debate",
        speaker="MEP Example",
        political_group="Renew",
        domain_hint="tech_ai_digital",
        text=" ".join(["regulation"] * 85),
        word_count=85,
    )
    assert doc.source == "plenary_ep"
    assert doc.word_count == 85


def _sample_validation_metrics() -> ValidationMetricsReport:
    return ValidationMetricsReport(
        n_total_docs=520,
        n_embedded=520,
        n_classified=515,
        n_failed_classification=5,
        embedding_model="microsoft/harrier-oss-v1-0.6b",
        llm_model="nvidia/nemotron-3.5-super-vl:free",
        random_seed=42,
        convergent_validity=ConvergentValidity(
            axis_x_vs_llm_reg=CorrelationMetric(
                spearman_rho=0.68,
                spearman_p=1e-12,
                pearson_r=0.65,
                pearson_p=2e-11,
                n=515,
            ),
            axis_y_vs_llm_fed=CorrelationMetric(
                spearman_rho=0.61,
                spearman_p=3e-10,
                pearson_r=0.59,
                pearson_p=5e-9,
                n=515,
            ),
        ),
        kruskal_wallis=KruskalWallisSummary(
            axis_x_by_country=KruskalWallisMetric(h_stat=28.4, p_value=0.00001),
            axis_y_by_country=KruskalWallisMetric(h_stat=21.7, p_value=0.00023),
        ),
        pairwise_mann_whitney=[
            PairwiseMannWhitneyResult(
                axis="axis_x",
                group_a="FR",
                group_b="IE",
                u_stat=3100.0,
                p_raw=0.0004,
                p_holm=0.004,
                significant_05=True,
            )
        ],
        clustering=ClusteringSummary(
            n_clusters=5,
            n_noise=42,
            noise_pct=8.08,
            cluster_labels={"0": "ai_regulation", "1": "tax_competitiveness"},
        ),
    )


def _sample_summary_report() -> SummaryReport:
    return SummaryReport(
        generated_at_utc="2026-11-30T14:00:00Z",
        corpus_counts=CorpusCounts(
            total=520,
            by_source={"plenary_ep": 410, "cellar_eu_law": 110},
            by_country={"FR": 90, "IE": 80, "BE": 82, "AT": 78, "EE": 80, "EU27_2020": 110},
            by_domain={"tech_regulation_ai": 140, "economy_tax_competitiveness": 130},
        ),
        country_profiles=[
            CountryNLPProfile(
                country="FR",
                source="plenary_ep",
                n_docs=90,
                axis_x_mean=0.42,
                axis_x_ci_low=0.25,
                axis_x_ci_high=0.59,
                axis_y_mean=0.18,
                axis_y_ci_low=0.01,
                axis_y_ci_high=0.35,
                llm_reg_mean=0.51,
                llm_fed_mean=0.22,
            )
        ],
        hypotheses=HypothesesSummary(
            H1=HypothesisEvaluation(
                status="supported",
                summary="CELLAR and FR/BE score higher on regulatory control than IE/EE.",
                evidence={"kruskal_p": 0.00001},
            ),
            H2=HypothesisEvaluation(
                status="supported",
                summary="Clusters separate supranational federalism from sovereignty.",
                evidence=["Cluster 0: AI regulation", "Cluster 1: Border sovereignty"],
            ),
        ),
        top_quotes=[
            EvidenceQuoteItem(
                doc_id="ep_fr_001",
                source="plenary_ep",
                country="FR",
                date="2024-03-14",
                primary_domain="tech_regulation_ai",
                regulatory_vs_innovation_score=0.85,
                sovereignty_vs_supranational_score=0.60,
                evidence_quote="Binding EU rules are essential for trustworthy AI.",
            )
        ],
    )


def test_validation_metrics_and_summary_reports_valid() -> None:
    metrics = _sample_validation_metrics()
    summary = _sample_summary_report()
    assert ValidationMetricsReport.model_validate_json(metrics.model_dump_json()) == metrics
    assert SummaryReport.model_validate_json(summary.model_dump_json()) == summary


def test_reports_reject_nan_and_infinity() -> None:
    bad_metrics = _sample_validation_metrics().model_dump()
    bad_metrics["convergent_validity"]["axis_x_vs_llm_reg"]["spearman_rho"] = float("nan")
    with pytest.raises(ValidationError):
        ValidationMetricsReport.model_validate(bad_metrics)

    bad_summary = _sample_summary_report().model_dump()
    bad_summary["country_profiles"][0]["axis_x_mean"] = float("inf")
    with pytest.raises(ValidationError):
        SummaryReport.model_validate(bad_summary)

    bad_nested = _sample_summary_report().model_dump()
    bad_nested["hypotheses"]["H1"]["evidence"] = {"kruskal_p": float("-inf")}
    with pytest.raises(ValidationError):
        SummaryReport.model_validate(bad_nested)


def test_atomic_write_text_and_bytes_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text_target = tmp_path / "nested" / "sample.txt"
    atomic_write_text(text_target, "Привет, ЕС!")
    assert text_target.read_text(encoding="utf-8") == "Привет, ЕС!"
    assert not (tmp_path / "nested" / "sample.txt.tmp").exists()

    bytes_target = tmp_path / "nested" / "sample.bin"
    atomic_write_bytes(bytes_target, b"\x00\x01\x02")
    assert bytes_target.read_bytes() == b"\x00\x01\x02"
    assert not (tmp_path / "nested" / "sample.bin.tmp").exists()

    def _fail_replace(src: Path | str, dst: Path | str) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("eu_interests.ingestion.http_client.os.replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_text(text_target, "should not overwrite")
    assert text_target.read_text(encoding="utf-8") == "Привет, ЕС!"
    assert not (tmp_path / "nested" / "sample.txt.tmp").exists()


def test_fetch_with_retry_retries_429_503_and_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("time.sleep", lambda _seconds: None)

    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ConnectError("transient network drop", request=request)
        if attempts["count"] == 2:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        if attempts["count"] == 3:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        resp = fetch_with_retry(client, "GET", "https://example.test/api", max_attempts=5)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        assert attempts["count"] == 4


def test_fetch_with_retry_no_retry_on_404_and_raises_after_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("time.sleep", lambda _seconds: None)

    not_found_calls = {"count": 0}

    def _handler_404(request: httpx.Request) -> httpx.Response:
        not_found_calls["count"] += 1
        return httpx.Response(404, text="not found")

    with httpx.Client(transport=httpx.MockTransport(_handler_404)) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            fetch_with_retry(client, "GET", "https://example.test/missing", max_attempts=5)
        assert exc_info.value.response.status_code == 404
        assert not_found_calls["count"] == 1

    exhaust_calls = {"count": 0}

    def _handler_503(request: httpx.Request) -> httpx.Response:
        exhaust_calls["count"] += 1
        return httpx.Response(503, text="still down")

    with httpx.Client(transport=httpx.MockTransport(_handler_503)) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            fetch_with_retry(client, "GET", "https://example.test/down", max_attempts=3)
        assert exc_info.value.response.status_code == 503
        assert exhaust_calls["count"] == 3


def test_stream_download_atomic_idempotency_and_force(tmp_path: Path) -> None:
    calls = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, content=f"payload-{calls['count']}".encode())

    target = tmp_path / "cache" / "data.bin"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        stream_download_atomic(client, "https://example.test/data.bin", target)
        assert target.read_bytes() == b"payload-1"
        assert calls["count"] == 1

        # Second call without force skips network request
        stream_download_atomic(client, "https://example.test/data.bin", target, force=False)
        assert target.read_bytes() == b"payload-1"
        assert calls["count"] == 1

        # Call with force=True overwrites atomically
        stream_download_atomic(client, "https://example.test/data.bin", target, force=True)
        assert target.read_bytes() == b"payload-2"
        assert calls["count"] == 2


def test_build_http_client_defaults() -> None:
    with build_http_client() as client:
        assert client.headers["User-Agent"] == "eu-national-interests-nlp/0.1"
        assert client.follow_redirects is True
        assert client.timeout.connect == 10.0
        assert client.timeout.read == 60.0


def test_cli_force_and_all_pass_bool_not_optioninfo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_force_calls: list[tuple[str, bool]] = []
    recorded_stage_calls: list[str] = []

    def _make_force_stub(name: str):
        def _stub(_settings: AppSettings, force: bool = False) -> str:
            assert type(force) is bool, f"{name} received non-bool force={force!r}"
            assert "OptionInfo" not in repr(force)
            recorded_force_calls.append((name, force))
            return f"{name}(force={force})"

        return _stub

    def _make_stage_stub(name: str, marker: str):
        def _stub(_settings: AppSettings) -> str:
            recorded_stage_calls.append(name)
            return marker

        return _stub

    force_targets = (
        "fetch_eurostat_datasets",
        "fetch_worldbank_indicators",
        "fetch_ec_budget",
        "fetch_votes_and_coalitions",
        "fetch_plenary_speeches",
        "fetch_cellar_acts",
    )
    for target in force_targets:
        monkeypatch.setattr(f"eu_interests.cli.{target}", _make_force_stub(target))

    stage_targets = {
        "run_embedding_pipeline": "embed:ok",
        "run_llm_classification": "classify:ok",
        "run_analysis_pipeline": "analyze:ok",
        "render_all_figures": "plot:figures",
        "build_perplexity_brief": "outputs/PERPLEXITY_BRIEF.md",
    }
    for target, marker in stage_targets.items():
        monkeypatch.setattr(f"eu_interests.cli.{target}", _make_stage_stub(target, marker))

    runner = CliRunner()
    res_all = runner.invoke(cli_app, ["all", "--force"])
    assert res_all.exit_code == 0, res_all.output
    flat_all = res_all.output.replace("\n", "")
    assert "OptionInfo" not in flat_all
    assert "force=True" in flat_all
    assert "PERPLEXITY_BRIEF.md" in flat_all
    assert recorded_force_calls == [(name, True) for name in force_targets]
    assert recorded_stage_calls == list(stage_targets.keys())

    recorded_force_calls.clear()
    recorded_stage_calls.clear()
    res_macro = runner.invoke(cli_app, ["fetch-macro"])
    assert res_macro.exit_code == 0, res_macro.output
    flat_macro = res_macro.output.replace("\n", "")
    assert "force=False" in flat_macro
    assert "OptionInfo" not in flat_macro
    assert recorded_force_calls == [
        ("fetch_eurostat_datasets", False),
        ("fetch_worldbank_indicators", False),
        ("fetch_ec_budget", False),
    ]
    assert recorded_stage_calls == []
