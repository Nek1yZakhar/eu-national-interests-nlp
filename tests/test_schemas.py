"""Unit tests for Pydantic schemas and AppSettings configuration."""

import pytest
from pydantic import ValidationError

from eu_interests.config import EU_AGGREGATE, EXTERNAL_BENCHMARKS, TARGET_COUNTRIES, AppSettings
from eu_interests.schemas import CorpusDocument, DocumentAnnotation


def test_app_settings_defaults() -> None:
    settings = AppSettings()
    assert settings.random_seed == 42
    assert settings.embedding_device == "cuda"
    assert settings.require_cuda is True
    assert settings.ollama_model == "qwen3:8b"
    assert TARGET_COUNTRIES == ("FR", "IE", "BE", "AT", "EE")
    assert EU_AGGREGATE == "EU27_2020"
    assert EXTERNAL_BENCHMARKS == ("USA", "CHN", "RUS")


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
