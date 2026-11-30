"""Pydantic data contracts for corpus ingestion and structured LLM annotation."""

from typing import Literal

from pydantic import BaseModel, Field

CountryCode = Literal["FR", "IE", "BE", "AT", "EE", "EU27_2020", "USA", "CHN", "RUS"]


class DocumentAnnotation(BaseModel):
    """Structured LLM annotation schema enforced via OpenRouter/Ollama JSON-schema output."""

    primary_domain: Literal[
        "tech_regulation_ai",
        "economy_tax_competitiveness",
        "migration_demography_identity",
        "sovereignty_institutions_foreign",
        "other",
    ]
    regulatory_vs_innovation_score: float = Field(ge=-1.0, le=1.0)
    sovereignty_vs_supranational_score: float = Field(ge=-1.0, le=1.0)
    migration_identity_stance: Literal[
        "restrictive_identity",
        "security_border_control",
        "economic_integration",
        "humanitarian_open",
        "not_applicable",
    ]
    us_tech_dependency_frame: Literal[
        "warns_us_dependency",
        "promotes_eu_autonomy",
        "favorable_to_us_capital",
        "not_applicable",
    ]
    evidence_quote: str = Field(max_length=250, description="Verbatim quote <= 25 words")
    confidence: float = Field(ge=0.0, le=1.0)


class AnnotationRecord(DocumentAnnotation):
    """Crash-resumable JSONL record binding DocumentAnnotation to CorpusDocument.doc_id."""

    doc_id: str


class CorpusDocument(BaseModel):
    """Unified schema for PlenaryEP speeches and EUR-Lex CELLAR legislative acts."""

    doc_id: str
    source: Literal["plenary_ep", "cellar_eu_law"]
    country: str
    date: str
    title: str | None = None
    speaker: str | None = None
    political_group: str | None = None
    domain_hint: str | None = None
    text: str
    word_count: int = Field(ge=0)
