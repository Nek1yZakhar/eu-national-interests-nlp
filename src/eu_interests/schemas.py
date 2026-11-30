"""Pydantic data contracts for corpus ingestion, LLM annotation, and output reports."""

import math
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

CountryCode = Literal["FR", "IE", "BE", "AT", "EE", "EU27_2020", "USA", "CHN", "RUS"]


def _ensure_finite(value: float) -> float:
    """Reject NaN and Infinity values in serialized statistical reports."""
    if not math.isfinite(value):
        raise ValueError(f"Float value must be finite (got {value!r})")
    return value


def _assert_nested_finite(value: Any, path: str = "root") -> None:
    """Recursively verify that nested structures contain no NaN or Infinity floats."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _assert_nested_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_nested_finite(item, f"{path}[{idx}]")


FiniteFloat = Annotated[float, Field(allow_inf_nan=False), AfterValidator(_ensure_finite)]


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


class CorrelationMetric(BaseModel):
    """Spearman and Pearson convergent validity correlation metrics."""

    model_config = ConfigDict(allow_inf_nan=False)

    spearman_rho: FiniteFloat
    spearman_p: FiniteFloat = Field(ge=0.0, le=1.0)
    pearson_r: FiniteFloat
    pearson_p: FiniteFloat = Field(ge=0.0, le=1.0)
    n: int = Field(ge=0)


class ConvergentValidity(BaseModel):
    """Convergent validity between embedding anchor axes and LLM annotation scores."""

    model_config = ConfigDict(allow_inf_nan=False)

    axis_x_vs_llm_reg: CorrelationMetric
    axis_y_vs_llm_fed: CorrelationMetric


class KruskalWallisMetric(BaseModel):
    """Omnibus Kruskal-Wallis H-test result across country groups."""

    model_config = ConfigDict(allow_inf_nan=False)

    h_stat: FiniteFloat = Field(ge=0.0)
    p_value: FiniteFloat = Field(ge=0.0, le=1.0)


class KruskalWallisSummary(BaseModel):
    """Kruskal-Wallis test results for both discursive axes."""

    model_config = ConfigDict(allow_inf_nan=False)

    axis_x_by_country: KruskalWallisMetric
    axis_y_by_country: KruskalWallisMetric


class PairwiseMannWhitneyResult(BaseModel):
    """Pairwise Mann-Whitney U test result with Holm-Bonferroni correction."""

    model_config = ConfigDict(allow_inf_nan=False)

    axis: str
    group_a: str
    group_b: str
    u_stat: FiniteFloat = Field(ge=0.0)
    p_raw: FiniteFloat = Field(ge=0.0, le=1.0)
    p_holm: FiniteFloat = Field(ge=0.0, le=1.0)
    significant_05: bool


class ClusteringSummary(BaseModel):
    """Summary metrics for UMAP + HDBSCAN clustering and c-TF-IDF labels."""

    model_config = ConfigDict(allow_inf_nan=False)

    n_clusters: int = Field(ge=0)
    n_noise: int = Field(ge=0)
    noise_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    cluster_labels: dict[str, str] | list[str]


class ValidationMetricsReport(BaseModel):
    """Contract for outputs/validation_metrics.json."""

    model_config = ConfigDict(allow_inf_nan=False)

    n_total_docs: int = Field(ge=0)
    n_embedded: int = Field(ge=0)
    n_classified: int = Field(ge=0)
    n_failed_classification: int = Field(ge=0)
    embedding_model: str
    llm_model: str
    random_seed: int
    convergent_validity: ConvergentValidity
    convergent_validity_ep: ConvergentValidity | None = None
    kruskal_wallis: KruskalWallisSummary
    pairwise_mann_whitney: list[PairwiseMannWhitneyResult]
    clustering: ClusteringSummary

    @model_validator(mode="after")
    def _validate_all_finite(self) -> "ValidationMetricsReport":
        _assert_nested_finite(self.model_dump())
        return self


class CorpusCounts(BaseModel):
    """Document counts broken down by source, country, and domain."""

    total: int = Field(ge=0)
    by_source: dict[str, int]
    by_country: dict[str, int]
    by_domain: dict[str, int]


class CountryNLPProfile(BaseModel):
    """Aggregated country/source NLP scores matching country_nlp_profile.csv."""

    model_config = ConfigDict(allow_inf_nan=False)

    country: str
    source: str
    n_docs: int = Field(ge=0)
    axis_x_mean: FiniteFloat
    axis_x_ci_low: FiniteFloat
    axis_x_ci_high: FiniteFloat
    axis_y_mean: FiniteFloat
    axis_y_ci_low: FiniteFloat
    axis_y_ci_high: FiniteFloat
    axis_x_ep_mean: FiniteFloat | None = None
    axis_x_ep_ci_low: FiniteFloat | None = None
    axis_x_ep_ci_high: FiniteFloat | None = None
    axis_y_ep_mean: FiniteFloat | None = None
    axis_y_ep_ci_low: FiniteFloat | None = None
    axis_y_ep_ci_high: FiniteFloat | None = None
    llm_reg_mean: FiniteFloat
    llm_fed_mean: FiniteFloat


class HypothesisEvaluation(BaseModel):
    """Structured empirical evaluation for hypothesis H1 or H2."""

    model_config = ConfigDict(allow_inf_nan=False)

    status: str
    summary: str
    evidence: dict[str, Any] | list[str] | str


class HypothesesSummary(BaseModel):
    """Empirical outcomes for H1 and H2."""

    model_config = ConfigDict(allow_inf_nan=False)

    H1: HypothesisEvaluation
    H2: HypothesisEvaluation


class EvidenceQuoteItem(BaseModel):
    """Representative verbatim quote matching evidence_quotes.csv and summary_report.json."""

    model_config = ConfigDict(allow_inf_nan=False)

    doc_id: str
    source: Literal["plenary_ep", "cellar_eu_law"]
    country: str
    date: str
    primary_domain: str
    regulatory_vs_innovation_score: FiniteFloat = Field(ge=-1.0, le=1.0)
    sovereignty_vs_supranational_score: FiniteFloat = Field(ge=-1.0, le=1.0)
    evidence_quote: str
    speaker: str | None = None
    political_group: str | None = None
    migration_identity_stance: str | None = None
    us_tech_dependency_frame: str | None = None


class SummaryReport(BaseModel):
    """Contract for outputs/summary_report.json."""

    model_config = ConfigDict(allow_inf_nan=False)

    generated_at_utc: str
    corpus_counts: CorpusCounts
    country_profiles: list[CountryNLPProfile]
    hypotheses: HypothesesSummary
    top_quotes: list[EvidenceQuoteItem]

    @model_validator(mode="after")
    def _validate_all_finite(self) -> "SummaryReport":
        _assert_nested_finite(self.model_dump())
        return self
