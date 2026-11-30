"""Master country profiles, coalition aggregation, and summary_report.json (TICKET-05)."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from eu_interests.analytics.clustering import run_umap_hdbscan
from eu_interests.analytics.stats import (
    bootstrap_mean_ci,
    compute_convergent_validity,
    compute_kruskal_wallis_by_country,
    compute_pairwise_mann_whitney,
)
from eu_interests.config import TARGET_COUNTRIES, AppSettings
from eu_interests.ingestion.http_client import atomic_write_text
from eu_interests.nlp.anchors import score_documents_on_axes
from eu_interests.nlp.classifier import load_resumable_annotations
from eu_interests.nlp.embedder import load_corpus_documents, load_embeddings_parquet
from eu_interests.schemas import (
    AnnotationRecord,
    ClusteringSummary,
    ConvergentValidity,
    CorpusCounts,
    CorpusDocument,
    CountryNLPProfile,
    EvidenceQuoteItem,
    HypothesesSummary,
    HypothesisEvaluation,
    KruskalWallisSummary,
    PairwiseMannWhitneyResult,
    SummaryReport,
    ValidationMetricsReport,
)


def _atomic_write_csv(df: pl.DataFrame, path: Path) -> Path:
    """Write Polars DataFrame as UTF-8 CSV atomically via .tmp + os.replace()."""
    csv_text = df.write_csv()
    return atomic_write_text(path, csv_text)


def _select_diverse_quotes(
    docs: list[CorpusDocument],
    annotations: dict[str, AnnotationRecord],
    *,
    min_quotes: int = 15,
    max_quotes: int = 20,
) -> list[EvidenceQuoteItem]:
    """Select 15-20 diverse high-confidence verbatim quotes across countries and domains."""
    candidates: list[tuple[CorpusDocument, AnnotationRecord]] = []
    for doc in docs:
        ann = annotations.get(doc.doc_id)
        if ann is None or not ann.evidence_quote.strip():
            continue
        candidates.append((doc, ann))

    if not candidates:
        return []

    def _priority(item: tuple[CorpusDocument, AnnotationRecord]) -> tuple[float, float, str]:
        doc, ann = item
        extremity = abs(ann.regulatory_vs_innovation_score) + abs(
            ann.sovereignty_vs_supranational_score
        )
        return (ann.confidence, extremity, doc.doc_id)

    buckets: dict[tuple[str, str], list[tuple[CorpusDocument, AnnotationRecord]]] = {}
    for item in sorted(candidates, key=_priority, reverse=True):
        doc, ann = item
        buckets.setdefault((doc.country, ann.primary_domain), []).append(item)

    selected: list[tuple[CorpusDocument, AnnotationRecord]] = []
    selected_ids: set[str] = set()

    # Round 1: pick top quote per (country, primary_domain) bucket in deterministic order
    bucket_keys = sorted(buckets.keys())
    while len(selected) < max_quotes:
        added_in_round = False
        for key in bucket_keys:
            queue = buckets[key]
            while queue and queue[0][0].doc_id in selected_ids:
                queue.pop(0)
            if queue:
                item = queue.pop(0)
                selected.append(item)
                selected_ids.add(item[0].doc_id)
                added_in_round = True
                if len(selected) >= max_quotes:
                    break
        if not added_in_round:
            break

    # Backfill if still below min_quotes (e.g., narrow domain diversity)
    if len(selected) < min_quotes:
        for item in sorted(candidates, key=_priority, reverse=True):
            if item[0].doc_id not in selected_ids:
                selected.append(item)
                selected_ids.add(item[0].doc_id)
                if len(selected) >= max_quotes:
                    break

    return [
        EvidenceQuoteItem(
            doc_id=doc.doc_id,
            source=doc.source,
            country=doc.country,
            date=doc.date,
            primary_domain=ann.primary_domain,
            regulatory_vs_innovation_score=ann.regulatory_vs_innovation_score,
            sovereignty_vs_supranational_score=ann.sovereignty_vs_supranational_score,
            evidence_quote=ann.evidence_quote.strip(),
        )
        for doc, ann in selected
    ]


def _evaluate_hypotheses(
    docs: list[CorpusDocument],
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    convergent: ConvergentValidity,
    kruskal: KruskalWallisSummary,
    pairwise: list[PairwiseMannWhitneyResult],
    clustering: ClusteringSummary,
) -> HypothesesSummary:
    """Evaluate H1 and H2 strictly from computed empirical statistics."""
    sources = np.asarray([d.source for d in docs], dtype=object)
    countries = np.asarray([d.country for d in docs], dtype=object)

    cellar_x = axis_x[sources == "cellar_eu_law"]
    core_speeches_x = axis_x[(sources == "plenary_ep") & np.isin(countries, ["FR", "BE"])]
    innov_speeches_x = axis_x[(sources == "plenary_ep") & np.isin(countries, ["IE", "EE"])]
    core_combined_x = axis_x[
        (sources == "cellar_eu_law")
        | ((sources == "plenary_ep") & np.isin(countries, ["FR", "BE"]))
    ]

    cellar_mean = float(np.mean(cellar_x)) if cellar_x.size else 0.0
    core_speeches_mean = float(np.mean(core_speeches_x)) if core_speeches_x.size else 0.0
    innov_mean = float(np.mean(innov_speeches_x)) if innov_speeches_x.size else 0.0
    core_combined_mean = float(np.mean(core_combined_x)) if core_combined_x.size else 0.0

    if core_combined_x.size > 0 and innov_speeches_x.size > 0:
        mw_core_innov = stats.mannwhitneyu(
            core_combined_x, innov_speeches_x, alternative="two-sided"
        )
        core_vs_innov_p = float(mw_core_innov.pvalue)
    else:
        core_vs_innov_p = 1.0

    if not np.isfinite(core_vs_innov_p):
        core_vs_innov_p = 1.0

    if core_combined_mean > innov_mean and (
        kruskal.axis_x_by_country.p_value < 0.05 or core_vs_innov_p < 0.05
    ):
        h1_status = "supported"
    elif core_combined_mean > innov_mean:
        h1_status = "partially_supported"
    else:
        h1_status = "not_supported"

    h1_summary = (
        f"Core/CELLAR Axis X mean={core_combined_mean:.3f} vs IE/EE mean={innov_mean:.3f} "
        f"(CELLAR={cellar_mean:.3f}, FR+BE={core_speeches_mean:.3f}; "
        f"KW p={kruskal.axis_x_by_country.p_value:.4g}, MW p={core_vs_innov_p:.4g})."
    )
    h1_eval = HypothesisEvaluation(
        status=h1_status,
        summary=h1_summary,
        evidence={
            "cellar_axis_x_mean": round(cellar_mean, 4),
            "fr_be_axis_x_mean": round(core_speeches_mean, 4),
            "ie_ee_axis_x_mean": round(innov_mean, 4),
            "core_vs_innov_mannwhitney_p": round(core_vs_innov_p, 6),
            "kruskal_x_h": round(kruskal.axis_x_by_country.h_stat, 4),
            "kruskal_x_p": round(kruskal.axis_x_by_country.p_value, 6),
            "convergent_x_spearman_rho": round(convergent.axis_x_vs_llm_reg.spearman_rho, 4),
            "convergent_x_spearman_p": round(convergent.axis_x_vs_llm_reg.spearman_p, 6),
        },
    )

    sig_y_pairs = [
        f"{item.group_a}-{item.group_b}"
        for item in pairwise
        if item.axis == "axis_y" and item.significant_05
    ]
    if (
        kruskal.axis_y_by_country.p_value < 0.05
        and clustering.n_clusters >= 2
        and len(sig_y_pairs) >= 1
    ):
        h2_status = "supported"
    elif clustering.n_clusters >= 2 or kruskal.axis_y_by_country.p_value < 0.10:
        h2_status = "partially_supported"
    else:
        h2_status = "not_supported"

    h2_summary = (
        f"HDBSCAN found {clustering.n_clusters} clusters (noise={clustering.noise_pct:.2f}%); "
        f"Axis Y Kruskal-Wallis H={kruskal.axis_y_by_country.h_stat:.3f}, "
        f"p={kruskal.axis_y_by_country.p_value:.4g}; "
        f"{len(sig_y_pairs)} Holm-significant Axis Y country pairs."
    )
    h2_eval = HypothesisEvaluation(
        status=h2_status,
        summary=h2_summary,
        evidence={
            "kruskal_y_h": round(kruskal.axis_y_by_country.h_stat, 4),
            "kruskal_y_p": round(kruskal.axis_y_by_country.p_value, 6),
            "n_clusters": clustering.n_clusters,
            "noise_pct": clustering.noise_pct,
            "significant_axis_y_pairs": sig_y_pairs,
            "convergent_y_spearman_rho": round(convergent.axis_y_vs_llm_fed.spearman_rho, 4),
            "convergent_y_spearman_p": round(convergent.axis_y_vs_llm_fed.spearman_p, 6),
        },
    )
    return HypothesesSummary(H1=h1_eval, H2=h2_eval)


def _build_country_profiles(
    docs: list[CorpusDocument],
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    annotations: dict[str, AnnotationRecord],
    *,
    random_seed: int,
) -> list[CountryNLPProfile]:
    """Aggregate country/source NLP scores with 95% bootstrap confidence intervals."""
    grouped_indices: dict[tuple[str, str], list[int]] = {}
    for idx, doc in enumerate(docs):
        grouped_indices.setdefault((doc.country, doc.source), []).append(idx)

    order_map = {code: pos for pos, code in enumerate((*TARGET_COUNTRIES, "EU27_2020"))}
    sorted_keys = sorted(
        grouped_indices.keys(),
        key=lambda item: (order_map.get(item[0], 99), item[0], item[1]),
    )

    profiles: list[CountryNLPProfile] = []
    for country, source in sorted_keys:
        idxs = grouped_indices[(country, source)]
        x_vals = axis_x[idxs]
        y_vals = axis_y[idxs]
        x_mean, x_low, x_high = bootstrap_mean_ci(x_vals, n_resamples=1000, seed=random_seed)
        y_mean, y_low, y_high = bootstrap_mean_ci(y_vals, n_resamples=1000, seed=random_seed)

        llm_reg_vals = [
            annotations[docs[i].doc_id].regulatory_vs_innovation_score
            for i in idxs
            if docs[i].doc_id in annotations
        ]
        llm_fed_vals = [
            annotations[docs[i].doc_id].sovereignty_vs_supranational_score
            for i in idxs
            if docs[i].doc_id in annotations
        ]
        llm_reg_mean = float(np.mean(llm_reg_vals)) if llm_reg_vals else 0.0
        llm_fed_mean = float(np.mean(llm_fed_vals)) if llm_fed_vals else 0.0

        profiles.append(
            CountryNLPProfile(
                country=country,
                source=source,
                n_docs=len(idxs),
                axis_x_mean=x_mean,
                axis_x_ci_low=x_low,
                axis_x_ci_high=x_high,
                axis_y_mean=y_mean,
                axis_y_ci_low=y_low,
                axis_y_ci_high=y_high,
                llm_reg_mean=llm_reg_mean,
                llm_fed_mean=llm_fed_mean,
            )
        )
    return profiles


def aggregate_and_write_outputs(
    settings: AppSettings,
    documents: list[CorpusDocument],
    emb_doc_ids: list[str],
    emb_matrix: np.ndarray,
    annotations: dict[str, AnnotationRecord],
    *,
    failed_count: int = 0,
    axis_scores: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[ValidationMetricsReport, SummaryReport]:
    """Compute all NLP/statistical metrics, validate schemas, and write outputs atomically."""
    docs_by_id = {doc.doc_id: doc for doc in documents}
    aligned_docs: list[CorpusDocument] = []
    aligned_rows: list[int] = []
    for row_idx, doc_id in enumerate(emb_doc_ids):
        doc = docs_by_id.get(doc_id)
        if doc is not None:
            aligned_docs.append(doc)
            aligned_rows.append(row_idx)

    if not aligned_docs:
        raise ValueError(
            "Zero overlapping doc_ids between corpus documents and embeddings.parquet."
        )

    aligned_matrix = emb_matrix[aligned_rows]
    if axis_scores is None:
        axis_x, axis_y = score_documents_on_axes(aligned_matrix, settings)
    else:
        raw_x, raw_y = axis_scores
        axis_x = np.asarray(raw_x, dtype=np.float64)[aligned_rows]
        axis_y = np.asarray(raw_y, dtype=np.float64)[aligned_rows]

    clustering_res = run_umap_hdbscan(
        aligned_matrix,
        [doc.text for doc in aligned_docs],
        random_seed=settings.random_seed,
    )

    conv_x: list[float] = []
    conv_y: list[float] = []
    conv_llm_reg: list[float] = []
    conv_llm_fed: list[float] = []
    for idx, doc in enumerate(aligned_docs):
        ann = annotations.get(doc.doc_id)
        if ann is not None:
            conv_x.append(float(axis_x[idx]))
            conv_y.append(float(axis_y[idx]))
            conv_llm_reg.append(ann.regulatory_vs_innovation_score)
            conv_llm_fed.append(ann.sovereignty_vs_supranational_score)

    convergent = compute_convergent_validity(
        np.asarray(conv_x, dtype=np.float64),
        np.asarray(conv_llm_reg, dtype=np.float64),
        np.asarray(conv_y, dtype=np.float64),
        np.asarray(conv_llm_fed, dtype=np.float64),
    )

    countries = [doc.country for doc in aligned_docs]
    kruskal = compute_kruskal_wallis_by_country(countries, axis_x, axis_y)
    pairwise = compute_pairwise_mann_whitney(countries, axis_x, axis_y)

    llm_model = (
        settings.openrouter_model
        if settings.llm_provider == "openrouter"
        else settings.ollama_model
    )
    validation_report = ValidationMetricsReport(
        n_total_docs=len(documents),
        n_embedded=len(aligned_docs),
        n_classified=len(annotations),
        n_failed_classification=failed_count,
        embedding_model=settings.embedding_model,
        llm_model=llm_model,
        random_seed=settings.random_seed,
        convergent_validity=convergent,
        kruskal_wallis=kruskal,
        pairwise_mann_whitney=pairwise,
        clustering=clustering_res.summary,
    )

    profiles = _build_country_profiles(
        aligned_docs,
        axis_x,
        axis_y,
        annotations,
        random_seed=settings.random_seed,
    )
    hypotheses = _evaluate_hypotheses(
        aligned_docs,
        axis_x,
        axis_y,
        convergent,
        kruskal,
        pairwise,
        clustering_res.summary,
    )
    top_quotes = _select_diverse_quotes(aligned_docs, annotations, min_quotes=15, max_quotes=20)

    by_source = dict(sorted(Counter(doc.source for doc in aligned_docs).items()))
    by_country = dict(sorted(Counter(doc.country for doc in aligned_docs).items()))
    by_domain = dict(
        sorted(
            Counter(
                annotations[doc.doc_id].primary_domain
                for doc in aligned_docs
                if doc.doc_id in annotations
            ).items()
        )
    )
    summary_report = SummaryReport(
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        corpus_counts=CorpusCounts(
            total=len(aligned_docs),
            by_source=by_source,
            by_country=by_country,
            by_domain=by_domain,
        ),
        country_profiles=profiles,
        hypotheses=hypotheses,
        top_quotes=top_quotes,
    )

    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    settings.tables_dir.mkdir(parents=True, exist_ok=True)

    atomic_write_text(
        settings.outputs_dir / "validation_metrics.json",
        validation_report.model_dump_json(indent=2),
    )
    atomic_write_text(
        settings.outputs_dir / "summary_report.json",
        summary_report.model_dump_json(indent=2),
    )

    profile_df = pl.DataFrame(
        [profile.model_dump() for profile in profiles],
        schema={
            "country": pl.String,
            "source": pl.String,
            "n_docs": pl.Int64,
            "axis_x_mean": pl.Float64,
            "axis_x_ci_low": pl.Float64,
            "axis_x_ci_high": pl.Float64,
            "axis_y_mean": pl.Float64,
            "axis_y_ci_low": pl.Float64,
            "axis_y_ci_high": pl.Float64,
            "llm_reg_mean": pl.Float64,
            "llm_fed_mean": pl.Float64,
        },
    )
    _atomic_write_csv(profile_df, settings.tables_dir / "country_nlp_profile.csv")

    clusters_df = pl.DataFrame(
        {
            "doc_id": [doc.doc_id for doc in aligned_docs],
            "source": [doc.source for doc in aligned_docs],
            "country": [doc.country for doc in aligned_docs],
            "umap_x": clustering_res.coords_2d[:, 0].tolist(),
            "umap_y": clustering_res.coords_2d[:, 1].tolist(),
            "cluster_id": clustering_res.cluster_ids.tolist(),
            "cluster_label": clustering_res.doc_labels,
        }
    )
    _atomic_write_csv(clusters_df, settings.tables_dir / "umap_clusters.csv")

    quotes_df = pl.DataFrame(
        [quote.model_dump() for quote in top_quotes],
        schema={
            "doc_id": pl.String,
            "source": pl.String,
            "country": pl.String,
            "date": pl.String,
            "primary_domain": pl.String,
            "regulatory_vs_innovation_score": pl.Float64,
            "sovereignty_vs_supranational_score": pl.Float64,
            "evidence_quote": pl.String,
        },
    )
    _atomic_write_csv(quotes_df, settings.tables_dir / "evidence_quotes.csv")

    return validation_report, summary_report


def run_analysis_pipeline(settings: AppSettings) -> str:
    """Load corpus, embeddings, and LLM annotations; run full statistical & cluster analysis."""
    documents = load_corpus_documents(settings)
    emb_doc_ids, emb_matrix = load_embeddings_parquet(
        settings.data_processed_dir / "embeddings.parquet"
    )
    annotations_path = settings.data_processed_dir / "llm_annotations_raw.jsonl"
    if not annotations_path.exists():
        raise FileNotFoundError(
            f"LLM annotations file not found: {annotations_path}. Run `classify` first."
        )
    annotations = load_resumable_annotations(annotations_path)

    failed_path = settings.data_processed_dir / "llm_failed_ids.txt"
    failed_ids: set[str] = set()
    if failed_path.exists():
        failed_ids = {
            line.strip()
            for line in failed_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and line.strip() not in annotations
        }

    validation_report, summary_report = aggregate_and_write_outputs(
        settings,
        documents,
        emb_doc_ids,
        emb_matrix,
        annotations,
        failed_count=len(failed_ids),
    )
    return (
        f"Analyzed {validation_report.n_embedded} docs "
        f"(clusters={validation_report.clustering.n_clusters}, "
        f"H1={summary_report.hypotheses.H1.status}, "
        f"H2={summary_report.hypotheses.H2.status}) -> {settings.outputs_dir}"
    )
