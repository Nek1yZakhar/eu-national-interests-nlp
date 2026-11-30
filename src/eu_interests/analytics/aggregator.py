"""Master country profiles, coalition aggregation, and summary_report.json (TICKET-05/07)."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from eu_interests.analytics.clustering import ClusteringResult, run_umap_hdbscan
from eu_interests.analytics.stats import (
    bootstrap_mean_ci,
    compute_convergent_validity,
    compute_kruskal_wallis_by_country,
    compute_pairwise_mann_whitney,
)
from eu_interests.config import TARGET_COUNTRIES, AppSettings
from eu_interests.ingestion.http_client import atomic_write_text
from eu_interests.nlp.anchors import (
    DualAnchorScores,
    build_dual_scores_from_raw,
    score_documents_dual_axes,
)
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


QUOTE_GROUP_ORDER: tuple[str, ...] = ("FR", "IE", "BE", "AT", "EE", "EU27_2020")
QUOTE_DOMAIN_ORDER: tuple[str, ...] = (
    "tech_regulation_ai",
    "economy_tax_competitiveness",
    "migration_demography_identity",
    "sovereignty_institutions_foreign",
)


def _select_diverse_quotes(
    docs: list[CorpusDocument],
    annotations: dict[str, AnnotationRecord],
    *,
    max_per_group: int = 4,
    max_quotes: int = 24,
) -> list[EvidenceQuoteItem]:
    """Select up to 24 stratified verbatim quotes (4 per group across 4 substantive domains)."""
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

    sorted_candidates = sorted(candidates, key=_priority, reverse=True)
    buckets: dict[tuple[str, str], list[tuple[CorpusDocument, AnnotationRecord]]] = {}
    for item in sorted_candidates:
        doc, ann = item
        buckets.setdefault((doc.country, ann.primary_domain), []).append(item)

    selected: list[tuple[CorpusDocument, AnnotationRecord]] = []
    selected_ids: set[str] = set()
    group_counts: dict[str, int] = {group: 0 for group in QUOTE_GROUP_ORDER}

    # Pass 1: outer loop over 4 substantive domains, inner loop over 6 groups (1 per domain/group)
    for domain in QUOTE_DOMAIN_ORDER:
        for group in QUOTE_GROUP_ORDER:
            if len(selected) >= max_quotes or group_counts[group] >= max_per_group:
                continue
            queue = buckets.get((group, domain), [])
            while queue and queue[0][0].doc_id in selected_ids:
                queue.pop(0)
            if queue:
                item = queue.pop(0)
                selected.append(item)
                selected_ids.add(item[0].doc_id)
                group_counts[group] += 1

    # Pass 2: backfill within each group from substantive domains first, then 'other' as last resort
    for allow_other in (False, True):
        for group in QUOTE_GROUP_ORDER:
            while group_counts[group] < max_per_group and len(selected) < max_quotes:
                picked = None
                for item in sorted_candidates:
                    doc, ann = item
                    if doc.country != group or doc.doc_id in selected_ids:
                        continue
                    if not allow_other and ann.primary_domain == "other":
                        continue
                    picked = item
                    break
                if picked is None:
                    break
                selected.append(picked)
                selected_ids.add(picked[0].doc_id)
                group_counts[group] += 1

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
            speaker=doc.speaker,
            political_group=doc.political_group,
            migration_identity_stance=ann.migration_identity_stance,
            us_tech_dependency_frame=ann.us_tech_dependency_frame,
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
    axis_x_ep: np.ndarray,
    axis_y_ep: np.ndarray,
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

        if source == "plenary_ep":
            x_ep_mean, x_ep_low, x_ep_high = bootstrap_mean_ci(
                axis_x_ep[idxs], n_resamples=1000, seed=random_seed
            )
            y_ep_mean, y_ep_low, y_ep_high = bootstrap_mean_ci(
                axis_y_ep[idxs], n_resamples=1000, seed=random_seed
            )
        else:
            x_ep_mean = x_ep_low = x_ep_high = None
            y_ep_mean = y_ep_low = y_ep_high = None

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
                axis_x_ep_mean=x_ep_mean,
                axis_x_ep_ci_low=x_ep_low,
                axis_x_ep_ci_high=x_ep_high,
                axis_y_ep_mean=y_ep_mean,
                axis_y_ep_ci_low=y_ep_low,
                axis_y_ep_ci_high=y_ep_high,
                llm_reg_mean=llm_reg_mean,
                llm_fed_mean=llm_fed_mean,
            )
        )
    return profiles


def _write_corpus_scored_csv(
    settings: AppSettings,
    aligned_docs: list[CorpusDocument],
    dual: DualAnchorScores,
    annotations: dict[str, AnnotationRecord],
) -> Path:
    """Export scored corpus (without full text) to outputs/tables/corpus_scored.csv."""
    rows: list[dict[str, object]] = []
    for idx, doc in enumerate(aligned_docs):
        ann = annotations.get(doc.doc_id)
        z_ep_x = float(dual.z_ep_x[idx]) if np.isfinite(dual.z_ep_x[idx]) else None
        z_ep_y = float(dual.z_ep_y[idx]) if np.isfinite(dual.z_ep_y[idx]) else None
        rows.append(
            {
                "doc_id": doc.doc_id,
                "source": doc.source,
                "country": doc.country,
                "date": doc.date,
                "title": doc.title,
                "speaker": doc.speaker,
                "political_group": doc.political_group,
                "domain_hint": doc.domain_hint,
                "word_count": doc.word_count,
                "axis_x_raw": round(float(dual.raw_x[idx]), 6),
                "axis_y_raw": round(float(dual.raw_y[idx]), 6),
                "axis_x_z_all": round(float(dual.z_all_x[idx]), 6),
                "axis_y_z_all": round(float(dual.z_all_y[idx]), 6),
                "axis_x_z_ep": round(z_ep_x, 6) if z_ep_x is not None else None,
                "axis_y_z_ep": round(z_ep_y, 6) if z_ep_y is not None else None,
                "primary_domain": ann.primary_domain if ann is not None else None,
                "regulatory_vs_innovation_score": (
                    ann.regulatory_vs_innovation_score if ann is not None else None
                ),
                "sovereignty_vs_supranational_score": (
                    ann.sovereignty_vs_supranational_score if ann is not None else None
                ),
                "migration_identity_stance": (
                    ann.migration_identity_stance if ann is not None else None
                ),
                "us_tech_dependency_frame": (
                    ann.us_tech_dependency_frame if ann is not None else None
                ),
                "confidence": ann.confidence if ann is not None else None,
                "evidence_quote": ann.evidence_quote.strip() if ann is not None else None,
            }
        )

    df = pl.DataFrame(
        rows,
        schema={
            "doc_id": pl.String,
            "source": pl.String,
            "country": pl.String,
            "date": pl.String,
            "title": pl.String,
            "speaker": pl.String,
            "political_group": pl.String,
            "domain_hint": pl.String,
            "word_count": pl.Int64,
            "axis_x_raw": pl.Float64,
            "axis_y_raw": pl.Float64,
            "axis_x_z_all": pl.Float64,
            "axis_y_z_all": pl.Float64,
            "axis_x_z_ep": pl.Float64,
            "axis_y_z_ep": pl.Float64,
            "primary_domain": pl.String,
            "regulatory_vs_innovation_score": pl.Float64,
            "sovereignty_vs_supranational_score": pl.Float64,
            "migration_identity_stance": pl.String,
            "us_tech_dependency_frame": pl.String,
            "confidence": pl.Float64,
            "evidence_quote": pl.String,
        },
    )
    return _atomic_write_csv(df, settings.tables_dir / "corpus_scored.csv")


def _write_llm_stances_by_country_csv(
    settings: AppSettings,
    aligned_docs: list[CorpusDocument],
    annotations: dict[str, AnnotationRecord],
) -> Path:
    """Export distributions for migration_identity_stance and us_tech_dependency_frame."""
    rows: list[dict[str, object]] = []
    for field_name in ("migration_identity_stance", "us_tech_dependency_frame"):
        for country in QUOTE_GROUP_ORDER:
            country_anns = [
                annotations[doc.doc_id]
                for doc in aligned_docs
                if doc.country == country and doc.doc_id in annotations
            ]
            if not country_anns:
                continue
            counts = Counter(str(getattr(ann, field_name)) for ann in country_anns)
            total_all = len(country_anns)
            total_applicable = sum(
                cnt for stance, cnt in counts.items() if stance != "not_applicable"
            )
            for stance, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                share_all = round(100.0 * cnt / total_all, 2) if total_all > 0 else 0.0
                if stance == "not_applicable" or total_applicable == 0:
                    share_app = 0.0
                else:
                    share_app = round(100.0 * cnt / total_applicable, 2)
                rows.append(
                    {
                        "field": field_name,
                        "country": country,
                        "stance": stance,
                        "count": cnt,
                        "share_all_pct": share_all,
                        "share_applicable_pct": share_app,
                    }
                )

    df = pl.DataFrame(
        rows,
        schema={
            "field": pl.String,
            "country": pl.String,
            "stance": pl.String,
            "count": pl.Int64,
            "share_all_pct": pl.Float64,
            "share_applicable_pct": pl.Float64,
        },
    )
    return _atomic_write_csv(df, settings.tables_dir / "llm_stances_by_country.csv")


def _write_ep_political_group_profile_csv(
    settings: AppSettings,
    aligned_docs: list[CorpusDocument],
    dual: DualAnchorScores,
    annotations: dict[str, AnnotationRecord],
) -> Path:
    """Export EP speeches breakdown by (country, political_group)."""
    country_totals: Counter[str] = Counter()
    grouped: dict[tuple[str, str], list[int]] = {}
    for idx, doc in enumerate(aligned_docs):
        if doc.source != "plenary_ep":
            continue
        country_totals[doc.country] += 1
        pg = (doc.political_group or "").strip() or "Unknown"
        grouped.setdefault((doc.country, pg), []).append(idx)

    order_map = {code: pos for pos, code in enumerate(TARGET_COUNTRIES)}
    sorted_keys = sorted(
        grouped.keys(),
        key=lambda item: (order_map.get(item[0], 99), -len(grouped[item]), item[1]),
    )

    rows: list[dict[str, object]] = []
    for country, pg in sorted_keys:
        idxs = grouped[(country, pg)]
        n_docs = len(idxs)
        total_country = country_totals[country]
        share_pct = round(100.0 * n_docs / total_country, 2) if total_country > 0 else 0.0
        x_ep_vals = dual.z_ep_x[idxs]
        y_ep_vals = dual.z_ep_y[idxs]
        x_ep_mean = float(np.nanmean(x_ep_vals)) if np.isfinite(x_ep_vals).any() else 0.0
        y_ep_mean = float(np.nanmean(y_ep_vals)) if np.isfinite(y_ep_vals).any() else 0.0

        reg_vals = [
            annotations[aligned_docs[i].doc_id].regulatory_vs_innovation_score
            for i in idxs
            if aligned_docs[i].doc_id in annotations
        ]
        fed_vals = [
            annotations[aligned_docs[i].doc_id].sovereignty_vs_supranational_score
            for i in idxs
            if aligned_docs[i].doc_id in annotations
        ]
        llm_reg_mean = float(np.mean(reg_vals)) if reg_vals else 0.0
        llm_fed_mean = float(np.mean(fed_vals)) if fed_vals else 0.0

        rows.append(
            {
                "country": country,
                "political_group": pg,
                "n_docs": n_docs,
                "share_country_pct": share_pct,
                "axis_x_ep_mean": round(x_ep_mean, 4),
                "axis_y_ep_mean": round(y_ep_mean, 4),
                "llm_reg_mean": round(llm_reg_mean, 4),
                "llm_fed_mean": round(llm_fed_mean, 4),
            }
        )

    df = pl.DataFrame(
        rows,
        schema={
            "country": pl.String,
            "political_group": pl.String,
            "n_docs": pl.Int64,
            "share_country_pct": pl.Float64,
            "axis_x_ep_mean": pl.Float64,
            "axis_y_ep_mean": pl.Float64,
            "llm_reg_mean": pl.Float64,
            "llm_fed_mean": pl.Float64,
        },
    )
    return _atomic_write_csv(df, settings.tables_dir / "ep_political_group_profile.csv")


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
    ep_mask = np.asarray([doc.source == "plenary_ep" for doc in aligned_docs], dtype=bool)
    if axis_scores is None:
        dual = score_documents_dual_axes(aligned_matrix, ep_mask, settings)
    else:
        raw_x, raw_y = axis_scores
        dual = build_dual_scores_from_raw(
            np.asarray(raw_x, dtype=np.float64)[aligned_rows],
            np.asarray(raw_y, dtype=np.float64)[aligned_rows],
            ep_mask,
        )

    axis_x = dual.z_all_x
    axis_y = dual.z_all_y
    axis_x_ep = dual.z_ep_x
    axis_y_ep = dual.z_ep_y

    ep_indices = [idx for idx, is_ep in enumerate(ep_mask) if is_ep]
    ep_docs = [aligned_docs[idx] for idx in ep_indices]
    if ep_indices:
        clustering_res = run_umap_hdbscan(
            aligned_matrix[ep_indices],
            [doc.text for doc in ep_docs],
            random_seed=settings.random_seed,
        )
    else:
        clustering_res = ClusteringResult(
            coords_2d=np.empty((0, 2), dtype=np.float64),
            cluster_ids=np.empty(0, dtype=int),
            doc_labels=[],
            summary=ClusteringSummary(
                n_clusters=0, n_noise=0, noise_pct=0.0, cluster_labels={}
            ),
        )

    conv_x: list[float] = []
    conv_y: list[float] = []
    conv_llm_reg: list[float] = []
    conv_llm_fed: list[float] = []
    ep_conv_x: list[float] = []
    ep_conv_y: list[float] = []
    ep_conv_llm_reg: list[float] = []
    ep_conv_llm_fed: list[float] = []
    for idx, doc in enumerate(aligned_docs):
        ann = annotations.get(doc.doc_id)
        if ann is not None:
            conv_x.append(float(axis_x[idx]))
            conv_y.append(float(axis_y[idx]))
            conv_llm_reg.append(ann.regulatory_vs_innovation_score)
            conv_llm_fed.append(ann.sovereignty_vs_supranational_score)
            if doc.source == "plenary_ep" and np.isfinite(axis_x_ep[idx]):
                ep_conv_x.append(float(axis_x_ep[idx]))
                ep_conv_y.append(float(axis_y_ep[idx]))
                ep_conv_llm_reg.append(ann.regulatory_vs_innovation_score)
                ep_conv_llm_fed.append(ann.sovereignty_vs_supranational_score)

    convergent = compute_convergent_validity(
        np.asarray(conv_x, dtype=np.float64),
        np.asarray(conv_llm_reg, dtype=np.float64),
        np.asarray(conv_y, dtype=np.float64),
        np.asarray(conv_llm_fed, dtype=np.float64),
    )
    convergent_ep = (
        compute_convergent_validity(
            np.asarray(ep_conv_x, dtype=np.float64),
            np.asarray(ep_conv_llm_reg, dtype=np.float64),
            np.asarray(ep_conv_y, dtype=np.float64),
            np.asarray(ep_conv_llm_fed, dtype=np.float64),
        )
        if len(ep_conv_x) >= 2
        else None
    )

    if ep_indices:
        kw_countries = [doc.country for doc in ep_docs]
        kw_x = axis_x_ep[ep_indices]
        kw_y = axis_y_ep[ep_indices]
    else:
        kw_countries = [doc.country for doc in aligned_docs]
        kw_x = axis_x
        kw_y = axis_y
    kruskal = compute_kruskal_wallis_by_country(kw_countries, kw_x, kw_y)
    pairwise = compute_pairwise_mann_whitney(kw_countries, kw_x, kw_y)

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
        convergent_validity_ep=convergent_ep,
        kruskal_wallis=kruskal,
        pairwise_mann_whitney=pairwise,
        clustering=clustering_res.summary,
    )

    profiles = _build_country_profiles(
        aligned_docs,
        axis_x,
        axis_y,
        axis_x_ep,
        axis_y_ep,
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
    top_quotes = _select_diverse_quotes(aligned_docs, annotations, max_per_group=4, max_quotes=24)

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
            "axis_x_ep_mean": pl.Float64,
            "axis_x_ep_ci_low": pl.Float64,
            "axis_x_ep_ci_high": pl.Float64,
            "axis_y_ep_mean": pl.Float64,
            "axis_y_ep_ci_low": pl.Float64,
            "axis_y_ep_ci_high": pl.Float64,
            "llm_reg_mean": pl.Float64,
            "llm_fed_mean": pl.Float64,
        },
    )
    _atomic_write_csv(profile_df, settings.tables_dir / "country_nlp_profile.csv")

    clusters_df = pl.DataFrame(
        {
            "doc_id": [doc.doc_id for doc in ep_docs],
            "source": [doc.source for doc in ep_docs],
            "country": [doc.country for doc in ep_docs],
            "political_group": [doc.political_group for doc in ep_docs],
            "primary_domain": [
                annotations[doc.doc_id].primary_domain if doc.doc_id in annotations else None
                for doc in ep_docs
            ],
            "umap_x": clustering_res.coords_2d[:, 0].tolist() if ep_docs else [],
            "umap_y": clustering_res.coords_2d[:, 1].tolist() if ep_docs else [],
            "cluster_id": clustering_res.cluster_ids.tolist() if ep_docs else [],
            "cluster_label": clustering_res.doc_labels,
        },
        schema={
            "doc_id": pl.String,
            "source": pl.String,
            "country": pl.String,
            "political_group": pl.String,
            "primary_domain": pl.String,
            "umap_x": pl.Float64,
            "umap_y": pl.Float64,
            "cluster_id": pl.Int64,
            "cluster_label": pl.String,
        },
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
            "speaker": pl.String,
            "political_group": pl.String,
            "migration_identity_stance": pl.String,
            "us_tech_dependency_frame": pl.String,
        },
    )
    _atomic_write_csv(quotes_df, settings.tables_dir / "evidence_quotes.csv")

    _write_corpus_scored_csv(settings, aligned_docs, dual, annotations)
    _write_llm_stances_by_country_csv(settings, aligned_docs, annotations)
    _write_ep_political_group_profile_csv(settings, aligned_docs, dual, annotations)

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
