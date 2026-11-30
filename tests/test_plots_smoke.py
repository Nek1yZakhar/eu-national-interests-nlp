"""Offline smoke tests for academic theme, 6 PNG/SVG figures, and Perplexity brief (TICKET-06)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from eu_interests.config import EU27_COUNTRIES, TARGET_COUNTRIES, AppSettings
from eu_interests.schemas import (
    ClusteringSummary,
    ConvergentValidity,
    CorpusCounts,
    CorrelationMetric,
    CountryNLPProfile,
    EvidenceQuoteItem,
    HypothesesSummary,
    HypothesisEvaluation,
    KruskalWallisMetric,
    KruskalWallisSummary,
    PairwiseMannWhitneyResult,
    SummaryReport,
    ValidationMetricsReport,
)
from eu_interests.viz.plots import build_perplexity_brief, render_all_figures
from eu_interests.viz.theme import COUNTRY_PALETTE, add_source_footer, apply_academic_theme

EXPECTED_FIGURE_STEMS: tuple[str, ...] = (
    "01_discursive_axes_scatter",
    "02_umap_clusters",
    "03_council_coalitions_network",
    "04_eu_budget_net_balances",
    "05_demography_migration_replacement",
    "06_tech_tax_paradox",
    "07_nlp_validation",
    "08_council_clustermap",
    "09_country_parallel_profile",
    "10_llm_stances_migration_tech",
)


def _populate_synthetic_outputs(root: Path) -> AppSettings:
    """Create minimal schema-valid synthetic outputs in tmp_path for offline plotting tests."""
    settings = AppSettings(project_root=root)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    settings.tables_dir.mkdir(parents=True, exist_ok=True)

    profiles = [
        CountryNLPProfile(
            country="FR",
            source="plenary_ep",
            n_docs=90,
            axis_x_mean=0.45,
            axis_x_ci_low=0.28,
            axis_x_ci_high=0.62,
            axis_y_mean=0.14,
            axis_y_ci_low=-0.03,
            axis_y_ci_high=0.31,
            llm_reg_mean=0.52,
            llm_fed_mean=0.19,
        ),
        CountryNLPProfile(
            country="BE",
            source="plenary_ep",
            n_docs=85,
            axis_x_mean=0.38,
            axis_x_ci_low=0.20,
            axis_x_ci_high=0.55,
            axis_y_mean=0.61,
            axis_y_ci_low=0.43,
            axis_y_ci_high=0.79,
            llm_reg_mean=0.44,
            llm_fed_mean=0.64,
        ),
        CountryNLPProfile(
            country="IE",
            source="plenary_ep",
            n_docs=82,
            axis_x_mean=-0.52,
            axis_x_ci_low=-0.71,
            axis_x_ci_high=-0.33,
            axis_y_mean=0.05,
            axis_y_ci_low=-0.12,
            axis_y_ci_high=0.22,
            llm_reg_mean=-0.48,
            llm_fed_mean=0.08,
        ),
        CountryNLPProfile(
            country="EE",
            source="plenary_ep",
            n_docs=80,
            axis_x_mean=-0.41,
            axis_x_ci_low=-0.60,
            axis_x_ci_high=-0.22,
            axis_y_mean=0.19,
            axis_y_ci_low=0.02,
            axis_y_ci_high=0.36,
            llm_reg_mean=-0.37,
            llm_fed_mean=0.21,
        ),
        CountryNLPProfile(
            country="AT",
            source="plenary_ep",
            n_docs=83,
            axis_x_mean=0.11,
            axis_x_ci_low=-0.06,
            axis_x_ci_high=0.28,
            axis_y_mean=-0.56,
            axis_y_ci_low=-0.74,
            axis_y_ci_high=-0.38,
            llm_reg_mean=0.15,
            llm_fed_mean=-0.54,
        ),
        CountryNLPProfile(
            country="EU27_2020",
            source="cellar_eu_law",
            n_docs=110,
            axis_x_mean=0.74,
            axis_x_ci_low=0.59,
            axis_x_ci_high=0.89,
            axis_y_mean=0.68,
            axis_y_ci_low=0.52,
            axis_y_ci_high=0.84,
            llm_reg_mean=0.79,
            llm_fed_mean=0.71,
        ),
    ]
    pd.DataFrame([p.model_dump() for p in profiles]).to_csv(
        settings.tables_dir / "country_nlp_profile.csv",
        index=False,
        encoding="utf-8",
    )

    quotes: list[EvidenceQuoteItem] = []
    domains = (
        "tech_regulation_ai",
        "economy_tax_competitiveness",
        "migration_demography_identity",
        "sovereignty_institutions_foreign",
    )
    for i in range(18):
        country = TARGET_COUNTRIES[i % len(TARGET_COUNTRIES)] if i < 14 else "EU27_2020"
        source = "plenary_ep" if i < 14 else "cellar_eu_law"
        quotes.append(
            EvidenceQuoteItem(
                doc_id=f"doc_smoke_{i + 1:03d}",
                source=source,
                country=country,
                date=f"2024-0{(i % 9) + 1}-15",
                primary_domain=domains[i % len(domains)],
                regulatory_vs_innovation_score=round(-0.6 + (i % 5) * 0.35, 2),
                sovereignty_vs_supranational_score=round(-0.5 + ((i + 1) % 5) * 0.3, 2),
                evidence_quote=(
                    f"Representative European policy statement number {i + 1} "
                    f"for {country} on {domains[i % len(domains)]}."
                ),
            )
        )
    pd.DataFrame([q.model_dump() for q in quotes]).to_csv(
        settings.tables_dir / "evidence_quotes.csv",
        index=False,
        encoding="utf-8",
    )

    summary = SummaryReport(
        generated_at_utc="2026-11-30T14:30:00Z",
        corpus_counts=CorpusCounts(
            total=530,
            by_source={"plenary_ep": 420, "cellar_eu_law": 110},
            by_country={"FR": 90, "BE": 85, "IE": 82, "EE": 80, "AT": 83, "EU27_2020": 110},
            by_domain={
                "tech_regulation_ai": 140,
                "economy_tax_competitiveness": 135,
                "migration_demography_identity": 125,
                "sovereignty_institutions_foreign": 130,
            },
        ),
        country_profiles=profiles,
        hypotheses=HypothesesSummary(
            H1=HypothesisEvaluation(
                status="supported",
                summary="CELLAR и FR/BE статистически смещены к регулированию относительно IE/EE.",
                evidence={"kruskal_p": 1.2e-5},
            ),
            H2=HypothesisEvaluation(
                status="supported",
                summary="Кластеры разделяют федерализм BE/FR, прагматизм IE/EE и суверенитет AT.",
                evidence={"kruskal_p": 4.5e-5},
            ),
        ),
        top_quotes=quotes[:16],
    )
    (settings.outputs_dir / "summary_report.json").write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )

    metrics = ValidationMetricsReport(
        n_total_docs=530,
        n_embedded=530,
        n_classified=525,
        n_failed_classification=5,
        embedding_model="microsoft/harrier-oss-v1-0.6b",
        llm_model="nvidia/nemotron-3.5-super-vl:free",
        random_seed=42,
        convergent_validity=ConvergentValidity(
            axis_x_vs_llm_reg=CorrelationMetric(
                spearman_rho=0.71,
                spearman_p=1.4e-14,
                pearson_r=0.69,
                pearson_p=3.2e-13,
                n=525,
            ),
            axis_y_vs_llm_fed=CorrelationMetric(
                spearman_rho=0.64,
                spearman_p=2.1e-11,
                pearson_r=0.62,
                pearson_p=8.4e-11,
                n=525,
            ),
        ),
        kruskal_wallis=KruskalWallisSummary(
            axis_x_by_country=KruskalWallisMetric(h_stat=34.2, p_value=1.2e-5),
            axis_y_by_country=KruskalWallisMetric(h_stat=27.9, p_value=4.5e-5),
        ),
        pairwise_mann_whitney=[
            PairwiseMannWhitneyResult(
                axis="axis_x",
                group_a="FR",
                group_b="IE",
                u_stat=5420.0,
                p_raw=0.0002,
                p_holm=0.002,
                significant_05=True,
            ),
            PairwiseMannWhitneyResult(
                axis="axis_y",
                group_a="BE",
                group_b="AT",
                u_stat=5110.0,
                p_raw=0.0005,
                p_holm=0.005,
                significant_05=True,
            ),
        ],
        clustering=ClusteringSummary(
            n_clusters=3,
            n_noise=4,
            noise_pct=11.11,
            cluster_labels={
                "0": "ai, compliance, risk, regulation",
                "1": "tax, growth, startups, market",
                "2": "border, asylum, sovereignty, treaty",
            },
        ),
    )
    (settings.outputs_dir / "validation_metrics.json").write_text(
        metrics.model_dump_json(indent=2),
        encoding="utf-8",
    )

    umap_rows = []
    centers = {0: (2.2, 1.8), 1: (-2.0, -0.5), 2: (0.4, -2.3), -1: (0.0, 0.2)}
    labels_map = {
        0: "ai, compliance, risk, regulation",
        1: "tax, growth, startups, market",
        2: "border, asylum, sovereignty, treaty",
        -1: "noise",
    }
    for idx in range(36):
        cid = -1 if idx < 4 else (idx % 3)
        cx, cy = centers[cid]
        umap_rows.append(
            {
                "doc_id": f"doc_umap_{idx:03d}",
                "source": "cellar_eu_law" if idx % 6 == 0 else "plenary_ep",
                "country": "EU27_2020" if idx % 6 == 0 else TARGET_COUNTRIES[idx % 5],
                "umap_x": cx + ((idx % 5) - 2) * 0.22,
                "umap_y": cy + ((idx % 4) - 1.5) * 0.21,
                "cluster_id": cid,
                "cluster_label": labels_map[cid],
            }
        )
    pd.DataFrame(umap_rows).to_csv(
        settings.tables_dir / "umap_clusters.csv",
        index=False,
        encoding="utf-8",
    )

    # 27 EU member states with exact 100.0% QMV population sum.
    base_shares = {
        "DE": 18.6,
        "FR": 15.2,
        "IT": 13.1,
        "ES": 10.8,
        "PL": 8.2,
        "RO": 4.2,
        "NL": 4.0,
        "BE": 2.6,
        "CZ": 2.4,
        "GR": 2.3,
        "PT": 2.3,
        "SE": 2.3,
        "HU": 2.1,
        "AT": 2.0,
        "BG": 1.4,
        "DK": 1.3,
        "FI": 1.2,
        "SK": 1.2,
        "IE": 1.2,
        "HR": 0.9,
        "LT": 0.6,
        "SI": 0.5,
        "LV": 0.4,
        "EE": 0.3,
        "CY": 0.2,
        "LU": 0.2,
        "MT": 0.5,
    }
    stats_rows = [
        {
            "geo": code,
            "total_votes": 646,
            "with_majority_pct": 94.5 if code in ("BE", "FR") else 89.2,
            "against_pct": 3.5 if code == "AT" else 2.1,
            "abstain_pct": 3.4,
            "qmv_pop_share_pct": base_shares[code],
        }
        for code in EU27_COUNTRIES
    ]
    pd.DataFrame(stats_rows).to_csv(
        settings.tables_dir / "council_country_stats.csv",
        index=False,
        encoding="utf-8",
    )

    alliance_rows = []
    for i, ca in enumerate(EU27_COUNTRIES):
        for j in range(i + 1, len(EU27_COUNTRIES)):
            cb = EU27_COUNTRIES[j]
            rate = 0.86 + ((i + j) % 10) * 0.012
            alliance_rows.append(
                {
                    "country_a": ca,
                    "country_b": cb,
                    "agreement_rate": round(min(rate, 0.99), 4),
                    "shared_votes": 620,
                }
            )
    pd.DataFrame(alliance_rows).to_csv(
        settings.tables_dir / "council_alliances.csv",
        index=False,
        encoding="utf-8",
    )

    ep_rows = [
        {
            "geo": code,
            "mep_count": {"FR": 81, "BE": 22, "IE": 14, "AT": 20, "EE": 7}[code],
            "votes_analyzed": 120,
            "mean_agreement_index": {
                "FR": 0.64,
                "BE": 0.78,
                "IE": 0.71,
                "AT": 0.62,
                "EE": 0.75,
            }[code],
        }
        for code in TARGET_COUNTRIES
    ]
    pd.DataFrame(ep_rows).to_csv(
        settings.tables_dir / "ep10_cohesion.csv",
        index=False,
        encoding="utf-8",
    )

    budget_rows = []
    base_bal = {"FR": -9500.0, "IE": 420.0, "BE": 3200.0, "AT": -1450.0, "EE": 610.0}
    base_gni = {"FR": -0.34, "IE": 0.11, "BE": 0.58, "AT": -0.31, "EE": 1.65}
    for yr in range(2015, 2026):
        for code in TARGET_COUNTRIES:
            delta = (yr - 2020) * 35.0
            budget_rows.append(
                {
                    "geo": code,
                    "year": yr,
                    "operating_balance_meur": base_bal[code] + delta,
                    "gni_share_pct": base_gni[code] + (yr - 2020) * 0.01,
                }
            )
    pd.DataFrame(budget_rows).to_csv(
        settings.tables_dir / "eu_budget_balance.csv",
        index=False,
        encoding="utf-8",
    )

    es_rows = []
    tfr_base = {"FR": 1.79, "BE": 1.54, "IE": 1.63, "AT": 1.41, "EE": 1.48, "EU27_2020": 1.46}
    fb_pct_base = {"FR": 13.1, "BE": 18.6, "IE": 21.4, "AT": 21.8, "EE": 15.2}
    asy_base = {
        "FR": 145000,
        "BE": 35000,
        "IE": 13500,
        "AT": 58000,
        "EE": 3200,
        "EU27_2020": 1048000,
    }
    gerd_base = {"FR": 2.18, "BE": 3.41, "IE": 1.02, "AT": 3.22, "EE": 1.78, "EU27_2020": 2.24}

    for yr in (2020, 2022, 2024):
        for code in (*TARGET_COUNTRIES, "EU27_2020"):
            es_rows.append(
                {
                    "dataset": "demo_find",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "TOTFERRT",
                    "value": tfr_base[code] - (yr - 2020) * 0.02,
                }
            )
            es_rows.append(
                {
                    "dataset": "migr_asyappctza",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "FRST",
                    "value": asy_base[code] + (yr - 2020) * 500,
                }
            )
            es_rows.append(
                {
                    "dataset": "rd_e_gerdtot",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "GERD_PC_GDP",
                    "value": gerd_base[code],
                }
            )
            es_rows.append(
                {
                    "dataset": "gov_10a_taxag",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "TAX_PC_GDP",
                    "value": 22.0 if code == "IE" else 42.5,
                }
            )
            es_rows.append(
                {
                    "dataset": "isoc_eb_ai",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "E_AI_TANY_PC_ENT",
                    "value": 14.5 if code == "BE" else 10.2,
                }
            )
            gdp = 500_000.0
            gni = 360_000.0 if code == "IE" else 495_000.0
            es_rows.append(
                {
                    "dataset": "nasa_10_nf_tr",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "B1GQ",
                    "value": gdp,
                }
            )
            es_rows.append(
                {
                    "dataset": "nasa_10_nf_tr",
                    "geo": code,
                    "time": str(yr),
                    "indicator": "B5GQ",
                    "value": gni,
                }
            )
            if code in fb_pct_base:
                es_rows.append(
                    {
                        "dataset": "migr_pop3ctb",
                        "geo": code,
                        "time": str(yr),
                        "indicator": "TOTAL",
                        "value": 10_000_000.0,
                    }
                )
                es_rows.append(
                    {
                        "dataset": "migr_pop3ctb",
                        "geo": code,
                        "time": str(yr),
                        "indicator": "FOR",
                        "value": 10_000_000.0 * (fb_pct_base[code] / 100.0),
                    }
                )
    # Zero-denominator edge case row must be filtered cleanly without ZeroDivisionError.
    es_rows.append(
        {"dataset": "migr_pop3ctb", "geo": "FR", "time": "2019", "indicator": "TOTAL", "value": 0.0}
    )
    es_rows.append(
        {"dataset": "migr_pop3ctb", "geo": "FR", "time": "2019", "indicator": "FOR", "value": 10.0}
    )
    es_rows.append(
        {
            "dataset": "nasa_10_nf_tr",
            "geo": "IE",
            "time": "2019",
            "indicator": "B1GQ",
            "value": 100.0,
        }
    )
    es_rows.append(
        {"dataset": "nasa_10_nf_tr", "geo": "IE", "time": "2019", "indicator": "B5GQ", "value": 0.0}
    )

    pd.DataFrame(es_rows).to_csv(
        settings.tables_dir / "eurostat_macro.csv",
        index=False,
        encoding="utf-8",
    )

    wb_rd = {
        "FR": ("FRA", 2.18),
        "IE": ("IRL", 1.02),
        "BE": ("BEL", 3.41),
        "AT": ("AUT", 3.22),
        "EE": ("EST", 1.78),
        "EU27_2020": ("EUU", 2.24),
        "USA": ("USA", 3.59),
        "CHN": ("CHN", 2.56),
        "RUS": ("RUS", 0.94),
    }
    wb_rows = [
        {
            "country_iso3": iso3,
            "geo": geo,
            "year": 2022,
            "indicator": "GB.XPD.RSDV.GD.ZS",
            "value": val,
        }
        for geo, (iso3, val) in wb_rd.items()
    ]
    pd.DataFrame(wb_rows).to_csv(
        settings.tables_dir / "worldbank_indicators.csv",
        index=False,
        encoding="utf-8",
    )

    stance_rows = []
    for code in (*TARGET_COUNTRIES, "EU27_2020"):
        stance_rows.append(
            {
                "field": "migration_identity_stance",
                "country": code,
                "stance": "security_border_control",
                "count": 20,
                "share_all_pct": 20.0,
                "share_applicable_pct": 60.0,
            }
        )
        stance_rows.append(
            {
                "field": "migration_identity_stance",
                "country": code,
                "stance": "economic_integration",
                "count": 13,
                "share_all_pct": 13.0,
                "share_applicable_pct": 40.0,
            }
        )
        stance_rows.append(
            {
                "field": "us_tech_dependency_frame",
                "country": code,
                "stance": "promotes_eu_autonomy",
                "count": 18,
                "share_all_pct": 18.0,
                "share_applicable_pct": 65.0,
            }
        )
        stance_rows.append(
            {
                "field": "us_tech_dependency_frame",
                "country": code,
                "stance": "favorable_to_us_capital",
                "count": 10,
                "share_all_pct": 10.0,
                "share_applicable_pct": 35.0,
            }
        )
    pd.DataFrame(stance_rows).to_csv(
        settings.tables_dir / "llm_stances_by_country.csv",
        index=False,
        encoding="utf-8",
    )
    return settings


def test_theme_initialization_and_footer() -> None:
    apply_academic_theme()
    assert plt.rcParams["figure.facecolor"] == "#FFFFFF"
    assert plt.rcParams["axes.facecolor"] == "#FFFFFF"
    assert plt.rcParams["grid.color"] == "#DDDDDD"
    assert plt.rcParams["axes.unicode_minus"] is True
    assert "DejaVu Sans" in plt.rcParams["font.sans-serif"]
    assert "DejaVu Sans" in plt.rcParams["font.sans-serif"]

    expected_palette = {
        "FR": "#0072B2",
        "IE": "#009E73",
        "BE": "#E69F00",
        "AT": "#D55E00",
        "EE": "#CC79A7",
        "EU27_2020": "#000000",
        "USA": "#56B4E9",
        "CHN": "#B45309",
        "RUS": "#6B7280",
    }
    assert expected_palette == COUNTRY_PALETTE

    fig, ax = plt.subplots(figsize=(5, 3))
    try:
        ax.plot([0, 1], [-1, 1])
        add_source_footer(fig, "Источник: тестовый набор данных ЕС.")
        assert len(fig.texts) == 1
        assert "Источник:" in fig.texts[0].get_text()
    finally:
        plt.close(fig)


def test_render_all_figures_and_perplexity_brief_offline(tmp_path: Path) -> None:
    settings = _populate_synthetic_outputs(tmp_path)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        render_msg = render_all_figures(settings)
        brief_msg = build_perplexity_brief(settings)

    font_warnings = [
        str(w.message)
        for w in captured
        if any(tok in str(w.message) for tok in ("findfont", "missing from font", "Glyph"))
    ]
    assert not font_warnings, f"Unexpected Matplotlib font warnings: {font_warnings}"
    assert "10/10" in render_msg
    assert "PERPLEXITY_BRIEF.md" in brief_msg

    for stem in EXPECTED_FIGURE_STEMS:
        png_path = settings.figures_dir / f"{stem}.png"
        svg_path = settings.figures_dir / f"{stem}.svg"
        assert png_path.exists(), f"Missing PNG: {png_path}"
        assert svg_path.exists(), f"Missing SVG: {svg_path}"
        assert png_path.stat().st_size > 5_000, f"PNG unexpectedly small: {png_path}"
        assert svg_path.stat().st_size > 1_000, f"SVG unexpectedly small: {svg_path}"

        with Image.open(png_path) as img:
            assert img.format == "PNG"
            assert img.width > 1000 and img.height > 600
            dpi = img.info.get("dpi")
            assert dpi is not None
            assert round(dpi[0]) == 300 and round(dpi[1]) == 300

        svg_text = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg_text and "</svg>" in svg_text

    brief_path = settings.outputs_dir / "PERPLEXITY_BRIEF.md"
    assert brief_path.exists()
    brief_text = brief_path.read_text(encoding="utf-8")
    assert "H1" in brief_text and "H2" in brief_text
    assert "supported" in brief_text
    assert "0.7100" in brief_text
    assert "1.400e-14" in brief_text
    assert "100.00%" in brief_text
    assert "doc_smoke_001" in brief_text
    assert "doc_smoke_018" in brief_text

    # Verify JSON reports remain valid after visualization.
    SummaryReport.model_validate_json(
        (settings.outputs_dir / "summary_report.json").read_text(encoding="utf-8")
    )
    ValidationMetricsReport.model_validate(
        json.loads((settings.outputs_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    )


def test_render_and_brief_skip_gracefully_when_inputs_missing(tmp_path: Path) -> None:
    settings = AppSettings(project_root=tmp_path)
    render_msg = render_all_figures(settings)
    brief_msg = build_perplexity_brief(settings)

    assert "0/10" in render_msg
    assert "PERPLEXITY_BRIEF.md" in brief_msg
    assert not (settings.outputs_dir / "PERPLEXITY_BRIEF.md").exists()
    assert not settings.figures_dir.exists()
