"""Generates publication figures 01..06 in 300 DPI PNG and SVG (TICKET-06)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from eu_interests.config import (
    EU_AGGREGATE,
    EXTERNAL_BENCHMARKS,
    TARGET_COUNTRIES,
    AppSettings,
)
from eu_interests.ingestion.http_client import atomic_write_text
from eu_interests.schemas import SummaryReport, ValidationMetricsReport
from eu_interests.viz.theme import (
    CLUSTER_PALETTE,
    COUNTRY_LINESTYLES,
    COUNTRY_MARKERS,
    COUNTRY_PALETTE,
    add_source_footer,
    apply_academic_theme,
    country_label_ru,
)

ALL_BENCHMARK_GEOS: tuple[str, ...] = (
    *TARGET_COUNTRIES,
    EU_AGGREGATE,
    *EXTERNAL_BENCHMARKS,
)


def _save_figure(fig: Figure, figures_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save a Matplotlib figure as both 300 DPI PNG and vector SVG, then close it."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    try:
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
        fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.18)
    finally:
        plt.close(fig)
    return png_path, svg_path


def _parse_year_series(series: pd.Series) -> pd.Series:
    """Extract numeric 4-digit year from string or integer time columns."""
    extracted = series.astype(str).str.extract(r"(\d{4})", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _short_text(text: str, max_len: int = 38) -> str:
    """Shorten labels cleanly for annotations and legends."""
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[: max_len - 1].rstrip()}…"


def _draw_empty_notice(ax: plt.Axes, message: str) -> None:
    """Render an informative Russian empty-state message inside an axis."""
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        color="#6B7280",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F9FAFB", "edgecolor": "#E5E7EB"},
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_01_discursive_axes_scatter(settings: AppSettings) -> tuple[Path, Path]:
    """01_discursive_axes_scatter: 2-panel global (z_all) vs EP-only (z_ep) positioning."""
    profile_path = settings.tables_dir / "country_nlp_profile.csv"
    summary_path = settings.outputs_dir / "summary_report.json"
    metrics_path = settings.outputs_dir / "validation_metrics.json"

    df = pd.read_csv(profile_path, encoding="utf-8")
    summary = SummaryReport.model_validate_json(summary_path.read_text(encoding="utf-8"))
    metrics = ValidationMetricsReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    fig, (ax_all, ax_ep) = plt.subplots(1, 2, figsize=(14.4, 7.0))
    for ax in (ax_all, ax_ep):
        ax.axvline(0.0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)
        ax.axhline(0.0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)

    if df.empty:
        _draw_empty_notice(ax_all, "Недостаточно данных в country_nlp_profile.csv")
        _draw_empty_notice(ax_ep, "Недостаточно данных в country_nlp_profile.csv")
    else:
        offsets_all: dict[str, tuple[int, int]] = {
            "AT": (-64, 14),
            "EE": (12, 14),
            "FR": (12, -16),
            "BE": (-64, -18),
            "IE": (12, -12),
            "EU27_2020": (-95, -24),
        }
        offsets_ep: dict[str, tuple[int, int]] = {
            "AT": (-58, -18),
            "EE": (12, 14),
            "FR": (12, -16),
            "BE": (-58, 14),
            "IE": (12, -12),
        }

        def _draw_panel(
            ax: plt.Axes,
            sub_df: pd.DataFrame,
            x_col: str,
            x_lo_col: str,
            x_hi_col: str,
            y_col: str,
            y_lo_col: str,
            y_hi_col: str,
            offsets: dict[str, tuple[int, int]],
            *,
            collect_legend: bool,
        ) -> None:
            for _idx, row in sub_df.iterrows():
                country = str(row["country"])
                source = str(row["source"])
                n_docs = int(row["n_docs"])
                if pd.isna(row[x_col]) or pd.isna(row[y_col]):
                    continue
                x = float(row[x_col])
                y = float(row[y_col])
                x_low = max(0.0, x - float(row[x_lo_col]))
                x_high = max(0.0, float(row[x_hi_col]) - x)
                y_low = max(0.0, y - float(row[y_lo_col]))
                y_high = max(0.0, float(row[y_hi_col]) - y)

                is_eu = source == "cellar_eu_law" or country == EU_AGGREGATE
                color = COUNTRY_PALETTE.get(country, "#4B5563")
                marker = "D" if is_eu else COUNTRY_MARKERS.get(country, "o")
                size = 135 if is_eu else 110

                ax.errorbar(
                    x,
                    y,
                    xerr=[[x_low], [x_high]],
                    yerr=[[y_low], [y_high]],
                    fmt="none",
                    ecolor=color,
                    elinewidth=1.4,
                    capsize=3.5,
                    capthick=1.2,
                    alpha=0.82,
                    zorder=2,
                )
                label_base = (
                    "EU27 (законы CELLAR)" if is_eu else country_label_ru(country)
                )
                ax.scatter(
                    [x],
                    [y],
                    s=size,
                    c=color,
                    marker=marker,
                    edgecolors="#FFFFFF",
                    linewidths=1.0,
                    zorder=5 if is_eu else 4,
                    label=f"{label_base} (n={n_docs})" if collect_legend else None,
                )
                short_tag = (
                    f"EU27 CELLAR (n={n_docs})" if is_eu else f"{country} (n={n_docs})"
                )
                dx, dy = offsets.get(country, (12, 12))
                ax.annotate(
                    short_tag,
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.6,
                    fontweight="bold" if is_eu else "normal",
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=0.20",
                        "facecolor": "#FFFFFF",
                        "alpha": 0.92,
                        "edgecolor": color if is_eu else "#D1D5DB",
                        "linewidth": 0.8,
                    },
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.7},
                    zorder=6,
                )

            x_vals = pd.concat(
                [sub_df[x_lo_col].dropna(), sub_df[x_hi_col].dropna(), pd.Series([0.0])],
                ignore_index=True,
            )
            y_vals = pd.concat(
                [sub_df[y_lo_col].dropna(), sub_df[y_hi_col].dropna(), pd.Series([0.0])],
                ignore_index=True,
            )
            x_span = max(0.4, float(x_vals.max() - x_vals.min()))
            y_span = max(0.4, float(y_vals.max() - y_vals.min()))
            ax.set_xlim(float(x_vals.min()) - 0.24 * x_span, float(x_vals.max()) + 0.24 * x_span)
            ax.set_ylim(float(y_vals.min()) - 0.36 * y_span, float(y_vals.max()) + 0.26 * y_span)

        _draw_panel(
            ax_all,
            df,
            "axis_x_mean",
            "axis_x_ci_low",
            "axis_x_ci_high",
            "axis_y_mean",
            "axis_y_ci_low",
            "axis_y_ci_high",
            offsets_all,
            collect_legend=True,
        )

        ep_df = df[df["source"] == "plenary_ep"].copy()
        has_ep_cols = (
            "axis_x_ep_mean" in ep_df.columns
            and ep_df["axis_x_ep_mean"].notna().any()
            and ep_df["axis_y_ep_mean"].notna().any()
        )
        if ep_df.empty:
            _draw_empty_notice(ax_ep, "Нет данных plenary_ep")
        elif has_ep_cols:
            _draw_panel(
                ax_ep,
                ep_df,
                "axis_x_ep_mean",
                "axis_x_ep_ci_low",
                "axis_x_ep_ci_high",
                "axis_y_ep_mean",
                "axis_y_ep_ci_low",
                "axis_y_ep_ci_high",
                offsets_ep,
                collect_legend=False,
            )
        else:
            _draw_panel(
                ax_ep,
                ep_df,
                "axis_x_mean",
                "axis_x_ci_low",
                "axis_x_ci_high",
                "axis_y_mean",
                "axis_y_ci_low",
                "axis_y_ci_high",
                offsets_ep,
                collect_legend=False,
            )

        quadrants = (
            (0.98, 0.97, "right", "top", "Регулирование + Федерализм"),
            (0.02, 0.97, "left", "top", "Дерегулирование + Федерализм"),
            (0.98, 0.03, "right", "bottom", "Регулирование + Суверенитет"),
            (0.02, 0.03, "left", "bottom", "Дерегулирование + Суверенитет"),
        )
        for ax in (ax_all, ax_ep):
            for qx, qy, ha, va, qtext in quadrants:
                ax.text(
                    qx,
                    qy,
                    qtext,
                    transform=ax.transAxes,
                    ha=ha,
                    va=va,
                    fontsize=7.8,
                    color="#6B7280",
                    style="italic",
                )

        handles, labels = ax_all.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.915),
                ncol=min(6, len(handles)),
                fontsize=8.3,
                frameon=True,
            )

    cv_x = metrics.convergent_validity.axis_x_vs_llm_reg
    cv_y = metrics.convergent_validity.axis_y_vs_llm_fed
    cv_ep = metrics.convergent_validity_ep
    kw_x = metrics.kruskal_wallis.axis_x_by_country
    kw_y = metrics.kruskal_wallis.axis_y_by_country
    ep_line = (
        f" | ЕП (n={cv_ep.axis_x_vs_llm_reg.n}): ρ_X={cv_ep.axis_x_vs_llm_reg.spearman_rho:.2f}, "
        f"ρ_Y={cv_ep.axis_y_vs_llm_fed.spearman_rho:.2f}"
        if cv_ep is not None
        else ""
    )
    stats_text = (
        f"Валидность (n={cv_x.n}): ρ_X={cv_x.spearman_rho:.2f} (p={cv_x.spearman_p:.1e}), "
        f"ρ_Y={cv_y.spearman_rho:.2f} (p={cv_y.spearman_p:.1e}){ep_line}\n"
        f"KW (ЕП): H_X={kw_x.h_stat:.2f} (p={kw_x.p_value:.1e}), "
        f"H_Y={kw_y.h_stat:.2f} (p={kw_y.p_value:.1e}) | "
        f"H1={summary.hypotheses.H1.status}, H2={summary.hypotheses.H2.status}"
    )
    ax_ep.text(
        0.50,
        0.09,
        stats_text,
        transform=ax_ep.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#1F2937",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#F9FAFB",
            "edgecolor": "#D1D5DB",
            "alpha": 0.94,
        },
        zorder=7,
    )

    ax_all.set_title("Общая шкала: законы CELLAR (EU27) vs речи ЕП", fontsize=11.0, pad=10)
    ax_ep.set_title("Чистая шкала внутри 500 речей ЕП (z_ep)", fontsize=11.0, pad=10)
    ax_all.set_xlabel("Ось X: Дерегулирование (−) ←→ Регулирование (+), z_all")
    ax_ep.set_xlabel("Ось X: Дерегулирование (−) ←→ Регулирование (+), z_ep")
    ax_all.set_ylabel("Ось Y: Суверенитет (−) ←→ Федерализм (+), z")
    ax_ep.set_ylabel("")

    fig.suptitle(
        "Позиционирование стран ЕС и актов CELLAR по дискурсивным осям (H1/H2)",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.85))
    add_source_footer(
        fig,
        "Источник: PlenaryEP v2 (речи депутатов ЕП), EUR-Lex CELLAR (акты ЕС 2020–2026); "
        "усы — 95% бутстрап-ДИ (1 000 выборок).",
    )
    return _save_figure(fig, settings.figures_dir, "01_discursive_axes_scatter")


def _plot_02_umap_clusters(settings: AppSettings) -> tuple[Path, Path]:
    """02_umap_clusters: 2D UMAP projection of 500 EP speeches with full c-TF-IDF labels."""
    clusters_path = settings.tables_dir / "umap_clusters.csv"
    df = pd.read_csv(clusters_path, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.8, 7.2))
    if df.empty:
        _draw_empty_notice(ax, "Недостаточно данных в umap_clusters.csv")
    else:
        if "source" in df.columns:
            ep_only = df[df["source"] == "plenary_ep"]
            if not ep_only.empty:
                df = ep_only.copy()
        df["cluster_id"] = pd.to_numeric(df["cluster_id"], errors="coerce").fillna(-1).astype(int)
        noise_df = df[df["cluster_id"] < 0]
        if not noise_df.empty:
            noise_pct = (len(noise_df) / len(df)) * 100.0
            ax.scatter(
                noise_df["umap_x"],
                noise_df["umap_y"],
                s=20,
                c="#A6A6A6",
                marker="x",
                linewidths=0.9,
                alpha=0.55,
                label=f"Шум / выбросы (n={len(noise_df)}, {noise_pct:.2f}%)",
                zorder=1,
            )

        texts = []
        cluster_ids = sorted(cid for cid in df["cluster_id"].unique() if cid >= 0)
        for idx, cid in enumerate(cluster_ids):
            sub = df[df["cluster_id"] == cid]
            color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
            raw_label = str(sub["cluster_label"].iloc[0]) if not sub.empty else f"cluster_{cid}"

            ax.scatter(
                sub["umap_x"],
                sub["umap_y"],
                s=30,
                c=color,
                marker="o",
                alpha=0.80,
                edgecolors="#FFFFFF",
                linewidths=0.40,
                label=f"C{cid}: {raw_label} (n={len(sub)})",
                zorder=3,
            )

            cx = float(sub["umap_x"].median())
            cy = float(sub["umap_y"].median())
            ax.scatter(
                [cx],
                [cy],
                s=95,
                c=color,
                marker="D",
                edgecolors="#111827",
                linewidths=1.0,
                zorder=5,
            )
            txt = ax.text(
                cx,
                cy,
                f"C{cid}: {raw_label}",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#111111",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#FFFFFF",
                    "edgecolor": color,
                    "alpha": 0.94,
                    "linewidth": 1.0,
                },
                zorder=6,
            )
            texts.append(txt)

        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        x_pad = max(0.8, 0.12 * (x_hi - x_lo))
        y_pad = max(0.8, 0.14 * (y_hi - y_lo))
        ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
        if texts:
            adjust_text(
                texts,
                ax=ax,
                expand=(1.25, 1.35),
                arrowprops={"arrowstyle": "->", "color": "#4B5563", "lw": 0.9, "alpha": 0.8},
            )

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.11),
            ncol=min(3, max(1, len(cluster_ids) + (1 if not noise_df.empty else 0))),
            fontsize=8.2,
            title="Тематические кластеры HDBSCAN (c-TF-IDF по 500 речам ЕП)",
            title_fontsize=8.8,
        )

    ax.set_title("2D UMAP-карта тематических кластеров HDBSCAN (500 речей Европарламента)")
    ax.set_xlabel("Компонента UMAP-1 (косинусная метрика)")
    ax.set_ylabel("Компонента UMAP-2 (косинусная метрика)")

    fig.tight_layout(rect=(0.0, 0.16, 1.0, 0.96))
    add_source_footer(
        fig,
        "Источник: эмбеддинги 500 речей PlenaryEP v2; 5D UMAP + HDBSCAN для кластеризации, "
        "2D UMAP (cosine) для проекции, метки c-TF-IDF с фильтрацией процедурных стоп-слов.",
    )
    return _save_figure(fig, settings.figures_dir, "02_umap_clusters")


def _plot_03_council_coalitions_network(settings: AppSettings) -> tuple[Path, Path]:
    """03_council_coalitions_network: 2-panel Council majority & QMV vs EP10 delegation cohesion."""
    alliances_path = settings.tables_dir / "council_alliances.csv"
    stats_path = settings.tables_dir / "council_country_stats.csv"
    ep10_path = settings.tables_dir / "ep10_cohesion.csv"

    alliances = pd.read_csv(alliances_path, encoding="utf-8")
    stats = pd.read_csv(stats_path, encoding="utf-8")
    ep10 = pd.read_csv(ep10_path, encoding="utf-8") if ep10_path.exists() else pd.DataFrame()

    fig, (ax_bar, ax_scatter) = plt.subplots(1, 2, figsize=(14.0, 6.0))

    if stats.empty:
        _draw_empty_notice(ax_bar, "Нет данных в council_country_stats.csv")
        _draw_empty_notice(ax_scatter, "Нет данных в council_country_stats.csv")
    else:
        top_allies: dict[str, str] = {}
        if not alliances.empty:
            for code in (*TARGET_COUNTRIES, "HU"):
                sub_a = alliances[
                    (alliances["country_a"] == code) | (alliances["country_b"] == code)
                ].copy()
                if sub_a.empty:
                    continue
                sub_a["ally"] = np.where(
                    sub_a["country_a"] == code, sub_a["country_b"], sub_a["country_a"]
                )
                sub_a = sub_a[sub_a["ally"] != code].sort_values(
                    "agreement_rate", ascending=False
                )
                top2 = [
                    f"{r['ally']} ({float(r['agreement_rate']):.2f})"
                    for _, r in sub_a.head(2).iterrows()
                ]
                if top2:
                    top_allies[code] = ", ".join(top2)

        focus_codes = [c for c in (*TARGET_COUNTRIES, "HU") if c in set(stats["geo"])]
        sub_stats = stats[stats["geo"].isin(focus_codes)].copy()
        sub_stats["with_majority_pct"] = pd.to_numeric(
            sub_stats["with_majority_pct"], errors="coerce"
        )
        sub_stats["qmv_pop_share_pct"] = pd.to_numeric(
            sub_stats["qmv_pop_share_pct"], errors="coerce"
        )
        sub_stats = sub_stats.sort_values("with_majority_pct", ascending=True).reset_index(
            drop=True
        )

        y_pos = np.arange(len(sub_stats))
        colors = [
            "#9CA3AF" if str(g) == "HU" else COUNTRY_PALETTE.get(str(g), "#4B5563")
            for g in sub_stats["geo"]
        ]
        bars = ax_bar.barh(
            y_pos,
            sub_stats["with_majority_pct"],
            color=colors,
            edgecolor="#1F2937",
            linewidth=0.7,
            height=0.58,
            zorder=3,
        )
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(
            [
                "Венгрия (HU, диссидент)" if str(g) == "HU" else country_label_ru(str(g))
                for g in sub_stats["geo"]
            ],
            fontsize=8.8,
            fontweight="bold",
        )
        ax_bar.set_xlim(0.0, 128.0)
        ax_bar.set_xlabel("Голосования с большинством Совета ЕС, %")
        ax_bar.set_title("Единство с большинством Совета, вес QMV и топ-2 союзника")

        for bar, (_, row) in zip(bars, sub_stats.iterrows(), strict=True):
            code = str(row["geo"])
            maj = float(row["with_majority_pct"])
            qmv = float(row["qmv_pop_share_pct"]) if pd.notna(row["qmv_pop_share_pct"]) else 0.0
            ally_txt = f" | союз.: {top_allies[code]}" if code in top_allies else ""
            ax_bar.text(
                maj + 1.2,
                bar.get_y() + bar.get_height() / 2.0,
                f"{maj:.1f}% (QMV {qmv:.1f}%{ally_txt})",
                va="center",
                ha="left",
                fontsize=7.8,
                color="#111827",
            )

        # Panel B: Council majority (%) vs EP10 delegation cohesion (Agreement Index)
        if ep10.empty:
            _draw_empty_notice(ax_scatter, "Нет данных в ep10_cohesion.csv")
        else:
            merged = pd.merge(
                stats[["geo", "with_majority_pct", "qmv_pop_share_pct"]],
                ep10[["geo", "mean_agreement_index", "mep_count"]],
                on="geo",
                how="inner",
            )
            merged["with_majority_pct"] = pd.to_numeric(
                merged["with_majority_pct"], errors="coerce"
            )
            merged["mean_agreement_index"] = pd.to_numeric(
                merged["mean_agreement_index"], errors="coerce"
            )
            merged = merged.dropna(subset=["with_majority_pct", "mean_agreement_index"])

            bg = merged[~merged["geo"].isin((*TARGET_COUNTRIES, "HU"))]
            if not bg.empty:
                ax_scatter.scatter(
                    bg["with_majority_pct"],
                    bg["mean_agreement_index"],
                    s=45,
                    c="#CBD5E1",
                    edgecolors="#64748B",
                    linewidths=0.7,
                    alpha=0.80,
                    label="Остальные страны ЕС-27",
                    zorder=2,
                )

            texts_sc = []
            for code in (*TARGET_COUNTRIES, "HU"):
                row_df = merged[merged["geo"] == code]
                if row_df.empty:
                    continue
                r0 = row_df.iloc[0]
                cx = float(r0["with_majority_pct"])
                cy = float(r0["mean_agreement_index"])
                color = "#6B7280" if code == "HU" else COUNTRY_PALETTE[code]
                marker = "X" if code == "HU" else COUNTRY_MARKERS[code]
                ax_scatter.scatter(
                    [cx],
                    [cy],
                    s=125,
                    c=color,
                    marker=marker,
                    edgecolors="#111827",
                    linewidths=1.0,
                    label="HU (ориентир)" if code == "HU" else country_label_ru(code),
                    zorder=4,
                )
                texts_sc.append(
                    ax_scatter.text(
                        cx,
                        cy,
                        f"{code} ({cy:.2f})",
                        fontsize=8.3,
                        fontweight="bold",
                        color=color,
                        bbox={
                            "boxstyle": "round,pad=0.18",
                            "facecolor": "#FFFFFF",
                            "alpha": 0.88,
                            "edgecolor": "#D1D5DB",
                        },
                        zorder=5,
                    )
                )
            if texts_sc:
                adjust_text(
                    texts_sc,
                    ax=ax_scatter,
                    expand=(1.2, 1.3),
                    arrowprops={"arrowstyle": "-", "color": "#6B7280", "lw": 0.7},
                )
            ax_scatter.set_xlabel("Голосования с большинством Совета ЕС, %")
            ax_scatter.set_ylabel("Сплочённость делегации в ЕП-10 (Agreement Index)")
            ax_scatter.set_title("Правительства в Совете ЕС vs депутаты в ЕП-10")
            ax_scatter.legend(loc="lower left", fontsize=7.8)

    fig.suptitle(
        "Коалиции и власть в Совете ЕС против партийного раскола в ЕП-10",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: EuropeScope Open API (голосования Совета ЕС, матрица 27×27 и ЕП-10) и "
        "Eurostat demo_gind (доли населения QMV).",
    )
    return _save_figure(fig, settings.figures_dir, "03_council_coalitions_network")


def _plot_04_eu_budget_net_balances(settings: AppSettings) -> tuple[Path, Path]:
    """04_eu_budget_net_balances: Operating budgetary balance time series 2015-2025."""
    budget_path = settings.tables_dir / "eu_budget_balance.csv"
    df = pd.read_csv(budget_path, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), sharex=True)
    ax_meur, ax_gni = axes

    if df.empty:
        _draw_empty_notice(ax_meur, "Нет данных в eu_budget_balance.csv")
        _draw_empty_notice(ax_gni, "Нет данных % ВНД")
    else:
        df = df[df["geo"].isin(TARGET_COUNTRIES)].copy()
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df["operating_balance_meur"] = pd.to_numeric(df["operating_balance_meur"], errors="coerce")
        df["gni_share_pct"] = pd.to_numeric(df["gni_share_pct"], errors="coerce")
        df = df.dropna(subset=["year"]).sort_values(["geo", "year"])

        for ax in axes:
            ax.axhline(0.0, color="#222222", linestyle="-", linewidth=0.95, zorder=1)
            ax.axvspan(2020.0, 2021.0, color="#E5E7EB", alpha=0.50, zorder=0)
            ax.axvline(2020.08, color="#555555", linestyle=":", linewidth=0.9, zorder=1)
            ax.axvline(2022.15, color="#555555", linestyle=":", linewidth=0.9, zorder=1)

        ax_meur.annotate(
            "Brexit / COVID-19\n(2020)",
            xy=(2020.08, 0.48),
            xycoords=("data", "axes fraction"),
            ha="right",
            va="center",
            fontsize=7.8,
            color="#374151",
            xytext=(-6, 0),
            textcoords="offset points",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#FFFFFF",
                "alpha": 0.90,
                "edgecolor": "#D1D5DB",
                "linewidth": 0.6,
            },
        )
        ax_meur.annotate(
            "Инфляционный шок\n(2022)",
            xy=(2022.15, 0.48),
            xycoords=("data", "axes fraction"),
            ha="left",
            va="center",
            fontsize=7.8,
            color="#374151",
            xytext=(6, 0),
            textcoords="offset points",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#FFFFFF",
                "alpha": 0.90,
                "edgecolor": "#D1D5DB",
                "linewidth": 0.6,
            },
        )

        has_gni = df["gni_share_pct"].notna().any()
        for code in TARGET_COUNTRIES:
            sub = df[df["geo"] == code]
            if sub.empty:
                continue
            color = COUNTRY_PALETTE[code]
            marker = COUNTRY_MARKERS[code]
            ls = COUNTRY_LINESTYLES.get(code, "-")
            label = country_label_ru(code)

            valid_meur = sub.dropna(subset=["operating_balance_meur"])
            if not valid_meur.empty:
                ax_meur.plot(
                    valid_meur["year"],
                    valid_meur["operating_balance_meur"],
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    linewidth=1.9,
                    markersize=5.2,
                    label=label,
                    zorder=3,
                )

            valid_gni = sub.dropna(subset=["gni_share_pct"])
            if not valid_gni.empty:
                ax_gni.plot(
                    valid_gni["year"],
                    valid_gni["gni_share_pct"],
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    linewidth=1.9,
                    markersize=5.2,
                    label=label,
                    zorder=3,
                )

        be_gni = df[(df["geo"] == "BE") & (df["year"] >= 2022)].dropna(
            subset=["gni_share_pct"]
        )
        if not be_gni.empty:
            be_pt = be_gni.iloc[-1]
            ax_gni.annotate(
                "Разворот Бельгии в плюс\n(2022–2025)",
                xy=(float(be_pt["year"]), float(be_pt["gni_share_pct"])),
                xytext=(-95, 36),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=COUNTRY_PALETTE["BE"],
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#FFFFFF",
                    "alpha": 0.92,
                    "edgecolor": COUNTRY_PALETTE["BE"],
                    "linewidth": 0.8,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": COUNTRY_PALETTE["BE"],
                    "lw": 1.0,
                },
                zorder=6,
            )

        if not has_gni:
            _draw_empty_notice(ax_gni, "Показатель % ВНД отсутствует")

        ax_meur.set_title("Абсолютное сальдо (млн EUR)")
        ax_meur.set_xlabel("Год")
        ax_meur.set_ylabel("Чистое операционное сальдо, млн EUR")
        ax_meur.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _p: f"{v:,.0f}".replace(",", " "))
        )
        ax_meur.text(
            0.02,
            0.96,
            "Чистый реципиент (> 0)",
            transform=ax_meur.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            color="#059669",
        )
        ax_meur.text(
            0.02,
            0.04,
            "Чистый донор (< 0)",
            transform=ax_meur.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.2,
            color="#DC2626",
        )

        ax_gni.set_title("Относительное сальдо (% ВНД)")
        ax_gni.set_xlabel("Год")
        ax_gni.set_ylabel("Операционное сальдо, % от ВНД")

        handles, labels = ax_meur.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.915),
                ncol=len(handles),
            )

    fig.suptitle(
        "Чистое операционное сальдо бюджета ЕС для целевых стран (2015–2025 гг.)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.87))
    add_source_footer(
        fig,
        "Источник: Европейская комиссия, официальный отчёт "
        "EU budget spending and revenue 2000–2025 (Operating Budgetary Balance).",
    )
    return _save_figure(fig, settings.figures_dir, "04_eu_budget_net_balances")


def _plot_05_demography_migration_replacement(settings: AppSettings) -> tuple[Path, Path]:
    """05_demography_migration_replacement: Fertility (TFR), foreign-born share, and asylum."""
    eurostat_path = settings.tables_dir / "eurostat_macro.csv"
    wb_path = settings.tables_dir / "worldbank_indicators.csv"
    df = pd.read_csv(eurostat_path, encoding="utf-8")
    wb_df = pd.read_csv(wb_path, encoding="utf-8") if wb_path.exists() else pd.DataFrame()

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.6, 6.4))

    if df.empty:
        _draw_empty_notice(ax_left, "Нет данных в eurostat_macro.csv")
        _draw_empty_notice(ax_right, "Нет данных в eurostat_macro.csv")
    else:
        df = df.copy()
        df["year"] = _parse_year_series(df["time"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["year", "value"])

        tfr_df = df[(df["dataset"] == "demo_find") & (df["indicator"] == "TOTFERRT")][
            ["geo", "year", "value"]
        ].rename(columns={"value": "tfr"})

        pop_sub = df[df["dataset"] == "migr_pop3ctb"]
        pop_for = pop_sub[pop_sub["indicator"] == "FOR"][["geo", "year", "value"]].rename(
            columns={"value": "pop_for"}
        )
        pop_tot = pop_sub[pop_sub["indicator"] == "TOTAL"][["geo", "year", "value"]].rename(
            columns={"value": "pop_tot"}
        )
        merged_pop = pd.merge(pop_for, pop_tot, on=["geo", "year"], how="inner")
        merged_pop = merged_pop[merged_pop["pop_tot"] > 0].copy()
        merged_pop["foreign_born_pct"] = (merged_pop["pop_for"] / merged_pop["pop_tot"]) * 100.0

        panel_a_df = pd.merge(
            tfr_df,
            merged_pop[["geo", "year", "foreign_born_pct"]],
            on=["geo", "year"],
            how="inner",
        ).sort_values(["geo", "year"])

        ax_left.axhline(
            2.1,
            color="#DC2626",
            linestyle="--",
            linewidth=1.1,
            alpha=0.80,
            label="Порог воспроизводства (2,1)",
        )
        eu_tfr_val: float | None = None
        eu_tfr_yr: int | None = None
        if not wb_df.empty:
            wb_eu = wb_df[
                (wb_df["geo"] == EU_AGGREGATE) & (wb_df["indicator"] == "SP.DYN.TFRT.IN")
            ].copy()
            wb_eu["year"] = pd.to_numeric(wb_eu["year"], errors="coerce")
            wb_eu["value"] = pd.to_numeric(wb_eu["value"], errors="coerce")
            wb_eu = wb_eu.dropna(subset=["year", "value"]).sort_values("year")
            if not wb_eu.empty:
                eu_tfr_val = float(wb_eu.iloc[-1]["value"])
                eu_tfr_yr = int(wb_eu.iloc[-1]["year"])
        if eu_tfr_val is None:
            eu_tfr = tfr_df[tfr_df["geo"] == EU_AGGREGATE].sort_values("year")
            if not eu_tfr.empty:
                eu_tfr_val = float(eu_tfr.iloc[-1]["tfr"])
                eu_tfr_yr = int(eu_tfr.iloc[-1]["year"])

        if eu_tfr_val is not None and eu_tfr_yr is not None:
            ax_left.axhline(
                eu_tfr_val,
                color=COUNTRY_PALETTE[EU_AGGREGATE],
                linestyle=":",
                linewidth=1.4,
                label=f"ЕС-27 СКР ({eu_tfr_yr}): {eu_tfr_val:.2f}",
            )

        if panel_a_df.empty:
            _draw_empty_notice(ax_left, "Нет пересечения годов для demo_find и migr_pop3ctb")
        else:
            dem_offsets: dict[str, tuple[int, int]] = {
                "FR": (-18, 14),
                "IE": (16, 14),
                "BE": (14, -14),
                "AT": (-12, -18),
                "EE": (-52, -12),
            }
            for code in (*TARGET_COUNTRIES, EU_AGGREGATE):
                sub = panel_a_df[panel_a_df["geo"] == code].sort_values("year")
                if sub.empty:
                    continue
                color = COUNTRY_PALETTE.get(code, "#4B5563")
                marker = COUNTRY_MARKERS.get(code, "o")
                if len(sub) > 1:
                    ax_left.plot(
                        sub["foreign_born_pct"],
                        sub["tfr"],
                        color=color,
                        alpha=0.72,
                        linewidth=2.0,
                        zorder=2,
                    )
                    first_pt = sub.iloc[0]
                    ax_left.scatter(
                        [float(first_pt["foreign_born_pct"])],
                        [float(first_pt["tfr"])],
                        s=34,
                        c="#FFFFFF",
                        edgecolors=color,
                        linewidths=1.3,
                        zorder=3,
                    )
                    prev_pt = sub.iloc[-2]
                    last_pt = sub.iloc[-1]
                    ax_left.annotate(
                        "",
                        xy=(float(last_pt["foreign_born_pct"]), float(last_pt["tfr"])),
                        xytext=(float(prev_pt["foreign_born_pct"]), float(prev_pt["tfr"])),
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": color,
                            "lw": 1.6,
                            "mutation_scale": 11,
                        },
                        zorder=3,
                    )
                latest = sub.iloc[-1]
                lx = float(latest["foreign_born_pct"])
                ly = float(latest["tfr"])
                lyr = int(latest["year"])
                ax_left.scatter(
                    [lx],
                    [ly],
                    s=115,
                    c=color,
                    marker=marker,
                    edgecolors="#FFFFFF",
                    linewidths=0.9,
                    label=f"{country_label_ru(code)} ({lyr})",
                    zorder=4,
                )
                dx, dy = dem_offsets.get(code, (12, 10))
                ax_left.annotate(
                    f"{code} ({lyr})",
                    (lx, ly),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "#FFFFFF",
                        "alpha": 0.90,
                        "edgecolor": color,
                        "linewidth": 0.6,
                    },
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7, "alpha": 0.75},
                    zorder=6,
                )

        ax_left.set_title("СКР против доли рождённых за рубежом (2015→2024)")
        ax_left.set_xlabel("Доля населения, рождённого за рубежом (FOR / TOTAL), %")
        ax_left.set_ylabel("Суммарный коэффициент рождаемости (СКР)")
        ax_left.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            fontsize=7.8,
        )

        asy_df = df[(df["dataset"] == "migr_asyappctza") & (df["indicator"] == "FRST")].copy()
        asy_target = asy_df[asy_df["geo"].isin(TARGET_COUNTRIES)].sort_values(["geo", "year"])
        if asy_target.empty:
            _draw_empty_notice(ax_right, "Нет данных migr_asyappctza (FRST)")
        else:
            use_thousands = float(asy_target["value"].max()) >= 2000.0
            scale = 1000.0 if use_thousands else 1.0
            for code in TARGET_COUNTRIES:
                sub = asy_target[asy_target["geo"] == code]
                if sub.empty:
                    continue
                ax_right.plot(
                    sub["year"],
                    sub["value"] / scale,
                    color=COUNTRY_PALETTE[code],
                    linestyle=COUNTRY_LINESTYLES.get(code, "-"),
                    marker=COUNTRY_MARKERS[code],
                    linewidth=1.9,
                    markersize=5.0,
                    label=country_label_ru(code),
                    zorder=3,
                )

            eu_asy = asy_df[asy_df["geo"] == EU_AGGREGATE].sort_values("year")
            if not eu_asy.empty:
                last_row = eu_asy.iloc[-1]
                eu_val = float(last_row["value"])
                eu_yr = int(last_row["year"])
                ax_right.text(
                    0.03,
                    0.95,
                    f"ЕС-27 всего ({eu_yr}): {eu_val:,.0f}".replace(",", " ") + " заявок",
                    transform=ax_right.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8.2,
                    color="#374151",
                    bbox={
                        "boxstyle": "round,pad=0.35",
                        "facecolor": "#F9FAFB",
                        "edgecolor": "#E5E7EB",
                    },
                )

            ax_right.set_title("Первичные прошения об убежище (FRST)")
            ax_right.set_xlabel("Год")
            ax_right.set_ylabel(
                "Число первичных заявок, тыс. чел."
                if use_thousands
                else "Число первичных заявок, чел."
            )
            ax_right.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=3,
                fontsize=7.8,
            )

    fig.suptitle(
        "Демографическое замещение и миграционная нагрузка в странах ЕС",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.16, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: Eurostat (demo_find — TOTFERRT; migr_pop3ctb — FOR / TOTAL × 100%; "
        "migr_asyappctza — FRST) и World Bank (SP.DYN.TFRT.IN для ЕС-27 за 2024 г.).",
    )
    return _save_figure(fig, settings.figures_dir, "05_demography_migration_replacement")


def _plot_06_tech_tax_paradox(settings: AppSettings) -> tuple[Path, Path]:
    """06_tech_tax_paradox: Tax burden vs R&D/AI adoption + Ireland GDP/GNI distortion."""
    eurostat_path = settings.tables_dir / "eurostat_macro.csv"
    wb_path = settings.tables_dir / "worldbank_indicators.csv"

    es_df = pd.read_csv(eurostat_path, encoding="utf-8")
    wb_df = pd.read_csv(wb_path, encoding="utf-8")

    fig, (ax_rd, ax_paradox) = plt.subplots(1, 2, figsize=(14.0, 6.4))

    # Panel A: Tax burden (% GDP, gov_10a_taxag) vs R&D (% GDP, rd_e_gerdtot) + AI adoption
    if es_df.empty:
        _draw_empty_notice(ax_rd, "Нет данных в eurostat_macro.csv")
    else:
        es_clean = es_df.copy()
        es_clean["year"] = _parse_year_series(es_clean["time"])
        es_clean["value"] = pd.to_numeric(es_clean["value"], errors="coerce")
        es_clean = es_clean.dropna(subset=["year", "value"]).sort_values(["geo", "year"])

        def _latest_map(dataset: str, indicator: str) -> dict[str, tuple[int, float]]:
            sub = es_clean[
                (es_clean["dataset"] == dataset) & (es_clean["indicator"] == indicator)
            ]
            out: dict[str, tuple[int, float]] = {}
            for geo, grp in sub.groupby("geo"):
                last = grp.iloc[-1]
                out[str(geo)] = (int(last["year"]), float(last["value"]))
            return out

        tax_map = _latest_map("gov_10a_taxag", "TAX_PC_GDP")
        rd_map = _latest_map("rd_e_gerdtot", "GERD_PC_GDP")
        ai_map = _latest_map("isoc_eb_ai", "E_AI_TANY_PC_ENT")

        wb_rd_map: dict[str, tuple[int, float]] = {}
        if not wb_df.empty:
            wb_rd = wb_df[wb_df["indicator"] == "GB.XPD.RSDV.GD.ZS"].copy()
            wb_rd["year"] = pd.to_numeric(wb_rd["year"], errors="coerce")
            wb_rd["value"] = pd.to_numeric(wb_rd["value"], errors="coerce")
            wb_rd = wb_rd.dropna(subset=["year", "value"]).sort_values(["geo", "year"])
            for geo, grp in wb_rd.groupby("geo"):
                last = grp.iloc[-1]
                wb_rd_map[str(geo)] = (int(last["year"]), float(last["value"]))

        plot_geos = [
            g for g in (*TARGET_COUNTRIES, EU_AGGREGATE) if g in tax_map and g in rd_map
        ]
        if not plot_geos:
            _draw_empty_notice(ax_rd, "Нет парных данных Налоги/НИОКР в eurostat_macro.csv")
        else:
            ax_rd.axhline(
                3.0,
                color="#DC2626",
                linestyle="--",
                linewidth=1.1,
                label="Цель ЕС-2030 по НИОКР (3,0% ВВП)",
                zorder=2,
            )
            for bench_code, bench_col, bench_ls in (
                ("USA", "#56B4E9", ":"),
                ("CHN", "#B45309", "-."),
                ("RUS", "#6B7280", ":"),
            ):
                if bench_code in wb_rd_map:
                    yr_b, val_b = wb_rd_map[bench_code]
                    ax_rd.axhline(
                        val_b,
                        color=bench_col,
                        linestyle=bench_ls,
                        linewidth=1.0,
                        alpha=0.75,
                        label=f"{country_label_ru(bench_code)}: НИОКР {val_b:.2f}% ({yr_b})",
                        zorder=1,
                    )

            pts_x: list[float] = []
            pts_y: list[float] = []
            rd_offsets: dict[str, tuple[int, int]] = {
                "AT": (-140, 12),
                "BE": (-140, -24),
                "EU27_2020": (-150, 16),
                "FR": (-135, -24),
                "EE": (-18, -26),
                "IE": (14, 0),
            }
            for code in plot_geos:
                _, tax_val = tax_map[code]
                rd_yr, rd_val = rd_map[code]
                ai_val = ai_map[code][1] if code in ai_map else 20.0
                pts_x.append(tax_val)
                pts_y.append(rd_val)
                color = COUNTRY_PALETTE.get(code, "#4B5563")
                marker = COUNTRY_MARKERS.get(code, "o")
                bubble_size = 70.0 + max(ai_val, 5.0) * 7.5
                ax_rd.scatter(
                    [tax_val],
                    [rd_val],
                    s=bubble_size,
                    c=color,
                    marker=marker,
                    edgecolors="#111827" if code == EU_AGGREGATE else "#FFFFFF",
                    linewidths=1.0,
                    alpha=0.88,
                    zorder=4,
                )
                ai_str = f" | ИИ {ai_val:.1f}%" if code in ai_map else ""
                dx, dy = rd_offsets.get(code, (10, 10))
                ax_rd.annotate(
                    f"{code} ({rd_val:.2f}%{ai_str})",
                    (tax_val, rd_val),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.0,
                    fontweight="bold",
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "#FFFFFF",
                        "alpha": 0.92,
                        "edgecolor": color,
                        "linewidth": 0.6,
                    },
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7, "alpha": 0.75},
                    zorder=6,
                )

            x_lo, x_hi = min(pts_x), max(pts_x)
            y_lo = min(pts_y + [0.8])
            y_hi = max(pts_y + [3.5])
            ax_rd.set_xlim(x_lo - 4.0, x_hi + 4.5)
            ax_rd.set_ylim(y_lo - 0.35, y_hi + 0.45)
            ax_rd.set_title("Налоговая нагрузка vs НИОКР (2025) и внедрение ИИ")
            ax_rd.set_xlabel("Налоговая нагрузка (gov_10a_taxag), % ВВП")
            ax_rd.set_ylabel("Расходы на НИОКР (GERD), % ВВП")
            ax_rd.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2,
                fontsize=7.6,
            )

    # Panel B: GDP vs GNI distortion (B1GQ / B5GQ) for IE and EU peers.
    if es_df.empty:
        _draw_empty_notice(ax_paradox, "Нет данных nasa_10_nf_tr (B1GQ / B5GQ)")
    else:
        nf_df = es_df[es_df["dataset"] == "nasa_10_nf_tr"].copy()
        nf_df["year"] = _parse_year_series(nf_df["time"])
        nf_df["value"] = pd.to_numeric(nf_df["value"], errors="coerce")
        nf_df = nf_df.dropna(subset=["year", "value"])

        gdp_df = nf_df[nf_df["indicator"] == "B1GQ"][["geo", "year", "value"]].rename(
            columns={"value": "gdp"}
        )
        gni_df = nf_df[nf_df["indicator"] == "B5GQ"][["geo", "year", "value"]].rename(
            columns={"value": "gni"}
        )
        ratio_df = pd.merge(gdp_df, gni_df, on=["geo", "year"], how="inner")
        ratio_df = ratio_df[ratio_df["gni"] != 0].copy()
        ratio_df["gdp_gni_ratio"] = ratio_df["gdp"] / ratio_df["gni"]
        ratio_df = ratio_df[ratio_df["geo"].isin((*TARGET_COUNTRIES, EU_AGGREGATE))].sort_values(
            ["geo", "year"]
        )

        if ratio_df.empty:
            _draw_empty_notice(ax_paradox, "Нет парных значений B1GQ и B5GQ")
        else:
            ax_paradox.axhline(
                1.0,
                color="#6B7280",
                linestyle="--",
                linewidth=1.0,
                label="Паритет ВВП = ВНД (1,00)",
                zorder=1,
            )
            for code in (*TARGET_COUNTRIES, EU_AGGREGATE):
                sub = ratio_df[ratio_df["geo"] == code]
                if sub.empty:
                    continue
                is_ie = code == "IE"
                ax_paradox.plot(
                    sub["year"],
                    sub["gdp_gni_ratio"],
                    color=COUNTRY_PALETTE[code],
                    linestyle=COUNTRY_LINESTYLES.get(code, "-"),
                    marker=COUNTRY_MARKERS[code],
                    linewidth=2.5 if is_ie else 1.7,
                    markersize=6.0 if is_ie else 4.8,
                    label=country_label_ru(code),
                    zorder=4 if is_ie else 3,
                )

            ie_sub = ratio_df[ratio_df["geo"] == "IE"]
            if not ie_sub.empty:
                last_ie = ie_sub.iloc[-1]
                ie_ratio = float(last_ie["gdp_gni_ratio"])
                ie_yr = int(last_ie["year"])
                ax_paradox.annotate(
                    f"IE ({ie_yr}): {ie_ratio:.2f}x",
                    (ie_yr, ie_ratio),
                    xytext=(-48, 8),
                    textcoords="offset points",
                    fontsize=8.8,
                    fontweight="bold",
                    color=COUNTRY_PALETTE["IE"],
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#FFFFFF",
                        "edgecolor": COUNTRY_PALETTE["IE"],
                    },
                )

            ax_paradox.set_title("Искажение ВВП/ВНД: соотношение B1GQ / B5GQ")
            ax_paradox.set_xlabel("Год")
            ax_paradox.set_ylabel("Индекс ВВП / ВНД (B1GQ / B5GQ)")
            ax_paradox.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=3,
                fontsize=7.6,
            )

    fig.suptitle(
        "Технологически-налоговый парадокс: налоги, НИОКР, ИИ и искажение ВВП/ВНД",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.16, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: Eurostat (gov_10a_taxag, rd_e_gerdtot, isoc_eb_ai, nasa_10_nf_tr B1GQ/B5GQ) "
        "и World Bank (GB.XPD.RSDV.GD.ZS для USA/CHN/RUS).",
    )
    return _save_figure(fig, settings.figures_dir, "06_tech_tax_paradox")


def _add_sig_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, text: str) -> None:
    """Draw a publication-style significance bracket between two x positions."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.1, c="#222222")
    ax.text(
        (x1 + x2) * 0.5,
        y + h + 0.015,
        text,
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
    )


def _plot_07_nlp_validation(settings: AppSettings) -> tuple[Path, Path]:
    """07_nlp_validation: Convergent validity (axis_x vs llm_reg) & Axis Y Holm brackets."""
    profile_path = settings.tables_dir / "country_nlp_profile.csv"
    metrics_path = settings.outputs_dir / "validation_metrics.json"
    processed_dir = settings.project_root / "data" / "processed"
    emb_path = processed_dir / "embeddings.parquet"
    llm_path = processed_dir / "llm_annotations_raw.jsonl"
    ep_path = settings.data_raw_dir / "plenaryep_subset.jsonl"
    cellar_path = settings.data_raw_dir / "cellar_acts.jsonl"

    prof_df = pd.read_csv(profile_path, encoding="utf-8")
    metrics = ValidationMetricsReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    fig, (ax_val, ax_holm) = plt.subplots(1, 2, figsize=(13.2, 5.6))

    # Left panel: Document-level convergent validity if processed files exist, else country-level.
    doc_df = pd.DataFrame()
    axes_cache = processed_dir / "doc_axes.parquet"
    if emb_path.exists() and llm_path.exists() and ep_path.exists():
        try:
            import json

            from eu_interests.nlp.anchors import score_documents_on_axes

            if axes_cache.exists():
                axes_df = pd.read_parquet(axes_cache)
            else:
                emb_df = pd.read_parquet(emb_path)
                doc_embs = np.vstack(emb_df["embedding"].to_numpy())
                ax_x, ax_y = score_documents_on_axes(doc_embs, settings)
                axes_df = pd.DataFrame(
                    {"doc_id": emb_df["doc_id"], "axis_x": ax_x, "axis_y": ax_y}
                )
                axes_df.to_parquet(axes_cache, index=False)

            llm_rows = []
            for line in llm_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    llm_rows.append(
                        {
                            "doc_id": rec["doc_id"],
                            "llm_reg": float(rec["regulatory_vs_innovation_score"]),
                        }
                    )
            meta_rows = []
            for p in (ep_path, cellar_path):
                if p.exists():
                    for line in p.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            rec = json.loads(line)
                            meta_rows.append(
                                {"doc_id": rec["doc_id"], "country": rec["country"]}
                            )
            if not axes_df.empty and llm_rows and meta_rows:
                doc_df = (
                    axes_df[["doc_id", "axis_x"]]
                    .merge(pd.DataFrame(llm_rows), on="doc_id", how="inner")
                    .merge(pd.DataFrame(meta_rows), on="doc_id", how="inner")
                )
        except Exception:
            doc_df = pd.DataFrame()

    cv_x = metrics.convergent_validity.axis_x_vs_llm_reg
    if not doc_df.empty:
        for code in (*TARGET_COUNTRIES, EU_AGGREGATE):
            sub = doc_df[doc_df["country"] == code]
            if sub.empty:
                continue
            ax_val.scatter(
                sub["axis_x"],
                sub["llm_reg"],
                c=COUNTRY_PALETTE.get(code, "#4B5563"),
                marker=COUNTRY_MARKERS.get(code, "o"),
                s=24,
                alpha=0.62,
                edgecolors="#FFFFFF",
                linewidths=0.3,
                label=country_label_ru(code),
                zorder=3,
            )
        sns.regplot(
            data=doc_df,
            x="axis_x",
            y="llm_reg",
            scatter=False,
            ci=95,
            color="#111111",
            line_kws={"lw": 1.8, "ls": "--"},
            ax=ax_val,
        )
        ax_val.legend(title="Корпус", fontsize=7.8, title_fontsize=8.2, loc="lower right")
    elif not prof_df.empty:
        for _, row in prof_df.iterrows():
            c = str(row["country"])
            ax_val.scatter(
                [float(row["axis_x_mean"])],
                [float(row["llm_reg_mean"])],
                c=COUNTRY_PALETTE.get(c, "#4B5563"),
                marker=COUNTRY_MARKERS.get(c, "o"),
                s=95,
                label=country_label_ru(c),
                zorder=4,
            )
        ax_val.legend(title="Корпус", fontsize=7.8, title_fontsize=8.2, loc="lower right")
    else:
        _draw_empty_notice(ax_val, "Нет данных для валидации")

    ax_val.text(
        0.03,
        0.96,
        f"Spearman ρ = {cv_x.spearman_rho:.3f} (p = {cv_x.spearman_p:.2e})\n"
        f"Pearson r = {cv_x.pearson_r:.3f}, n = {cv_x.n}",
        transform=ax_val.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        zorder=6,
    )
    ax_val.set_title("Конвергентная валидация (ось X vs LLM, 95% ДИ)")
    ax_val.set_xlabel("Эмбеддинг-ось X (Рост / Регулирование)")
    ax_val.set_ylabel("LLM-оценка регуляторного дискурса (llm_reg)")

    # Right panel: Axis Y Kruskal-Wallis + Holm pairwise brackets for 5 target countries.
    ep_prof = prof_df[prof_df["country"].isin(TARGET_COUNTRIES)].copy()
    if ep_prof.empty:
        _draw_empty_notice(ax_holm, "Нет данных по 5 странам")
    else:
        ep_prof = ep_prof.sort_values("axis_y_mean").reset_index(drop=True)
        order = ep_prof["country"].tolist()
        x_idx = np.arange(len(order))
        for i, r in ep_prof.iterrows():
            c = str(r["country"])
            y = float(r["axis_y_mean"])
            y_lo = max(0.0, y - float(r["axis_y_ci_low"]))
            y_hi = max(0.0, float(r["axis_y_ci_high"]) - y)
            ax_holm.errorbar(
                i,
                y,
                yerr=[[y_lo], [y_hi]],
                fmt=COUNTRY_MARKERS.get(c, "o"),
                color=COUNTRY_PALETTE.get(c, "#4B5563"),
                markersize=8.5,
                elinewidth=1.6,
                capsize=4,
                zorder=4,
            )
        ax_holm.axhline(0.0, color="#777777", lw=0.8, ls="--", zorder=1)
        top_y = float(ep_prof["axis_y_ci_high"].max()) + 0.08
        sig_y = [
            p
            for p in metrics.pairwise_mann_whitney
            if p.axis == "axis_y" and p.significant_05
        ]
        pos_map = {c: idx for idx, c in enumerate(order)}
        offset_step = 0.0
        for pair in sig_y[:3]:
            if pair.group_a in pos_map and pair.group_b in pos_map:
                x1, x2 = sorted((pos_map[pair.group_a], pos_map[pair.group_b]))
                _add_sig_bracket(
                    ax_holm,
                    float(x1),
                    float(x2),
                    top_y + offset_step,
                    0.035,
                    f"Holm p = {pair.p_holm:.1e} (*)",
                )
                offset_step += 0.13
        kw_y = metrics.kruskal_wallis.axis_y_by_country
        ax_holm.set_xticks(x_idx)
        ax_holm.set_xticklabels([country_label_ru(c) for c in order], fontsize=8.3, rotation=12)
        ax_holm.set_ylabel("Ось Y: Суверенитет (−) ←→ Федерализм (+)")
        ax_holm.set_title(
            f"Попарные различия по оси Y (KW H = {kw_y.h_stat:.2f}, p = {kw_y.p_value:.1e})"
        )
        y_top_lim = top_y + max(0.18, offset_step + 0.08)
        ax_holm.set_ylim(float(ep_prof["axis_y_ci_low"].min()) - 0.12, y_top_lim)

    fig.suptitle(
        "Валидация NLP-шкал и статистическая значимость межстрановых различий",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: эмбеддинги Harrier-0.6B и LLM-разметка (OpenRouter); "
        "поправка Холма–Бонферрони для попарных тестов Манна–Уитни.",
    )
    return _save_figure(fig, settings.figures_dir, "07_nlp_validation")


def _plot_08_council_clustermap(settings: AppSettings) -> tuple[Path, Path]:
    """08_council_clustermap: 27x27 EU Council Ward hierarchical clustermap in cividis."""
    alliances_path = settings.tables_dir / "council_alliances.csv"
    df = pd.read_csv(alliances_path, encoding="utf-8")

    if df.empty:
        fig, ax = plt.subplots(figsize=(8.6, 8.2))
        _draw_empty_notice(ax, "Нет данных в council_alliances.csv")
        return _save_figure(fig, settings.figures_dir, "08_council_clustermap")

    mat = df.pivot(index="country_a", columns="country_b", values="agreement_rate")
    all_codes = sorted(set(mat.index) | set(mat.columns))
    mat = mat.reindex(index=all_codes, columns=all_codes)
    mat = mat.combine_first(mat.T)
    np.fill_diagonal(mat.values, 1.0)
    mat = mat.fillna(float(mat.stack().median()) if not mat.stack().empty else 0.8)

    if len(mat) < 3:
        fig, ax = plt.subplots(figsize=(8.6, 8.2))
        _draw_empty_notice(ax, "Недостаточно стран для кластеризации (N < 3)")
        return _save_figure(fig, settings.figures_dir, "08_council_clustermap")

    row_colors = pd.Series(
        [COUNTRY_PALETTE[c] if c in TARGET_COUNTRIES else "#D9D9D9" for c in mat.index],
        index=mat.index,
        name="",
    )
    off_diag = mat.values[~np.eye(len(mat), dtype=bool)]
    q05 = float(np.quantile(off_diag, 0.05)) if off_diag.size else 0.85
    g = sns.clustermap(
        mat,
        method="ward",
        metric="euclidean",
        cmap="cividis",
        vmin=max(0.82, min(0.90, q05)),
        vmax=0.99,
        row_colors=row_colors,
        col_colors=row_colors,
        figsize=(9.6, 8.8),
        dendrogram_ratio=(0.13, 0.13),
        cbar_pos=(0.015, 0.78, 0.022, 0.14),
        linewidths=0.35,
        linecolor="#FFFFFF",
        cbar_kws={"label": ""},
    )
    g.ax_cbar.set_title("Согласие", fontsize=8.0, pad=6)
    g.ax_cbar.tick_params(labelsize=7.5)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=90, fontsize=8.2)
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=8.2)
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    g.fig.suptitle(
        "Коалиционные блоки в Совете ЕС (27×27, кластеризация Ward, палитра cividis)",
        y=0.985,
        fontsize=12.0,
        fontweight="bold",
    )
    g.fig.subplots_adjust(bottom=0.11, top=0.93)
    add_source_footer(
        g.fig,
        "Источник: EuropeScope Open API (матрица согласия 27×27); "
        "цветная полоса отмечает 5 фокусных стран (FR, IE, BE, AT, EE).",
    )
    return _save_figure(g.fig, settings.figures_dir, "08_council_clustermap")


def _plot_09_country_parallel_profile(settings: AppSettings) -> tuple[Path, Path]:
    """09_country_parallel_profile: 5-panel Small Multiples profile across 5 target countries."""
    prof_path = settings.tables_dir / "country_nlp_profile.csv"
    es_path = settings.tables_dir / "eurostat_macro.csv"
    wb_path = settings.tables_dir / "worldbank_indicators.csv"
    budget_path = settings.tables_dir / "eu_budget_balance.csv"

    prof_df = pd.read_csv(prof_path, encoding="utf-8")
    es_df = pd.read_csv(es_path, encoding="utf-8") if es_path.exists() else pd.DataFrame()
    wb_df = pd.read_csv(wb_path, encoding="utf-8") if wb_path.exists() else pd.DataFrame()
    bud_df = pd.read_csv(budget_path, encoding="utf-8") if budget_path.exists() else pd.DataFrame()

    sub = prof_df[prof_df["country"].isin(TARGET_COUNTRIES)].copy()
    if sub.empty or len(sub) < 2:
        fig, ax = plt.subplots(figsize=(11.5, 4.2))
        _draw_empty_notice(ax, "Недостаточно данных в country_nlp_profile.csv")
        return _save_figure(fig, settings.figures_dir, "09_country_parallel_profile")

    if not es_df.empty:
        es_rd = es_df[
            (es_df["dataset"] == "rd_e_gerdtot") & (es_df["indicator"] == "GERD_PC_GDP")
        ].copy()
        es_rd["year"] = _parse_year_series(es_rd["time"])
        es_rd["value"] = pd.to_numeric(es_rd["value"], errors="coerce")
        es_rd = es_rd.dropna(subset=["year", "value"]).sort_values(["geo", "year"])
    else:
        es_rd = pd.DataFrame()

    rd_years: list[int] = []
    rows = []
    for code in TARGET_COUNTRIES:
        p_row = sub[sub["country"] == code]
        if p_row.empty:
            continue
        r0 = p_row.iloc[0]
        rd_val = 0.0
        if not es_rd.empty:
            es_sub = es_rd[es_rd["geo"] == code]
            if not es_sub.empty:
                rd_val = float(es_sub.iloc[-1]["value"])
                rd_years.append(int(es_sub.iloc[-1]["year"]))
        if rd_val == 0.0 and not wb_df.empty:
            wb_sub = wb_df[
                (wb_df["geo"] == code) & (wb_df["indicator"] == "GB.XPD.RSDV.GD.ZS")
            ].sort_values("year")
            if not wb_sub.empty:
                rd_val = float(wb_sub.iloc[-1]["value"])
                rd_years.append(int(wb_sub.iloc[-1]["year"]))

        bud_val = 0.0
        if not bud_df.empty:
            b_sub = bud_df[bud_df["geo"] == code]["gni_share_pct"].dropna()
            if not b_sub.empty:
                bud_val = float(b_sub.mean())

        ax_x_val = (
            float(r0["axis_x_ep_mean"])
            if "axis_x_ep_mean" in r0.index and pd.notna(r0["axis_x_ep_mean"])
            else float(r0["axis_x_mean"])
        )
        ax_y_val = (
            float(r0["axis_y_ep_mean"])
            if "axis_y_ep_mean" in r0.index and pd.notna(r0["axis_y_ep_mean"])
            else float(r0["axis_y_mean"])
        )
        rows.append(
            {
                "country": code,
                "axis_x": ax_x_val,
                "axis_y": ax_y_val,
                "llm_reg": float(r0["llm_reg_mean"]),
                "rd_gdp": rd_val,
                "budget_gni": bud_val,
            }
        )
    mat = pd.DataFrame(rows)
    rd_yr_label = max(rd_years) if rd_years else 2025
    metrics = [
        ("axis_x", "Ось X (ЕП): Регул. (+)\nvs Рост (−)", "{:+.2f}"),
        ("axis_y", "Ось Y (ЕП): Федер. (+)\nvs Суверен. (−)", "{:+.2f}"),
        ("llm_reg", "LLM-индекс\nрегуляторности", "{:+.2f}"),
        ("rd_gdp", f"Расходы на НИОКР\n(% ВВП, {rd_yr_label})", "{:.2f}%"),
        ("budget_gni", "Сальдо бюджета ЕС\n(% ВНД, ср.)", "{:+.2f}%"),
    ]
    countries = mat["country"].tolist()
    y_pos = np.arange(len(countries))
    colors = [COUNTRY_PALETTE[c] for c in countries]

    fig, axes = plt.subplots(1, 5, figsize=(13.6, 4.4), sharey=True)
    for ax, (col, title, fmt) in zip(axes, metrics, strict=True):
        vals = mat[col].to_numpy(dtype=float)
        ax.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.9, zorder=1)
        ax.hlines(y_pos, 0.0, vals, color=colors, linewidth=2.6, alpha=0.85, zorder=2)
        ax.scatter(
            vals,
            y_pos,
            color=colors,
            s=70,
            edgecolors="#FFFFFF",
            linewidths=0.8,
            zorder=4,
        )
        v_min = min(0.0, float(vals.min()))
        v_max = max(0.0, float(vals.max()))
        span = max(0.2, v_max - v_min)
        ax.set_xlim(v_min - 0.55 * span, v_max + 0.45 * span)
        for yi, val in zip(y_pos, vals, strict=True):
            ha = "left" if val >= 0 else "right"
            offset = 0.05 * span if val >= 0 else -0.05 * span
            ax.text(
                val + offset,
                yi,
                fmt.format(val),
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color="#1F2937",
            )
        ax.set_title(title, fontsize=9.2, pad=8)
        ax.grid(axis="x", linestyle=":", alpha=0.55)
        ax.tick_params(axis="x", labelsize=8.0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(
        [country_label_ru(c) for c in countries],
        fontsize=9.0,
        fontweight="bold",
    )
    axes[0].invert_yaxis()

    fig.suptitle(
        "Многомерный профиль 5 стран ЕС (Small Multiples по ключевым показателям)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.90))
    add_source_footer(
        fig,
        "Источник: NLP-профили (PlenaryEP v2 / LLM), World Bank (НИОКР % ВВП), "
        "Еврокомиссия (операционное сальдо бюджета ЕС % ВНД).",
    )
    return _save_figure(fig, settings.figures_dir, "09_country_parallel_profile")


def _plot_10_llm_stances_migration_tech(settings: AppSettings) -> tuple[Path, Path]:
    """10_llm_stances_migration_tech: 2-panel LLM stance distributions by country."""
    stances_path = settings.tables_dir / "llm_stances_by_country.csv"
    df = pd.read_csv(stances_path, encoding="utf-8")

    fig, (ax_mig, ax_tech) = plt.subplots(1, 2, figsize=(14.4, 6.2))
    groups = [c for c in (*TARGET_COUNTRIES, EU_AGGREGATE)]

    mig_order = [
        ("restrictive_identity", "Ограничительная / идентичность", "#D55E00"),
        ("security_border_control", "Безопасность и контроль границ", "#E69F00"),
        ("economic_integration", "Экономическая интеграция", "#009E73"),
        ("humanitarian_open", "Гуманитарная открытость", "#0072B2"),
    ]
    tech_order = [
        ("warns_us_dependency", "Предупреждает о зависимости от США", "#D55E00"),
        ("promotes_eu_autonomy", "Продвигает автономию ЕС", "#0072B2"),
        ("favorable_to_us_capital", "Открытость к капиталу США", "#009E73"),
    ]

    def _draw_stacked(
        ax: plt.Axes,
        field_name: str,
        stance_specs: list[tuple[str, str, str]],
        title: str,
    ) -> None:
        sub = df[(df["field"] == field_name) & (df["stance"] != "not_applicable")].copy()
        if sub.empty:
            _draw_empty_notice(ax, f"Нет применимых данных для {field_name}")
            return
        present_groups = [g for g in groups if g in set(sub["country"])]
        y_pos = np.arange(len(present_groups))
        left = np.zeros(len(present_groups), dtype=float)
        for stance_key, stance_ru, color in stance_specs:
            vals = []
            for g in present_groups:
                match = sub[(sub["country"] == g) & (sub["stance"] == stance_key)]
                val = float(match["share_applicable_pct"].iloc[0]) if not match.empty else 0.0
                vals.append(val)
            arr = np.asarray(vals, dtype=float)
            ax.barh(
                y_pos,
                arr,
                left=left,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.8,
                height=0.58,
                label=stance_ru,
                zorder=3,
            )
            for yi, v, l0 in zip(y_pos, arr, left, strict=True):
                if v >= 9.0:
                    ax.text(
                        l0 + v / 2.0,
                        yi,
                        f"{v:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=8.0,
                        fontweight="bold",
                        color="#FFFFFF",
                        zorder=5,
                    )
            left = left + arr

        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            [country_label_ru(g) for g in present_groups],
            fontsize=8.8,
            fontweight="bold",
        )
        ax.invert_yaxis()
        ax.set_xlim(0.0, 102.0)
        ax.set_xlabel("Доля среди применимых документов, %")
        ax.set_title(title, fontsize=10.8, pad=10)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            fontsize=7.7,
        )

    if df.empty:
        _draw_empty_notice(ax_mig, "Нет данных в llm_stances_by_country.csv")
        _draw_empty_notice(ax_tech, "Нет данных в llm_stances_by_country.csv")
    else:
        _draw_stacked(
            ax_mig,
            "migration_identity_stance",
            mig_order,
            "Позиция по миграции и идентичности (LLM)",
        )
        _draw_stacked(
            ax_tech,
            "us_tech_dependency_frame",
            tech_order,
            "Фрейм зависимости от бигтеха США (LLM)",
        )

    fig.suptitle(
        "Распределение LLM-позиций по миграции и технологической зависимости от США",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.16, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: LLM-аннотации (llm_stances_by_country.csv; "
        "исключены документы с меткой not_applicable).",
    )
    return _save_figure(fig, settings.figures_dir, "10_llm_stances_migration_tech")


def render_all_figures(settings: AppSettings) -> str:
    """Render figures 01..10 in 300 DPI PNG + SVG using Political Analysis / Okabe-Ito styling."""
    apply_academic_theme()

    specs: list[tuple[str, list[Path], Any]] = [
        (
            "01_discursive_axes_scatter",
            [
                settings.tables_dir / "country_nlp_profile.csv",
                settings.outputs_dir / "summary_report.json",
                settings.outputs_dir / "validation_metrics.json",
            ],
            _plot_01_discursive_axes_scatter,
        ),
        (
            "02_umap_clusters",
            [settings.tables_dir / "umap_clusters.csv"],
            _plot_02_umap_clusters,
        ),
        (
            "03_council_coalitions_network",
            [
                settings.tables_dir / "council_alliances.csv",
                settings.tables_dir / "council_country_stats.csv",
            ],
            _plot_03_council_coalitions_network,
        ),
        (
            "04_eu_budget_net_balances",
            [settings.tables_dir / "eu_budget_balance.csv"],
            _plot_04_eu_budget_net_balances,
        ),
        (
            "05_demography_migration_replacement",
            [settings.tables_dir / "eurostat_macro.csv"],
            _plot_05_demography_migration_replacement,
        ),
        (
            "06_tech_tax_paradox",
            [
                settings.tables_dir / "eurostat_macro.csv",
                settings.tables_dir / "worldbank_indicators.csv",
            ],
            _plot_06_tech_tax_paradox,
        ),
        (
            "07_nlp_validation",
            [
                settings.tables_dir / "country_nlp_profile.csv",
                settings.outputs_dir / "validation_metrics.json",
            ],
            _plot_07_nlp_validation,
        ),
        (
            "08_council_clustermap",
            [settings.tables_dir / "council_alliances.csv"],
            _plot_08_council_clustermap,
        ),
        (
            "09_country_parallel_profile",
            [settings.tables_dir / "country_nlp_profile.csv"],
            _plot_09_country_parallel_profile,
        ),
        (
            "10_llm_stances_migration_tech",
            [settings.tables_dir / "llm_stances_by_country.csv"],
            _plot_10_llm_stances_migration_tech,
        ),
    ]

    rendered = 0
    skipped: list[str] = []
    for name, required_paths, plot_fn in specs:
        missing = [p.name for p in required_paths if not p.exists()]
        if missing:
            skipped.append(f"{name} (missing: {', '.join(missing)})")
            continue
        plot_fn(settings)
        rendered += 1

    total_figs = len(specs)
    if skipped:
        return (
            f"Rendered {rendered}/{total_figs} figure pairs in {settings.figures_dir} "
            f"(skipped: {'; '.join(skipped)})"
        )
    return (
        f"Rendered {rendered}/{total_figs} figure pairs "
        f"({rendered * 2} files PNG+SVG) in {settings.figures_dir}"
    )


def _format_macro_summary(settings: AppSettings) -> list[str]:
    """Build Russian Markdown table summarizing latest Eurostat, WB, and EC budget metrics."""
    lines: list[str] = ["## 3. Сводка макроэкономических и бюджетных показателей", ""]
    es_path = settings.tables_dir / "eurostat_macro.csv"
    wb_path = settings.tables_dir / "worldbank_indicators.csv"
    budget_path = settings.tables_dir / "eu_budget_balance.csv"

    es_df = pd.read_csv(es_path, encoding="utf-8") if es_path.exists() else pd.DataFrame()
    wb_df = pd.read_csv(wb_path, encoding="utf-8") if wb_path.exists() else pd.DataFrame()
    bg_df = pd.read_csv(budget_path, encoding="utf-8") if budget_path.exists() else pd.DataFrame()

    if es_df.empty and wb_df.empty and bg_df.empty:
        lines.append("_Таблицы макропоказателей и бюджета ЕС пока не сформированы._")
        lines.append("")
        return lines

    if not es_df.empty:
        es_df = es_df.copy()
        es_df["year"] = _parse_year_series(es_df["time"])
        es_df["value"] = pd.to_numeric(es_df["value"], errors="coerce")
        es_df = es_df.dropna(subset=["year", "value"]).sort_values(["geo", "year"])

    if not wb_df.empty:
        wb_df = wb_df.copy()
        wb_df["year"] = pd.to_numeric(wb_df["year"], errors="coerce")
        wb_df["value"] = pd.to_numeric(wb_df["value"], errors="coerce")
        wb_df = wb_df.dropna(subset=["year", "value"]).sort_values(["geo", "year"])

    if not bg_df.empty:
        bg_df = bg_df.copy()
        bg_df["year"] = pd.to_numeric(bg_df["year"], errors="coerce")
        bg_df["operating_balance_meur"] = pd.to_numeric(
            bg_df["operating_balance_meur"], errors="coerce"
        )
        bg_df["gni_share_pct"] = pd.to_numeric(bg_df["gni_share_pct"], errors="coerce")
        bg_df = bg_df.dropna(subset=["year"]).sort_values(["geo", "year"])

    def _latest_es(geo: str, dataset: str, indicator: str) -> str:
        if es_df.empty:
            return "—"
        sub = es_df[
            (es_df["geo"] == geo)
            & (es_df["dataset"] == dataset)
            & (es_df["indicator"] == indicator)
        ]
        if sub.empty:
            return "—"
        row = sub.iloc[-1]
        return f"{float(row['value']):.2f} ({int(row['year'])})"

    def _latest_wb(geo: str, indicator: str) -> str:
        if wb_df.empty:
            return "—"
        sub = wb_df[(wb_df["geo"] == geo) & (wb_df["indicator"] == indicator)]
        if sub.empty:
            return "—"
        row = sub.iloc[-1]
        return f"{float(row['value']):.2f} ({int(row['year'])})"

    def _latest_foreign_born(geo: str) -> str:
        if es_df.empty:
            return "—"
        sub = es_df[(es_df["geo"] == geo) & (es_df["dataset"] == "migr_pop3ctb")]
        p_for = sub[sub["indicator"] == "FOR"][["year", "value"]].rename(columns={"value": "f"})
        p_tot = sub[sub["indicator"] == "TOTAL"][["year", "value"]].rename(columns={"value": "t"})
        merged = pd.merge(p_for, p_tot, on="year", how="inner")
        merged = merged[merged["t"] > 0].sort_values("year")
        if merged.empty:
            return "—"
        row = merged.iloc[-1]
        pct = (float(row["f"]) / float(row["t"])) * 100.0
        return f"{pct:.1f}% ({int(row['year'])})"

    def _latest_gdp_gni(geo: str) -> str:
        if es_df.empty:
            return "—"
        sub = es_df[(es_df["geo"] == geo) & (es_df["dataset"] == "nasa_10_nf_tr")]
        gdp = sub[sub["indicator"] == "B1GQ"][["year", "value"]].rename(columns={"value": "gdp"})
        gni = sub[sub["indicator"] == "B5GQ"][["year", "value"]].rename(columns={"value": "gni"})
        merged = pd.merge(gdp, gni, on="year", how="inner")
        merged = merged[merged["gni"] != 0].sort_values("year")
        if merged.empty:
            return "—"
        row = merged.iloc[-1]
        ratio = float(row["gdp"]) / float(row["gni"])
        return f"{ratio:.3f} ({int(row['year'])})"

    def _budget_summary(geo: str) -> str:
        if bg_df.empty:
            return "—"
        sub = bg_df[bg_df["geo"] == geo].dropna(subset=["operating_balance_meur"])
        if sub.empty:
            return "—"
        last = sub.iloc[-1]
        mean_val = float(sub["operating_balance_meur"].mean())
        gni_part = ""
        if pd.notna(last["gni_share_pct"]):
            gni_part = f", {float(last['gni_share_pct']):+.2f}% ВНД"
        return (
            f"{float(last['operating_balance_meur']):+,.1f} млн EUR "
            f"({int(last['year'])}{gni_part}; ср. {mean_val:+,.1f})"
        ).replace(",", " ")

    lines.extend(
        [
            "| Код | Страна / Регион | НИОКР WB (% ВВП) | НИОКР Eurostat (% ВВП) | "
            "Налоги (% ВВП) | ИИ в компаниях (%) | СКР (Eurostat / WB) | "
            "Рожд. за рубежом | ВВП/ВНД (B1GQ/B5GQ) | Сальдо бюджета ЕС |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for geo in ALL_BENCHMARK_GEOS:
        rd_wb = _latest_wb(geo, "GB.XPD.RSDV.GD.ZS")
        rd_es = _latest_es(geo, "rd_e_gerdtot", "GERD_PC_GDP")
        tax = _latest_es(geo, "gov_10a_taxag", "TAX_PC_GDP")
        ai = _latest_es(geo, "isoc_eb_ai", "E_AI_TANY_PC_ENT")
        tfr_es = _latest_es(geo, "demo_find", "TOTFERRT")
        tfr_wb = _latest_wb(geo, "SP.DYN.TFRT.IN")
        if geo == EU_AGGREGATE and tfr_wb != "—":
            tfr = tfr_wb
        else:
            tfr = tfr_es if tfr_es != "—" else tfr_wb
        fb = _latest_foreign_born(geo)
        ratio = _latest_gdp_gni(geo)
        bud = _budget_summary(geo)
        lines.append(
            f"| `{geo}` | {country_label_ru(geo)} | {rd_wb} | {rd_es} | "
            f"{tax} | {ai} | {tfr} | {fb} | {ratio} | {bud} |"
        )
    lines.append("")
    return lines


def _format_council_summary(settings: AppSettings) -> list[str]:
    """Build Russian Markdown summary of Council QMV weights, coalitions, and EP10 cohesion."""
    lines: list[str] = ["## 4. Голосования в Совете ЕС, веса QMV и сплочённость ЕП-10", ""]
    stats_path = settings.tables_dir / "council_country_stats.csv"
    alliances_path = settings.tables_dir / "council_alliances.csv"
    ep10_path = settings.tables_dir / "ep10_cohesion.csv"

    if stats_path.exists():
        stats_df = pd.read_csv(stats_path, encoding="utf-8")
        if not stats_df.empty:
            total_qmv = float(stats_df["qmv_pop_share_pct"].sum())
            lines.append(
                f"- Охвачено государств Совета ЕС: **{len(stats_df)}**, "
                f"сумма долей населения QMV: **{total_qmv:.2f}%**."
            )
            lines.append("")
            lines.extend(
                [
                    "| Код | Страна | Всего голосований | С большинством, % | "
                    "Против, % | Воздержались, % | Доля населения QMV, % |",
                    "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            sub_stats = stats_df[stats_df["geo"].isin(TARGET_COUNTRIES)].copy()
            for _, row in sub_stats.iterrows():
                geo = str(row["geo"])
                lines.append(
                    f"| `{geo}` | {country_label_ru(geo)} | {int(row['total_votes'])} | "
                    f"{float(row['with_majority_pct']):.2f}% | {float(row['against_pct']):.2f}% | "
                    f"{float(row['abstain_pct']):.2f}% | {float(row['qmv_pop_share_pct']):.2f}% |"
                )
            lines.append("")
    else:
        lines.append("_Таблица `council_country_stats.csv` отсутствует._")
        lines.append("")

    if alliances_path.exists():
        all_df = pd.read_csv(alliances_path, encoding="utf-8")
        target_pairs = all_df[
            all_df["country_a"].isin(TARGET_COUNTRIES)
            & all_df["country_b"].isin(TARGET_COUNTRIES)
            & (all_df["country_a"] < all_df["country_b"])
        ].sort_values("agreement_rate", ascending=False)
        if not target_pairs.empty:
            lines.append("### Матрица коалиций между целевыми странами в Совете ЕС")
            lines.append("")
            lines.extend(
                [
                    "| Пара стран | Совпадение голосований | Общих актов |",
                    "| :---: | :---: | :---: |",
                ]
            )
            for _, row in target_pairs.iterrows():
                lines.append(
                    f"| `{row['country_a']}` – `{row['country_b']}` | "
                    f"{float(row['agreement_rate']):.3f} | {int(row['shared_votes'])} |"
                )
            lines.append("")

    if ep10_path.exists():
        ep_df = pd.read_csv(ep10_path, encoding="utf-8")
        sub_ep = ep_df[ep_df["geo"].isin(TARGET_COUNTRIES)]
        if not sub_ep.empty:
            lines.append(
                "### Сплочённость национальных делегаций в ЕП 10-го созыва (Agreement Index)"
            )
            lines.append("")
            lines.extend(
                [
                    "| Код | Депутатов (MEP) | Проанализировано голосований | "
                    "Средний Agreement Index |",
                    "| :---: | :---: | :---: | :---: |",
                ]
            )
            for _, row in sub_ep.iterrows():
                lines.append(
                    f"| `{row['geo']}` | {int(row['mep_count'])} | {int(row['votes_analyzed'])} | "
                    f"{float(row['mean_agreement_index']):.3f} |"
                )
            lines.append("")

    return lines


def build_perplexity_brief(settings: AppSettings) -> str:
    """Synthesize outputs/PERPLEXITY_BRIEF.md in Russian from pipeline reports and tables."""
    brief_path = settings.outputs_dir / "PERPLEXITY_BRIEF.md"
    summary_path = settings.outputs_dir / "summary_report.json"
    metrics_path = settings.outputs_dir / "validation_metrics.json"

    missing = [p.name for p in (summary_path, metrics_path) if not p.exists()]
    if missing:
        return (
            f"Skipped brief generation (missing inputs: {', '.join(missing)}; "
            f"target={brief_path})"
        )

    summary = SummaryReport.model_validate_json(summary_path.read_text(encoding="utf-8"))
    metrics = ValidationMetricsReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    sources_str = ", ".join(f"`{k}`: {v}" for k, v in summary.corpus_counts.by_source.items())
    lines: list[str] = [
        "# Аналитический брифинг: национальные интересы стран ЕС (`eu-national-interests-nlp`)",
        "",
        f"- **Дата генерации (UTC)**: `{summary.generated_at_utc}`",
        (
            f"- **Корпус документов**: всего **{summary.corpus_counts.total}** "
            f"(эмбеддинги: **{metrics.n_embedded}**, LLM: **{metrics.n_classified}**, "
            f"ошибок LLM: **{metrics.n_failed_classification}**)"
        ),
        f"- **Источники корпуса**: {sources_str}",
        (
            f"- **Модели**: эмбеддер `{metrics.embedding_model}`, "
            f"LLM `{metrics.llm_model}`, `random_seed={metrics.random_seed}`"
        ),
        "",
        "## 1. Итоги проверки гипотез H1 и H2 и конвергентная валидация",
        "",
        (
            f"- **H1 (Регуляторная сверхдержава vs. Инновационный рост)** — "
            f"статус: **`{summary.hypotheses.H1.status}`**. {summary.hypotheses.H1.summary}"
        ),
        (
            f"- **H2 (Дискурсивный раскол по миграции и суверенитету)** — "
            f"статус: **`{summary.hypotheses.H2.status}`**. {summary.hypotheses.H2.summary}"
        ),
        "",
        "### Конвергентная валидность (эмбеддинг-якоря vs. LLM) и непараметрические тесты",
        "",
    ]

    cv_x = metrics.convergent_validity.axis_x_vs_llm_reg
    cv_y = metrics.convergent_validity.axis_y_vs_llm_fed
    kw_x = metrics.kruskal_wallis.axis_x_by_country
    kw_y = metrics.kruskal_wallis.axis_y_by_country
    lines.extend(
        [
            (
                f"- **Ось X (полный корпус, Регулирование vs. Рост)**: Спирмен "
                f"$\\rho = {cv_x.spearman_rho:.4f}$ "
                f"($p = {cv_x.spearman_p:.3e}$), Пирсон $r = {cv_x.pearson_r:.4f}$ "
                f"($p = {cv_x.pearson_p:.3e}$), $n = {cv_x.n}$."
            ),
            (
                f"- **Ось Y (полный корпус, Федерализм vs. Суверенитет)**: Спирмен "
                f"$\\rho = {cv_y.spearman_rho:.4f}$ ($p = {cv_y.spearman_p:.3e}$), "
                f"Пирсон $r = {cv_y.pearson_r:.4f}$ ($p = {cv_y.pearson_p:.3e}$), "
                f"$n = {cv_y.n}$."
            ),
        ]
    )
    if metrics.convergent_validity_ep is not None:
        ep_cv_x = metrics.convergent_validity_ep.axis_x_vs_llm_reg
        ep_cv_y = metrics.convergent_validity_ep.axis_y_vs_llm_fed
        lines.extend(
            [
                (
                    f"- **Ось X (только речи ЕП)**: Спирмен $\\rho = {ep_cv_x.spearman_rho:.4f}$ "
                    f"($p = {ep_cv_x.spearman_p:.3e}$), Пирсон $r = {ep_cv_x.pearson_r:.4f}$ "
                    f"($p = {ep_cv_x.pearson_p:.3e}$), $n = {ep_cv_x.n}$."
                ),
                (
                    f"- **Ось Y (только речи ЕП)**: Спирмен $\\rho = {ep_cv_y.spearman_rho:.4f}$ "
                    f"($p = {ep_cv_y.spearman_p:.3e}$), Пирсон $r = {ep_cv_y.pearson_r:.4f}$ "
                    f"($p = {ep_cv_y.pearson_p:.3e}$), $n = {ep_cv_y.n}$."
                ),
            ]
        )
    lines.extend(
        [
            (
                f"- **Краскел–Уоллис по 5 странам ЕП**: Ось X $H = {kw_x.h_stat:.3f}$ "
                f"($p = {kw_x.p_value:.3e}$); Ось Y $H = {kw_y.h_stat:.3f}$ "
                f"($p = {kw_y.p_value:.3e}$)."
            ),
            (
                f"- **Кластеризация UMAP + HDBSCAN (500 речей ЕП)**: кластеров "
                f"**{metrics.clustering.n_clusters}**, шум **{metrics.clustering.n_noise}** "
                f"(**{metrics.clustering.noise_pct:.2f}%**)."
            ),
            "",
        ]
    )

    if isinstance(metrics.clustering.cluster_labels, dict) and metrics.clustering.cluster_labels:
        lines.append(
            "- **Метки кластеров (c-TF-IDF)**: "
            + "; ".join(f"`K{k}`: {v}" for k, v in metrics.clustering.cluster_labels.items())
        )
        lines.append("")

    sig_pairs = [p for p in metrics.pairwise_mann_whitney if p.significant_05]
    if sig_pairs:
        lines.append(
            "### Статистически значимые попарные различия "
            "(Манн–Уитни U, поправка Холма–Бонферрони, p_holm < 0.05)"
        )
        lines.append("")
        lines.extend(
            [
                "| Ось | Группа A | Группа B | U-статистика | p (raw) | p (Holm) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for item in sig_pairs:
            lines.append(
                f"| `{item.axis}` | `{item.group_a}` | `{item.group_b}` | "
                f"{item.u_stat:.1f} | {item.p_raw:.3e} | {item.p_holm:.3e} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. Профили стран и корпуса CELLAR (с 95% бутстрап-ДИ)",
            "",
            "| Страна / Корпус | Источник | n | Ось X (среднее) | 95% ДИ Оси X | "
            "Ось Y (среднее) | 95% ДИ Оси Y | LLM Рег. | LLM Фед. |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    profile_path = settings.tables_dir / "country_nlp_profile.csv"
    if profile_path.exists():
        prof_df = pd.read_csv(profile_path, encoding="utf-8")
        for _, row in prof_df.iterrows():
            c_code = str(row["country"])
            x_ci = f"[{float(row['axis_x_ci_low']):+.3f}; {float(row['axis_x_ci_high']):+.3f}]"
            y_ci = f"[{float(row['axis_y_ci_low']):+.3f}; {float(row['axis_y_ci_high']):+.3f}]"
            lines.append(
                f"| `{c_code}` ({country_label_ru(c_code)}) | `{row['source']}` | "
                f"{int(row['n_docs'])} | {float(row['axis_x_mean']):+.3f} | {x_ci} | "
                f"{float(row['axis_y_mean']):+.3f} | {y_ci} | "
                f"{float(row['llm_reg_mean']):+.3f} | {float(row['llm_fed_mean']):+.3f} |"
            )
    else:
        for prof in summary.country_profiles:
            x_ci = f"[{prof.axis_x_ci_low:+.3f}; {prof.axis_x_ci_high:+.3f}]"
            y_ci = f"[{prof.axis_y_ci_low:+.3f}; {prof.axis_y_ci_high:+.3f}]"
            lines.append(
                f"| `{prof.country}` ({country_label_ru(prof.country)}) | `{prof.source}` | "
                f"{prof.n_docs} | {prof.axis_x_mean:+.3f} | {x_ci} | "
                f"{prof.axis_y_mean:+.3f} | {y_ci} | "
                f"{prof.llm_reg_mean:+.3f} | {prof.llm_fed_mean:+.3f} |"
            )
    lines.append("")

    lines.extend(_format_macro_summary(settings))
    lines.extend(_format_council_summary(settings))

    # LLM stances and EP political groups
    stances_path = settings.tables_dir / "llm_stances_by_country.csv"
    if stances_path.exists():
        st_df = pd.read_csv(stances_path, encoding="utf-8")
        st_app = st_df[st_df["stance"] != "not_applicable"]
        if not st_app.empty:
            lines.extend(
                [
                    "### Позиции LLM по миграции и технологической зависимости от США",
                    "",
                    "| Поле | Страна | Позиция (stance) | N | Доля (примен.), % |",
                    "| :--- | :---: | :--- | :---: | :---: |",
                ]
            )
            for _, r in st_app.sort_values(
                ["field", "country", "share_applicable_pct"], ascending=[True, True, False]
            ).iterrows():
                lines.append(
                    f"| `{r['field']}` | `{r['country']}` | `{r['stance']}` | "
                    f"{int(r['count'])} | {float(r['share_applicable_pct']):.1f}% |"
                )
            lines.append("")

    pg_path = settings.tables_dir / "ep_political_group_profile.csv"
    if pg_path.exists():
        pg_df = pd.read_csv(pg_path, encoding="utf-8")
        if not pg_df.empty:
            lines.extend(
                [
                    "### Топ политических фракций ЕП по странам (`ep_political_group_profile.csv`)",
                    "",
                    "| Страна | Фракция | N | Доля, % | Ось X (ЕП) | Ось Y (ЕП) | "
                    "LLM Рег. | LLM Фед. |",
                    "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for c_code in TARGET_COUNTRIES:
                top_pg = pg_df[pg_df["country"] == c_code].sort_values(
                    "n_docs", ascending=False
                ).head(3)
                for _, r in top_pg.iterrows():
                    lines.append(
                        f"| `{r['country']}` | {r['political_group']} | {int(r['n_docs'])} | "
                        f"{float(r['share_country_pct']):.1f}% | "
                        f"{float(r['axis_x_ep_mean']):+.3f} | "
                        f"{float(r['axis_y_ep_mean']):+.3f} | {float(r['llm_reg_mean']):+.3f} | "
                        f"{float(r['llm_fed_mean']):+.3f} |"
                    )
            lines.append("")

    # Section 5: 24 stratified verbatim quotes from evidence_quotes.csv (or summary_report.json).
    quotes_path = settings.tables_dir / "evidence_quotes.csv"
    quote_rows: list[dict[str, Any]] = []
    if quotes_path.exists():
        q_df = pd.read_csv(quotes_path, encoding="utf-8")
        quote_rows = q_df.to_dict(orient="records")
    if not quote_rows and summary.top_quotes:
        quote_rows = [q.model_dump() for q in summary.top_quotes]

    seen_ids: set[str] = set()
    unique_quotes: list[dict[str, Any]] = []
    for q in quote_rows:
        doc_id = str(q.get("doc_id", ""))
        if doc_id and doc_id not in seen_ids:
            seen_ids.add(doc_id)
            unique_quotes.append(q)
        if len(unique_quotes) >= 24:
            break

    lines.extend(
        [
            f"## 5. Репрезентативные дословные цитаты ({len(unique_quotes)} шт.)",
            "",
        ]
    )
    if not unique_quotes:
        lines.append("_Цитаты в `evidence_quotes.csv` и `summary_report.json` отсутствуют._")
    else:
        for idx, q in enumerate(unique_quotes, start=1):
            doc_id = str(q.get("doc_id", ""))
            country = str(q.get("country", ""))
            source = str(q.get("source", ""))
            date = str(q.get("date", ""))
            domain = str(q.get("primary_domain", ""))
            reg_score = float(q.get("regulatory_vs_innovation_score", 0.0))
            fed_score = float(q.get("sovereignty_vs_supranational_score", 0.0))
            quote_text = " ".join(str(q.get("evidence_quote", "")).split())
            lines.append(
                f"{idx}. **`{doc_id}`** (`{country}`, `{source}`, `{date}`, домен `{domain}`, "
                f"`reg={reg_score:+.2f}`, `fed={fed_score:+.2f}`): «{quote_text}»"
            )
    lines.append("")

    lines.extend(
        [
            "## 6. Сформированные визуализации (`outputs/figures/`)",
            "",
            "- `01_discursive_axes_scatter.{png,svg}` — Позиционирование стран (общая + ЕП)",
            "- `02_umap_clusters.{png,svg}` — Карта UMAP + HDBSCAN (500 речей ЕП, c-TF-IDF)",
            "- `03_council_coalitions_network.{png,svg}` — Совет ЕС (QMV) vs сплочённость ЕП-10",
            "- `04_eu_budget_net_balances.{png,svg}` — Операционное сальдо бюджета ЕС (2015–2025)",
            "- `05_demography_migration_replacement.{png,svg}` — Демография (СКР 1.34) и убежище",
            "- `06_tech_tax_paradox.{png,svg}` — Налоги, НИОКР (2025), ИИ и ВВП/ВНД Ирландии",
            "- `07_nlp_validation.{png,svg}` — Конвергентная валидация и скобки Холма по оси Y",
            "- `08_council_clustermap.{png,svg}` — Тепловая карта коалиций Совета ЕС (27×27)",
            "- `09_country_parallel_profile.{png,svg}` — Профиль 5 стран (шкала ЕП и НИОКР 2025)",
            "- `10_llm_stances_migration_tech.{png,svg}` — Позиции LLM (миграция и бигтех США)",
            "",
            "## 7. Генерация дополнительных графиков по таблицам (для Perplexity)",
            "",
            "Все вычисленные таблицы доступны в `outputs/tables/*.csv`. На их основе можно "
            "самостоятельно построить дополнительные визуализации:",
            "- `outputs/tables/corpus_scored.csv` — пообъектные оценки 615 документов (без текста)",
            "- `outputs/tables/llm_stances_by_country.csv` — позиции LLM (миграция и бигтех)",
            "- `outputs/tables/ep_political_group_profile.csv` — профиль ЕП по фракциям",
            "- `outputs/tables/country_nlp_profile.csv` — профили стран (общая + ЕП шкалы)",
            "- `outputs/tables/umap_clusters.csv` — 2D UMAP-координаты 500 речей ЕП и кластеры",
            "- `outputs/tables/council_alliances.csv` — матрица коалиций Совета ЕС 27×27",
            "- `outputs/tables/council_country_stats.csv` — доля QMV и % согласия с большинством",
            "- `outputs/tables/ep10_cohesion.csv` — сплочённость делегаций в ЕП 10-го созыва",
            "- `outputs/tables/eu_budget_balance.csv` — чистое сальдо бюджета ЕС (2015–2025)",
            "- `outputs/tables/eurostat_macro.csv` и `outputs/tables/worldbank_indicators.csv` "
            "— макроэкономика, НИОКР и демография",
            "",
        ]
    )

    atomic_write_text(brief_path, "\n".join(lines))
    return f"Built Perplexity brief at {brief_path} ({len(unique_quotes)} quotes)"
