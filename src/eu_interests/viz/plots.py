"""Generates publication figures 01..06 in 300 DPI PNG and SVG (TICKET-06)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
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
    """01_discursive_axes_scatter: Country and CELLAR positioning on X/Y axes with 95% CIs."""
    profile_path = settings.tables_dir / "country_nlp_profile.csv"
    summary_path = settings.outputs_dir / "summary_report.json"
    metrics_path = settings.outputs_dir / "validation_metrics.json"

    df = pd.read_csv(profile_path, encoding="utf-8")
    summary = SummaryReport.model_validate_json(summary_path.read_text(encoding="utf-8"))
    metrics = ValidationMetricsReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(10.6, 7.2))
    ax.axvline(0.0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(0.0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)

    if df.empty:
        _draw_empty_notice(ax, "Недостаточно данных в country_nlp_profile.csv")
    else:
        country_offsets: dict[str, tuple[int, int]] = {
            "AT": (-68, 16),
            "EE": (14, 16),
            "FR": (14, -14),
            "BE": (-68, -18),
            "IE": (14, -10),
            "EU27_2020": (12, -26),
        }
        for _idx, row in df.iterrows():
            country = str(row["country"])
            source = str(row["source"])
            n_docs = int(row["n_docs"])
            x = float(row["axis_x_mean"])
            y = float(row["axis_y_mean"])
            x_low = max(0.0, x - float(row["axis_x_ci_low"]))
            x_high = max(0.0, float(row["axis_x_ci_high"]) - x)
            y_low = max(0.0, y - float(row["axis_y_ci_low"]))
            y_high = max(0.0, float(row["axis_y_ci_high"]) - y)

            is_eu = source == "cellar_eu_law" or country == EU_AGGREGATE
            color = COUNTRY_PALETTE.get(country, "#4B5563")
            marker = "D" if is_eu else COUNTRY_MARKERS.get(country, "o")
            size = 140 if is_eu else 110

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
                alpha=0.80,
                zorder=2,
            )
            label_base = (
                "EU27 (законодательный ориентир)"
                if is_eu
                else country_label_ru(country)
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
                label=f"{label_base} (n={n_docs})",
            )
            short_tag = (
                f"EU27 ориентир (n={n_docs})" if is_eu else f"{country} (n={n_docs})"
            )
            dx, dy = country_offsets.get(country, (12, 12))
            ax.annotate(
                short_tag,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9.0,
                fontweight="bold" if is_eu else "normal",
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#FFFFFF",
                    "alpha": 0.92,
                    "edgecolor": color if is_eu else "#D1D5DB",
                    "linewidth": 0.8,
                },
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.7},
                zorder=6,
            )

        x_vals = pd.concat(
            [df["axis_x_ci_low"], df["axis_x_ci_high"], pd.Series([0.0])],
            ignore_index=True,
        )
        y_vals = pd.concat(
            [df["axis_y_ci_low"], df["axis_y_ci_high"], pd.Series([0.0])],
            ignore_index=True,
        )
        x_span = max(0.5, float(x_vals.max() - x_vals.min()))
        y_span = max(0.5, float(y_vals.max() - y_vals.min()))
        ax.set_xlim(float(x_vals.min()) - 0.22 * x_span, float(x_vals.max()) + 0.20 * x_span)
        ax.set_ylim(float(y_vals.min()) - 0.24 * y_span, float(y_vals.max()) + 0.22 * y_span)

    quadrants = (
        (0.98, 0.97, "right", "top", "Регулирование + Федерализм"),
        (0.02, 0.97, "left", "top", "Дерегулирование/рост + Федерализм"),
        (0.98, 0.03, "right", "bottom", "Регулирование + Суверенитет"),
        (0.02, 0.03, "left", "bottom", "Дерегулирование/рост + Суверенитет"),
    )
    for qx, qy, ha, va, qtext in quadrants:
        ax.text(
            qx,
            qy,
            qtext,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=8.3,
            color="#6B7280",
            style="italic",
        )

    cv_x = metrics.convergent_validity.axis_x_vs_llm_reg
    cv_y = metrics.convergent_validity.axis_y_vs_llm_fed
    kw_x = metrics.kruskal_wallis.axis_x_by_country
    kw_y = metrics.kruskal_wallis.axis_y_by_country
    stats_text = (
        f"Конвергентная валидность (n={cv_x.n}):\n"
        f"• Ось X vs LLM: ρ={cv_x.spearman_rho:.2f} "
        f"(p={cv_x.spearman_p:.2e}), r={cv_x.pearson_r:.2f}\n"
        f"• Ось Y vs LLM: ρ={cv_y.spearman_rho:.2f} "
        f"(p={cv_y.spearman_p:.2e}), r={cv_y.pearson_r:.2f}\n"
        f"Kruskal–Wallis: H_X={kw_x.h_stat:.2f} (p={kw_x.p_value:.2e}); "
        f"H_Y={kw_y.h_stat:.2f} (p={kw_y.p_value:.2e})\n"
        f"Статус гипотез: H1={summary.hypotheses.H1.status} | "
        f"H2={summary.hypotheses.H2.status}"
    )
    ax.text(
        0.02,
        0.88,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        color="#1F2937",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#F9FAFB",
            "edgecolor": "#D1D5DB",
            "alpha": 0.94,
        },
        zorder=6,
    )

    ax.set_title(
        "Позиционирование стран ЕС и актов CELLAR по дискурсивным осям (H1/H2)",
        pad=14,
    )
    ax.set_xlabel(
        "Ось X: Дерегулирование и рост (–)  ←→  Регулирование и комплаенс (+), z-оценка"
    )
    ax.set_ylabel(
        "Ось Y: Национальный суверенитет (–)  ←→  Наднациональный федерализм (+), z-оценка"
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        title="Корпус / Страна",
        title_fontsize=9,
    )

    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.96))
    add_source_footer(
        fig,
        "Источник: PlenaryEP v2 (речи депутатов ЕП), EUR-Lex CELLAR (акты ЕС 2020–2026); "
        "усы — 95% бутстрап-ДИ (1 000 выборок).",
    )
    return _save_figure(fig, settings.figures_dir, "01_discursive_axes_scatter")


def _plot_02_umap_clusters(settings: AppSettings) -> tuple[Path, Path]:
    """02_umap_clusters: 2D UMAP projection colored by HDBSCAN clusters with c-TF-IDF labels."""
    clusters_path = settings.tables_dir / "umap_clusters.csv"
    df = pd.read_csv(clusters_path, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.0, 7.2))
    if df.empty:
        _draw_empty_notice(ax, "Недостаточно данных в umap_clusters.csv")
    else:
        df["cluster_id"] = pd.to_numeric(df["cluster_id"], errors="coerce").fillna(-1).astype(int)
        noise_df = df[df["cluster_id"] < 0]
        if not noise_df.empty:
            noise_pct = (len(noise_df) / len(df)) * 100.0
            ax.scatter(
                noise_df["umap_x"],
                noise_df["umap_y"],
                s=18,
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
            short_lbl = _short_text(raw_label, max_len=34)

            if "source" in sub.columns:
                ep_sub = sub[sub["source"] != "cellar_eu_law"]
                law_sub = sub[sub["source"] == "cellar_eu_law"]
            else:
                ep_sub = sub
                law_sub = sub.iloc[0:0]

            if not ep_sub.empty:
                ax.scatter(
                    ep_sub["umap_x"],
                    ep_sub["umap_y"],
                    s=26,
                    c=color,
                    marker="o",
                    alpha=0.78,
                    edgecolors="#FFFFFF",
                    linewidths=0.35,
                    label=f"C{cid}: {short_lbl} (n={len(sub)})",
                    zorder=3,
                )
            if not law_sub.empty:
                lbl = (
                    f"C{cid}: {short_lbl} (n={len(sub)})"
                    if ep_sub.empty
                    else None
                )
                ax.scatter(
                    law_sub["umap_x"],
                    law_sub["umap_y"],
                    s=44,
                    c=color,
                    marker="D",
                    alpha=0.88,
                    edgecolors="#111827",
                    linewidths=0.6,
                    label=lbl,
                    zorder=4,
                )

            cx = float(sub["umap_x"].median())
            cy = float(sub["umap_y"].median())
            # Place callouts outside dense point clouds so labels never obscure clusters.
            if idx == 0:
                tx, ty = cx, float(sub["umap_y"].max()) + 0.55
            elif idx % 2 == 1:
                tx, ty = float(sub["umap_x"].max()) + 0.85, cy + 0.35
            else:
                tx, ty = float(sub["umap_x"].min()) - 0.85, cy - 0.35
            txt = ax.annotate(
                f"C{cid}: {_short_text(raw_label, max_len=24)}",
                xy=(cx, cy),
                xytext=(tx, ty),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#FFFFFF",
                    "edgecolor": color,
                    "alpha": 0.94,
                    "linewidth": 1.0,
                },
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0, "alpha": 0.85},
                zorder=6,
            )
            texts.append(txt)

        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        ax.set_xlim(x_lo - 0.8, x_hi + 0.8)
        ax.set_ylim(y_lo - 0.6, y_hi + 0.7)

        handles, labels = ax.get_legend_handles_labels()
        if "source" in df.columns and (df["source"] == "cellar_eu_law").any():
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    color="none",
                    markerfacecolor="#6B7280",
                    markeredgecolor="#111827",
                    markersize=7,
                    label="Ромб — акты EUR-Lex CELLAR",
                )
            )
            labels.append("Ромб — акты EUR-Lex CELLAR")
        ax.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            title="Кластеры HDBSCAN (c-TF-IDF)",
            title_fontsize=9,
        )

    ax.set_title("2D UMAP-карта дискурсивных кластеров HDBSCAN и ключевых тем c-TF-IDF")
    ax.set_xlabel("Компонента UMAP-1 (косинусная метрика)")
    ax.set_ylabel("Компонента UMAP-2 (косинусная метрика)")

    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.96))
    add_source_footer(
        fig,
        "Источник: эмбеддинги речей PlenaryEP v2 и актов EUR-Lex CELLAR; "
        "проекция UMAP (cosine), кластеризация HDBSCAN, метки c-TF-IDF.",
    )
    return _save_figure(fig, settings.figures_dir, "02_umap_clusters")


def _plot_03_council_coalitions_network(settings: AppSettings) -> tuple[Path, Path]:
    """03_council_coalitions_network: EU-27 Council coalition graph with QMV node sizes."""
    alliances_path = settings.tables_dir / "council_alliances.csv"
    stats_path = settings.tables_dir / "council_country_stats.csv"

    alliances = pd.read_csv(alliances_path, encoding="utf-8")
    stats = pd.read_csv(stats_path, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.2, 7.6))
    ax.axis("off")

    if stats.empty and alliances.empty:
        _draw_empty_notice(
            ax,
            "Недостаточно данных в council_alliances.csv / council_country_stats.csv",
        )
    else:
        graph = nx.Graph()
        qmv_map: dict[str, float] = {}
        majority_map: dict[str, float] = {}
        for _, row in stats.iterrows():
            geo = str(row["geo"])
            qmv = float(row["qmv_pop_share_pct"]) if pd.notna(row["qmv_pop_share_pct"]) else 1.0
            maj = float(row["with_majority_pct"]) if pd.notna(row["with_majority_pct"]) else 0.0
            qmv_map[geo] = qmv
            majority_map[geo] = maj
            graph.add_node(geo, qmv_pop_share_pct=qmv, with_majority_pct=maj)

        all_edges: list[tuple[str, str, float]] = []
        for _, row in alliances.iterrows():
            a = str(row["country_a"])
            b = str(row["country_b"])
            if a == b:
                continue
            rate = float(row["agreement_rate"])
            if a not in graph:
                graph.add_node(a, qmv_pop_share_pct=1.0, with_majority_pct=0.0)
            if b not in graph:
                graph.add_node(b, qmv_pop_share_pct=1.0, with_majority_pct=0.0)
            if graph.has_edge(a, b):
                existing = float(graph[a][b]["agreement_rate"])
                rate = 0.5 * (existing + rate)
                graph[a][b]["agreement_rate"] = rate
                graph[a][b]["layout_weight"] = max(rate, 0.05)
            else:
                graph.add_edge(a, b, agreement_rate=rate, layout_weight=max(rate, 0.05))

        for u, v, data in graph.edges(data=True):
            all_edges.append((u, v, float(data["agreement_rate"])))

        rates = [r for _, _, r in all_edges]
        min_rate = min(rates) if rates else 0.0
        max_rate = max(rates) if rates else 1.0
        for _u, _v, data in graph.edges(data=True):
            span = max(max_rate - min_rate, 1e-6)
            norm = (float(data["agreement_rate"]) - min_rate) / span
            data["layout_weight"] = 0.2 + norm**2

        pos = nx.spring_layout(graph, weight="layout_weight", seed=settings.random_seed, k=1.15)

        # Keep statistical backbone (top 15%, w >= q_0.85) to avoid a 351-edge hairball.
        thr = float(np.quantile(rates, 0.85)) if rates else 0.0
        selected_pairs: set[tuple[str, str]] = set()
        for u, v, rate in all_edges:
            if rate >= thr:
                selected_pairs.add((min(u, v), max(u, v)))
        # Ensure every node has at least 1 strongest edge so no country floats disconnected.
        connected = {n for pair in selected_pairs for n in pair}
        for node in graph.nodes():
            if node not in connected:
                nbrs = sorted(
                    (
                        (nbr, float(graph[node][nbr]["agreement_rate"]))
                        for nbr in graph.neighbors(node)
                    ),
                    key=lambda item: item[1],
                    reverse=True,
                )
                if nbrs:
                    nbr = nbrs[0][0]
                    selected_pairs.add((min(node, nbr), max(node, nbr)))

        target_edges: list[tuple[str, str]] = []
        bg_edges: list[tuple[str, str]] = []
        target_widths: list[float] = []
        bg_widths: list[float] = []
        span = max(max_rate - min_rate, 1e-6)
        for u, v in sorted(selected_pairs):
            rate = float(graph[u][v]["agreement_rate"])
            norm = (rate - min_rate) / span
            width = 0.8 + 2.8 * norm
            if u in TARGET_COUNTRIES or v in TARGET_COUNTRIES:
                target_edges.append((u, v))
                target_widths.append(width)
            else:
                bg_edges.append((u, v))
                bg_widths.append(0.6 + 1.4 * norm)

        if bg_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=bg_edges,
                width=bg_widths,
                edge_color="#D1D5DB",
                alpha=0.55,
                ax=ax,
            )
        if target_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=target_edges,
                width=target_widths,
                edge_color="#64748B",
                alpha=0.78,
                ax=ax,
            )

        bg_nodes = [n for n in graph.nodes() if n not in TARGET_COUNTRIES]
        fg_nodes = [n for n in graph.nodes() if n in TARGET_COUNTRIES]

        if bg_nodes:
            bg_sizes = [180.0 + max(qmv_map.get(n, 0.5), 0.2) * 58.0 for n in bg_nodes]
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=bg_nodes,
                node_size=bg_sizes,
                node_color="#CBD5E1",
                edgecolors="#64748B",
                linewidths=1.0,
                ax=ax,
            )
            nx.draw_networkx_labels(
                graph,
                pos,
                labels={n: n for n in bg_nodes},
                font_size=7.8,
                font_color="#374151",
                font_family="DejaVu Sans",
                ax=ax,
            )

        if fg_nodes:
            fg_sizes = [220.0 + max(qmv_map.get(n, 0.5), 0.2) * 58.0 for n in fg_nodes]
            fg_colors = [COUNTRY_PALETTE[n] for n in fg_nodes]
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=fg_nodes,
                node_size=fg_sizes,
                node_color=fg_colors,
                edgecolors="#111827",
                linewidths=1.8,
                ax=ax,
            )
            nx.draw_networkx_labels(
                graph,
                pos,
                labels={n: n for n in fg_nodes},
                font_size=9.2,
                font_weight="bold",
                font_color="#FFFFFF",
                font_family="DejaVu Sans",
                ax=ax,
            )

        legend_handles = []
        for code in TARGET_COUNTRIES:
            if code in graph:
                qmv_val = qmv_map.get(code, 0.0)
                maj_val = majority_map.get(code, 0.0)
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor=COUNTRY_PALETTE[code],
                        markeredgecolor="#111827",
                        markersize=10,
                        label=(
                            f"{country_label_ru(code)}: QMV {qmv_val:.2f}% | "
                            f"с бол-вом {maj_val:.1f}%"
                        ),
                    )
                )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#CBD5E1",
                markeredgecolor="#64748B",
                markersize=8,
                label="Остальные государства ЕС-27",
            )
        )
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            title="Целевые страны и доля в QMV",
            title_fontsize=9,
        )
        ax.text(
            0.01,
            0.02,
            "Размер узла пропорционален доле населения в QMV "
            "(порог: ≥55% стран [15/27] и ≥65% населения).\n"
            "Толщина рёбер отражает частоту совпадения голосов в Совете ЕС (agreement_rate).",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.4,
            color="#374151",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F9FAFB", "edgecolor": "#E5E7EB"},
        )

    ax.set_title("Сеть коалиций в Совете ЕС (27 государств) и веса населения QMV")
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.96))
    add_source_footer(
        fig,
        "Источник: EuropeScope Open API (матрица согласия и голосования Совета ЕС) и "
        "Eurostat demo_gind (расчёт долей QMV по ст. 16(4) ДЕС).",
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
            xy=(2020.08, 0.36),
            xycoords=("data", "axes fraction"),
            ha="right",
            va="center",
            fontsize=7.8,
            color="#374151",
            xytext=(-5, 0),
            textcoords="offset points",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#FFFFFF",
                "alpha": 0.85,
                "edgecolor": "none",
            },
        )
        ax_meur.annotate(
            "Инфляционный шок\n(2022)",
            xy=(2022.15, 0.36),
            xycoords=("data", "axes fraction"),
            ha="left",
            va="center",
            fontsize=7.8,
            color="#374151",
            xytext=(5, 0),
            textcoords="offset points",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#FFFFFF",
                "alpha": 0.85,
                "edgecolor": "none",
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
    df = pd.read_csv(eurostat_path, encoding="utf-8")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.2, 6.0))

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
            alpha=0.75,
            label="Порог воспроизводства (2,1)",
        )
        eu_tfr = tfr_df[tfr_df["geo"] == EU_AGGREGATE].sort_values("year")
        if not eu_tfr.empty and EU_AGGREGATE not in set(panel_a_df["geo"]):
            last_eu_tfr = float(eu_tfr.iloc[-1]["tfr"])
            last_eu_yr = int(eu_tfr.iloc[-1]["year"])
            ax_left.axhline(
                last_eu_tfr,
                color=COUNTRY_PALETTE[EU_AGGREGATE],
                linestyle=":",
                linewidth=1.3,
                label=f"ЕС-27 СКР ({last_eu_yr}): {last_eu_tfr:.2f}",
            )

        if panel_a_df.empty:
            _draw_empty_notice(ax_left, "Нет пересечения годов для demo_find и migr_pop3ctb")
        else:
            texts_dem = []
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
                        alpha=0.35,
                        linewidth=1.5,
                        zorder=2,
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
                txt = ax_left.text(
                    lx,
                    ly,
                    f"{code} ({lyr})",
                    fontsize=8.6,
                    fontweight="bold",
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "#FFFFFF",
                        "alpha": 0.85,
                        "edgecolor": "none",
                    },
                    zorder=5,
                )
                texts_dem.append(txt)
            if texts_dem:
                adjust_text(
                    texts_dem,
                    ax=ax_left,
                    expand=(1.2, 1.3),
                    arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7, "alpha": 0.7},
                )

        ax_left.set_title("СКР против доли рождённых за рубежом")
        ax_left.set_xlabel("Доля населения, рождённого за рубежом (FOR / TOTAL), %")
        ax_left.set_ylabel("Суммарный коэффициент рождаемости (СКР)")
        ax_left.legend(loc="best", fontsize=8.0)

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
                    fontsize=8.3,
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
            ax_right.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Демографическое замещение и миграционная нагрузка в странах ЕС",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: Eurostat (demo_find — TOTFERRT; migr_pop3ctb — FOR / TOTAL × 100%; "
        "migr_asyappctza — первичные заявления FRST).",
    )
    return _save_figure(fig, settings.figures_dir, "05_demography_migration_replacement")


def _plot_06_tech_tax_paradox(settings: AppSettings) -> tuple[Path, Path]:
    """06_tech_tax_paradox: R&D % GDP global comparison + Ireland GDP/GNI distortion."""
    eurostat_path = settings.tables_dir / "eurostat_macro.csv"
    wb_path = settings.tables_dir / "worldbank_indicators.csv"

    es_df = pd.read_csv(eurostat_path, encoding="utf-8")
    wb_df = pd.read_csv(wb_path, encoding="utf-8")

    fig, (ax_rd, ax_paradox) = plt.subplots(1, 2, figsize=(13.4, 6.0))

    # Panel A: Latest R&D (% GDP) comparing FR/IE/BE/AT/EE with EU27_2020, USA, CHN, RUS.
    rd_records: dict[str, tuple[int, float]] = {}
    if not wb_df.empty:
        wb_rd = wb_df[wb_df["indicator"] == "GB.XPD.RSDV.GD.ZS"].copy()
        wb_rd["year"] = pd.to_numeric(wb_rd["year"], errors="coerce")
        wb_rd["value"] = pd.to_numeric(wb_rd["value"], errors="coerce")
        wb_rd = wb_rd.dropna(subset=["year", "value"]).sort_values(["geo", "year"])
        for geo, grp in wb_rd.groupby("geo"):
            if str(geo) in ALL_BENCHMARK_GEOS:
                last = grp.iloc[-1]
                rd_records[str(geo)] = (int(last["year"]), float(last["value"]))

    if not es_df.empty:
        es_rd = es_df[
            (es_df["dataset"] == "rd_e_gerdtot") & (es_df["indicator"] == "GERD_PC_GDP")
        ].copy()
        es_rd["year"] = _parse_year_series(es_rd["time"])
        es_rd["value"] = pd.to_numeric(es_rd["value"], errors="coerce")
        es_rd = es_rd.dropna(subset=["year", "value"]).sort_values(["geo", "year"])
        for geo, grp in es_rd.groupby("geo"):
            geo_code = str(geo)
            if geo_code in ALL_BENCHMARK_GEOS and geo_code not in rd_records:
                last = grp.iloc[-1]
                rd_records[geo_code] = (int(last["year"]), float(last["value"]))

    if not rd_records:
        _draw_empty_notice(ax_rd, "Нет данных по расходам на НИОКР (% ВВП)")
    else:
        ordered = sorted(rd_records.items(), key=lambda item: item[1][1])
        geos = [item[0] for item in ordered]
        years = [item[1][0] for item in ordered]
        vals = [item[1][1] for item in ordered]
        colors = [COUNTRY_PALETTE.get(g, "#4B5563") for g in geos]
        labels = [country_label_ru(g) for g in geos]

        bars = ax_rd.barh(labels, vals, color=colors, edgecolor="#1F2937", linewidth=0.6, zorder=3)
        ax_rd.axvline(
            3.0,
            color="#DC2626",
            linestyle="--",
            linewidth=1.1,
            label="Цель ЕС-2030 (3,0% ВВП)",
            zorder=4,
        )
        max_val = max(vals) if vals else 3.5
        ax_rd.set_xlim(0.0, max(3.4, max_val * 1.24))
        for bar, val, yr in zip(bars, vals, years, strict=True):
            ax_rd.text(
                val + 0.05,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.2f}% ({yr})",
                va="center",
                ha="left",
                fontsize=8.4,
                color="#111827",
            )
        ax_rd.set_title("Расходы на НИОКР (% ВВП): ЕС-5 и глобальные ориентиры")
        ax_rd.set_xlabel("Валовые расходы на НИОКР (GERD), % ВВП")
        ax_rd.legend(loc="lower right", fontsize=8.3)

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
            ax_paradox.legend(loc="center left", bbox_to_anchor=(0.02, 0.48), fontsize=8.0)

    fig.suptitle(
        "Технологически-налоговый парадокс: НИОКР (% ВВП) и искажение ВВП/ВНД",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.92))
    add_source_footer(
        fig,
        "Источник: World Bank (GB.XPD.RSDV.GD.ZS), "
        "Eurostat (rd_e_gerdtot GERD_PC_GDP; nasa_10_nf_tr B1GQ и B5GQ).",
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
        figsize=(9.2, 8.8),
        dendrogram_ratio=(0.13, 0.13),
        cbar_pos=(0.02, 0.80, 0.028, 0.16),
        linewidths=0.35,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Доля совместных\nголосований"},
    )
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
    wb_path = settings.tables_dir / "worldbank_indicators.csv"
    budget_path = settings.tables_dir / "eu_budget_balance.csv"

    prof_df = pd.read_csv(prof_path, encoding="utf-8")
    wb_df = pd.read_csv(wb_path, encoding="utf-8") if wb_path.exists() else pd.DataFrame()
    bud_df = pd.read_csv(budget_path, encoding="utf-8") if budget_path.exists() else pd.DataFrame()

    sub = prof_df[prof_df["country"].isin(TARGET_COUNTRIES)].copy()
    if sub.empty or len(sub) < 2:
        fig, ax = plt.subplots(figsize=(11.5, 4.2))
        _draw_empty_notice(ax, "Недостаточно данных в country_nlp_profile.csv")
        return _save_figure(fig, settings.figures_dir, "09_country_parallel_profile")

    rows = []
    for code in TARGET_COUNTRIES:
        p_row = sub[sub["country"] == code]
        if p_row.empty:
            continue
        r0 = p_row.iloc[0]
        rd_val = 0.0
        if not wb_df.empty:
            wb_sub = wb_df[
                (wb_df["geo"] == code) & (wb_df["indicator"] == "GB.XPD.RSDV.GD.ZS")
            ].sort_values("year")
            if not wb_sub.empty:
                rd_val = float(wb_sub.iloc[-1]["value"])
        bud_val = 0.0
        if not bud_df.empty:
            b_sub = bud_df[bud_df["geo"] == code]["gni_share_pct"].dropna()
            if not b_sub.empty:
                bud_val = float(b_sub.mean())
        rows.append(
            {
                "country": code,
                "axis_x": float(r0["axis_x_mean"]),
                "axis_y": float(r0["axis_y_mean"]),
                "llm_reg": float(r0["llm_reg_mean"]),
                "rd_gdp": rd_val,
                "budget_gni": bud_val,
            }
        )
    mat = pd.DataFrame(rows)
    metrics = [
        ("axis_x", "Ось X: Регул. (+)\nvs Рост (−)", "{:+.2f}"),
        ("axis_y", "Ось Y: Федер. (+)\nvs Суверен. (−)", "{:+.2f}"),
        ("llm_reg", "LLM-индекс\nрегуляторности", "{:+.2f}"),
        ("rd_gdp", "Расходы на НИОКР\n(% ВВП, 2023)", "{:.2f}%"),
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


def render_all_figures(settings: AppSettings) -> str:
    """Render figures 01..09 in 300 DPI PNG + SVG using Political Analysis / Okabe-Ito styling."""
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

    if skipped:
        return (
            f"Rendered {rendered}/9 figure pairs in {settings.figures_dir} "
            f"(skipped: {'; '.join(skipped)})"
        )
    return f"Rendered {rendered}/9 figure pairs (18 files PNG+SVG) in {settings.figures_dir}"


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
                f"- **Ось X (Регулирование vs. Рост)**: Спирмен $\\rho = {cv_x.spearman_rho:.4f}$ "
                f"($p = {cv_x.spearman_p:.3e}$), Пирсон $r = {cv_x.pearson_r:.4f}$ "
                f"($p = {cv_x.pearson_p:.3e}$), $n = {cv_x.n}$."
            ),
            (
                f"- **Ось Y (Федерализм vs. Суверенитет)**: Спирмен "
                f"$\\rho = {cv_y.spearman_rho:.4f}$ ($p = {cv_y.spearman_p:.3e}$), "
                f"Пирсон $r = {cv_y.pearson_r:.4f}$ ($p = {cv_y.pearson_p:.3e}$), "
                f"$n = {cv_y.n}$."
            ),
            (
                f"- **Краскел–Уоллис по странам**: Ось X $H = {kw_x.h_stat:.3f}$ "
                f"($p = {kw_x.p_value:.3e}$); Ось Y $H = {kw_y.h_stat:.3f}$ "
                f"($p = {kw_y.p_value:.3e}$)."
            ),
            (
                f"- **Кластеризация UMAP + HDBSCAN**: кластеров "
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

    # Section 5: 15-20 verbatim quotes from evidence_quotes.csv (or summary_report.json).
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
        if len(unique_quotes) >= 20:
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
            "- `01_discursive_axes_scatter.{png,svg}` — Позиционирование стран и EU27 по осям X/Y",
            "- `02_umap_clusters.{png,svg}` — Семантическая карта UMAP + HDBSCAN + метки c-TF-IDF",
            "- `03_council_coalitions_network.{png,svg}` — Backbone-граф Совета ЕС (q >= 0.85)",
            "- `04_eu_budget_net_balances.{png,svg}` — Операционное сальдо бюджета ЕС (2015–2025)",
            "- `05_demography_migration_replacement.{png,svg}` — Демография, миграция и убежище",
            "- `06_tech_tax_paradox.{png,svg}` — НИОКР (% ВВП) и искажение ВВП/ВНД Ирландии",
            "- `07_nlp_validation.{png,svg}` — Конвергентная валидация и скобки Холма по оси Y",
            "- `08_council_clustermap.{png,svg}` — Тепловая карта коалиций Совета ЕС (27×27, Ward)",
            "- `09_country_parallel_profile.{png,svg}` — Параллельные координаты 5 стран (z-шкала)",
            "",
            "## 7. Генерация дополнительных графиков по таблицам (для Perplexity)",
            "",
            "Все вычисленные таблицы доступны в `outputs/tables/*.csv`. На их основе можно "
            "самостоятельно построить дополнительные визуализации:",
            "- `outputs/tables/country_nlp_profile.csv` — профили стран по осям X/Y и LLM",
            "- `outputs/tables/umap_clusters.csv` — 2D UMAP-координаты 615 документов и кластеры",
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
