"""Academic light theme and Russian typography helpers for Matplotlib/Seaborn (TICKET-06)."""

from __future__ import annotations

import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

COUNTRY_PALETTE: dict[str, str] = {
    "FR": "#2563EB",
    "BE": "#7C3AED",
    "IE": "#059669",
    "EE": "#0891B2",
    "AT": "#DC2626",
    "EU27_2020": "#4B5563",
    "USA": "#1D4ED8",
    "CHN": "#B91C1C",
    "RUS": "#92400E",
}

COUNTRY_LABELS_RU: dict[str, str] = {
    "FR": "Франция (FR)",
    "BE": "Бельгия (BE)",
    "IE": "Ирландия (IE)",
    "EE": "Эстония (EE)",
    "AT": "Австрия (AT)",
    "EU27_2020": "ЕС-27 (EU27_2020)",
    "USA": "США (USA)",
    "CHN": "Китай (CHN)",
    "RUS": "Россия (RUS)",
}

COUNTRY_MARKERS: dict[str, str] = {
    "FR": "o",
    "BE": "s",
    "IE": "^",
    "EE": "D",
    "AT": "v",
    "EU27_2020": "P",
    "USA": "X",
    "CHN": "*",
    "RUS": "h",
}

CLUSTER_PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#059669",
    "#7C3AED",
    "#D97706",
    "#DC2626",
    "#0891B2",
    "#DB2777",
    "#4F46E5",
    "#65A30D",
    "#EA580C",
)


def apply_academic_theme() -> None:
    """Configure a clean academic light Matplotlib theme with DejaVu Sans Cyrillic support."""
    mpl.use("Agg", force=False)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "text.color": "#111827",
            "axes.labelcolor": "#1F2937",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.titlepad": 10,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.framealpha": 0.95,
            "legend.fontsize": 8.8,
        }
    )


def country_label_ru(code: str) -> str:
    """Return Russian display label for a normalized country/region code."""
    return COUNTRY_LABELS_RU.get(code, code)


def add_source_footer(fig: Figure, text: str) -> None:
    """Place a wrapped Russian source attribution footer at the bottom of a figure."""
    wrapped = textwrap.fill(text.strip(), width=128)
    fig.text(
        0.02,
        0.012,
        wrapped,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color="#6B7280",
        linespacing=1.25,
    )
