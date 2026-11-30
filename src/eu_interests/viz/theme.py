"""Academic light theme and Russian typography helpers for Matplotlib/Seaborn (TICKET-06).

Implements Political Analysis / Nature Research Figure Guide invariants:
- Okabe-Ito colorblind-safe palette (deuteranopia & protanopia safe)
- Double encoding (color + linestyle + marker) for B&W print legibility
- Editable vector text in SVG (svg.fonttype = 'none') and TrueType in PDF (42)
- DejaVu Sans Cyrillic support with proper typographic minus (axes.unicode_minus = True)
"""

from __future__ import annotations

import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.figure import Figure

# Okabe-Ito colorblind-safe palette (deuteranopia + protanopia safe)
COUNTRY_PALETTE: dict[str, str] = {
    "FR": "#0072B2",       # Blue
    "IE": "#009E73",       # Bluish green
    "BE": "#E69F00",       # Orange
    "AT": "#D55E00",       # Vermilion
    "EE": "#CC79A7",       # Reddish purple
    "EU27_2020": "#000000",  # Black legislative benchmark
    "USA": "#56B4E9",      # Sky blue
    "CHN": "#B45309",      # Dark amber (high contrast on white)
    "RUS": "#6B7280",      # Neutral slate
}

COUNTRY_LABELS_RU: dict[str, str] = {
    "FR": "Франция (FR)",
    "BE": "Бельгия (BE)",
    "IE": "Ирландия (IE)",
    "EE": "Эстония (EE)",
    "AT": "Австрия (AT)",
    "EU27_2020": "ЕС-27 (ориентир)",
    "USA": "США (USA)",
    "CHN": "Китай (CHN)",
    "RUS": "Россия (RUS)",
}

COUNTRY_MARKERS: dict[str, str] = {
    "FR": "o",
    "IE": "s",
    "BE": "^",
    "AT": "v",
    "EE": "P",
    "EU27_2020": "D",
    "USA": "X",
    "CHN": "*",
    "RUS": "h",
}

# Double encoding linestyles for B&W print legibility (Nature / Political Analysis)
COUNTRY_LINESTYLES: dict[str, str | tuple[int, tuple[int, ...]]] = {
    "FR": "-",
    "IE": "--",
    "BE": "-.",
    "AT": ":",
    "EE": (0, (3, 1, 1, 1)),
    "EU27_2020": "-",
    "USA": "--",
    "CHN": "-.",
    "RUS": ":",
}

# Okabe-Ito cluster palette (noise -1 uses #A6A6A6 separately)
CLUSTER_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#000000",
    "#B45309",
)


def apply_academic_theme() -> None:
    """Configure an academic light Matplotlib theme with DejaVu Sans & editable SVG text."""
    mpl.use("Agg", force=False)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#DDDDDD",
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": True,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.prop_cycle": cycler(
                color=[
                    COUNTRY_PALETTE["FR"],
                    COUNTRY_PALETTE["IE"],
                    COUNTRY_PALETTE["BE"],
                    COUNTRY_PALETTE["AT"],
                    COUNTRY_PALETTE["EE"],
                    COUNTRY_PALETTE["EU27_2020"],
                ]
            ),
            "text.color": "#111827",
            "axes.labelcolor": "#1F2937",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.0,
            "axes.titlepad": 10,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#DDDDDD",
            "legend.framealpha": 0.95,
            "legend.fontsize": 8.5,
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
