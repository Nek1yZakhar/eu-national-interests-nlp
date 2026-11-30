"""Generates publication figures 01..06 in 300 DPI PNG and SVG (TICKET-06)."""

from eu_interests.config import AppSettings


def render_all_figures(settings: AppSettings) -> str:
    """Stub for 01..06 figure rendering (implemented in TICKET-06)."""
    return f"Stub ready (figures={settings.figures_dir})"


def build_perplexity_brief(settings: AppSettings) -> str:
    """Stub for Perplexity Markdown brief synthesis (implemented in TICKET-06)."""
    return f"Stub ready (brief={settings.outputs_dir / 'PERPLEXITY_BRIEF.md'})"
