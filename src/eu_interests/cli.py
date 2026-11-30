"""Typer CLI entrypoint orchestrating the eu-national-interests-nlp pipeline."""

import typer
from rich.console import Console

from eu_interests.analytics.aggregator import run_analysis_pipeline
from eu_interests.config import get_settings
from eu_interests.ingestion.budget import fetch_ec_budget
from eu_interests.ingestion.cellar import fetch_cellar_acts
from eu_interests.ingestion.europescope import fetch_votes_and_coalitions
from eu_interests.ingestion.eurostat import fetch_eurostat_datasets
from eu_interests.ingestion.plenary_ep import fetch_plenary_speeches
from eu_interests.ingestion.worldbank import fetch_worldbank_indicators
from eu_interests.nlp.classifier import run_llm_classification
from eu_interests.nlp.embedder import run_embedding_pipeline
from eu_interests.viz.plots import render_all_figures

app = typer.Typer(
    name="eu-interests",
    help="Reproducible quantitative & local-NLP pipeline for EU national interests.",
    no_args_is_help=True,
)
console = Console()


@app.command("fetch-macro")
def fetch_macro() -> None:
    """Fetch Eurostat (9 datasets), World Bank (5 indicators), and EC Budget (2000-2025)."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] fetch-macro (TICKET-02)")
    console.print(f"  -> {fetch_eurostat_datasets(settings)}")
    console.print(f"  -> {fetch_worldbank_indicators(settings)}")
    console.print(f"  -> {fetch_ec_budget(settings)}")


@app.command("fetch-votes")
def fetch_votes() -> None:
    """Fetch EuropeScope Council alliances/votes, EP10 CSVs, and compute QMV weights."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] fetch-votes (TICKET-03)")
    console.print(f"  -> {fetch_votes_and_coalitions(settings)}")


@app.command("fetch-corpus")
def fetch_corpus() -> None:
    """Stream PlenaryEP speeches and extract EUR-Lex CELLAR legislative acts."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] fetch-corpus (TICKET-04)")
    console.print(f"  -> {fetch_plenary_speeches(settings)}")
    console.print(f"  -> {fetch_cellar_acts(settings)}")


@app.command("embed")
def embed() -> None:
    """Generate and cache CUDA embeddings for speeches and EU legislative acts."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] embed (TICKET-05)")
    console.print(f"  -> {run_embedding_pipeline(settings)}")


@app.command("classify")
def classify() -> None:
    """Run resumable local Ollama structured JSON classification."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] classify (TICKET-05)")
    console.print(f"  -> {run_llm_classification(settings)}")


@app.command("analyze")
def analyze() -> None:
    """Compute anchor axes, UMAP+HDBSCAN clusters, convergent stats, and summary report."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] analyze (TICKET-05)")
    console.print(f"  -> {run_analysis_pipeline(settings)}")


@app.command("plot")
def plot() -> None:
    """Render publication-grade figures (01..06) in 300 DPI PNG and SVG."""
    settings = get_settings()
    console.print("[bold cyan]Stage:[/bold cyan] plot (TICKET-06)")
    console.print(f"  -> {render_all_figures(settings)}")


@app.command("all")
def run_all() -> None:
    """Execute the full end-to-end research pipeline."""
    fetch_macro()
    fetch_votes()
    fetch_corpus()
    embed()
    classify()
    analyze()
    plot()


if __name__ == "__main__":
    app()
