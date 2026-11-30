"""EuropeScope Open API client for Council alliances/votes & EP10 CSVs (TICKET-03)."""

from eu_interests.config import AppSettings


def fetch_votes_and_coalitions(settings: AppSettings) -> str:
    """Stub for EuropeScope voting & coalition ingestion (implemented in TICKET-03)."""
    return f"Stub ready (target dir: {settings.data_raw_dir})"
