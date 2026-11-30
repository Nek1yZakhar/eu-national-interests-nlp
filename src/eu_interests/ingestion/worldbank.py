"""World Bank API v2 fetcher for 5 macro/tech/fertility indicators (TICKET-02)."""

from eu_interests.config import AppSettings


def fetch_worldbank_indicators(settings: AppSettings, force: bool = False) -> str:
    """Stub for World Bank ingestion (implemented in TICKET-02)."""
    return f"Stub ready (target dir: {settings.data_raw_dir}, force={force})"
