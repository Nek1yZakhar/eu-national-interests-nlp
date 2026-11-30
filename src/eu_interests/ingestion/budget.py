"""EC Budget 2000-2025 Excel parser for Operating Budgetary Balance (TICKET-02)."""

from eu_interests.config import AppSettings


def fetch_ec_budget(settings: AppSettings, force: bool = False) -> str:
    """Stub for EC Budget Excel ingestion (implemented in TICKET-02)."""
    return f"Stub ready (target dir: {settings.data_raw_dir}, force={force})"
