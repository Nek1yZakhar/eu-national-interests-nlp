"""PlenaryEP v2 streaming Zenodo zip sampler + schema_probe (TICKET-04)."""

from eu_interests.config import AppSettings


def fetch_plenary_speeches(settings: AppSettings, force: bool = False) -> str:
    """Stub for PlenaryEP streaming corpus ingestion (implemented in TICKET-04)."""
    return f"Stub ready (target dir: {settings.data_raw_dir}, force={force})"
