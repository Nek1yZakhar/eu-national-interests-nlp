"""EUR-Lex CELLAR SPARQL + XHTML Content Negotiation extractor (TICKET-04)."""

from eu_interests.config import AppSettings


def fetch_cellar_acts(settings: AppSettings, force: bool = False) -> str:
    """Stub for EUR-Lex CELLAR legislation ingestion (implemented in TICKET-04)."""
    return f"Stub ready (target dir: {settings.data_raw_dir}, force={force})"
