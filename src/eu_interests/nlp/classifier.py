"""Structured JSON classifier via OpenRouter default or optional Ollama fallback (TICKET-05)."""

from eu_interests.config import AppSettings


def run_llm_classification(settings: AppSettings) -> str:
    """Stub for OpenRouter/Ollama DocumentAnnotation classification (implemented in TICKET-05)."""
    model = (
        settings.openrouter_model
        if settings.llm_provider == "openrouter"
        else settings.ollama_model
    )
    return (
        f"Stub ready (provider={settings.llm_provider}, model={model}, "
        f"cache={settings.data_processed_dir})"
    )
