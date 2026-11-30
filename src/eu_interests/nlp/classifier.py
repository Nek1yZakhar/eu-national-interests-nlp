"""Ollama structured JSON classifier with resumable JSONL output (TICKET-05)."""

from eu_interests.config import AppSettings


def run_llm_classification(settings: AppSettings) -> str:
    """Stub for Ollama DocumentAnnotation classification (implemented in TICKET-05)."""
    return f"Stub ready (model={settings.ollama_model}, cache={settings.data_processed_dir})"
