"""Structured JSON classifier via OpenRouter default or optional Ollama fallback (TICKET-05)."""

import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from eu_interests.config import AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
)
from eu_interests.nlp.embedder import load_corpus_documents
from eu_interests.schemas import AnnotationRecord, CorpusDocument, DocumentAnnotation

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 3500
MAX_CORRECTIVE_RETRIES = 2

_SYSTEM_PROMPT = (
    "You are a political science research assistant annotating European Union parliamentary "
    "speeches and EU legislative acts. Return ONLY a single valid JSON object (no markdown, "
    "no prose) matching this exact schema:\n"
    "{\n"
    '  "primary_domain": one of ["tech_regulation_ai", "economy_tax_competitiveness", '
    '"migration_demography_identity", "sovereignty_institutions_foreign", "other"],\n'
    '  "regulatory_vs_innovation_score": float in [-1.0, 1.0] '
    "(+1 = strict regulatory control/compliance, -1 = deregulation/market growth),\n"
    '  "sovereignty_vs_supranational_score": float in [-1.0, 1.0] '
    "(+1 = supranational federalism/EU integration, -1 = national sovereignty/veto),\n"
    '  "migration_identity_stance": one of ["restrictive_identity", '
    '"security_border_control", "economic_integration", "humanitarian_open", "not_applicable"],\n'
    '  "us_tech_dependency_frame": one of ["warns_us_dependency", "promotes_eu_autonomy", '
    '"favorable_to_us_capital", "not_applicable"],\n'
    '  "evidence_quote": verbatim substring from the document text, strictly <= 250 characters,\n'
    '  "confidence": float in [0.0, 1.0]\n'
    "}"
)


def strip_markdown_fences(raw_text: str) -> str:
    """Remove leading/trailing markdown code fences such as ```json ... ```."""
    cleaned = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json|JSON)?\s*\n?(.*?)\n?```$",
        cleaned,
        flags=re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def parse_document_annotation(raw_text: str) -> DocumentAnnotation:
    """Strip markdown fences and validate raw LLM output against DocumentAnnotation."""
    cleaned = strip_markdown_fences(raw_text)
    return DocumentAnnotation.model_validate_json(cleaned)


def build_classification_messages(doc: CorpusDocument) -> list[dict[str, str]]:
    """Build user/system messages with text truncated to MAX_TEXT_CHARS (3500)."""
    truncated_text = doc.text[:MAX_TEXT_CHARS]
    user_content = (
        f"Document ID: {doc.doc_id}\n"
        f"Source: {doc.source}\n"
        f"Country: {doc.country}\n"
        f"Date: {doc.date}\n"
        f"Title: {doc.title or 'N/A'}\n\n"
        f"Text (truncated to {MAX_TEXT_CHARS} chars):\n{truncated_text}"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_openrouter_payload(model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    """Build OpenRouter chat/completions payload with model-specific reasoning flags."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
    }
    if model == "nvidia/nemotron-3.5-super-vl:free":
        payload["reasoning"] = {"enabled": False}
    elif model == "baidu/ernie-5.5-flash-preview:free":
        payload["reasoning"] = {"effort": "none"}
    return payload


def _extract_openrouter_content(data: dict[str, Any]) -> str:
    """Extract assistant message text from an OpenAI-compatible chat completion response."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenRouter response missing non-empty 'choices'.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise ValueError("OpenRouter response missing 'message'.")
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("text")
        ]
        joined = "".join(parts).strip()
        if joined:
            return joined
    raise ValueError("OpenRouter response contained empty message content.")


def load_resumable_annotations(jsonl_path: Path) -> dict[str, AnnotationRecord]:
    """Load existing AnnotationRecord lines, safely ignoring a corrupted trailing line."""
    records: dict[str, AnnotationRecord] = {}
    if not jsonl_path.exists():
        return records

    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    non_empty = [line.strip() for line in raw_lines if line.strip()]
    had_corrupted_last_line = False

    for idx, line in enumerate(non_empty):
        is_last = idx == len(non_empty) - 1
        try:
            record = AnnotationRecord.model_validate_json(line)
            records[record.doc_id] = record
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            if is_last:
                had_corrupted_last_line = True
                logger.warning(
                    "Ignoring corrupted trailing line in %s during resume: %s",
                    jsonl_path,
                    exc,
                )
            else:
                raise ValueError(
                    f"Corrupted non-trailing line {idx + 1} in {jsonl_path}: {exc}"
                ) from exc

    if had_corrupted_last_line:
        clean_payload = "".join(f"{rec.model_dump_json()}\n" for rec in records.values())
        atomic_write_text(jsonl_path, clean_payload)

    return records


def _load_failed_ids(failed_path: Path) -> set[str]:
    """Read already-recorded failed doc_ids so retries don't duplicate entries."""
    if not failed_path.exists():
        return set()
    return {
        line.strip()
        for line in failed_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _call_openrouter_with_fallbacks(
    client: httpx.Client,
    settings: AppSettings,
    messages: list[dict[str, str]],
) -> tuple[str, str]:
    """Call OpenRouter primary model with automatic fallback across :free fallback models."""
    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key.strip()}",
        "Content-Type": "application/json",
    }
    models = [settings.openrouter_model, *settings.openrouter_fallback_models]
    last_exc: Exception | None = None

    for model in models:
        payload = build_openrouter_payload(model, messages)
        try:
            response = fetch_with_retry(
                client,
                "POST",
                url,
                headers=headers,
                json=payload,
                max_attempts=3,
            )
            content = _extract_openrouter_content(response.json())
            return content, model
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise
            last_exc = exc
            logger.warning(
                "OpenRouter model %s failed with HTTP %s; trying fallback if available.",
                model,
                exc.response.status_code,
            )
        except (httpx.TransportError, ValueError) as exc:
            last_exc = exc
            logger.warning(
                "OpenRouter model %s failed (%s); trying fallback if available.",
                model,
                type(exc).__name__,
            )

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No OpenRouter models configured.")  # pragma: no cover


def _call_ollama(
    client: httpx.Client,
    settings: AppSettings,
    messages: list[dict[str, str]],
) -> tuple[str, str]:
    """Call local Ollama /api/chat endpoint with JSON format."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 1200},
    }
    response = fetch_with_retry(client, "POST", url, json=payload, max_attempts=3)
    data = response.json()
    message = data.get("message") if isinstance(data, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama response contained empty message content.")
    return content, settings.ollama_model


def classify_single_document(
    client: httpx.Client,
    settings: AppSettings,
    doc: CorpusDocument,
) -> AnnotationRecord:
    """Classify one CorpusDocument with up to 2 corrective retries on JSON/Pydantic errors."""
    messages = build_classification_messages(doc)
    last_error: Exception | None = None

    for attempt in range(MAX_CORRECTIVE_RETRIES + 1):
        if settings.llm_provider == "openrouter":
            raw_content, _used_model = _call_openrouter_with_fallbacks(client, settings, messages)
        else:
            raw_content, _used_model = _call_ollama(client, settings, messages)

        try:
            annotation = parse_document_annotation(raw_content)
            return AnnotationRecord(doc_id=doc.doc_id, **annotation.model_dump())
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < MAX_CORRECTIVE_RETRIES:
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw_content},
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON output failed validation with this error:\n"
                            f"{exc}\n\n"
                            "Return ONLY a corrected JSON object strictly matching the schema, "
                            "ensuring evidence_quote is <= 250 characters verbatim from the text "
                            "and scores are within [-1.0, 1.0]."
                        ),
                    },
                ]

    raise ValueError(
        f"Exhausted {MAX_CORRECTIVE_RETRIES} corrective retries for {doc.doc_id}: {last_error}"
    )


def run_llm_classification(
    settings: AppSettings,
    *,
    client: httpx.Client | None = None,
) -> str:
    """Run crash-resumable LLM classification over all corpus documents."""
    if settings.llm_provider == "openrouter" and not settings.openrouter_api_key.strip():
        raise ValueError(
            "OPENROUTER_API_KEY is empty. Set it in .env or switch LLM_PROVIDER=ollama."
        )

    documents = load_corpus_documents(settings)
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = settings.data_processed_dir / "llm_annotations_raw.jsonl"
    failed_path = settings.data_processed_dir / "llm_failed_ids.txt"

    existing = load_resumable_annotations(jsonl_path)
    failed_ids = _load_failed_ids(failed_path)
    pending_docs = [doc for doc in documents if doc.doc_id not in existing]

    newly_classified = 0
    newly_failed = 0

    if pending_docs:
        owns_client = client is None
        active_client = (
            client
            if client is not None
            else build_http_client(timeout=60.0, read_timeout=120.0)
        )
        try:
            if (
                jsonl_path.exists()
                and jsonl_path.stat().st_size > 0
                and not jsonl_path.read_bytes().endswith(b"\n")
            ):
                with open(jsonl_path, "a", encoding="utf-8") as nl_handle:
                    nl_handle.write("\n")
            with (
                open(jsonl_path, "a", encoding="utf-8") as out_handle,
                open(failed_path, "a", encoding="utf-8") as err_handle,
            ):
                for doc in pending_docs:
                    try:
                        record = classify_single_document(active_client, settings, doc)
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in (401, 403):
                            raise
                        logger.warning("Classification failed for %s: %s", doc.doc_id, exc)
                        if doc.doc_id not in failed_ids:
                            err_handle.write(f"{doc.doc_id}\n")
                            err_handle.flush()
                            failed_ids.add(doc.doc_id)
                        newly_failed += 1
                    except Exception as exc:
                        logger.warning("Classification failed for %s: %s", doc.doc_id, exc)
                        if doc.doc_id not in failed_ids:
                            err_handle.write(f"{doc.doc_id}\n")
                            err_handle.flush()
                            failed_ids.add(doc.doc_id)
                        newly_failed += 1
                    else:
                        out_handle.write(f"{record.model_dump_json()}\n")
                        out_handle.flush()
                        existing[record.doc_id] = record
                        newly_classified += 1
        finally:
            if owns_client:
                active_client.close()

    model_name = (
        settings.openrouter_model
        if settings.llm_provider == "openrouter"
        else settings.ollama_model
    )
    return (
        f"Classified {len(existing)}/{len(documents)} docs "
        f"(new={newly_classified}, failed_this_run={newly_failed}, model={model_name}) "
        f"-> {jsonl_path}"
    )
