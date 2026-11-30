"""PlenaryEP v2 streaming Zenodo zip sampler + schema_probe + EP/HF fallback (TICKET-04)."""

from __future__ import annotations

import io
import json
import logging
import random
import re
import time
import zipfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from eu_interests.config import TARGET_COUNTRIES, AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
    stream_download_atomic,
)
from eu_interests.schemas import CorpusDocument

logger = logging.getLogger(__name__)

ZENODO_PLENARYEP_URL = (
    "https://zenodo.org/api/records/24506727/files/plenaryep_26-10-20.jsonl.zip/content"
)
HF_EU_DEBATES_PARQUET_URL = (
    "https://huggingface.co/datasets/RJuro/eu_debates/resolve/main/train.parquet"
)
EP_API_SPEECHES_URL = "https://data.europarl.europa.eu/api/v2/speeches"

MIN_DATE_ISO = "2019-01-01"
MIN_WORD_COUNT = 80
RESERVOIR_PER_STRATUM = 25
MIN_TARGET_PER_COUNTRY = 80
MAX_TARGET_PER_COUNTRY = 100
_EP_API_THROTTLE_SECONDS = 0.65  # <= 500 req / 5 min (0.6s min interval)

DOMAIN_PATTERNS: dict[str, re.Pattern[str]] = {
    "tech_regulation_ai": re.compile(
        r"\b(?:artificial intelligence|digital\w*|cyber\w*|data act|gdpr|"
        r"platform\w*|semiconductor\w*|algorithm\w*|ai act|dma|dsa)\b",
        re.IGNORECASE,
    ),
    "migration_demography_identity": re.compile(
        r"\b(?:migration\w*|asylum|border\w*|schengen|frontex|refugee\w*|"
        r"demograph\w*|birth\w*|integration)\b",
        re.IGNORECASE,
    ),
    "economy_tax_competitiveness": re.compile(
        r"\b(?:tax\w*|corporate tax\w*|single market|competitiveness|budget\w*|"
        r"fiscal\w*|inflation\w*|subsid(?:y|ies|iz\w*|is\w*)|state aid|capital market\w*)\b",
        re.IGNORECASE,
    ),
    "sovereignty_institutions_foreign": re.compile(
        r"\b(?:sovereignty|strategic autonomy|china|chinese|united states|russia\w*|"
        r"defen[cs]e|treaty|treaties|veto\w*|subsidiarity|enlargement)\b",
        re.IGNORECASE,
    ),
}

_COUNTRY_ALIASES: dict[str, str] = {
    "FR": "FR",
    "FRA": "FR",
    "FRANCE": "FR",
    "FRENCH REPUBLIC": "FR",
    "IE": "IE",
    "IRL": "IE",
    "IRELAND": "IE",
    "REPUBLIC OF IRELAND": "IE",
    "BE": "BE",
    "BEL": "BE",
    "BELGIUM": "BE",
    "KINGDOM OF BELGIUM": "BE",
    "AT": "AT",
    "AUT": "AT",
    "AUSTRIA": "AT",
    "REPUBLIC OF AUSTRIA": "AT",
    "EE": "EE",
    "EST": "EE",
    "ESTONIA": "EE",
    "REPUBLIC OF ESTONIA": "EE",
}

_FIELD_CANDIDATES: dict[str, tuple[str, ...]] = {
    "doc_id": ("doc_id", "speech_id", "id", "uid"),
    "text": (
        "paragraphs_en",
        "text_en",
        "english_text",
        "translated_text",
        "text",
        "speech_text",
        "speech",
        "content",
        "body",
        "paragraphs",
    ),
    "country": (
        "country",
        "country_code",
        "mep_country",
        "country_iso",
        "country_name",
        "nationality",
        "country_of_representation",
    ),
    "date": ("date", "sitting_date", "debate_date", "speech_date", "created_at"),
    "title": ("title", "debate_title", "agenda_item", "debate", "topic", "subject"),
    "speaker": ("speaker", "mep_name", "speaker_name", "name", "author"),
    "political_group": (
        "political_group",
        "ep_group",
        "group",
        "group_short",
        "party_group",
        "party",
    ),
}


def normalize_country(raw_country: Any) -> str | None:
    """Normalize ISO-2, ISO-3, or English country names to FR, IE, BE, AT, EE."""
    if raw_country is None:
        return None
    if isinstance(raw_country, dict):
        for nested_key in ("code", "iso2", "iso3", "name", "country"):
            if nested_key in raw_country:
                resolved = normalize_country(raw_country[nested_key])
                if resolved is not None:
                    return resolved
        return None
    if isinstance(raw_country, (list, tuple)):
        for item in raw_country:
            resolved = normalize_country(item)
            if resolved is not None:
                return resolved
        return None
    cleaned = re.sub(r"\s+", " ", str(raw_country)).strip().upper()
    if not cleaned:
        return None
    if cleaned in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[cleaned]
    if cleaned.startswith("http"):
        tail = cleaned.rstrip("/").split("/")[-1]
        return _COUNTRY_ALIASES.get(tail)
    return None


def normalize_date(raw_date: Any) -> str | None:
    """Normalize date strings or timestamps into ISO-8601 YYYY-MM-DD."""
    if raw_date is None:
        return None
    text = str(raw_date).strip()
    if not text:
        return None

    iso_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[T\s].*)?$", text)
    if iso_match:
        candidate = f"{iso_match.group(1)}-{iso_match.group(2)}-{iso_match.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    for fmt in ("%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y", "%Y%m%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(text[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def classify_domain_hint(text: str, title: str | None = None) -> str | None:
    """Classify a text into one of the 4 research domains using keyword counts."""
    combined = f"{title or ''} {text}".strip()
    if not combined:
        return None
    best_domain: str | None = None
    best_hits = 0
    for domain, pattern in DOMAIN_PATTERNS.items():
        hits = len(pattern.findall(combined))
        if hits > best_hits:
            best_hits = hits
            best_domain = domain
    return best_domain


def schema_probe(sample_record: Mapping[str, Any]) -> dict[str, str]:
    """Inspect the first JSONL record, log actual keys, and return canonical field mapping."""
    actual_keys = list(sample_record.keys())
    lower_lookup = {str(k).lower(): str(k) for k in actual_keys}
    resolved: dict[str, str] = {}
    for canonical, candidates in _FIELD_CANDIDATES.items():
        for cand in candidates:
            if cand in sample_record:
                resolved[canonical] = cand
                break
            if cand.lower() in lower_lookup:
                resolved[canonical] = lower_lookup[cand.lower()]
                break

    logger.info(
        "PlenaryEP schema_probe keys=%s resolved=%s",
        actual_keys,
        resolved,
    )
    return resolved


def _extract_str(record: Mapping[str, Any], key: str | None) -> str | None:
    if not key:
        return None
    val = record.get(key)
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        parts = [re.sub(r"\s+", " ", str(item)).strip() for item in val if item is not None]
        joined = " ".join(p for p in parts if p)
        return joined or None
    cleaned = re.sub(r"\s+", " ", str(val)).strip()
    return cleaned or None


def _extract_speaker_meta(
    record: Mapping[str, Any],
    field_map: Mapping[str, str],
) -> tuple[Any, str | None, str | None]:
    """Extract (raw_country, speaker_name, political_group) from flat or nested PlenaryEP fields."""
    raw_country = record.get(field_map.get("country", "country"))
    speaker_val = record.get(field_map.get("speaker", "speaker"))
    speaker_name: str | None = None
    political_group = _extract_str(record, field_map.get("political_group"))

    speaker_dict: Mapping[str, Any] | None = None
    if isinstance(speaker_val, list) and speaker_val and isinstance(speaker_val[0], Mapping):
        speaker_dict = speaker_val[0]
    elif isinstance(speaker_val, Mapping):
        speaker_dict = speaker_val

    if speaker_dict is not None:
        if raw_country is None:
            raw_country = (
                speaker_dict.get("country")
                or speaker_dict.get("country_code")
                or speaker_dict.get("nationality")
            )
        raw_name = speaker_dict.get("speaker_name") or speaker_dict.get("name")
        if raw_name is not None:
            speaker_name = re.sub(r"\s+", " ", str(raw_name)).strip() or None
        if political_group is None:
            raw_group = (
                speaker_dict.get("group")
                or speaker_dict.get("group_code")
                or speaker_dict.get("party")
            )
            if raw_group is not None:
                political_group = re.sub(r"\s+", " ", str(raw_group)).strip() or None
    elif speaker_val is not None:
        speaker_name = re.sub(r"\s+", " ", str(speaker_val)).strip() or None

    return raw_country, speaker_name, political_group


def _build_corpus_document(
    record: Mapping[str, Any],
    field_map: Mapping[str, str],
    line_index: int,
) -> tuple[CorpusDocument, str | None] | None:
    raw_country, speaker, political_group = _extract_speaker_meta(record, field_map)
    country = normalize_country(raw_country)
    if country not in TARGET_COUNTRIES:
        return None

    date_iso = normalize_date(record.get(field_map.get("date", "date")))
    if date_iso is None or date_iso < MIN_DATE_ISO:
        return None

    text = _extract_str(record, field_map.get("text", "text"))
    if not text:
        return None

    word_count = len(text.split())
    if word_count < MIN_WORD_COUNT:
        return None

    title = _extract_str(record, field_map.get("title"))
    raw_doc_id = _extract_str(record, field_map.get("doc_id"))
    doc_id = raw_doc_id if raw_doc_id else f"ep_{country}_{date_iso}_{line_index}"
    if not doc_id.startswith("ep_"):
        doc_id = f"ep_{country}_{doc_id}"

    domain_hint = classify_domain_hint(text, title=title)
    doc = CorpusDocument(
        doc_id=doc_id,
        source="plenary_ep",
        country=country,
        date=date_iso,
        title=title,
        speaker=speaker,
        political_group=political_group,
        domain_hint=domain_hint,
        text=text,
        word_count=word_count,
    )
    return doc, domain_hint


def _reservoir_push(
    reservoir: list[CorpusDocument],
    seen_count: int,
    doc: CorpusDocument,
    capacity: int,
    rng: random.Random,
) -> int:
    """Algorithm R O(1)-memory reservoir sampling update; returns updated seen_count."""
    new_count = seen_count + 1
    if len(reservoir) < capacity:
        reservoir.append(doc)
    else:
        idx = rng.randrange(new_count)
        if idx < capacity:
            reservoir[idx] = doc
    return new_count


def _select_zip_jsonl_member(zf: zipfile.ZipFile) -> str:
    members = [
        name
        for name in zf.namelist()
        if not name.endswith("/") and not name.startswith("__MACOSX/")
    ]
    for ext in (".jsonl", ".ndjson", ".json"):
        for name in members:
            if name.lower().endswith(ext):
                return name
    if not members:
        raise ValueError("PlenaryEP zip archive contains no files")
    return members[0]


def sample_plenary_from_zip(
    zip_path: Path,
    *,
    random_seed: int = 42,
    per_stratum_capacity: int = RESERVOIR_PER_STRATUM,
) -> list[CorpusDocument]:
    """Stream lines from PlenaryEP zip without loading into RAM and reservoir-sample."""
    rng = random.Random(random_seed)
    strata_reservoirs: dict[tuple[str, str], list[CorpusDocument]] = {
        (country, domain): []
        for country in TARGET_COUNTRIES
        for domain in DOMAIN_PATTERNS
    }
    strata_counts: dict[tuple[str, str], int] = dict.fromkeys(strata_reservoirs, 0)
    fallback_reservoirs: dict[str, list[CorpusDocument]] = {c: [] for c in TARGET_COUNTRIES}
    fallback_counts: dict[str, int] = dict.fromkeys(TARGET_COUNTRIES, 0)

    field_map: dict[str, str] | None = None
    total_lines = 0
    invalid_json_lines = 0

    zf = zipfile.ZipFile(zip_path, "r")
    try:
        member_name = _select_zip_jsonl_member(zf)
        raw_stream = zf.open(member_name, "r")
        try:
            text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace")
            for line_idx, raw_line in enumerate(text_stream):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total_lines += 1
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    invalid_json_lines += 1
                    continue
                if not isinstance(record, dict):
                    continue

                if field_map is None:
                    field_map = schema_probe(record)

                parsed = _build_corpus_document(record, field_map, line_idx)
                if parsed is None:
                    continue
                doc, domain_hint = parsed

                if domain_hint is not None:
                    key = (doc.country, domain_hint)
                    strata_counts[key] = _reservoir_push(
                        strata_reservoirs[key],
                        strata_counts[key],
                        doc,
                        per_stratum_capacity,
                        rng,
                    )
                else:
                    fallback_counts[doc.country] = _reservoir_push(
                        fallback_reservoirs[doc.country],
                        fallback_counts[doc.country],
                        doc,
                        per_stratum_capacity,
                        rng,
                    )
        finally:
            raw_stream.close()
    finally:
        zf.close()

    if invalid_json_lines:
        logger.warning("Skipped %d malformed JSON lines in %s", invalid_json_lines, zip_path.name)
    logger.info(
        "Streamed %d lines from %s; stratum candidate counts=%s",
        total_lines,
        zip_path.name,
        strata_counts,
    )

    selected: list[CorpusDocument] = []
    seen_doc_ids: set[str] = set()
    for country in TARGET_COUNTRIES:
        country_docs: list[CorpusDocument] = []
        for domain in DOMAIN_PATTERNS:
            for doc in strata_reservoirs[(country, domain)]:
                if doc.doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc.doc_id)
                    country_docs.append(doc)
        if len(country_docs) < MIN_TARGET_PER_COUNTRY:
            needed = min(MIN_TARGET_PER_COUNTRY, MAX_TARGET_PER_COUNTRY) - len(country_docs)
            for doc in fallback_reservoirs[country]:
                if needed <= 0:
                    break
                if doc.doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc.doc_id)
                    country_docs.append(doc)
                    needed -= 1
        selected.extend(country_docs[:MAX_TARGET_PER_COUNTRY])

    return selected


def _fallback_hf_or_ep_api(
    client: httpx.Client,
    settings: AppSettings,
    *,
    force: bool,
) -> list[CorpusDocument]:
    """Documented fallback via HuggingFace RJuro/eu_debates or EP REST API v2."""
    parquet_path = settings.data_raw_dir / "eu_debates_train.parquet"
    try:
        stream_download_atomic(client, HF_EU_DEBATES_PARQUET_URL, parquet_path, force=force)
        import polars as pl

        df = pl.read_parquet(parquet_path)
        records = df.to_dicts()
        if records:
            field_map = schema_probe(records[0])
            rng = random.Random(settings.random_seed)
            strata: dict[tuple[str, str], list[CorpusDocument]] = {
                (c, d): [] for c in TARGET_COUNTRIES for d in DOMAIN_PATTERNS
            }
            counts: dict[tuple[str, str], int] = dict.fromkeys(strata, 0)
            for idx, rec in enumerate(records):
                parsed = _build_corpus_document(rec, field_map, idx)
                if parsed is None:
                    continue
                doc, domain = parsed
                if domain is not None:
                    counts[(doc.country, domain)] = _reservoir_push(
                        strata[(doc.country, domain)],
                        counts[(doc.country, domain)],
                        doc,
                        RESERVOIR_PER_STRATUM,
                        rng,
                    )
            docs = [doc for bucket in strata.values() for doc in bucket]
            if docs:
                return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("HuggingFace eu_debates fallback failed: %s", exc)

    # Secondary fallback: Official EP REST API v2 (<= 500 req / 5 min)
    docs: list[CorpusDocument] = []
    time.sleep(_EP_API_THROTTLE_SECONDS)
    resp = fetch_with_retry(
        client,
        "GET",
        EP_API_SPEECHES_URL,
        params={
            "sitting-date": "2025-01-21",
            "sitting-date-end": "2025-01-22",
            "include-output": "xml_fragment",
            "format": "application/ld+json",
            "limit": 50,
        },
    )
    payload = resp.json()
    items = payload.get("data", []) if isinstance(payload, dict) else []
    if items and isinstance(items[0], dict):
        field_map = schema_probe(items[0])
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            parsed = _build_corpus_document(item, field_map, idx)
            if parsed is not None:
                docs.append(parsed[0])
    return docs


def fetch_plenary_speeches(settings: AppSettings, force: bool = False) -> str:
    """Download PlenaryEP v2 zip via streaming, probe schema, and sample 400-500 speeches."""
    settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.data_raw_dir / "plenaryep_subset.jsonl"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        line_count = sum(1 for line in out_path.read_text(encoding="utf-8").splitlines() if line)
        return f"Cached PlenaryEP corpus ready ({line_count} speeches): {out_path}"

    zip_path = settings.data_raw_dir / "plenaryep_26-10-20.jsonl.zip"
    docs: list[CorpusDocument] = []
    source_used = "zenodo_plenaryep_v2"

    client = build_http_client(timeout=60.0, read_timeout=300.0)
    try:
        try:
            stream_download_atomic(client, ZENODO_PLENARYEP_URL, zip_path, force=force)
            docs = sample_plenary_from_zip(
                zip_path,
                random_seed=settings.random_seed,
                per_stratum_capacity=RESERVOIR_PER_STRATUM,
            )
        except (httpx.HTTPError, zipfile.BadZipFile, OSError) as exc:
            logger.warning("Zenodo PlenaryEP failed (%s); switching to fallback.", exc)
            source_used = "fallback_hf_or_ep_api"
            docs = _fallback_hf_or_ep_api(client, settings, force=force)
    finally:
        client.close()

    if not docs:
        raise RuntimeError("PlenaryEP ingestion produced 0 validated CorpusDocument records.")

    serialized_lines = [doc.model_dump_json() for doc in docs]
    atomic_write_text(out_path, "\n".join(serialized_lines) + "\n", encoding="utf-8")

    by_country: dict[str, int] = {}
    for doc in docs:
        by_country[doc.country] = by_country.get(doc.country, 0) + 1
    return (
        f"PlenaryEP corpus saved ({len(docs)} speeches via {source_used}, "
        f"by_country={by_country}): {out_path}"
    )
