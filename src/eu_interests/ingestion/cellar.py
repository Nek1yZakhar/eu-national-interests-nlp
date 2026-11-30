"""EUR-Lex CELLAR SPARQL + XHTML Content Negotiation extractor (TICKET-04)."""

from __future__ import annotations

import json
import logging
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from eu_interests.config import AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_bytes,
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
)
from eu_interests.ingestion.plenary_ep import classify_domain_hint, normalize_date
from eu_interests.schemas import CorpusDocument

logger = logging.getLogger(__name__)

CELLAR_SPARQL_URL = "https://publications.europa.eu/webapi/rdf/sparql"
CELLAR_CELEX_URL = "https://publications.europa.eu/resource/celex/{celex}"

MIN_ACT_DATE = "2020-01-01"
MIN_WORD_COUNT = 80
TARGET_ACTS_MIN = 100
TARGET_ACTS_MAX = 120
DEFAULT_TARGET_ACTS = 115
POLITE_SLEEP_SECONDS = 0.2
TARGET_MIN_CHARS = 2500
TARGET_MAX_CHARS = 4000

CELLAR_SPARQL_QUERY = (
    "PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>\n"
    "SELECT DISTINCT ?celex ?date ?rt ?title WHERE {\n"
    "  ?work cdm:resource_legal_id_celex ?celex .\n"
    "  ?work cdm:work_date_document ?date .\n"
    "  ?work cdm:work_has_resource-type ?rt .\n"
    "  VALUES ?rt {\n"
    "    <http://publications.europa.eu/resource/authority/resource-type/REG>\n"
    "    <http://publications.europa.eu/resource/authority/resource-type/DIR>\n"
    "    <http://publications.europa.eu/resource/authority/resource-type/PROP_REG>\n"
    "    <http://publications.europa.eu/resource/authority/resource-type/PROP_DIR>\n"
    "    <http://publications.europa.eu/resource/authority/resource-type/COM_COMMUNICATION>\n"
    "  }\n"
    "  ?exp cdm:expression_belongs_to_work ?work .\n"
    "  ?exp cdm:expression_uses_language\n"
    "    <http://publications.europa.eu/resource/authority/language/ENG> .\n"
    "  ?exp cdm:expression_title ?title .\n"
    '  FILTER(?date >= "2020-01-01"^^xsd:date)\n'
    '  FILTER(REGEX(STR(?title), "artificial intelligence|digital|cyber|data act|'
    "platform|semiconductor|competitiveness|migration|asylum|border|taxation|"
    'corporate tax|strategic autonomy|industrial", "i"))\n'
    '  FILTER NOT EXISTS { ?work cdm:do_not_index "true"^^xsd:boolean }\n'
    "} ORDER BY DESC(?date)"
)

_OJ_BOILERPLATE_PREFIXES = (
    "official journal of the european union",
    "en ",
    "l series",
    "c series",
)


@dataclass(frozen=True)
class CellarCandidate:
    """Candidate legislative act returned by EUR-Lex CELLAR SPARQL."""

    celex: str
    date: str
    resource_type: str
    title: str


def parse_sparql_candidates(payload: dict[str, Any]) -> list[CellarCandidate]:
    """Parse deduplicated CELEX candidates with ISO-8601 dates >= 2020-01-01."""
    bindings = payload.get("results", {}).get("bindings", [])
    candidates: list[CellarCandidate] = []
    seen_celex: set[str] = set()

    for row in bindings:
        if not isinstance(row, dict):
            continue
        celex = str(row.get("celex", {}).get("value", "")).strip()
        if not celex or celex in seen_celex:
            continue
        date_iso = normalize_date(row.get("date", {}).get("value"))
        if date_iso is None or date_iso < MIN_ACT_DATE:
            continue
        rt_uri = str(row.get("rt", {}).get("value", "")).strip()
        resource_type = rt_uri.rsplit("/", 1)[-1] if rt_uri else ""
        title = re.sub(r"\s+", " ", str(row.get("title", {}).get("value", ""))).strip()
        seen_celex.add(celex)
        candidates.append(
            CellarCandidate(
                celex=celex,
                date=date_iso,
                resource_type=resource_type,
                title=title,
            )
        )
    return candidates


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _truncate_cleanly(text: str, max_chars: int = TARGET_MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    last_space = clipped.rfind(" ")
    if last_space > int(max_chars * 0.7):
        clipped = clipped[:last_space]
    return clipped.strip()


def _is_boilerplate_line(text: str) -> bool:
    lowered = text.lower().strip()
    if lowered in {"en", "l series", "c series"}:
        return True
    if any(lowered.startswith(prefix) for prefix in _OJ_BOILERPLATE_PREFIXES) and len(lowered) < 80:
        return True
    return bool(re.fullmatch(r"\d{4}/\d+", lowered))


def _collect_chunks_bounded(blocks: list[str], title: str | None) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    total_len = 0

    if title:
        clean_title = _clean_whitespace(title)
        if clean_title:
            parts.append(clean_title)
            seen.add(clean_title)
            total_len = len(clean_title)

    for block in blocks:
        cleaned = _clean_whitespace(block)
        if not cleaned or _is_boilerplate_line(cleaned) or cleaned in seen:
            continue
        seen.add(cleaned)
        projected = total_len + (1 if parts else 0) + len(cleaned)
        if projected > TARGET_MAX_CHARS and total_len >= TARGET_MIN_CHARS:
            break
        parts.append(cleaned)
        total_len = projected
        if total_len >= TARGET_MAX_CHARS:
            break

    return _truncate_cleanly(" ".join(parts), TARGET_MAX_CHARS)


def extract_cellar_text(
    xhtml: str,
    fallback_title: str | None = None,
) -> tuple[str | None, str]:
    """Extract clean title and preamble/recitals (2,500-4,000 chars) with <p> fallback."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(xhtml, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    extracted_title: str | None = None
    for selector in (".eli-main-title", ".oj-doc-ti", "h1", "title"):
        node = soup.select_one(selector)
        if node is not None:
            cand = _clean_whitespace(node.get_text(" ", strip=True))
            if cand and not _is_boilerplate_line(cand):
                extracted_title = cand
                break
    title = extracted_title or (_clean_whitespace(fallback_title) if fallback_title else None)

    # Primary extraction: preamble citations (pbl_, cit_) and recitals (rct_, .oj-recital)
    recital_blocks: list[str] = []
    for node in soup.find_all(["div", "p", "section"]):
        node_id = str(node.get("id") or "")
        classes = " ".join(str(c) for c in (node.get("class") or []))
        is_preamble_or_recital = (
            node_id.startswith(("pbl_", "cit_", "rct_"))
            or "recital" in classes.lower()
            or "preamble" in classes.lower()
        )
        if not is_preamble_or_recital:
            continue
        # For container divs like pbl_1 or rct_1, gather leaf paragraphs if present
        inner_ps = node.find_all("p")
        if inner_ps:
            for p_tag in inner_ps:
                txt = _clean_whitespace(p_tag.get_text(" ", strip=True))
                if txt:
                    recital_blocks.append(txt)
        else:
            txt = _clean_whitespace(node.get_text(" ", strip=True))
            if txt:
                recital_blocks.append(txt)

    primary_text = _collect_chunks_bounded(recital_blocks, title=title)
    if len(primary_text.split()) >= MIN_WORD_COUNT:
        return title, primary_text

    # Fallback: all <p> blocks inside document body
    p_blocks = [_clean_whitespace(p.get_text(" ", strip=True)) for p in soup.find_all("p")]
    fallback_text = _collect_chunks_bounded(p_blocks, title=title)
    if len(fallback_text.split()) >= MIN_WORD_COUNT:
        return title, fallback_text

    # Last-resort text extraction
    raw_text = _clean_whitespace(soup.get_text(" ", strip=True))
    combined = f"{title} {raw_text}".strip() if title and title not in raw_text else raw_text
    return title, _truncate_cleanly(combined, TARGET_MAX_CHARS)


def _safe_celex_filename(celex: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", celex) + ".xhtml"


def fetch_cellar_acts(settings: AppSettings, force: bool = False) -> str:
    """Query CELLAR SPARQL and fetch 100-120 English legislative acts via XHTML."""
    settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.data_raw_dir / "cellar_acts.jsonl"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        line_count = sum(1 for line in out_path.read_text(encoding="utf-8").splitlines() if line)
        return f"Cached CELLAR corpus ready ({line_count} acts): {out_path}"

    cellar_dir = settings.data_raw_dir / "cellar"
    acts_dir = cellar_dir / "acts"
    sparql_cache_path = cellar_dir / "sparql_candidates.json"
    cellar_dir.mkdir(parents=True, exist_ok=True)
    acts_dir.mkdir(parents=True, exist_ok=True)

    docs: list[CorpusDocument] = []
    skipped_404_406 = 0
    skipped_non_html = 0
    skipped_short = 0

    client = build_http_client(timeout=30.0, read_timeout=60.0)
    try:
        if sparql_cache_path.exists() and sparql_cache_path.stat().st_size > 0 and not force:
            sparql_payload = json.loads(sparql_cache_path.read_text(encoding="utf-8"))
        else:
            resp = fetch_with_retry(
                client,
                "POST",
                CELLAR_SPARQL_URL,
                data={"query": CELLAR_SPARQL_QUERY},
                headers={"Accept": "application/sparql-results+json"},
            )
            atomic_write_bytes(sparql_cache_path, resp.content)
            sparql_payload = resp.json()

        candidates = parse_sparql_candidates(sparql_payload)
        logger.info("CELLAR SPARQL returned %d unique candidates", len(candidates))

        for candidate in candidates:
            if len(docs) >= DEFAULT_TARGET_ACTS:
                break

            act_cache_path: Path = acts_dir / _safe_celex_filename(candidate.celex)
            xhtml: str | None = None

            if act_cache_path.exists() and act_cache_path.stat().st_size > 0 and not force:
                cached_text = act_cache_path.read_text(encoding="utf-8", errors="replace")
                if cached_text.lstrip().startswith("%PDF"):
                    skipped_non_html += 1
                    logger.warning("Skipping cached PDF-only CELEX %s", candidate.celex)
                    continue
                xhtml = cached_text
            else:
                time.sleep(POLITE_SLEEP_SECONDS)
                url = CELLAR_CELEX_URL.format(celex=candidate.celex)
                try:
                    resp = fetch_with_retry(
                        client,
                        "GET",
                        url,
                        headers={
                            "Accept": "application/xhtml+xml",
                            "Accept-Language": "eng",
                        },
                    )
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if status in (404, 406, 410):
                        skipped_404_406 += 1
                        logger.warning(
                            "Skipping CELEX %s due to HTTP %d", candidate.celex, status
                        )
                        continue
                    logger.warning(
                        "Skipping CELEX %s due to unexpected HTTP %d", candidate.celex, status
                    )
                    continue

                content_type = resp.headers.get("content-type", "").lower()
                if "pdf" in content_type or (
                    "html" not in content_type and "xml" not in content_type
                ):
                    skipped_non_html += 1
                    logger.warning(
                        "Skipping non-XHTML CELEX %s (content-type=%s)",
                        candidate.celex,
                        content_type or "unknown",
                    )
                    continue
                if resp.content.lstrip().startswith(b"%PDF"):
                    skipped_non_html += 1
                    logger.warning("Skipping PDF payload for CELEX %s", candidate.celex)
                    continue

                xhtml = resp.text
                atomic_write_text(act_cache_path, xhtml, encoding="utf-8")

            title, extracted_text = extract_cellar_text(xhtml, fallback_title=candidate.title)
            word_count = len(extracted_text.split())
            if word_count < MIN_WORD_COUNT:
                skipped_short += 1
                logger.warning(
                    "Skipping short CELEX %s (%d words < %d)",
                    candidate.celex,
                    word_count,
                    MIN_WORD_COUNT,
                )
                continue

            doc = CorpusDocument(
                doc_id=f"cellar_{candidate.celex}",
                source="cellar_eu_law",
                country="EU27_2020",
                date=candidate.date,
                title=title,
                speaker=None,
                political_group=None,
                domain_hint=classify_domain_hint(extracted_text, title=title),
                text=extracted_text,
                word_count=word_count,
            )
            docs.append(doc)
    finally:
        client.close()

    if len(docs) < TARGET_ACTS_MIN:
        logger.warning(
            "Collected %d CELLAR acts (< %d min). Skipped 404/406=%d, non_html=%d, short=%d",
            len(docs),
            TARGET_ACTS_MIN,
            skipped_404_406,
            skipped_non_html,
            skipped_short,
        )
    if not docs:
        raise RuntimeError("CELLAR ingestion produced 0 validated CorpusDocument records.")

    docs = docs[:TARGET_ACTS_MAX]
    serialized_lines = [doc.model_dump_json() for doc in docs]
    atomic_write_text(out_path, "\n".join(serialized_lines) + "\n", encoding="utf-8")

    return (
        f"CELLAR corpus saved ({len(docs)} acts, skipped 404/406={skipped_404_406}, "
        f"non_html={skipped_non_html}, short={skipped_short}): {out_path}"
    )
