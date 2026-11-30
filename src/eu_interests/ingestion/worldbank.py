"""World Bank API v2 fetcher for 5 macro/tech/fertility indicators (TICKET-02)."""

import json
import math
from pathlib import Path
from typing import Any

import polars as pl

from eu_interests.config import WORLDBANK_TO_GEO, AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
)

WORLDBANK_BASE_URL = "https://api.worldbank.org/v2"
WORLDBANK_COUNTRIES = "FRA;IRL;BEL;AUT;EST;EUU;USA;CHN;RUS"
WORLDBANK_DATE_RANGE = "2010:2025"
WORLDBANK_PER_PAGE = 500

WORLDBANK_INDICATORS: tuple[str, ...] = (
    "GB.XPD.RSDV.GD.ZS",
    "SP.DYN.TFRT.IN",
    "IP.PAT.RESD",
    "TX.VAL.TECH.MF.ZS",
    "NY.GDP.PCAP.CD",
)


def validate_worldbank_payload(
    payload: Any,
    indicator: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a World Bank API v2 response and detect HTTP-200 error payloads."""
    if not isinstance(payload, list) or not payload:
        raise ValueError(
            f"Unexpected World Bank payload structure for {indicator}: {type(payload).__name__}"
        )

    first = payload[0]
    if isinstance(first, dict) and "message" in first:
        raise ValueError(f"World Bank API error for {indicator}: {first['message']}")

    if len(payload) < 2 or not isinstance(first, dict) or not isinstance(payload[1], list):
        raise ValueError(f"Malformed World Bank data envelope for {indicator}")

    return first, payload[1]


def parse_worldbank_records(
    records: list[dict[str, Any]],
    *,
    default_indicator: str,
) -> list[dict[str, Any]]:
    """Normalize World Bank records, mapping ISO-3 codes and dropping null values."""
    normalized: list[dict[str, Any]] = []
    for rec in records:
        raw_val = rec.get("value")
        if raw_val is None:
            continue
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric_val):
            continue

        iso3 = str(rec.get("countryiso3code") or "").strip()
        if iso3 not in WORLDBANK_TO_GEO:
            continue

        raw_date = rec.get("date")
        if raw_date is None:
            continue
        try:
            year = int(str(raw_date).strip())
        except ValueError:
            continue

        ind_obj = rec.get("indicator")
        ind_id = (
            str(ind_obj.get("id") or default_indicator)
            if isinstance(ind_obj, dict)
            else default_indicator
        )

        normalized.append(
            {
                "country_iso3": iso3,
                "geo": WORLDBANK_TO_GEO[iso3],
                "year": year,
                "indicator": ind_id,
                "value": numeric_val,
            }
        )
    return normalized


def _load_or_fetch_indicator(
    indicator: str,
    cache_dir: Path,
    *,
    force: bool,
    client_box: list[Any],
) -> list[dict[str, Any]]:
    """Load cached World Bank JSON or fetch all pages atomically from API v2."""
    cache_path = cache_dir / f"{indicator}.json"
    if cache_path.exists() and cache_path.stat().st_size > 0 and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        _, records = validate_worldbank_payload(cached, indicator)
        return records

    if not client_box:
        client_box.append(build_http_client())
    client = client_box[0]

    url = f"{WORLDBANK_BASE_URL}/country/{WORLDBANK_COUNTRIES}/indicator/{indicator}"
    all_records: list[dict[str, Any]] = []
    page = 1
    total_pages = 1
    first_meta: dict[str, Any] = {}

    while page <= total_pages:
        response = fetch_with_retry(
            client,
            "GET",
            url,
            params={
                "format": "json",
                "date": WORLDBANK_DATE_RANGE,
                "per_page": WORLDBANK_PER_PAGE,
                "page": page,
            },
        )
        payload = response.json()
        meta, page_records = validate_worldbank_payload(payload, indicator)
        if page == 1:
            first_meta = dict(meta)
        total_pages = max(1, int(meta.get("pages", 1)))
        all_records.extend(page_records)
        page += 1

    merged_meta = {**first_meta, "page": 1, "pages": 1, "total": len(all_records)}
    atomic_write_text(
        cache_path,
        json.dumps([merged_meta, all_records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return all_records


def fetch_worldbank_indicators(settings: AppSettings, force: bool = False) -> str:
    """Fetch, cache, and normalize 5 World Bank indicators into worldbank_indicators.csv."""
    cache_dir = settings.data_raw_dir / "worldbank"
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings.tables_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    client_box: list[Any] = []
    try:
        for indicator in WORLDBANK_INDICATORS:
            records = _load_or_fetch_indicator(
                indicator,
                cache_dir,
                force=force,
                client_box=client_box,
            )
            rows.extend(parse_worldbank_records(records, default_indicator=indicator))
    finally:
        if client_box:
            client_box[0].close()

    df = (
        pl.DataFrame(
            rows,
            schema={
                "country_iso3": pl.String,
                "geo": pl.String,
                "year": pl.Int64,
                "indicator": pl.String,
                "value": pl.Float64,
            },
        )
        .sort(["indicator", "geo", "year"])
    )

    out_path = settings.tables_dir / "worldbank_indicators.csv"
    atomic_write_text(out_path, df.write_csv(), encoding="utf-8")

    return f"World Bank: {df.height} rows -> {out_path.name} (force={force})"
