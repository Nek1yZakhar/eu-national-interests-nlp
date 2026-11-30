"""EuropeScope Open API + EP10 ingestion, QMV weights, and Agreement Index (TICKET-03)."""

import contextlib
import csv
import gzip
import io
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from eu_interests.config import EU27_COUNTRIES, EUROSTAT_GEO_MAP, AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
    stream_download_atomic,
)

EUROPESCOPE_BASE_URL = "https://api.europescope.eu"
EP10_START_DATE = "2024-07-16"
HOWTHEYVOTE_LATEST_RELEASE_URL = (
    "https://api.github.com/repos/HowTheyVote/data/releases/latest"
)
OPENRCV_VOTES_URL = "https://openrcv.eu/daten/votes.csv"
OPENRCV_MEMBER_VOTES_URL = "https://openrcv.eu/daten/member_votes.csv"

COUNCIL_PAGE_LIMIT = 100
COUNCIL_THROTTLE_SECONDS = 0.05
QMV_MIN_STATES = math.ceil(0.55 * len(EU27_COUNTRIES))  # 15 of 27
QMV_MIN_POP_PCT = 65.0

EU27_SET: frozenset[str] = frozenset(EU27_COUNTRIES)

ISO3_TO_EU27: dict[str, str] = {
    "AUT": "AT",
    "BEL": "BE",
    "BGR": "BG",
    "CYP": "CY",
    "CZE": "CZ",
    "DEU": "DE",
    "DNK": "DK",
    "EST": "EE",
    "ESP": "ES",
    "FIN": "FI",
    "FRA": "FR",
    "GRC": "GR",
    "HRV": "HR",
    "HUN": "HU",
    "IRL": "IE",
    "ITA": "IT",
    "LTU": "LT",
    "LUX": "LU",
    "LVA": "LV",
    "MLT": "MT",
    "NLD": "NL",
    "POL": "PL",
    "PRT": "PT",
    "ROU": "RO",
    "SWE": "SE",
    "SVN": "SI",
    "SVK": "SK",
}

NAME_TO_EU27: dict[str, str] = {
    "austria": "AT",
    "belgium": "BE",
    "bulgaria": "BG",
    "cyprus": "CY",
    "czechia": "CZ",
    "czech republic": "CZ",
    "germany": "DE",
    "denmark": "DK",
    "estonia": "EE",
    "spain": "ES",
    "finland": "FI",
    "france": "FR",
    "greece": "GR",
    "croatia": "HR",
    "hungary": "HU",
    "ireland": "IE",
    "italy": "IT",
    "lithuania": "LT",
    "luxembourg": "LU",
    "latvia": "LV",
    "malta": "MT",
    "netherlands": "NL",
    "the netherlands": "NL",
    "poland": "PL",
    "portugal": "PT",
    "romania": "RO",
    "sweden": "SE",
    "slovenia": "SI",
    "slovakia": "SK",
}

_POSITION_YES: frozenset[str] = frozenset({"F", "FOR", "Y", "YES", "+"})
_POSITION_NO: frozenset[str] = frozenset({"N", "AGAINST", "NO", "-"})
_POSITION_ABSTAIN: frozenset[str] = frozenset({"A", "ABSTENTION", "ABSTAIN", "0"})


def normalize_country_code(
    raw_code: str | None,
    country_lookup: Mapping[str, str] | None = None,
) -> str | None:
    """Normalize ISO-2 (`EL` -> `GR`), ISO-3, or English country names to EU-27 ISO-2."""
    if raw_code is None:
        return None
    cleaned = raw_code.strip()
    if not cleaned:
        return None

    upper = cleaned.upper()
    mapped = EUROSTAT_GEO_MAP.get(upper, upper)
    if mapped in EU27_SET:
        return mapped
    if upper in ISO3_TO_EU27:
        return ISO3_TO_EU27[upper]

    if country_lookup:
        for key in (cleaned, upper, cleaned.lower()):
            if key in country_lookup:
                candidate = EUROSTAT_GEO_MAP.get(country_lookup[key], country_lookup[key])
                if candidate in EU27_SET:
                    return candidate

    lower = cleaned.lower()
    if lower in NAME_TO_EU27:
        return NAME_TO_EU27[lower]

    return mapped


def build_country_lookup(countries_csv_text: str | None) -> tuple[dict[str, str], dict[str, int]]:
    """Parse countries.csv (EuropeScope or HowTheyVote) into alias->ISO2 and mep_counts."""
    alias_map: dict[str, str] = {}
    mep_counts: dict[str, int] = {}
    if not countries_csv_text:
        return alias_map, mep_counts

    reader = csv.DictReader(io.StringIO(countries_csv_text))
    for row in reader:
        raw_code = (row.get("code") or "").strip()
        iso2_raw = (row.get("iso_alpha_2") or "").strip()
        name_raw = (row.get("name_en") or row.get("label") or "").strip()

        canonical = (
            normalize_country_code(iso2_raw)
            if iso2_raw
            else normalize_country_code(raw_code)
        )
        if canonical is None and name_raw:
            canonical = normalize_country_code(name_raw)
        if canonical is None or canonical not in EU27_SET:
            continue

        if raw_code:
            alias_map[raw_code] = canonical
            alias_map[raw_code.upper()] = canonical
        if iso2_raw:
            alias_map[iso2_raw] = canonical
            alias_map[iso2_raw.upper()] = canonical
        if name_raw:
            alias_map[name_raw] = canonical
            alias_map[name_raw.lower()] = canonical

        raw_meps = row.get("current_meps")
        if raw_meps is not None and str(raw_meps).strip():
            with contextlib.suppress(ValueError):
                mep_counts[canonical] = int(float(str(raw_meps).strip()))

    return alias_map, mep_counts


def compute_qmv_weights(population_source: Path | pl.DataFrame) -> dict[str, float]:
    """Compute Article 16(4) TEU QMV population share (%) on latest complete EU-27 year."""
    if isinstance(population_source, Path):
        if not population_source.exists():
            raise FileNotFoundError(
                "Run 'eu-interests fetch-macro' first to generate eurostat_eu27_population.csv"
            )
        pop_df = pl.read_csv(population_source)
    else:
        pop_df = population_source

    if pop_df.is_empty():
        raise ValueError("eurostat_eu27_population.csv is empty; cannot compute QMV weights.")

    required_cols = {"geo", "time", "population"}
    missing_cols = required_cols - set(pop_df.columns)
    if missing_cols:
        raise ValueError(
            f"eurostat_eu27_population.csv missing required columns: {sorted(missing_cols)}"
        )

    by_year: dict[str, dict[str, float]] = defaultdict(dict)
    for row in pop_df.iter_rows(named=True):
        geo = normalize_country_code(str(row["geo"]) if row["geo"] is not None else None)
        if geo not in EU27_SET:
            continue
        raw_time = row["time"]
        raw_pop = row["population"]
        if raw_time is None or raw_pop is None:
            continue
        time_key = str(raw_time).strip()
        if not time_key:
            continue
        try:
            pop_val = float(raw_pop)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pop_val):
            continue
        by_year[time_key][geo] = pop_val

    def _year_sort_key(year_str: str) -> tuple[int, str]:
        return (int(year_str) if year_str.isdigit() else -1, year_str)

    selected_year: str | None = None
    for year in sorted(by_year.keys(), key=_year_sort_key, reverse=True):
        if set(by_year[year].keys()) == EU27_SET:
            selected_year = year
            break

    if selected_year is None:
        raise ValueError(
            "No complete year with all 27 EU27_COUNTRIES found in eurostat_eu27_population.csv"
        )

    year_pops = by_year[selected_year]
    if any(val < 0 for val in year_pops.values()):
        raise ValueError(f"Negative population encountered in year {selected_year}")

    total_pop = sum(year_pops.values())
    if total_pop <= 0:
        raise ValueError(
            f"Total EU-27 population must be > 0 for QMV calculation (got {total_pop})"
        )

    return {geo: (year_pops[geo] / total_pop) * 100.0 for geo in EU27_COUNTRIES}


def agreement_index_for_counts(yes: int, no: int, abstain: int) -> float | None:
    """Compute Hix Agreement Index for a single vote; return None when Y + N + A == 0."""
    total = yes + no + abstain
    if total <= 0:
        return None
    majority = max(yes, no, abstain)
    return (majority - 0.5 * (total - majority)) / total


def compute_agreement_index(
    positions: Iterable[Mapping[str, Any]],
    *,
    country_lookup: Mapping[str, str] | None = None,
    mep_counts_by_geo: Mapping[str, int] | None = None,
    min_date: str | None = EP10_START_DATE,
) -> list[dict[str, Any]]:
    """Compute per-country mean EP10 Agreement Index across roll-call votes."""
    vote_counts: dict[str, dict[str, list[int]]] = defaultdict(dict)
    observed_meps: dict[str, set[str]] = defaultdict(set)

    for row in positions:
        vote_date = str(row.get("vote_date") or row.get("date") or "").strip()
        if min_date and vote_date and vote_date[:10] < min_date:
            continue

        raw_geo = row.get("country_code") or row.get("country") or row.get("geo")
        geo = normalize_country_code(
            str(raw_geo) if raw_geo is not None else None,
            country_lookup=country_lookup,
        )
        if geo not in EU27_SET:
            continue

        vote_id = str(row.get("vote_id") or row.get("id") or "").strip()
        if not vote_id:
            continue

        member_id = str(row.get("member_id") or row.get("full_name") or "").strip()
        if member_id:
            observed_meps[geo].add(member_id)

        pos = str(row.get("position") or "").strip().upper()
        counts = vote_counts[geo].get(vote_id)
        if counts is None:
            counts = [0, 0, 0]
            vote_counts[geo][vote_id] = counts

        if pos in _POSITION_YES:
            counts[0] += 1
        elif pos in _POSITION_NO:
            counts[1] += 1
        elif pos in _POSITION_ABSTAIN:
            counts[2] += 1

    results: list[dict[str, Any]] = []
    for geo in sorted(EU27_COUNTRIES):
        per_vote = vote_counts.get(geo)
        if not per_vote:
            continue
        ai_values: list[float] = []
        for yes, no, abstain in per_vote.values():
            ai = agreement_index_for_counts(yes, no, abstain)
            if ai is not None:
                ai_values.append(ai)
        if not ai_values:
            continue

        mep_count = (
            mep_counts_by_geo[geo]
            if mep_counts_by_geo and geo in mep_counts_by_geo
            else len(observed_meps.get(geo, set()))
        )
        results.append(
            {
                "geo": geo,
                "mep_count": int(mep_count),
                "votes_analyzed": len(ai_values),
                "mean_agreement_index": round(sum(ai_values) / len(ai_values), 6),
            }
        )

    return results


def parse_council_alliances(
    alliances_payload: Mapping[str, Any],
    *,
    country_lookup: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Parse `/v1/council/alliances` payload into normalized unique EU-27 pairs."""
    edges = alliances_payload.get("edges") or []
    deduped: dict[tuple[str, str], dict[str, Any]] = {}

    for edge in edges:
        raw_a = edge.get("country_a") or edge.get("source")
        raw_b = edge.get("country_b") or edge.get("target")
        geo_a = normalize_country_code(
            str(raw_a) if raw_a is not None else None,
            country_lookup=country_lookup,
        )
        geo_b = normalize_country_code(
            str(raw_b) if raw_b is not None else None,
            country_lookup=country_lookup,
        )
        if geo_a not in EU27_SET or geo_b not in EU27_SET or geo_a == geo_b:
            continue

        pair = (geo_a, geo_b) if geo_a < geo_b else (geo_b, geo_a)
        shared_votes = int(edge.get("shared_votes") or 0)
        similarity = edge.get("similarity")
        if similarity is not None:
            agreement_rate = float(similarity)
        elif shared_votes > 0 and edge.get("same_votes") is not None:
            agreement_rate = float(edge["same_votes"]) / shared_votes
        else:
            continue

        existing = deduped.get(pair)
        if existing is None or shared_votes > existing["shared_votes"]:
            deduped[pair] = {
                "country_a": pair[0],
                "country_b": pair[1],
                "agreement_rate": round(agreement_rate, 6),
                "shared_votes": shared_votes,
            }

    return [deduped[pair] for pair in sorted(deduped.keys())]


def parse_council_country_stats(
    country_payloads: Mapping[str, Mapping[str, Any]],
    qmv_weights: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Parse `/v1/countries/{CODE}/council` payloads for all 27 EU countries + QMV weights."""
    rows: list[dict[str, Any]] = []
    for geo in sorted(EU27_COUNTRIES):
        payload = country_payloads.get(geo)
        if payload is None and geo == "GR":
            payload = country_payloads.get("EL")
        payload = payload or {}
        counts = payload.get("counts") or {}
        votes_for = int(counts.get("for", 0) or 0)
        votes_against = int(counts.get("against", 0) or 0)
        votes_abstain = int(counts.get("abstained", counts.get("abstain", 0)) or 0)
        total_votes = votes_for + votes_against + votes_abstain

        if total_votes > 0:
            with_majority_pct = round((votes_for / total_votes) * 100.0, 4)
            against_pct = round((votes_against / total_votes) * 100.0, 4)
            abstain_pct = round((votes_abstain / total_votes) * 100.0, 4)
        else:
            with_majority_pct = 0.0
            against_pct = 0.0
            abstain_pct = 0.0

        rows.append(
            {
                "geo": geo,
                "total_votes": total_votes,
                "with_majority_pct": with_majority_pct,
                "against_pct": against_pct,
                "abstain_pct": abstain_pct,
                "qmv_pop_share_pct": round(float(qmv_weights[geo]), 6),
            }
        )
    return rows


def _fetch_json_cached(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    params: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch a JSON endpoint via GET and cache atomically."""
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        return json.loads(dest_path.read_text(encoding="utf-8"))

    response = fetch_with_retry(client, "GET", url, params=params)
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(payload).__name__}")
    atomic_write_text(dest_path, json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def _fetch_council_votes_paginated(
    client: httpx.Client,
    dest_path: Path,
    *,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Paginate `/v1/council/votes` with polite throttling and cache combined JSON."""
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        cached = json.loads(dest_path.read_text(encoding="utf-8"))
        results = cached.get("results", [])
        return list(results) if isinstance(results, list) else []

    all_results: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None

    while True:
        resp = fetch_with_retry(
            client,
            "GET",
            f"{EUROPESCOPE_BASE_URL}/v1/council/votes",
            params={"limit": COUNCIL_PAGE_LIMIT, "offset": offset},
        )
        page = resp.json()
        if not isinstance(page, dict):
            raise ValueError("Unexpected non-dict payload from /v1/council/votes")
        results = page.get("results") or []
        if total is None and page.get("total") is not None:
            total = int(page["total"])
        if not results:
            break
        all_results.extend(results)
        offset += len(results)
        if total is not None and offset >= total:
            break
        time.sleep(COUNCIL_THROTTLE_SECONDS)

    atomic_write_text(
        dest_path,
        json.dumps(
            {"total": total if total is not None else len(all_results), "results": all_results},
            ensure_ascii=False,
        ),
    )
    return all_results


def _fetch_europescope_council(
    client: httpx.Client,
    raw_dir: Path,
    *,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Fetch and cache EuropeScope Council summary, alliances, 27 country stats, and votes."""
    _fetch_json_cached(
        client,
        f"{EUROPESCOPE_BASE_URL}/v1/council/summary",
        raw_dir / "council_summary.json",
        force=force,
    )
    alliances = _fetch_json_cached(
        client,
        f"{EUROPESCOPE_BASE_URL}/v1/council/alliances",
        raw_dir / "council_alliances.json",
        params={"min_shared": 1, "limit": 500},
        force=force,
    )

    country_payloads: dict[str, dict[str, Any]] = {}
    countries_dir = raw_dir / "council_countries"
    for idx, code in enumerate(EU27_COUNTRIES):
        dest = countries_dir / f"{code}.json"
        if idx > 0 and (force or not dest.exists() or dest.stat().st_size == 0):
            time.sleep(COUNCIL_THROTTLE_SECONDS)
        country_payloads[code] = _fetch_json_cached(
            client,
            f"{EUROPESCOPE_BASE_URL}/v1/countries/{code}/council",
            dest,
            params={"limit": 100},
            force=force,
        )

    council_votes = _fetch_council_votes_paginated(
        client,
        raw_dir / "council_votes.json",
        force=force,
    )
    return alliances, country_payloads, council_votes


def _fetch_europescope_ep10_csvs(
    client: httpx.Client,
    raw_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """Stream-download EuropeScope EP10 CSV exports atomically."""
    exports: list[tuple[str, str, dict[str, Any] | None]] = [
        ("countries.csv", f"{EUROPESCOPE_BASE_URL}/v1/countries.csv", None),
        ("members.csv", f"{EUROPESCOPE_BASE_URL}/v1/members.csv", None),
        ("votes.csv", f"{EUROPESCOPE_BASE_URL}/v1/votes.csv", {"limit": 20000}),
        (
            "positions.csv",
            f"{EUROPESCOPE_BASE_URL}/v1/positions.csv",
            {"from_date": EP10_START_DATE, "limit": 150000},
        ),
        (
            "topic-votes.csv",
            f"{EUROPESCOPE_BASE_URL}/v1/topic-votes.csv",
            {"limit": 100000},
        ),
        ("groups.csv", f"{EUROPESCOPE_BASE_URL}/v1/groups.csv", None),
    ]
    paths: dict[str, Path] = {}
    for filename, url, params in exports:
        dest = raw_dir / filename
        stream_download_atomic(client, url, dest, force=force, params=params)
        paths[filename] = dest
    return paths


def _fetch_howtheyvote_ep10(
    client: httpx.Client,
    raw_dir: Path,
    *,
    force: bool = False,
) -> tuple[str | None, list[dict[str, str]]]:
    """Documented fallback: fetch EP10 votes and positions from HowTheyVote latest release."""
    fb_dir = raw_dir / "fallback_howtheyvote"
    release_path = fb_dir / "latest_release.json"
    release = _fetch_json_cached(client, HOWTHEYVOTE_LATEST_RELEASE_URL, release_path, force=force)
    assets = {
        str(a.get("name")): str(a.get("browser_download_url"))
        for a in (release.get("assets") or [])
        if a.get("name") and a.get("browser_download_url")
    }

    for required_asset in ("countries.csv.gz", "votes.csv.gz", "member_votes.csv.gz"):
        if required_asset not in assets:
            raise RuntimeError(f"HowTheyVote release missing asset: {required_asset}")

    countries_gz = fb_dir / "countries.csv.gz"
    votes_gz = fb_dir / "votes.csv.gz"
    member_votes_gz = fb_dir / "member_votes.csv.gz"
    stream_download_atomic(client, assets["countries.csv.gz"], countries_gz, force=force)
    stream_download_atomic(client, assets["votes.csv.gz"], votes_gz, force=force)
    stream_download_atomic(client, assets["member_votes.csv.gz"], member_votes_gz, force=force)

    countries_text = gzip.decompress(countries_gz.read_bytes()).decode("utf-8")

    ep10_vote_dates: dict[str, str] = {}
    with gzip.open(votes_gz, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ts = (row.get("timestamp") or row.get("date") or "").strip()
            vid = (row.get("id") or row.get("vote_id") or "").strip()
            if vid and ts[:10] >= EP10_START_DATE:
                ep10_vote_dates[vid] = ts[:10]

    positions_rows: list[dict[str, str]] = []
    with gzip.open(member_votes_gz, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            vid = (row.get("vote_id") or "").strip()
            if vid not in ep10_vote_dates:
                continue
            positions_rows.append(
                {
                    "vote_id": vid,
                    "member_id": (row.get("member_id") or "").strip(),
                    "country_code": (row.get("country_code") or "").strip(),
                    "position": (row.get("position") or "").strip(),
                    "vote_date": ep10_vote_dates[vid],
                }
            )
    return countries_text, positions_rows


def _fetch_openrcv_ep10(
    client: httpx.Client,
    raw_dir: Path,
    *,
    force: bool = False,
) -> tuple[str | None, list[dict[str, str]]]:
    """Secondary fallback: fetch EP roll-call votes from openrcv.eu."""
    fb_dir = raw_dir / "fallback_openrcv"
    votes_csv = fb_dir / "votes.csv"
    member_votes_csv = fb_dir / "member_votes.csv"
    stream_download_atomic(client, OPENRCV_VOTES_URL, votes_csv, force=force)
    stream_download_atomic(client, OPENRCV_MEMBER_VOTES_URL, member_votes_csv, force=force)

    ep10_vote_dates: dict[str, str] = {}
    with open(votes_csv, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            vid = (row.get("vote_id") or row.get("id") or "").strip()
            vdate = (row.get("date") or row.get("vote_date") or "").strip()
            if vid and vdate[:10] >= EP10_START_DATE:
                ep10_vote_dates[vid] = vdate[:10]

    members_country: dict[str, str] = {}
    members_cache = raw_dir / "members.csv"
    if members_cache.exists() and members_cache.stat().st_size > 0:
        with open(members_cache, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                mid = (row.get("id") or row.get("member_id") or "").strip()
                cc = (row.get("country_code") or "").strip()
                if mid and cc:
                    members_country[mid] = cc

    positions_rows: list[dict[str, str]] = []
    with open(member_votes_csv, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            vid = (row.get("vote_id") or "").strip()
            if vid not in ep10_vote_dates:
                continue
            mid = (row.get("member_id") or "").strip()
            cc = (row.get("country_code") or members_country.get(mid, "")).strip()
            pos = (row.get("position_corrected") or row.get("position") or "").strip()
            positions_rows.append(
                {
                    "vote_id": vid,
                    "member_id": mid,
                    "country_code": cc,
                    "position": pos,
                    "vote_date": ep10_vote_dates[vid],
                }
            )

    countries_cache = raw_dir / "countries.csv"
    countries_text = (
        countries_cache.read_text(encoding="utf-8")
        if countries_cache.exists() and countries_cache.stat().st_size > 0
        else None
    )
    return countries_text, positions_rows


def _iter_csv_dicts(path: Path) -> Iterable[dict[str, str]]:
    """Stream-iterate rows from a UTF-8 CSV file."""
    with open(path, encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _derive_member_counts_from_members_csv(
    members_path: Path,
    country_lookup: Mapping[str, str],
) -> dict[str, int]:
    """Count distinct MEPs per normalized EU-27 country from members.csv."""
    counts: dict[str, int] = defaultdict(int)
    if not members_path.exists() or members_path.stat().st_size == 0:
        return {}
    for row in _iter_csv_dicts(members_path):
        geo = normalize_country_code(row.get("country_code"), country_lookup=country_lookup)
        if geo in EU27_SET:
            counts[geo] += 1
    return dict(counts)


def fetch_votes_and_coalitions(settings: AppSettings, force: bool = False) -> str:
    """Ingest EuropeScope Council & EP10 voting data, compute QMV weights & Agreement Index."""
    pop_path = settings.tables_dir / "eurostat_eu27_population.csv"
    if not pop_path.exists():
        raise FileNotFoundError(
            "Run 'eu-interests fetch-macro' first to generate eurostat_eu27_population.csv"
        )

    qmv_weights = compute_qmv_weights(pop_path)
    raw_dir = settings.europescope_raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    settings.tables_dir.mkdir(parents=True, exist_ok=True)

    with build_http_client() as client:
        alliances_payload, country_payloads, _council_votes = _fetch_europescope_council(
            client,
            raw_dir,
            force=force,
        )

        countries_text: str | None = None
        positions_iter: Iterable[Mapping[str, Any]]
        members_path = raw_dir / "members.csv"
        source_label = "EuropeScope"

        try:
            ep_paths = _fetch_europescope_ep10_csvs(client, raw_dir, force=force)
            countries_text = ep_paths["countries.csv"].read_text(encoding="utf-8")
            positions_iter = _iter_csv_dicts(ep_paths["positions.csv"])
        except (httpx.HTTPError, ValueError, RuntimeError):
            try:
                countries_text, positions_iter = _fetch_howtheyvote_ep10(
                    client,
                    raw_dir,
                    force=force,
                )
                source_label = "EuropeScope(Council)+HowTheyVote(EP10)"
            except (httpx.HTTPError, ValueError, RuntimeError):
                countries_text, positions_iter = _fetch_openrcv_ep10(
                    client,
                    raw_dir,
                    force=force,
                )
                source_label = "EuropeScope(Council)+openrcv(EP10)"

        country_lookup, mep_counts = build_country_lookup(countries_text)
        if not mep_counts and members_path.exists():
            mep_counts = _derive_member_counts_from_members_csv(members_path, country_lookup)

        alliances_rows = parse_council_alliances(
            alliances_payload,
            country_lookup=country_lookup,
        )
        council_stats_rows = parse_council_country_stats(country_payloads, qmv_weights)
        cohesion_rows = compute_agreement_index(
            positions_iter,
            country_lookup=country_lookup,
            mep_counts_by_geo=mep_counts,
            min_date=EP10_START_DATE,
        )

    alliances_df = pl.DataFrame(
        alliances_rows,
        schema={
            "country_a": pl.String,
            "country_b": pl.String,
            "agreement_rate": pl.Float64,
            "shared_votes": pl.Int64,
        },
    )
    council_stats_df = pl.DataFrame(
        council_stats_rows,
        schema={
            "geo": pl.String,
            "total_votes": pl.Int64,
            "with_majority_pct": pl.Float64,
            "against_pct": pl.Float64,
            "abstain_pct": pl.Float64,
            "qmv_pop_share_pct": pl.Float64,
        },
    )
    cohesion_df = pl.DataFrame(
        cohesion_rows,
        schema={
            "geo": pl.String,
            "mep_count": pl.Int64,
            "votes_analyzed": pl.Int64,
            "mean_agreement_index": pl.Float64,
        },
    )

    alliances_out = settings.tables_dir / "council_alliances.csv"
    stats_out = settings.tables_dir / "council_country_stats.csv"
    cohesion_out = settings.tables_dir / "ep10_cohesion.csv"

    atomic_write_text(alliances_out, alliances_df.write_csv())
    atomic_write_text(stats_out, council_stats_df.write_csv())
    atomic_write_text(cohesion_out, cohesion_df.write_csv())

    return (
        f"Saved {len(alliances_rows)} Council alliances, {len(council_stats_rows)} country stats, "
        f"and {len(cohesion_rows)} EP10 cohesion rows via {source_label} (force={force})"
    )
