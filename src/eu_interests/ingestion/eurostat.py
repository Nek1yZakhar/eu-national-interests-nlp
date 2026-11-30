"""Eurostat JSON-stat 2.0 parser for 9 verified datasets (TICKET-02)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from eu_interests.config import EU27_COUNTRIES, EUROSTAT_GEO_MAP, AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_text,
    build_http_client,
    fetch_with_retry,
)

EUROSTAT_BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
_EU27_SET: frozenset[str] = frozenset(EU27_COUNTRIES)


@dataclass(frozen=True)
class EurostatDatasetSpec:
    """Endpoint query parameters and indicator mapping for one Eurostat dataset."""

    dataset: str
    params: tuple[tuple[str, str], ...]
    indicator_dim: str | None = None
    fixed_indicator: str | None = None


EUROSTAT_DATASETS: tuple[EurostatDatasetSpec, ...] = (
    EurostatDatasetSpec(
        dataset="demo_find",
        params=(
            ("indic_de", "TOTFERRT"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("sinceTimePeriod", "2010"),
            ("lang", "EN"),
        ),
        fixed_indicator="TOTFERRT",
    ),
    EurostatDatasetSpec(
        dataset="migr_pop3ctb",
        params=(
            ("c_birth", "TOTAL"),
            ("c_birth", "FOR"),
            ("c_birth", "NEU27_2020_FOR"),
            ("c_birth", "EU27_2020_FOR"),
            ("sex", "T"),
            ("age", "TOTAL"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("sinceTimePeriod", "2015"),
            ("lang", "EN"),
        ),
        indicator_dim="c_birth",
    ),
    EurostatDatasetSpec(
        dataset="migr_asyappctza",
        params=(
            ("applicant", "FRST"),
            ("citizen", "TOTAL"),
            ("sex", "T"),
            ("age", "TOTAL"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("sinceTimePeriod", "2015"),
            ("lang", "EN"),
        ),
        fixed_indicator="FRST",
    ),
    EurostatDatasetSpec(
        dataset="rd_e_gerdtot",
        params=(
            ("sectperf", "TOTAL"),
            ("unit", "PC_GDP"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("geo", "US"),
            ("geo", "CN_X_HK"),
            ("sinceTimePeriod", "2010"),
            ("lang", "EN"),
        ),
        fixed_indicator="GERD_PC_GDP",
    ),
    EurostatDatasetSpec(
        dataset="gov_10a_taxag",
        params=(
            ("sector", "S13_S212"),
            ("na_item", "D2_D5_D91_D61_M_D995"),
            ("unit", "PC_GDP"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("sinceTimePeriod", "2010"),
            ("lang", "EN"),
        ),
        fixed_indicator="TAX_PC_GDP",
    ),
    EurostatDatasetSpec(
        dataset="nasa_10_nf_tr",
        params=(
            ("na_item", "B1GQ"),
            ("na_item", "B5GQ"),
            ("unit", "CP_MEUR"),
            ("sector", "S1"),
            ("direct", "PAID"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("sinceTimePeriod", "2015"),
            ("lang", "EN"),
        ),
        indicator_dim="na_item",
    ),
    EurostatDatasetSpec(
        dataset="nama_10_pc",
        params=(
            ("unit", "CP_PPS_EU27_2020_HAB"),
            ("na_item", "B1GQ"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("sinceTimePeriod", "2015"),
            ("lang", "EN"),
        ),
        fixed_indicator="B1GQ_PPS_HAB",
    ),
    EurostatDatasetSpec(
        dataset="demo_gind",
        params=(
            ("indic_de", "JAN"),
            ("sinceTimePeriod", "2020"),
            ("lang", "EN"),
        ),
        fixed_indicator="JAN",
    ),
    EurostatDatasetSpec(
        dataset="isoc_eb_ai",
        params=(
            ("size_emp", "GE10"),
            ("nace_r2", "C10-S951_X_K"),
            ("indic_is", "E_AI_TANY"),
            ("unit", "PC_ENT"),
            ("geo", "FR"),
            ("geo", "IE"),
            ("geo", "BE"),
            ("geo", "AT"),
            ("geo", "EE"),
            ("geo", "EU27_2020"),
            ("lang", "EN"),
        ),
        fixed_indicator="E_AI_TANY_PC_ENT",
    ),
)


def _dimension_code_order(dim_payload: dict[str, Any], expected_size: int) -> list[str]:
    """Return ordered category codes for a JSON-stat 2.0 dimension."""
    category = dim_payload.get("category", {})
    index = category.get("index")
    if isinstance(index, dict):
        ordered = [
            code for code, _ in sorted(index.items(), key=lambda item: int(item[1]))
        ]
    elif isinstance(index, list):
        ordered = [str(code) for code in index]
    else:
        raise ValueError(f"Unsupported JSON-stat category.index type: {type(index).__name__}")

    if len(ordered) != expected_size:
        raise ValueError(
            f"Dimension size mismatch: expected {expected_size}, got {len(ordered)} codes"
        )
    return ordered


def decode_jsonstat(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Decode a JSON-stat 2.0 response into flat records with normalized geo codes.

    Supports both sparse dict ``value`` maps (stringified flat indices) and dense list
    ``value`` arrays. Entries with ``None`` or non-finite values are skipped.
    """
    dim_ids = payload.get("id")
    dim_sizes = payload.get("size")
    dimensions = payload.get("dimension")
    raw_values = payload.get("value")

    if not isinstance(dim_ids, list) or not isinstance(dim_sizes, list):
        raise ValueError("Invalid JSON-stat 2.0 payload: missing 'id' or 'size' lists")
    if len(dim_ids) != len(dim_sizes):
        raise ValueError(
            f"JSON-stat 'id' ({len(dim_ids)}) and 'size' ({len(dim_sizes)}) lengths differ"
        )
    if not isinstance(dimensions, dict):
        raise ValueError("Invalid JSON-stat 2.0 payload: missing 'dimension' mapping")
    if raw_values is None:
        return []

    code_orders: list[list[str]] = []
    for dim_id, dim_size in zip(dim_ids, dim_sizes, strict=True):
        if dim_id not in dimensions:
            raise ValueError(f"Missing dimension '{dim_id}' in JSON-stat payload")
        code_orders.append(_dimension_code_order(dimensions[dim_id], int(dim_size)))

    total_cells = math.prod(int(s) for s in dim_sizes) if dim_sizes else 0
    if total_cells == 0:
        return []

    if isinstance(raw_values, dict):
        items = raw_values.items()
    elif isinstance(raw_values, list):
        items = ((str(idx), val) for idx, val in enumerate(raw_values))
    else:
        raise ValueError(f"Unsupported JSON-stat 'value' type: {type(raw_values).__name__}")

    records: list[dict[str, Any]] = []
    n_dims = len(dim_ids)
    int_sizes = [int(s) for s in dim_sizes]

    for raw_idx, raw_val in items:
        if raw_val is None:
            continue
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric_val):
            continue

        flat_idx = int(raw_idx)
        if flat_idx < 0 or flat_idx >= total_cells:
            raise ValueError(
                f"JSON-stat flat index {flat_idx} out of bounds for size product {total_cells}"
            )

        coords: dict[str, Any] = {}
        rem = flat_idx
        for pos in range(n_dims - 1, -1, -1):
            rem, coord_idx = divmod(rem, int_sizes[pos])
            dim_name = dim_ids[pos]
            code = code_orders[pos][coord_idx]
            if dim_name == "geo":
                code = EUROSTAT_GEO_MAP.get(code, code)
            coords[dim_name] = code

        coords["value"] = numeric_val
        records.append(coords)

    return records


def _load_or_fetch_dataset(
    spec: EurostatDatasetSpec,
    cache_dir: Path,
    *,
    force: bool,
    client_box: list[Any],
) -> dict[str, Any]:
    """Load cached Eurostat JSON or fetch atomically from Statistics API v1.0."""
    cache_path = cache_dir / f"{spec.dataset}.json"
    if cache_path.exists() and cache_path.stat().st_size > 0 and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if not client_box:
        client_box.append(build_http_client())
    client = client_box[0]

    url = f"{EUROSTAT_BASE_URL}/{spec.dataset}"
    response = fetch_with_retry(client, "GET", url, params=spec.params)
    payload = response.json()
    if not isinstance(payload, dict) or "id" not in payload or "size" not in payload:
        raise ValueError(f"Unexpected Eurostat JSON-stat response for {spec.dataset}")

    atomic_write_text(cache_path, response.text, encoding="utf-8")
    return payload


def fetch_eurostat_datasets(settings: AppSettings, force: bool = False) -> str:
    """Fetch, cache, and normalize all 9 Eurostat datasets into macro & EU27 population CSVs."""
    cache_dir = settings.data_raw_dir / "eurostat"
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings.tables_dir.mkdir(parents=True, exist_ok=True)

    macro_rows: list[dict[str, Any]] = []
    pop_rows: list[dict[str, Any]] = []

    client_box: list[Any] = []
    try:
        for spec in EUROSTAT_DATASETS:
            payload = _load_or_fetch_dataset(spec, cache_dir, force=force, client_box=client_box)
            decoded = decode_jsonstat(payload)

            if spec.dataset == "demo_gind":
                for row in decoded:
                    geo = str(row["geo"])
                    if geo not in _EU27_SET:
                        continue
                    pop_rows.append(
                        {
                            "geo": geo,
                            "time": str(row["time"]),
                            "population": int(round(float(row["value"]))),
                        }
                    )
            else:
                for row in decoded:
                    if spec.indicator_dim is not None:
                        indicator = str(row[spec.indicator_dim])
                    elif spec.fixed_indicator is not None:
                        indicator = spec.fixed_indicator
                    else:
                        raise ValueError(f"No indicator mapping configured for {spec.dataset}")

                    macro_rows.append(
                        {
                            "dataset": spec.dataset,
                            "geo": str(row["geo"]),
                            "time": str(row["time"]),
                            "indicator": indicator,
                            "value": float(row["value"]),
                        }
                    )
    finally:
        if client_box:
            client_box[0].close()

    macro_df = (
        pl.DataFrame(
            macro_rows,
            schema={
                "dataset": pl.String,
                "geo": pl.String,
                "time": pl.String,
                "indicator": pl.String,
                "value": pl.Float64,
            },
        )
        .sort(["dataset", "indicator", "geo", "time"])
    )
    pop_df = (
        pl.DataFrame(
            pop_rows,
            schema={
                "geo": pl.String,
                "time": pl.String,
                "population": pl.Int64,
            },
        )
        .sort(["geo", "time"])
    )

    macro_out = settings.tables_dir / "eurostat_macro.csv"
    pop_out = settings.tables_dir / "eurostat_eu27_population.csv"
    atomic_write_text(macro_out, macro_df.write_csv(), encoding="utf-8")
    atomic_write_text(pop_out, pop_df.write_csv(), encoding="utf-8")

    return (
        f"Eurostat: {macro_df.height} macro rows -> {macro_out.name}, "
        f"{pop_df.height} EU27 pop rows -> {pop_out.name} (force={force})"
    )
