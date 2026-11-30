"""EC Budget 2000-2025 Excel parser for Operating Budgetary Balance (TICKET-02)."""

import math
from pathlib import Path
from typing import Any

import openpyxl
import polars as pl

from eu_interests.config import TARGET_COUNTRIES, AppSettings
from eu_interests.ingestion.http_client import (
    atomic_write_text,
    build_http_client,
    stream_download_atomic,
)

EC_BUDGET_URL = (
    "https://commission.europa.eu/document/download/"
    "9f334bee-d097-4b68-8f93-2225eabeb631_en"
    "?filename=eu_budget_spending_and_revenue_2000-2025.xlsx"
)
EC_BUDGET_FILENAME = "eu_budget_spending_and_revenue_2000-2025.xlsx"
BUDGET_YEARS: tuple[int, ...] = tuple(range(2015, 2026))


def _to_float(value: Any) -> float | None:
    """Convert an Excel cell value to a finite float, returning None for empty/dash cells."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    text = str(value).strip()
    if not text or text in {"-", "—", "n.a.", "N/A"}:
        return None
    try:
        num = float(text.replace(",", ""))
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def _row_label(row: tuple[Any, ...]) -> str:
    """Extract normalized textual label from the leading columns of an EC budget row."""
    parts: list[str] = []
    for cell in row[:3]:
        if isinstance(cell, str):
            cleaned = " ".join(cell.split())
            if cleaned:
                parts.append(cleaned)
        elif isinstance(cell, (int, float)) and not isinstance(cell, bool) and cell < 20:
            parts.append(str(int(cell)) if float(cell).is_integer() else str(cell))
    return " ".join(parts).strip()


def _locate_header_columns(rows: list[tuple[Any, ...]], sheet_name: str) -> dict[str, int]:
    """Locate country and EU aggregate column indices in a budget year sheet."""
    required = set(TARGET_COUNTRIES)
    for row in rows[:15]:
        col_map: dict[str, int] = {}
        for idx, cell in enumerate(row):
            if cell is None:
                continue
            key = str(cell).strip()
            if key:
                col_map[key] = idx
        if required.issubset(col_map) and ("EU-27" in col_map or "EU-28" in col_map):
            return col_map
    raise ValueError(f"Could not locate country header columns in EC budget sheet '{sheet_name}'")


def _find_first_row(
    rows: list[tuple[Any, ...]],
    predicate: Any,
    sheet_name: str,
    description: str,
) -> tuple[Any, ...]:
    """Find the first row matching predicate on normalized leading label."""
    for row in rows:
        label = _row_label(row)
        if label and predicate(label):
            return row
    raise ValueError(f"Missing '{description}' row in EC budget sheet '{sheet_name}'")


def parse_ec_budget_workbook(
    xlsx_path: Path,
    years: tuple[int, ...] = BUDGET_YEARS,
) -> list[dict[str, Any]]:
    """Parse Operating Budgetary Balance (MEUR and % GNI) for FR, IE, BE, AT, EE.

    Follows the European Commission's Operating Budgetary Balance methodology:
    1. Operating expenditure_i = TOTAL EXPENDITURE_i - Administration_i (Heading 5 / Heading 7).
    2. National contribution_i = TOTAL national contribution_i (2015-2020) or
       TOTAL Own resources_i - Sugar levies_i - Customs duties_i + TOTAL Balances and adjustments_i
       (2021-2025, matching footnote **).
    3. Operating Budgetary Balance_i = Operating expenditure_i - National contribution_i * scale,
       where scale = EU_operating_expenditure / EU_national_contribution (guarded != 0).
    4. GNI share (%) = (Operating Budgetary Balance_i / GNI_i) * 100 when GNI_i != 0, else None.
    """
    workbook = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    records: list[dict[str, Any]] = []
    try:
        for year in years:
            sheet_name = str(year)
            if sheet_name not in workbook.sheetnames:
                raise ValueError(
                    f"Expected year sheet '{sheet_name}' not found in {xlsx_path.name}"
                )

            rows = list(workbook[sheet_name].iter_rows(values_only=True))
            cols = _locate_header_columns(rows, sheet_name)
            eu_key = "EU-27" if "EU-27" in cols else "EU-28"
            eu_col = cols[eu_key]

            total_exp_row = _find_first_row(
                rows,
                lambda s: s.upper() == "TOTAL EXPENDITURE",
                sheet_name,
                "TOTAL EXPENDITURE",
            )
            admin_row = _find_first_row(
                rows,
                lambda s: (
                    "european public administration" in s.lower()
                    or s.lower() in {"5 administration", "administration"}
                ),
                sheet_name,
                "Administration expenditure",
            )
            gni_row = _find_first_row(
                rows,
                lambda s: "gross national income (gni)" in s.lower(),
                sheet_name,
                "Gross National Income (GNI)",
            )

            nat_contrib_row: tuple[Any, ...] | None = None
            for row in rows:
                if "total national contribution" in _row_label(row).lower():
                    nat_contrib_row = row
                    break

            if nat_contrib_row is None:
                own_res_row = _find_first_row(
                    rows,
                    lambda s: s.lower() == "total own resources",
                    sheet_name,
                    "TOTAL Own resources",
                )
                sugar_row = _find_first_row(
                    rows,
                    lambda s: s.lower().startswith("sugar levies"),
                    sheet_name,
                    "Sugar levies",
                )
                customs_row = _find_first_row(
                    rows,
                    lambda s: s.lower().startswith("customs duties"),
                    sheet_name,
                    "Customs duties",
                )
                balances_row = _find_first_row(
                    rows,
                    lambda s: "total balances and adjustments" in s.lower(),
                    sheet_name,
                    "TOTAL Balances and adjustments",
                )
            else:
                own_res_row = sugar_row = customs_row = balances_row = ()

            def _get_op_exp(
                col_idx: int,
                exp_row: tuple[Any, ...] = total_exp_row,
                adm_row: tuple[Any, ...] = admin_row,
                sname: str = sheet_name,
            ) -> float:
                exp_val = _to_float(exp_row[col_idx])
                adm_val = _to_float(adm_row[col_idx]) or 0.0
                if exp_val is None:
                    raise ValueError(f"Missing expenditure value in sheet '{sname}' col {col_idx}")
                return exp_val - adm_val

            def _get_nat_contrib(
                col_idx: int,
                nc_row: tuple[Any, ...] | None = nat_contrib_row,
                or_row: tuple[Any, ...] = own_res_row,
                sg_row: tuple[Any, ...] = sugar_row,
                cs_row: tuple[Any, ...] = customs_row,
                bl_row: tuple[Any, ...] = balances_row,
                sname: str = sheet_name,
            ) -> float:
                if nc_row is not None:
                    val = _to_float(nc_row[col_idx])
                    if val is None:
                        raise ValueError(
                            f"Missing national contribution in sheet '{sname}' col {col_idx}"
                        )
                    return val
                tot_or = _to_float(or_row[col_idx])
                sugar = _to_float(sg_row[col_idx]) or 0.0
                customs = _to_float(cs_row[col_idx]) or 0.0
                balances = _to_float(bl_row[col_idx]) or 0.0
                if tot_or is None:
                    raise ValueError(f"Missing own resources in sheet '{sname}' col {col_idx}")
                return tot_or - sugar - customs + balances

            eu_op_exp = _get_op_exp(eu_col)
            eu_nat_contrib = _get_nat_contrib(eu_col)
            if eu_nat_contrib == 0.0:
                raise ValueError(
                    f"EU national contribution is zero in sheet '{sheet_name}', cannot scale OBB"
                )
            scale = eu_op_exp / eu_nat_contrib

            for geo in TARGET_COUNTRIES:
                col_idx = cols[geo]
                op_exp = _get_op_exp(col_idx)
                nat_contrib = _get_nat_contrib(col_idx)
                obb_meur = op_exp - (nat_contrib * scale)

                gni_meur = _to_float(gni_row[col_idx])
                if gni_meur is not None and gni_meur != 0.0:
                    gni_share_pct: float | None = (obb_meur / gni_meur) * 100.0
                else:
                    gni_share_pct = None

                rounded_gni = round(gni_share_pct, 6) if gni_share_pct is not None else None
                records.append(
                    {
                        "geo": geo,
                        "year": year,
                        "operating_balance_meur": round(obb_meur, 4),
                        "gni_share_pct": rounded_gni,
                    }
                )
    finally:
        workbook.close()

    return records


def fetch_ec_budget(settings: AppSettings, force: bool = False) -> str:
    """Download EC Budget Excel (2000-2025) and export 2015-2025 Operating Budgetary Balance."""
    budget_dir = settings.data_raw_dir / "budget"
    budget_dir.mkdir(parents=True, exist_ok=True)
    settings.tables_dir.mkdir(parents=True, exist_ok=True)

    dest_path = budget_dir / EC_BUDGET_FILENAME
    if not (dest_path.exists() and dest_path.stat().st_size > 0 and not force):
        with build_http_client() as client:
            stream_download_atomic(client, EC_BUDGET_URL, dest_path, force=force)

    records = parse_ec_budget_workbook(dest_path)
    df = (
        pl.DataFrame(
            records,
            schema={
                "geo": pl.String,
                "year": pl.Int64,
                "operating_balance_meur": pl.Float64,
                "gni_share_pct": pl.Float64,
            },
        )
        .sort(["geo", "year"])
    )

    out_path = settings.tables_dir / "eu_budget_balance.csv"
    atomic_write_text(out_path, df.write_csv(), encoding="utf-8")

    return f"EC Budget: {df.height} rows -> {out_path.name} (force={force})"
