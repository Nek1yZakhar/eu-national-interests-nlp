"""Offline unit tests for Eurostat, World Bank, and EC Budget ingestion (TICKET-02)."""

from pathlib import Path
from typing import Any

import httpx
import openpyxl
import polars as pl
import pytest

from eu_interests.config import EU27_COUNTRIES, TARGET_COUNTRIES, AppSettings
from eu_interests.ingestion.budget import (
    EC_BUDGET_FILENAME,
    fetch_ec_budget,
    parse_ec_budget_workbook,
)
from eu_interests.ingestion.eurostat import (
    EUROSTAT_DATASETS,
    decode_jsonstat,
    fetch_eurostat_datasets,
)
from eu_interests.ingestion.worldbank import (
    WORLDBANK_INDICATORS,
    fetch_worldbank_indicators,
    validate_worldbank_payload,
)


def _make_jsonstat_payload(
    dims: list[tuple[str, list[str]]],
    values: dict[str, float | None] | list[float | None],
    *,
    list_index: bool = False,
) -> dict[str, Any]:
    """Build a minimal JSON-stat 2.0 payload for unit tests."""
    dim_obj: dict[str, Any] = {}
    for dim_name, codes in dims:
        index: dict[str, int] | list[str] = (
            list(codes) if list_index else {code: idx for idx, code in enumerate(codes)}
        )
        dim_obj[dim_name] = {"category": {"index": index}}
    return {
        "version": "2.0",
        "id": [dim_name for dim_name, _ in dims],
        "size": [len(codes) for _, codes in dims],
        "dimension": dim_obj,
        "value": values,
    }


def test_decode_jsonstat_sparse_cartesian_and_geo_mapping() -> None:
    # Dimensions: na_item (2) x geo (4) x time (2) => 16 cells
    payload = _make_jsonstat_payload(
        [
            ("na_item", ["B1GQ", "B5GQ"]),
            ("geo", ["EL", "US", "CN_X_HK", "IE"]),
            ("time", ["2023", "2024"]),
        ],
        {
            "0": 100.5,  # B1GQ, EL -> GR, 2023
            "3": 200.0,  # B1GQ, US -> USA, 2024
            "4": None,  # skipped
            "12": 310.25,  # B5GQ, CN_X_HK -> CHN, 2023
            "15": 450.75,  # B5GQ, IE, 2024
        },
    )

    records = decode_jsonstat(payload)
    assert len(records) == 4
    assert records[0] == {"na_item": "B1GQ", "geo": "GR", "time": "2023", "value": 100.5}
    assert records[1] == {"na_item": "B1GQ", "geo": "USA", "time": "2024", "value": 200.0}
    assert records[2] == {"na_item": "B5GQ", "geo": "CHN", "time": "2023", "value": 310.25}
    assert records[3] == {"na_item": "B5GQ", "geo": "IE", "time": "2024", "value": 450.75}


def test_decode_jsonstat_dense_list_and_list_category_index() -> None:
    payload = _make_jsonstat_payload(
        [
            ("geo", ["EL", "FR"]),
            ("time", ["2024"]),
        ],
        [10400000.0, None],
        list_index=True,
    )
    records = decode_jsonstat(payload)
    assert records == [{"geo": "GR", "time": "2024", "value": 10400000.0}]


def test_decode_jsonstat_empty_returns_empty_list() -> None:
    payload = _make_jsonstat_payload(
        [("geo", ["FR"]), ("time", ["2024"])],
        {},
    )
    assert decode_jsonstat(payload) == []


def test_fetch_eurostat_datasets_end_to_end_27_states_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = AppSettings(project_root=tmp_path)
    calls: list[tuple[str, str]] = []

    # Include EL (mapped -> GR), all other 26 EU27 states, plus non-EU27 geos to verify filtering
    demo_gind_geos = ["EU27_2020", "UK", "NO"] + [
        "EL" if g == "GR" else g for g in EU27_COUNTRIES
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        dataset = request.url.path.rsplit("/", 1)[-1]
        raw_query = request.url.query
        query = str(raw_query, "utf-8") if isinstance(raw_query, bytes) else raw_query
        calls.append((dataset, query))
        assert "lang=EN" in query

        if dataset == "migr_asyappctza":
            assert "applicant=FRST" in query
            assert "FRST_APP" not in query

        if dataset == "demo_gind":
            vals = {str(i): float(1_000_000 + i * 1000) for i in range(len(demo_gind_geos))}
            payload = _make_jsonstat_payload(
                [("indic_de", ["JAN"]), ("geo", demo_gind_geos), ("time", ["2025"])],
                vals,
            )
        elif dataset == "migr_pop3ctb":
            payload = _make_jsonstat_payload(
                [
                    ("c_birth", ["TOTAL", "FOR", "NEU27_2020_FOR", "EU27_2020_FOR"]),
                    ("geo", ["FR"]),
                    ("time", ["2024"]),
                ],
                {"0": 68.0, "1": 9.0, "2": 6.5, "3": 2.5},
            )
        elif dataset == "nasa_10_nf_tr":
            payload = _make_jsonstat_payload(
                [("na_item", ["B1GQ", "B5GQ"]), ("geo", ["IE"]), ("time", ["2024"])],
                {"0": 500000.0, "1": 380000.0},
            )
        elif dataset == "rd_e_gerdtot":
            payload = _make_jsonstat_payload(
                [("geo", ["FR", "US", "CN_X_HK"]), ("time", ["2023"])],
                {"0": 2.2, "1": 3.5, "2": 2.6},
            )
        else:
            payload = _make_jsonstat_payload(
                [("geo", ["FR", "EU27_2020"]), ("time", ["2024"])],
                {"0": 1.5, "1": 1.4},
            )
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(
        "eu_interests.ingestion.eurostat.build_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    msg1 = fetch_eurostat_datasets(settings, force=False)
    assert "force=False" in msg1
    assert len(calls) == len(EUROSTAT_DATASETS) == 9

    pop_df = pl.read_csv(settings.tables_dir / "eurostat_eu27_population.csv")
    assert pop_df.columns == ["geo", "time", "population"]
    assert pop_df.height == 27
    geos_in_pop = set(pop_df["geo"].to_list())
    assert geos_in_pop == set(EU27_COUNTRIES)
    assert "GR" in geos_in_pop
    assert "EL" not in geos_in_pop
    assert "EU27_2020" not in geos_in_pop
    assert pop_df.schema["population"] == pl.Int64

    macro_df = pl.read_csv(settings.tables_dir / "eurostat_macro.csv")
    assert macro_df.columns == ["dataset", "geo", "time", "indicator", "value"]
    indicators = set(macro_df["indicator"].to_list())
    assert {
        "TOTFERRT",
        "TOTAL",
        "FOR",
        "NEU27_2020_FOR",
        "EU27_2020_FOR",
        "FRST",
        "GERD_PC_GDP",
        "TAX_PC_GDP",
        "B1GQ",
        "B5GQ",
        "B1GQ_PPS_HAB",
        "E_AI_TANY_PC_ENT",
    }.issubset(indicators)
    rd_geos = set(macro_df.filter(pl.col("dataset") == "rd_e_gerdtot")["geo"].to_list())
    assert rd_geos == {"FR", "USA", "CHN"}

    # Second run without force must skip all 9 network calls
    calls.clear()
    msg2 = fetch_eurostat_datasets(settings, force=False)
    assert "force=False" in msg2
    assert calls == []

    # Run with force=True must re-fetch all 9 datasets
    msg3 = fetch_eurostat_datasets(settings, force=True)
    assert "force=True" in msg3
    assert len(calls) == 9


def test_worldbank_validate_http200_error_payload() -> None:
    err_payload = [{"message": [{"id": "120", "key": "Invalid value", "value": "Bad indicator"}]}]
    with pytest.raises(ValueError, match="World Bank API error"):
        validate_worldbank_payload(err_payload, "BAD.IND")


def test_fetch_worldbank_pagination_mapping_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = AppSettings(project_root=tmp_path)
    requests_seen: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        ind = request.url.path.rsplit("/", 1)[-1]
        page = request.url.params.get("page", "1")
        requests_seen.append((ind, page))

        if ind == "GB.XPD.RSDV.GD.ZS":
            if page == "1":
                return httpx.Response(
                    200,
                    json=[
                        {"page": 1, "pages": 2, "per_page": 500, "total": 3},
                        [
                            {
                                "indicator": {"id": ind},
                                "countryiso3code": "FRA",
                                "date": "2023",
                                "value": 2.21,
                            },
                            {
                                "indicator": {"id": ind},
                                "countryiso3code": "EUU",
                                "date": "2024",
                                "value": None,
                            },
                        ],
                    ],
                )
            return httpx.Response(
                200,
                json=[
                    {"page": 2, "pages": 2, "per_page": 500, "total": 3},
                    [
                        {
                            "indicator": {"id": ind},
                            "countryiso3code": "EUU",
                            "date": "2023",
                            "value": 2.24,
                        }
                    ],
                ],
            )

        return httpx.Response(
            200,
            json=[
                {"page": 1, "pages": 1, "per_page": 500, "total": 1},
                [
                    {
                        "indicator": {"id": ind},
                        "countryiso3code": "IRL",
                        "date": "2023",
                        "value": 100.0,
                    }
                ],
            ],
        )

    monkeypatch.setattr(
        "eu_interests.ingestion.worldbank.build_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    msg1 = fetch_worldbank_indicators(settings, force=False)
    assert "force=False" in msg1
    # 2 pages for GB.XPD.RSDV.GD.ZS + 1 page each for the other 4 indicators = 6 calls
    assert len(requests_seen) == 6
    for ind in WORLDBANK_INDICATORS:
        assert (settings.data_raw_dir / "worldbank" / f"{ind}.json").exists()

    df = pl.read_csv(settings.tables_dir / "worldbank_indicators.csv")
    assert df.columns == ["country_iso3", "geo", "year", "indicator", "value"]
    assert df.height == 6  # None row dropped
    euu_row = df.filter(
        (pl.col("country_iso3") == "EUU") & (pl.col("indicator") == "GB.XPD.RSDV.GD.ZS")
    )
    assert euu_row["geo"].to_list() == ["EU27_2020"]
    assert euu_row["year"].to_list() == [2023]

    # Cache hit skips network
    requests_seen.clear()
    fetch_worldbank_indicators(settings, force=False)
    assert requests_seen == []

    # force=True refreshes
    fetch_worldbank_indicators(settings, force=True)
    assert len(requests_seen) == 6


def _build_synthetic_budget_workbook(path: Path) -> None:
    """Create a realistic EC Budget workbook covering 2015-2025 formats and zero-GNI guard."""
    wb = openpyxl.Workbook()
    # Remove default sheet after creating year sheets
    default_ws = wb.active

    countries = ["EU-28", "BE", "EE", "IE", "FR", "AT"]
    pad4: list[None] = [None, None, None, None]
    for year in range(2015, 2026):
        ws = wb.create_sheet(str(year))
        ws.append([])
        ws.append([])
        if year <= 2020:
            ws.append([None, f"{year} (EUR million)", None, "Total", None, None, None, *countries])
            ws.append(
                [None, "5", "ADMINISTRATION", *pad4, 1000.0, 500.0, 10.0, 50.0, 100.0, 20.0]
            )
            ws.append(
                [None, "TOTAL EXPENDITURE", None, *pad4,
                 11000.0, 1500.0, 310.0, 450.0, 2100.0, 420.0]
            )
            ws.append(
                [None, "TOTAL national contribution", None, *pad4,
                 10000.0, 1200.0, 100.0, 400.0, 2500.0, 500.0]
            )
            # Deliberately set FR GNI to 0 in 2015 to verify zero-division guard
            fr_gni = 0.0 if year == 2015 else 200000.0
            ws.append(
                [None, "Gross National Income (GNI), EUR million*", None, *pad4,
                 1000000.0, 50000.0, 20000.0, 40000.0, fr_gni, 30000.0]
            )
        else:
            ws.append(
                [f"{year} (EUR million)", None, "Total", *pad4,
                 "EU-27", "BE", "EE", "IE", "FR", "AT"]
            )
            ws.append(
                ["7.", "European Public Administration", 1000.0, *pad4,
                 1000.0, 500.0, 10.0, 50.0, 100.0, 20.0]
            )
            ws.append(
                ["TOTAL EXPENDITURE", None, 11000.0, *pad4,
                 11000.0, 1500.0, 310.0, 450.0, 2100.0, 420.0]
            )
            ws.append([None, "Sugar levies", 0.0, *pad4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            ws.append([None, "Customs duties", 500.0, *pad4, 500.0, 100.0, 10.0, 40.0, 100.0, 30.0])
            ws.append(
                [None, "TOTAL Own resources", 10400.0, *pad4,
                 10400.0, 1280.0, 105.0, 430.0, 2580.0, 520.0]
            )
            ws.append(
                [None, "TOTAL Balances and adjustments", 100.0, *pad4,
                 100.0, 20.0, 5.0, 10.0, 20.0, 10.0]
            )
            ws.append(
                [None, "Gross National Income (GNI), EUR million****", None, *pad4,
                 1000000.0, 50000.0, 20000.0, 40000.0, 200000.0, 30000.0]
            )

    wb.remove(default_ws)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def test_parse_ec_budget_workbook_and_gni_zero_guard(tmp_path: Path) -> None:
    xlsx_path = tmp_path / EC_BUDGET_FILENAME
    _build_synthetic_budget_workbook(xlsx_path)

    records = parse_ec_budget_workbook(xlsx_path)
    assert len(records) == 11 * len(TARGET_COUNTRIES)  # 2015..2025 x 5 countries = 55

    by_key = {(r["geo"], r["year"]): r for r in records}
    # scale = (11000 - 1000) / 10000 = 1.0
    # BE: op_exp = 1500 - 500 = 1000, nc = 1200 => OBB = -200.0, gni = 50000 => -0.4%
    assert by_key[("BE", 2016)]["operating_balance_meur"] == pytest.approx(-200.0)
    assert by_key[("BE", 2016)]["gni_share_pct"] == pytest.approx(-0.4)

    # 2021-2025 formula: nc = 1280 - 0 - 100 + 20 = 1200 => same -200.0
    assert by_key[("BE", 2025)]["operating_balance_meur"] == pytest.approx(-200.0)
    assert by_key[("EE", 2025)]["operating_balance_meur"] == pytest.approx(200.0)
    assert by_key[("EE", 2025)]["gni_share_pct"] == pytest.approx(1.0)

    # FR 2015 has GNI=0 => gni_share_pct must be None (no ZeroDivisionError)
    assert by_key[("FR", 2015)]["operating_balance_meur"] == pytest.approx(-500.0)
    assert by_key[("FR", 2015)]["gni_share_pct"] is None


def test_fetch_ec_budget_download_cache_and_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = AppSettings(project_root=tmp_path)
    src_xlsx = tmp_path / "source.xlsx"
    _build_synthetic_budget_workbook(src_xlsx)
    xlsx_bytes = src_xlsx.read_bytes()

    download_calls = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        download_calls["count"] += 1
        return httpx.Response(200, content=xlsx_bytes)

    monkeypatch.setattr(
        "eu_interests.ingestion.budget.build_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    msg1 = fetch_ec_budget(settings, force=False)
    assert "force=False" in msg1
    assert download_calls["count"] == 1
    assert (settings.data_raw_dir / "budget" / EC_BUDGET_FILENAME).exists()

    df = pl.read_csv(settings.tables_dir / "eu_budget_balance.csv")
    assert df.columns == ["geo", "year", "operating_balance_meur", "gni_share_pct"]
    assert df.height == 55

    # Cache hit skips download
    fetch_ec_budget(settings, force=False)
    assert download_calls["count"] == 1

    # force=True downloads again
    msg3 = fetch_ec_budget(settings, force=True)
    assert "force=True" in msg3
    assert download_calls["count"] == 2
