"""Offline unit tests for EuropeScope Council/EP10 ingestion, QMV weights, and Agreement Index."""

import gzip
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from eu_interests.config import EU27_COUNTRIES, AppSettings
from eu_interests.ingestion.europescope import (
    agreement_index_for_counts,
    build_country_lookup,
    compute_agreement_index,
    compute_qmv_weights,
    fetch_votes_and_coalitions,
    normalize_country_code,
    parse_council_alliances,
    parse_council_country_stats,
)


def _write_eu27_population_csv(
    path: Path,
    *,
    populations: dict[str, int] | None = None,
    year: str = "2025",
    include_incomplete_newer_year: bool = False,
) -> Path:
    """Write a synthetic eurostat_eu27_population.csv fixture."""
    rows: list[dict[str, Any]] = []
    for idx, geo in enumerate(EU27_COUNTRIES):
        pop = populations[geo] if populations is not None else (1_000_000 + idx * 500_000)
        rows.append({"geo": geo, "time": year, "population": pop})

    if include_incomplete_newer_year:
        newer = str(int(year) + 1)
        for idx, geo in enumerate(EU27_COUNTRIES[:-2]):  # Missing 2 states -> incomplete
            rows.append({"geo": geo, "time": newer, "population": 2_000_000 + idx * 100_000})

    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(path)
    return path


def test_compute_qmv_weights_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError, match="fetch-macro"):
        compute_qmv_weights(Path("/nonexistent/eurostat_eu27_population.csv"))


def test_compute_qmv_weights_27_countries_latest_complete_year_and_sum_100() -> None:
    df = pl.DataFrame(
        [
            *[
                {
                    "geo": "EL" if geo == "GR" else geo,
                    "time": "2025",
                    "population": (idx + 1) * 1_000_000,
                }
                for idx, geo in enumerate(EU27_COUNTRIES)
            ],
            # Newer year 2026 is incomplete (only 3 countries) -> must select 2025
            {"geo": "FR", "time": "2026", "population": 99_000_000},
            {"geo": "DE", "time": "2026", "population": 99_000_000},
            {"geo": "IE", "time": "2026", "population": 99_000_000},
        ]
    )

    weights = compute_qmv_weights(df)
    assert set(weights.keys()) == set(EU27_COUNTRIES)
    assert len(weights) == 27
    assert sum(weights.values()) == pytest.approx(100.0, abs=1e-6)
    # Sum of 1..27 = 378 => first country (AT) has 1/378 * 100, last (SK) has 27/378 * 100
    assert weights["AT"] == pytest.approx(100.0 / 378.0, rel=1e-6)
    assert weights["SK"] == pytest.approx(2700.0 / 378.0, rel=1e-6)


def test_compute_qmv_weights_zero_total_population_and_incomplete_raise() -> None:
    zero_df = pl.DataFrame(
        [{"geo": geo, "time": "2025", "population": 0} for geo in EU27_COUNTRIES]
    )
    with pytest.raises(ValueError, match="> 0"):
        compute_qmv_weights(zero_df)

    incomplete_df = pl.DataFrame(
        [{"geo": geo, "time": "2025", "population": 1_000_000} for geo in EU27_COUNTRIES[:26]]
    )
    with pytest.raises(ValueError, match="No complete year"):
        compute_qmv_weights(incomplete_df)


def test_agreement_index_edge_cases() -> None:
    # Unanimous vote -> 1.0
    assert agreement_index_for_counts(15, 0, 0) == pytest.approx(1.0)
    # Equal 3-way split -> 0.0
    assert agreement_index_for_counts(10, 10, 10) == pytest.approx(0.0)
    # Equal 2-way split -> 0.25
    assert agreement_index_for_counts(10, 10, 0) == pytest.approx(0.25)
    # Zero expressed votes -> None (skipped)
    assert agreement_index_for_counts(0, 0, 0) is None


def test_compute_agreement_index_skips_zero_vote_rows_and_normalizes_countries() -> None:
    countries_csv = (
        "code,name_en,current_meps,delegation_cohesion\n"
        "EL,Greece,21,0.68\n"
        "FR,France,83,0.63\n"
        "IE,Ireland,14,0.85\n"
    )
    lookup, mep_counts = build_country_lookup(countries_csv)
    assert normalize_country_code("EL", lookup) == "GR"
    assert normalize_country_code("Greece", lookup) == "GR"
    assert normalize_country_code("FRA", lookup) == "FR"
    assert mep_counts == {"GR": 21, "FR": 83, "IE": 14}

    positions = [
        # Pre-EP10 vote must be filtered out
        {"vote_id": "v0", "country_code": "FR", "position": "N", "vote_date": "2024-05-01"},
        # GR via EL: vote v1 unanimous (2 F -> AI=1.0), vote v2 only B (0 expressed -> skipped!)
        {"vote_id": "v1", "country_code": "EL", "position": "F", "vote_date": "2024-07-17"},
        {"vote_id": "v1", "country_code": "GRC", "position": "F", "vote_date": "2024-07-17"},
        {"vote_id": "v2", "country_code": "EL", "position": "B", "vote_date": "2024-07-18"},
        # IE via country name: v1 unanimous (1.0), v2 2-way split (1 F, 1 N -> 0.25) => mean 0.625
        {"vote_id": "v1", "country_code": "Ireland", "position": "FOR", "vote_date": "2024-07-17"},
        {"vote_id": "v2", "country_code": "IE", "position": "F", "vote_date": "2024-07-18"},
        {"vote_id": "v2", "country_code": "IE", "position": "N", "vote_date": "2024-07-18"},
    ]

    rows = compute_agreement_index(
        positions,
        country_lookup=lookup,
        mep_counts_by_geo=mep_counts,
    )
    by_geo = {r["geo"]: r for r in rows}

    assert set(by_geo.keys()) == {"GR", "IE"}
    assert by_geo["GR"]["mep_count"] == 21
    assert by_geo["GR"]["votes_analyzed"] == 1  # v2 with only 'B' skipped
    assert by_geo["GR"]["mean_agreement_index"] == pytest.approx(1.0)

    assert by_geo["IE"]["mep_count"] == 14
    assert by_geo["IE"]["votes_analyzed"] == 2
    assert by_geo["IE"]["mean_agreement_index"] == pytest.approx(0.625)


def test_parse_council_alliances_and_country_stats() -> None:
    alliances_payload = {
        "total": 3,
        "edges": [
            {
                "country_a": "EL",
                "country_b": "FR",
                "shared_votes": 645,
                "same_votes": 639,
                "similarity": 0.9907,
            },
            # Duplicate reversed edge with lower shared_votes should keep higher shared_votes
            {
                "country_a": "FR",
                "country_b": "GR",
                "shared_votes": 100,
                "same_votes": 90,
                "similarity": 0.90,
            },
            {
                "country_a": "BE",
                "country_b": "IE",
                "shared_votes": 600,
                "same_votes": 570,
            },
        ],
    }
    parsed_alliances = parse_council_alliances(alliances_payload)
    assert len(parsed_alliances) == 2
    assert parsed_alliances[0] == {
        "country_a": "BE",
        "country_b": "IE",
        "agreement_rate": pytest.approx(0.95),
        "shared_votes": 600,
    }
    assert parsed_alliances[1] == {
        "country_a": "FR",
        "country_b": "GR",
        "agreement_rate": pytest.approx(0.9907),
        "shared_votes": 645,
    }

    qmv_weights = {geo: 100.0 / 27.0 for geo in EU27_COUNTRIES}
    country_payloads = {
        geo: {"counts": {"for": 90, "against": 5, "abstained": 5}} for geo in EU27_COUNTRIES
    }
    country_payloads["EE"] = {"counts": {"for": 0, "against": 0, "abstained": 0}}
    stats = parse_council_country_stats(country_payloads, qmv_weights)
    assert len(stats) == 27
    by_geo = {r["geo"]: r for r in stats}
    assert by_geo["FR"]["with_majority_pct"] == pytest.approx(90.0)
    assert by_geo["EE"]["total_votes"] == 0
    assert by_geo["EE"]["with_majority_pct"] == 0.0
    assert sum(r["qmv_pop_share_pct"] for r in stats) == pytest.approx(100.0, abs=0.1)


def test_fetch_votes_and_coalitions_missing_pop_fails_fast(tmp_path: Path) -> None:
    settings = AppSettings(project_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch-macro"):
        fetch_votes_and_coalitions(settings)


def test_fetch_votes_and_coalitions_end_to_end_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    settings = AppSettings(project_root=tmp_path)
    _write_eu27_population_csv(
        settings.tables_dir / "eurostat_eu27_population.csv",
        include_incomplete_newer_year=True,
    )

    seen_requests: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"  # Never HEAD on FastAPI
        path = request.url.path
        seen_requests.append((request.method, path))

        if path == "/v1/council/summary":
            return httpx.Response(200, json={"total_votes": 3, "total_countries": 27})
        if path == "/v1/council/alliances":
            return httpx.Response(
                200,
                json={
                    "total": 2,
                    "edges": [
                        {
                            "country_a": "FR",
                            "country_b": "BE",
                            "shared_votes": 645,
                            "similarity": 0.98,
                        },
                        {
                            "country_a": "EL",
                            "country_b": "IE",
                            "shared_votes": 645,
                            "similarity": 0.96,
                        },
                    ],
                },
            )
        if path.startswith("/v1/countries/") and path.endswith("/council"):
            code = path.split("/")[3]
            return httpx.Response(
                200,
                json={
                    "country_code": "EL" if code == "GR" else code,
                    "counts": {"for": 600, "against": 10, "abstained": 35, "not_participating": 0},
                },
            )
        if path == "/v1/council/votes":
            offset = int(request.url.params.get("offset", "0"))
            if offset == 0:
                return httpx.Response(
                    200,
                    json={
                        "total": 3,
                        "limit": 100,
                        "offset": 0,
                        "results": [{"id": "1"}, {"id": "2"}],
                    },
                )
            return httpx.Response(
                200,
                json={"total": 3, "limit": 100, "offset": 2, "results": [{"id": "3"}]},
            )
        if path == "/v1/countries.csv":
            lines = ["code,name_en,current_meps,delegation_cohesion"]
            for geo in EU27_COUNTRIES:
                c = "EL" if geo == "GR" else geo
                lines.append(f"{c},{c},10,0.80")
            return httpx.Response(200, text="\n".join(lines) + "\n")
        if path == "/v1/members.csv":
            return httpx.Response(200, text="id,full_name,country_code\n1,A,FR\n")
        if path == "/v1/votes.csv":
            return httpx.Response(200, text="id,vote_date,title\n101,2024-09-01,AI\n")
        if path == "/v1/positions.csv":
            return httpx.Response(
                200,
                text=(
                    "vote_id,member_id,full_name,country_code,group_code,position,vote_date,title\n"
                    "101,1,MEP1,FR,Renew,F,2024-09-01,AI\n"
                    "101,2,MEP2,FR,PfE,N,2024-09-01,AI\n"
                    "101,3,MEP3,EL,EPP,F,2024-09-01,AI\n"
                    "101,4,MEP4,IE,EPP,F,2024-09-01,AI\n"
                    "102,4,MEP4,IE,EPP,B,2024-09-02,ZeroVotes\n"
                ),
            )
        if path in ("/v1/topic-votes.csv", "/v1/groups.csv"):
            return httpx.Response(200, text="code,name_en\nEPP,EPP\n")
        raise AssertionError(f"Unexpected URL requested: {request.url}")

    monkeypatch.setattr(
        "eu_interests.ingestion.europescope.build_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    msg1 = fetch_votes_and_coalitions(settings, force=False)
    assert "EuropeScope" in msg1
    assert "force=False" in msg1

    alliances_df = pl.read_csv(settings.tables_dir / "council_alliances.csv")
    assert alliances_df.columns == ["country_a", "country_b", "agreement_rate", "shared_votes"]
    assert alliances_df.height == 2
    assert "GR" in alliances_df["country_a"].to_list()
    assert "EL" not in alliances_df["country_a"].to_list()

    stats_df = pl.read_csv(settings.tables_dir / "council_country_stats.csv")
    assert stats_df.columns == [
        "geo",
        "total_votes",
        "with_majority_pct",
        "against_pct",
        "abstain_pct",
        "qmv_pop_share_pct",
    ]
    assert stats_df.height == 27
    assert set(stats_df["geo"].to_list()) == set(EU27_COUNTRIES)
    assert stats_df["qmv_pop_share_pct"].sum() == pytest.approx(100.0, abs=0.1)

    cohesion_df = pl.read_csv(settings.tables_dir / "ep10_cohesion.csv")
    assert cohesion_df.columns == ["geo", "mep_count", "votes_analyzed", "mean_agreement_index"]
    cohesion_by_geo = {r["geo"]: r for r in cohesion_df.iter_rows(named=True)}
    assert cohesion_by_geo["FR"]["mean_agreement_index"] == pytest.approx(0.25)
    assert cohesion_by_geo["GR"]["mean_agreement_index"] == pytest.approx(1.0)
    assert cohesion_by_geo["IE"]["votes_analyzed"] == 1  # Vote 102 had only 'B'

    # Second run without force must hit disk cache with 0 HTTP requests
    seen_requests.clear()
    fetch_votes_and_coalitions(settings, force=False)
    assert seen_requests == []

    # Run with force=True must re-fetch
    fetch_votes_and_coalitions(settings, force=True)
    assert len(seen_requests) > 0


def test_fetch_votes_and_coalitions_howtheyvote_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    settings = AppSettings(project_root=tmp_path)
    _write_eu27_population_csv(settings.tables_dir / "eurostat_eu27_population.csv")

    htv_countries_gz = gzip.compress(b"code,iso_alpha_2,label\nFRA,FR,France\nGRC,GR,Greece\n")
    htv_votes_gz = gzip.compress(
        b"id,timestamp,display_title\n"
        b"90,2024-05-01 10:00:00,EP9 vote\n"
        b"200,2024-09-10 12:00:00,EP10 AI Act\n"
    )
    htv_member_votes_gz = gzip.compress(
        b"vote_id,member_id,position,country_code\n"
        b"90,1,AGAINST,FRA\n"
        b"200,1,FOR,FRA\n"
        b"200,2,FOR,FRA\n"
        b"200,3,ABSTENTION,GRC\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path

        if host == "api.europescope.eu":
            if path == "/v1/council/summary":
                return httpx.Response(200, json={"total_votes": 1})
            if path == "/v1/council/alliances":
                return httpx.Response(
                    200,
                    json={
                    "total": 1,
                    "edges": [
                        {
                            "country_a": "FR",
                            "country_b": "IE",
                            "shared_votes": 10,
                            "similarity": 0.9,
                        }
                    ],
                    },
                )
            if path.startswith("/v1/countries/") and path.endswith("/council"):
                return httpx.Response(
                    200,
                    json={"counts": {"for": 10, "against": 0, "abstained": 0}},
                )
            if path == "/v1/council/votes":
                return httpx.Response(200, json={"total": 0, "results": []})
            # Simulate EP10 CSV outage on EuropeScope -> triggers fallback
            return httpx.Response(503, text="EuropeScope CSV unavailable")

        if host == "api.github.com":
            return httpx.Response(
                200,
                json={
                    "tag_name": "2026-11-28",
                    "assets": [
                        {
                            "name": "countries.csv.gz",
                            "browser_download_url": "https://htv.test/countries.csv.gz",
                        },
                        {
                            "name": "votes.csv.gz",
                            "browser_download_url": "https://htv.test/votes.csv.gz",
                        },
                        {
                            "name": "member_votes.csv.gz",
                            "browser_download_url": "https://htv.test/member_votes.csv.gz",
                        },
                    ],
                },
            )
        if host == "htv.test":
            if path == "/countries.csv.gz":
                return httpx.Response(200, content=htv_countries_gz)
            if path == "/votes.csv.gz":
                return httpx.Response(200, content=htv_votes_gz)
            if path == "/member_votes.csv.gz":
                return httpx.Response(200, content=htv_member_votes_gz)
        raise AssertionError(f"Unexpected request: {request.url}")

    monkeypatch.setattr(
        "eu_interests.ingestion.europescope.build_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    msg = fetch_votes_and_coalitions(settings, force=False)
    assert "HowTheyVote" in msg

    cohesion_df = pl.read_csv(settings.tables_dir / "ep10_cohesion.csv")
    by_geo = {r["geo"]: r for r in cohesion_df.iter_rows(named=True)}
    assert set(by_geo.keys()) == {"FR", "GR"}
    assert by_geo["FR"]["mep_count"] == 2
    assert by_geo["FR"]["mean_agreement_index"] == pytest.approx(1.0)
    assert by_geo["GR"]["mean_agreement_index"] == pytest.approx(1.0)
