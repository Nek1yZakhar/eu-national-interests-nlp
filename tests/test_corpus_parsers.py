"""Offline unit tests for PlenaryEP and EUR-Lex CELLAR corpus parsers (TICKET-04)."""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import httpx
import pytest

from eu_interests.config import AppSettings
from eu_interests.ingestion.cellar import (
    CELLAR_SPARQL_URL,
    extract_cellar_text,
    fetch_cellar_acts,
    parse_sparql_candidates,
)
from eu_interests.ingestion.plenary_ep import (
    classify_domain_hint,
    fetch_plenary_speeches,
    normalize_country,
    normalize_date,
    sample_plenary_from_zip,
    schema_probe,
)
from eu_interests.schemas import CorpusDocument


def _long_text(anchor_phrase: str, filler_words: int = 85) -> str:
    return f"{anchor_phrase} " + " ".join(["parliament"] * filler_words)


def test_schema_probe_logs_keys_and_resolves_aliases(caplog: pytest.LogCaptureFixture) -> None:
    sample = {
        "speech_id": "sp-101",
        "mep_country": "France",
        "sitting_date": "2024-05-12T10:00:00Z",
        "speech_text": _long_text("Artificial intelligence regulation"),
        "debate_title": "AI Act Plenary",
        "mep_name": "Jean Dupont",
        "ep_group": "Renew",
    }
    with caplog.at_level(logging.INFO):
        mapping = schema_probe(sample)

    assert mapping["doc_id"] == "speech_id"
    assert mapping["country"] == "mep_country"
    assert mapping["date"] == "sitting_date"
    assert mapping["text"] == "speech_text"
    assert mapping["title"] == "debate_title"
    assert mapping["speaker"] == "mep_name"
    assert mapping["political_group"] == "ep_group"
    assert "speech_text" in caplog.text
    assert "mep_country" in caplog.text


def test_normalize_country_and_date() -> None:
    assert normalize_country("FR") == "FR"
    assert normalize_country("FRA") == "FR"
    assert normalize_country("France") == "FR"
    assert normalize_country("Republic of Ireland") == "IE"
    assert normalize_country("BEL") == "BE"
    assert normalize_country("austria") == "AT"
    assert normalize_country({"code": "EE"}) == "EE"
    assert normalize_country("DE") is None
    assert normalize_country(None) is None

    assert normalize_date("2024-03-15") == "2024-03-15"
    assert normalize_date("2023-11-02T14:30:00+00:00") == "2023-11-02"
    assert normalize_date("14/06/2022") == "2022-06-14"
    assert normalize_date("20210109") == "2021-01-09"
    assert normalize_date("not-a-date") is None
    assert normalize_date("") is None


def test_classify_domain_hint_all_four_domains() -> None:
    assert (
        classify_domain_hint("New rules on Artificial Intelligence and GDPR digital platforms.")
        == "tech_regulation_ai"
    )
    assert (
        classify_domain_hint("Schengen border enforcement, Frontex asylum and migration policy.")
        == "migration_demography_identity"
    )
    assert (
        classify_domain_hint("Corporate tax harmonisation, fiscal rules and single market.")
        == "economy_tax_competitiveness"
    )
    assert (
        classify_domain_hint(
            "European strategic autonomy, subsidiarity, treaty veto and defence."
        )
        == "sovereignty_institutions_foreign"
    )
    assert classify_domain_hint("Greetings to all citizens present in the chamber today.") is None


def test_deterministic_reservoir_sampling_from_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "plenaryep_test.jsonl.zip"
    domain_phrases = {
        "tech_regulation_ai": "Digital platform regulation and artificial intelligence governance",
        "migration_demography_identity": "Asylum seekers, Schengen border and migration policy",
        "economy_tax_competitiveness": "Corporate tax reform, fiscal discipline and single market",
        "sovereignty_institutions_foreign": "Strategic autonomy, sovereignty and defence treaty",
    }
    countries = ("FR", "IE", "BE", "AT", "EE")

    lines: list[str] = []
    # Add short / old / non-target noise records that must be filtered out
    lines.append(
        json.dumps(
            {
                "id": "old_1",
                "country": "FR",
                "date": "2018-12-31",
                "text": _long_text("Digital artificial intelligence"),
            }
        )
    )
    lines.append(
        json.dumps(
            {
                "id": "short_1",
                "country": "FR",
                "date": "2024-01-10",
                "text": "Too short artificial intelligence speech.",
            }
        )
    )
    lines.append(
        json.dumps(
            {
                "id": "other_country",
                "country": "DE",
                "date": "2024-01-10",
                "text": _long_text("Digital artificial intelligence"),
            }
        )
    )

    idx = 0
    for country in countries:
        for domain, phrase in domain_phrases.items():
            for rep in range(30):  # > 25 per stratum to exercise Algorithm R
                idx += 1
                lines.append(
                    json.dumps(
                        {
                            "id": f"{country}_{domain}_{rep}",
                            "country": "France" if country == "FR" else country,
                            "date": "2024-02-20",
                            "title": f"Debate {idx}",
                            "speaker": f"MEP {idx}",
                            "political_group": "EPP",
                            "text": _long_text(phrase, filler_words=82),
                        }
                    )
                )

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("plenaryep.jsonl", "\n".join(lines) + "\n")

    run_a = sample_plenary_from_zip(zip_path, random_seed=42, per_stratum_capacity=25)
    run_b = sample_plenary_from_zip(zip_path, random_seed=42, per_stratum_capacity=25)
    run_diff = sample_plenary_from_zip(zip_path, random_seed=99, per_stratum_capacity=25)

    assert len(run_a) == 500
    assert [d.doc_id for d in run_a] == [d.doc_id for d in run_b]
    assert [d.doc_id for d in run_a] != [d.doc_id for d in run_diff]
    for doc in run_a:
        assert isinstance(doc, CorpusDocument)
        assert doc.source == "plenary_ep"
        assert doc.word_count >= 80
        assert doc.date >= "2019-01-01"
        assert doc.country in countries


def test_parse_sparql_candidates_dedup_and_date_filter() -> None:
    payload = {
        "results": {
            "bindings": [
                {
                    "celex": {"value": "32024R1689"},
                    "date": {"value": "2024-06-13"},
                    "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
                    "title": {"value": "Artificial Intelligence Act"},
                },
                {
                    "celex": {"value": "32024R1689"},
                    "date": {"value": "2024-06-13"},
                    "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
                    "title": {"value": "Duplicate entry"},
                },
                {
                    "celex": {"value": "32018R1807"},
                    "date": {"value": "2018-11-14"},
                    "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
                    "title": {"value": "Pre-2020 act"},
                },
            ]
        }
    }
    candidates = parse_sparql_candidates(payload)
    assert len(candidates) == 1
    assert candidates[0].celex == "32024R1689"
    assert candidates[0].resource_type == "REG"
    assert candidates[0].date == "2024-06-13"


def test_extract_cellar_text_recitals_and_p_fallback() -> None:
    recital_words = " ".join(["trustworthy"] * 120)
    xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <html xmlns="http://www.w3.org/1999/xhtml">
      <head><script>alert('ignore');</script><style>.x{{color:red}}</style></head>
      <body>
        <div class="eli-main-title">
          <p class="oj-doc-ti">Regulation on Artificial Intelligence</p>
        </div>
        <div id="pbl_1" class="eli-subdivision">
          <p id="cit_1" class="oj-normal">
            Having regard to the Treaty on the Functioning of the European Union.
          </p>
          <div id="rct_1" class="eli-subdivision">
            <p class="oj-normal">
              (1) The purpose of this Regulation is to improve the functioning
              of the internal market {recital_words}.
            </p>
          </div>
        </div>
      </body>
    </html>
    """
    title, text = extract_cellar_text(xhtml, fallback_title="Fallback")
    assert title == "Regulation on Artificial Intelligence"
    assert "alert" not in text
    assert "color:red" not in text
    assert "Having regard to the Treaty" in text
    assert len(text) <= 4000
    assert len(text.split()) >= 80

    # Fallback to <p> blocks when no pbl_/rct_ markers exist
    fallback_body = " ".join(["competitiveness"] * 95)
    plain_html = f"""<html><body>
      <p>Official Journal of the European Union</p>
      <p>EN</p>
      <p>L series</p>
      <p>Digital Single Market competitiveness framework: {fallback_body}.</p>
    </body></html>"""
    fb_title, fb_text = extract_cellar_text(plain_html, fallback_title="Digital Market Proposal")
    assert fb_title == "Digital Market Proposal"
    assert "Official Journal of the European Union" not in fb_text
    assert "Digital Single Market competitiveness framework" in fb_text
    assert len(fb_text.split()) >= 80


def test_fetch_cellar_acts_handles_404_406_pdf_and_writes_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("eu_interests.ingestion.cellar.POLITE_SLEEP_SECONDS", 0.0)
    settings = AppSettings(project_root=tmp_path)

    sparql_bindings = [
        {
            "celex": {"value": "32024R0001"},
            "date": {"value": "2024-04-01"},
            "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
            "title": {"value": "Missing 404 Act"},
        },
        {
            "celex": {"value": "32024R0002"},
            "date": {"value": "2024-04-02"},
            "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
            "title": {"value": "Not Acceptable 406 Act"},
        },
        {
            "celex": {"value": "32024R0003"},
            "date": {"value": "2024-04-03"},
            "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
            "title": {"value": "PDF Only Act"},
        },
        {
            "celex": {"value": "32024R1689"},
            "date": {"value": "2024-06-13"},
            "rt": {"value": "http://publications.europa.eu/resource/authority/resource-type/REG"},
            "title": {"value": "Artificial Intelligence Regulation"},
        },
    ]

    valid_recital = " ".join(["compliance"] * 100)
    valid_xhtml = (
        "<html><body>"
        "<div class='eli-main-title'>Artificial Intelligence Regulation</div>"
        f"<div id='rct_1'><p>(1) Harmonised AI rules: {valid_recital}.</p></div>"
        "</body></html>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CELLAR_SPARQL_URL:
            return httpx.Response(200, json={"results": {"bindings": sparql_bindings}})
        if url.endswith("32024R0001"):
            return httpx.Response(404, text="not found")
        if url.endswith("32024R0002"):
            return httpx.Response(406, text="not acceptable")
        if url.endswith("32024R0003"):
            return httpx.Response(
                200,
                headers={"Content-Type": "application/pdf"},
                content=b"%PDF-1.4 fake",
            )
        if url.endswith("32024R1689"):
            return httpx.Response(
                200,
                headers={"Content-Type": "application/xhtml+xml;charset=UTF-8"},
                text=valid_xhtml,
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        "eu_interests.ingestion.cellar.build_http_client",
        lambda timeout=30.0, read_timeout=60.0: httpx.Client(
            transport=httpx.MockTransport(_handler)
        ),
    )

    summary = fetch_cellar_acts(settings, force=True)
    assert "1 acts" in summary
    out_file = settings.data_raw_dir / "cellar_acts.jsonl"
    assert out_file.exists()
    records = [
        CorpusDocument.model_validate_json(line)
        for line in out_file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(records) == 1
    assert records[0].doc_id == "cellar_32024R1689"
    assert records[0].country == "EU27_2020"
    assert records[0].source == "cellar_eu_law"
    assert records[0].domain_hint == "tech_regulation_ai"

    # Cached call without force skips network
    cached_summary = fetch_cellar_acts(settings, force=False)
    assert "Cached CELLAR corpus ready" in cached_summary


def test_fetch_plenary_speeches_uses_cache_when_present(tmp_path: Path) -> None:
    settings = AppSettings(project_root=tmp_path)
    out_file = settings.data_raw_dir / "plenaryep_subset.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    doc = CorpusDocument(
        doc_id="ep_FR_1",
        source="plenary_ep",
        country="FR",
        date="2024-01-15",
        text=_long_text("Strategic autonomy"),
        word_count=87,
    )
    out_file.write_text(doc.model_dump_json() + "\n", encoding="utf-8")

    msg = fetch_plenary_speeches(settings, force=False)
    assert "Cached PlenaryEP corpus ready (1 speeches)" in msg


def test_plenary_ep_nested_speaker_and_paragraphs_en(tmp_path: Path) -> None:
    zip_path = tmp_path / "plenaryep_v2_real_shape.jsonl.zip"
    records = [
        {
            "id": "230116-14-7",
            "date": "2023-01-16T00:00:00",
            "debate_title": "30th Anniversary of the Single Market (debate)",
            "speaker": [
                {
                    "mep_id": "197627",
                    "speaker_name": "Virginie JORON",
                    "country": "FRA",
                    "group": "Identity and Democracy Group",
                    "group_code": "ID",
                }
            ],
            "paragraphs_en": [
                "Mr President, today we debate the single market and competitiveness.",
                " ".join(["fiscal"] * 85),
            ],
        },
        {
            "id": "230116-14-24",
            "date": "2023-01-16T00:00:00",
            "debate_title": "AI Governance (debate)",
            "speaker": [
                {
                    "mep_id": "129164",
                    "speaker_name": "Tom VANDENKENDELAERE",
                    "country": "BEL",
                    "group": "Group of the European People's Party",
                    "group_code": "PPE",
                }
            ],
            "paragraphs_en": [
                "Artificial intelligence regulation requires trustworthy digital safeguards.",
                " ".join(["algorithm"] * 85),
            ],
        },
    ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "plenaryep_26-10-20.jsonl",
            "\n".join(json.dumps(r) for r in records) + "\n",
        )

    docs = sample_plenary_from_zip(zip_path, random_seed=42, per_stratum_capacity=25)
    assert len(docs) == 2
    by_country = {d.country: d for d in docs}
    assert set(by_country) == {"FR", "BE"}
    assert by_country["FR"].speaker == "Virginie JORON"
    assert by_country["FR"].political_group == "Identity and Democracy Group"
    assert by_country["FR"].domain_hint == "economy_tax_competitiveness"
    assert by_country["BE"].domain_hint == "tech_regulation_ai"
    assert by_country["BE"].date == "2023-01-16"
    assert not by_country["FR"].text.startswith("[")
