"""Tests for the F2/F3 results audit: listing parsers, title classification, sampling, PDF table parsing, citations.

Every classification-table fixture below is synthetic (invented names, teams, times, distances and notice wording).
No line is copied from a stored results PDF (review finding 26, orchestrator decision D4).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from adtfs.core.provenance import write_sidecar

import audit_results
from audit_common import TERMS_FIA_DOCUMENT, TERMS_PROMOTER_RESULTS, TERMS_PROMOTER_RESULTS_RESERVED, read_sidecar
from audit_results import (
    DocRow,
    classify_title,
    match_venue,
    parse_classification_text,
    parse_document_rows,
    parse_event_options,
    parse_season_options,
    parse_technical_report_text,
    pick_sample,
    regenerate_sample,
    session_from_heading,
    terms_for_sample,
    time_to_seconds,
)

_F2 = "/documents/championships/formula-2-championship-44/season/season-2024-2043"
LISTING = (
    f'<select><option value="{_F2}">SEASON 2024</option>'
    '<option value="/documents/season/season-2024-2043/championships/fia-formula-3-championship-1012">F3</option>'
    f'<option value="{_F2}/event/Spanish%20Grand%20Prix">Spanish Grand Prix</option>'
    f'<option value="{_F2}/event/Italian%20Grand%20Prix">Italian Grand Prix</option></select>'
)

ROWS_WRAPPED = (
    '<li class="document-row key-2"><div class="node">'
    '<a href="/system/files/decision-document/2025_barcelona_event_-_f2_qualifying_-_final_classification.pdf"'
    " download>"
    '<div class="title"><div class="field field-name-title-field"><div class="field-items">'
    '<div class="field-item even">Doc 20 - F2 Qualifying - final classification</div></div></div></div>'
    '<div class="panel-separator"></div><div class="published">'
    '<span  class="date-display-single">30.05.25 19:54</span></div></a></div></li>'
)

ROWS_PLAIN = (
    '<li class="document-row key-69"> <a href="/sites/default/files/decision-document/'
    '2024 Monza Event - F2 Team Championship - Monza 2024.pdf" download target="_blank">'
    '<div class="file-type"> <div class="pdf"></div> </div>'
    ' <div class="title"> Doc 69 - F2 Team Championship - Monza 2024 </div>'
    '<div class="published"> Published on <span class="date-display-single">01.09.24 13:51</span> CET </div>'
    " </a> </li>"
)


def test_parse_event_and_season_options() -> None:
    events = parse_event_options(LISTING)
    assert set(events) == {"Spanish Grand Prix", "Italian Grand Prix"}
    assert events["Spanish Grand Prix"].startswith("https://www.fia.com/documents/")
    seasons = parse_season_options(LISTING, "formula-2-championship-44")
    assert list(seasons) == ["SEASON 2024"]


def test_parse_document_rows_both_markups() -> None:
    (wrapped,) = parse_document_rows(ROWS_WRAPPED)
    assert wrapped.title == "Doc 20 - F2 Qualifying - final classification"
    assert wrapped.published == "30.05.25 19:54"
    (plain,) = parse_document_rows(ROWS_PLAIN)
    assert plain.title == "Doc 69 - F2 Team Championship - Monza 2024"
    assert " " not in plain.url
    assert plain.url.endswith("2024%20Monza%20Event%20-%20F2%20Team%20Championship%20-%20Monza%202024.pdf")
    assert plain.file_name == "2024 Monza Event - F2 Team Championship - Monza 2024.pdf"


@pytest.mark.parametrize(
    ("label", "venue"),
    [
        ("Barcelona", "barcelona"),
        ("Spanish Grand Prix", "barcelona"),
        ("Spielberg", "red_bull_ring"),
        ("Austrian Grand Prix", "red_bull_ring"),
        ("Spa-Francorchamps", "spa"),
        ("Belgian Grand Prix", "spa"),
        ("Monza", "monza"),
        ("Gran Premio Monza", "monza"),
        ("Italian Grand Prix", "monza"),
        ("Hungarian Grand Prix", None),
    ],
)
def test_match_venue(label: str, venue: str | None) -> None:
    assert match_venue(label) == venue


@pytest.mark.parametrize(
    ("title", "kind", "session", "status"),
    [
        ("Doc 54 - F2 Race 2 (Feature) - final classification", "classification", "feature", "final"),
        ("Doc 24 - F2 Race 1 - provisional classification", "classification", "race_1", "provisional"),
        ("Doc 38 - F3 Qualifying - Final Result", "classification", "qualifying", "final"),
        ("Doc 9 - F2 Practice - classification", "classification", "practice", None),
        ("Doc 57 - F3 Feature Race - Final Grid", "starting_grid", "feature", "final"),
        ("Doc 53 - F2 Technical Delegates Report 5", "technical_delegate_report", None, None),
        (
            "Doc 48 - INFRINGEMENT - Car 12 - failed to stay above minimum delta time in 2 sectors",
            "stewards",
            None,
            None,
        ),
        (
            "Doc 62 - DECISION - Race 2 - Decision in Lieu of Final Classification",
            "classification",
            "race_2",
            "decision_in_lieu_of_final",
        ),
        ("Doc 1 - Circuit Map - Barcelona 2025", "circuit_map", None, None),
        ("Doc 12 - F2 Best Sector Times", "timing_detail", None, None),
    ],
)
def test_classify_title(title: str, kind: str, session: str | None, status: str | None) -> None:
    info = classify_title(title)
    assert (info["kind"], info["session"], info["status"]) == (kind, session, status)


def _row(title: str, name: str = "x.pdf") -> DocRow:
    return DocRow(title=title, url=f"https://www.fia.com/system/files/decision-document/{name}", published=None)


def test_pick_sample_prefers_final_and_supports_doc_numbers() -> None:
    rows = [
        _row("Doc 36 - F2 Race 2 (Feature) - provisional classification"),
        _row("Doc 54 - F2 Race 2 (Feature) - final classification"),
        _row("Doc 19 - F2 Technical Delegates Report 2"),
        _row("Doc 53 - F2 Technical Delegates Report 5"),
        _row("Doc 70 - F3 Sprint Race - Final Classification"),
    ]
    assert pick_sample(rows, "feature_final") == rows[1]
    assert pick_sample(rows, "technical_report_last") == rows[3]
    assert pick_sample(rows, "doc:70") == rows[4]
    assert pick_sample(rows, "qualifying_final") is None


def test_pick_sample_prefers_decision_in_lieu_over_provisional() -> None:
    rows = [
        _row("Doc 5 - Race 2 (Feature) - Provisional classification"),
        _row("Doc 9 - DECISION - Race 2 - Decision in Lieu of Final Classification"),
    ]
    assert pick_sample(rows, "feature_final") == rows[1]
    assert pick_sample(rows, "feature_provisional") == rows[0]
    rows.append(_row("Doc 11 - Race 2 - final classification"))
    assert pick_sample(rows, "feature_final") == rows[2]


def test_time_to_seconds() -> None:
    assert time_to_seconds("1:25.180") == pytest.approx(85.18)
    assert time_to_seconds("58:49.191") == pytest.approx(3529.191)
    assert time_to_seconds("1:02:03.500") == pytest.approx(3723.5)
    assert time_to_seconds("bad") is None


# Synthetic tables: invented drivers, teams, times, distance and notice wording.
SESSION_PAGE = """Title EX Qualifying - final classification
NO DRIVER NAT TEAM TIME LAPS % GAP INT KM/H TIME OF DAY
1 7 Alex EXAMPLE Sample Racing One 1:31.500 11 100.000 200.000 10:15:30
2 12 Sam PLACEHOLDER Test Team Two 1:31.900 10 100.437 0.400 0.400 199.125 10:16:02
"""

RACE_PAGE = """SYNTHETIC SERIES 2031 - Example Ring
Feature Race Final Classification after 20 Laps - 101.700 km
NO DRIVER NAT TEAM LAPS TIME GAP INT KM/H FASTEST ON PTS
1 5 Jo SPECIMEN Demo Motorsport 20 32:10.000 189.741 1:34.250 7 25
2 9 Kim MOCKUP Fixture Racing 20 32:12.500 2.500 2.500 189.495 1:34.400 9 18
© 2031 Example Timing Services Limited
SYNTHETIC NOTICE - rows may not be reproduced or stored in a retrieval system without permission
"""


def test_parse_session_classification_leader_without_gap() -> None:
    result = parse_classification_text(["cover", SESSION_PAGE])
    assert result["layout"] == "session"
    assert result["table_page"] == 2
    assert result["classified_rows_parsed"] == 2
    assert result["p1_best_lap_s"] == pytest.approx(91.5)
    assert result["p1_laps"] == 11
    assert result["p1_best_lap_average_speed_kmh"] == pytest.approx(200.0)  # not the 100.000 % column
    assert result["derived_lap_length_from_speed_m"] == pytest.approx(5083.3, abs=0.1)
    assert not result["has_sector_columns"]
    assert not result["has_speed_trap_column"]
    assert not result["copyright_notice_restricts_reproduction_and_storage"]
    assert result["copyright_holder"] is None


def test_parse_race_classification_with_header_distance_and_notice() -> None:
    result = parse_classification_text([RACE_PAGE])
    assert result["layout"] == "race"
    assert result["table_page"] == 1
    assert result["table_heading"].startswith("Feature Race Final Classification")
    assert result["p1_laps"] == 20
    assert result["p1_race_time_s"] == pytest.approx(1930.0)
    assert result["p1_fastest_lap_s"] == pytest.approx(94.25)
    assert result["p1_fastest_lap_on_lap"] == 7
    assert result["p1_average_speed_kmh"] == pytest.approx(189.741)
    assert result["derived_lap_length_from_header_m"] == pytest.approx(5085.0, abs=0.1)
    assert result["derived_lap_length_from_speed_m"] == pytest.approx(5086.1, abs=0.1)
    assert result["copyright_notice_restricts_reproduction_and_storage"]
    assert result["copyright_holder"] == "Example Timing Services Limited (2031)"


def test_session_from_heading() -> None:
    assert session_from_heading("Feature Race Final Classification after 20 Laps - 101.700 km") == "feature"
    assert session_from_heading("Qualifying Session Final Classification") == "qualifying"
    assert session_from_heading(None) is None


def test_technical_report_flags() -> None:
    text = "The skid planks and brake discs were checked for nomination and thickness on car numbers 4, 6 and 9."
    flags = parse_technical_report_text([text])
    assert flags["mentions_skid_plank_thickness_check"]
    assert not flags["numeric_plank_thickness_published"]


def test_terms_for_sample() -> None:
    reserved = parse_classification_text([RACE_PAGE])
    plain = parse_classification_text([SESSION_PAGE])
    assert terms_for_sample("feature_final", reserved) is TERMS_PROMOTER_RESULTS_RESERVED
    assert terms_for_sample("qualifying_final", plain) is TERMS_PROMOTER_RESULTS
    assert terms_for_sample("technical_report_last", None) is TERMS_FIA_DOCUMENT


def _store(root: Path, series: str, season: int, venue: str, row: DocRow) -> Path:
    path = root / "raw" / "results" / series.lower() / str(season) / venue / row.file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.7\n% synthetic placeholder\n")
    write_sidecar(path, source_url=row.url, licence="LicenseRef-FIA-copyright (c) FIA; prose", research_only=True)
    return path


def test_regenerate_sample_parses_stored_file_and_flags_reserved(
    data_root_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row("Doc 3 - Feature Race - Final Classification", "ex_feature_final.pdf")
    path = _store(data_root_tmp, "F3", 2031, "example", row)
    monkeypatch.setattr(audit_results, "pdf_pages", lambda _path: ["cover", RACE_PAGE])
    sample = regenerate_sample(
        "F3", 2031, "example", "feature_final", rows=[row], previous_samples=[], parser_sha256="abc"
    )
    assert sample["status"] == "cited"
    assert sample["document"]["retention"] == "remove_under_d4"
    assert sample["document"]["sidecar_terms_updated_this_run"]
    assert sample["parse_record"] == {
        "parsed_utc": sample["parse_record"]["parsed_utc"],
        "parser_sha256": "abc",
        "carried": False,
    }
    citation = sample["citations"]
    assert citation["document_url"] == row.url
    assert citation["document_sha256"] == read_sidecar(path).sha256
    assert citation["table_page"] == 2
    assert citation["values"]["p1_fastest_lap_on_lap"] == 7
    assert "derived_lap_length_from_speed_m" not in citation["values"]
    assert (read_sidecar(path).licence, read_sidecar(path).research_only) == ("LicenseRef-promoter-copyright", False)
    assert "retrieval system" in read_sidecar(path).notes


def test_regenerate_sample_carries_citations_after_removal(data_root_tmp: Path) -> None:
    row = _row("Doc 3 - Feature Race - Final Classification", "ex_removed.pdf")
    previous = {
        "series": "F3",
        "season": 2031,
        "venue": "example",
        "kind": "feature_final",
        "title": row.title,
        "document": {"url": row.url, "sha256": "f" * 64, "size_bytes": 10},
        "page_count": 2,
        "parsed": {"copyright_notice_restricts_reproduction_and_storage": True, "p1_laps": 20},
        "parse_record": {"parsed_utc": "2031-01-01T00:00:00Z", "parser_sha256": "abc", "carried": False},
        "citations": {"document_url": row.url, "values": {"p1_laps": 20}},
    }
    sample = regenerate_sample(
        "F3", 2031, "example", "feature_final", rows=[row], previous_samples=[previous], parser_sha256="def"
    )
    assert sample["status"] == "cited"
    assert sample["document"]["file_present"] is False
    assert sample["document"]["retention"] == "removed_under_d4"
    assert sample["parse_record"] == {"parsed_utc": "2031-01-01T00:00:00Z", "parser_sha256": "abc", "carried": True}
    assert sample["citations"]["values"] == {"p1_laps": 20}


def test_regenerate_sample_never_fetches_a_new_pick(data_root_tmp: Path) -> None:
    rows = [
        _row("Doc 5 - Race 2 (Feature) - Provisional classification", "ex_provisional.pdf"),
        _row("Doc 9 - DECISION - Race 2 - Decision in Lieu of Final Classification", "ex_decision.pdf"),
    ]
    sample = regenerate_sample(
        "F3", 2031, "example", "feature_final", rows=rows, previous_samples=[], parser_sha256="abc"
    )
    assert sample["status"] == "not_retrieved"
    assert sample["title"] == rows[1].title
    assert sample["document"]["retention"] == "never_stored"
    assert "D4" in sample["reason"]


def test_results_retrieval_is_disabled() -> None:
    assert audit_results.RESULTS_RETRIEVAL_ALLOWED is False
    with pytest.raises(RuntimeError, match="D4"):
        audit_results.collect_listing(None)  # type: ignore[arg-type]
