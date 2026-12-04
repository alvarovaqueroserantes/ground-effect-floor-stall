"""Tests for the regulation audit: article segmentation, strike-through handling and value extractors."""

from __future__ import annotations

from pathlib import Path

import pytest

import audit_regs
from audit_regs import (
    Article,
    ParsedDoc,
    RegDoc,
    TextLine,
    changed_articles,
    char_is_struck,
    compare_values,
    ex_bodywork_tolerance,
    ex_min_mass,
    ex_plank,
    ex_sensors,
    list_index_pdfs,
    normalize,
    parse_articles,
    parse_hole_groups,
    plank_consistency,
)


def _lines(texts: list[str], page: int = 1) -> list[TextLine]:
    return [TextLine(page=page, top=float(i), text=t) for i, t in enumerate(texts)]


def test_list_index_pdfs_absolute_and_unique() -> None:
    html = (
        '<a href="/system/files/documents/a_technical_regulations.pdf">x</a>'
        '<a href="https://www.fia.com/system/files/documents/a_technical_regulations.pdf">y</a>'
        '<a href="/sites/default/files/b.PDF">z</a>'
    )
    assert list_index_pdfs(html) == [
        "https://www.fia.com/system/files/documents/a_technical_regulations.pdf",
        "https://www.fia.com/sites/default/files/b.PDF",
    ]


def test_normalize_unifies_plus_minus_and_whitespace() -> None:
    assert normalize("5mm +/- 1mm\n and  Y=+ / -90") == "5mm ± 1mm and Y=±90"


def test_parse_articles_skips_contents_and_rejects_wrapped_numbers() -> None:
    lines = _lines(
        [
            "CONTENTS:",
            "ARTICLE 1: GENERAL PRINCIPLES 4",
            "1.1 Formula 2 Championship",
            "3.2 Component Definition",
            "ARTICLE 1: GENERAL PRINCIPLES",
            "1.1 Formula 2 Championship",
            "Body of 1.1.",
            "ARTICLE 3: AERODYNAMIC COMPONENTS",
            "3.2.2 Plank Assembly",
            "g. The plank must be fixed using fasteners made from grade",
            "12.9 or 10.9 steel.",
            "3.2.3 Wheel Bodywork",
            "ARTICLE 9: TRANSMISSION SYSTEM",
            "9.4 Reverse Gear",
            "9.4 Clutch disengagement",
            "ARTICLE 13: SAFETY STRUCTURES AND HOMOLOGATION",
            "ARTICLE 14: SAFETY EQUIPMENT",
            "14.1 General Principles",
        ]
    )
    articles = parse_articles(lines)
    assert list(articles) == ["1.1", "3.2.2", "3.2.3", "9.4", "9.4#2", "14.1"]
    assert "12.9 or 10.9 steel." in articles["3.2.2"].text
    assert articles["1.1"].start == 5


def test_parse_articles_parent_spans_children() -> None:
    texts = [
        "1.1 First",
        "ARTICLE 10: SUSPENSION",
        "10.3 Permitted Modifications",
        "10.3.1 A",
        "10.3.2 B",
        "10.4 Tyres",
    ]
    articles = parse_articles(_lines([*texts, "10.4.1 C"]))
    assert "10.3.2 B" in articles["10.3"].text
    assert "10.4 Tyres" not in articles["10.3"].text
    # Without the chapter heading a jump from chapter 1 to 10 is treated as body text.
    assert "10.3" not in parse_articles(_lines(["1.1 First", "10.3 Permitted Modifications"]))


def test_parse_articles_accepts_trailing_dot_layout() -> None:
    lines = _lines(
        ["1.1. All cars must comply", "4. BODYWORK AND DIMENSIONS", "4.2. The plank", "5. WEIGHT", "5.1. The weight"]
    )
    assert list(parse_articles(lines)) == ["1.1", "4.2", "5.1"]


def test_hole_groups_f2_implied_symmetry() -> None:
    text = (
        "f. The plank assembly must have: i. Three designated through-holes of diameter 80mm +/-1.0 mm, which are used "
        "to support the car on the reference plane for physical legality checking and be designated to measure the "
        "plank thickness for physical plank wear measurements. Two of these holes are at XF =1080 Y=90, and one at "
        "XF =2580 Y=0. ii. Four designated through-holes of diameter 50mm +/-1.0 mm, designated to measure the plank "
        "thickness for physical plank wear measurements. One of these holes is at XF =630 Y=0, two holes are at "
        "XF =1830 Y=100, and one at XF =2310 Y=0. g. The plank must be fixed"
    )
    groups = parse_hole_groups(text)
    assert [g["declared_count"] for g in groups] == [3, 4]
    assert all(g["positions_match_declared_count"] for g in groups)
    first = groups[0]
    assert first["diameter_mm"] == 80
    assert first["diameter_tolerance_mm"] == 1
    assert first["used_for_reference_plane_support"]
    assert {(p["x_f_mm"], p["y_mm"]) for p in first["positions"]} == {(1080, 90), (1080, -90), (2580, 0)}
    assert {p["y_sign"] for p in first["positions"] if p["y_mm"] != 0} == {"implied_symmetry"}
    assert not groups[1]["used_for_reference_plane_support"]


def test_hole_groups_f3_explicit_sign() -> None:
    text = (
        "Three designated through-holes of diameter 82mm +/-1.0mm, which show the reference plane. These holes will be "
        "used to support the car on the reference plane. Two of these holes are at XF =1200 Y=+/-90, and one at "
        "XF =2700 Y=0. g. The plank"
    )
    (group,) = parse_hole_groups(text)
    assert group["diameter_mm"] == 82
    assert {p["y_sign"] for p in group["positions"] if p["y_mm"] != 0} == {"explicit"}


def test_min_mass_uses_effective_value() -> None:
    values = ex_min_mass("The mass of the car, without fuel, must not be less than 725 kg at all times.")
    assert values["min_mass_kg"] == 725
    assert values["without_fuel_stated"]
    both = ex_min_mass("must not be less than 722 725 kg")
    assert both["min_mass_kg"] == 725
    assert both["numbers_in_effective_clause"] == [722, 725]


def test_plank_extractor_reads_extents_and_thickness() -> None:
    text = normalize(
        "The upper surface of the plank assembly must lie at Z=0. The plank assembly must be symmetrically arranged "
        "about Y=0. The forward edge of the plank assembly must lie at XF =480. The rearmost edge of the plank "
        "assembly must lie at XR= -434. The thickness when new must be 5mm ± 0.5 mm. A minimum thickness of 4mm will "
        "be accepted due to wear and must be respected at least in one position at the peripheries of the designated "
        "holes. No part of any fastener may be more than 5mm below the reference plane. Fasteners which are M6."
    )
    values = ex_plank(text)
    assert values["forward_edge_x_f_mm"] == 480
    assert values["rear_edge_x_r_mm"] == -434
    assert values["thickness_new_mm"] == 5
    assert values["thickness_tolerance_mm"] == 0.5
    assert values["thickness_min_after_wear_mm"] == 4
    assert values["wear_rule_at_least_one_position_on_hole_peripheries"]
    assert values["fastener_max_below_reference_plane_mm"] == 5
    assert values["fastener_m6"]


def test_bodywork_tolerance_flags_missing_sign() -> None:
    values = ex_bodywork_tolerance(
        "A tolerance of Z=±5mm will be accepted for parts on the Z=0 plane, with 375 ≤ Y ≤ 375"
    )
    assert values["z_tolerance_on_z0_plane_mm"] == 5
    assert values["z0_band_lower_bound_sign_missing_in_text"]
    fixed = ex_bodywork_tolerance("with -375 ≤ Y ≤ 375")
    assert not fixed["z0_band_lower_bound_sign_missing_in_text"]


def test_sensor_whitelist_parsing() -> None:
    text = (
        "6.8. Only the following sensors are allowed in addition to the car’s original sensor equipment: o One brake "
        "pressure sensor o Two laser ride height sensors o Four damper travel potentiometers o One 3-axis "
        "accelerometer 6.9. Sensors and acquisition systems may only be fitted for the sole purpose of passive data "
        "acquisition."
    )
    values = ex_sensors(text)
    assert values["explicit_sensor_whitelist"] == {
        "brake pressure sensor": 1,
        "laser ride height sensors": 2,
        "damper travel potentiometers": 4,
        "3-axis accelerometer": 1,
    }
    assert values["laser_ride_height_sensors_whitelisted"] == 2
    assert values["passive_acquisition_only"]


def test_char_is_struck_distinguishes_strike_from_underline() -> None:
    char = {"x0": 10.0, "x1": 16.0, "top": 100.0, "bottom": 111.0}
    assert char_is_struck(char, [(9.0, 17.0, 105.8)])
    assert not char_is_struck(char, [(9.0, 17.0, 110.9)])  # underline near the baseline
    assert not char_is_struck(char, [(20.0, 30.0, 105.8)])  # rule elsewhere on the line


def test_compare_values_flattens_nested() -> None:
    diff = compare_values({"a": 1, "b": {"c": 2}}, {"a": 1, "b": {"c": 3}, "d": True})
    assert diff == [{"key": "b.c", "left": 2, "right": 3}, {"key": "d", "left": None, "right": True}]


def _parsed(key: str, articles: dict[str, str]) -> ParsedDoc:
    doc = RegDoc(key, "F2", 2025, "t", "i", "d", "https://www.fia.com/x.pdf", "test", "primary", "fia_std")
    parsed = ParsedDoc(doc=doc, lines=[], raw_pages=[])
    parsed.articles = {k: Article(id=k, title="", page=1, start=0, text=v) for k, v in articles.items()}
    return parsed


def test_changed_articles_splits_cosmetic_changes() -> None:
    left = _parsed(
        "l", {"1.8": "the FIA technical delegate", "4.1": "less than 722 kg", "5.1": "same", "9.3.2": "shims"}
    )
    right = _parsed("r", {"1.8": "the FIA Technical Delegate.", "4.1": "less than 725 kg", "5.1": "same"})
    result = changed_articles(left, right, neutral_series=False)
    assert result["changed_substantive"] == ["4.1"]
    assert result["changed_case_or_punctuation_only"] == ["1.8"]
    assert result["only_left"] == ["9.3.2"]


def test_changed_articles_neutralises_series_names() -> None:
    left = _parsed("l", {"1.1": "The Formula 2 Championship and the F2 Promoter"})
    right = _parsed("r", {"1.1": "The Formula 3 Championship and the F3 Promoter"})
    assert changed_articles(left, right, neutral_series=True)["changed"] == []


def test_plank_consistency_inference() -> None:
    values = {
        "forward_edge_x_f_mm": 480,
        "rear_edge_x_r_mm": -434,
        "hole_groups": [{"diameter_mm": 80, "positions": [{"x_f_mm": 1080, "y_mm": 90}, {"x_f_mm": 2580, "y_mm": 0}]}],
    }
    result = plank_consistency(values, 3135)
    assert result["plank_length_mm"] == 2221
    assert result["all_holes_inside_plank"]
    assert not plank_consistency(values, None)["computed"]


@pytest.mark.data
def test_f3_issue5_mass_strike_through_on_real_pdf() -> None:
    pdf = audit_regs.regs_dir() / "2025_fia_formula_3_technical_regulations_-_issue_5_-_2025.07.23.pdf"
    if not Path(pdf).exists():
        pytest.skip("F3 2025 Issue 5 PDF not downloaded under ADTFS_DATA_ROOT")
    lines, _ = audit_regs.extract_lines(pdf)
    articles = parse_articles(lines)
    assert ex_min_mass(normalize(articles["4.1"].text))["min_mass_kg"] == 725
    assert "722" in articles["4.1"].struck_text
    assert articles["3.2.2"].page == 9
