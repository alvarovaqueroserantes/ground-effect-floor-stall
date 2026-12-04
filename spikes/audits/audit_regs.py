"""Audit 1 (M1, lane regs): FIA Formula 2 / Formula 3 Technical Regulations used by the vehicle packs.

Run from the repository root::

    uv run --project spikes/audits python spikes/audits/audit_regs.py [--write-derived-text]

What it does

1. Lists the technical-regulation PDFs on the FIA F2 (category 829) and F3 (category 106) index pages, so the pack
   registry can version parameters per regulation issue.
2. Downloads the audited documents to ``ADTFS_DATA_ROOT/raw/regulations`` with provenance sidecars (primary: F2 2025
   Issue 3, F3 2025 Issue 4b and Issue 5; supplementary: F2 2024 Issue 4.1 and F3 2024 Issue 2, which apply to the 2024
   results audited in ``audit_results.py``).
3. Extracts line-level text with pdfplumber, removes struck-through characters (FIA change marks), keeps the magenta
   "modified wording" marks, and splits the text into numbered articles with their physical page.
4. Runs one extractor per audited topic (mass, reference plane / plank / floor, setup freedoms, tyre pressure, wing
   configurations, data acquisition, coordinates). Every numeric value reported later comes from these extractors.
5. Compares F2 vs F3, F3 Issue 4b vs Issue 5 and F2 2024 vs 2025, then writes ``sections.regulations`` of
   ``validation/reports/audit_regs_results_dem.json`` with a ``source_manifest``.

Sidecars carry the licence-register values ``LicenseRef-FIA-copyright`` / ``research_only: false`` (register §3.2);
cached PDFs have their sidecar terms brought in line. With ``--write-derived-text`` the extracted article text is
also written to ``ADTFS_DATA_ROOT/raw/regulations/derived`` (internal audit use only; off by default).

Only short excerpts (<= 80 characters) of FIA text are stored; paraphrases live in ``docs/audits/regulations_f2_f3.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from audit_common import (
    TERMS_FIA_REGULATIONS,
    JsonDict,
    PoliteClient,
    build_source_manifest,
    data_root,
    download_with_provenance,
    update_report,
    utc_now_iso,
    write_derived_json,
)

PINK: tuple[float, float, float] = (1.0, 0.0, 1.0)
FOOTER_MARGIN_PT = 70.0
EXCERPT_CHARS = 80

# --------------------------------------------------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RegDoc:
    """One regulation document under audit."""

    key: str
    series: str
    season: int
    title: str
    issue: str
    issue_date: str
    url: str
    source_of_url: str
    role: str  # "primary" or "supplementary"
    layout: str  # "fia_std" (2024+ F2 / 2025 F3 article layout) or "f3_2024" (previous F3 layout)

    @property
    def file_name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


DOCS: tuple[RegDoc, ...] = (
    RegDoc(
        key="f2_2025_iss3",
        series="F2",
        season=2025,
        title="2025 FIA Formula 2 Technical Regulations",
        issue="Issue 3",
        issue_date="2025-03-24",
        url="https://api.fia.com/sites/default/files/documents/2025_fia_formula_2_technical_regulations_-_issue_3_-_2025.03.24.pdf",
        source_of_url="docs/data_sources.md; KB vehicle-03, vehicle-07, vehicle-08",
        role="primary",
        layout="fia_std",
    ),
    RegDoc(
        key="f3_2025_iss4b",
        series="F3",
        season=2025,
        title="2025 FIA Formula 3 Technical Regulations",
        issue="Issue 4b",
        issue_date="2025-03-24",
        url="https://api.fia.com/sites/default/files/documents/2025_fia_formula_3_technical_regulations_-_issue_4b_-_2025.03.24.pdf",
        source_of_url="docs/data_sources.md; KB vehicle-03, vehicle-04",
        role="primary",
        layout="fia_std",
    ),
    RegDoc(
        key="f3_2025_iss5",
        series="F3",
        season=2025,
        title="2025 FIA Formula 3 Technical Regulations",
        issue="Issue 5",
        issue_date="2025-07-23",
        url="https://www.fia.com/system/files/documents/2025_fia_formula_3_technical_regulations_-_issue_5_-_2025.07.23.pdf",
        source_of_url="FIA F3 regulation index https://www.fia.com/regulation/category/106 (KB vehicle verifier note)",
        role="primary",
        layout="fia_std",
    ),
    RegDoc(
        key="f2_2024_iss4_1",
        series="F2",
        season=2024,
        title="2024 FIA Formula 2 Technical Regulations",
        issue="Issue 4.1",
        issue_date="undated in file name",
        url="https://www.fia.com/sites/default/files/2024_fia_formula_2_technical_regulations_-_issue_4.1.pdf",
        source_of_url="FIA F2 regulation index https://www.fia.com/regulation/category/829",
        role="supplementary",
        layout="fia_std",
    ),
    RegDoc(
        key="f3_2024_iss2",
        series="F3",
        season=2024,
        title="2024 FIA Formula 3 Championship Technical Regulations",
        issue="Issue 2",
        issue_date="2024-06-11",
        url="https://www.fia.com/sites/default/files/2024_fia_f3_technical_regulations_-_issue2_-_2024.06.11.pdf",
        source_of_url="FIA F3 regulation index https://www.fia.com/regulation/category/106",
        role="supplementary",
        layout="f3_2024",
    ),
)

INDEX_PAGES: dict[str, str] = {
    "F2": "https://www.fia.com/regulation/category/829",
    "F3": "https://www.fia.com/regulation/category/106",
}

_PDF_HREF = re.compile(r'href="([^"]+?\.pdf)"', re.IGNORECASE)


def list_index_pdfs(html: str, base: str = "https://www.fia.com") -> list[str]:
    """Return the unique absolute PDF links of an FIA regulation index page, in page order."""
    seen: dict[str, None] = {}
    for match in _PDF_HREF.finditer(html):
        href = match.group(1)
        absolute = href if href.startswith("http") else base + href
        seen.setdefault(absolute, None)
    return list(seen)


# --------------------------------------------------------------------------------------------------------------------
# PDF text model
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TextLine:
    """One text line of the regulation body (footers removed)."""

    page: int  # 1-based physical page
    top: float
    text: str  # effective text: struck-through characters removed
    pink_text: str = ""  # characters flagged by the FIA as modified wording (magenta)
    struck_text: str = ""  # characters struck through (deleted wording)


def _is_pink(color: Any) -> bool:
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        return False
    return all(abs(float(c) - p) < 0.05 for c, p in zip(color, PINK, strict=True))


def _thin_rules(objects: Sequence[dict[str, Any]]) -> list[tuple[float, float, float]]:
    """Horizontal hairlines (x0, x1, y_mid) that can strike through text."""
    rules = []
    for obj in objects:
        height = float(obj["bottom"]) - float(obj["top"])
        width = float(obj["x1"]) - float(obj["x0"])
        if height <= 1.5 and width >= 2.0:
            rules.append((float(obj["x0"]), float(obj["x1"]), 0.5 * (float(obj["top"]) + float(obj["bottom"]))))
    return rules


def char_is_struck(char: dict[str, Any], rules: Sequence[tuple[float, float, float]]) -> bool:
    """True when a hairline crosses the middle band of the glyph box (strike-through, not underline)."""
    x_mid = 0.5 * (float(char["x0"]) + float(char["x1"]))
    top, bottom = float(char["top"]), float(char["bottom"])
    height = bottom - top
    return any(x0 <= x_mid <= x1 and top + 0.3 * height <= y <= bottom - 0.15 * height for x0, x1, y in rules)


def _char_key(char: dict[str, Any]) -> tuple[float, float, str]:
    return (round(float(char["x0"]), 2), round(float(char["top"]), 2), str(char["text"]))


def extract_lines(pdf_path: Path) -> tuple[list[TextLine], list[str]]:
    """Return body lines (footers removed, strike-through removed) and the raw text of every page."""
    import pdfplumber
    from pdfplumber.utils.text import extract_text as chars_to_text

    lines: list[TextLine] = []
    raw_pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            rules = _thin_rules([*page.rects, *page.lines])
            struck = {_char_key(c) for c in page.chars if char_is_struck(c, rules)}
            raw_lines = page.extract_text_lines(y_tolerance=5, return_chars=True)
            raw_pages.append("\n".join(str(ln["text"]) for ln in raw_lines))

            def keep(obj: dict[str, Any], _struck: set[tuple[float, float, str]] = struck) -> bool:
                return not (obj.get("object_type") == "char" and _char_key(obj) in _struck)

            effective_page = page.filter(keep)
            effective_lines = effective_page.extract_text_lines(y_tolerance=5)
            for raw in raw_lines:
                top = float(raw["top"])
                if top > float(page.height) - FOOTER_MARGIN_PT:
                    continue
                eff = next((str(e["text"]) for e in effective_lines if abs(float(e["top"]) - top) < 2.5), "")
                chars = raw["chars"]
                pink = [c for c in chars if _is_pink(c.get("non_stroking_color")) and _char_key(c) not in struck]
                gone = [c for c in chars if _char_key(c) in struck]
                lines.append(
                    TextLine(
                        page=page_no,
                        top=top,
                        text=eff,
                        pink_text=chars_to_text(pink, x_tolerance=1.0) if pink else "",
                        struck_text=chars_to_text(gone, x_tolerance=1.0) if gone else "",
                    )
                )
    return lines, raw_pages


# --------------------------------------------------------------------------------------------------------------------
# Article segmentation
# --------------------------------------------------------------------------------------------------------------------

ARTICLE_RE = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+(?P<rest>\S.*)$")
CHAPTER_RE = re.compile(r"^(?:ARTICLE\s+(?P<a>\d{1,2})\s*:|(?P<b>\d{1,2})\.\s+[A-Z][A-Z0-9 ,\-–&/'’]+$)")
DOT_LEADER_RE = re.compile(r"\.{5,}")


@dataclass
class Article:
    """A numbered article (with its sub-articles) located in the body text."""

    id: str
    title: str
    page: int
    start: int
    end: int = -1
    text: str = ""
    pink_text: str = ""
    struck_text: str = ""

    def summary(self) -> JsonDict:
        return {
            "id": self.id,
            "heading_excerpt": self.title[:EXCERPT_CHARS],
            "page": self.page,
            "text_sha256": hashlib.sha256(normalize(self.text).encode("utf-8")).hexdigest(),
            "flagged_modification_excerpt": normalize(self.pink_text)[:EXCERPT_CHARS],
            "struck_through_excerpt": normalize(self.struck_text)[:EXCERPT_CHARS],
        }


def normalize(text: str) -> str:
    """Collapse whitespace and unify plus/minus spellings."""
    text = text.replace("−", "-").replace("–", "-")
    text = re.sub(r"\+\s*/\s*-", "±", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_articles(lines: Sequence[TextLine]) -> dict[str, Article]:
    """Split body lines into articles.

    Heading candidates must be non-decreasing and belong to the current chapter (or the next one), which rejects body
    lines that merely start with a number (e.g. a wrapped "12.9 or 10.9 steel"). A candidate ``1.1`` restarts the scan,
    so table-of-contents entries are discarded once the body begins. Duplicate numbers get a ``#2`` suffix.
    """
    starts: list[tuple[str, str, int]] = []
    last: tuple[int, ...] | None = None
    chapter: int | None = None
    for index, line in enumerate(lines):
        text = line.text.strip()
        if not text or DOT_LEADER_RE.search(text):
            continue
        chapter_match = CHAPTER_RE.match(text)
        if chapter_match:
            chapter = int(chapter_match.group("a") or chapter_match.group("b"))
            continue
        match = ARTICLE_RE.match(text)
        if not match:
            continue
        parts = tuple(int(p) for p in match.group("num").split("."))
        if parts == (1, 1):
            starts.clear()
            last = parts
            starts.append((match.group("num"), match.group("rest"), index))
            continue
        if last is None or parts < last:
            continue
        if parts[0] not in {last[0], last[0] + 1} and parts[0] != chapter:
            continue
        starts.append((match.group("num"), match.group("rest"), index))
        last = parts
    articles: dict[str, Article] = {}
    for position, (num, rest, index) in enumerate(starts):
        end = len(lines)
        for later_num, _, later_index in starts[position + 1 :]:
            if not later_num.startswith(num + "."):
                end = later_index
                break
        key = num if num not in articles else f"{num}#2"
        body = lines[index:end]
        articles[key] = Article(
            id=key,
            title=rest,
            page=lines[index].page,
            start=index,
            end=end,
            text="\n".join(ln.text for ln in body),
            pink_text=" ".join(ln.pink_text for ln in body if ln.pink_text),
            struck_text=" ".join(ln.struck_text for ln in body if ln.struck_text),
        )
    return articles


# --------------------------------------------------------------------------------------------------------------------
# Extractors
# --------------------------------------------------------------------------------------------------------------------

_NUM = r"-?\s?\d+(?:\.\d+)?"
_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _num(pattern: str, text: str, group: int = 1) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return float(match.group(group).replace(" ", ""))


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _as_int(value: float | None) -> int | float | None:
    if value is None:
        return None
    return int(value) if float(value).is_integer() else value


@dataclass(frozen=True)
class Hole:
    group: str
    diameter_mm: float
    diameter_tol_mm: float | None
    x_f_mm: int
    y_mm: int
    y_sign_explicit: bool


def parse_hole_groups(text: str) -> list[JsonDict]:
    """Parse the designated plank holes (count, diameter, tolerance, roles and (X_F, Y) positions).

    A position quoted for "two" holes with Y != 0 is expanded to +/-Y: explicit when written "+/-" (F3), implied by the
    both-sides clause and the Y=0 symmetry requirement of Art. 3.2.2 when written "Y=90" (F2).
    """
    t = normalize(text)
    group_re = re.compile(
        r"(?P<count>One|Two|Three|Four|Five|Six)\s+designated\s+through-holes\s+of\s+diameter\s*"
        r"(?P<dia>\d+(?:\.\d+)?)\s*mm\s*(?:±\s*(?P<tol>\d+(?:\.\d+)?)\s*mm)?",
        flags=re.IGNORECASE,
    )
    matches = list(group_re.finditer(t))
    groups: list[JsonDict] = []
    for i, gm in enumerate(matches):
        segment_end = matches[i + 1].start() if i + 1 < len(matches) else len(t)
        clause_end = re.search(r"\s[g-k]\.\s", t[gm.end() : segment_end])
        if clause_end:
            segment_end = gm.end() + clause_end.start()
        segment = t[gm.end() : segment_end]
        positions: list[JsonDict] = []
        previous_end = 0
        for pm in re.finditer(r"X\s*F\s*=\s*(?P<x>\d+)\s*Y\s*=\s*(?P<pm>±)?\s*(?P<y>\d+)", segment):
            lookback = segment[previous_end : pm.start()]
            words = re.findall(r"\b(one|two|three|four)\b", lookback, flags=re.IGNORECASE)
            count = _COUNT_WORDS[words[-1].lower()] if words else 1
            x_val, y_val, explicit = int(pm.group("x")), int(pm.group("y")), pm.group("pm") is not None
            if count == 2 and y_val != 0:
                positions.extend(
                    {"x_f_mm": x_val, "y_mm": sign * y_val, "y_sign": "explicit" if explicit else "implied_symmetry"}
                    for sign in (1, -1)
                )
            else:
                positions.extend({"x_f_mm": x_val, "y_mm": y_val, "y_sign": "explicit"} for _ in range(count))
            previous_end = pm.end()
        declared = _COUNT_WORDS[gm.group("count").lower()]
        groups.append(
            {
                "declared_count": declared,
                "diameter_mm": _as_int(float(gm.group("dia"))),
                "diameter_tolerance_mm": _as_int(float(gm.group("tol"))) if gm.group("tol") else None,
                "used_for_reference_plane_support": _has(r"support the car on the reference plane", segment),
                "used_for_wear_measurement": _has(r"plank wear measurements?", segment),
                "positions": positions,
                "positions_match_declared_count": len(positions) == declared,
            }
        )
    return groups


Extractor = Callable[[str], JsonDict]


def ex_mass_definition(t: str) -> JsonDict:
    return {
        "includes_driver": _has(r"with the driver", t),
        "includes_complete_racing_apparel": _has(r"complete racing apparel", t),
    }


def ex_min_mass(t: str) -> JsonDict:
    match = re.search(r"must not be less than\s*((?:\d{3}\s*)+)kg", t, flags=re.IGNORECASE)
    numbers = re.findall(r"\d{3}", match.group(1)) if match else []
    return {
        "min_mass_kg": int(numbers[-1]) if numbers else None,
        "numbers_in_effective_clause": [int(n) for n in numbers],
        "without_fuel_stated": _has(r"without fuel", t),
        "with_driver_stated_in_clause": _has(r"with the driver", t),
        "provisional_until_weighed": _has(r"provisional until all drivers and cars have been weighed", t),
    }


def ex_ballast(t: str) -> JsonDict:
    return {
        "ballast_only_at_supplier_locations": _has(
            r"(?:only be fitted in the locations specified by the car supplier|only be attached using the specific "
            r"fixing points provided by Dallara)",
            t,
        ),
    }


def ex_reference_plane(t: str) -> JsonDict:
    return {
        "defined_by_three_contact_points": _has(r"three contact points", t),
        "contact_surfaces_inside_designated_plank_holes": _has(
            r"three designated holes described in Article 3\.2\.2", t
        ),
        "defined_via_dallara_user_manual": _has(r"Dallara User Manual", t),
        "excludes_plank_assembly": _has(r"with the exception of the plank assembly", t),
    }


def ex_coordinates(t: str) -> JsonDict:
    return {
        "right_handed": _has(r"right\s*-?\s*handed Cartesian", t),
        "x_rearward": _has(r"X axis is in the rearwards? longitudinal direction", t),
        "x_a_zero_on_plane_aa": _has(r"X\s*A?\s*=\s*0\s*mm is defined to be on plane A\s*-?\s*A", t),
        "plane_aa_is_front_bulkhead": _has(r"lies on the front bulkhead of the survival cell", t),
        "plane_cc_x_a_mm": _as_int(_num(r"Plane C-C.*?plane at X\s*A\s*=\s*(\d+)", t)),
        "y_to_right": _has(r"pointing to the right hand side of the car", t),
        "y_zero_on_centre_plane": _has(r"Y\s*=\s*0\s*mm is defined to be on the car centre plane", t),
        "z_up": _has(r"Z axis is normal to the reference plane and points upwards", t),
        "z_zero_on_reference_plane": _has(r"Z\s*=\s*0\s*mm is defined to be on the reference plane", t),
        "measured_wheels_straight_stationary_flat": _has(
            r"straight-ahead position and will be made while the car is stationary on a flat horizontal surface", t
        ),
    }


def ex_plank(t: str) -> JsonDict:
    groups = parse_hole_groups(t)
    values: JsonDict = {
        "upper_surface_at_z0": _has(r"upper surface of the plank assembly must lie at Z\s*=\s*0", t),
        "symmetric_about_y0": _has(r"symmetrically arranged about Y\s*=\s*0", t),
        "both_sides_clause": _has(r"satisfied when considering both sides of the car", t),
        "forward_edge_x_f_mm": _as_int(
            _num(r"forward edge of the plank assembly must lie at X\s*F\s*=\s*(" + _NUM + ")", t)
        ),
        "rear_edge_x_r_mm": _as_int(
            _num(r"rearmost edge of the plank assembly must lie at X\s*R\s*=\s*(" + _NUM + ")", t)
        ),
        "thickness_new_mm": _as_int(_num(r"(?:must be|thickness of)\s*(\d+(?:\.\d+)?)\s*mm\s*±\s*\d", t)),
        "thickness_tolerance_mm": _as_int(_num(r"\d\s*mm\s*±\s*(\d+(?:\.\d+)?)\s*mm", t)),
        "thickness_min_after_wear_mm": _as_int(
            _num(r"minimum thickness of\s*(\d+(?:\.\d+)?)\s*mm will be accepted", t)
        ),
        "wear_rule_at_least_one_position_on_hole_peripheries": _has(
            r"at least (?:in )?one position (?:at|on) the peripher(?:y|ies)", t
        ),
        "wear_checked_at_peripheries_clause": _has(r"checked at the peripheries", t),
        "wear_checked_only_at_50mm_holes": _has(
            r"only be checked at the peripheries of the four designated diameter", t
        ),
        "wear_single_position_around_each_hole": _has(r"single position around the periphery of each", t),
        "hole_groups": groups,
        "fastener_m6": _has(r"\bM6\b", t),
        "fastener_steel_grades_12_9_or_10_9": _has(r"12\.9 or 10\.9 steel", t),
        "fastener_max_below_reference_plane_mm": _as_int(
            _num(r"more than\s*(\d+)\s*mm below the\s+reference plane", t)
        ),
        "fastener_total_area_limit_mm2": _as_int(_num(r"must be less than\s*(\d+)\s*mm", t.replace(",", ""))),
        "fastener_single_area_limit_mm2": _as_int(_num(r"may not exceed\s*(\d+)\s*mm", t)),
    }
    values["designated_hole_count"] = sum(len(g["positions"]) for g in groups)
    return values


def ex_bodywork_tolerance(t: str) -> JsonDict:
    band = re.search(r"(-?\s?\d+)\s*≤\s*Y\s*≤\s*(\d+)", t)
    lower = int(band.group(1).replace(" ", "")) if band else None
    upper = int(band.group(2)) if band else None
    return {
        "heights_normal_to_reference_plane": _has(
            r"height measurements will be taken normal to and from the reference plane", t
        ),
        "measurement_load_kg_each_side": _as_int(
            _num(r"mass of\s*(\d+)\s*kg is placed simultaneously on\s+the underfloor on each side", t)
        ),
        "positional_tolerance_mm": _as_int(_num(r"positional tolerance of\s*±\s*(\d+)\s*mm", t)),
        "floor_behind_x_r0_in_positional_tolerance": _has(r"Floor Bodywork behind X\s*R\s*=\s*0", t),
        "z_tolerance_on_z0_plane_mm": _as_int(_num(r"tolerance of Z\s*=\s*±\s*(\d+)\s*mm", t)),
        "z0_band_y_lower_as_printed": lower,
        "z0_band_y_upper_mm": upper,
        "z0_band_lower_bound_sign_missing_in_text": lower is not None and upper is not None and lower == upper > 0,
        "z0_band_ahead_of_x_r0": _has(r"ahead of X\s*R\s*=\s*0", t),
        "other_bodywork_tolerance_mm": _as_int(_num(r"supplier to a tolerance of\s*±\s*(\d+)\s*mm", t)),
        "f3_2024_floor_fin_design_height_mm": _as_int(
            _num(r"lower edge of the floor fins and underfloor is\s*(\d+)\s*mm", t)
        ),
        "f3_2024_floor_fin_min_mm": _as_int(
            _num(r"may be less than\s*(\d+)\s*mm above the reference plane and more than\s*\d+", t)
        ),
        "f3_2024_floor_fin_max_mm": _as_int(
            _num(r"may be less than\s*\d+\s*mm above the reference plane and more than\s*(\d+)", t)
        ),
    }


def ex_ground_and_flex(t: str) -> JsonDict:
    return {
        "ground_gap_bridging_devices_prohibited": _has(
            r"bridge the gap between the sprung part of the car and the ground is prohibited", t
        ),
        "aero_components_rigid_and_immobile": _has(r"rigidly secured and immobile", t),
        "load_deflection_tests_may_be_introduced": _has(r"introduce load/deflection tests", t),
        "load_deflection_nominally_linear": _has(r"nominally linear elastic", t),
        "flexibility_as_specified_by_car_supplier": _has(r"flexibility is as specified by the car supplier", t),
    }


def ex_wings(t: str) -> JsonDict:
    return {
        "front_wing_config_only_from_user_manual": _has(
            r"front wing assembly configuration may be changed, but only from one of the\s+configurations described in "
            r"the (?:car supplier|Dallara F3) user manual",
            t,
        ),
        "rear_wing_config_only_from_user_manual": _has(
            r"rear wing assembly configuration may be changed, but only from one of the\s+configurations described in "
            r"the (?:car supplier|Dallara F3) user manual",
            t,
        ),
        "hdf_rear_wing_banned_in_race_except_monaco": _has(
            r"Apart from during the Monaco Event, the HDF rear wing assembly configuration cannot be used during the "
            r"Race",
            t,
        ),
        "f3_2024_rear_top_biplane_max_deg_in_race": _as_int(
            _num(r"rear top biplane wing assembly angle is limited to a maximum of\s*(\d+)\s*degrees", t)
        ),
    }


def ex_setup(t: str) -> JsonDict:
    return {
        "settings_within_supplier_adjustment_margins": _has(
            r"Suspension settings may be changed provided the adjustment", t
        ),
        "mounting_points_and_brackets_fixed": _has(r"mounting points and mounting brackets may not be modified", t),
        "camber_only_by_supplier_spacers": _has(r"Camber angles may\s+be adjusted by the use of spacers", t),
        "camber_within_tyre_supplier_limits": _has(r"limitations defined by the Tyre Supplier", t),
        "springs_and_torsion_bars_only_supplier_catalogue": _has(
            r"Only springs and torsion bars specified by (?:the car supplier|Dallara)", t
        ),
        "damper_adjustment_free_within_supplied_range": _has(r"Adjustment of shock absorbers is free", t),
        "damper_valves_only_from_user_manual_range": _has(
            r"Damper valves may be changed but only by using the range", t
        ),
        "damper_subcomponents_unmodifiable": _has(
            r"No modification (?:of any sort )?(?:is permitted )?to any damper", t
        ),
        "spring_platform_thrust_bearings_or_spacers_allowed": _has(
            r"Thrust bearings or spacers may be added between the springs and spring platforms", t
        ),
        "damper_shaft_only_packers_washers_bump_rubbers": _has(
            r"Only (?:solid )?packers, metal wool washers and bump rubbers may be fitted to damper shafts", t
        ),
        "packers_must_be_solid": _has(r"Only solid packers", t),
        "belleville_washers_and_extra_coil_springs_banned": _has(r"Belleville\s+washers or coil springs", t),
    }


def ex_tyres(t: str) -> JsonDict:
    camber = re.search(r"The (maximum )?camber value(?:s| limits)", t, flags=re.IGNORECASE)
    return {
        "inflation_air_or_nitrogen_only": _has(r"inflated with air or nitrogen", t),
        "tyre_heating_devices_banned": _has(r"No tyre heating devices are permitted", t),
        "tpms_mandatory": _has(r"install and maintain in working order a tyre pressure monitoring system", t),
        "tpms_promoter_components_only": _has(
            r"Only the TPMS and TPMS components distributed by (?:the )?F[23] Promoter", t
        ),
        "carcass_temperature_not_available_to_competitor": _has(r"will not be\s+available for the competitor", t),
        "min_pressure_defined_by_tyre_manufacturer_preview": _has(
            r"minimum tyre pressures, as defined in the technical preview from the tyre manufacturer", t
        ),
        "min_pressure_applies_all_events_and_tests": _has(r"respected at any time during Events and Official Tests", t),
        "numeric_pressure_value_in_text": _has(r"\d+(?:\.\d+)?\s*(?:psi|bar|kpa)\b", t),
        "camber_rule_says_maximum": bool(camber and camber.group(1)),
        "camber_limits_from_tyre_manufacturer_preview": _has(
            r"camber value(?:s| limits), as defined in the technical preview from the tyre\s+manufacturer", t
        ),
    }


def ex_telemetry(t: str) -> JsonDict:
    return {
        "telemetry_defined_as_wireless_transmission": _has(
            r"Telemetry Wireless transmission of data from remote sources", t
        ),
        "added_wireless_transmission_forbidden_except_listed": _has(
            r"(?:forbidden to add wireless data transmission systems other than|forbidden to add any kind of wireless "
            r"data transmission systems)",
            t,
        ),
        "wireless_exception_tpms": _has(r"TPMS system as defined in Article", t),
        "wireless_exception_biometric_8868_2018": _has(
            r"biometric devices homologated according to the FIA Standard 8868-2018", t
        ),
        "voice_radio_must_not_carry_other_data": _has(r"must not transmit or receive other data", t),
        "voice_radio_only_for_voice": _has(r"sole purpose of transmitting voice\s+communication", t),
    }


def ex_gps(t: str) -> JsonDict:
    return {
        "only_marshalling_system_gps_allowed": _has(
            r"Apart from the GPS device that is part of the Marshalling system supplied by F[23] Promoter, "
            r"(?:no\s+other GPS system is permitted|any other GPS system is forbidden)",
            t,
        ),
        "official_tests_camera_gps_not_logged_allowed": _has(
            r"During Official Tests only,? a GPS system, which is connected to the onboard camera and not recorded", t
        ),
    }


def ex_logger(t: str) -> JsonDict:
    return {
        "original_sensors_must_stay_connected": _has(r"Disconnecting or removing any sensor fitted to the car", t),
        "all_data_recorded_in_system_format": _has(r"record and retain all data from the system of each car", t),
        "daily_copy_to_promoter_deadline_h": 1
        if _has(r"no later than one hour after the end of the\s+last session", t)
        else None,
        "cockpit_flash_recorder_removable_after_qualifying_and_races": _has(
            r"remote flash disc recorder located in the cockpit may be removed by the drivers", t
        ),
    }


def ex_sensors(t: str) -> JsonDict:
    whitelist: JsonDict = {}
    listing = re.search(
        r"Only the following sensors are allowed in addition to the car.s original sensor equipment:(.*)", t
    )
    if listing:
        for count, name in re.findall(
            r"o\s+(One|Two|Three|Four)\s+([a-z0-9 \-]+?)(?=\s+o\s+|\s+\d+\.\d+\.|$)",
            listing.group(1),
            flags=re.IGNORECASE,
        ):
            whitelist[name.strip().lower()] = _COUNT_WORDS[count.lower()]
    return {
        "additional_sensors_logged_only_to_original_ecu_logger": _has(
            r"additional sensors are only logged to\s+the original ECU/data-logger", t
        ),
        "additional_sensors_need_written_approval_each_competition": _has(
            r"approved by the F[23] Promoter Technical Director and the FIA Technical Delegate prior to use of "
            r"each\s+competition",
            t,
        ),
        "additional_logger_or_can_extension_banned": _has(
            r"additional data logging device or CAN extension unit is not permitted", t
        ),
        "analogue_inputs_only_one_sensor_per_channel_no_multiplexing": _has(r"multiplexing is forbidden", t),
        "passive_acquisition_only": _has(r"sole purpose of passive data\s+acquisition", t),
        "protrusion_exceptions_pitot_and_pushrod_strain_gauges": _has(
            r"Apart from pitot tube and pushrod end strain gauges no sensor must protrude", t
        ),
        "protrusion_exception_pitot_only": _has(r"Apart from pitot tube no sensor must protrude", t),
        "sidepod_and_rim_volumes_not_external_flow": _has(
            r"volume inside the side pods and the volume inside the rims", t
        ),
        "tyre_temperature_recording_devices_banned_except_tpms": _has(
            r"forbidden to add any device with the purpose of recording tyre temperatures", t
        ),
        "contactless_speed_slip_datron_banned": _has(r"Contactless speed, slip angle sensors", t),
        "infrared_cameras_on_car_banned": _has(r"infrared cameras fitted on\s+the car", t),
        "explicit_sensor_whitelist": whitelist,
        "laser_ride_height_sensors_whitelisted": whitelist.get("laser ride height sensors"),
    }


def ex_positioning(t: str) -> JsonDict:
    return {
        "marshalling_system_with_car_positioning": _has(r"marshalling system, comprising a car positioning system", t),
        "timing_transponder_mandatory": _has(r"must be fitted with a timing transponder", t),
    }


def ex_brake_sensor(t: str) -> JsonDict:
    return {"one_brake_pressure_sensor_mandatory": _has(r"One brake pressure sensor is mandatory", t)}


def ex_precision(t: str) -> JsonDict:
    return {"limits_regardless_of_decimals": _has(r"considered to be the limits regardless of the decimals quoted", t)}


@dataclass(frozen=True)
class Check:
    """One audited topic: articles per layout, extractor, required values and the pack parameters it constrains."""

    id: str
    topic: str
    articles: dict[str, tuple[str, ...]]
    extractor: Extractor
    required: dict[str, tuple[str, ...]]
    constrains: tuple[str, ...]


CHECKS: tuple[Check, ...] = (
    Check(
        "car_mass_definition",
        "minimum mass",
        {"fia_std": ("2.7",), "f3_2024": ("5.1",)},
        ex_mass_definition,
        {"fia_std": ("includes_driver", "includes_complete_racing_apparel"), "f3_2024": ("includes_driver",)},
        ("pack.mass.m_min datum (car with driver in racing apparel, no fuel)",),
    ),
    Check(
        "minimum_mass",
        "minimum mass",
        {"fia_std": ("4.1",), "f3_2024": ("5.1",)},
        ex_min_mass,
        {"fia_std": ("min_mass_kg", "without_fuel_stated"), "f3_2024": ("min_mass_kg",)},
        ("pack.mass.m_min_kg (versioned per regulation issue)", "prior: m(t) = m_min + ballast margin + fuel(t)"),
    ),
    Check(
        "ballast",
        "minimum mass",
        {"fia_std": ("4.2",), "f3_2024": ("5.2",)},
        ex_ballast,
        {"fia_std": ("ballast_only_at_supplier_locations",), "f3_2024": ("ballast_only_at_supplier_locations",)},
        ("pack.mass.cg_x prior (ballast only at supplier-defined positions)",),
    ),
    Check(
        "reference_plane",
        "reference plane / floor / plank",
        {"fia_std": ("2.12.1",), "f3_2024": ("4.1",)},
        ex_reference_plane,
        {
            "fia_std": ("defined_by_three_contact_points", "contact_surfaces_inside_designated_plank_holes"),
            "f3_2024": ("defined_by_three_contact_points",),
        },
        ("pack.datum.reference_plane (ride-height datum, plank top)", "c_pl = RH - t_pl"),
    ),
    Check(
        "coordinate_system",
        "coordinate conventions",
        {"fia_std": ("2.12.3", "2.12.4", "2.13"), "f3_2024": ()},
        ex_coordinates,
        {"fia_std": ("x_rearward", "x_a_zero_on_plane_aa", "y_to_right", "z_up", "z_zero_on_reference_plane")},
        (
            "pack.frame.fia_to_iso: x = x0 - X, y = -Y, z = Z (ADR 12)",
            "pack.frame.datums: X_A (plane A-A), X_C, X_F, X_R",
        ),
    ),
    Check(
        "plank_assembly",
        "reference plane / floor / plank",
        {"fia_std": ("3.2.2", "3.4.3"), "f3_2024": ("4.2",)},
        ex_plank,
        {
            "fia_std": (
                "forward_edge_x_f_mm",
                "rear_edge_x_r_mm",
                "thickness_new_mm",
                "thickness_tolerance_mm",
                "thickness_min_after_wear_mm",
                "hole_groups",
            ),
            "f3_2024": ("thickness_new_mm", "thickness_tolerance_mm"),
        },
        (
            "pack.plank.t_new_m / t_tol_m / t_min_m",
            "pack.plank.x_front_XF_m / x_rear_XR_m",
            "pack.plank.holes[] (role, diameter, X_F, Y) for per-hole contact and wear",
            "decision constraint: P(min_i t_pl,i < t_min) <= eps",
        ),
    ),
    Check(
        "bodywork_measurement_and_tolerance",
        "reference plane / floor / plank",
        {"fia_std": ("3.4.1", "3.4.2"), "f3_2024": ("4.3.13",)},
        ex_bodywork_tolerance,
        {
            "fia_std": ("measurement_load_kg_each_side", "positional_tolerance_mm", "z_tolerance_on_z0_plane_mm"),
            "f3_2024": ("measurement_load_kg_each_side",),
        },
        (
            "pack.floor.static_offset_prior (+/-5 mm geometric tolerance -> car-to-car RH offset)",
            "legality measurement load 20 kg per side",
        ),
    ),
    Check(
        "ground_gap_and_flexibility",
        "reference plane / floor / plank",
        {"fia_std": ("3.1.1", "3.5"), "f3_2024": ()},
        ex_ground_and_flex,
        {"fia_std": ("ground_gap_bridging_devices_prohibited", "load_deflection_tests_may_be_introduced")},
        (
            "floor model: no ground-bridging seals or skirts",
            "pack.floor.flex prior (supplier-specified, linear load tests)",
        ),
    ),
    Check(
        "wing_configurations",
        "wing configuration",
        {"fia_std": ("3.3.2",), "f3_2024": ("4.3.1", "4.3.2", "4.3.4")},
        ex_wings,
        {
            "fia_std": ("front_wing_config_only_from_user_manual", "rear_wing_config_only_from_user_manual"),
            "f3_2024": ("front_wing_config_only_from_user_manual", "rear_wing_config_only_from_user_manual"),
        },
        (
            "pack.aero.wing_config (categorical, user-manual list)",
            "decision constraint: HDF rear wing not in races except Monaco",
        ),
    ),
    Check(
        "suspension_setup_freedoms",
        "suspension and setup (10.3)",
        {"fia_std": ("10.3",), "f3_2024": ("9.1", "9.2", "9.3", "9.4", "9.5", "9.6", "9.7", "9.8")},
        ex_setup,
        {
            "fia_std": (
                "settings_within_supplier_adjustment_margins",
                "springs_and_torsion_bars_only_supplier_catalogue",
                "damper_shaft_only_packers_washers_bump_rubbers",
            ),
            "f3_2024": (
                "springs_and_torsion_bars_only_supplier_catalogue",
                "damper_shaft_only_packers_washers_bump_rubbers",
            ),
        },
        (
            "setup space: spring/torsion-bar rate catalogue (no independent third element named)",
            "setup space: damper clicks and valve catalogue",
            "setup space: packer and bump-rubber gap (solid packers only)",
            "setup space: camber spacers within tyre-supplier limits",
        ),
    ),
    Check(
        "tyre_pressure_and_camber",
        "tyres (10.4)",
        {"fia_std": ("10.4.2", "10.4.3"), "f3_2024": ("6.15", "12.5", "12.9", "12.10")},
        ex_tyres,
        {
            "fia_std": ("tpms_mandatory", "min_pressure_defined_by_tyre_manufacturer_preview"),
            "f3_2024": ("tpms_mandatory", "min_pressure_defined_by_tyre_manufacturer_preview"),
        },
        (
            "decision constraint: p_tyre >= p_min(event) from the tyre-supplier preview (no number in the TR)",
            "decision constraint: camber within tyre-supplier limits",
            "tyre model: air or nitrogen inflation",
        ),
    ),
    Check(
        "telemetry_wireless_radio",
        "data acquisition (8.4 / 8.6)",
        {"fia_std": ("8.1.5", "8.4.1", "8.6.2", "8.14"), "f3_2024": ("6.1", "7.1")},
        ex_telemetry,
        {
            "fia_std": (
                "telemetry_defined_as_wireless_transmission",
                "added_wireless_transmission_forbidden_except_listed",
                "voice_radio_must_not_carry_other_data",
            ),
            "f3_2024": ("added_wireless_transmission_forbidden_except_listed",),
        },
        (
            "execution mode: S-replay only for team logs (no live car data)",
            "ChannelMap: no telemetry stream profile for F2/F3",
        ),
    ),
    Check(
        "gps",
        "data acquisition (8.4 / 8.6)",
        {"fia_std": ("8.4.2",), "f3_2024": ("6.2",)},
        ex_gps,
        {"fia_std": ("only_marshalling_system_gps_allowed",), "f3_2024": ("only_marshalling_system_gps_allowed",)},
        ("L1b: GPS-free localization for team logs (odometry, beacon, map matching)",),
    ),
    Check(
        "logger_data_handover",
        "data acquisition (8.4 / 8.6)",
        {"fia_std": ("8.4.3", "8.4.6", "8.4.13"), "f3_2024": ("6.3", "6.6", "6.13")},
        ex_logger,
        {
            "fia_std": (
                "all_data_recorded_in_system_format",
                "cockpit_flash_recorder_removable_after_qualifying_and_races",
            ),
            "f3_2024": ("all_data_recorded_in_system_format",),
        },
        ("L0 importer: post-session logger export in the series system format (Marelli profile)",),
    ),
    Check(
        "additional_sensors",
        "data acquisition (8.4 / 8.6)",
        {
            "fia_std": ("8.4.7", "8.4.8", "8.4.9", "8.4.10", "8.4.11", "8.4.12", "8.4.14", "8.4.15"),
            "f3_2024": ("6.7", "6.8", "6.9", "6.10", "6.11", "6.12", "6.14"),
        },
        ex_sensors,
        {
            "fia_std": (
                "additional_sensors_logged_only_to_original_ecu_logger",
                "protrusion_exceptions_pitot_and_pushrod_strain_gauges",
                "contactless_speed_slip_datron_banned",
            ),
            "f3_2024": ("additional_sensors_logged_only_to_original_ecu_logger", "protrusion_exception_pitot_only"),
        },
        (
            "T1/T2 observation operators: approved analogue sensors only",
            "T2 lasers only if non-protruding (8.4.11)",
            "no contactless speed/slip channel",
        ),
    ),
    Check(
        "positioning_and_timing_systems",
        "data acquisition (8.4 / 8.6)",
        {"fia_std": ("8.9", "8.12"), "f3_2024": ("17.1",)},
        ex_positioning,
        {"fia_std": ("marshalling_system_with_car_positioning", "timing_transponder_mandatory")},
        ("L1b: lap beacon / transponder resets for GPS-free localization",),
    ),
    Check(
        "brake_pressure_sensor",
        "data acquisition (8.4 / 8.6)",
        {"fia_std": ("11.2.1",), "f3_2024": ("11.3",)},
        ex_brake_sensor,
        {"fia_std": ("one_brake_pressure_sensor_mandatory",), "f3_2024": ("one_brake_pressure_sensor_mandatory",)},
        ("T1 channel: brake pressure always present in team logs",),
    ),
    Check(
        "numerical_precision",
        "coordinate conventions",
        {"fia_std": ("2.14",), "f3_2024": ()},
        ex_precision,
        {"fia_std": ("limits_regardless_of_decimals",)},
        ("pack constants are hard limits regardless of quoted decimals",),
    ),
)


# --------------------------------------------------------------------------------------------------------------------
# Running the checks
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class ParsedDoc:
    doc: RegDoc
    lines: list[TextLine]
    raw_pages: list[str]
    articles: dict[str, Article] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return normalize(" ".join(line.text for line in self.lines))


def run_check(check: Check, parsed: ParsedDoc) -> JsonDict:
    wanted = check.articles.get(parsed.doc.layout, ())
    found = [parsed.articles[a] for a in wanted if a in parsed.articles]
    missing = [a for a in wanted if a not in parsed.articles]
    text = normalize(" ".join(a.text for a in found))
    values = check.extractor(text) if found else {}
    required = check.required.get(parsed.doc.layout, ())
    missing_values = [k for k in required if not values.get(k)]
    applicable = bool(wanted)
    return {
        "applicable": applicable,
        "articles": [a.summary() for a in found],
        "articles_not_found": missing,
        "values": values,
        "required_values": list(required),
        "missing_required_values": missing_values,
        "verified": applicable and bool(found) and not missing_values,
    }


def document_facts(parsed: ParsedDoc) -> JsonDict:
    """Document-level facts: issue label and date printed in the PDF, datum symbols, named setup elements."""
    first_page = parsed.raw_pages[0] if parsed.raw_pages else ""
    head = [ln.strip() for ln in first_page.splitlines() if ln.strip()][:2]
    issue = next((m.group(1) for ln in head if (m := re.fullmatch(r"Issue\s+(\S+)", ln))), None)
    if issue is None:
        footer = re.search(r"(?:Regulations|Automobile)\s+Issue\s+(\d+(?:\.\d+)?[a-z]?)", first_page)
        issue = footer.group(1) if footer else None
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    footer_date = re.search(rf"\b(\d{{1,2}} (?:{months}) \d{{4}})\b", first_page)
    full = parsed.full_text
    return {
        "page_count": len(parsed.raw_pages),
        "title_lines": head,
        "issue_label_printed": issue,
        "date_printed_page1": footer_date.group(1) if footer_date else None,
        "articles_indexed": len(parsed.articles),
        "x_coordinate_symbols_used": sorted(set(re.findall(r"\bX\s?([A-Z])\s*=\s*-?\s?\d", full))),
        "x_f_or_x_r_origin_defined": _has(
            r"X\s*[FR]\s*=\s*0\s*mm is defined"
            r"|X\s*[FR]\s*=\s*0 (?:is|lies) (?:on|at) the (?:front|rear) (?:axle|wheel)",
            full,
        ),
        "mentions_anti_roll_bar": _has(r"anti-?roll", full),
        "mentions_heave_or_third_element": _has(r"\bheave\b|third (?:spring|element|damper)", full),
        "mentions_ride_height": _has(r"ride height", full),
        "flagged_modified_articles": sorted({a.id for a in parsed.articles.values() if normalize(a.pink_text)}),
        "struck_through_articles": sorted({a.id for a in parsed.articles.values() if normalize(a.struck_text)}),
    }


def _flatten(values: JsonDict, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def compare_values(left: JsonDict, right: JsonDict) -> list[JsonDict]:
    """List the value keys whose content differs between two check results (nested dicts are flattened)."""
    a, b = _flatten(left), _flatten(right)
    return [{"key": k, "left": a.get(k), "right": b.get(k)} for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


_SERIES_WORDS = re.compile(r"Formula\s+2\s*3(?=[A-Za-z])|Formula\s*[23]|FIA F[23]\b|F[23]\b", flags=re.IGNORECASE)


def changed_articles(left: ParsedDoc, right: ParsedDoc, *, neutral_series: bool) -> JsonDict:
    """Article ids whose normalized text differs (series names neutralised when comparing F2 with F3)."""

    def canon(article: Article) -> str:
        text = normalize(article.text)
        return _SERIES_WORDS.sub("F#", text) if neutral_series else text

    leaves_left = {k: canon(v) for k, v in left.articles.items()}
    leaves_right = {k: canon(v) for k, v in right.articles.items()}

    # Compare leaf articles only (no sub-articles) so a change is reported once.
    def leaves(keys: set[str]) -> set[str]:
        return {k for k in keys if not any(other.startswith(k + ".") for other in keys)}

    def cosmetic_key(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    common = leaves(set(leaves_left)) & leaves(set(leaves_right))
    changed = [k for k in common if leaves_left[k] != leaves_right[k]]
    cosmetic = [k for k in changed if cosmetic_key(leaves_left[k]) == cosmetic_key(leaves_right[k])]
    return {
        "changed": sorted(changed, key=_article_sort_key),
        "changed_substantive": sorted(set(changed) - set(cosmetic), key=_article_sort_key),
        "changed_case_or_punctuation_only": sorted(cosmetic, key=_article_sort_key),
        "only_left": sorted(leaves(set(leaves_left)) - leaves(set(leaves_right)), key=_article_sort_key),
        "only_right": sorted(leaves(set(leaves_right)) - leaves(set(leaves_left)), key=_article_sort_key),
        "compared_leaf_articles": len(common),
    }


def _article_sort_key(article_id: str) -> tuple[int, ...]:
    return tuple(int(p) for p in article_id.partition("#")[0].split("."))


def plank_consistency(values: JsonDict, wheelbase_mm: int | None) -> JsonDict:
    """Inference only: plank length and hole containment if X_F=0 / X_R=0 were the front / rear axle lines.

    The 2025 texts use X_F and X_R without defining their origins; the F1 convention (axle centre lines, KB vehicle-22
    snippet) is assumed here and the result is labelled as an inference.
    """
    front, rear = values.get("forward_edge_x_f_mm"), values.get("rear_edge_x_r_mm")
    if wheelbase_mm is None or front is None or rear is None:
        return {"computed": False, "reason": "wheelbase or plank extents unavailable"}
    rear_in_xf = wheelbase_mm + int(rear)
    holes = [p for g in values.get("hole_groups", []) for p in g["positions"]]
    diameters = {id(p): g["diameter_mm"] for g in values.get("hole_groups", []) for p in g["positions"]}
    inside = [int(front) + 0.5 * diameters[id(p)] <= p["x_f_mm"] <= rear_in_xf - 0.5 * diameters[id(p)] for p in holes]
    return {
        "computed": True,
        "assumption": "X_F=0 at front axle centre line, X_R=0 at rear axle centre line (not defined in the TR text)",
        "status": "estimated",
        "adr_refs": ["ADR-0015"],
        "wheelbase_mm": wheelbase_mm,
        "wheelbase_source": "KB vehicle-05 (official F2 car page)",
        "plank_rear_edge_in_x_f_mm": rear_in_xf,
        "plank_length_mm": rear_in_xf - int(front),
        "all_holes_inside_plank": all(inside),
    }


def regs_dir() -> Path:
    return data_root() / "raw" / "regulations"


def derived_dir() -> Path:
    return regs_dir() / "derived"


def run(client: PoliteClient, *, write_derived_text: bool = False) -> JsonDict:
    section: JsonDict = {
        "generated_utc": utc_now_iso(),
        "index_pages": {},
        "documents": {},
        "checks": {},
        "comparisons": {},
    }
    for series, url in INDEX_PAGES.items():
        result = client.request(url)
        pdfs = list_index_pdfs(result.text) if result.ok else []
        section["index_pages"][series] = {
            "fetch": result.summary(),
            "technical_regulation_pdfs": [p for p in pdfs if "technical" in p.lower()],
        }
    parsed_docs: dict[str, ParsedDoc] = {}
    for doc in DOCS:
        dest = regs_dir() / doc.file_name
        record = download_with_provenance(
            client,
            doc.url,
            dest,
            terms=TERMS_FIA_REGULATIONS,
            notes=f"{doc.title} {doc.issue} ({doc.issue_date}); URL source: {doc.source_of_url}",
            expect_pdf=True,
        )
        entry: JsonDict = {
            "series": doc.series,
            "season": doc.season,
            "title": doc.title,
            "issue": doc.issue,
            "issue_date_from_url": doc.issue_date,
            "role": doc.role,
            "layout": doc.layout,
            "url_source": doc.source_of_url,
            "download": record.to_json(data_root()),
        }
        section["documents"][doc.key] = entry
        if record.status not in {"downloaded", "cached"}:
            continue
        lines, raw_pages = extract_lines(dest)
        parsed = ParsedDoc(doc=doc, lines=lines, raw_pages=raw_pages)
        parsed.articles = parse_articles(lines)
        parsed_docs[doc.key] = parsed
        entry["facts"] = document_facts(parsed)
        if write_derived_text:
            text_path = derived_dir() / f"{doc.key}.lines.json"
            write_derived_json(
                text_path,
                {
                    "doc": doc.key,
                    "extracted_utc": utc_now_iso(),
                    "articles": {
                        k: {"page": a.page, "title": a.title, "text": a.text} for k, a in parsed.articles.items()
                    },
                },
                source_url=doc.url,
                terms=TERMS_FIA_REGULATIONS,
                notes="Derived: pdfplumber line text with struck-through characters removed; internal audit use only.",
            )
            entry["derived_text_path"] = text_path.relative_to(data_root()).as_posix()

    for check in CHECKS:
        per_doc = {key: run_check(check, parsed) for key, parsed in parsed_docs.items()}
        section["checks"][check.id] = {
            "topic": check.topic,
            "constrains": list(check.constrains),
            "per_document": per_doc,
        }

    def pair(left: str, right: str, *, neutral: bool) -> JsonDict:
        if left not in parsed_docs or right not in parsed_docs:
            return {"available": False}
        diffs = {}
        for check in CHECKS:
            lv = section["checks"][check.id]["per_document"][left]["values"]
            rv = section["checks"][check.id]["per_document"][right]["values"]
            diff = compare_values(lv, rv)
            if diff:
                diffs[check.id] = diff
        return {
            "available": True,
            "left": left,
            "right": right,
            "value_differences": diffs,
            "article_text_changes": changed_articles(parsed_docs[left], parsed_docs[right], neutral_series=neutral),
        }

    section["comparisons"] = {
        "f2_2025_iss3_vs_f3_2025_iss5": pair("f2_2025_iss3", "f3_2025_iss5", neutral=True),
        "f3_2025_iss4b_vs_iss5": pair("f3_2025_iss4b", "f3_2025_iss5", neutral=False),
        "f2_2024_iss4_1_vs_2025_iss3": pair("f2_2024_iss4_1", "f2_2025_iss3", neutral=False),
    }
    plank_f2 = section["checks"]["plank_assembly"]["per_document"].get("f2_2025_iss3", {}).get("values", {})
    section["inferences"] = {
        "f2_2025_plank_geometry_with_axle_datum_assumption": plank_consistency(plank_f2, 3135),
    }
    verified = {
        key: {
            c.id: section["checks"][c.id]["per_document"][key]["verified"]
            for c in CHECKS
            if section["checks"][c.id]["per_document"][key]["applicable"]
        }
        for key in parsed_docs
    }
    section["summary"] = {
        "documents_downloaded_or_cached": sorted(parsed_docs),
        "checks_total": len(CHECKS),
        "verified_per_document": verified,
        "all_primary_checks_verified": all(
            all(v.values()) for key, v in verified.items() if section["documents"][key]["role"] == "primary"
        ),
    }
    return section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write-derived-text",
        action="store_true",
        help="also write extracted article text under ADTFS_DATA_ROOT/raw/regulations/derived",
    )
    args = parser.parse_args()
    with PoliteClient(min_interval_s=1.5) as client:
        section = run(client, write_derived_text=args.write_derived_text)
        section["request_log"] = client.request_log
    section["source_manifest"] = build_source_manifest(["spikes/audits/audit_regs.py"])
    path = update_report("regulations", section)
    print(f"wrote {path}")
    for key, flags in section["summary"]["verified_per_document"].items():
        failed = [k for k, ok in flags.items() if not ok]
        print(f"{key}: {sum(flags.values())}/{len(flags)} checks verified; not verified: {failed}")


if __name__ == "__main__":
    main()
