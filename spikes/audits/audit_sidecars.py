"""Sidecar check (M1, lane regs): licence and research_only of every file this lane stored match the licence register.

Run from the repository root::

    uv run --project spikes/audits python spikes/audits/audit_sidecars.py [--apply]

Scope: the files written by the lane-regs audits under ``ADTFS_DATA_ROOT``

* lane data paths: ``raw/regulations``, ``raw/results``, ``raw/dem`` (Copernicus bucket metadata and the reference
  inputs under ``raw/dem/reference``);
* first-pass locations of 2026-09-14 outside those paths, written by earlier revisions of these scripts and named by
  review finding 63: ``raw/tracks/{jolpica,tumftm,osm}`` and ``processed/audits/regulations``. Only their sidecar
  metadata is rewritten (with ``--apply``); no file there is created, moved or removed.

Expected terms come from :mod:`audit_common` (``docs/license_register.md`` §3). With ``--apply`` a mismatching
sidecar is rewritten in place (source URL, retrieval time, SHA-256 and size preserved; the file-specific note is kept
and the terms note appended). The script makes no network request and writes ``sections.sidecars`` of the lane report.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from audit_common import (
    TERMS_COPERNICUS_DEM,
    TERMS_FIA_DOCUMENT,
    TERMS_FIA_REGULATIONS,
    TERMS_JOLPICA,
    TERMS_OSM,
    TERMS_TUMFTM,
    JsonDict,
    SourceTerms,
    build_source_manifest,
    data_root,
    ensure_sidecar_terms,
    load_report_sections,
    read_sidecar,
    rel_to_data_root,
    sidecar_path,
    strip_terms_note,
    update_report,
    utc_now_iso,
    verify_sidecar,
)
from audit_results import parse_classification_text, pdf_pages, terms_for_sample

SIDECAR_SUFFIX = ".provenance.json"
Rule = tuple[str, str, Callable[[Path], SourceTerms]]


def results_terms(path: Path) -> SourceTerms:
    """Technical Delegate reports are FIA documents; classifications follow the promoter row (reserved if noticed)."""
    if "technical_delegates_report" in path.name.lower():
        return TERMS_FIA_DOCUMENT
    return terms_for_sample("classification", parse_classification_text(pdf_pages(path)))


def _fixed(terms: SourceTerms) -> Callable[[Path], SourceTerms]:
    return lambda _path: terms


# (directory relative to ADTFS_DATA_ROOT, location class, terms rule); the first matching rule wins.
RULES: tuple[Rule, ...] = (
    ("raw/regulations", "lane", _fixed(TERMS_FIA_REGULATIONS)),
    ("raw/results", "lane", results_terms),
    ("raw/dem/copernicus", "lane", _fixed(TERMS_COPERNICUS_DEM)),
    ("raw/dem/reference/jolpica", "lane", _fixed(TERMS_JOLPICA)),
    ("raw/dem/reference/tumftm", "lane", _fixed(TERMS_TUMFTM)),
    ("raw/dem/reference/osm", "lane", _fixed(TERMS_OSM)),
    ("raw/tracks/jolpica", "first_pass_outside_lane_paths", _fixed(TERMS_JOLPICA)),
    ("raw/tracks/tumftm", "first_pass_outside_lane_paths", _fixed(TERMS_TUMFTM)),
    ("raw/tracks/osm", "first_pass_outside_lane_paths", _fixed(TERMS_OSM)),
    ("processed/audits/regulations", "first_pass_outside_lane_paths", _fixed(TERMS_FIA_REGULATIONS)),
)


def data_files(root: Path, directory: str) -> list[Path]:
    base = root / directory
    if not base.is_dir():
        return []
    return sorted(p for p in base.rglob("*") if p.is_file() and not p.name.endswith((SIDECAR_SUFFIX, ".tmp")))


def check_file(path: Path, location: str, terms: SourceTerms, *, apply: bool) -> JsonDict:
    entry: JsonDict = {
        "path": rel_to_data_root(path),
        "location": location,
        "expected_licence": terms.licence,
        "expected_research_only": terms.research_only,
        "register_ref": terms.register_ref,
        "sidecar_present": sidecar_path(path).exists(),
    }
    if not entry["sidecar_present"]:
        entry.update({"sha256_verified": False, "matches_register_terms": False, "updated_this_run": False})
        return entry
    entry["sha256_verified"] = verify_sidecar(path)
    updated = False
    if apply and entry["sha256_verified"]:
        updated = ensure_sidecar_terms(path, terms, strip_terms_note(read_sidecar(path).notes))
    record = read_sidecar(path)
    entry.update(
        {
            "licence": record.licence,
            "research_only": record.research_only,
            "notes_carry_terms_note": terms.note in record.notes,
            "matches_register_terms": (record.licence, record.research_only) == (terms.licence, terms.research_only),
            "updated_this_run": updated,
        }
    )
    return entry


def run(*, apply: bool) -> JsonDict:
    root = data_root()
    entries: list[JsonDict] = []
    seen: set[Path] = set()
    for directory, location, rule in RULES:
        for path in data_files(root, directory):
            if path in seen:
                continue
            seen.add(path)
            entries.append(check_file(path, location, rule(path), apply=apply))
    by_terms: dict[str, int] = {}
    for entry in entries:
        key = f"{entry['expected_licence']} / research_only={str(entry['expected_research_only']).lower()}"
        by_terms[key] = by_terms.get(key, 0) + 1
    section: JsonDict = {
        "generated_utc": utc_now_iso(),
        "mode": "apply" if apply else "verify",
        "scope": [{"directory": d, "location": loc} for d, loc, _ in RULES],
        "files": entries,
        "summary": {
            "files_checked": len(entries),
            "files_by_expected_terms": dict(sorted(by_terms.items())),
            "sidecars_missing": sum(1 for e in entries if not e["sidecar_present"]),
            "sha256_mismatches": sum(1 for e in entries if e["sidecar_present"] and not e["sha256_verified"]),
            "matching_register_terms": sum(1 for e in entries if e["matches_register_terms"]),
            "all_match_register_terms": bool(entries) and all(e["matches_register_terms"] for e in entries),
            "all_notes_carry_terms_note": bool(entries) and all(e.get("notes_carry_terms_note") for e in entries),
            "updated_this_run": sum(1 for e in entries if e["updated_this_run"]),
            "first_pass_files_outside_lane_paths": sum(
                1 for e in entries if e["location"] == "first_pass_outside_lane_paths"
            ),
        },
    }
    previous = load_report_sections().get("sidecars", {})
    history: list[JsonDict] = list(previous.get("apply_history", []))
    if apply:
        history.append(
            {
                "utc": section["generated_utc"],
                "updated_files": [e["path"] for e in entries if e["updated_this_run"]],
            }
        )
    section["apply_history"] = history
    return section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="rewrite mismatching sidecars in place")
    args = parser.parse_args()
    section = run(apply=args.apply)
    section["source_manifest"] = build_source_manifest(["spikes/audits/audit_sidecars.py"])
    path = update_report("sidecars", section)
    print(f"wrote {path}")
    for key, value in section["summary"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
