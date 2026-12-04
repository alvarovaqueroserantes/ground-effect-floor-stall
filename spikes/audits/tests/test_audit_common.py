"""Tests for the pure audit helpers: host allowlist, register terms on sidecars, manifest and report merging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from adtfs.core.provenance import write_sidecar

import audit_common
from audit_common import (
    TERMS_FIA_REGULATIONS,
    TERMS_JOLPICA,
    TERMS_OSM,
    copy_with_provenance,
    ensure_sidecar_terms,
    host_is_allowed,
    merge_notes,
    read_sidecar,
    sidecar_path,
    strip_terms_note,
    update_report,
    url_is_allowed,
    verify_sidecar,
)


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("fia.com", True),
        ("www.fia.com", True),
        ("api.fia.com", True),
        ("www.fiaformula2.com", True),
        ("ltss.fiaformula2.com", True),
        ("www.fiaformula3.com", True),
        ("copernicus-dem-30m.s3.amazonaws.com", True),
        ("copernicus-dem-90m.s3.amazonaws.com", True),
        ("overpass-api.de", True),
        ("api.jolpi.ca", True),
        ("raw.githubusercontent.com", True),
        ("api.formula1.com", False),
        ("res.cloudinary.com", False),
        ("evilfia.com", False),
        ("fia.com.example.org", False),
        ("s3.amazonaws.com", False),
    ],
)
def test_host_allowlist(host: str, allowed: bool) -> None:
    assert host_is_allowed(host) is allowed


def test_url_requires_https_and_host() -> None:
    assert url_is_allowed("https://www.fia.com/documents")
    assert not url_is_allowed("http://www.fia.com/documents")
    assert not url_is_allowed("https:///nohost")
    assert not url_is_allowed("ftp://fia.com/file.pdf")


def test_register_terms_use_bare_identifiers() -> None:
    terms = [v for k, v in vars(audit_common).items() if k.startswith("TERMS_")]
    assert len(terms) == 8
    for item in terms:
        assert " " not in item.licence, item.licence  # prose belongs in notes (register §3, rule 6)
    assert TERMS_JOLPICA.research_only
    assert not any(t.research_only for t in terms if t is not TERMS_JOLPICA)


def test_merge_notes_is_idempotent() -> None:
    once = merge_notes("Overpass query: x", TERMS_OSM)
    assert once.startswith("Overpass query: x Terms: ")
    assert merge_notes(once, TERMS_OSM) == once
    assert strip_terms_note(once) == "Overpass query: x"
    assert merge_notes("", TERMS_OSM) == f"Terms: {TERMS_OSM.note}"


def _stored_file(path: Path, *, licence: str, research_only: bool, notes: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.7\n% synthetic\n")
    write_sidecar(
        path, source_url="https://www.fia.com/doc.pdf", licence=licence, research_only=research_only, notes=notes
    )
    return path


def test_ensure_sidecar_terms_rewrites_metadata_only(tmp_path: Path) -> None:
    path = _stored_file(
        tmp_path / "doc.pdf",
        licence="LicenseRef-FIA-copyright (c) FIA; publicly downloadable, research use only, never redistributed",
        research_only=True,
        notes="2025 FIA Formula 3 Technical Regulations Issue 5",
    )
    before = read_sidecar(path)
    assert ensure_sidecar_terms(path, TERMS_FIA_REGULATIONS, before.notes)
    after = read_sidecar(path)
    assert (after.licence, after.research_only) == ("LicenseRef-FIA-copyright", False)
    assert after.notes.startswith("2025 FIA Formula 3 Technical Regulations Issue 5 Terms: ")
    assert (after.source_url, after.retrieved_utc, after.sha256) == (
        before.source_url,
        before.retrieved_utc,
        before.sha256,
    )
    assert not ensure_sidecar_terms(path, TERMS_FIA_REGULATIONS, after.notes)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_sidecar_terms(path, TERMS_FIA_REGULATIONS, "")


def test_copy_with_provenance_keeps_origin(tmp_path: Path) -> None:
    source = _stored_file(tmp_path / "legacy" / "x.json", licence="ODbL-1.0 (c) prose", research_only=True, notes="q")
    dest = tmp_path / "new" / "x.json"
    record = copy_with_provenance(source, dest, terms=TERMS_OSM, notes="Overpass query: q")
    assert record.status == "copied"
    assert verify_sidecar(dest)
    copied, original = read_sidecar(dest), read_sidecar(source)
    assert (copied.source_url, copied.retrieved_utc, copied.sha256) == (
        original.source_url,
        original.retrieved_utc,
        original.sha256,
    )
    assert (copied.licence, copied.research_only) == ("ODbL-1.0", False)
    assert copy_with_provenance(source, dest, terms=TERMS_OSM, notes="Overpass query: q").status == "cached"
    assert sidecar_path(source).exists()  # the legacy file is left in place


def test_source_manifest_records_sources_and_versions() -> None:
    manifest = audit_common.build_source_manifest(["test"])
    assert "spikes/audits/audit_common.py" in manifest["sources_sha256"]
    assert "src/adtfs/core/provenance.py" in manifest["sources_sha256"]
    assert all(len(v) == 64 for v in manifest["sources_sha256"].values())
    assert set(audit_common.MANIFEST_PACKAGES) <= set(manifest["packages"])
    assert isinstance(manifest["git_dirty"], bool)
    assert manifest["python"].startswith("3.13")


def test_update_report_merges_sections_and_flags_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "report.json"
    monkeypatch.setattr(audit_common, "report_path", lambda: target)
    update_report("dem", {"value": 1})
    update_report("regulations", {"value": 2, "source_manifest": audit_common.build_source_manifest()})
    update_report("dem", {"value": 3})
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["sections"]["dem"] == {"value": 3}
    assert report["sections"]["regulations"]["value"] == 2
    assert report["milestone"] == 1
    assert report["lane"] == "regs"
    assert report["source_manifest"]["sources_sha256"]
    stale = report["sections_with_sources_changed_since_generation"]
    assert stale["dem"] == ["<no source_manifest recorded>"]
    assert stale["regulations"] == []


def test_build_top_summary_g1_flags_and_cross_check() -> None:
    verified = {"verified": True}
    checks = {
        cid: {"per_document": {"f3_2025_iss4b": verified, "f3_2025_iss5": verified}}
        for cid in audit_common.F3_DATA_SETUP_CHECKS
    }
    sections = {
        "regulations": {"checks": checks, "summary": {"verified_per_document": {}}},
        "results": {
            "summary": {
                "series_season_venues_expected": 16,
                "series_season_venues_found_on_fia_com": 16,
                "reserved_files_still_in_data_root": 0,
            },
            "samples": [
                {
                    "series": "F2",
                    "season": 2025,
                    "venue": "barcelona",
                    "kind": "qualifying_final",
                    "parsed": {"derived_lap_length_from_speed_m": 4657.0},
                }
            ],
        },
        "dem": {
            "summary": {
                "audited_venues": [{"key": "barcelona"}, {"key": "baku"}],
                "glo30_all_checked_tiles_available": False,
                "glo90_all_checked_tiles_available": True,
                "glo30_unavailable_venues": ["baku"],
                "dataset_per_venue": {"barcelona": "GLO-30", "baku": "GLO-90"},
            },
            "circuits": {"barcelona": {"tumftm": {"centerline_length_closed_m": 4649.8}}},
        },
        "sidecars": {"summary": {"all_match_register_terms": True}},
    }
    summary = audit_common.build_top_summary(sections)
    assert summary["g1_f3_tr_data_setup_articles_verified"]
    assert summary["g1_f2_f3_results_archives"]["status"] == "located"
    assert summary["g1_f2_f3_results_archives"]["reserved_files_still_in_data_root"] == 0
    assert "copernicus_glo30_available_all_venues" not in summary
    assert not summary["copernicus_glo30_available_all_audited_venues"]
    assert summary["copernicus_glo30_unavailable_venues"] == ["baku"]
    assert summary["copernicus_dataset_per_venue"]["baku"] == "GLO-90"
    assert summary["sidecars_matching_register_terms"]
    cross = summary["cross_check_lap_length_vs_tumftm_centerline"]["barcelona"]
    assert cross["relative_difference"] == pytest.approx((4649.8 - 4657.0) / 4657.0, abs=1e-5)
    checks["gps"]["per_document"]["f3_2025_iss5"] = {"verified": False}
    assert not audit_common.build_top_summary(sections)["g1_f3_tr_data_setup_articles_verified"]
