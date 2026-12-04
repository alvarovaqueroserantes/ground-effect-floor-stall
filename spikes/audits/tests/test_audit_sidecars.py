"""Tests for the lane sidecar check: register terms per location, in-place metadata rewrite, verify-only mode."""

from __future__ import annotations

from pathlib import Path

import pytest
from adtfs.core.provenance import write_sidecar

import audit_common
from audit_common import read_sidecar
from audit_sidecars import run


def _store(root: Path, rel: str, *, licence: str, research_only: bool, notes: str = "specific note") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic content for " + rel.encode())
    write_sidecar(path, source_url="https://www.fia.com/x", licence=licence, research_only=research_only, notes=notes)
    return path


def test_run_applies_register_terms_in_place(
    data_root_tmp: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit_common, "report_path", lambda: tmp_path / "report.json")
    reg = _store(
        data_root_tmp, "raw/regulations/tr.pdf", licence="LicenseRef-FIA-copyright (c) FIA; prose", research_only=True
    )
    td = _store(
        data_root_tmp,
        "raw/results/f2/2031/example/ex_technical_delegates_report_1.pdf",
        licence="LicenseRef-FIA-copyright (c) FIA; prose",
        research_only=True,
    )
    osm = _store(
        data_root_tmp, "raw/tracks/osm/ex.json", licence="ODbL-1.0 (c) OpenStreetMap contributors", research_only=True
    )
    jolpica = _store(
        data_root_tmp,
        "raw/dem/reference/jolpica/ex.json",
        licence="LicenseRef-Jolpica-F1-data-unverified",
        research_only=True,
    )
    orphan = data_root_tmp / "raw" / "dem" / "copernicus" / "glo-30" / "tileList.txt"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("no sidecar", encoding="utf-8")

    verify = run(apply=False)
    assert verify["summary"]["files_checked"] == 5
    assert verify["summary"]["matching_register_terms"] == 1  # only the Jolpica file already matches
    assert verify["summary"]["sidecars_missing"] == 1
    assert verify["summary"]["updated_this_run"] == 0

    applied = run(apply=True)
    assert applied["summary"]["updated_this_run"] == 4  # the matching Jolpica sidecar still gains its terms note
    assert applied["summary"]["matching_register_terms"] == 4
    assert not applied["summary"]["all_match_register_terms"]  # the file without a sidecar is reported, not invented
    assert applied["summary"]["first_pass_files_outside_lane_paths"] == 1
    assert applied["apply_history"][-1]["updated_files"]
    assert (read_sidecar(reg).licence, read_sidecar(reg).research_only) == ("LicenseRef-FIA-copyright", False)
    assert (read_sidecar(td).licence, read_sidecar(td).research_only) == ("LicenseRef-FIA-copyright", False)
    assert (read_sidecar(osm).licence, read_sidecar(osm).research_only) == ("ODbL-1.0", False)
    assert read_sidecar(jolpica).research_only
    assert read_sidecar(osm).notes.startswith("specific note Terms: ")
    assert run(apply=True)["summary"]["updated_this_run"] == 0
