"""The G1 pack audit report ``validation/reports/audit_packs.json``: content, source manifest and entry point."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from packs_testkit import FAST_MC, PACK_IDS, ROOT

from adtfs.core.packs import (
    AUDIT_REPORT_GENERATOR,
    AUDIT_REPORT_RELATIVE_PATH,
    MonteCarloSettings,
    build_audit_report,
    main,
    source_manifest,
    write_audit_report,
)


def test_source_manifest_hashes_generators_and_inputs() -> None:
    manifest = source_manifest()
    files = {entry["path"]: entry for entry in manifest["files"]}
    for path in (
        "src/adtfs/core/packs.py",
        "src/adtfs/contracts/vehicle.py",
        "configs/vehicles/f2_2024.yaml",
        "configs/scenarios/stall_16_22mm.yaml",
        "configs/provenance/circularity.yaml",
        "configs/provenance/kb_facts.yaml",
        "docs/knowledge_base.md",
        "validation/reports/audit_regs_results_dem.json",
    ):
        assert path in files, path
        assert files[path]["sha256"] == hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    assert files["src/adtfs/core/packs.py"]["role"] == "generator"
    assert files["configs/vehicles/f2_2024.yaml"]["role"] == "input"
    assert isinstance(manifest["git_dirty"], bool)
    assert manifest["git_dirty"] == (manifest["git_head"] is None or bool(manifest["git_dirty_paths"]))
    assert {"numpy", "scipy", "pydantic", "pyyaml"} <= set(manifest["packages"])
    assert manifest["generated_utc"].endswith("Z")
    assert manifest["contract_version"] == "1.1.0"


def test_report_carries_the_g1_criterion_and_diagnostics(tmp_path: Path) -> None:
    report = build_audit_report(settings=MonteCarloSettings(draws=5_000))
    assert (report["report"], report["gate"], report["milestone"]) == ("audit_packs", "G1", "M1")
    assert report["generated_by"] == AUDIT_REPORT_GENERATOR
    assert set(report["g1_pack_criterion"]["inclusive_fraction"]) == set(PACK_IDS)
    assert report["g1_pack_criterion"]["passed"] is True
    assert report["passed"] == (not report["issues"] and report["g1_pack_criterion"]["passed"])
    assert report["monte_carlo"]["draws"] == 5_000
    packs = {entry["pack_id"]: entry for entry in report["packs"]}
    assert packs["f2_2024"]["n_wear_measurement_holes"] == 7
    assert packs["f3_2025"]["n_wear_measurement_holes"] == 3
    assert [item["coordinate"] for item in packs["f2_2024"]["floor_state"]] == ["h_hat", "AR"]
    assert packs["f1_2023plus"]["plank_load_line"]["p_compliant"]["value"] == 1.0
    rows = report["scenarios"]["stall_16_22mm"]["reference_attitude"]
    assert {row["variant_id"] for row in rows} == {"reference_plane", "plank_bottom"}
    target = tmp_path / "audit_packs.json"
    write_audit_report(report, target)
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(json.dumps(report))
    assert b"\r\n" not in target.read_bytes()


def test_report_command_writes_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "nested" / "audit_packs.json"
    code = main(["report", "--output", str(target), "--draws", "2000", "--seed", "5"])
    written = json.loads(target.read_text(encoding="utf-8"))
    assert code == (0 if written["passed"] else 1)
    assert (written["monte_carlo"]["draws"], written["monte_carlo"]["seed"]) == (2000, 5)
    assert str(target) in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["report", "--draws", "0"])


def test_committed_report_matches_the_current_sources() -> None:
    path = ROOT / AUDIT_REPORT_RELATIVE_PATH
    assert path.is_file(), f"run: {AUDIT_REPORT_GENERATOR}"
    committed = json.loads(path.read_text(encoding="utf-8"))
    stale = [
        entry["path"]
        for entry in committed["source_manifest"]["files"]
        if not (ROOT / entry["path"]).is_file()
        or hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]
    ]
    assert stale == [], f"audit_packs.json is stale; regenerate with: {AUDIT_REPORT_GENERATOR}"
    current = build_audit_report(settings=FAST_MC)
    assert committed["g1_pack_criterion"]["inclusive_fraction"] == current["g1_pack_criterion"]["inclusive_fraction"]
    assert (
        committed["g1_pack_criterion"]["strict_source_fraction"]
        == current["g1_pack_criterion"]["strict_source_fraction"]
    )
    assert committed["issues"] == current["issues"]
