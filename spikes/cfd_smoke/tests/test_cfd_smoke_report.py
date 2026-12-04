"""Tests for the spike report assembly, provenance helpers and log parsers used by the runner scripts."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from cfd_smoke.artifacts import (
    GENERATED_LICENCE,
    LEGACY_OPENFOAM_TUTORIAL_LICENCE,
    OPENFOAM_TUTORIAL_LICENCE,
    generated_notes,
    generated_source,
    iter_data_files,
    relabel_legacy_record,
    sidecar_tree,
)
from cfd_smoke.report import (
    SECTIONS,
    check,
    file_sha256,
    git_state,
    json_safe,
    lane_sources,
    load_report,
    source_manifest,
    update_section,
)

from adtfs.core.provenance import ProvenanceRecord, sidecar_path, verify_sidecar

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"cfd_smoke_script_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_json_safe_handles_numpy_and_non_finite_values() -> None:
    data = {"a": np.float32(1.5), "b": np.int64(3), "c": [math.inf, np.nan], "d": np.array([1.0, 2.0]), "e": (1, 2)}
    assert json_safe(data) == {"a": 1.5, "b": 3, "c": [None, None], "d": [1.0, 2.0], "e": [1, 2]}
    json.dumps(json_safe(data), allow_nan=False)


def test_check_shape_matches_gate_reports() -> None:
    entry = check("x", True, "detail", {"v": np.float64(2.0)})
    assert entry == {"id": "x", "passed": True, "detail": "detail", "data": {"v": 2.0}}


def test_update_section_merges_and_summarizes(tmp_path: Path) -> None:
    path = tmp_path / "spike_cfd_toolchain.json"
    update_section("warp_d2q9_cavity", {"status": "passed", "value": np.float32(0.5)}, path=path)
    report = update_section("openfoam_docker", {"status": "failed"}, path=path)
    assert report["summary"] == {
        "warp_d2q9_cavity": "passed",
        "xlb_wsl2": "not_run",
        "openfoam_docker": "failed",
        "openfoam_podman": "not_run",
        "licence_inventory": "not_run",
    }
    assert "source_manifest" in report
    stored = load_report(path)
    assert set(stored["sections"]) == {"warp_d2q9_cavity", "openfoam_docker"}
    assert stored["sections"]["warp_d2q9_cavity"]["value"] == 0.5
    assert stored["report"] == "spike_cfd_toolchain"
    assert stored["milestone"] == 1
    assert set(stored["summary"]) == set(SECTIONS)


def test_update_section_rejects_unknown_names_and_statuses(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    with pytest.raises(ValueError, match="unknown section"):
        update_section("fluidx3d", {"status": "passed"}, path=path)
    with pytest.raises(ValueError, match="status"):
        update_section("xlb_wsl2", {"status": "great"}, path=path)
    assert not path.exists()


LANE = SCRIPTS.parent
REPORT_MODULE = "spikes/cfd_smoke/cfd_smoke/report.py"


def test_update_section_attaches_a_source_manifest_for_the_script(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    report = update_section(
        "licence_inventory",
        {"status": "inconclusive"},
        path=path,
        script=REPORT_MODULE,
        top_level={"deviations": ["x"]},
    )
    manifest = report["sections"]["licence_inventory"]["source_manifest"]
    assert manifest["generating_scripts"][0]["path"] == REPORT_MODULE
    assert manifest["generating_scripts"][0]["sha256"] == file_sha256(LANE / "cfd_smoke" / "report.py")
    assert isinstance(manifest["git_dirty"], bool)
    assert report["deviations"] == ["x"]
    top = report["source_manifest"]["section_generating_scripts"]["licence_inventory"]
    assert top["generating_scripts"][0]["path"] == REPORT_MODULE


def test_source_manifest_hashes_lane_files() -> None:
    rows = lane_sources()
    paths = {row["path"] for row in rows}
    assert REPORT_MODULE in paths
    assert all(len(row["sha256"]) == 64 for row in rows)
    manifest = source_manifest(["spikes/cfd_smoke/does_not_exist.py"], {"tool": "x"})
    assert manifest["generating_scripts"] == [{"path": "spikes/cfd_smoke/does_not_exist.py", "sha256": None}]
    assert manifest["tools"] == {"tool": "x"}
    assert set(git_state()) >= {"git_head", "git_dirty"}


def test_generated_source_names_the_script_hash_and_notes_the_git_state() -> None:
    digest = file_sha256(LANE / "cfd_smoke" / "report.py")
    assert generated_source(REPORT_MODULE) == f"generated:{REPORT_MODULE}@sha256:{digest}"
    assert generated_source("x.py", "ab") == "generated:x.py@sha256:ab"
    notes = generated_notes("case")
    assert notes.startswith("case; git_head=")
    assert "git_dirty=" in notes


def legacy_record(source_url: str, licence: str) -> ProvenanceRecord:
    return ProvenanceRecord(file_name="f", source_url=source_url, licence=licence, sha256="0" * 64, size_bytes=1)


def test_relabel_legacy_records() -> None:
    commit = "813fc1b7ccb4e4f7b243b3053b0ae4ac24bb7fe6"
    generated = relabel_legacy_record(
        legacy_record(f"generated:spikes/cfd_smoke/scripts/a.py@{commit}", GENERATED_LICENCE)
    )
    assert generated is not None
    assert generated.source_url == "generated:spikes/cfd_smoke/scripts/a.py@unrecorded-version"
    assert commit in generated.notes
    assert generated.sha256 == "0" * 64
    tutorial = relabel_legacy_record(legacy_record("docker://image/tutorial", LEGACY_OPENFOAM_TUTORIAL_LICENCE))
    assert tutorial is not None
    assert tutorial.licence == OPENFOAM_TUTORIAL_LICENCE
    assert tutorial.source_url == "docker://image/tutorial"
    current = legacy_record("generated:x.py@sha256:ab", GENERATED_LICENCE)
    assert relabel_legacy_record(current) is None


def test_sidecar_tree_covers_every_data_file(tmp_path: Path) -> None:
    (tmp_path / "case" / "system").mkdir(parents=True)
    (tmp_path / "case" / "system" / "controlDict").write_text("endTime 0.5;", encoding="utf-8")
    (tmp_path / "log.txt").write_text("End", encoding="utf-8")
    records = sidecar_tree(
        tmp_path,
        source_for=lambda p: generated_source("script.py", "ab"),
        licence_for=lambda p: GENERATED_LICENCE,
    )
    assert len(records) == 2
    for path in iter_data_files(tmp_path):
        assert sidecar_path(path).exists()
        assert verify_sidecar(path)
    assert len(list(iter_data_files(tmp_path))) == 2  # sidecars are not data files


def test_openfoam_log_parser(tmp_path: Path) -> None:
    module = load_script("run_openfoam_docker")
    case = tmp_path / "cavity"
    (case / "system").mkdir(parents=True)
    for name in ("0", "0.1", "0.5"):
        (case / name).mkdir()
    (case / "system" / "controlDict").write_text("startTime 0;\nendTime         0.5;\n", encoding="utf-8")
    (case / "log.blockMesh").write_text(
        "Build  : _abc-1 OPENFOAM=2512\n  nCells: 400\nExecutionTime = 0.01 s  ClockTime = 0 s\n\nEnd\n",
        encoding="utf-8",
    )
    (case / "log.icoFoam").write_text(
        "Version: 2512\nTime = 0.005\nCourant Number mean: 0 max: 0.1\nTime = 0.01\n"
        "Courant Number mean: 0.2 max: 0.85\nExecutionTime = 0.12 s  ClockTime = 1 s\n\nEnd\n",
        encoding="utf-8",
    )
    parsed = module.parse_logs(case)
    assert parsed["blockMesh_ended"]
    assert parsed["icoFoam_ended"]
    assert parsed["n_cells"] == 400
    assert parsed["time_steps"] == 2
    assert parsed["courant_max_overall"] == 0.85
    assert parsed["final_time_directory_matches_end_time"]
    assert parsed["time_directories"] == ["0", "0.1", "0.5"]
    assert parsed["icoFoam_execution_time_s"] == 0.12
    assert parsed["openfoam_version_from_log"] == "2512"


def test_openfoam_runner_podman_entrypoint_and_legacy_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = load_script("run_openfoam_docker")
    calls: list[list[str]] = []

    def fake_run(command: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, '{"host": {}}', "")

    monkeypatch.setattr(legacy, "run", fake_run)
    monkeypatch.setattr(legacy, "runtime_executable", lambda runtime: runtime)
    assert legacy.engine_state("podman")["engine_running"]
    assert calls == [["podman", "info", "--format", "{{json .}}"]]
    with pytest.raises(ValueError, match="unsupported container runtime"):
        legacy.main("other")


def test_openfoam_runner_finds_podman_cli_in_existing_windows_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    legacy = load_script("run_openfoam_docker")
    executable = tmp_path / "RedHat" / "Podman" / "podman.exe"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(legacy.shutil, "which", lambda _name: None)
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path))

    assert legacy.runtime_executable("podman") == str(executable)
    assert legacy.runtime_executable("docker") == "docker"


def test_xlb_helpers() -> None:
    module = load_script("run_xlb_wsl")
    log = "Downloading a.whl (68 kB)\nDownloading b.whl (338.1 MB)\nDownloading c.whl (1.2 GB)\n"
    assert module.download_megabytes(log) == pytest.approx(0.068 + 338.1 + 1200.0)
    assert module.wsl_path(Path("/path/to/x.py")) == "/mnt/c/path/to/x.py"
