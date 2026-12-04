"""Tests for PDH shaping and summaries, the source manifest helpers, the speed-probe state and the monitor summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmarks import cpu_sets, lp_speed_probe, pdh
from benchmarks.spikes import load_monitor

WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="Windows API")


def _raw(perf: list[float], limit: float = 100.0, passive: float = 100.0) -> dict[str, dict[str, float]]:
    n = len(perf)
    raw: dict[str, dict[str, float]] = {
        "perf_pct": {f"0,{i}": v for i, v in enumerate(perf)},
        "freq_mhz": {f"0,{i}": 2000.0 for i in range(n)},
        "time_pct": {f"0,{i}": 10.0 * i for i in range(n)},
        "utility_pct": {f"0,{i}": 5.0 for i in range(n)},
        "perf_limit_pct": {f"0,{i}": limit for i in range(n)},
        "perf_limit_flags": {f"0,{i}": 0.0 for i in range(n)},
        "temperature_dk": {r"\_TZ.THRM": 3232.0},
        "passive_limit_pct": {r"\_TZ.THRM": passive},
        "throttle_reasons": {r"\_TZ.THRM": 0.0},
    }
    for key in ("perf_pct", "freq_mhz"):
        raw[key]["_Total"] = 1.0
        raw[key]["0,_Total"] = 1.0
    return raw


def test_parse_lp_instance() -> None:
    assert pdh.parse_lp_instance("0,12") == 12
    assert pdh.parse_lp_instance("0,_Total") is None
    assert pdh.parse_lp_instance("_Total") is None
    assert pdh.parse_lp_instance("1,3") is None


def test_shape_sample_and_summary() -> None:
    sample = pdh.shape_sample(_raw([150.0, 200.0, 210.0]), 3)
    assert sample["effective_mhz"] == [3000.0, 4000.0, 4200.0]
    assert sample["thermal_zones"][0]["temperature_c"] == pytest.approx(50.05)
    assert sample["thermal_zones"][0]["throttle_reasons"] == 0
    other = pdh.shape_sample(_raw([150.0, 200.0, 180.0], limit=90.0, passive=95.0), 3)
    summary = pdh.summarize_cpu_state([sample, other, {"error": "x"}], benchmark_lp=2)
    assert summary["n_samples"] == 2
    assert summary["benchmark_lp_effective_mhz"]["min"] == pytest.approx(3600.0)
    assert summary["benchmark_lp_effective_mhz"]["mean"] == pytest.approx(3900.0)
    assert summary["perf_limit_pct_min_all_lps"] == pytest.approx(90.0)
    assert summary["lps_with_perf_limit_below_100"] == [0, 1, 2]
    assert summary["thermal_zone_passive_limit_pct_min"] == pytest.approx(95.0)
    assert pdh.summarize_cpu_state([], 0) == {"n_samples": 0}


@WINDOWS_ONLY
def test_live_pdh_snapshot() -> None:
    import psutil

    n_lp = psutil.cpu_count(logical=True) or 1
    snap = pdh.snapshot(n_lp, 0.2)
    assert "error" not in snap
    assert len(snap["perf_pct"]) == n_lp
    assert all(v is not None for v in snap["freq_mhz"])


def test_git_porcelain_and_manifest_comparison() -> None:
    parsed = cpu_sets.parse_git_porcelain("?? benchmarks/pdh.py\n M uv.lock\n")
    assert parsed == {"benchmarks/pdh.py": "??", "uv.lock": " M"}
    start = {"files": [{"path": "a.py", "sha256": "1"}, {"path": "b.py", "sha256": "2"}]}
    same = cpu_sets.compare_manifests(
        start, {"files": [{"path": "a.py", "sha256": "1"}, {"path": "b.py", "sha256": "2"}]}
    )
    assert same["unchanged"]
    end = {"files": [{"path": "a.py", "sha256": "9"}, {"path": "c.py", "sha256": "3"}]}
    diff = cpu_sets.compare_manifests(start, end)
    assert not diff["unchanged"]
    assert diff["changed"] == ["a.py"]
    assert diff["added"] == ["c.py"]
    assert diff["removed"] == ["b.py"]


def test_source_manifest_lists_lane_files() -> None:
    manifest = cpu_sets.source_manifest("test")
    paths = {row["path"] for row in manifest["files"]}
    assert "benchmarks/spikes/imm_kernel.py" in paths
    assert "uv.lock" in paths
    assert manifest["packages"]["numba"]
    assert isinstance(manifest["git_dirty"], bool)
    assert len(manifest["files_combined_sha256"]) == 64


def test_speed_probe_state_and_summary() -> None:
    sample = {"time_pct": [5.0, 1.0, 100.0, 40.0], "effective_mhz": [2000.0, 2100.0, 4200.0, 3000.0]}
    state = lp_speed_probe.state_during(sample, 2, [3])
    assert state["lp_effective_mhz"] == pytest.approx(4200.0)
    assert state["sibling_time_pct_max"] == pytest.approx(40.0)
    assert state["other_lps_time_pct_mean"] == pytest.approx(3.0)
    classification = {
        "logical_processors_by_label": {"zen5": [0, 1], "zen5c": [2, 3]},
        "physical_cores": {"0": [0, 1], "2": [2, 3]},
    }
    assert lp_speed_probe.siblings_of(1, classification) == [0]
    rows = [
        {"lp": 0, "ran_on_lp": 0, "p10_us_per_lu": 0.50, "median_us_per_lu": 0.55, "state_during_probe": state},
        {"lp": 1, "ran_on_lp": 1, "p10_us_per_lu": 0.52, "median_us_per_lu": 0.56, "state_during_probe": None},
        {"lp": 2, "ran_on_lp": 2, "p10_us_per_lu": 0.51, "median_us_per_lu": 0.80, "state_during_probe": None},
        {"lp": 3, "ran_on_lp": 3, "p10_us_per_lu": 0.75, "median_us_per_lu": 0.82, "state_during_probe": None},
    ]
    summary = lp_speed_probe.summarize_probe(rows, classification, samples=10, reps=5, state_recorded=True)
    assert summary["every_zen5c_median_slower_than_every_zen5_median"]
    assert not summary["every_zen5c_p10_slower_than_every_zen5_p10"]
    assert summary["lps_probed_with_busy_smt_sibling"] == [0]


def test_load_monitor_summary_with_cpu_state_and_gpu(tmp_path: Path) -> None:
    path = tmp_path / "load.jsonl"
    state = pdh.shape_sample(_raw([100.0, 100.0, 200.0]), 3)
    gpu = {
        "utilization_gpu_pct": 12.0,
        "process_sm_util_pct": {"5": 11.0},
        "process_names": {"5": "dwm.exe"},
        "process_utilization_available": True,
        "memory_free_mib": 7000.0,
    }
    lines = [
        {"t_epoch": 10.0, "per_lp": [0.0, 50.0, 100.0], "cpu_state": state, "gpu": gpu},
        {"t_epoch": 11.0, "per_lp": [10.0, 70.0, 100.0], "cpu_state": state, "gpu": gpu},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    summary = load_monitor.summarize(path, {"w": (9.5, 11.5)}, 2, [1])
    window = summary["w"]
    assert window["cpu_state"]["benchmark_lp_effective_mhz"]["mean"] == pytest.approx(4000.0)
    assert window["gpu"]["display_compositor_mean_sm_util_pct"] == pytest.approx(11.0)
    assert window["gpu"]["max_other_process_mean_sm_util_pct"] is None
    assert window["other_lps_mean_pct"] == pytest.approx(5.0)
