"""Tests for process-control helpers, latency statistics and the load-monitor summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks import winproc
from benchmarks.spikes import latency_stats, load_monitor


def test_lp_mask_roundtrip_and_bounds() -> None:
    assert winproc.lp_mask([0, 2, 19]) == (1 | 4 | (1 << 19))
    assert winproc.mask_to_lps(winproc.lp_mask([2, 3, 7])) == [2, 3, 7]
    with pytest.raises(ValueError, match="out of group-0 range"):
        winproc.lp_mask([64])


def test_priority_class_names() -> None:
    assert winproc.priority_class_name(0x80) == "high"
    assert winproc.priority_class_name(0x20) == "normal"
    assert winproc.priority_class_name(0x1234).startswith("unknown")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows API")
def test_live_processor_number_and_cycle_time() -> None:
    import psutil

    assert 0 <= winproc.current_processor_number() < (psutil.cpu_count() or 1)
    before = winproc.thread_cycle_time()
    total = sum(i * i for i in range(200_000))
    assert total > 0
    assert winproc.thread_cycle_time() > before


def test_summarize_us_matches_numpy() -> None:
    rng = np.random.default_rng(1)
    data = rng.gamma(2.0, 20.0, size=10_000)
    stats = latency_stats.summarize_us(data, thresholds_us=(50.0, 250.0))
    assert stats["n"] == data.size
    assert stats["p99"] == pytest.approx(float(np.quantile(data, 0.99)))
    assert stats["p99_9"] == pytest.approx(float(np.quantile(data, 0.999)))
    assert stats["exceedances"]["gt_50_us"]["count"] == int((data > 50.0).sum())
    assert sum(stats["histogram"]["counts"]) == data.size
    assert stats["jitter_p99_minus_p50"] == pytest.approx(stats["p99"] - stats["p50"])
    with pytest.raises(ValueError, match="no samples"):
        latency_stats.summarize_us(np.array([]))


def test_exceedance_runs() -> None:
    flags = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)
    assert latency_stats.exceedance_runs(flags) == {"events": 3, "longest_run": 3}
    assert latency_stats.exceedance_runs(np.zeros(5, dtype=bool)) == {"events": 0, "longest_run": 0}


def test_tsc_calibration_arithmetic() -> None:
    counter = iter(range(0, 10_000_000, 1000))
    first = latency_stats.calibrate_tsc(lambda: next(counter), repeats=3)
    assert first[1] > 0
    assert latency_stats.tsc_per_ns((1_000, 0.0), (3_000, 1_000.0)) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="increasing"):
        latency_stats.tsc_per_ns((0, 5.0), (10, 5.0))


def test_load_monitor_summary(tmp_path: Path) -> None:
    path = tmp_path / "load.jsonl"
    lines = [
        {"t_epoch": 10.0, "per_lp": [0.0, 0.0, 100.0, 50.0, 10.0, 30.0]},
        {"t_epoch": 11.0, "per_lp": [20.0, 0.0, 100.0, 70.0, 10.0, 10.0], "top": [{"name": "x.exe", "cpu_pct": 80.0}]},
        {"t_epoch": 30.0, "per_lp": [99.0] * 6},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    summary = load_monitor.summarize(path, {"timed": (9.5, 11.5), "empty": (100.0, 101.0)}, 2, [3])
    timed = summary["timed"]
    assert timed["n_samples"] == 2
    assert timed["benchmark_lp_mean_pct"] == pytest.approx(100.0)
    assert timed["sibling_lps_mean_pct"] == pytest.approx(60.0)
    assert timed["sibling_lps_max_pct"] == pytest.approx(70.0)
    assert timed["other_lps_mean_pct"] == pytest.approx((0 + 0 + 10 + 30 + 20 + 0 + 10 + 10) / 8)
    assert timed["top_processes_mean_cpu_pct_of_one_lp"] == [{"name": "x.exe", "cpu_pct": 80.0}]
    assert summary["empty"] == {"n_samples": 0}
