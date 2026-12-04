"""Latency summaries (percentiles, jitter, exceedances, log histograms) and TSC-to-nanosecond calibration."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

QUANTILES: dict[str, float] = {"p50": 0.50, "p90": 0.90, "p99": 0.99, "p99_9": 0.999}
THRESHOLDS_US: tuple[float, ...] = (100.0, 250.0, 600.0, 1000.0)
HIST_EDGES_US = np.concatenate([[0.0], np.logspace(0, 5, 26)])  # 1 us .. 100 ms, 5 bins per decade


def summarize_us(values_us: np.ndarray, thresholds_us: Sequence[float] = THRESHOLDS_US) -> dict[str, Any]:
    """Percentiles (numpy linear interpolation), mean, std, jitter and exceedance counts of latencies in us."""
    data = np.asarray(values_us, dtype=np.float64)
    if data.size == 0:
        raise ValueError("no samples")
    q = np.quantile(data, list(QUANTILES.values()))
    stats: dict[str, Any] = {"n": int(data.size)}
    stats.update({name: float(val) for name, val in zip(QUANTILES, q, strict=True)})
    stats.update(
        {
            "min": float(data.min()),
            "max": float(data.max()),
            "mean": float(data.mean()),
            "std": float(data.std()),
            "jitter_p99_minus_p50": float(q[2] - q[0]),
            "jitter_p99_9_minus_p50": float(q[3] - q[0]),
            "exceedances": {
                f"gt_{int(t)}_us": {"count": int(np.count_nonzero(data > t)), "fraction": float(np.mean(data > t))}
                for t in thresholds_us
            },
        }
    )
    counts, _ = np.histogram(np.clip(data, 0.0, HIST_EDGES_US[-1]), bins=HIST_EDGES_US)
    stats["histogram"] = {"edges_us": [round(float(e), 4) for e in HIST_EDGES_US], "counts": counts.tolist()}
    return stats


def calibrate_tsc(read_tsc: Callable[[], int], *, repeats: int = 200) -> tuple[int, float]:
    """One (TSC, perf_counter_ns) pair: the tightest of ``repeats`` brackets, perf time at the bracket midpoint."""
    best_width = None
    best: tuple[int, float] = (0, 0.0)
    for _ in range(repeats):
        a = time.perf_counter_ns()
        tsc = int(read_tsc())
        b = time.perf_counter_ns()
        if best_width is None or b - a < best_width:
            best_width = b - a
            best = (tsc, 0.5 * (a + b))
    return best


def tsc_per_ns(first: tuple[int, float], second: tuple[int, float]) -> float:
    """TSC ticks per nanosecond between two calibration pairs."""
    dt_ns = second[1] - first[1]
    if dt_ns <= 0:
        raise ValueError("calibration pairs must be increasing in time")
    return (second[0] - first[0]) / dt_ns


def exceedance_runs(flags: np.ndarray) -> dict[str, int]:
    """Number of exceedance events and the longest run of consecutive flagged samples."""
    f = np.asarray(flags, dtype=bool)
    if f.size == 0 or not f.any():
        return {"events": 0, "longest_run": 0}
    padded = np.concatenate([[False], f, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, ends = edges[0::2], edges[1::2]
    return {"events": int(starts.size), "longest_run": int((ends - starts).max())}
