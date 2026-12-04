"""Per-logical-processor speed probe that corroborates the efficiency-class labels of ``benchmarks.cpu_sets``.

A fixed allocation-free numba workload (dense 14x14 LU factorizations) is timed with ``perf_counter_ns`` while the
calling thread is pinned to one logical processor at a time (HIGH priority class). Both the fastest decile and the
median per LP are summarized by label.

Background load is not controlled, so the state of the machine during each LP's probe is recorded from PDH counters
(``benchmarks.pdh``): the probed LP's effective frequency, the utilization of its SMT sibling and the mean utilization
of all other LPs. A busy SMT sibling or a lower effective frequency slows even the fastest decile of a Zen 5 LP, so the
probe corroborates, and never defines, the efficiency-class labels.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit

from benchmarks import pdh, winproc

PROBE_N = 14
BUSY_SIBLING_PCT = 5.0


@njit(cache=True, nogil=True, fastmath=False)
def probe_workload(a: np.ndarray, work: np.ndarray, reps: int) -> float:
    """Factor a diagonally dominant 14x14 matrix ``reps`` times (Doolittle, no pivoting); returns a checksum."""
    n = a.shape[0]
    checksum = 0.0
    for _ in range(reps):
        for i in range(n):
            for j in range(n):
                work[i, j] = a[i, j]
        for k in range(n):
            pivot = work[k, k]
            for i in range(k + 1, n):
                factor = work[i, k] / pivot
                work[i, k] = factor
                for j in range(k + 1, n):
                    work[i, j] -= factor * work[k, j]
        checksum += work[n - 1, n - 1]
    return checksum


def _probe_matrix() -> np.ndarray:
    rng = np.random.default_rng(20260914)
    a = rng.standard_normal((PROBE_N, PROBE_N))
    return a + PROBE_N * np.eye(PROBE_N)


def siblings_of(lp: int, classification: dict[str, Any]) -> list[int]:
    for lps in classification.get("physical_cores", {}).values():
        if lp in lps:
            return [other for other in lps if other != lp]
    return []


def state_during(sample: dict[str, Any], lp: int, siblings: list[int]) -> dict[str, Any]:
    """Machine state of one probe interval from a shaped PDH sample (see :func:`benchmarks.pdh.shape_sample`)."""
    time_pct = sample.get("time_pct", [])
    n_lp = len(time_pct)
    others = [i for i in range(n_lp) if i != lp and i not in siblings and time_pct[i] is not None]
    sibling_values = [time_pct[i] for i in siblings if i < n_lp and time_pct[i] is not None]
    return {
        "lp_effective_mhz": sample.get("effective_mhz", [None] * (lp + 1))[lp] if lp < n_lp else None,
        "lp_time_pct": time_pct[lp] if lp < n_lp else None,
        "sibling_time_pct_max": max(sibling_values) if sibling_values else None,
        "other_lps_time_pct_mean": sum(time_pct[i] for i in others) / len(others) if others else None,
    }


def time_on_lp(
    lp: int, *, samples: int = 300, reps: int = 50, sampler: Any = None, siblings: list[int] | None = None
) -> dict[str, Any]:
    """Pin the calling thread to ``lp`` and time ``samples`` calls of the workload (PDH state over the timing)."""
    a = _probe_matrix()
    work = np.empty_like(a)
    winproc.set_thread_affinity([lp])
    time.sleep(0.02)
    probe_workload(a, work, reps)
    on_lp = winproc.current_processor_number()
    if sampler is not None:
        sampler.query.collect()
    durations = np.empty(samples, dtype=np.int64)
    for i in range(samples):
        t0 = time.perf_counter_ns()
        probe_workload(a, work, reps)
        durations[i] = time.perf_counter_ns() - t0
    state = None if sampler is None else state_during(sampler.sample(), lp, siblings or [])
    per_rep_us = durations / reps / 1e3
    return {
        "lp": lp,
        "ran_on_lp": on_lp,
        "p10_us_per_lu": float(np.quantile(per_rep_us, 0.10)),
        "median_us_per_lu": float(np.median(per_rep_us)),
        "state_during_probe": state,
    }


def run_speed_probe(classification: dict[str, Any], *, samples: int = 300, reps: int = 50) -> dict[str, Any]:
    """Time the workload on every logical processor and summarize by efficiency-class label."""
    all_lps = sorted(lp for lps in classification["logical_processors_by_label"].values() for lp in lps)
    probe_workload(_probe_matrix(), np.empty((PROBE_N, PROBE_N)), 1)  # compile or load cache before pinning
    try:
        sampler: pdh.CpuStateSampler | None = pdh.CpuStateSampler(len(all_lps))
    except OSError:
        sampler = None
    previous_priority = winproc.get_priority_class()
    previous_mask = None
    rows: list[dict[str, Any]] = []
    try:
        winproc.set_priority_class("high")
        for lp in all_lps:
            mask = winproc.set_thread_affinity([lp])
            previous_mask = mask if previous_mask is None else previous_mask
            rows.append(
                time_on_lp(lp, samples=samples, reps=reps, sampler=sampler, siblings=siblings_of(lp, classification))
            )
    finally:
        if previous_mask is not None:
            winproc.set_thread_affinity(winproc.mask_to_lps(previous_mask))
        winproc.set_priority_class(previous_priority)
        if sampler is not None:
            sampler.close()
    return summarize_probe(rows, classification, samples=samples, reps=reps, state_recorded=sampler is not None)


def summarize_probe(
    rows: list[dict[str, Any]],
    classification: dict[str, Any],
    *,
    samples: int,
    reps: int,
    state_recorded: bool,
) -> dict[str, Any]:
    by_label: dict[str, dict[str, float]] = {}
    for label, lps in classification["logical_processors_by_label"].items():
        p10 = [r["p10_us_per_lu"] for r in rows if r["lp"] in lps]
        p50 = [r["median_us_per_lu"] for r in rows if r["lp"] in lps]
        by_label[label] = {
            "median_of_p10_us_per_lu": float(np.median(p10)),
            "min_p10_us_per_lu": float(np.min(p10)),
            "max_p10_us_per_lu": float(np.max(p10)),
            "median_of_medians_us_per_lu": float(np.median(p50)),
            "min_median_us_per_lu": float(np.min(p50)),
            "max_median_us_per_lu": float(np.max(p50)),
        }
    ratio_p10 = math.nan
    ratio_p50 = math.nan
    separated = False
    separated_p10 = False
    if "zen5" in by_label and "zen5c" in by_label:
        fast, slow = by_label["zen5"], by_label["zen5c"]
        ratio_p10 = slow["median_of_p10_us_per_lu"] / fast["median_of_p10_us_per_lu"]
        ratio_p50 = slow["median_of_medians_us_per_lu"] / fast["median_of_medians_us_per_lu"]
        separated = slow["min_median_us_per_lu"] > fast["max_median_us_per_lu"]
        separated_p10 = slow["min_p10_us_per_lu"] > fast["max_p10_us_per_lu"]
    busy = [
        r["lp"]
        for r in rows
        if r.get("state_during_probe")
        and r["state_during_probe"]["sibling_time_pct_max"] is not None
        and r["state_during_probe"]["sibling_time_pct_max"] > BUSY_SIBLING_PCT
    ]
    return {
        "workload": f"{PROBE_N}x{PROBE_N} Doolittle LU, {reps} factorizations per timed call, {samples} calls per LP",
        "priority_class": "high",
        "background_load_controlled": False,
        "load_and_frequency_state_recorded": state_recorded,
        "per_lp": rows,
        "by_label": by_label,
        "zen5c_over_zen5_p10_time_ratio": ratio_p10,
        "zen5c_over_zen5_median_time_ratio": ratio_p50,
        "every_zen5c_median_slower_than_every_zen5_median": separated,
        "every_zen5c_p10_slower_than_every_zen5_p10": separated_p10,
        "lps_probed_with_busy_smt_sibling": busy,
        "busy_sibling_threshold_time_pct": BUSY_SIBLING_PCT,
        "all_samples_on_requested_lp": all(r["ran_on_lp"] == r["lp"] for r in rows),
    }
