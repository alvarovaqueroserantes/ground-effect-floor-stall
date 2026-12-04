"""Run the GPS-free localization spike and write ``validation/reports/spike_gps_free_localization.json``.

Usage (repository root)::

    uv run python spikes/identifiability/run_gps_free_localization.py --drives 20 --workers 8

Stage 1a calibrates the odometry process noise q_ds on the beacon-only variants (they do not use the map, so q_ds is
identified independently of gamma) by a bracketed log-space root search on pooled 90 % coverage. Stage 1b then
calibrates the map-matching tempering exponent gamma on the map-matching variants, separately for the exact truth
curvature map and for a map built from a mapping drive's noisy laps. Calibration uses layout A only, with drive seeds
disjoint from evaluation. Stage 2 evaluates every variant on layout A (in-sample track) and on the held-out layout B,
with both map kinds. Stage 3 measures unknown-start convergence from stratified random start positions over the whole
lap; the fixed 250 m start of stage 2 is reported as one stratum.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import math
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from idspike.common import (
    REPORTS_DIR,
    git_head,
    host_info,
    mean_interval,
    quantiles,
    source_manifest,
    utc_now,
    write_json_report,
)
from idspike.localization import (
    CurvatureMap,
    FilterSpec,
    LocalizationRun,
    curvature_map_from_laps,
    exact_curvature_map,
    localize,
)
from idspike.track import (
    A_BRAKE_MAX,
    A_LAT_MAX,
    A_TRACTION_MAX,
    CDA_M2,
    LAYOUTS,
    MASS_KG,
    POWER_W,
    V_TOP,
    DriveSpec,
    Track,
    build_track,
    simulate_drive,
)

REPORT_NAME = "spike_gps_free_localization.json"
CAL_SEED = 1000
EVAL_SEED = 2000
RANDOM_START_SEED = 3000
MAP_SEED = 500
CAL_LAYOUT = "A"
HELDOUT_LAYOUT = "B"
MAP_KINDS = ("exact", "laps")
MAPPING_LAPS = 6  # mapping drive: out-lap segment plus five complete beacon-to-beacon laps
MAPPING_RADIUS_ERROR = 0.01
MISSED_MID_INDEX = 4  # fifth start-line crossing
TARGET_COVERAGE = 0.90
QDS_GRID = (3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2)
# Lower limit: an order of magnitude below the truth drive's local path-length variance rate
# (0.004^2 * 2 * 60 m ~ 1.9e-3 m^2/m); smaller odometry process noise is not physically meaningful for this truth sim.
QDS_LIMITS = (1.0e-4, 1.0)
QDS_CALIBRATION_VARIANTS = ("beacon_only", "beacon_only_missed_mid")
GAMMA_GRID = (0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
GAMMA_LIMITS = (0.005, 20.0)
GAMMA_CALIBRATION_VARIANTS = ("mm_beacon", "mm_beacon_missed_first", "mm_only")
REFINE_ROUNDS = 2
POINTS_PER_ROUND = 3
EXTEND_FACTOR = 3.0
RANDOM_START_DRIVES = 60
RANDOM_START_LAPS = 3
RANDOM_START_CONFIGS = ((CAL_LAYOUT, "exact"), (HELDOUT_LAYOUT, "laps"))
RANDOM_START_VARIANTS = ("mm_beacon_unknown_start", "mm_only_unknown_start")
START_SECTORS = 12
CONVERGENCE_TOL_M = 10.0
CONVERGENCE_HOLD_OUTPUTS = 25  # 5 s at 5 Hz
P_CONVERGED_TIMES_S = (2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0)
KAPPA_CORNER = 1.0e-3  # |kappa| above which a map cell counts as corner (R < 1 km)

VARIANTS: dict[str, dict[str, Any]] = {
    "mm_beacon": {"mm": True, "beacons": "all", "init_uniform": False},
    "mm_beacon_missed_first": {"mm": True, "beacons": "missed_first", "init_uniform": False},
    "mm_beacon_missed_mid": {"mm": True, "beacons": "missed_mid", "init_uniform": False},
    "beacon_only": {"mm": False, "beacons": "all", "init_uniform": False},
    "beacon_only_missed_first": {"mm": False, "beacons": "missed_first", "init_uniform": False},
    "beacon_only_missed_mid": {"mm": False, "beacons": "missed_mid", "init_uniform": False},
    "mm_only": {"mm": True, "beacons": "none", "init_uniform": False},
    "mm_beacon_unknown_start": {"mm": True, "beacons": "all", "init_uniform": True},
    "mm_only_unknown_start": {"mm": True, "beacons": "none", "init_uniform": True},
}


class SerialExecutor(Executor):
    """In-process executor for ``--workers 0`` (debugging and smoke runs)."""

    def map(self, fn: Callable[..., Any], *iterables: Iterable[Any], **_: Any) -> Iterator[Any]:  # type: ignore[override]
        return map(fn, *iterables)


# ----------------------------------------------------------------------------------------------------------------------
# Worker side
# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def cached_track(layout: str) -> Track:
    return build_track(layout)


@functools.cache
def cached_map(layout: str, kind: str) -> CurvatureMap:
    """Exact truth curvature, or the map built from the layout's mapping drive (seed disjoint from all other drives)."""
    track = cached_track(layout)
    if kind == "exact":
        return exact_curvature_map(track)
    seed = MAP_SEED + sorted(LAYOUTS).index(layout)
    drive = simulate_drive(track, DriveSpec(laps=MAPPING_LAPS), np.random.default_rng(seed), MAPPING_RADIUS_ERROR)
    return curvature_map_from_laps(track, drive)


@dataclass(frozen=True)
class DriveJob:
    seed: int
    radius_error: float
    layout: str
    map_kind: str
    start_s: float
    laps: int
    spec: FilterSpec
    variants: tuple[str, ...]
    tag: str = ""


def beacon_mask(kind: str, n: int) -> np.ndarray:
    mask = np.ones(n, dtype=bool)
    if kind == "none":
        mask[:] = False
    elif kind == "missed_first":
        mask[0] = False
    elif kind == "missed_mid":
        mask[min(MISSED_MID_INDEX, n - 1)] = False
    return mask


def missed_window(kind: str, beacon_times: np.ndarray) -> tuple[float, float] | None:
    """Time window from the missed crossing to the next received beacon."""
    idx = {"missed_first": 0, "missed_mid": MISSED_MID_INDEX}.get(kind)
    if idx is None or idx + 1 >= beacon_times.shape[0]:
        return None
    return float(beacon_times[idx]), float(beacon_times[idx + 1])


def run_stats(run: LocalizationRun, sel: np.ndarray | None = None) -> dict[str, float]:
    err = np.abs(run.error if sel is None else run.error[sel])
    cov = run.covered if sel is None else run.covered[sel]
    width = (run.hi - run.lo) if sel is None else (run.hi - run.lo)[sel]
    if err.size == 0:
        return {"n": 0}
    return {
        "n": int(err.size),
        "median_abs_error_m": float(np.median(err)),
        "p95_abs_error_m": float(np.quantile(err, 0.95)),
        "max_abs_error_m": float(np.max(err)),
        "coverage90": float(np.mean(cov)),
        "median_interval_width_m": float(np.median(width)),
    }


def convergence(run: LocalizationRun) -> dict[str, Any]:
    """First time the error stays below CONVERGENCE_TOL_M for CONVERGENCE_HOLD_OUTPUTS outputs, and what follows."""
    ok = np.abs(run.error) < CONVERGENCE_TOL_M
    hold = np.convolve(ok.astype(float), np.ones(CONVERGENCE_HOLD_OUTPUTS), mode="valid") >= CONVERGENCE_HOLD_OUTPUTS
    if not np.any(hold):
        return {"convergence_time_s": float("nan"), "converged": False}
    first = int(np.argmax(hold))
    after = np.arange(run.t.shape[0]) >= first
    return {
        "convergence_time_s": float(run.t[first]),
        "converged": True,
        "after_convergence": run_stats(run, after),
        "relapsed_above_tol_after_convergence": bool(np.any(~ok[after])),
    }


def run_drive_job(job: DriveJob) -> dict[str, Any]:
    """Simulate one truth drive and run the filter variants of ``job`` with one filter spec."""
    track = cached_track(job.layout)
    cmap = cached_map(job.layout, job.map_kind)
    drive_spec = replace(DriveSpec(), laps=job.laps, start_s=job.start_s)
    rng = np.random.default_rng(job.seed)
    drive = simulate_drive(track, drive_spec, rng, job.radius_error)
    out: dict[str, Any] = {
        "seed": job.seed,
        "layout": job.layout,
        "map_kind": job.map_kind,
        "tag": job.tag,
        "start_s": job.start_s,
        "radius_error": job.radius_error,
        "n_beacons": int(drive.beacon_times.shape[0]),
        "duration_s": float(drive.t[-1]),
        "results": {},
    }
    runs: dict[str, LocalizationRun] = {}
    for variant in job.variants:
        cfg = VARIANTS[variant]
        mask = beacon_mask(cfg["beacons"], drive.beacon_times.shape[0])
        run = localize(
            track,
            drive,
            job.spec,
            use_map_matching=cfg["mm"],
            beacon_mask=mask,
            init_uniform=cfg["init_uniform"],
            init_s=drive_spec.start_s,
            seed=job.seed * 31 + 7,
            curvature_map=cmap,
        )
        runs[variant] = run
        res: dict[str, Any] = {"all": run_stats(run)}
        window = missed_window(cfg["beacons"], drive.beacon_times)
        if window is not None:
            sel = (run.t >= window[0]) & (run.t < window[1])
            res["missed_window"] = run_stats(run, sel) | {"window_s": [window[0], window[1]]}
            before = run.t < window[1]
            last_idx = int(np.nonzero(before)[0][-1]) if np.any(before) else -1
            res["missed_window"]["abs_error_before_next_beacon_m"] = (
                float(abs(run.error[last_idx])) if last_idx >= 0 else float("nan")
            )
            res["_window_abs_errors"] = np.abs(run.error[sel])
            res["_window_covered"] = run.covered[sel]
        if cfg["init_uniform"]:
            res |= convergence(run)
        res["by_time_since_beacon"] = {
            label: run_stats(run, (run.time_since_beacon >= lo) & (run.time_since_beacon < hi))
            for label, lo, hi in (("0-30s", 0.0, 30.0), ("30-90s", 30.0, 90.0), (">90s", 90.0, 1e9))
        }
        res["e_final"] = {"mean": float(run.e_mean[-1]), "sd": float(run.e_sd[-1])}
        res["beacon_resets"] = run.beacon_resets
        res["_abs_errors"] = np.abs(run.error).astype(np.float32)
        res["_covered"] = run.covered
        out["results"][variant] = res
    # paired reference: the same time window of the matching all-beacons variant
    for variant in job.variants:
        cfg = VARIANTS[variant]
        window = missed_window(cfg["beacons"], drive.beacon_times)
        reference = "mm_beacon" if cfg["mm"] else "beacon_only"
        if window is None or reference not in runs:
            continue
        ref_run = runs[reference]
        sel = (ref_run.t >= window[0]) & (ref_run.t < window[1])
        res = out["results"][variant]
        res["reference_same_window"] = run_stats(ref_run, sel)
        res["_ref_window_abs_errors"] = np.abs(ref_run.error[sel])
        res["_ref_window_covered"] = ref_run.covered[sel]
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------------------------------------------------
def pooled(
    jobs: list[dict[str, Any]], variant: str, err_field: str = "_abs_errors", cov_field: str = "_covered"
) -> dict[str, Any]:
    """Pooled error and coverage over drives, plus per-drive quantiles and a between-drive interval of coverage."""
    present = [j["results"][variant] for j in jobs if variant in j["results"]]
    errs = [r[err_field] for r in present if err_field in r and r[err_field].size]
    covs = [r[cov_field] for r in present if cov_field in r and r[cov_field].size]
    if not errs:
        return {"n": 0}
    e = np.concatenate(errs)
    c = np.concatenate(covs)
    per_drive_cov = np.array([np.mean(x) for x in covs])
    return {
        "n": int(e.size),
        "n_drives": len(errs),
        "median_abs_error_m": float(np.median(e)),
        "p95_abs_error_m": float(np.quantile(e, 0.95)),
        "max_abs_error_m": float(np.max(e)),
        "coverage90": float(np.mean(c)),
        "per_drive_median_abs_error_m": quantiles(np.array([np.median(x) for x in errs]), (0.05, 0.5, 0.95)),
        "per_drive_coverage90": quantiles(per_drive_cov, (0.05, 0.5, 0.95)),
        "between_drive_coverage90": mean_interval(per_drive_cov),
    }


def strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def calibration_jobs(spec: FilterSpec, map_kind: str, variants: tuple[str, ...], n_drives: int) -> list[DriveJob]:
    base = DriveSpec()
    return [
        DriveJob(
            seed=CAL_SEED + i,
            radius_error=0.01 if i % 2 == 0 else -0.01,
            layout=CAL_LAYOUT,
            map_kind=map_kind,
            start_s=base.start_s,
            laps=base.laps,
            spec=spec,
            variants=variants,
            tag="calibration",
        )
        for i in range(n_drives)
    ]


def make_coverage_evaluator(
    pool: Executor,
    *,
    base: FilterSpec,
    param: str,
    map_kind: str,
    variants: tuple[str, ...],
    n_drives: int,
) -> Callable[[list[float]], dict[float, dict[str, Any]]]:
    """Evaluate pooled calibration coverage for several values of one FilterSpec field in one parallel batch."""

    def evaluate(values: list[float]) -> dict[float, dict[str, Any]]:
        jobs: list[DriveJob] = []
        for v in values:
            jobs.extend(calibration_jobs(replace(base, **{param: v}), map_kind, variants, n_drives))
        results = list(pool.map(run_drive_job, jobs))
        out: dict[float, dict[str, Any]] = {}
        for k, v in enumerate(values):
            group = results[k * n_drives : (k + 1) * n_drives]
            per_variant = {}
            for variant in variants:
                stats = pooled(group, variant)
                per_variant[variant] = {
                    key: stats[key]
                    for key in ("median_abs_error_m", "p95_abs_error_m", "coverage90", "per_drive_coverage90")
                }
            mean_cov = float(np.mean([per_variant[x]["coverage90"] for x in variants]))
            out[v] = {
                param: v,
                "variants": per_variant,
                "mean_coverage90": mean_cov,
                "coverage_gap": mean_cov - TARGET_COVERAGE,
            }
        return out

    return evaluate


def bracketed_root_search(
    evaluate: Callable[[list[float]], dict[float, dict[str, Any]]],
    grid: tuple[float, ...],
    *,
    increasing: bool,
    limits: tuple[float, float],
) -> dict[str, Any]:
    """Bracket the root of the coverage gap on a log grid, extend the grid if needed, then refine in log space.

    ``increasing`` is the expected direction of coverage with the parameter (q_ds up widens intervals; gamma up
    narrows them). The chosen value is the evaluated point with the smallest absolute coverage gap.
    """
    evals = evaluate(list(grid))
    extensions = 0

    def bracket() -> tuple[float, float] | None:
        xs = sorted(evals)
        for a, b in itertools.pairwise(xs):
            if (evals[a]["coverage_gap"] < 0.0) != (evals[b]["coverage_gap"] < 0.0):
                return a, b
        return None

    while bracket() is None:
        xs = sorted(evals)
        gaps_above = all(evals[x]["coverage_gap"] >= 0.0 for x in xs)
        go_down = gaps_above == increasing
        new = xs[0] / EXTEND_FACTOR if go_down else xs[-1] * EXTEND_FACTOR
        if not limits[0] <= new <= limits[1]:
            break
        evals |= evaluate([new])
        extensions += 1
    rounds: list[list[float]] = []
    br = bracket()
    for _ in range(REFINE_ROUNDS):
        if br is None:
            break
        lo, hi = math.log(br[0]), math.log(br[1])
        points = [math.exp(lo + (hi - lo) * (k + 1) / (POINTS_PER_ROUND + 1)) for k in range(POINTS_PER_ROUND)]
        evals |= evaluate(points)
        rounds.append(points)
        br = bracket()
    xs = sorted(evals)
    gaps = [evals[x]["coverage_gap"] for x in xs]
    chosen = min(xs, key=lambda x: abs(evals[x]["coverage_gap"]))
    diffs = np.diff(gaps)
    return {
        "evaluations": [evals[x] for x in xs],
        "grid": list(grid),
        "grid_extensions": extensions,
        "refinement_rounds": rounds,
        "bracketed": br is not None,
        "final_bracket": list(br) if br is not None else None,
        "chosen": chosen,
        "chosen_coverage_gap": evals[chosen]["coverage_gap"],
        "gap_monotone_in_parameter": bool(np.all(diffs >= 0.0) if increasing else np.all(diffs <= 0.0)),
        "direction": "coverage increases with the parameter" if increasing else "coverage decreases with the parameter",
    }


def per_variant_brackets(search: dict[str, Any], variants: tuple[str, ...], param: str) -> dict[str, Any]:
    """Per-variant bracket of the 0.90 coverage crossing from the evaluated points (joint calibration check)."""
    out: dict[str, Any] = {}
    rows = search["evaluations"]
    for variant in variants:
        below = [r[param] for r in rows if r["variants"][variant]["coverage90"] < TARGET_COVERAGE]
        above = [r[param] for r in rows if r["variants"][variant]["coverage90"] >= TARGET_COVERAGE]
        chosen_row = next(r for r in rows if r[param] == search["chosen"])
        out[variant] = {
            "values_below_target": sorted(below),
            "values_at_or_above_target": sorted(above),
            "coverage90_at_chosen": chosen_row["variants"][variant]["coverage90"],
        }
    return out


def distance_to_next_corner(track: Track, s0: float) -> float:
    ds = float(track.s[1] - track.s[0])
    corner = np.abs(track.kappa) > KAPPA_CORNER
    idx0 = math.floor(s0 / ds) % track.s.shape[0]
    order = np.roll(np.arange(track.s.shape[0]), -idx0)
    hits = np.nonzero(corner[order])[0]
    return float(hits[0] * ds) if hits.size else float("nan")


def convergence_distribution(times: np.ndarray) -> dict[str, Any]:
    finite = times[np.isfinite(times)]
    return {
        "n": int(times.size),
        "not_converged": int(np.sum(~np.isfinite(times))),
        "quantiles_s": quantiles(finite, (0.05, 0.25, 0.5, 0.75, 0.95))
        | {"max": float(finite.max()) if finite.size else float("nan")},
        "p_converged_by_t": {f"{t:g}s": float(np.mean(np.isfinite(times) & (times <= t))) for t in P_CONVERGED_TIMES_S},
    }


def random_start_summary(jobs: list[dict[str, Any]], track: Track, variant: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for j in jobs:
        res = j["results"][variant]
        s0 = float(j["start_s"]) % track.length
        after = res.get("after_convergence", {})
        rows.append(
            {
                "seed": j["seed"],
                "start_s_m": s0,
                "sector": int(s0 / track.length * START_SECTORS),
                "start_in_corner": bool(abs(track.lookup(track.kappa, s0)) > KAPPA_CORNER),
                "distance_to_next_corner_m": distance_to_next_corner(track, s0),
                "convergence_time_s": res["convergence_time_s"],
                "relapsed_above_tol_after_convergence": res.get("relapsed_above_tol_after_convergence"),
                "coverage90_after_convergence": after.get("coverage90"),
                "median_abs_error_after_convergence_m": after.get("median_abs_error_m"),
            }
        )
    times = np.array([r["convergence_time_s"] for r in rows], dtype=np.float64)
    by_sector: dict[str, Any] = {}
    for k in range(START_SECTORS):
        sel = np.array([r["sector"] == k for r in rows])
        sub = times[sel]
        fin = sub[np.isfinite(sub)]
        by_sector[str(k)] = {
            "s_range_m": [k * track.length / START_SECTORS, (k + 1) * track.length / START_SECTORS],
            "n": int(sub.size),
            "not_converged": int(np.sum(~np.isfinite(sub))),
            "median_s": float(np.median(fin)) if fin.size else float("nan"),
            "max_s": float(np.max(fin)) if fin.size else float("nan"),
        }

    def sector_key(item: tuple[str, dict[str, Any]]) -> tuple[int, float]:
        v = item[1]
        return (v["not_converged"], v["median_s"] if math.isfinite(v["median_s"]) else math.inf)

    worst_median = max(by_sector.items(), key=sector_key)
    worst_max = max(by_sector.items(), key=lambda kv: (kv[1]["not_converged"], kv[1]["max_s"]))
    in_corner = np.array([r["start_in_corner"] for r in rows])
    dist = np.array([r["distance_to_next_corner_m"] for r in rows], dtype=np.float64)
    fin = np.isfinite(times) & np.isfinite(dist)
    rho = spearmanr(dist[fin], times[fin]).statistic if np.sum(fin) > 2 else float("nan")
    relapses = sum(1 for r in rows if r["relapsed_above_tol_after_convergence"])
    return {
        "distribution": convergence_distribution(times),
        "by_start_location": {
            "in_corner": convergence_distribution(times[in_corner]),
            "on_straight": convergence_distribution(times[~in_corner]),
        },
        "by_sector": by_sector,
        "worst_sector_by_median": {"sector": worst_median[0], **worst_median[1]},
        "worst_sector_by_max": {"sector": worst_max[0], **worst_max[1]},
        "spearman_distance_to_next_corner_vs_time": float(rho),
        "runs_relapsing_above_tol_after_convergence": relapses,
        "slowest_starts": sorted(
            rows, key=lambda r: -r["convergence_time_s"] if math.isfinite(r["convergence_time_s"]) else -math.inf
        )[:5],
        "starts": rows,
    }


def track_summary(track: Track, cmap: CurvatureMap | None) -> dict[str, Any]:
    ay = track.v_ref**2 * track.kappa
    return {
        "layout": track.layout,
        "length_m": track.length,
        "corners": track.corners,
        "closure_error_m": track.closure_error_m,
        "heading_closure_rad": track.heading_closure_rad,
        "straight_lengths_m": track.straight_lengths.tolist(),
        "min_radius_m": track.min_radius_m,
        "self_intersections": track.self_intersections,
        "elevation_range_m": float(np.ptp(track.z)),
        "max_abs_grade": float(np.max(np.abs(track.grade))),
        "crossfall_sd": float(np.std(track.crossfall)),
        "corner_fraction_of_lap": float(np.mean(np.abs(track.kappa) > KAPPA_CORNER)),
        "qss_lap_time_s": float(np.sum(1.0 / track.v_ref) * (track.s[1] - track.s[0])),
        "qss_speed_kmh": {"min": float(track.v_ref.min() * 3.6), "max": float(track.v_ref.max() * 3.6)},
        "qss_max_abs_ay_g": float(np.max(np.abs(ay)) / 9.80665),
        "laps_map": None
        if cmap is None
        else {"source": cmap.source, "laps_used": cmap.laps_used, "diagnostics": cmap.diagnostics},
    }


def summarize_config(jobs: list[dict[str, Any]], variants: tuple[str, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for variant in variants:
        entry: dict[str, Any] = {
            "all": pooled(jobs, variant),
            "beacon_resets_total": int(sum(j["results"][variant]["beacon_resets"] for j in jobs)),
        }
        if "_window_abs_errors" in jobs[0]["results"][variant]:
            entry["missed_window"] = pooled(jobs, variant, "_window_abs_errors", "_window_covered")
            entry["abs_error_before_next_beacon_m"] = quantiles(
                np.array([j["results"][variant]["missed_window"]["abs_error_before_next_beacon_m"] for j in jobs]),
                (0.5, 0.95, 1.0),
            )
        if "reference_same_window" in jobs[0]["results"][variant]:
            entry["all_beacons_same_window"] = pooled(jobs, variant, "_ref_window_abs_errors", "_ref_window_covered")
        if VARIANTS[variant]["init_uniform"]:
            times = np.array([j["results"][variant]["convergence_time_s"] for j in jobs], dtype=np.float64)
            entry["fixed_start_stratum_convergence"] = convergence_distribution(times) | {
                "per_drive_convergence_time_s": times.tolist(),
                "start_s_m": sorted({float(j["start_s"]) for j in jobs}),
            }
        summary[variant] = entry
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drives", type=int, default=20)
    parser.add_argument("--calibration-drives", type=int, default=6)
    parser.add_argument("--random-start-drives", type=int, default=RANDOM_START_DRIVES)
    parser.add_argument("--workers", type=int, default=8, help="worker processes (0 runs in-process)")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / REPORT_NAME)
    args = parser.parse_args()
    started = utc_now()
    t0 = time.perf_counter()
    base = FilterSpec()
    drive_spec = DriveSpec()
    tracks = {layout: cached_track(layout) for layout in (CAL_LAYOUT, HELDOUT_LAYOUT)}
    maps = {layout: cached_map(layout, "laps") for layout in tracks}
    timings: dict[str, float] = {}

    executor: Executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 0 else SerialExecutor()
    with executor as pool:
        # Stage 1a: q_ds on the map-free beacon-only variants
        qds_search = bracketed_root_search(
            make_coverage_evaluator(
                pool,
                base=base,
                param="q_ds",
                map_kind="exact",
                variants=QDS_CALIBRATION_VARIANTS,
                n_drives=args.calibration_drives,
            ),
            QDS_GRID,
            increasing=True,
            limits=QDS_LIMITS,
        )
        qds_search["per_variant"] = per_variant_brackets(qds_search, QDS_CALIBRATION_VARIANTS, "q_ds")
        q_spec = replace(base, q_ds=qds_search["chosen"])
        timings["stage_1a_s"] = time.perf_counter() - t0
        print(f"stage 1a: q_ds = {q_spec.q_ds:.3g} ({timings['stage_1a_s']:.0f} s)", flush=True)
        # Stage 1b: gamma per map kind on the map-matching variants, conditional on q_ds
        gamma_search: dict[str, Any] = {}
        chosen: dict[str, FilterSpec] = {}
        for kind in MAP_KINDS:
            search = bracketed_root_search(
                make_coverage_evaluator(
                    pool,
                    base=q_spec,
                    param="gamma",
                    map_kind=kind,
                    variants=GAMMA_CALIBRATION_VARIANTS,
                    n_drives=args.calibration_drives,
                ),
                GAMMA_GRID,
                increasing=False,
                limits=GAMMA_LIMITS,
            )
            search["per_variant"] = per_variant_brackets(search, GAMMA_CALIBRATION_VARIANTS, "gamma")
            gamma_search[kind] = search
            chosen[kind] = replace(q_spec, gamma=search["chosen"])
            print(f"stage 1b ({kind} map): gamma = {chosen[kind].gamma:.3g}", flush=True)
        timings["stage_1_s"] = time.perf_counter() - t0

        # Stage 2: evaluation on the calibration layout and the held-out layout, both map kinds
        eval_configs = [(layout, kind) for layout in (CAL_LAYOUT, HELDOUT_LAYOUT) for kind in MAP_KINDS]
        eval_jobs: list[DriveJob] = []
        for layout, kind in eval_configs:
            variants = tuple(v for v in VARIANTS if kind == "exact" or VARIANTS[v]["mm"])
            eval_jobs.extend(
                DriveJob(
                    seed=EVAL_SEED + i,
                    radius_error=0.01 if i % 2 == 0 else -0.01,
                    layout=layout,
                    map_kind=kind,
                    start_s=drive_spec.start_s,
                    laps=drive_spec.laps,
                    spec=chosen[kind],
                    variants=variants,
                    tag="evaluation",
                )
                for i in range(args.drives)
            )
        eval_results = list(pool.map(run_drive_job, eval_jobs))
        timings["stage_2_s"] = time.perf_counter() - t0 - timings["stage_1_s"]
        print(f"stage 2 done ({timings['stage_2_s']:.0f} s)", flush=True)

        # Stage 3: unknown-start convergence from stratified random start positions
        rs_jobs: list[DriveJob] = []
        for layout, kind in RANDOM_START_CONFIGS:
            length = tracks[layout].length
            for i in range(args.random_start_drives):
                u = float(np.random.default_rng([RANDOM_START_SEED, i]).random())
                rs_jobs.append(
                    DriveJob(
                        seed=RANDOM_START_SEED + i,
                        radius_error=0.01 if i % 2 == 0 else -0.01,
                        layout=layout,
                        map_kind=kind,
                        start_s=(i + u) / args.random_start_drives * length,
                        laps=RANDOM_START_LAPS,
                        spec=chosen[kind],
                        variants=RANDOM_START_VARIANTS,
                        tag="random_start",
                    )
                )
        rs_results = list(pool.map(run_drive_job, rs_jobs))
        timings["stage_3_s"] = time.perf_counter() - t0 - timings["stage_1_s"] - timings["stage_2_s"]
        print(f"stage 3 done ({timings['stage_3_s']:.0f} s)", flush=True)

    evaluation: dict[str, Any] = {}
    for layout, kind in eval_configs:
        jobs = [j for j in eval_results if j["layout"] == layout and j["map_kind"] == kind]
        variants = tuple(v for v in VARIANTS if kind == "exact" or VARIANTS[v]["mm"])
        evaluation[f"{layout}|{kind}"] = {
            "layout": layout,
            "role": "calibration layout (in-sample track)" if layout == CAL_LAYOUT else "held-out layout",
            "map": kind,
            "filter": asdict(chosen[kind]),
            "variants_not_run": [v for v in VARIANTS if v not in variants],
            "variants_not_run_reason": "beacon-only variants do not use the map; see the exact-map entry",
            "summary": summarize_config(jobs, variants),
        }
    random_start: dict[str, Any] = {}
    for layout, kind in RANDOM_START_CONFIGS:
        jobs = [j for j in rs_results if j["layout"] == layout and j["map_kind"] == kind]
        random_start[f"{layout}|{kind}"] = {
            "layout": layout,
            "map": kind,
            "filter": asdict(chosen[kind]),
            "laps_per_drive": RANDOM_START_LAPS,
            "start_design": (
                f"stratified uniform: start_s = (i + u_i) L / {args.random_start_drives}, u_i ~ U(0, 1), "
                f"i = 0..{args.random_start_drives - 1}"
            ),
            "variants": {
                variant: random_start_summary(jobs, tracks[layout], variant) for variant in RANDOM_START_VARIANTS
            },
        }
    runtime = time.perf_counter() - t0
    report = {
        "report": "spike_gps_free_localization",
        "schema_version": 2,
        "supersedes": (
            "schema 1 report (git HEAD 813fc1b7): q_ds calibrated at the edge of an unbracketed grid, calibration and "
            "evaluation on one track with the exact curvature map, a single fixed unknown-start position, "
            "design.filter showing the pre-calibration gamma (review findings 44, 46, 47)"
        ),
        "milestone": "M1",
        "lane": "identifiability",
        "status": "complete",
        "evidence": "synthetic circuits and truth drives only; no real or team data; not a gate run",
        "started_utc": started,
        "finished_utc": utc_now(),
        "runtime_s": runtime,
        "stage_timings_s": timings,
        "runtime_note": "wall time; machine shared with other agents",
        "workers": args.workers,
        "git_head": git_head(),
        "source_manifest": source_manifest(Path(__file__)),
        "host": host_info(),
        "gate_context": {
            "G2": (
                "GPS-free localization on truth sim (odometry + beacon + map-matching): sigma_s calibrated "
                "(coverage 0.85-0.95), median error <= 5 m (docs/validation_gates.md); this spike is indicative only"
            ),
            "G9_ood": "odometry radius error +/-1 %, missed beacon, map-matching ambiguity on symmetric circuits",
            "quote_for_g2": (
                "held-out layout B with the map built from noisy laps (evaluation 'B|laps'); the exact-map and "
                "calibration-layout entries are optimistic references"
            ),
        },
        "design": {
            "tracks": {layout: track_summary(tracks[layout], maps[layout]) for layout in tracks},
            "track_roles": {CAL_LAYOUT: "calibration and in-sample evaluation", HELDOUT_LAYOUT: "held-out evaluation"},
            "qss_model": {
                "a_lat_max_mps2": A_LAT_MAX,
                "a_brake_max_mps2": A_BRAKE_MAX,
                "a_traction_max_mps2": A_TRACTION_MAX,
                "v_top_mps": V_TOP,
                "power_w": POWER_W,
                "mass_kg": MASS_KG,
                "cda_m2": CDA_M2,
                "kb": ["vehicle-06", "vehicle-04"],
            },
            "maps": {
                "exact": "truth reference curvature of the evaluated layout (optimistic)",
                "laps": (
                    f"built per layout from a separate mapping drive ({MAPPING_LAPS} laps setting, radius error "
                    f"{MAPPING_RADIUS_ERROR:+.0%}, seed {MAP_SEED} + layout index): beacon-to-beacon odometry rescaled "
                    "to the known lap length, a_y / v_ws^2 averaged over complete laps, periodic Gaussian smoothing"
                ),
            },
            "drive": asdict(drive_spec)
            | {
                "notes": [
                    "Truth integrates reference arc length with lap-to-lap speed (1.5 %), racing-line curvature (6 %), "
                    "lateral line (0.3 m/s^2) and path-length (0.4 % local, 0.15 % per lap) variation.",
                    "Wheel speed: rolling-radius error exactly +1 % or -1 % (alternating drives), tyre growth, braking "
                    "slip, white noise and 0.02 m/s quantization at 100 Hz.",
                    "a_y at 100 Hz: v^2 kappa_path + line term + g crossfall (fixed per track, sd 0.02, track-14) "
                    "+ OU bias + white noise.",
                    "Calibration and evaluation drives start 250 m after the start line (known to 5 m) and complete "
                    "nine start-line crossings; random-start drives run three laps from stratified start positions.",
                ]
            },
            "filter": {
                "base_spec": asdict(base),
                "evaluated_specs": {kind: asdict(spec) for kind, spec in chosen.items()},
                "method": "bootstrap particle filter on (s, e) with systematic resampling at ESS < N/2 and roughening",
                "estimate": "circular weighted mean of s; 90 % interval from weighted 5-95 % offset quantiles",
                "map_matching": "5 Hz window mean of a_y vs v_ws^2 kappa_ref(s) along each particle's travelled window",
            },
            "variants": VARIANTS,
            "missed_mid_crossing_index": MISSED_MID_INDEX,
            "calibration": {
                "layout": CAL_LAYOUT,
                "target_coverage90": TARGET_COVERAGE,
                "stage_1a": {
                    "parameter": "q_ds",
                    "grid": QDS_GRID,
                    "limits": QDS_LIMITS,
                    "lower_limit_rationale": (
                        "an order of magnitude below the truth drive's local path-length variance rate "
                        "(0.004^2 * 2 * 60 m ~ 1.9e-3 m^2/m)"
                    ),
                    "variants": QDS_CALIBRATION_VARIANTS,
                    "note": "beacon-only variants do not use map matching: q_ds is identified independently of gamma",
                },
                "stage_1b": {
                    "parameter": "gamma",
                    "grid": GAMMA_GRID,
                    "limits": GAMMA_LIMITS,
                    "variants": GAMMA_CALIBRATION_VARIANTS,
                    "per_map_kind": list(MAP_KINDS),
                },
                "search": (
                    f"objective: mean over the stage's variants of pooled coverage90 minus {TARGET_COVERAGE}; grid "
                    f"extended by factor {EXTEND_FACTOR} until the sign changes, then {REFINE_ROUNDS} rounds of "
                    f"{POINTS_PER_ROUND} log-spaced interior points; chosen = evaluated point with the smallest gap"
                ),
                "calibration_drives": args.calibration_drives,
                "calibration_seed_base": CAL_SEED,
                "evaluation_seed_base": EVAL_SEED,
                "random_start_seed_base": RANDOM_START_SEED,
            },
            "convergence_rule": (
                f"first output time from which |error| < {CONVERGENCE_TOL_M} m holds for {CONVERGENCE_HOLD_OUTPUTS} "
                "consecutive 5 Hz outputs (5 s)"
            ),
        },
        "calibration": {
            "stage_1a_q_ds": qds_search,
            "stage_1b_gamma": gamma_search,
            "chosen_q_ds": q_spec.q_ds,
            "chosen_gamma": {kind: spec.gamma for kind, spec in chosen.items()},
        },
        "evaluation": evaluation,
        "random_start": random_start,
        "drives": strip_private([j for j in eval_results if j["map_kind"] == "laps" and j["layout"] == HELDOUT_LAYOUT]),
    }
    path = write_json_report(report, args.out)
    print(f"wrote {path} after {runtime:.0f} s", flush=True)


if __name__ == "__main__":
    main()
