"""Sub-task 1: native NVIDIA Warp D2Q9 BGK lid-driven cavity at Re = 100 on cuda:0.

Everything runs under the exclusive GPU lock with NVML sampled every second, including host CPU load (``CLAUDE.md``
"GPU and benchmarks"). Parts, in order:

1. grid study in float64: three top-corner treatments (``lbm_warp.CORNER_TREATMENTS``) on n = 65, 129, 257, 513 with a
   fixed lid speed (acoustic scaling: tau grows with n, Mach fixed) and on n = 65, 129, 257 with fixed tau (diffusive
   scaling: u_lid proportional to 1/n). Every run is iterated until the velocity residual and the estimated remaining
   change of the field are both small (``CavityCase.iterative_tolerance``). Observed orders come from successive grid
   triplets; extrapolation uses the observed order, never an assumed one. The solution is compared with KB ``cfd-11``
   at its tabulated position y = 0.4531;
2. production precision: float32 with shifted populations for each corner treatment on n = 129 and 257, with the M1
   residual criterion, compared with the float64 grid-study value on the same grid;
3. mass drift: true per-step drift of a float64 closed-box run, interval-mean drift rates of float32 and float64 runs
   (named as such), and unshifted float32 storage;
4. throughput: each size repeated (default 3) with and without CUDA graph replay; every timed window is assessed for
   clock-event reasons, temperature and foreign GPU utilization in the idle samples just before it; medians and spreads
   are reported for all repeats and for clean repeats, in MLUPS and in million population updates per second;
5. optional extra-fine float64 grid (``--extra-fine-sizes``) for selected corner treatments when the GPU budget allows.

Separate runs are separated by an idle pause (``--inter-run-idle-s``). A single run that keeps a watched clock-event
reason for more than 60 s still triggers the 10 min cool-down of the thermal policy, which is honoured and recorded.

Outputs: profiles, check histories, fields and the NVML sample log under ``ADTFS_DATA_ROOT/cfd/smoke/warp`` (each with
a provenance sidecar) and the ``warp_d2q9_cavity`` section of ``validation/reports/spike_cfd_toolchain.json``.

Usage: ``uv run python spikes/cfd_smoke/scripts/run_warp_cavity.py [--help]``
"""

from __future__ import annotations

import argparse
import csv
import itertools
import statistics
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import psutil
import warp as wp
from cfd_smoke.artifacts import smoke_root, write_generated_sidecar
from cfd_smoke.ghia import (
    G5_U_MIN_REL_TOL,
    GHIA_RE100_U_MIN,
    CentrelineProfile,
    compare_with_ghia_re100,
    horizontal_centreline,
    norm_order,
    observed_order,
    profile_difference,
    profile_minimum,
    vertical_centreline,
)
from cfd_smoke.gpu_guard import (
    GpuLock,
    NvmlMonitor,
    PynvmlReader,
    ThrottleTracker,
    assess_window,
    psutil_cpu_sampler,
    samples_between,
)
from cfd_smoke.lbm_warp import (
    CORNER_TREATMENTS,
    CavityCase,
    CavityRun,
    Q,
    per_step_mass_drift,
    run_cavity,
)
from cfd_smoke.report import check, update_section, utc_now

from adtfs.core.config import get_settings

SCRIPT = "spikes/cfd_smoke/scripts/run_warp_cavity.py"
CORNERS: tuple[str, ...] = tuple(CORNER_TREATMENTS)
D3Q19_POPULATIONS = 19


class ThermalAbortError(RuntimeError):
    """Raised when throttling persists after the allowed number of cool-downs."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[65, 129, 257, 513])
    parser.add_argument("--grid-corners", nargs="+", default=list(CORNERS), choices=CORNERS)
    parser.add_argument("--diffusive-sizes", type=int, nargs="*", default=[65, 129, 257])
    parser.add_argument("--diffusive-corners", nargs="*", default=list(CORNERS), choices=CORNERS)
    parser.add_argument("--extra-fine-sizes", type=int, nargs="*", default=[])
    parser.add_argument("--extra-fine-corners", nargs="*", default=["stationary_link", "lid"], choices=CORNERS)
    parser.add_argument("--production-sizes", type=int, nargs="*", default=[129, 257])
    parser.add_argument("--production-corners", nargs="*", default=list(CORNERS), choices=CORNERS)
    parser.add_argument("--selected-corner", default="stationary_link", choices=CORNERS)
    parser.add_argument("--u-lid", type=float, default=0.05)
    parser.add_argument("--tolerance", type=float, default=2e-9)
    parser.add_argument("--iterative-tolerance", type=float, default=1e-8)
    parser.add_argument("--check-interval", type=int, default=2000)
    parser.add_argument("--grid-max-steps", type=int, default=4_000_000)
    parser.add_argument("--production-max-steps", type=int, default=2_000_000)
    parser.add_argument("--throughput-sizes", type=int, nargs="*", default=[129, 257, 513, 1025, 2049])
    parser.add_argument("--no-graph-sizes", type=int, nargs="*", default=[129, 257])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--graph-cell-updates", type=float, default=2e10)
    parser.add_argument("--no-graph-cell-updates", type=float, default=5e9)
    parser.add_argument("--idle-window-s", type=float, default=3.0)
    parser.add_argument("--sample-s", type=float, default=1.0)
    parser.add_argument("--per-step-drift-steps", type=int, default=2000)
    parser.add_argument("--float64-interval-steps", type=int, default=20_000)
    parser.add_argument("--plain-float32-steps", type=int, default=200_000)
    parser.add_argument("--gpu-budget-s", type=float, default=3600.0)
    parser.add_argument("--extra-fine-start-before-s", type=float, default=1500.0)
    parser.add_argument("--cooldown-s", type=float, default=600.0)
    parser.add_argument("--max-cooldowns", type=int, default=12)
    parser.add_argument("--inter-run-idle-s", type=float, default=3.0)
    parser.add_argument("--lock-timeout-s", type=float, default=3600.0)
    return parser.parse_args()


def make_cooldown(monitor: NvmlMonitor, seconds: float, max_cooldowns: int) -> Callable[[], dict[str, Any] | None]:
    done = 0

    def maybe_cooldown() -> dict[str, Any] | None:
        nonlocal done
        trigger = monitor.take_pending_trigger()
        if trigger is None:
            return None
        if done >= max_cooldowns:
            raise ThermalAbortError(f"throttling persisted after {done} cool-downs: {trigger.as_dict()}")
        done += 1
        print(f"[nvml] cool-down {done}: {trigger.as_dict()}", flush=True)
        return monitor.cooldown(trigger, seconds=seconds)

    return maybe_cooldown


def other_gpu_processes() -> list[str]:
    """Names of other processes that hold a context on GPU 0 (process names only)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        pids = {p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)}
        pids |= {p.pid for p in pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle)}
    except Exception as exc:
        return [f"unavailable: {exc!r}"]
    names: set[str] = set()
    for pid in pids:
        try:
            names.add(psutil.Process(pid).name())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            names.add("unknown")
    return sorted(names)


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def run_tag(case: CavityCase, scaling: str) -> str:
    kind = "shifted" if case.shifted else "plain"
    return f"{scaling}_{case.corner}_n{case.n}_{case.precision}_{kind}"


def save_run_outputs(run: CavityRun, scaling: str, out_dir: Path, *, save_fields: bool) -> list[str]:
    case = run.case
    tag = run_tag(case, scaling)
    vertical = vertical_centreline(run.ux, case.u_lid)
    horizontal = horizontal_centreline(run.uy, case.u_lid)
    paths: list[Path] = []
    profile_path = out_dir / f"centreline_u_{tag}.csv"
    write_csv(
        profile_path,
        ["y_over_L", "u_over_u_lid"],
        [[float(a), float(b)] for a, b in zip(vertical.y, vertical.u, strict=True)],
    )
    paths.append(profile_path)
    horizontal_path = out_dir / f"centreline_v_{tag}.csv"
    write_csv(
        horizontal_path,
        ["x_over_L", "v_over_u_lid"],
        [[float(a), float(b)] for a, b in zip(horizontal.y, horizontal.u, strict=True)],
    )
    paths.append(horizontal_path)
    checks_path = out_dir / f"checks_{tag}.csv"
    write_csv(
        checks_path,
        ["step", "residual", "decay_ratio", "iterative_error", "u_min_nodes", "mass_rel_drift", "elapsed_s"],
        [
            [c.step, c.residual, c.decay_ratio, c.iterative_error, c.u_min_nodes, c.mass_rel_drift, c.elapsed_s]
            for c in run.checks
        ],
    )
    paths.append(checks_path)
    if save_fields:
        fields_path = out_dir / f"fields_{tag}.npz"
        np.savez_compressed(fields_path, rho=run.rho, ux=run.ux, uy=run.uy)
        paths.append(fields_path)
    notes = (
        f"Warp D2Q9 BGK cavity Re={case.reynolds} n={case.n} u_lid={case.u_lid} corner={case.corner} "
        f"precision={case.precision} scaling={scaling} steps={run.steps}"
    )
    for path in paths:
        write_generated_sidecar(path, script=SCRIPT, notes=notes)
    return [str(p) for p in paths]


def drift_rates(run: CavityRun) -> dict[str, Any]:
    """Mass drift of a run from its checks; the rate is an interval mean, not a single-step value."""
    steps = np.array([c.step for c in run.checks], dtype=np.float64)
    drift = np.array([c.mass_rel_drift for c in run.checks], dtype=np.float64)
    slope = float(np.polyfit(steps, drift, 1)[0]) if steps.size >= 2 else float("nan")
    interval_changes = np.abs(np.diff(np.concatenate(([0.0], drift))))
    intervals = np.diff(np.concatenate(([0.0], steps)))
    return {
        "final_rel_drift": run.mass_rel_drift,
        "max_abs_rel_drift": run.mass_max_abs_rel_drift,
        "final_rel_drift_per_1e4_steps": run.mass_rel_drift / run.steps * 1e4 if run.steps else float("nan"),
        "fitted_rel_drift_per_1e4_steps": slope * 1e4,
        "interval_steps": run.case.check_interval,
        "max_interval_mean_abs_rel_drift_rate_per_step": float(np.max(interval_changes / intervals))
        if steps.size
        else 0.0,
        "definition": "max over check intervals of |change of relative drift over the interval| / interval_steps; "
        "single-step excursions inside an interval are averaged out, so this is not a per-step maximum",
    }


def spline_maximum(profile: CentrelineProfile) -> tuple[float, float]:
    position, value = profile_minimum(CentrelineProfile(y=profile.y, u=-profile.u, n=profile.n))
    return position, -value


def grid_run(  # noqa: PLR0917 (one call site per part; positional order mirrors the study plan)
    n: int,
    corner: str,
    u_lid: float,
    scaling: str,
    args: argparse.Namespace,
    maybe_cooldown: Callable[[], dict[str, Any] | None],
    out_dir: Path,
    *,
    precision: str = "float64",
) -> tuple[dict[str, Any], CentrelineProfile, CentrelineProfile]:
    iterative = args.iterative_tolerance if precision == "float64" else None
    case = CavityCase(
        n=n,
        u_lid=u_lid,
        precision="float64" if precision == "float64" else "float32",
        corner=corner,  # type: ignore[arg-type]
        tolerance=args.tolerance,
        iterative_tolerance=iterative,
        check_interval=args.check_interval,
        max_steps=args.grid_max_steps if precision == "float64" else args.production_max_steps,
    )
    time.sleep(args.inter_run_idle_s)
    print(f"[{scaling}] {corner} n={n} {precision} tau={case.tau:.4f} Ma={case.mach:.4f}", flush=True)

    def progress(record: Any) -> None:
        if record.step % 100_000 == 0:
            print(
                f"  step {record.step} residual {record.residual:.2e} iterative error {record.iterative_error:.2e}",
                flush=True,
            )

    run = run_cavity(case, on_check=progress, maybe_cooldown=maybe_cooldown)
    vertical = vertical_centreline(run.ux, case.u_lid)
    horizontal = horizontal_centreline(run.uy, case.u_lid)
    ghia = compare_with_ghia_re100(vertical)
    x_vmax, v_max = spline_maximum(horizontal)
    x_vmin, v_min = profile_minimum(horizontal)
    last = run.checks[-1]
    result = {
        "case": case.as_dict(),
        "scaling": scaling,
        "steps": run.steps,
        "converged": run.converged,
        "stop_reason": run.stop_reason,
        "final_residual": last.residual,
        "final_decay_ratio": last.decay_ratio,
        "final_iterative_error_estimate": last.iterative_error,
        "ghia_re100": ghia,
        "horizontal_centreline": {"v_max": v_max, "x_at_v_max": x_vmax, "v_min": v_min, "x_at_v_min": x_vmin},
        "mass": drift_rates(run),
        "timing": {
            "compile_s": run.compile_s,
            "capture_s": run.capture_s,
            "stepping_s": run.stepping_s,
            "host_check_s": run.host_check_s,
            "total_s": run.total_s,
            "cooldown_s": sum(float(c.get("seconds", 0.0)) for c in run.cooldowns),
            "active_s": run.total_s - sum(float(c.get("seconds", 0.0)) for c in run.cooldowns),
            "mlups_stepping": run.mlups_stepping,
        },
        "cooldowns": run.cooldowns,
        "artifacts": save_run_outputs(run, scaling, out_dir, save_fields=n <= 513),
    }
    print(
        f"[{scaling}] {corner} n={n} {precision} steps={run.steps} converged={run.converged} "
        f"u(0.4531)={ghia['u_at_tabulated_y']:.6f} ({100 * ghia['rel_error_at_tabulated_y']:+.3f} %) "
        f"iter_err={last.iterative_error:.2e} {run.total_s:.1f}s",
        flush=True,
    )
    return result, vertical, horizontal


def series_analysis(
    runs: list[dict[str, Any]], profiles: dict[int, tuple[CentrelineProfile, CentrelineProfile]]
) -> dict[str, Any]:
    """Observed orders over successive grid triplets and a best estimate at the tabulated Ghia position."""
    ordered = sorted(runs, key=lambda r: r["case"]["n"])
    sizes = [r["case"]["n"] for r in ordered]
    spacing = [1.0 / n for n in sizes]
    quantities = {
        "u_at_tabulated_y": [r["ghia_re100"]["u_at_tabulated_y"] for r in ordered],
        "spline_u_min": [r["ghia_re100"]["diagnostic_spline_minimum"]["u"] for r in ordered],
        "v_max_horizontal": [r["horizontal_centreline"]["v_max"] for r in ordered],
        "v_min_horizontal": [r["horizontal_centreline"]["v_min"] for r in ordered],
    }
    triplets: dict[str, list[dict[str, Any]]] = {}
    for name, values in quantities.items():
        triplets[name] = [
            {"sizes": sizes[i : i + 3], **observed_order(values[i : i + 3], spacing[i : i + 3])}
            for i in range(len(sizes) - 2)
        ]
    pair_differences = []
    for a, b in itertools.pairwise(sizes):
        if a in profiles and b in profiles:
            pair_differences.append(
                {
                    "sizes": [a, b],
                    "vertical_u": profile_difference(profiles[a][0], profiles[b][0]),
                    "horizontal_v": profile_difference(profiles[a][1], profiles[b][1]),
                }
            )
    norm_orders = []
    for first, second in itertools.pairwise(pair_differences):
        ratio = float(np.sqrt((first["sizes"][1] / first["sizes"][0]) * (second["sizes"][1] / second["sizes"][0])))
        norm_orders.append(
            {
                "sizes": [first["sizes"][0], first["sizes"][1], second["sizes"][1]],
                "mean_refinement_ratio": ratio,
                "order_vertical_u_rms": norm_order(first["vertical_u"]["rms"], second["vertical_u"]["rms"], ratio),
                "order_vertical_u_max": norm_order(
                    first["vertical_u"]["max_abs"], second["vertical_u"]["max_abs"], ratio
                ),
                "order_horizontal_v_rms": norm_order(
                    first["horizontal_v"]["rms"], second["horizontal_v"]["rms"], ratio
                ),
            }
        )
    values = quantities["u_at_tabulated_y"]
    best: dict[str, Any]
    last_triplet = triplets["u_at_tabulated_y"][-1] if triplets["u_at_tabulated_y"] else None
    if (
        last_triplet is not None
        and last_triplet["behaviour"] == "monotone"
        and last_triplet["extrapolated"] is not None
    ):
        estimate = float(last_triplet["extrapolated"])
        best = {"kind": "extrapolated_with_observed_order", "order": last_triplet["order"], "value": estimate}
    else:
        estimate = float(values[-1])
        best = {
            "kind": "finest_grid_value (no monotone triplet at the finest grids, so no extrapolation)",
            "order": None,
            "value": estimate,
        }
    rel = (estimate - GHIA_RE100_U_MIN) / abs(GHIA_RE100_U_MIN)
    best.update(
        {
            "rel_error_vs_cfd_11": rel,
            "margin_to_2pct_tolerance": G5_U_MIN_REL_TOL - abs(rel),
            "finest_pair_abs_difference": abs(values[-1] - values[-2]) if len(values) >= 2 else None,
        }
    )
    return {
        "sizes": sizes,
        "values": quantities,
        "triplets": triplets,
        "profile_differences": pair_differences,
        "profile_norm_orders": norm_orders,
        "best_estimate_u_at_tabulated_y": best,
    }


def throughput_repeat(  # noqa: PLR0917
    n: int, graph: bool, cell_updates: float, repeat: int, args: argparse.Namespace, monitor: NvmlMonitor
) -> dict[str, Any]:
    steps = max(1000, round(cell_updates / (n * n) / 2) * 2)
    case = CavityCase(
        n=n, u_lid=args.u_lid, corner=args.selected_corner, use_cuda_graph=graph, min_steps=0, max_steps=steps
    )
    idle_start = monitor.elapsed()
    time.sleep(args.idle_window_s)
    idle_end = monitor.elapsed()
    try:
        run = run_cavity(case, fixed_steps=steps)
    except Exception as exc:
        return {"n": n, "cuda_graph": graph, "repeat": repeat, "steps": steps, "error": repr(exc)}
    start, end = run.stepping_windows[0][0], run.stepping_windows[-1][1]
    time.sleep(min(args.sample_s * 1.5, 2.0))  # let the sampler record the window end
    samples = monitor.samples
    assessment = assess_window(
        samples_between(samples, monitor.elapsed_at(start), monitor.elapsed_at(end)),
        samples_between(samples, idle_start, idle_end),
    )
    result = {
        "n": n,
        "cells": run.cells,
        "cuda_graph": graph,
        "repeat": repeat,
        "steps": run.steps,
        "stepping_s": run.stepping_s,
        "mlups_stepping": run.mlups_stepping,
        "million_population_updates_per_s": run.mlups_stepping * Q,
        "compile_s": run.compile_s,
        "capture_s": run.capture_s,
        "population_storage_bytes": 3 * run.cells * Q * 4,  # two working copies plus the initial-state copy
        "finite": bool(np.isfinite(run.ux).all()),
        "window_t_s": [monitor.elapsed_at(start), monitor.elapsed_at(end)],
        "contamination": assessment,
    }
    print(
        f"[throughput] n={n} graph={graph} rep={repeat} MLUPS={run.mlups_stepping:.0f} flags={assessment['flags']}",
        flush=True,
    )
    return result


def summarize_throughput(repeats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, bool], list[dict[str, Any]]] = {}
    for item in repeats:
        groups.setdefault((item["n"], item["cuda_graph"]), []).append(item)
    summary = []
    for (n, graph), items in sorted(groups.items()):
        measured = [i for i in items if "mlups_stepping" in i]
        clean = [i for i in measured if i["contamination"]["clean"]]

        def stats(values: list[float]) -> dict[str, float | None]:
            if not values:
                return {"median": None, "min": None, "max": None, "spread_rel": None}
            median = statistics.median(values)
            return {
                "median": median,
                "min": min(values),
                "max": max(values),
                "spread_rel": (max(values) - min(values)) / median if median else None,
            }

        all_stats = stats([i["mlups_stepping"] for i in measured])
        clean_stats = stats([i["mlups_stepping"] for i in clean])
        median_all = all_stats["median"]
        summary.append(
            {
                "n": n,
                "cuda_graph": graph,
                "repeats": len(items),
                "measured": len(measured),
                "clean_repeats": len(clean),
                "flags_seen": sorted({f for i in measured for f in i["contamination"]["flags"]}),
                "mlups_all": all_stats,
                "mlups_clean": clean_stats,
                "million_population_updates_per_s_median_all": None if median_all is None else median_all * Q,
                "d3q19_equivalent_mlups_median_all": None if median_all is None else median_all * Q / D3Q19_POPULATIONS,
                "cpu_percent_process_mean": statistics.fmean(
                    [c for i in measured if (c := i["contamination"]["cpu_percent_process_mean"]) is not None]
                    or [float("nan")]
                ),
                "cpu_percent_total_mean": statistics.fmean(
                    [c for i in measured if (c := i["contamination"]["cpu_percent_total_mean"]) is not None]
                    or [float("nan")]
                ),
            }
        )
    return summary


def drift_part(args: argparse.Namespace, out_dir: Path, production: list[dict[str, Any]]) -> dict[str, Any]:
    corner = args.selected_corner
    per_step_case = CavityCase(n=129, u_lid=args.u_lid, precision="float64", corner=corner, use_cuda_graph=False)
    per_step = per_step_mass_drift(per_step_case, args.per_step_drift_steps)
    result: dict[str, Any] = {
        "float64_closed_box_true_per_step": {
            "case": per_step_case.as_dict(),
            "steps": per_step.steps,
            "max_abs_rel_change_per_step": per_step.max_abs_rel_change_per_step,
            "final_rel_drift": per_step.final_rel_drift,
            "max_abs_rel_drift": per_step.max_abs_rel_drift,
            "definition": "population sum read back after every single step; max |change of relative drift| over "
            "one step",
            "g5_reference": "Closed-box mass drift <= 1e-12 per step (float64 short run), docs/validation_gates.md",
        }
    }
    variants = []
    for precision, shifted, steps in (
        ("float64", True, args.float64_interval_steps),
        ("float32", False, args.plain_float32_steps),
    ):
        if steps <= 0:
            continue
        case = CavityCase(
            n=129,
            u_lid=args.u_lid,
            precision="float64" if precision == "float64" else "float32",
            shifted=shifted,
            corner=corner,  # type: ignore[arg-type]
            check_interval=1000,
            min_steps=0,
            max_steps=steps,
            tolerance=0.0,
        )
        run = run_cavity(case)
        variants.append(
            {
                "case": case.as_dict(),
                "steps": run.steps,
                "mass": drift_rates(run),
                "u_at_tabulated_y": compare_with_ghia_re100(vertical_centreline(run.ux, case.u_lid))[
                    "u_at_tabulated_y"
                ],
                "mlups_stepping": run.mlups_stepping,
                "artifacts": save_run_outputs(run, "drift", out_dir, save_fields=False),
            }
        )
        print(f"[drift] {precision} shifted={shifted} steps={steps} mass={variants[-1]['mass']}", flush=True)
    result["interval_mean_variants"] = variants
    result["float32_shifted_production"] = [
        {"n": p["case"]["n"], "corner": p["case"]["corner"], "steps": p["steps"], "mass": p["mass"]}
        for p in production
        if p["case"]["corner"] == corner and p["case"]["n"] == 129
    ]
    return result


def tool_info() -> dict[str, Any]:
    wp.init()  # type: ignore[no-untyped-call]
    device = wp.get_device("cuda:0")
    toolkit = wp.get_cuda_toolkit_version()
    driver = wp.get_cuda_driver_version()
    return {
        "warp": wp.config.version,
        "warp_mode": wp.config.mode,
        "cuda_toolkit": None if toolkit is None else ".".join(str(v) for v in toolkit),
        "cuda_driver": None if driver is None else ".".join(str(v) for v in driver),
        "device": device.name,
        "arch": f"sm_{device.arch}",
        "total_memory_mib": device.total_memory / 2**20,
        "mempool_enabled": wp.is_mempool_enabled(device),
    }


METHOD: dict[str, Any] = {
    "solver": "in-house NVIDIA Warp kernel (spikes/cfd_smoke/cfd_smoke/lbm_warp.py), fused pull-stream-collide",
    "lattice": "D2Q9, BGK (single relaxation time), c_s^2 = 1/3",
    "walls": "halfway bounce-back on all four walls; Ladd moving-wall term on the lid (rho_0 = 1); top-corner links "
    "per corner treatment (lid, stationary_link, stationary_node; see lbm_warp docstring)",
    "storage": "two population copies; shifted populations g = f - w (rho_offset = 1) unless stated",
    "reynolds": "Re = u_lid * n / nu with the cavity side L = n cells",
    "scalings": {
        "acoustic": "u_lid fixed (0.05, Ma 0.0866), tau = 3 u_lid n / Re + 1/2 grows with n; compressibility error at "
        "fixed Mach does not vanish under this refinement",
        "diffusive": "tau fixed at the value of the coarsest grid, u_lid proportional to 1/n (Mach falls with n)",
    },
    "mach_cap": "u_lid / c_s <= 0.1 (docs/equations.md section 8)",
    "centreline": "vertical: column i = (n - 1) / 2, u(y) with wall values u(0) = 0, u(1) = 1; horizontal: row "
    "j = (n - 1) / 2, v(x) with wall values 0; cubic splines",
    "reference": "Ghia et al. 1982 Re = 100: u = -0.21090 at the tabulated position y = 0.4531 (KB cfd-11), compared "
    "at that position; tolerance +-2 % borrowed from docs/validation_gates.md G5 (not claimed). Full Ghia table not "
    "used (docs/license_register.md: gist not copied)",
    "orders": "observed order from successive grid triplets (ghia.observed_order); extrapolation only for monotone "
    "triplets and only with the observed order",
    "gpu_policy": "exclusive lock ADTFS_DATA_ROOT/.gpu.lock; NVML sampled every 1 s with host CPU load; cool-down on "
    "HwThermalSlowdown/SwThermalSlowdown/SwPowerCap persisting >= 60 s or >= 87 degC (CLAUDE.md, "
    "docs/architecture.md); throughput windows flagged per gpu_guard.assess_window (KB realtime-24)",
}


def main() -> int:
    args = parse_args()
    settings = get_settings()
    out_dir = smoke_root() / "warp"
    out_dir.mkdir(parents=True, exist_ok=True)
    section: dict[str, Any] = {
        "status": "failed",
        "started_utc": utc_now(),
        "method": METHOD,
        "selected_corner": args.selected_corner,
        "arguments": vars(args),
        "kb_ids": ["cfd-11", "cfd-02", "cfd-07", "oss-23", "realtime-24"],
        "checks": [],
    }
    reader = PynvmlReader(0)
    monitor = NvmlMonitor(
        reader,
        poll_s=args.sample_s,
        tracker=ThrottleTracker(max_temperature_c=settings.gpu_max_temperature_c),
        cpu_sampler=psutil_cpu_sampler(),
    )
    lock = GpuLock(
        settings.gpu_lock_path,
        owner="cfd_smoke",
        purpose="M1 Warp D2Q9 cavity smoke test",
        timeout_s=args.lock_timeout_s,
    )
    checks: list[dict[str, Any]] = []
    lock_start = time.monotonic()
    gpu_active_s = 0.0

    def write(status: str) -> None:
        section["status"] = status
        section["checks"] = checks
        section["gpu_time"] = {
            "lock_held_s_so_far": time.monotonic() - lock_start,
            "gpu_active_s_so_far": gpu_active_s,
            "budget_s": args.gpu_budget_s,
        }
        update_section("warp_d2q9_cavity", section, script=SCRIPT, tools=section.get("tool"))

    try:
        acquisition = lock.acquire()
        lock_start = time.monotonic()
        section["gpu_lock"] = acquisition.as_dict()
        section["nvml_device"] = reader.device_info()
        section["gpu_context"] = {"other_gpu_processes_at_start": other_gpu_processes()}
        section["tool"] = tool_info()
        monitor.start()
        time.sleep(5.0)
        maybe_cooldown = make_cooldown(monitor, args.cooldown_s, args.max_cooldowns)

        # 1. grid study (float64)
        grid: dict[str, Any] = {"acoustic": {}, "diffusive": {}}
        plan: list[tuple[str, str, list[int]]] = [("acoustic", c, args.grid_sizes) for c in args.grid_corners]
        plan += [("diffusive", c, args.diffusive_sizes) for c in args.diffusive_corners]
        for scaling, corner, sizes in plan:
            if not sizes:
                continue
            runs: list[dict[str, Any]] = []
            profiles: dict[int, tuple[CentrelineProfile, CentrelineProfile]] = {}
            n_ref = min(sizes)
            for n in sorted(sizes):
                u_lid = args.u_lid if scaling == "acoustic" else args.u_lid * n_ref / n
                try:
                    result, vertical, horizontal = grid_run(n, corner, u_lid, scaling, args, maybe_cooldown, out_dir)
                except ThermalAbortError:
                    raise
                except Exception as exc:
                    runs.append(
                        {"case": {"n": n, "corner": corner}, "error": repr(exc), "traceback": traceback.format_exc()}
                    )
                    continue
                gpu_active_s += result["timing"]["active_s"]
                runs.append(result)
                profiles[n] = (vertical, horizontal)
            good = [r for r in runs if "ghia_re100" in r]
            grid[scaling][corner] = {
                "runs": runs,
                "analysis": series_analysis(good, profiles) if len(good) >= 3 else None,
            }
            section["grid_study"] = grid
            write("partial")

        # 2. production precision (float32, M1 residual criterion)
        production: list[dict[str, Any]] = []
        for corner in args.production_corners:
            for n in args.production_sizes:
                result, _, _ = grid_run(
                    n, corner, args.u_lid, "production", args, maybe_cooldown, out_dir, precision="float32"
                )
                gpu_active_s += result["timing"]["active_s"]
                reference = next(
                    (
                        r
                        for r in grid["acoustic"].get(corner, {}).get("runs", [])
                        if r.get("case", {}).get("n") == n and "ghia_re100" in r
                    ),
                    None,
                )
                if reference is not None:
                    result["float32_minus_float64_u_at_tabulated_y"] = (
                        result["ghia_re100"]["u_at_tabulated_y"] - reference["ghia_re100"]["u_at_tabulated_y"]
                    )
                production.append(result)
        section["production_float32"] = production
        write("partial")

        # 3. mass drift
        drift_start = time.monotonic()
        section["mass_drift"] = drift_part(args, out_dir, production)
        gpu_active_s += time.monotonic() - drift_start
        write("partial")

        # 4. throughput
        repeats: list[dict[str, Any]] = []
        throughput_start = time.monotonic()
        throughput_cooldown_s = 0.0
        for repeat in range(args.repeats):
            plan_repeat = [(n, True, args.graph_cell_updates) for n in args.throughput_sizes]
            plan_repeat += [(n, False, args.no_graph_cell_updates) for n in args.no_graph_sizes]
            for n, graph, updates in plan_repeat:
                repeats.append(throughput_repeat(n, graph, updates, repeat, args, monitor))
                if (event := maybe_cooldown()) is not None:
                    repeats[-1]["cooldown_after"] = event
                    throughput_cooldown_s += float(event.get("seconds", 0.0))
        gpu_active_s += time.monotonic() - throughput_start - throughput_cooldown_s
        section["throughput"] = {
            "repeats": repeats,
            "summary": summarize_throughput(repeats),
            "normalization": "million population updates per second = MLUPS x 9 (D2Q9); D3Q19-equivalent MLUPS = "
            "population updates / 19, context only for the KB cfd-02 D3Q19 planning figure (inferred, low confidence)",
            "note": "NVML and CPU sampling run in a background thread of the same process during the timed windows",
        }
        write("partial")

        # 5. optional extra-fine grid
        extra: list[dict[str, Any]] = []
        elapsed = time.monotonic() - lock_start
        if args.extra_fine_sizes and elapsed < args.extra_fine_start_before_s:
            for corner in args.extra_fine_corners:
                for n in args.extra_fine_sizes:
                    if time.monotonic() - lock_start > args.gpu_budget_s:
                        extra.append({"case": {"n": n, "corner": corner}, "skipped": "GPU budget reached"})
                        continue
                    result, vertical, horizontal = grid_run(
                        n, corner, args.u_lid, "acoustic", args, maybe_cooldown, out_dir
                    )
                    gpu_active_s += result["timing"]["active_s"]
                    extra.append(result)
                    series = grid["acoustic"].get(corner)
                    if series is not None:
                        runs = [r for r in series["runs"] if "ghia_re100" in r] + [result]
                        series["analysis_with_extra_fine"] = series_analysis(runs, {})
                    write("partial")
        else:
            extra.append(
                {
                    "skipped": f"lock held {elapsed:.0f} s before the extra-fine part "
                    f"(limit {args.extra_fine_start_before_s:.0f} s)"
                }
            )
        section["extra_fine"] = extra

        # checks
        grid_runs = [r for s in grid.values() for series in s.values() for r in series["runs"]]
        checks.append(
            check(
                "grid_study_runs_converged",
                bool(grid_runs) and all(r.get("converged") for r in grid_runs),
                f"{sum(bool(r.get('converged')) for r in grid_runs)}/{len(grid_runs)} float64 grid-study runs met "
                f"residual < {args.tolerance:g} and iterative-error estimate <= {args.iterative_tolerance:g}",
            )
        )
        checks.append(
            check(
                "production_float32_runs_converged",
                bool(production) and all(r.get("converged") for r in production),
                f"{sum(bool(r.get('converged')) for r in production)}/{len(production)} float32 runs met residual "
                f"< {args.tolerance:g}",
            )
        )
        selected = grid["acoustic"].get(args.selected_corner, {}).get("analysis")
        if selected is not None:
            best = selected["best_estimate_u_at_tabulated_y"]
            checks.append(
                check(
                    "ghia_tabulated_y_selected_corner_grid_converged_within_2pct",
                    abs(best["rel_error_vs_cfd_11"]) <= G5_U_MIN_REL_TOL,
                    f"corner {args.selected_corner}: {best['kind']} u(0.4531) = {best['value']:.5f} vs -0.21090 "
                    f"(KB cfd-11): {100 * best['rel_error_vs_cfd_11']:+.3f} %, margin "
                    f"{100 * best['margin_to_2pct_tolerance']:.2f} percentage points (G5 tolerance borrowed)",
                    best,
                )
            )
        per_step = section["mass_drift"]["float64_closed_box_true_per_step"]
        checks.append(
            check(
                "float64_closed_box_true_per_step_drift",
                per_step["max_abs_rel_change_per_step"] <= 1e-12,
                f"max |relative drift change| over one step {per_step['max_abs_rel_change_per_step']:.3e} over "
                f"{per_step['steps']} single steps (G5 reference <= 1e-12 per step, not claimed)",
            )
        )
        measured = [r for r in repeats if "mlups_stepping" in r]
        checks.append(
            check(
                "throughput_repeats_measured",
                len(measured) == len(repeats) and bool(repeats),
                f"{len(measured)}/{len(repeats)} throughput repeats completed",
            )
        )
        summary = section["throughput"]["summary"]
        checks.append(
            check(
                "throughput_clean_repeat_per_case",
                bool(summary) and all(s["clean_repeats"] >= 1 for s in summary),
                "; ".join(
                    f"n={s['n']}{'' if s['cuda_graph'] else ' no-graph'}: {s['clean_repeats']}/{s['repeats']} clean "
                    f"{s['flags_seen']}"
                    for s in summary
                ),
            )
        )
    except Exception as exc:
        checks.append(check("run_completed", False, f"exception: {exc!r}", {"traceback": traceback.format_exc()}))
    finally:
        monitor.stop()
        nvml = monitor.summary()
        samples = nvml.pop("samples")
        samples_path = out_dir / "nvml_samples_warp_run.csv"
        keys = sorted({k for s in samples for k in s})
        write_csv(samples_path, keys, [[s.get(k) for k in keys] for s in samples])
        write_generated_sidecar(samples_path, script=SCRIPT, notes="NVML and CPU samples of the Warp cavity invocation")
        nvml["samples_file"] = str(samples_path)
        section["nvml"] = nvml
        reader.close()
        section["gpu_lock_released"] = lock.release()
        section["finished_utc"] = utc_now()
        section["gpu_time"] = {
            "lock_held_s": time.monotonic() - lock_start,
            "gpu_active_s": gpu_active_s,
            "cooldowns": len(nvml.get("cooldowns", [])),
            "cooldown_s": sum(float(c.get("seconds", 0.0)) for c in nvml.get("cooldowns", [])),
            "budget_s": args.gpu_budget_s,
            "note": "gpu_active_s sums run wall times without cool-down pauses (it includes host-side checks); "
            "lock_held_s includes idle pauses and cool-downs",
        }

    required = {
        "grid_study_runs_converged",
        "production_float32_runs_converged",
        "ghia_tabulated_y_selected_corner_grid_converged_within_2pct",
        "float64_closed_box_true_per_step_drift",
        "throughput_repeats_measured",
    }
    passed_ids = {c["id"] for c in checks if c["passed"]}
    if checks and all(c["passed"] for c in checks):
        status = "passed"
    elif required <= passed_ids:
        status = "partial"
    else:
        status = "failed"
    section["checks"] = checks
    section["status"] = status
    update_section("warp_d2q9_cavity", section, script=SCRIPT, tools=section.get("tool"))
    print(f"[report] warp_d2q9_cavity status={status}", flush=True)
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
