"""G1 spike: latency of the shared-covariance IMM prototype tick and of a composite worst-case tick, pinned to a Zen 5
LP, plus a CUDA-graph diagnostic.

Protocol (``docs/architecture.md`` "Benchmark protocol", "Core pinning", "CPU kernel"; ``docs/validation_gates.md`` G1
and G10; ``CLAUDE.md`` "GPU and benchmarks"; ``realtime-19``, ``realtime-20``, ``realtime-24``):

- The orchestrator writes the source manifest at run start, records heavy processes (Ollama/llama, WSL VM, Docker,
  Python, uv) and GPU processes without stopping any, and holds ``ADTFS_DATA_ROOT/.gpu.lock`` for the whole run; the
  child processes verify the lock token instead of acquiring the lock.
- ``jit`` child: clears this lane's numba cache for the kernel module and times cold compilation of the entry points.
- ``cpu`` child (never imports torch): ``NUMBA_NUM_THREADS=1``, process and thread pinned to one logical processor that
  must classify as Zen 5, HIGH priority class, EcoQoS opt-out; cache-load time; >= 5e4 warm-up ticks; timed windows
  with per-tick Windows QueryPerformanceCounter timestamps inside the kernel (RDTSCP fallback elsewhere) and
  ``perf_counter_ns`` around chunks:
  nominal variants (adaptive Newton, 6 forced corrections, kerb branch with two copies; >= 1e6 ticks each), the
  composite worst-case tick (two copies, two substeps, 8 forced corrections, forced step-halving depth 3, per-hole
  contact and placeholders at planned sizes; ``imm_kernel`` module docstring) and two composite ablations, interleaved
  A/B repetitions with and without an occupied SMT sibling, an NRT allocation probe, a busy-wait paced run at 1 kHz,
  interleaved guarded/unguarded paced blocks, and a Zen 5 vs Zen 5c speed check. After timed windows, a paired
  timer-read cost diagnostic alternates the timer loop and a matched control loop; it is descriptive only and is never
  subtracted from per-tick latency or used by G1.
- ``cuda`` child: the prototype tick in PyTorch captured with ``torch.cuda.CUDAGraph`` at batch size 1 (float64, and
  float32 for reference), an idle NVML baseline immediately before each timed window, per-tick ``perf_counter_ns``
  including ``torch.cuda.synchronize()``, NVML samples between chunks with per-process utilization, the pre-registered
  rejection rules of ``gpu_guard`` and a numerical equivalence check. This hand-captured graph is a diagnostic, not a
  G10 comparator (``torch.compile`` reduce-overhead, ORT CUDA EP with IOBinding).
- A monitor process pinned to a Zen 5c LP samples per-LP utilization, PDH frequency/performance-limit/thermal-zone
  counters and NVML state (including per-process GPU utilization) every second for the whole run.

Usage: ``uv run python -m benchmarks.spikes.imm_latency`` runs the full protocol and writes
``validation/reports/spike_imm_latency.json``; ``--quick`` is a short smoke run that writes nowhere unless ``--out``.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from benchmarks import cpu_sets, winproc
from benchmarks.spikes import load_monitor

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "validation" / "reports" / "spike_imm_latency.json"
KERNEL_CACHE_DIR = Path(__file__).resolve().parent / "__pycache__"
KERNEL_CACHE_PREFIXES = ("imm_kernel.", "lp_speed_probe.")

# Pre-registered acceptance and contamination rules (fixed before any timed run; the CPU frequency, throttling and
# GPU-idleness rules were added on 2026-09-16 before the D12 evidence run).
G1_P99_TARGET_US = 250.0
G10_P99_9_TARGET_US = 600.0
LATENESS_THRESHOLD_NS = 1_000_000
G10_LATENESS_FRACTION = 1e-5
QUIET_OTHER_LPS_MEAN_PCT = 10.0
QUIET_SIBLING_MEAN_PCT = 5.0
MIN_SCHEDULED_FRACTION = 0.99
MIN_PERF_LIMIT_PCT = 100.0
MIN_PASSIVE_LIMIT_PCT = 100.0
MIN_FREQUENCY_FRACTION_OF_RUN_MEDIAN = 0.90
CHUNK_TICKS = 1000
COMPOSITE_CHUNK_TICKS = 100

CHILD_ENV = {
    "NUMBA_NUM_THREADS": "1",
    "NUMBA_NRT_STATS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def quiet_wait_passed(wait_result: dict[str, Any] | None) -> bool:
    """Return whether a requested quiet-window precondition was actually reached."""
    return wait_result is None or wait_result.get("quiet_reached") is True


def mark_blocked_nonquiet(report: dict[str, Any], initial_manifest: dict[str, Any]) -> dict[str, Any]:
    """Record a failed preflight without implying that any timed phase ran."""
    report["status"] = "blocked_nonquiet"
    report["failed_phases"] = ["quiet_wait"]
    report["cpu_quality"] = {
        "clean": False,
        "issues": ["quiet-window precondition not reached; timed phases were not started"],
    }
    report["verdict"] = {"status": "not run: workstation did not reach the quiet-window threshold"}
    report["source_manifest_check_at_end"] = cpu_sets.compare_manifests(
        initial_manifest, cpu_sets.source_manifest("end-of-run check")
    )
    report["finished_utc"] = utc_now()
    return report


# =====================================================================================================================
# helpers shared by the child phases
# =====================================================================================================================


def pin_current_process(lp: int, process_lps: list[int] | None = None) -> dict[str, Any]:
    """Pin process (``process_lps`` or ``[lp]``) and calling thread (``[lp]``), HIGH priority, EcoQoS opt-out."""
    process_affinity = winproc.set_process_affinity(process_lps or [lp])
    previous_thread_mask = winproc.set_thread_affinity([lp])
    priority = winproc.set_priority_class("high")
    qos = winproc.opt_out_power_throttling()
    time.sleep(0.05)
    return {
        "process_affinity_read_back": process_affinity,
        "thread_affinity": [lp],
        "previous_thread_mask_hex": hex(previous_thread_mask),
        "priority_class_read_back": priority,
        "power_throttling_opt_out": qos,
        "current_processor_after_pinning": winproc.current_processor_number(),
    }


def process_snapshot(read_tsc: Any, rtsys: Any) -> dict[str, Any]:
    proc = psutil.Process()
    mem = proc.memory_info()
    ctx = proc.num_ctx_switches()
    times = proc.cpu_times()
    stats = rtsys.get_allocation_stats()
    snap = {
        "perf_ns": time.perf_counter_ns(),
        "tsc": int(read_tsc()),
        "thread_cycles": winproc.thread_cycle_time(),
        "page_faults": int(getattr(mem, "num_page_faults", 0)),
        "ctx_switches": int(ctx.voluntary + ctx.involuntary),
        "cpu_user_s": float(times.user),
        "cpu_system_s": float(times.system),
        "epoch": time.time(),
    }
    snap.update({f"nrt_{k}": int(v) for k, v in stats._asdict().items()})
    return snap


def snapshot_delta(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    d_tsc = post["tsc"] - pre["tsc"]
    delta = {
        "wall_s": (post["perf_ns"] - pre["perf_ns"]) / 1e9,
        "scheduled_fraction_cycles_over_tsc": (post["thread_cycles"] - pre["thread_cycles"]) / d_tsc if d_tsc else None,
        "page_faults": post["page_faults"] - pre["page_faults"],
        "context_switches": post["ctx_switches"] - pre["ctx_switches"],
        "cpu_s": (post["cpu_user_s"] + post["cpu_system_s"]) - (pre["cpu_user_s"] + pre["cpu_system_s"]),
    }
    for key in ("alloc", "free", "mi_alloc", "mi_free"):
        delta[f"nrt_{key}"] = post[f"nrt_{key}"] - pre[f"nrt_{key}"]
    return delta


class SiblingGuard:
    """Diagnostic: occupy the benchmark core's SMT siblings with PAUSE-spinning threads of this process.

    Other processes cannot then run on the sibling (this process has HIGH priority), which separates SMT-sibling
    contention from other effects. The G1 verdict never uses guarded windows.
    """

    def __init__(self, kernel: Any, benchmark_lp: int, sibling_lps: list[int]) -> None:
        import numpy as np

        self.kernel = kernel
        self.benchmark_lp = benchmark_lp
        self.sibling_lps = sibling_lps
        self.flag = np.zeros(1, dtype=np.int64)
        self.threads: list[threading.Thread] = []
        self.ran_on: dict[str, int] = {}
        self.spins: dict[str, int] = {}

    def _spin(self, lp: int) -> None:
        winproc.set_thread_affinity([lp])
        time.sleep(0.01)
        self.ran_on[str(lp)] = winproc.current_processor_number()
        self.spins[str(lp)] = int(self.kernel.spin_until(self.flag))

    def __enter__(self) -> SiblingGuard:
        winproc.set_process_affinity([self.benchmark_lp, *self.sibling_lps])
        winproc.set_thread_affinity([self.benchmark_lp])
        for lp in self.sibling_lps:
            thread = threading.Thread(target=self._spin, args=(lp,), daemon=True)
            thread.start()
            self.threads.append(thread)
        time.sleep(0.2)
        return self

    def __exit__(self, *exc: object) -> None:
        self.flag[0] = 1
        for thread in self.threads:
            thread.join(timeout=10.0)
        winproc.set_process_affinity([self.benchmark_lp])
        winproc.set_thread_affinity([self.benchmark_lp])

    def describe(self) -> dict[str, Any]:
        return {"sibling_lps": self.sibling_lps, "guard_threads_ran_on": self.ran_on, "pause_spins": self.spins}


def dispatcher_cache_stats(dispatcher: Any) -> dict[str, int]:
    stats = dispatcher.stats
    return {"cache_hits": int(sum(stats.cache_hits.values())), "cache_misses": int(sum(stats.cache_misses.values()))}


def verify_parent_lock(args: argparse.Namespace) -> dict[str, Any]:
    """Children never acquire the GPU lock; they verify that the orchestrator holds it with the given token."""
    from benchmarks.spikes.gpu_guard import default_lock_path, verify_lock_held

    if not args.gpu_lock_token:
        return {"held_by_parent": False, "note": "no lock token passed (standalone phase run)"}
    return verify_lock_held(default_lock_path(), args.gpu_lock_token)


# =====================================================================================================================
# jit phase
# =====================================================================================================================


def kernel_cache_dirs() -> list[Path]:
    dirs = [KERNEL_CACHE_DIR]
    custom = os.environ.get("NUMBA_CACHE_DIR")
    if custom:
        dirs.append(Path(custom))
    return dirs


def clear_kernel_cache() -> list[str]:
    removed: list[str] = []
    for base in kernel_cache_dirs():
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.suffix in {".nbi", ".nbc"} and path.name.startswith(KERNEL_CACHE_PREFIXES):
                path.unlink()
                removed.append(path.name)
    return removed


def run_jit_phase(args: argparse.Namespace) -> dict[str, Any]:
    removed = clear_kernel_cache()
    lock = verify_parent_lock(args)
    t0 = time.perf_counter()
    import numpy as np

    from benchmarks.spikes import imm_kernel as k
    from benchmarks.spikes import imm_scenario as sc

    t_import = time.perf_counter() - t0
    rows, _, _ = sc.make_inputs(256)
    par = sc.build_params()
    geo = sc.build_geometry()
    ks = sc.KernelState.allocate()
    ks.initialize(np.zeros(k.NX), par)
    durations = np.zeros(16, dtype=np.uint64)
    late = np.zeros(16, dtype=np.int64)
    timings: dict[str, float] = {}
    t = time.perf_counter()
    k.read_tsc()
    timings["read_tsc"] = time.perf_counter() - t
    for name in ("timer_read_loop", "timer_read_control_loop"):
        t = time.perf_counter()
        getattr(k, name)(1)
        timings[name] = time.perf_counter() - t
    t = time.perf_counter()
    k.run_timed(rows, 0, 1, *ks.args(), par, geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit, False, False, durations, 0)
    timings["run_timed"] = time.perf_counter() - t
    t = time.perf_counter()
    k.run_paced(
        rows, 0, 0, ks.st, ks.p, ks.off, par, geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit, 0.0, 1.0, 0, late, late, 0
    )
    timings["run_paced"] = time.perf_counter() - t
    cpar = sc.build_composite_params(par)
    yx = np.zeros((rows.shape[0], k.NMEAS_DENSE))
    cst = np.zeros(k.N_CST)
    cst[k.CS_K + 1] = rows[0, k.I_V]
    kmat = np.zeros((k.N_KMAT, k.NK, k.NK))
    kmat[k.KM_P] = np.eye(k.NK)
    t = time.perf_counter()
    k.run_timed_composite(
        rows, yx, 0, 1, *ks.args(), par, geo, ks.vec, ks.mat, ks.piv, ks.emit, cpar, cst, np.zeros((k.N_CVEC, k.NX)),
        kmat, sc.iota_table(64), np.zeros(k.N_CCNT, dtype=np.int64), 2, 8, 8, 3, True, k.NMEAS_DENSE, durations, 0,
    )  # fmt: skip
    timings["run_timed_composite"] = time.perf_counter() - t
    t = time.perf_counter()
    k.spin_until(np.ones(1, dtype=np.int64))
    timings["spin_until"] = time.perf_counter() - t
    return {
        "cache_files_removed": len(removed),
        "gpu_lock": lock,
        "import_s": t_import,
        "first_call_compile_s": timings,
        "dispatchers": {
            name: dispatcher_cache_stats(getattr(k, name))
            for name in (
                "read_tsc",
                "tick_timer",
                "timer_read_loop",
                "timer_read_control_loop",
                "run_timed",
                "run_paced",
                "run_timed_composite",
                "spin_until",
            )
        },
        "note": "cold compilation (wall clock); includes compiling every callee of the entry point",
    }


def timer_read_cost_diagnostic(kernel: Any, *, reads_per_sample: int = 50_000, repeats: int = 9) -> dict[str, Any]:
    """Estimate amortized timer-read cost against an alternating matched loop; never adjusts latency results."""
    for name, value in (("reads_per_sample", reads_per_sample), ("repeats", repeats)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    timer_loop = kernel.timer_read_loop
    control_loop = kernel.timer_read_control_loop
    timer_loop(1)
    control_loop(1)

    samples: list[dict[str, float]] = []
    checksum_xor = 0
    for repeat in range(repeats):
        pair: dict[str, float] = {}
        order = ("timer", "control") if repeat % 2 == 0 else ("control", "timer")
        for name in order:
            runner = timer_loop if name == "timer" else control_loop
            start_ns = time.perf_counter_ns()
            checksum_xor ^= int(runner(reads_per_sample))
            elapsed_ns = time.perf_counter_ns() - start_ns
            pair[f"{name}_loop_ns_per_iteration"] = elapsed_ns / reads_per_sample
        pair["adjusted_timer_read_ns"] = pair["timer_loop_ns_per_iteration"] - pair["control_loop_ns_per_iteration"]
        samples.append(pair)

    timer_values = [sample["timer_loop_ns_per_iteration"] for sample in samples]
    control_values = [sample["control_loop_ns_per_iteration"] for sample in samples]
    adjusted_values = [sample["adjusted_timer_read_ns"] for sample in samples]

    def summarize(values: list[float]) -> dict[str, float | int]:
        return {
            "n": len(values),
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
        }

    return {
        "timer": str(kernel.TICK_TIMER_NAME),
        "method": "alternating paired Numba loops, timed by perf_counter_ns; control uses the same uint64 XOR sink",
        "reads_per_sample": reads_per_sample,
        "paired_samples": samples,
        "timer_loop_ns_per_iteration": summarize(timer_values),
        "control_loop_ns_per_iteration": summarize(control_values),
        "adjusted_timer_read_ns": summarize(adjusted_values),
        "checksum_xor": checksum_xor,
        "interpretation": (
            "Approximate amortized read cost after subtracting matched loop cost. Diagnostic only; on Windows, "
            "perf_counter_ns uses the same QPC timebase and is not an independent cross-check; elsewhere, clock "
            "independence is platform-dependent. Never subtract this estimate from per-tick percentiles or use it "
            "to satisfy G1."
        ),
    }


# =====================================================================================================================
# cpu phase
# =====================================================================================================================


class CpuBench:
    """State and helpers of the cpu child: pinned kernel buffers, snapshots and timed windows."""

    def __init__(self, args: argparse.Namespace) -> None:
        import numpy as np
        from numba.core.runtime import rtsys

        from benchmarks.spikes import imm_kernel as k
        from benchmarks.spikes import imm_scenario as sc
        from benchmarks.spikes.latency_stats import calibrate_tsc

        self.np = np
        self.k = k
        self.sc = sc
        self.rtsys = rtsys
        self.args = args
        self.sce = sc.build_scenario()
        self.ks = sc.KernelState.allocate()
        self.ks.initialize(self.sce.truth_x[-1], self.sce.par)
        self.comp = sc.CompositeState.build(self.sce)
        n_max = max(args.ticks, args.composite_ticks, args.composite_ablation_ticks, args.ab_ticks, CHUNK_TICKS)
        self.durations = np.ones(n_max, dtype=np.uint64)  # touched before timing (no first-write page faults)
        self.durations[:] = 0
        self.scratch = np.ones(max(args.variant_warmup, CHUNK_TICKS) + CHUNK_TICKS, dtype=np.uint64)
        self.windows: dict[str, list[float]] = {}
        self.row = 0
        self.siblings: list[int] = []
        self.cal_first = calibrate_tsc(k.read_tsc)
        self.snap: tuple[Any, ...] | None = None
        self.comp_snap: tuple[Any, Any] | None = None

    def nominal(self, row: int, n: int, fixed: bool, kerb: bool, out: Any, offset: int) -> int:  # noqa: PLR0917
        ks, sce = self.ks, self.sce
        return int(
            self.k.run_timed(
                sce.rows, row, n, *ks.args(), sce.par, sce.geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit, fixed, kerb,
                out, offset,
            )
        )  # fmt: skip

    def composite(  # noqa: PLR0917
        self, row: int, n: int, n_sub: int, n_fixed: int, depth: int, force: bool, out: Any, offset: int
    ) -> int:
        ks, sce, c = self.ks, self.sce, self.comp
        return int(
            self.k.run_timed_composite(
                sce.rows, c.yx, row, n, *ks.args(), sce.par, sce.geo, ks.vec, ks.mat, ks.piv, ks.emit, c.cpar, c.cst,
                c.cvec, c.kmat, c.table, c.ccnt, n_sub, n_fixed, self.k.MAX_NEWTON_PLAN, depth, force,
                self.k.NMEAS_DENSE, out, offset,
            )
        )  # fmt: skip

    def take_snapshot(self) -> None:
        ks = self.ks
        self.snap = (ks.st.copy(), ks.p.copy(), ks.off.copy(), self.row)
        self.comp.initialize(float(self.sce.rows[self.row, self.k.I_V]))
        self.comp_snap = self.comp.snapshot()

    def restore(self) -> None:
        if self.snap is None or self.comp_snap is None:
            raise RuntimeError("take_snapshot() must run before restore()")
        ks = self.ks
        st, p, off, row = self.snap
        ks.st[:] = st
        ks.p[:] = p
        ks.off[:] = off
        ks.st2[:] = st
        ks.p2[:] = p
        ks.off2[:] = off
        self.row = row
        self.comp.restore(self.comp_snap)

    def timed_window(
        self,
        name: str,
        runner: Callable[[int, int, Any, int], int],
        *,
        ticks: int,
        warmup: int,
        chunk: int,
        guarded: bool,
    ) -> dict[str, Any]:
        """Restore the snapshot, warm up, then time ``ticks`` ticks in chunks (optionally with the sibling guard)."""
        from benchmarks.spikes.latency_stats import calibrate_tsc, tsc_per_ns

        np, k = self.np, self.k
        args = self.args
        siblings = self.siblings
        self.restore()
        guard: SiblingGuard | None = None
        with contextlib.ExitStack() as stack:
            if guarded:
                guard = stack.enter_context(SiblingGuard(k, args.lp, siblings))
            done = 0
            row = self.row
            while done < warmup:
                n = min(chunk, warmup - done)
                row = runner(row, n, self.scratch, 0)
                done += n
            self.ks.reset_counters()
            self.comp.ccnt[:] = 0
            chunk_ns: list[int] = []
            wrong_lp = 0
            lp_checks = 0
            pre = process_snapshot(k.read_tsc, self.rtsys)
            done = 0
            while done < ticks:
                n = min(chunk, ticks - done)
                t0 = time.perf_counter_ns()
                row = runner(row, n, self.durations, done)
                chunk_ns.append(time.perf_counter_ns() - t0)
                done += n
                if len(chunk_ns) % 10 == 0:
                    lp_checks += 1
                    wrong_lp += int(winproc.current_processor_number() != args.lp)
            post = process_snapshot(k.read_tsc, self.rtsys)
        self.windows[name] = [pre["epoch"], post["epoch"]]
        ratio = tsc_per_ns(self.cal_first, calibrate_tsc(k.read_tsc))
        timer_ticks_per_ns = k.QPC_TICKS_PER_NS if k.QPC_AVAILABLE else ratio
        tick_us = self.durations[:done].astype(np.float64) / timer_ticks_per_ns / 1e3
        chunk_arr = np.asarray(chunk_ns, dtype=np.float64)
        per_tick_chunk_us = chunk_arr / chunk / 1e3
        from benchmarks.spikes.latency_stats import exceedance_runs, summarize_us

        return {
            "ticks": done,
            "sibling_guard": None if guard is None else guard.describe(),
            "tick_compute_us": summarize_us(tick_us),
            "chunk_mean_tick_us": {
                "chunk_ticks": chunk,
                "p50": float(np.median(per_tick_chunk_us)),
                "p99": float(np.quantile(per_tick_chunk_us, 0.99)),
                "max": float(per_tick_chunk_us.max()),
            },
            "in_kernel_over_chunk_time": float(tick_us.sum() * 1e3 / chunk_arr.sum()),
            "exceedance_runs_gt_250_us": exceedance_runs(tick_us > G1_P99_TARGET_US),
            "process": snapshot_delta(pre, post),
            "processor_checks": {"checks": lp_checks, "not_on_benchmark_lp": wrong_lp},
            "tick_timer": k.TICK_TIMER_NAME,
            "tick_timer_ticks_per_ns": timer_ticks_per_ns,
            "tsc_ticks_per_ns": ratio,
            "emit_last": self.ks.emit.tolist(),
        }

    def nominal_counters(self) -> dict[str, Any]:
        k, cnt = self.k, self.ks.cnt
        return {
            "mechanical_updates": int(cnt[k.C_MECH]),
            "newton_corrections_histogram_0_to_6": cnt[k.C_HIST : k.C_HIST + k.MAX_NEWTON + 1].tolist(),
            "newton_corrections_mean": float(cnt[k.C_SOLVES] / max(cnt[k.C_MECH], 1)),
            "newton_not_converged": int(cnt[k.C_NONCONV]),
            "cholesky_failures": int(cnt[k.C_CHOLFAIL]),
            "lu_failures": int(cnt[k.C_LUFAIL]),
        }

    def composite_counters(self) -> dict[str, Any]:
        k, cc = self.k, self.comp.ccnt
        hist = cc[k.CC_HIST : k.CC_HIST + k.MAX_NEWTON_PLAN + 1].tolist()
        substeps = max(int(cc[k.CC_SUBSTEPS]), 1)
        return {
            "ticks": int(cc[k.CC_TICKS]),
            "mechanical_updates": int(cc[k.CC_MECH]),
            "substeps": int(cc[k.CC_SUBSTEPS]),
            "newton_corrections_histogram_0_to_8": hist,
            "newton_corrections_mean": float(sum(i * n for i, n in enumerate(hist)) / substeps),
            "newton_not_converged": int(cc[k.CC_NONCONV]),
            "bisection_trial_residuals": int(cc[k.CC_TRIALS]),
            "corrections_with_halved_step": int(cc[k.CC_SHRINK]),
            "hole_evaluations_with_contact_gt_1n": int(cc[k.CC_CONTACT]),
            "events_closed": int(cc[k.CC_EVENTS]),
            "cholesky_failures": int(cc[k.CC_CHOLFAIL]),
            "lu_failures": int(cc[k.CC_LUFAIL]),
        }


def run_cpu_phase(args: argparse.Namespace) -> dict[str, Any]:
    import llvmlite.binding as llvm
    import numba
    import numpy as np

    result: dict[str, Any] = {"pid": os.getpid(), "started_utc": utc_now(), "gpu_lock": verify_parent_lock(args)}
    result["runtime"] = {
        "numba": numba.__version__,
        "llvm_host_cpu_name": llvm.get_host_cpu_name(),
        "numba_num_threads": int(numba.config.NUMBA_NUM_THREADS),
        "nrt_stats_enabled": bool(numba.config.NRT_STATS),
        "threading_layer_config": str(numba.config.THREADING_LAYER),
        "kernel_decorator": "@njit(cache=True, nogil=True, fastmath=False)",
        "torch_imported": "torch" in sys.modules,
    }
    records = cpu_sets.query_cpu_sets()
    classification = cpu_sets.classify_logical_processors(records, args.lp)
    result["classification"] = classification
    if not classification["benchmark_lp_is_zen5"]:
        result["error"] = f"LP {args.lp} does not classify as Zen 5; aborting"
        return result
    t = time.perf_counter()
    bench = CpuBench(args)
    bench.siblings = classification["benchmark_lp_smt_siblings"]
    result["scenario_build_s"] = time.perf_counter() - t
    result["scenario"] = bench.sce.meta
    result["composite_configuration"] = bench.comp.config
    result["pinning"] = pin_current_process(args.lp)
    k = bench.k
    result["runtime"]["timed_window_per_tick_timer"] = k.TICK_TIMER_NAME
    if k.QPC_AVAILABLE:
        result["runtime"]["tick_timer_ticks_per_ns"] = k.QPC_TICKS_PER_NS
    # Cache load (entry points were compiled by the jit child).
    load: dict[str, float] = {}
    t = time.perf_counter()
    k.read_tsc()
    load["read_tsc"] = time.perf_counter() - t
    for name in ("timer_read_loop", "timer_read_control_loop"):
        t = time.perf_counter()
        getattr(k, name)(1)
        load[name] = time.perf_counter() - t
    t = time.perf_counter()
    bench.row = bench.nominal(0, 1, False, False, bench.scratch, 0)
    load["run_timed"] = time.perf_counter() - t
    late_dummy = np.zeros(4, dtype=np.int64)
    ks, sce = bench.ks, bench.sce
    t = time.perf_counter()
    k.run_paced(
        sce.rows, bench.row, 0, ks.st, ks.p, ks.off, sce.par, sce.geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit, 0.0,
        1.0, 0, late_dummy, late_dummy, 0,
    )  # fmt: skip
    load["run_paced"] = time.perf_counter() - t
    bench.comp.initialize(float(sce.rows[bench.row, k.I_V]))
    t = time.perf_counter()
    bench.composite(bench.row, 0, 2, 8, 3, True, bench.scratch, 0)
    load["run_timed_composite"] = time.perf_counter() - t
    t = time.perf_counter()
    k.spin_until(np.ones(1, dtype=np.int64))
    load["spin_until"] = time.perf_counter() - t
    result["cache_load"] = {
        "first_call_s": load,
        "dispatchers": {
            name: dispatcher_cache_stats(getattr(k, name))
            for name in (
                "read_tsc",
                "tick_timer",
                "timer_read_loop",
                "timer_read_control_loop",
                "run_timed",
                "run_paced",
                "run_timed_composite",
                "spin_until",
            )
        },
    }
    # Global warm-up.
    t_epoch = time.time()
    done = 0
    while done < args.warmup:
        n = min(CHUNK_TICKS, args.warmup - done)
        bench.row = bench.nominal(bench.row, n, False, False, bench.scratch, 0)
        done += n
    bench.windows["warmup"] = [t_epoch, time.time()]
    result["warmup_ticks"] = done
    bench.take_snapshot()
    variants: dict[str, Any] = {}
    paced_runs: dict[str, Any] = {}
    gc.collect()
    gc.disable()
    try:
        for name, fixed, kerb in (("adaptive", False, False), ("fixed6", True, False), ("kerb2", False, True)):
            if name == "kerb2" and args.skip_kerb:
                continue

            def nominal_runner(row: int, n: int, out: Any, off: int, _f: bool = fixed, _k: bool = kerb) -> int:
                return bench.nominal(row, n, _f, _k, out, off)

            record = bench.timed_window(
                name, nominal_runner, ticks=args.ticks, warmup=args.variant_warmup, chunk=CHUNK_TICKS, guarded=False
            )
            record.update(
                {
                    "kind": "nominal",
                    "fixed_newton_corrections": fixed,
                    "mechanical_copies": 2 if kerb else 1,
                    "counters": bench.nominal_counters(),
                }
            )
            variants[name] = record
        composite_specs = [
            ("composite_worst_case", args.composite_ticks, 2, k.MAX_NEWTON_PLAN, k.BISECTION_DEPTH_PLAN, True),
            ("composite_no_bisection", args.composite_ablation_ticks, 2, k.MAX_NEWTON_PLAN, 0, False),
            ("composite_adaptive", args.composite_ablation_ticks, 2, 0, k.BISECTION_DEPTH_PLAN, False),
        ]
        for name, ticks, n_sub, n_fixed, depth, force in composite_specs:
            if ticks <= 0:
                continue

            def composite_runner(
                row: int, n: int, out: Any, off: int, _s: int = n_sub, _f: int = n_fixed, _d: int = depth,
                _b: bool = force,
            ) -> int:  # fmt: skip
                return bench.composite(row, n, _s, _f, _d, _b, out, off)

            record = bench.timed_window(
                name,
                composite_runner,
                ticks=ticks,
                warmup=args.composite_warmup,
                chunk=COMPOSITE_CHUNK_TICKS,
                guarded=False,
            )
            record.update(
                {
                    "kind": "composite",
                    "mechanical_copies": 2,
                    "substeps_per_copy": n_sub,
                    "newton_corrections_forced": n_fixed if n_fixed > 0 else None,
                    "newton_corrections_cap": k.MAX_NEWTON_PLAN,
                    "bisection_depth": depth,
                    "bisection_forced": force,
                    "counters": bench.composite_counters(),
                    "composite_state_last": bench.comp.cst.round(6).tolist(),
                }
            )
            variants[name] = record
        # Interleaved A/B repetitions of the adaptive tick with and without the SMT-sibling guard.
        if args.sibling_guard and bench.siblings and args.ab_reps > 0:
            for rep in range(args.ab_reps):
                order = (False, True) if rep % 2 == 0 else (True, False)
                for guarded in order:
                    name = f"ab{rep + 1}_{'guarded' if guarded else 'unguarded'}"

                    def adaptive_runner(row: int, n: int, out: Any, off: int) -> int:
                        return bench.nominal(row, n, False, False, out, off)

                    record = bench.timed_window(
                        name,
                        adaptive_runner,
                        ticks=args.ab_ticks,
                        warmup=args.variant_warmup,
                        chunk=CHUNK_TICKS,
                        guarded=guarded,
                    )
                    record.update({"kind": "sibling_ab", "rep": rep + 1, "counters": bench.nominal_counters()})
                    variants[name] = record
        result["allocations"] = allocation_probe(bench)
        # Busy-wait paced run at 1 kHz, then interleaved guarded/unguarded paced blocks.
        if args.paced_seconds > 0:
            bench.restore()
            paced_runs["paced"] = paced_run(bench, "paced", args.paced_seconds, guarded=False)
        if args.sibling_guard and bench.siblings and args.ab_paced_blocks > 0 and args.ab_paced_seconds > 0:
            for rep in range(args.ab_paced_blocks):
                order = (False, True) if rep % 2 == 0 else (True, False)
                for guarded in order:
                    name = f"paced_ab{rep + 1}_{'guarded' if guarded else 'unguarded'}"
                    bench.restore()
                    paced_runs[name] = paced_run(bench, name, args.ab_paced_seconds, guarded=guarded)
                    paced_runs[name]["rep"] = rep + 1
    finally:
        gc.enable()
    result["timer_read_cost_diagnostic"] = timer_read_cost_diagnostic(k)
    result["variants"] = variants
    result["paced_runs"] = paced_runs
    result["sibling_guard_ab"] = sibling_ab_summary(variants, paced_runs)
    bench.restore()
    result["class_check"] = class_check(bench)
    result["phase_windows_epoch"] = bench.windows
    result["finished_utc"] = utc_now()
    return result


def allocation_probe(bench: CpuBench) -> dict[str, Any]:
    """NRT allocations per call with 0 ticks vs n ticks (the difference is the number of allocations inside ticks)."""
    rtsys = bench.rtsys
    out: dict[str, Any] = {
        "method": "NUMBA_NRT_STATS counters over kernel calls with 0 ticks and with n ticks; the difference is the "
        "number of NRT allocations made inside the ticks"
    }
    bench.restore()

    def probe(label: str, runner: Callable[[int, int], int], calls: int, ticks: int) -> dict[str, Any]:
        s0 = rtsys.get_allocation_stats()
        for _ in range(calls):
            runner(bench.row, 0)
        s1 = rtsys.get_allocation_stats()
        for _ in range(calls):
            bench.row = runner(bench.row, ticks)
        s2 = rtsys.get_allocation_stats()
        empty_calls = {f: getattr(s1, f) - getattr(s0, f) for f in s0._fields}
        full_calls = {f: getattr(s2, f) - getattr(s1, f) for f in s0._fields}
        return {
            "calls": calls,
            "ticks_per_call": ticks,
            f"counts_{calls}_calls_0_ticks": empty_calls,
            f"counts_{calls}_calls_{ticks}_ticks": full_calls,
            "boundary_allocations_per_call": {f: v / calls for f, v in empty_calls.items()},
            "in_kernel_allocations_per_tick": {
                f: (full_calls[f] - empty_calls[f]) / (calls * ticks) for f in s0._fields
            },
            "net_unfreed": {"blocks": s2.alloc - s2.free, "meminfos": s2.mi_alloc - s2.mi_free},
            "zero_steady_state_allocations": all(full_calls[f] == empty_calls[f] for f in s0._fields),
        }

    out["nominal_adaptive"] = probe(
        "nominal", lambda row, n: bench.nominal(row, n, False, False, bench.scratch, 0), 200, CHUNK_TICKS
    )
    out["composite_worst_case"] = probe(
        "composite",
        lambda row, n: bench.composite(
            row, n, 2, bench.k.MAX_NEWTON_PLAN, bench.k.BISECTION_DEPTH_PLAN, True, bench.scratch, 0
        ),
        50,
        COMPOSITE_CHUNK_TICKS,
    )
    out["zero_steady_state_allocations"] = (
        out["nominal_adaptive"]["zero_steady_state_allocations"]
        and out["composite_worst_case"]["zero_steady_state_allocations"]
    )
    return out


def paced_run(bench: CpuBench, name: str, seconds: float, *, guarded: bool) -> dict[str, Any]:
    from benchmarks.spikes.latency_stats import calibrate_tsc, exceedance_runs, summarize_us, tsc_per_ns

    np, k, ks, sce = bench.np, bench.k, bench.ks, bench.sce
    n = round(seconds * 1000)
    start_late = np.ones(n, dtype=np.int64)
    emit_late = np.ones(n, dtype=np.int64)
    start_late[:] = 0
    emit_late[:] = 0
    ratio_est = tsc_per_ns(bench.cal_first, calibrate_tsc(k.read_tsc))
    period = ratio_est * 1e6
    row = bench.row
    guard: SiblingGuard | None = None
    with contextlib.ExitStack() as stack:
        if guarded:
            guard = stack.enter_context(SiblingGuard(k, bench.args.lp, bench.siblings))
        pre = process_snapshot(k.read_tsc, bench.rtsys)
        tsc_start = float(k.read_tsc()) + 0.05e9 * ratio_est
        perf0 = time.perf_counter_ns()
        done = 0
        lp_checks = 0
        wrong_lp = 0
        while done < n:
            m = min(CHUNK_TICKS, n - done)
            row = int(
                k.run_paced(
                    sce.rows, row, m, ks.st, ks.p, ks.off, sce.par, sce.geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit,
                    tsc_start, period, done, start_late, emit_late, done,
                )
            )  # fmt: skip
            lp_checks += 1
            wrong_lp += int(winproc.current_processor_number() != bench.args.lp)
            done += m
        perf1 = time.perf_counter_ns()
        post = process_snapshot(k.read_tsc, bench.rtsys)
    bench.windows[name] = [pre["epoch"], post["epoch"]]
    ratio = tsc_per_ns(bench.cal_first, calibrate_tsc(k.read_tsc))
    emit_ns = emit_late.astype(np.float64) / ratio
    start_ns = start_late.astype(np.float64) / ratio
    compute_us = (emit_ns - start_ns) / 1e3
    misses = emit_ns > LATENESS_THRESHOLD_NS
    miss_idx = np.flatnonzero(misses)
    chunk_first = np.arange(n) % CHUNK_TICKS == 0
    return {
        "rate_hz": 1000,
        "ticks": n,
        "sibling_guard": None if guard is None else guard.describe(),
        "duration_s_perf_counter": (perf1 - perf0) / 1e9,
        "processor_checks": {"checks": lp_checks, "not_on_benchmark_lp": wrong_lp},
        "pacing": "absolute TSC deadlines calibrated against perf_counter_ns; busy-wait on RDTSC inside the kernel",
        "tsc_ticks_per_ns_for_deadlines": ratio_est,
        "tsc_ticks_per_ns_after": ratio,
        "arrival_to_emit_lateness_us": summarize_us(emit_ns / 1e3, thresholds_us=(250.0, 600.0, 1000.0)),
        "arrival_to_start_lateness_us": summarize_us(start_ns / 1e3, thresholds_us=(250.0, 1000.0)),
        "tick_compute_us": summarize_us(compute_us),
        "misses_emit_late_gt_1ms": int(misses.sum()),
        "miss_fraction": float(misses.mean()),
        "miss_runs": exceedance_runs(misses),
        "misses_start_late_gt_1ms": int((start_ns > LATENESS_THRESHOLD_NS).sum()),
        "miss_diagnostics": {
            "first_miss_tick_indices": miss_idx[:200].tolist(),
            "misses_on_first_tick_of_a_chunk": int(np.count_nonzero(misses & chunk_first)),
            "miss_emit_lateness_us": (emit_ns[miss_idx[:200]] / 1e3).round(3).tolist(),
            "miss_start_lateness_us": (start_ns[miss_idx[:200]] / 1e3).round(3).tolist(),
            "chunk_first_tick_start_lateness_us_max": float(start_ns[chunk_first].max() / 1e3),
        },
        "process": snapshot_delta(pre, post),
    }


def sibling_ab_summary(variants: dict[str, Any], paced_runs: dict[str, Any]) -> dict[str, Any]:
    """Pairwise comparison of the interleaved guarded/unguarded windows (diagnostic, never part of the G1 verdict)."""
    pairs = []
    rep = 1
    while f"ab{rep}_guarded" in variants and f"ab{rep}_unguarded" in variants:
        g = variants[f"ab{rep}_guarded"]["tick_compute_us"]
        u = variants[f"ab{rep}_unguarded"]["tick_compute_us"]
        pairs.append(
            {
                "rep": rep,
                "unguarded": {
                    "p50": u["p50"],
                    "p99": u["p99"],
                    "p99_9": u["p99_9"],
                    "max": u["max"],
                    "gt_1000_us": u["exceedances"]["gt_1000_us"]["count"],
                },
                "guarded": {
                    "p50": g["p50"],
                    "p99": g["p99"],
                    "p99_9": g["p99_9"],
                    "max": g["max"],
                    "gt_1000_us": g["exceedances"]["gt_1000_us"]["count"],
                },
            }
        )
        rep += 1
    paced_pairs = []
    rep = 1
    while f"paced_ab{rep}_guarded" in paced_runs and f"paced_ab{rep}_unguarded" in paced_runs:
        g = paced_runs[f"paced_ab{rep}_guarded"]
        u = paced_runs[f"paced_ab{rep}_unguarded"]
        paced_pairs.append(
            {
                "rep": rep,
                "unguarded_misses_gt_1ms": u["misses_emit_late_gt_1ms"],
                "guarded_misses_gt_1ms": g["misses_emit_late_gt_1ms"],
                "unguarded_emit_lateness_p99_9_us": u["arrival_to_emit_lateness_us"]["p99_9"],
                "guarded_emit_lateness_p99_9_us": g["arrival_to_emit_lateness_us"]["p99_9"],
                "ticks_per_block": u["ticks"],
            }
        )
        rep += 1
    us_scale = bool(pairs) and all(
        p["guarded"]["p99"] < p["unguarded"]["p99"] and p["guarded"]["p99_9"] < p["unguarded"]["p99_9"] for p in pairs
    )
    ms_tick = bool(pairs) and all(p["guarded"]["gt_1000_us"] < p["unguarded"]["gt_1000_us"] for p in pairs)
    paced_u = sum(p["unguarded_misses_gt_1ms"] for p in paced_pairs)
    paced_g = sum(p["guarded_misses_gt_1ms"] for p in paced_pairs)
    ms_paced = (
        bool(paced_pairs)
        and paced_u > 0
        and all(p["guarded_misses_gt_1ms"] < p["unguarded_misses_gt_1ms"] for p in paced_pairs)
    )
    return {
        "design": "interleaved A/B (order alternates per repetition) from the same restored state; tick windows use "
        "the adaptive tick; paced blocks use the busy-wait 1 kHz runner",
        "tick_pairs": pairs,
        "paced_pairs": paced_pairs,
        "paced_misses_gt_1ms_total": {"unguarded": paced_u, "guarded": paced_g},
        "guard_lowers_us_scale_p99_and_p99_9_in_every_pair": us_scale,
        "guard_lowers_gt_1ms_tick_count_in_every_pair": ms_tick,
        "guard_lowers_paced_gt_1ms_misses_in_every_pair": ms_paced,
        "claim_scope": "only the us-scale p99/p99.9 tick-compute statistics may be attributed to SMT-sibling "
        "contention, and only when they improve in every pair; the guard is listed as a G10 lateness (> 1 ms) "
        "mitigation only if the paced blocks show fewer > 1 ms misses in every pair",
    }


def class_check(bench: CpuBench) -> dict[str, Any]:
    """Median tick time pinned to the benchmark LP vs a Zen 5c LP (fast, slow, fast) to verify the class by speed."""
    from benchmarks.spikes.latency_stats import calibrate_tsc, tsc_per_ns

    np, args = bench.np, bench.args
    ticks = args.class_ticks
    buffer = np.ones(ticks, dtype=np.uint64)
    out: list[dict[str, Any]] = []
    row = bench.row
    for lp in (args.lp, args.class_check_lp, args.lp):
        winproc.set_process_affinity([lp])
        winproc.set_thread_affinity([lp])
        time.sleep(0.05)
        row = bench.nominal(row, 2000, False, False, buffer, 0)
        on_lp = winproc.current_processor_number()
        row = bench.nominal(row, ticks, False, False, buffer, 0)
        ratio = tsc_per_ns(bench.cal_first, calibrate_tsc(bench.k.read_tsc))
        us = buffer.astype(np.float64) / ratio / 1e3
        out.append(
            {
                "lp": lp,
                "ran_on_lp": on_lp,
                "ticks": ticks,
                "p10_us": float(np.quantile(us, 0.1)),
                "p50_us": float(np.median(us)),
            }
        )
    winproc.set_process_affinity([args.lp])
    winproc.set_thread_affinity([args.lp])
    fast = [r["p50_us"] for r in out if r["lp"] == args.lp]
    slow = [r["p50_us"] for r in out if r["lp"] == args.class_check_lp]
    return {
        "runs": out,
        "zen5c_over_zen5_median_ratio": slow[0] / (sum(fast) / len(fast)),
        "benchmark_lp_faster": slow[0] > max(fast),
    }


# =====================================================================================================================
# cuda phase
# =====================================================================================================================


def run_cuda_phase(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    from benchmarks.spikes import imm_kernel as k
    from benchmarks.spikes import imm_scenario as sc
    from benchmarks.spikes.gpu_guard import GpuLock, NvmlSampler, assess_gpu_run, default_lock_path
    from benchmarks.spikes.latency_stats import summarize_us

    result: dict[str, Any] = {"pid": os.getpid(), "started_utc": utc_now()}
    classification = cpu_sets.classify_logical_processors(cpu_sets.query_cpu_sets(), args.lp)
    core0 = classification["physical_cores"].get("0", [0])
    excluded = {*core0, *classification["benchmark_lp_smt_siblings"]}
    # Main thread on the benchmark LP; driver and runtime threads may use the other Zen 5 LPs (not core 0, not the
    # benchmark core's sibling).
    process_lps = sorted(
        {args.lp, *(lp for lp in classification["logical_processors_by_label"]["zen5"] if lp not in excluded)}
    )
    own_lock: GpuLock | None = None
    if args.gpu_lock_token:
        result["gpu_lock"] = verify_parent_lock(args)
        if not result["gpu_lock"]["held_by_parent"]:
            result["error"] = "GPU lock token passed but the lock is not held by the parent"
            return result
    else:
        own_lock = GpuLock(default_lock_path(), owner="latency-lane", purpose="IMM latency CUDA-graph diagnostic")
        own_lock.acquire()
        result["gpu_lock"] = own_lock.describe()
    sampler = NvmlSampler()
    for _ in range(5):  # state before this process creates a CUDA context (information only)
        sampler.sample("idle_before_context")
        time.sleep(1.0)
    try:
        sce = sc.build_scenario()
        ks = sc.KernelState.allocate()
        ks.initialize(sce.truth_x[-1], sce.par)
        scratch = np.zeros(CHUNK_TICKS, dtype=np.uint64)
        common = (sce.par, sce.geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit)
        row = 0
        for _ in range(args.warmup // CHUNK_TICKS):
            row = int(k.run_timed(sce.rows, row, CHUNK_TICKS, *ks.args(), *common, False, False, scratch, 0))
        st0, p0, off0, row0 = ks.st.copy(), ks.p.copy(), ks.off.copy(), row
        n_eq = args.equivalence_ticks
        eq_buf = np.zeros(n_eq, dtype=np.uint64)
        k.run_timed(sce.rows, row0, n_eq, *ks.args(), *common, True, False, eq_buf, 0)
        reference = {"x": ks.st[: k.NX].copy(), "P": ks.p.copy(), "emit": ks.emit.copy()}
        import torch

        torch.set_num_threads(1)
        result["runtime"] = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch_num_threads": torch.get_num_threads(),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        }
        result["pinning"] = pin_current_process(args.lp, process_lps=process_lps)
        from benchmarks.spikes.imm_torch import TorchTick

        tick_cpu = TorchTick(sce.par, sce.geo, sce.rows, "cpu", torch.float64)
        tick_cpu.load_state(st0, p0, off0, row0)
        cpu_times: list[int] = []
        with torch.no_grad():
            for _ in range(args.torch_cpu_ticks):
                t0 = time.perf_counter_ns()
                tick_cpu.step()
                cpu_times.append(time.perf_counter_ns() - t0)
        result["torch_cpu_eager_float64"] = {
            "tick_us": summarize_us(np.asarray(cpu_times, dtype=np.float64) / 1e3, thresholds_us=(1000.0,)),
            "note": "eager CPU PyTorch, 1 intra-op thread; reference only",
        }
        runs: dict[str, Any] = {}
        for label, dtype in (("float64", torch.float64), ("float32", torch.float32)):
            try:
                runs[label] = cuda_graph_run(
                    args=args,
                    sce=sce,
                    state0=(st0, p0, off0, row0),
                    reference=reference,
                    torch=torch,
                    dtype=dtype,
                    sampler=sampler,
                    label=label,
                    summarize_us=summarize_us,
                )
            except Exception as exc:  # keep the other dtype's result
                runs[label] = {"error": repr(exc)}
        result["runs"] = runs
    finally:
        sampler.sample("after")
        if own_lock is not None:
            result["gpu_lock"]["released"] = own_lock.release()
    result["nvml_samples"] = sampler.samples
    for label, run in result.get("runs", {}).items():
        if "error" in run:
            continue
        idle_label = f"idle_before_timed_{label}"
        own = [s for s in sampler.samples if s["label"] == idle_label or s["label"].startswith(f"timed_{label}")]
        run["assessment"] = assess_gpu_run(own, os.getpid(), idle_label=idle_label, timed_prefix=f"timed_{label}")
    sampler.close()
    result["finished_utc"] = utc_now()
    return result


def cuda_graph_run(
    *,
    args: argparse.Namespace,
    sce: Any,
    state0: tuple[Any, Any, Any, int],
    reference: dict[str, Any],
    torch: Any,
    dtype: Any,
    sampler: Any,
    label: str,
    summarize_us: Any,
) -> dict[str, Any]:
    import numpy as np

    from benchmarks.spikes.imm_torch import TorchTick

    st0, p0, off0, row0 = state0
    tick = TorchTick(sce.par, sce.geo, sce.rows, "cuda:0", dtype)
    tick.load_state(st0, p0, off0, row0)
    side = torch.cuda.Stream()
    t = time.perf_counter()
    with torch.no_grad():
        with torch.cuda.stream(side):
            for _ in range(10):
                tick.step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tick.step()
    torch.cuda.synchronize()
    capture_s = time.perf_counter() - t
    sampler.sample(f"after_capture_{label}")
    tick.load_state(st0, p0, off0, row0)
    for _ in range(args.equivalence_ticks):
        graph.replay()
    torch.cuda.synchronize()
    got = tick.state_numpy()
    equivalence = {}
    for key in ("x", "P", "emit"):
        ref = reference[key]
        diff = np.abs(got[key] - ref)
        equivalence[key] = {
            "max_abs_diff": float(diff.max()),
            "max_rel_diff": float((diff / np.maximum(np.abs(ref), 1e-12)).max()),
        }
    tick.load_state(st0, p0, off0, row0)
    for _ in range(args.cuda_warmup):
        graph.replay()
    torch.cuda.synchronize()
    # Idle baseline immediately before the timed window: this process idle, after capture and warm-up.
    time.sleep(2.0)
    for i in range(args.cuda_idle_samples):
        if i:
            time.sleep(1.0)
        sampler.sample(f"idle_before_timed_{label}")
    times = np.zeros(args.cuda_ticks, dtype=np.int64)
    chunk = 500
    done = 0
    while done < args.cuda_ticks:
        sampler.sample(f"timed_{label}_{done}")
        m = min(chunk, args.cuda_ticks - done)
        for i in range(m):
            t0 = time.perf_counter_ns()
            graph.replay()
            torch.cuda.synchronize()
            times[done + i] = time.perf_counter_ns() - t0
        done += m
    sampler.sample(f"timed_{label}_end")
    host = torch.empty(tick.emit.shape, dtype=dtype, pin_memory=True)
    emit_times = np.zeros(args.cuda_emit_ticks, dtype=np.int64)
    for i in range(args.cuda_emit_ticks):
        t0 = time.perf_counter_ns()
        graph.replay()
        host.copy_(tick.emit, non_blocking=True)
        torch.cuda.synchronize()
        emit_times[i] = time.perf_counter_ns() - t0
    sampler.sample(f"timed_{label}_emit_end")
    return {
        "dtype": label,
        "comparator_status": "diagnostic hand-captured torch.cuda.CUDAGraph of eager ops; not a G10 comparator",
        "capture": {"side_stream_warmup_steps": 10, "capture_s": capture_s},
        "newton_corrections": "always 6 plus a final factorization (branch-free)",
        "equivalence_vs_numba_fixed6": {"ticks": args.equivalence_ticks, **equivalence},
        "warmup_replays": args.cuda_warmup,
        "tick_replay_plus_synchronize_us": summarize_us(times.astype(np.float64) / 1e3, thresholds_us=(250.0, 1000.0)),
        "tick_replay_emit_copy_synchronize_us": summarize_us(
            emit_times.astype(np.float64) / 1e3, thresholds_us=(250.0, 1000.0)
        ),
        "cholesky_failures": int(tick.chol_fail.item()),
    }


def run_kernels_phase(args: argparse.Namespace) -> dict[str, Any]:
    """Count CUDA kernel launches per tick for float64 and float32 (data independent: branch-free, 6 corrections)."""
    import torch

    from benchmarks.spikes import imm_scenario as sc
    from benchmarks.spikes.imm_torch import TorchTick, count_cuda_kernels

    result: dict[str, Any] = {"pid": os.getpid(), "started_utc": utc_now(), "gpu_lock": verify_parent_lock(args)}
    if args.gpu_lock_token and not result["gpu_lock"]["held_by_parent"]:
        result["error"] = "GPU lock token passed but the lock is not held by the parent"
        return result
    scenario = sc.build_scenario(n_rows=8192, laps=2)
    state = sc.KernelState.allocate()
    state.initialize(scenario.truth_x[-1], scenario.par)
    for label, dtype in (("float64", torch.float64), ("float32", torch.float32)):
        tick = TorchTick(scenario.par, scenario.geo, scenario.rows, "cuda:0", dtype)
        tick.load_state(state.st, state.p, state.off, 0)
        result[label] = count_cuda_kernels(tick)
    result["note"] = (
        "counts depend on the code path only (no data-dependent branches); the scenario is a small 8192-row lap; "
        "device time is under profiler overhead and is not a latency measurement"
    )
    result["finished_utc"] = utc_now()
    return result


# =====================================================================================================================
# orchestration
# =====================================================================================================================


def run_child(phase: str, args: argparse.Namespace, workdir: Path) -> dict[str, Any]:
    out = workdir / f"{phase}.json"
    cmd = [sys.executable, "-m", "benchmarks.spikes.imm_latency", "--phase", phase, "--result", str(out)]
    cmd += child_arguments(args)
    env = {**os.environ, **CHILD_ENV}
    t = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t
    if not out.exists():
        return {"error": f"child {phase} exited {proc.returncode}", "stderr_tail": proc.stderr[-4000:], "wall_s": wall}
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    data["child_wall_s"] = wall
    if proc.returncode != 0 and "error" not in data:
        data["error"] = f"child {phase} exited {proc.returncode}"
        data["stderr_tail"] = proc.stderr[-4000:]
    return data


def child_arguments(args: argparse.Namespace) -> list[str]:
    return [
        "--lp", str(args.lp), "--ticks", str(args.ticks), "--warmup", str(args.warmup),
        "--variant-warmup", str(args.variant_warmup), "--paced-seconds", str(args.paced_seconds),
        "--composite-ticks", str(args.composite_ticks), "--composite-warmup", str(args.composite_warmup),
        "--composite-ablation-ticks", str(args.composite_ablation_ticks),
        "--ab-reps", str(args.ab_reps), "--ab-ticks", str(args.ab_ticks),
        "--ab-paced-blocks", str(args.ab_paced_blocks), "--ab-paced-seconds", str(args.ab_paced_seconds),
        "--class-check-lp", str(args.class_check_lp), "--class-ticks", str(args.class_ticks),
        "--cuda-ticks", str(args.cuda_ticks), "--cuda-emit-ticks", str(args.cuda_emit_ticks),
        "--cuda-warmup", str(args.cuda_warmup), "--cuda-idle-samples", str(args.cuda_idle_samples),
        "--equivalence-ticks", str(args.equivalence_ticks), "--torch-cpu-ticks", str(args.torch_cpu_ticks),
        *(["--gpu-lock-token", args.gpu_lock_token] if args.gpu_lock_token else []),
        *(["--skip-kerb"] if args.skip_kerb else []),
        "--sibling-guard" if args.sibling_guard else "--no-sibling-guard",
    ]  # fmt: skip


@contextlib.contextmanager
def monitor_process(path: Path, lp: int) -> Any:
    cmd = [sys.executable, "-m", "benchmarks.spikes.load_monitor", "--out", str(path), "--lp", str(lp)]
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env={**os.environ, **CHILD_ENV})
    try:
        yield proc
    finally:
        path.with_name(path.name + ".stop").write_text("stop", encoding="utf-8")
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def cpu_windows(cpu: dict[str, Any]) -> dict[str, Any]:
    """Every timed CPU window (tick variants and paced runs) with its process delta and guard flag."""
    windows: dict[str, Any] = {}
    for source in ("variants", "paced_runs"):
        records = cpu.get(source)
        if isinstance(records, dict):
            windows.update({name: record for name, record in records.items() if isinstance(name, str)})
    return windows


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def assess_cpu(cpu: dict[str, Any], machine: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered CPU contamination rules to each timed window."""
    from benchmarks.spikes.gpu_guard import gpu_issues_for_cpu_window

    issues: list[str] = []
    per_window: dict[str, Any] = {}
    load_value = cpu.get("load_monitor")
    load = load_value if isinstance(load_value, dict) else {}
    if not isinstance(load_value, dict):
        issues.append("load monitor missing or invalid")
    windows = cpu_windows(cpu)
    if not windows:
        issues.append("no timed CPU windows")
    frequencies: list[float] = []
    for name in windows:
        window = load.get(name)
        state = window.get("cpu_state") if isinstance(window, dict) else None
        effective = state.get("benchmark_lp_effective_mhz") if isinstance(state, dict) else None
        mean = effective.get("mean") if isinstance(effective, dict) else None
        if _finite_number(mean) and mean > 0:
            frequencies.append(float(mean))
    reference_mhz = statistics.median(frequencies) if frequencies else None
    for name, record_value in windows.items():
        entry: dict[str, Any] = {}
        record = record_value if isinstance(record_value, dict) else {}
        if not isinstance(record_value, dict):
            issues.append(f"{name}: timed-window record missing or invalid")
        window_value = load.get(name)
        window = window_value if isinstance(window_value, dict) else {}
        if not isinstance(window_value, dict):
            issues.append(f"{name}: no load-monitor window record")
        process_value = record.get("process") if isinstance(record, dict) else None
        process = process_value if isinstance(process_value, dict) else {}
        if not isinstance(process_value, dict):
            issues.append(f"{name}: process telemetry missing or invalid")
        fraction = process.get("scheduled_fraction_cycles_over_tsc")
        guarded = bool(record.get("sibling_guard"))
        entry.update(
            {
                "scheduled_fraction": fraction,
                "page_faults": process.get("page_faults"),
                "context_switches": process.get("context_switches"),
                "other_lps_mean_pct": window.get("other_lps_mean_pct"),
                "sibling_lps_mean_pct": window.get("sibling_lps_mean_pct"),
                "sibling_occupied_by_guard_thread": guarded,
            }
        )
        if not _finite_number(fraction):
            issues.append(f"{name}: missing or invalid thread scheduled-fraction telemetry")
        elif fraction < MIN_SCHEDULED_FRACTION:
            issues.append(f"{name}: thread scheduled fraction {fraction:.4f} < {MIN_SCHEDULED_FRACTION}")
        other = window.get("other_lps_mean_pct")
        if not _finite_number(other) or other < 0:
            issues.append(f"{name}: missing or invalid other-LP utilization telemetry")
        elif other > QUIET_OTHER_LPS_MEAN_PCT:
            issues.append(f"{name}: other LPs mean utilization {other:.1f} % > {QUIET_OTHER_LPS_MEAN_PCT} %")
        sibling = window.get("sibling_lps_mean_pct")
        if not _finite_number(sibling) or sibling < 0:
            issues.append(f"{name}: missing or invalid SMT-sibling utilization telemetry")
        elif sibling > QUIET_SIBLING_MEAN_PCT and not guarded:
            issues.append(f"{name}: SMT sibling mean utilization {sibling:.1f} % > {QUIET_SIBLING_MEAN_PCT} %")
        checks = record.get("processor_checks")
        if not isinstance(checks, dict):
            issues.append(f"{name}: processor placement checks missing or invalid")
        else:
            n_checks = checks.get("checks")
            off_lp = checks.get("not_on_benchmark_lp")
            if isinstance(n_checks, bool) or not isinstance(n_checks, int) or n_checks <= 0:
                issues.append(f"{name}: no valid processor placement checks recorded")
            if isinstance(off_lp, bool) or not isinstance(off_lp, int) or off_lp < 0:
                issues.append(f"{name}: invalid benchmark-LP placement result")
            elif off_lp:
                issues.append(f"{name}: thread observed off the benchmark LP")
        state_value = window.get("cpu_state")
        state = state_value if isinstance(state_value, dict) else {}
        if not isinstance(state_value, dict):
            issues.append(f"{name}: CPU-state telemetry missing or invalid")
        entry["cpu_state"] = state
        n_samples = state.get("n_samples")
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0:
            issues.append(f"{name}: no valid PDH CPU-state samples")
        limit = state.get("perf_limit_pct_min_all_lps")
        if not _finite_number(limit):
            issues.append(f"{name}: processor performance-limit telemetry missing or invalid")
        elif limit < MIN_PERF_LIMIT_PCT:
            issues.append(
                f"{name}: processor performance limit {limit:.1f} % < {MIN_PERF_LIMIT_PCT} % on LPs "
                f"{state.get('lps_with_perf_limit_below_100')}"
            )
        perf_flags = state.get("samples_with_perf_limit_flags")
        if isinstance(perf_flags, bool) or not isinstance(perf_flags, int) or perf_flags < 0:
            issues.append(f"{name}: performance-limit flag telemetry missing or invalid")
        elif perf_flags:
            issues.append(f"{name}: performance limit flags set in {perf_flags} samples")
        passive = state.get("thermal_zone_passive_limit_pct_min")
        if not _finite_number(passive):
            issues.append(f"{name}: thermal-zone passive-limit telemetry missing or invalid")
        elif passive < MIN_PASSIVE_LIMIT_PCT:
            issues.append(f"{name}: thermal-zone passive limit {passive:.1f} % < {MIN_PASSIVE_LIMIT_PCT} %")
        throttle_reasons = state.get("samples_with_thermal_throttle_reasons")
        if isinstance(throttle_reasons, bool) or not isinstance(throttle_reasons, int) or throttle_reasons < 0:
            issues.append(f"{name}: thermal-zone throttle telemetry missing or invalid")
        elif throttle_reasons:
            issues.append(f"{name}: thermal-zone throttle reasons in {throttle_reasons} samples")
        eff_value = state.get("benchmark_lp_effective_mhz")
        eff = eff_value if isinstance(eff_value, dict) else {}
        mean_mhz = eff.get("mean")
        p05_mhz = eff.get("p05")
        if not _finite_number(mean_mhz) or mean_mhz <= 0 or not _finite_number(p05_mhz) or p05_mhz <= 0:
            issues.append(f"{name}: benchmark-LP effective-frequency telemetry missing or invalid")
        elif reference_mhz:
            entry["benchmark_lp_effective_mhz_p05_over_run_median"] = p05_mhz / reference_mhz
            if p05_mhz < MIN_FREQUENCY_FRACTION_OF_RUN_MEDIAN * reference_mhz:
                issues.append(
                    f"{name}: benchmark LP effective frequency p05 {p05_mhz:.0f} MHz < "
                    f"{MIN_FREQUENCY_FRACTION_OF_RUN_MEDIAN} x run median {reference_mhz:.0f} MHz"
                )
        gpu_value = window.get("gpu")
        gpu = gpu_value if isinstance(gpu_value, dict) else {}
        entry["gpu"] = gpu
        issues.extend(gpu_issues_for_cpu_window(name, gpu))
        per_window[name] = entry
    power = machine.get("power_status") if isinstance(machine, dict) else None
    if not isinstance(power, dict) or power.get("on_ac_power") is not True:
        issues.append("not on AC power")
    return {
        "clean": not issues,
        "issues": issues,
        "per_window": per_window,
        "run_median_benchmark_lp_effective_mhz": reference_mhz,
        "rules": {
            "min_scheduled_fraction": MIN_SCHEDULED_FRACTION,
            "quiet_other_lps_mean_pct": QUIET_OTHER_LPS_MEAN_PCT,
            "quiet_sibling_mean_pct": QUIET_SIBLING_MEAN_PCT,
            "never_off_benchmark_lp": True,
            "ac_power": True,
            "min_processor_performance_limit_pct_all_lps": MIN_PERF_LIMIT_PCT,
            "performance_limit_flags": "all zero",
            "min_thermal_zone_passive_limit_pct": MIN_PASSIVE_LIMIT_PCT,
            "thermal_zone_throttle_reasons": "all zero",
            "benchmark_lp_effective_frequency_p05_min_fraction_of_run_median": MIN_FREQUENCY_FRACTION_OF_RUN_MEDIAN,
            "gpu": "no process other than the display compositor (dwm.exe) above 5 % window-mean NVML per-process "
            "utilization; per-process accounting available",
            "pdh_and_nvml_samples_per_window": ">= 1 (1 s monitor interval)",
        },
    }


def summarize_variant(record: dict[str, Any]) -> dict[str, Any]:
    stats = record["tick_compute_us"]
    return {
        "p50_us": stats["p50"],
        "p99_us": stats["p99"],
        "p99_9_us": stats["p99_9"],
        "max_us": stats["max"],
        "gt_250_us": stats["exceedances"]["gt_250_us"]["count"],
        "ticks": stats["n"],
    }


def verdict(cpu: dict[str, Any], cuda: dict[str, Any] | None, cpu_quality: dict[str, Any]) -> dict[str, Any]:
    variants = cpu.get("variants", {})
    adaptive = variants.get("adaptive")
    if adaptive is None:
        return {"status": "incomplete", "statement": "adaptive CPU variant missing; no G1 latency verdict"}
    nominal = summarize_variant(adaptive)
    meets = nominal["p99_us"] <= G1_P99_TARGET_US
    composite = variants.get("composite_worst_case")
    comp = None if composite is None else summarize_variant(composite)
    comp_meets = None if comp is None else comp["p99_us"] <= G1_P99_TARGET_US
    paced = cpu.get("paced_runs", {}).get("paced")
    allocations = cpu.get("allocations", {})
    out: dict[str, Any] = {
        "g1_target": "shared-covariance IMM tick compute p99 <= 250 us, pinned Zen 5 LP, exclusive window",
        "nominal_prototype_tick": {
            "variant": "adaptive",
            **nominal,
            "meets_p99_le_250_us": meets,
            "margin_factor_target_over_p99_prototype_only": G1_P99_TARGET_US / nominal["p99_us"],
            "scope": "prototype tick (3 scalar updates, <= 6 Newton corrections, no contact, no bisection, no "
            "substeps, no kinematic block, road filters, lookups or event logic); the margin factor applies to this "
            "prototype only and is not a G10 or RM4 margin",
        },
        "composite_worst_case_tick": None
        if comp is None
        else {
            "variant": "composite_worst_case",
            **comp,
            "meets_p99_le_250_us": comp_meets,
            "target_over_p99": G1_P99_TARGET_US / comp["p99_us"],
            "scope": "every planned cost multiplier on every tick: two copies, two substeps each, 8 forced Newton "
            "corrections, forced step-halving depth 3 on every correction, per-hole contact, placeholders at planned "
            "sizes; an upper bound for a kerb-zone tick, not the G10 tick mixture",
        },
        "composite_ablations": {
            name: summarize_variant(variants[name])
            for name in ("composite_no_bisection", "composite_adaptive")
            if name in variants
        },
        "nominal_worst_case_variants_p99_us": {
            name: variants[name]["tick_compute_us"]["p99"] for name in ("fixed6", "kerb2") if name in variants
        },
        "evidence_clean": cpu_quality["clean"],
        "g1_spike_rule_rm4_fallback_adr_indicated": not meets,
        "g10_preview": {
            "nominal_p99_9_le_600_us": nominal["p99_9_us"] <= G10_P99_9_TARGET_US,
            "composite_p99_le_250_us": comp_meets,
            "composite_p99_9_le_600_us": None if comp is None else comp["p99_9_us"] <= G10_P99_9_TARGET_US,
            "zero_steady_state_allocations": allocations.get("zero_steady_state_allocations"),
            "paced_miss_fraction": None if paced is None else paced["miss_fraction"],
            "paced_misses_gt_1ms": None if paced is None else paced["misses_emit_late_gt_1ms"],
            "paced_seconds": None if paced is None else paced["duration_s_perf_counter"],
            "g10_lateness_limit": G10_LATENESS_FRACTION,
            "note": "G10 requires 10 min paced, kerb branching, contact and dense T2 on the real kernel; not claimed",
        },
        "sibling_guard_ab": {
            key: cpu.get("sibling_guard_ab", {}).get(key)
            for key in (
                "guard_lowers_us_scale_p99_and_p99_9_in_every_pair",
                "guard_lowers_gt_1ms_tick_count_in_every_pair",
                "guard_lowers_paced_gt_1ms_misses_in_every_pair",
                "paced_misses_gt_1ms_total",
                "claim_scope",
            )
        },
        "adr_0010_input": "no accepted GPU streaming measurement yet",
    }
    if cuda and "runs" in cuda and "float64" in cuda["runs"] and "error" not in cuda["runs"]["float64"]:
        f64 = cuda["runs"]["float64"]
        out["cuda_graph_diagnostic_float64"] = {
            "p50_us": f64["tick_replay_plus_synchronize_us"]["p50"],
            "p99_us": f64["tick_replay_plus_synchronize_us"]["p99"],
            "accepted_under_rejection_rules": f64["assessment"]["accepted"],
            "status": "diagnostic hand-captured CUDA graph of eager ops; not a G10 comparator, never a device "
            "comparison",
        }
    out["adr_0010_note"] = (
        "The G10 comparators (torch.compile reduce-overhead, ORT CUDA EP with IOBinding) were not run in M1; the "
        "hand-captured CUDA-graph numbers are a diagnostic whatever their acceptance status. The numba CPU kernel "
        "stays the development default, not a measured winner (ADR-0010 Amendment 1)."
    )
    comp_text = (
        ""
        if comp is None
        else (
            f" Composite worst-case tick p99 {comp['p99_us']:.1f} us "
            f"({'meets' if comp_meets else 'does not meet'} 250 us; an upper bound that stacks every planned cost "
            "multiplier on every tick)."
        )
    )
    head = f"Nominal prototype tick p99 {nominal['p99_us']:.1f} us"
    if meets and cpu_quality["clean"]:
        out["statement"] = (
            f"{head} meets the G1 spike target on a clean pinned run; no RM4 fallback ADR is indicated by the G1 "
            f"rule.{comp_text}"
        )
    elif meets:
        out["statement"] = (
            f"{head} meets the G1 spike target, but the run violated pre-registered rules (cpu_quality.issues), so "
            f"the result is provisional; no RM4 fallback ADR is indicated by the G1 rule on this evidence.{comp_text}"
        )
    else:
        out["statement"] = f"{head} misses the G1 target: the G1 rule indicates the RM4 fallback ADR.{comp_text}"
    return out


def write_report(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_all(args: argparse.Namespace, out: Path | None = None) -> dict[str, Any]:
    """Full protocol; the report (with the source manifest) is first written at run start with status ``running``."""
    from benchmarks.spikes.gpu_guard import GpuLock, default_lock_path

    started = utc_now()
    command = "uv run python -m benchmarks.spikes.imm_latency" + (" --quick" if args.quick else "")
    manifest = cpu_sets.source_manifest(command)
    workdir = Path(tempfile.mkdtemp(prefix="adtfs-latency-"))
    report: dict[str, Any] = {
        "report": "spike_imm_latency",
        "schema_version": 2,
        "milestone": "M1",
        "lane": "latency",
        "status": "running",
        "evidence": "synthetic replay scenario (benchmarks/spikes/imm_scenario.py); prototype and composite "
        "worst-case ticks with the planned shapes, not the M4 estimator; machine-level latency evidence only",
        "started_utc": started,
        "command": command,
        "source_manifest": manifest,
        "gate_context": {
            "G1": "Spikes: shared-covariance IMM p99 <= 250 us pinned, measured in an exclusive window (else RM4 ADR; "
            "ADR-0010) (docs/validation_gates.md)",
            "G10": "p99 <= 250 us, p99.9 <= 600 us, paced 10 min lateness > 1 ms <= 1e-5, 0 allocations; CUDA "
            "comparators reported; GPU runs rejected on slowdown reasons (preview only)",
            "ADR": "ADR-0001 (fallback to RM4 if the spike misses), ADR-0010 (streaming device by measurement, "
            "Amendment 1), orchestrator decision D12 (exclusive-window re-run)",
        },
        "protocol": {
            "benchmark_lp": args.lp,
            "ticks_per_nominal_variant": args.ticks,
            "composite_ticks": args.composite_ticks,
            "composite_ablation_ticks": args.composite_ablation_ticks,
            "global_warmup_ticks": args.warmup,
            "variant_warmup_ticks": args.variant_warmup,
            "composite_warmup_ticks": args.composite_warmup,
            "chunk_ticks": {"nominal": CHUNK_TICKS, "composite": COMPOSITE_CHUNK_TICKS},
            "paced_seconds": args.paced_seconds,
            "sibling_ab": {
                "tick_reps": args.ab_reps,
                "ticks_per_window": args.ab_ticks,
                "paced_blocks": args.ab_paced_blocks,
                "paced_seconds_per_window": args.ab_paced_seconds,
            },
            "timed_window_per_tick_timer": ("QueryPerformanceCounter on Windows; RDTSCP fallback elsewhere"),
            "percentiles": (
                "numpy.quantile linear interpolation on per-tick counter deltas; Windows QPC is converted "
                "using QueryPerformanceFrequency"
            ),
            "g1_p99_target_us": G1_P99_TARGET_US,
            "lateness_threshold_ns": LATENESS_THRESHOLD_NS,
            "child_env": CHILD_ENV,
            "monitor_lp": args.monitor_lp,
            "class_check_lp": args.class_check_lp,
            "gpu_lock": "held by this orchestrator for the whole run (jit, cpu, cuda and kernel-count children "
            "verify the token)",
            "wait_quiet_s": args.wait_quiet_s,
            "quick": args.quick,
            "skip_cuda": args.skip_cuda,
            "skip_kernel_count": args.skip_kernel_count,
            "effective_arguments": {
                name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items()
                if name != "gpu_lock_token"
            },
        },
    }
    write_report(out, report)
    lock = GpuLock(
        default_lock_path(),
        owner="latency-lane",
        purpose="M1 IMM latency spike, exclusive window (jit, cpu, cuda, kernel count)",
    )
    lock.acquire()
    report["gpu_lock"] = lock.describe()
    args.gpu_lock_token = lock.token
    try:
        report["quiet_wait"] = (
            cpu_sets.wait_for_quiet(max_wait_s=args.wait_quiet_s, threshold_pct=QUIET_OTHER_LPS_MEAN_PCT)
            if args.wait_quiet_s > 0
            else None
        )
        if args.wait_quiet_s > 0 and not quiet_wait_passed(report["quiet_wait"]):
            mark_blocked_nonquiet(report, manifest)
            shutil.rmtree(workdir, ignore_errors=True)
            write_report(out, report)
            return report
        report["machine_state_before"] = cpu_sets.snapshot_machine_state(benchmark_lp=args.lp, load_seconds=5.0)
        report["jit"] = run_child("jit", args, workdir)
        classification = report["machine_state_before"]["classification"]
        siblings = classification["benchmark_lp_smt_siblings"]
        monitor_path = workdir / "load.jsonl"
        with monitor_process(monitor_path, args.monitor_lp):
            time.sleep(3.0)
            cpu = run_child("cpu", args, workdir)
            cuda = None if args.skip_cuda else run_child("cuda", args, workdir)
        if cuda is not None and "error" not in cuda and not args.skip_kernel_count:
            cuda["kernel_count_probe"] = run_child("kernels", args, workdir)
        windows = {name: (w[0], w[1]) for name, w in cpu.get("phase_windows_epoch", {}).items()}
        cuda_pids: tuple[int, ...] = ()
        if cuda and "started_utc" in cuda and "finished_utc" in cuda:
            windows["cuda_phase"] = (
                datetime.fromisoformat(cuda["started_utc"]).timestamp(),
                datetime.fromisoformat(cuda["finished_utc"]).timestamp(),
            )
            cuda_pids = (int(cuda["pid"]),)
        if monitor_path.exists():
            cpu["load_monitor"] = load_monitor.summarize(
                monitor_path, windows, args.lp, siblings, own_gpu_pids=cuda_pids
            )
        report["cpu"] = cpu
        report["cuda"] = cuda if cuda is not None else {"skipped": True}
        report["machine_state_after"] = {
            "captured_utc": utc_now(),
            "power_status": cpu_sets.power_status(),
            "timer": cpu_sets.timer_resolution(),
            "gpu": cpu_sets.gpu_snapshot(),
            "heavy_processes": cpu_sets.heavy_process_inventory(5.0),
            "gpu_processes": cpu_sets.gpu_process_inventory(),
        }
    finally:
        report["gpu_lock"]["released"] = lock.release()
        report["gpu_lock"]["released_utc"] = utc_now()
    quality = (
        assess_cpu(cpu, report["machine_state_before"])
        if "variants" in cpu
        else {"clean": False, "issues": ["cpu phase failed"]}
    )
    report["cpu_quality"] = quality
    report["verdict"] = verdict(cpu, cuda, quality) if "variants" in cpu else {"status": "cpu phase failed"}
    failed = [name for name, part in (("jit", report["jit"]), ("cpu", cpu), ("cuda", cuda)) if part and "error" in part]
    report["status"] = "partial" if failed else ("complete" if quality["clean"] else "complete_contaminated")
    report["failed_phases"] = failed
    report["source_manifest_check_at_end"] = cpu_sets.compare_manifests(
        manifest, cpu_sets.source_manifest("end-of-run check")
    )
    report["finished_utc"] = utc_now()
    shutil.rmtree(workdir, ignore_errors=True)
    return report


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["all", "jit", "cpu", "cuda", "kernels"], default="all")
    parser.add_argument("--result", type=Path, help="child phases: where to write the phase result JSON")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="small sizes for a smoke run (not evidence)")
    parser.add_argument("--lp", type=int, default=2)
    parser.add_argument("--ticks", type=int, default=1_000_000)
    parser.add_argument("--warmup", type=int, default=50_000)
    parser.add_argument("--variant-warmup", type=int, default=10_000)
    parser.add_argument("--paced-seconds", type=float, default=120.0)
    parser.add_argument("--composite-ticks", type=int, default=1_000_000)
    parser.add_argument("--composite-warmup", type=int, default=2_000)
    parser.add_argument("--composite-ablation-ticks", type=int, default=200_000)
    parser.add_argument("--ab-reps", type=int, default=3)
    parser.add_argument("--ab-ticks", type=int, default=200_000)
    parser.add_argument("--ab-paced-blocks", type=int, default=2)
    parser.add_argument("--ab-paced-seconds", type=float, default=30.0)
    parser.add_argument("--class-check-lp", type=int, default=10)
    parser.add_argument("--class-ticks", type=int, default=20_000)
    parser.add_argument("--monitor-lp", type=int, default=19)
    parser.add_argument("--cuda-ticks", type=int, default=10_000)
    parser.add_argument("--cuda-emit-ticks", type=int, default=2_000)
    parser.add_argument("--cuda-warmup", type=int, default=500)
    parser.add_argument("--cuda-idle-samples", type=int, default=3)
    parser.add_argument("--equivalence-ticks", type=int, default=1_000)
    parser.add_argument("--torch-cpu-ticks", type=int, default=200)
    parser.add_argument("--gpu-lock-token", default=None, help="child phases: token of the lock held by the parent")
    parser.add_argument("--wait-quiet-s", type=float, default=0.0, help="bounded wait for a quiet machine (seconds)")
    parser.add_argument("--skip-cuda", action="store_true")
    parser.add_argument("--skip-kernel-count", action="store_true")
    parser.add_argument("--skip-kerb", action="store_true")
    parser.add_argument(
        "--sibling-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add the interleaved A/B diagnostic windows with PAUSE-spinning guard threads on the SMT sibling",
    )
    args = parser.parse_args(argv)
    if args.quick:
        args.ticks, args.warmup, args.variant_warmup = 20_000, 10_000, 2_000
        args.composite_ticks, args.composite_warmup, args.composite_ablation_ticks = 2_000, 200, 500
        args.ab_reps, args.ab_ticks, args.ab_paced_blocks, args.ab_paced_seconds = 1, 5_000, 1, 1.0
        args.paced_seconds, args.class_ticks = 3.0, 2_000
        args.cuda_ticks, args.cuda_emit_ticks, args.cuda_warmup, args.cuda_idle_samples = 200, 50, 20, 2
        args.equivalence_ticks, args.torch_cpu_ticks = 50, 10
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.phase != "all":
        try:
            if args.phase == "jit":
                data = run_jit_phase(args)
            elif args.phase == "cpu":
                data = run_cpu_phase(args)
            elif args.phase == "kernels":
                data = run_kernels_phase(args)
            else:
                data = run_cuda_phase(args)
        except Exception as exc:  # report the failure instead of losing the phase silently
            import traceback

            data = {"error": repr(exc), "traceback": traceback.format_exc()[-4000:]}
        if args.result is None:
            print(json.dumps(data, indent=2))
        else:
            args.result.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return 0 if "error" not in data else 1
    out = args.out if args.out is not None else (None if args.quick else REPORT_PATH)
    report = run_all(args, out)
    if out is not None:
        write_report(out, report)
        print(f"wrote {out}")
    print(json.dumps(report.get("verdict", {}), indent=2))
    print(f"status: {report['status']}; cpu_quality issues: {report.get('cpu_quality', {}).get('issues')}")
    return 0 if not report.get("failed_phases") else 1


if __name__ == "__main__":
    raise SystemExit(main())
