"""Exploratory compiled CUDA-graph IMM tick; never counts as G1/G10 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.spikes import imm_kernel as k
from benchmarks.spikes import imm_scenario as sc
from benchmarks.spikes.gpu_guard import GpuLock, NvmlSampler, default_lock_path


def max_abs(got: dict, reference: dict) -> dict[str, float]:
    return {name: float(np.max(np.abs(got[name] - reference[name]))) for name in ("x", "P", "emit")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("validation/reports/spike_imm_compile_probe.json"))
    parser.add_argument("--timed-ticks", type=int, default=1000)
    parser.add_argument("--baseline-cholesky", action="store_true", help="use torch.linalg.cholesky_ex for the A/B run")
    parser.add_argument("--solver", choices=("gauss-jordan", "lu"), default="gauss-jordan")
    args = parser.parse_args()
    if args.timed_ticks < 2:
        parser.error("--timed-ticks must be at least 2")
    if os.name == "nt" and not sys.flags.utf8_mode:
        parser.error("on Windows, launch with `uv run python -X utf8 -m benchmarks.spikes.imm_compile_probe`")

    # Short Windows paths avoid MAX_PATH failures in Inductor's generated filenames.
    cache_root = Path.home() / ".adtfs-cache"
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "ti"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "ic"))
    import torch
    import torch._inductor.config
    import triton

    from benchmarks.spikes.imm_torch import TorchTick
    from benchmarks.spikes.imm_triton_linalg import (
        fixed14_inverse_solve,
        fixed14_ldlt_status,
        fixed14_schur_lu_solve,
        fixed14_schur_solve,
        fused_imm_weighted_grams,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    lock = GpuLock(default_lock_path(), owner="latency-lane", purpose="experimental compiled IMM tick")
    lock.acquire()
    sampler = NvmlSampler()
    report = {
        "report": "spike_imm_compile_probe",
        "status": "exploratory",
        "gate_evidence": False,
        "g10_comparator_accepted": False,
        "timing_acceptance": "exploratory_only",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "dtype": "float64",
        "positive_definiteness_check": "torch.linalg.cholesky_ex" if args.baseline_cholesky else "fixed14_ldlt_status",
        "schur_solver": args.solver,
        "python_utf8_mode": bool(sys.flags.utf8_mode),
        "method": "torch.compile(mode='reduce-overhead', fullgraph=True) plus manual CUDAGraph capture",
        "timing_scope": "host graph.replay() plus torch.cuda.synchronize() per tick",
        "limitations": [
            "prototype tick, not the M4 estimator or a complete G10 runtime",
            "50-tick equivalence only; no G4 equivalence verdict",
            "uncontrolled host load and 1000-tick diagnostic do not meet G1/G10 protocol",
            "NVML slowdown reasons invalidate GPU timing for G10 under the gate policy",
            "private PyTorch static-launcher workaround; not a supported production setting",
        ],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu_lock": lock.describe(),
    }
    try:
        # Experimental workaround for PyTorch 2.8's Windows C-long stream-handle overflow.
        torch._inductor.config.use_static_cuda_launcher = False
        sampler.sample("before")
        scenario = sc.build_scenario(n_rows=64, laps=1)
        state = sc.KernelState.allocate()
        state.initialize(scenario.truth_x[-1], scenario.par)
        st0, p0, off0 = state.st.copy(), state.p.copy(), state.off.copy()
        common = (scenario.par, scenario.geo, state.vec, state.mat, state.piv, state.cnt, state.emit)
        scratch = np.zeros(50, dtype=np.uint64)
        k.run_timed(scenario.rows, 0, 50, *state.args(), *common, True, False, scratch, 0)
        numba_reference = {"x": state.st[: k.NX].copy(), "P": state.p.copy(), "emit": state.emit.copy()}

        eager = TorchTick(scenario.par, scenario.geo, scenario.rows, "cuda:0", torch.float64)
        eager.load_state(st0, p0, off0, 0)
        with torch.no_grad():
            for _ in range(50):
                eager.step()
        torch.cuda.synchronize()
        eager_reference = eager.state_numpy()

        tick = TorchTick(scenario.par, scenario.geo, scenario.rows, "cuda:0", torch.float64)
        tick.load_state(st0, p0, off0, 0)
        tick.triton_solve = fixed14_schur_solve if args.solver == "gauss-jordan" else fixed14_schur_lu_solve
        tick.triton_inverse = fixed14_inverse_solve
        if not args.baseline_cholesky:
            tick.triton_cholesky = fixed14_ldlt_status
        tick.fused_gram = fused_imm_weighted_grams
        compiled = torch.compile(tick.step, mode="reduce-overhead", fullgraph=True)
        started = time.perf_counter()
        with torch.no_grad():
            compiled()
            torch.cuda.synchronize()
            report["first_call_seconds"] = time.perf_counter() - started
            tick.load_state(st0, p0, off0, 0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                compiled()
            tick.load_state(st0, p0, off0, 0)
            for _ in range(50):
                graph.replay()
            torch.cuda.synchronize()
            got = tick.state_numpy()
            report["max_abs_compiled_vs_eager"] = max_abs(got, eager_reference)
            report["max_abs_compiled_vs_numba"] = max_abs(got, numba_reference)
            report["fused_solver_failures"] = int(tick.linalg_fail.item())
            report["fused_cholesky_failures"] = None if args.baseline_cholesky else int(tick.chol_fail.item())
            for _ in range(10):
                graph.replay()
            torch.cuda.synchronize()
            sampler.sample("before_timed")
            times = np.empty(args.timed_ticks, dtype=np.float64)
            for i in range(args.timed_ticks):
                begin = time.perf_counter_ns()
                graph.replay()
                torch.cuda.synchronize()
                times[i] = (time.perf_counter_ns() - begin) / 1000.0
            sampler.sample("after_timed")
            from torch.autograd import DeviceType
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                graph.replay()
                torch.cuda.synchronize()
            cuda_events = [event for event in prof.events() if event.device_type == DeviceType.CUDA]
            report["profiled_cuda_events_per_replay"] = len(cuda_events)
            report["top_cuda_event_names"] = Counter(event.name for event in cuda_events).most_common(20)
            device_totals: dict[str, float] = {}
            device_counts: Counter[str] = Counter()
            for event in cuda_events:
                device_totals[event.name] = device_totals.get(event.name, 0.0) + float(event.self_device_time_total)
                device_counts[event.name] += 1
            report["top_cuda_event_device_time_us"] = sorted(
                (
                    {"name": name, "count": count, "total_us": device_totals[name]}
                    for name, count in device_counts.items()
                ),
                key=lambda item: item["total_us"],
                reverse=True,
            )[:20]
        report["timing_us"] = {
            "n": args.timed_ticks,
            "p50": float(np.quantile(times, 0.5)),
            "p99": float(np.quantile(times, 0.99)),
            "min": float(np.min(times)),
            "max": float(np.max(times)),
        }
        device_starts = [torch.cuda.Event(enable_timing=True) for _ in range(1024)]
        device_ends = [torch.cuda.Event(enable_timing=True) for _ in range(1024)]
        for start_event, end_event in zip(device_starts, device_ends, strict=True):
            start_event.record()
            graph.replay()
            end_event.record()
        torch.cuda.synchronize()
        device_times = np.asarray(
            [start.elapsed_time(end) * 1000.0 for start, end in zip(device_starts, device_ends, strict=True)]
        )
        report["device_timing_us_no_per_tick_host_sync"] = {
            "n": len(device_times),
            "p50": float(np.quantile(device_times, 0.5)),
            "p99": float(np.quantile(device_times, 0.99)),
        }
        report["nvml_samples"] = sampler.samples
        report["nvml_slowdown_reasons"] = sorted(
            {reason for sample in sampler.samples for reason in sample.get("reasons", [])}
        )
        if report["nvml_slowdown_reasons"]:
            report["timing_acceptance"] = "rejected_nvml_slowdown_reason"
    finally:
        sampler.close()
        report["gpu_lock"]["released"] = lock.release()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "timing_us", "max_abs_compiled_vs_eager", "gpu_lock")}))


if __name__ == "__main__":
    main()
