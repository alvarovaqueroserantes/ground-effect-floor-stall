"""Machine-state monitor run as a separate process pinned away from the benchmark core.

Writes one JSON line per sample (UTC epoch seconds) with:

- per-LP utilization (psutil) and, every ``--top-every`` samples, the top processes by CPU (names only, one PDH
  ``\\Process(*)`` query);
- per-LP effective frequency, performance limits and ACPI thermal-zone throttling state (``benchmarks.pdh``);
- NVML device state and per-process GPU utilization (``benchmarks.spikes.gpu_guard.NvmlSampler``);
- ``collect_s``, the time the sample took.

Samples follow a fixed 1 s schedule; slots missed while a sample was late are skipped, not replayed. It stops when
``<out>.stop`` exists or after ``--max-seconds``. PDH rate counters and NVML utilization are averages over the
preceding sample interval, so a window's first sample can include up to one interval before the window started.

Usage (started by ``benchmarks.spikes.imm_latency``):
``python -m benchmarks.spikes.load_monitor --out load.jsonl --lp 19``
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import psutil

from benchmarks import pdh, winproc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lp", type=int, default=19)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--top-every", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=7200.0)
    parser.add_argument("--no-gpu", action="store_true", help="skip NVML sampling")
    parser.add_argument("--priority", choices=["below_normal", "normal"], default="normal")
    args = parser.parse_args(argv)
    stop_file = args.out.with_name(args.out.name + ".stop")
    winproc.set_process_affinity([args.lp])
    # NORMAL (not BELOW_NORMAL): a below-normal monitor on a loaded Zen 5c LP was starved for seconds in a smoke run;
    # it stays off the benchmark core and below the benchmark's HIGH class.
    winproc.set_priority_class(args.priority)
    n_lp = psutil.cpu_count(logical=True) or 1
    cpu_state: pdh.CpuStateSampler | None
    top: pdh.ProcessCpuSampler | None
    try:
        cpu_state = pdh.CpuStateSampler(n_lp)
    except OSError:
        cpu_state = None
    try:
        top = pdh.ProcessCpuSampler()
    except OSError:
        top = None
    nvml: Any = None
    if not args.no_gpu:
        try:
            from benchmarks.spikes.gpu_guard import NvmlSampler

            nvml = NvmlSampler()
        except Exception:
            nvml = None
    psutil.cpu_percent(None, percpu=True)
    started = time.monotonic()
    slot = 0
    count = 0
    with args.out.open("w", encoding="utf-8") as handle:
        while not stop_file.exists() and time.monotonic() - started < args.max_seconds:
            slot = max(slot + 1, math.ceil((time.monotonic() - started) / args.interval))
            time.sleep(max(0.0, started + slot * args.interval - time.monotonic()))
            t_collect = time.monotonic()
            entry: dict[str, Any] = {"t_epoch": time.time(), "per_lp": psutil.cpu_percent(None, percpu=True)}
            entry["cpu_state"] = {"error": "PDH unavailable"} if cpu_state is None else cpu_state.sample()
            if nvml is not None:
                try:
                    entry["gpu"] = nvml.sample("monitor", keep=False)
                except Exception as exc:
                    entry["gpu"] = {"error": type(exc).__name__}
            count += 1
            if top is not None and count % args.top_every == 0:
                entry["top"] = top.sample(6)
            entry["collect_s"] = round(time.monotonic() - t_collect, 4)
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
    for closer in (cpu_state, top, nvml):
        if closer is not None:
            closer.close()
    return 0


def summarize(
    path: Path,
    windows: dict[str, tuple[float, float]],
    benchmark_lp: int,
    sibling_lps: list[int],
    *,
    own_gpu_pids: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Per phase window (epoch seconds): utilization of the benchmark LP, its siblings and all other LPs, CPU
    frequency and throttling state, and GPU state."""
    from benchmarks.spikes.gpu_guard import summarize_gpu_window

    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    collect = [float(s["collect_s"]) for s in samples if "collect_s" in s]
    out: dict[str, Any] = {
        "n_samples": len(samples),
        "collect_s_max": max(collect) if collect else None,
        "max_gap_between_samples_s": max(
            (b["t_epoch"] - a["t_epoch"] for a, b in itertools.pairwise(samples)), default=None
        ),
    }
    for name, (t0, t1) in windows.items():
        inside = [s for s in samples if t0 <= s["t_epoch"] <= t1]
        if not inside:
            out[name] = {"n_samples": 0}
            continue
        n_lp = len(inside[0]["per_lp"])
        others = [lp for lp in range(n_lp) if lp != benchmark_lp and lp not in sibling_lps]

        def _mean(lps: list[int], rows: list[dict[str, Any]] = inside) -> float:
            return float(sum(sum(r["per_lp"][lp] for lp in lps) / len(lps) for r in rows) / len(rows))

        tops: dict[str, list[float]] = {}
        for s in inside:
            for item in s.get("top", []):
                tops.setdefault(item["name"], []).append(item["cpu_pct"])
        top_mean = sorted(((sum(v) / len(v), n) for n, v in tops.items()), reverse=True)[:6]
        out[name] = {
            "n_samples": len(inside),
            "benchmark_lp_mean_pct": _mean([benchmark_lp]),
            "sibling_lps_mean_pct": _mean(sibling_lps) if sibling_lps else None,
            "sibling_lps_max_pct": max(max(r["per_lp"][lp] for lp in sibling_lps) for r in inside)
            if sibling_lps
            else None,
            "other_lps_mean_pct": _mean(others),
            "top_processes_mean_cpu_pct_of_one_lp": [{"name": n, "cpu_pct": round(v, 1)} for v, n in top_mean],
            "cpu_state": pdh.summarize_cpu_state([s["cpu_state"] for s in inside if "cpu_state" in s], benchmark_lp),
            "gpu": summarize_gpu_window([s["gpu"] for s in inside if "gpu" in s], own_gpu_pids),
        }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
