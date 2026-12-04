"""Sub-task 2: XLB 0.3.1 with JAX CUDA 12 in WSL2 Ubuntu, driven from Windows, run to a steady-state criterion.

Steps:

1. record the WSL version, the distro and ``wsl -d Ubuntu -- nvidia-smi`` (GPU visibility), plus the recorded venv setup
   and ``warp-lang`` compatibility pin (no network: the Warp release evidence is carried from the previous section);
2. under the exclusive GPU lock with NVML and host CPU load sampled every second, run ``wsl/xlb_cavity_smoke.py`` once
   per entry of ``--plan``. Every run iterates to the residual criterion of the native Warp solver (max velocity change
   per step over K = 2000 steps, divided by u_lid, below 2e-9 for three consecutive checks) or stops at its step cap
   (200,000 steps on 129², 100,000 on 33²) or wall-clock cap (600 s). The whole XLB GPU phase is capped at 30 min.
   XLB stores unshifted FP32 populations, so its residual can stall at a round-off floor above 2e-9: a run that stops at
   its step cap with a final residual of at most 1e-8 is compared as "at the float32 residual floor", and any run that
   misses the criterion makes the section inconclusive. Echo runs are short (4,000 steps) and only echo;
3. compare the steady fields: repeatability per backend and variant, JAX versus Warp, JAX variants with deterministic
   XLA GPU ops and TF32 disabled (together: ``deterministic``; separately: ``detops``, ``tf32off``), and both backends
   on a small grid (n = 33) on the GPU and with the GPU hidden (CPU), which separates backend code paths from GPU
   kernels; echo checks confirm the omega, lid velocity and Reynolds number that the steppers received;
4. copy the run records to ``ADTFS_DATA_ROOT/cfd/smoke/xlb/steady`` with provenance sidecars and write the ``xlb_wsl2``
   report section. The earlier fixed-step runs (20,010 and 60,010 steps, not converged) stay as a labelled transient
   history block.

``--append`` keeps the runs of the existing section and adds the runs of ``--plan``; ``--recompute-only`` recomputes the
comparisons, checks and status from the recorded runs without GPU work. Earlier invocations (including their source
manifests) are listed under ``invocations``.

Usage: ``uv run python spikes/cfd_smoke/scripts/run_xlb_wsl.py [--help]``
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from cfd_smoke.artifacts import smoke_root, write_generated_sidecar
from cfd_smoke.gpu_guard import (
    GpuLock,
    NvmlMonitor,
    PynvmlReader,
    ThrottleTracker,
    assess_window,
    psutil_cpu_sampler,
    samples_between,
)
from cfd_smoke.report import REPO_ROOT, check, load_report, update_section, utc_now
from cfd_smoke.toolinfo import wsl_version

from adtfs.core.config import get_settings

SCRIPT = "spikes/cfd_smoke/scripts/run_xlb_wsl.py"
DISTRO = "Ubuntu"
WORK = PurePosixPath(os.environ.get("ADTFS_XLB_ROOT", "/tmp/adtfs-xlb"))
VARIANT_ENV: dict[str, list[str]] = {
    "default": [],
    "deterministic": ["XLA_FLAGS=--xla_gpu_deterministic_ops=true", "NVIDIA_TF32_OVERRIDE=0"],
    "cpu": ["CUDA_VISIBLE_DEVICES="],
    "tf32off": ["NVIDIA_TF32_OVERRIDE=0"],
    "detops": ["XLA_FLAGS=--xla_gpu_deterministic_ops=true"],
}
DEFAULT_PLAN = [
    "warp:default:echo:s4000",
    "jax:default:echo:s4000",
    "warp:default",
    "warp:default",
    "jax:default",
    "jax:default",
    "jax:default",
    "jax:deterministic",
    "warp:default:n33:s100000",
    "jax:default:n33:s100000",
    "warp:cpu:n33:s100000",
    "jax:cpu:n33:s100000",
]
RESIDUAL_FLOOR_LIMIT = 1e-8  # a run capped by steps with a final residual at or below this is compared at its floor
REPEAT_TOLERANCE = 1e-6  # max |delta u| / u_lid between identical runs (ADR-0014 repeatability wording: 1e-6)
AGREEMENT_TOLERANCE = 0.02  # diagnostic: relative gap of centreline u_min and max |delta u| / u_lid between backends


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--plan",
        nargs="+",
        default=DEFAULT_PLAN,
        help="backend:variant[:echo][:nNNN][:sSTEPS] entries (variant cpu hides the GPU)",
    )
    parser.add_argument("--n", type=int, default=129)
    parser.add_argument("--max-steps", type=int, default=200_000)
    parser.add_argument("--tolerance", type=float, default=2e-9)
    parser.add_argument("--check-interval", type=int, default=2000)
    parser.add_argument("--run-wall-s", type=float, default=600.0)
    parser.add_argument("--phase-wall-s", type=float, default=1800.0)
    parser.add_argument("--idle-window-s", type=float, default=3.0)
    parser.add_argument("--sample-s", type=float, default=1.0)
    parser.add_argument("--cooldown-s", type=float, default=600.0)
    parser.add_argument("--lock-timeout-s", type=float, default=3600.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--append",
        action="store_true",
        help="keep the runs of the existing section, run --plan in addition and recompute all comparisons",
    )
    mode.add_argument(
        "--recompute-only",
        action="store_true",
        help="no GPU work: recompute comparisons, checks and status from the runs of the existing section",
    )
    return parser.parse_args()


def wsl_path(path: Path) -> str:
    """Windows path under C: to its /mnt/c form."""
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    return f"/mnt/{drive}/" + "/".join(resolved.parts[1:])


def wsl(args: list[str], timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    """Run a program inside the distro without a login shell (no host-side argument re-parsing)."""
    return subprocess.run(
        ["wsl.exe", "-d", DISTRO, "--exec", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def wsl_shell(args: list[str], timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    """Run ``wsl -d <distro> -- <args>`` through the distro's default shell (arguments must be shell-safe)."""
    return subprocess.run(
        ["wsl.exe", "-d", DISTRO, "--", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def download_megabytes(pip_log: str) -> float:
    total = 0.0
    for size, unit in re.findall(r"Downloading \S+ \(([0-9.]+) (kB|MB|GB)\)", pip_log):
        total += float(size) * {"kB": 1e-3, "MB": 1.0, "GB": 1e3}[unit]
    return total


def parse_plan(
    entries: list[str],
    default_n: int = 129,
    default_steps: int = 200_000,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """``backend:variant[:echo][:nNNN][:sSTEPS]`` entries to run descriptors with a unique key per entry.

    ``existing`` runs (from an earlier invocation that is being extended) seed the per-group run counters.
    """
    runs = []
    counters: dict[str, int] = {}
    for run in existing or []:
        counters[run["group"]] = counters.get(run["group"], 0) + 1
    for entry in entries:
        parts = entry.split(":")
        if len(parts) < 2 or parts[0] not in {"jax", "warp"} or parts[1] not in VARIANT_ENV:
            raise ValueError(f"bad plan entry {entry!r}; expected backend:variant[:echo][:nNNN][:sSTEPS]")
        echo = False
        n = default_n
        steps = default_steps
        for option in parts[2:]:
            if option == "echo":
                echo = True
            elif option.startswith("n") and option[1:].isdigit():
                n = int(option[1:])
            elif option.startswith("s") and option[1:].isdigit():
                steps = int(option[1:])
            else:
                raise ValueError(f"bad plan entry {entry!r}; options are 'echo', 'nNNN' and 'sSTEPS'")
        group = f"{parts[0]}_{parts[1]}" + ("" if n == default_n else f"_n{n}") + ("_echo" if echo else "")
        index = counters.get(group, 0)
        counters[group] = index + 1
        runs.append(
            {
                "backend": parts[0],
                "variant": parts[1],
                "echo_run": echo,
                "n": n,
                "max_steps": steps,
                "group": group,
                "key": f"{group}_run{index}",
            }
        )
    return runs


def is_echo_run(run: dict[str, Any]) -> bool:
    """Echo-only runs; records written before the flag was renamed are recognised by their group suffix."""
    return bool(run["echo_run"]) if "echo_run" in run else str(run.get("group", "")).endswith("_echo")


def comparison_basis(run: dict[str, Any]) -> str:
    """How a run's final field may be used: ``criterion``, ``float32_residual_floor`` or ``unusable``."""
    convergence = run.get("convergence") or {}
    if convergence.get("converged"):
        return "criterion"
    residual = convergence.get("final_residual")
    if (
        not is_echo_run(run)
        and convergence.get("stop_reason") == "max_steps"
        and residual is not None
        and residual <= RESIDUAL_FLOOR_LIMIT
    ):
        return "float32_residual_floor"
    return "unusable"


def field_difference(a: dict[str, Any], b: dict[str, Any], u_lid: float) -> dict[str, float]:
    """Max absolute differences of two steady fields in units of u_lid (velocity) and absolute (density)."""
    return {
        "max_abs_dux_over_u_lid": float(np.max(np.abs(a["ux"] - b["ux"]))) / u_lid,
        "max_abs_duy_over_u_lid": float(np.max(np.abs(a["uy"] - b["uy"]))) / u_lid,
        "max_abs_drho": float(np.max(np.abs(a["rho"] - b["rho"]))),
    }


def max_velocity_difference(diff: dict[str, float]) -> float:
    return max(diff["max_abs_dux_over_u_lid"], diff["max_abs_duy_over_u_lid"])


def setup_record(section: dict[str, Any], previous: dict[str, Any]) -> str:
    """Fill environment, setup and compatibility-pin records; return the pip freeze after the pin."""
    section["wsl_version"] = wsl_version()
    release = wsl(["cat", "/etc/os-release"])
    section["os_release"] = dict(
        line.split("=", 1) for line in release.stdout.splitlines() if "=" in line and line[0].isalpha()
    )
    smi = wsl_shell(["nvidia-smi"])
    smi_query = wsl_shell(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"])
    section["nvidia_smi"] = {
        "command": f"wsl -d {DISTRO} -- nvidia-smi",
        "exit_code": smi.returncode,
        "header": [line.strip() for line in smi.stdout.splitlines() if "NVIDIA-SMI" in line or "RTX" in line],
        "query_exit_code": smi_query.returncode,
        "query": smi_query.stdout.strip().splitlines(),
    }
    setup_json = wsl(["cat", str(WORK / "setup_result.json")])
    setup_result = json.loads(setup_json.stdout) if setup_json.returncode == 0 else {"missing": True}
    freeze_initial = wsl(["cat", str(WORK / "logs" / "pip_freeze.log")]).stdout
    pin_json = wsl(["cat", str(WORK / "pin_warp_result.json")])
    pin_result = json.loads(pin_json.stdout) if pin_json.returncode == 0 and pin_json.stdout.strip() else None
    freeze = freeze_initial
    if pin_result is not None:
        freeze = wsl(["cat", str(WORK / "logs" / "pip_freeze_after_pin.log")]).stdout
        previous_fix = previous.get("compat_fix", {})
        section["compat_fix"] = {
            **pin_result,
            "script": "spikes/cfd_smoke/wsl/pin_warp.sh",
            "warp_lang_initially_resolved": next(
                (line.split("==")[1] for line in freeze_initial.splitlines() if line.startswith("warp-lang==")), None
            ),
            "warp_utils_shim_by_release": previous_fix.get("warp_utils_shim_by_release"),
            "warp_utils_shim_note": "carried from the 2026-09-14 invocation (raw.githubusercontent.com); "
            "not re-fetched",
        }
    pip_log = wsl(["cat", str(WORK / "logs" / "pip_install.log")]).stdout
    venv_size = wsl(["cat", str(WORK / "logs" / "venv_size.log")]).stdout.split()
    section["setup"] = {
        **setup_result,
        "venv_size_bytes": int(venv_size[0]) if venv_size and venv_size[0].isdigit() else None,
        "pip_download_megabytes_reported": download_megabytes(pip_log),
        "installer": "pip (bootstrapped from the PyPI pip wheel; Ubuntu python3 ships without ensurepip)",
        "requirements": ["xlb==0.3.1", "jax[cuda12]"],
        "frozen_versions": {
            line.split("==")[0]: line.split("==")[1]
            for line in freeze.splitlines()
            if "==" in line
            and line.split("==")[0].lower()
            in {"xlb", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "warp-lang", "numpy"}
        },
        "installed_in_setup_and_pin": setup_result.get("succeeded"),
    }
    section["checks_setup"] = {"pin_result_present": pin_result is not None, "freeze_initial": bool(freeze_initial)}
    return freeze


def run_one(
    run: dict[str, Any], args: argparse.Namespace, monitor: NvmlMonitor, wall_s: float, out_dir: Path
) -> dict[str, Any]:
    key = run["key"]
    remote_out = WORK / "results" / f"xlb_steady_{key}.json"
    fields_path = out_dir / f"xlb_steady_{key}_fields.npz"
    wsl(["mkdir", "-p", str(remote_out.parent)])
    command = [
        "env",
        "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        *VARIANT_ENV[run["variant"]],
        str(WORK / "venv" / "bin" / "python"),
        wsl_path(REPO_ROOT / "spikes" / "cfd_smoke" / "wsl" / "xlb_cavity_smoke.py"),
        "--backend",
        run["backend"],
        "--out",
        str(remote_out),
        "--fields-out",
        wsl_path(fields_path),
        "--n",
        str(run["n"]),
        "--max-steps",
        str(run["max_steps"]),
        "--tolerance",
        str(args.tolerance),
        "--check-interval",
        str(args.check_interval),
        "--max-wall-s",
        str(wall_s),
        "--echo-steps",
        "3" if run["echo_run"] else "0",
    ]
    idle_start = monitor.elapsed()
    time.sleep(args.idle_window_s)
    idle_end = monitor.elapsed()
    t0 = time.perf_counter()
    started_epoch = time.time()
    start = monitor.elapsed()
    try:
        proc = wsl(command, timeout=wall_s + 600.0)
        exit_code: int | str = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        exit_code = "timeout"
        stdout, stderr = str(exc.stdout or ""), str(exc.stderr or "")
    wall = time.perf_counter() - t0
    end = monitor.elapsed()
    time.sleep(min(args.sample_s * 1.5, 2.0))
    samples = monitor.samples
    fetched = wsl(["cat", str(remote_out)])
    payload = json.loads(fetched.stdout) if fetched.returncode == 0 and fetched.stdout.strip() else None
    notes = f"XLB {run['backend']} ({run['variant']}) steady cavity run {key}"
    artifacts = []
    for name, text in ((f"xlb_steady_{key}_stdout.txt", stdout), (f"xlb_steady_{key}_stderr.txt", stderr)):
        path = out_dir / name
        path.write_text(text, encoding="utf-8")
        write_generated_sidecar(path, script=SCRIPT, notes=notes)
        artifacts.append(str(path))
    if payload is not None:
        path = out_dir / f"xlb_steady_{key}_result.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        write_generated_sidecar(path, script=SCRIPT, notes=notes)
        artifacts.append(str(path))
    fresh_fields = fields_path.exists() and fields_path.stat().st_mtime >= started_epoch - 1.0
    if fresh_fields:
        write_generated_sidecar(fields_path, script=SCRIPT, notes=notes + " (rho, ux, uy float64)")
        artifacts.append(str(fields_path))
    result = payload or {}
    convergence = {k: v for k, v in (result.get("convergence") or {}).items() if k != "checks"}
    checks_history = (result.get("convergence") or {}).get("checks") or []
    record = {
        **run,
        "exit_code": exit_code,
        "wall_s": wall,
        "run_wall_cap_s": wall_s,
        "env": result.get("env"),
        "case": result.get("case"),
        "phases": result.get("phases"),
        "convergence": convergence,
        "checks_history_tail": checks_history[-5:],
        "checks_count": len(checks_history),
        "echo": result.get("echo"),
        "boundary_conditions_in_stepper": result.get("boundary_conditions_in_stepper"),
        "fields": result.get("fields"),
        "jax": result.get("jax"),
        "warp": result.get("warp"),
        "packages": result.get("packages"),
        "errors": [e.get("error") for e in result.get("errors", [])],
        "stderr_tail": stderr[-2000:],
        "fields_file": str(fields_path) if fresh_fields else None,
        "contamination": assess_window(
            samples_between(samples, start, end), samples_between(samples, idle_start, idle_end)
        ),
        "artifacts": artifacts,
    }
    phases = record["phases"] or {}
    print(
        f"[xlb] {key}: exit={exit_code} wall={wall:.1f}s converged={convergence.get('converged')} "
        f"steps={phases.get('total_steps')} u_min={(record['fields'] or {}).get('centreline_u_min_over_u_lid_nodes')} "
        f"mlups={phases.get('mlups')}",
        flush=True,
    )
    return record


def load_fields(path: str | None) -> dict[str, Any] | None:
    if path is None or not Path(path).exists():
        return None
    with np.load(path) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in ("rho", "ux", "uy")}


def device_of(run: dict[str, Any]) -> str:
    return "cpu" if run.get("variant") == "cpu" else "gpu"


def compare(runs: list[dict[str, Any]], u_lid: float) -> dict[str, Any]:
    fields = {r["key"]: load_fields(r.get("fields_file")) for r in runs}
    basis = {r["key"]: comparison_basis(r) for r in runs}
    converged = {key: value != "unusable" for key, value in basis.items()}
    groups: dict[str, list[str]] = {}
    for r in runs:
        groups.setdefault(r["group"], []).append(r["key"])
    repeatability: dict[str, Any] = {}
    for group, keys in groups.items():
        usable = [k for k in keys if fields[k] is not None and converged[k]]
        pairs = []
        for a, b in itertools.combinations(usable, 2):
            fa, fb = fields[a], fields[b]
            if fa is None or fb is None:
                continue
            diff = field_difference(fa, fb, u_lid)
            pairs.append({"runs": [a, b], **diff, "bit_identical": bool(max(diff.values()) == 0.0)})
        repeatability[group] = {
            "usable_runs": usable,
            "bases": {k: basis[k] for k in keys},
            "runs": keys,
            "pairs": pairs,
            "max_velocity_difference_over_u_lid": max((max_velocity_difference(p) for p in pairs), default=None),
        }
    centreline = {
        r["key"]: {
            "u_min_over_u_lid_nodes": (r.get("fields") or {}).get("centreline_u_min_over_u_lid_nodes"),
            "argmin_node": (r.get("fields") or {}).get("centreline_argmin_node"),
            "steps": (r.get("phases") or {}).get("total_steps"),
            "basis": basis[r["key"]],
        }
        for r in runs
    }
    cross: list[dict[str, Any]] = []
    references: dict[str, str] = {}
    for r in runs:
        key = r["key"]
        device = device_of(r)
        slot = f"{device}_n{r.get('n')}"
        if r["backend"] == "warp" and slot not in references and fields[key] is not None and converged[key]:
            references[slot] = key
    for r in runs:
        key = r["key"]
        other = fields[key]
        reference = references.get(f"{device_of(r)}_n{r.get('n')}")
        if r["backend"] != "jax" or other is None or reference is None:
            continue
        ref_fields = fields[reference]
        if ref_fields is None or ref_fields["ux"].shape != other["ux"].shape:
            continue
        ref_min = centreline[reference]["u_min_over_u_lid_nodes"]
        diff = field_difference(other, ref_fields, u_lid)
        value = centreline[key]["u_min_over_u_lid_nodes"]
        cross.append(
            {
                "runs": [key, reference],
                "device": device_of(r),
                "both_usable": converged[key] and converged[reference],
                "bases": [basis[key], basis[reference]],
                **diff,
                "centreline_u_min_relative_gap": abs(value - ref_min) / abs(ref_min)
                if value is not None and ref_min
                else None,
                "argmin_nodes": [centreline[key]["argmin_node"], centreline[reference]["argmin_node"]],
            }
        )
    gpu_cpu: list[dict[str, Any]] = []
    for backend in ("warp", "jax"):
        for cpu_run in (r for r in runs if r["backend"] == backend and device_of(r) == "cpu"):
            gpu_run = next(
                (
                    r
                    for r in runs
                    if r["backend"] == backend and r["variant"] == "default" and r.get("n") == cpu_run.get("n")
                ),
                None,
            )
            if gpu_run is None:
                continue
            fg, fc = fields[gpu_run["key"]], fields[cpu_run["key"]]
            if fg is None or fc is None or fg["ux"].shape != fc["ux"].shape:
                continue
            gpu_cpu.append(
                {
                    "backend": backend,
                    "runs": [gpu_run["key"], cpu_run["key"]],
                    "both_usable": converged[gpu_run["key"]] and converged[cpu_run["key"]],
                    "bases": [basis[gpu_run["key"]], basis[cpu_run["key"]]],
                    **field_difference(fg, fc, u_lid),
                }
            )
    return {
        "gpu_versus_cpu": gpu_cpu,
        "reference_runs": references,
        "centreline": centreline,
        "repeatability": repeatability,
        "jax_versus_warp": cross,
        "tolerances": {
            "repeat_max_velocity_difference_over_u_lid": REPEAT_TOLERANCE,
            "agreement_relative": AGREEMENT_TOLERANCE,
            "residual_floor_limit": RESIDUAL_FLOOR_LIMIT,
        },
    }


def main() -> int:
    args = parse_args()
    settings = get_settings()
    out_dir = smoke_root() / "xlb" / "steady"
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = load_report().get("sections", {}).get("xlb_wsl2", {})
    prior_runs: list[dict[str, Any]] = []
    invocations: list[dict[str, Any]] = []
    if args.append or args.recompute_only:
        prior_runs = [{**r, "echo_run": is_echo_run(r)} for r in previous.get("runs", [])]
        invocations = list(previous.get("invocations", []))
        invocations.append(
            {
                key: previous.get(key)
                for key in ("started_utc", "finished_utc", "plan", "gpu_lock", "gpu_time", "nvml", "source_manifest")
            }
        )
    plan = [] if args.recompute_only else parse_plan(args.plan, args.n, args.max_steps, prior_runs)
    section: dict[str, Any] = {
        "status": "failed",
        "started_utc": utc_now(),
        "kb_ids": ["cfd-05", "cfd-06", "cfd-07", "oss-15", "oss-24", "realtime-24"],
        "distro": DISTRO,
        "work_dir_in_wsl": str(WORK),
        "plan": plan,
        "arguments": vars(args),
        "invocations": invocations,
    }
    history = previous.get("transient_history_superseded") or previous.get("history")
    if history:
        section["transient_history_superseded"] = {
            **history,
            "label": "fixed-step runs of 2026-09-14 (20,010 and 60,010 steps) that had not reached steady state; kept "
            "as history only and superseded by the steady-state comparison below",
        }
    checks: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    try:
        freeze = setup_record(section, previous)
        checks.append(
            check(
                "wsl_nvidia_smi_gpu_visible",
                section["nvidia_smi"]["exit_code"] == 0 and any("RTX" in h for h in section["nvidia_smi"]["header"]),
                f"wsl -d {DISTRO} -- nvidia-smi exit {section['nvidia_smi']['exit_code']}: "
                f"{' | '.join(section['nvidia_smi']['query'])}",
            )
        )
        checks.append(
            check(
                "xlb_031_jax_cuda12_installed",
                "xlb==0.3.1" in freeze and "jax-cuda12-plugin==" in freeze,
                f"versions {section['setup']['frozen_versions']}",
            )
        )
        checks.append(
            check(
                "xlb_031_works_with_pip_default_resolution",
                "compat_fix" not in section,
                "pip resolved warp-lang "
                f"{section.get('compat_fix', {}).get('warp_lang_initially_resolved')} and `import xlb` failed "
                "(ImportError: ScopedTimer from warp.utils); runs use the recorded pin warp-lang==1.12.1",
            )
        )

        if plan:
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
                purpose="M1 XLB WSL2 steady smoke test",
                timeout_s=args.lock_timeout_s,
            )
            lock_start = time.monotonic()
            cooldowns: list[dict[str, Any]] = []
            try:
                section["gpu_lock"] = lock.acquire().as_dict()
                lock_start = time.monotonic()
                monitor.start()
                phase_start = time.monotonic()
                for run in plan:
                    remaining = args.phase_wall_s - (time.monotonic() - phase_start)
                    if remaining < 60.0:
                        runs.append({**run, "skipped": f"XLB GPU phase cap {args.phase_wall_s:.0f} s reached"})
                        continue
                    runs.append(run_one(run, args, monitor, min(args.run_wall_s, remaining), out_dir))
                    trigger = monitor.take_pending_trigger()
                    if trigger is not None:
                        print(f"[nvml] cool-down: {trigger.as_dict()}", flush=True)
                        cooldowns.append(monitor.cooldown(trigger, seconds=args.cooldown_s))
                        phase_start += args.cooldown_s  # cool-downs do not count against the GPU phase cap
            finally:
                monitor.stop()
                nvml = monitor.summary()
                samples = nvml.pop("samples")
                stamp = str(section["started_utc"]).replace("-", "").replace(":", "").split(".")[0]
                samples_path = out_dir / f"nvml_samples_xlb_run_{stamp}.csv"
                keys = sorted({k for s in samples for k in s})
                samples_path.write_text(
                    ",".join(keys)
                    + "\n"
                    + "\n".join(",".join(str(s.get(k, "")) for k in keys) for s in samples)
                    + "\n",
                    encoding="utf-8",
                )
                write_generated_sidecar(samples_path, script=SCRIPT, notes="NVML and CPU samples of the XLB invocation")
                nvml["samples_file"] = str(samples_path)
                section["nvml"] = nvml
                reader.close()
                section["gpu_lock_released"] = lock.release()
                section["gpu_time"] = {
                    "lock_held_s": time.monotonic() - lock_start,
                    "cooldowns": cooldowns,
                    "run_wall_s_total": sum(float(r.get("wall_s", 0.0)) for r in runs),
                    "phase_wall_cap_s": args.phase_wall_s,
                }
        runs = prior_runs + runs
        section["runs"] = runs

        executed = [r for r in runs if "skipped" not in r]
        u_lid = 0.05
        comparison = compare(executed, u_lid)
        section["steady_comparison"] = comparison
        for backend in ("warp", "jax"):
            first = next((r for r in executed if r["backend"] == backend), None)
            if first is None:
                continue
            gpu = first.get(backend) or {}
            checks.append(
                check(
                    f"xlb_{backend}_gpu_visible",
                    bool(gpu.get("gpu_visible")),
                    f"{backend} devices: {gpu.get('devices') or gpu.get('cuda_devices')}",
                )
            )
        for r in (r for r in runs if not is_echo_run(r)):
            convergence = r.get("convergence") or {}
            checks.append(
                check(
                    f"xlb_{r['key']}_reached_residual_criterion",
                    bool(convergence.get("converged")),
                    f"basis {comparison_basis(r)}; "
                    f"stop_reason={convergence.get('stop_reason', r.get('skipped'))}; steps "
                    f"{(r.get('phases') or {}).get('total_steps')}; final residual "
                    f"{convergence.get('final_residual')} (tolerance {args.tolerance:g}); wall "
                    f"{r.get('wall_s', 0.0):.1f} s of cap {r.get('run_wall_cap_s')}",
                )
            )
        for r in executed:
            echo = r.get("echo") or {}
            if not echo.get("enabled"):
                continue
            requested = echo.get("omega_requested")
            echoed = echo.get("omega_echoed_distinct") or []
            lid = echo.get("lid_u_in_stepper") or []
            omega_ok = (
                bool(echoed) and requested is not None and all(abs(w - requested) / requested <= 1e-6 for w in echoed)
            )
            lid_ok = lid == [[u_lid, 0.0]]
            checks.append(
                check(
                    f"xlb_{r['key']}_echo_matches_request",
                    omega_ok and lid_ok,
                    f"omega requested {requested}, echoed {echoed} ({len(echo.get('entries') or [])} echo "
                    f"entries); Re from echoed omega {echo.get('reynolds_from_echoed_omega')}; lid u in stepper "
                    f"{lid}; lid-row mean ux/u_lid {echo.get('lid_row_mean_ux_over_u_lid')}",
                )
            )
        for group, info in comparison["repeatability"].items():
            if len(info["runs"]) < 2:
                continue
            worst = info["max_velocity_difference_over_u_lid"]
            checks.append(
                check(
                    f"xlb_{group}_repeatable_at_steady_state",
                    worst is not None and len(info["usable_runs"]) == len(info["runs"]) and worst <= REPEAT_TOLERANCE,
                    f"{len(info['usable_runs'])}/{len(info['runs'])} runs usable {info['bases']}; "
                    "largest max |delta u|/u_lid "
                    f"between runs {worst} (tolerance {REPEAT_TOLERANCE:g})",
                    {"pairs": info["pairs"]},
                )
            )
        for item in comparison["jax_versus_warp"]:
            gap = item["centreline_u_min_relative_gap"]
            worst = max_velocity_difference(item)
            checks.append(
                check(
                    f"xlb_{item['runs'][0]}_agrees_with_warp_backend",
                    item["both_usable"]
                    and gap is not None
                    and gap <= AGREEMENT_TOLERANCE
                    and worst <= AGREEMENT_TOLERANCE,
                    f"steady fields: centreline u_min relative gap {gap}, max |delta u|/u_lid {worst}, argmin nodes "
                    f"{item['argmin_nodes']} (diagnostic tolerance {AGREEMENT_TOLERANCE}; bases {item['bases']})",
                )
            )
    except Exception as exc:
        checks.append(check("run_completed", False, f"exception: {exc!r}", {"traceback": traceback.format_exc()}))

    section["checks"] = checks
    section["finished_utc"] = utc_now()
    required = {"wsl_nvidia_smi_gpu_visible", "xlb_031_jax_cuda12_installed", "xlb_jax_gpu_visible"}
    passed_ids = {c["id"] for c in checks if c["passed"]}
    capped = any(
        not (r.get("convergence") or {}).get("converged") or "skipped" in r
        for r in section.get("runs", [])
        if not is_echo_run(r)
    )
    if checks and all(c["passed"] for c in checks):
        status = "passed"
    elif capped:
        status = "inconclusive"
    elif required <= passed_ids:
        status = "partial"
    else:
        status = "failed"
    section["status"] = status
    update_section("xlb_wsl2", section, script=SCRIPT)
    print(f"[report] xlb_wsl2 status={status}", flush=True)
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
