"""Shared helpers for the identifiability spikes: smooth steps, interval statistics and report metadata."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from scipy.stats import binom
from scipy.stats import t as student_t

REPO_ROOT = Path(__file__).resolve().parents[3]
SPIKE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "validation" / "reports"
MM = 1.0e-3  # metres per millimetre
G0 = 9.80665  # standard gravity [m/s^2]
MANIFEST_PACKAGES = ("numpy", "scipy", "numba", "llvmlite")


@njit(cache=True)
def logistic(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@njit(cache=True)
def smoothstep(x: float) -> float:
    """C1 step with compact support: 0 for x <= -1, 1 for x >= 1, cubic in between."""
    if x <= -1.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return 0.5 + 0.75 * x - 0.25 * x * x * x


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95 % by default)."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts (binomial test with p = 1/2)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * binom.cdf(min(only_a, only_b), n, 0.5)))


def mean_interval(values: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Mean of independent units with a Student-t interval, plus sd, min and max (units are e.g. drives)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    tag = f"ci{round(100 * level)}"
    if n == 0:
        nan = float("nan")
        return {"n": 0, "mean": nan, "sd": nan, f"{tag}_lo": nan, f"{tag}_hi": nan, "min": nan, "max": nan}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else float("nan")
    half = float(student_t.ppf(0.5 + 0.5 * level, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        f"{tag}_lo": mean - half,
        f"{tag}_hi": mean + half,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _run_read_only(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def git_head() -> str:
    """Current commit id via a read-only git call, or ``unknown``."""
    out = _run_read_only(["git", "rev-parse", "HEAD"])
    return out.strip() if out else "unknown"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_manifest(script: Path) -> dict[str, Any]:
    """Source manifest tying a report to the code on disk.

    SHA-256 of the generating script and of every ``idspike`` module loaded in this process (worker processes import
    the same modules), the main-environment lock file, tool and package versions, UTC time and ``git_dirty`` (true when
    any listed source is untracked or modified; read-only git calls).
    """
    loaded = [
        Path(str(module.__file__)).resolve()
        for name, module in list(sys.modules.items())
        if (name == "idspike" or name.startswith("idspike.")) and getattr(module, "__file__", None)
    ]
    files = sorted({script.resolve(), *loaded})
    rows = [
        {"path": p.relative_to(REPO_ROOT).as_posix(), "sha256": _sha256_file(p), "size_bytes": p.stat().st_size}
        for p in files
    ]
    combined = hashlib.sha256("".join(f"{r['path']}:{r['sha256']}\n" for r in rows).encode()).hexdigest()
    rel_paths = [r["path"] for r in rows]
    porcelain = _run_read_only(["git", "status", "--porcelain", "--untracked-files=all", "--", *rel_paths])
    git_status = {line[3:].strip(): line[:2] for line in (porcelain or "").splitlines() if line.strip()}
    packages: dict[str, str] = {}
    for name in MANIFEST_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    uv_exe = shutil.which("uv")
    uv_version = _run_read_only([uv_exe, "--version"]) if uv_exe else None
    lock = REPO_ROOT / "uv.lock"
    return {
        "generated_utc": utc_now(),
        "files": rows,
        "combined_sha256": combined,
        "lock_file": {"path": "uv.lock", "sha256": _sha256_file(lock) if lock.exists() else None},
        "git_head": git_head(),
        "git_dirty": porcelain is None or bool(git_status),
        "git_status_of_sources": git_status if porcelain is not None else "git status unavailable",
        "python": platform.python_version(),
        "packages": packages,
        "uv": uv_version.strip() if uv_version else "unknown",
        "environment": "main project environment (uv run from the repository root)",
    }


def host_info() -> dict[str, str]:
    """Host description stored in every spike report."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": str(os.cpu_count()),
    }


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays and tuples recursively into JSON-serializable Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        value = float(obj)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return obj


def write_json_report(payload: dict[str, Any], path: Path) -> Path:
    """Write a report as indented UTF-8 JSON (NaN/inf mapped to null)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    return path


def data_root() -> Path:
    """``ADTFS_DATA_ROOT`` (default ``~/adtfs-data``), outside the repository."""
    return Path(os.environ.get("ADTFS_DATA_ROOT", str(Path.home() / "adtfs-data")))


def write_replicates_sidecar(records: list[Any], report_name: str, tool: str) -> dict[str, Any]:
    """Write heavy per-replicate reproducibility records outside the repository.

    ``CLAUDE.md`` keeps heavy artifacts under ``ADTFS_DATA_ROOT``, never in git, and the pre-commit hook refuses
    files over 5 MB; a full replicate dump can exceed that. This writes the records plus a provenance sidecar
    under the data root and returns a small reference block (path, hash, count) for the committed report, so the
    report stays reproducible without the raw records inflating it.
    """
    root = data_root()
    relative_path = Path("processed") / "spikes" / "identifiability" / f"{report_name}.replicates.json"
    out_dir = root / relative_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    path = root / relative_path
    write_json_report({"records": records}, path)
    sha = _sha256_file(path)
    sidecar = {
        "file_name": path.name,
        "generated_utc": utc_now(),
        "generated_by": tool,
        "licence": "LicenseRef-ADTFS-internal",
        "research_only": False,
        "sha256": sha,
        "size_bytes": path.stat().st_size,
        "notes": f"Full per-replicate records for {report_name}: synthetic truth worlds only, not redistributed.",
    }
    write_json_report(sidecar, path.with_name(path.name + ".provenance.json"))
    return {
        "note": (
            "Full per-replicate records live outside the repository (CLAUDE.md: heavy artifacts under "
            "ADTFS_DATA_ROOT, never in git; the pre-commit hook also refuses files over 5 MB). This block's path "
            "and sha256 make the report reproducible; summary / summary_first_20_replicates / "
            "paired_t1_vs_t1_nobias / prior_predictive above are generated from these records."
        ),
        "path": relative_path.as_posix(),
        "sha256": sha,
        "count": len(records),
    }


def load_replicates(existing: dict[str, Any], out_path: Path) -> list[Any]:
    """Load the full replicate records of an existing report, inline (schema 2) or via ``replicates_ref``."""
    if "replicates" in existing:
        records = existing["replicates"]
        return records if isinstance(records, list) else []
    ref = existing["replicates_ref"]
    path = Path(ref["path"])
    if not path.is_absolute():
        path = data_root() / path
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload["records"]
    actual = _sha256_file(path)
    if actual != ref["sha256"]:
        raise ValueError(f"replicates sidecar at {path} (sha256 {actual}) does not match {out_path}'s replicates_ref")
    return records


def quantiles(values: np.ndarray, probs: tuple[float, ...] = (0.05, 0.5, 0.95)) -> dict[str, float]:
    """Named quantiles of a 1-D sample (keys like ``p50``)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {f"p{round(100 * p)}": float("nan") for p in probs}
    return {f"p{round(100 * p)}": float(np.quantile(arr, p)) for p in probs}
