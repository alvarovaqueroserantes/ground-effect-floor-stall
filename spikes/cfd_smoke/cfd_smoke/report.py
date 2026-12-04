"""Assembly of ``validation/reports/spike_cfd_toolchain.json`` (lane ``cfd``, milestone M1).

Each sub-task script replaces its own section and the summary is recomputed, so the smoke tests can run independently.
Only numbers measured by these scripts enter the report. Every section carries the source manifest of the invocation
that wrote it (SHA-256 of the generating script and of every lane source file, package versions, git state), and the top
level carries the manifest of the latest write plus the per-section generating-script hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
LANE_DIR = REPO_ROOT / "spikes" / "cfd_smoke"
LANE_REL = "spikes/cfd_smoke"
REPORT_PATH = REPO_ROOT / "validation" / "reports" / "spike_cfd_toolchain.json"
SECTIONS: tuple[str, ...] = ("warp_d2q9_cavity", "xlb_wsl2", "openfoam_docker", "openfoam_podman", "licence_inventory")
STATUSES: frozenset[str] = frozenset({"passed", "failed", "partial", "blocked", "not_run", "inconclusive"})
KB_IDS: tuple[str, ...] = (
    "cfd-02",
    "cfd-05",
    "cfd-06",
    "cfd-07",
    "cfd-11",
    "cfd-15",
    "oss-15",
    "oss-23",
    "oss-24",
    "realtime-24",
)
MANIFEST_PACKAGES: tuple[str, ...] = ("numpy", "scipy", "warp-lang", "psutil", "nvidia-ml-py", "pydantic")
SOURCE_SUFFIXES: frozenset[str] = frozenset({".py", ".sh", ".md"})


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays, tuples and paths to JSON types; non-finite floats become ``None``."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def check(check_id: str, passed: bool, detail: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """A check entry in the shape used by the gate reports (``validation/gates/base.py``)."""
    return {"id": check_id, "passed": bool(passed), "detail": detail, "data": json_safe(data or {})}


def _git(args: list[str], repo: Path = REPO_ROOT) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None


def git_head(repo: Path = REPO_ROOT) -> str:
    """Read-only ``git rev-parse HEAD``."""
    result = _git(["rev-parse", "HEAD"], repo)
    return result.stdout.strip() if result is not None and result.returncode == 0 else "unknown"


@lru_cache(maxsize=1)
def git_state() -> dict[str, Any]:
    """HEAD and whether the lane sources are untracked or modified (read-only ``git status --porcelain``).

    ``git_dirty`` is ``True`` when git reports any change below the lane directory, and also when git cannot be queried.
    """
    head = git_head()
    status = _git(["status", "--porcelain", "--untracked-files=all", "--", LANE_REL])
    if status is None or status.returncode != 0:
        return {"git_head": head, "git_dirty": True, "git_status_lane": ["unavailable"]}
    lines = [line for line in status.stdout.splitlines() if line.strip() and "__pycache__" not in line]
    return {"git_head": head, "git_dirty": bool(lines), "git_status_lane_entries": len(lines)}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lane_sources(lane_dir: Path = LANE_DIR) -> list[dict[str, Any]]:
    """SHA-256 and size of every lane source file (``.py``, ``.sh``, ``.md``), in sorted order."""
    rows: list[dict[str, Any]] = []
    for path in sorted(lane_dir.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES or "__pycache__" in path.parts:
            continue
        rows.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return rows


def package_versions(names: tuple[str, ...] = MANIFEST_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def source_manifest(generating_scripts: list[str], tools: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provenance of an invocation: script hashes, lane file hashes, package and tool versions, git state, UTC time."""
    scripts = []
    for script in generating_scripts:
        path = REPO_ROOT / script
        scripts.append({"path": script, "sha256": file_sha256(path) if path.exists() else None})
    return {
        "generated_utc": utc_now(),
        **git_state(),
        "generating_scripts": scripts,
        "lane_files": lane_sources(),
        "python": platform.python_version(),
        "python_executable_prefix": Path(sys.prefix).name,
        "packages": package_versions(),
        "tools": tools or {},
    }


def host_info() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "node": platform.node(),
    }


def skeleton() -> dict[str, Any]:
    return {
        "report": "spike_cfd_toolchain",
        "lane": "cfd",
        "milestone": 1,
        "gate_context": {
            "G1": "Spikes: XLB-WSL2 and OpenFOAM smoke tests (docs/validation_gates.md)",
            "G5": "Reference values only; G5 is an M5 non-blocking gate and is not claimed here",
        },
        "generated_utc": utc_now(),
        "git_head": git_head(),
        "host": host_info(),
        "summary": dict.fromkeys(SECTIONS, "not_run"),
        "sections": {},
        "kb_ids": list(KB_IDS),
    }


def load_report(path: Path = REPORT_PATH) -> dict[str, Any]:
    if path.exists():
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    return skeleton()


def summarize(report: dict[str, Any]) -> dict[str, str]:
    sections: dict[str, Any] = report.get("sections", {})
    return {name: str(sections.get(name, {}).get("status", "not_run")) for name in SECTIONS}


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def section_script_hashes(report: dict[str, Any]) -> dict[str, Any]:
    """Generating-script hashes recorded by each section's own manifest."""
    hashes: dict[str, Any] = {}
    for name, section in report.get("sections", {}).items():
        manifest = section.get("source_manifest") or {}
        hashes[name] = {
            "generated_utc": manifest.get("generated_utc"),
            "git_dirty": manifest.get("git_dirty"),
            "generating_scripts": manifest.get("generating_scripts"),
        }
    return hashes


def update_section(
    section: str,
    payload: dict[str, Any],
    path: Path = REPORT_PATH,
    *,
    script: str | None = None,
    tools: dict[str, Any] | None = None,
    top_level: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replace one section, refresh metadata, manifests and the summary, and write the report atomically.

    With ``script`` the section gets a fresh ``source_manifest``. ``top_level`` entries (for example ``deviations``)
    are merged into the report root.
    """
    if section not in SECTIONS:
        raise ValueError(f"unknown section {section!r}")
    status = payload.get("status")
    if status not in STATUSES:
        raise ValueError(f"section status must be one of {sorted(STATUSES)}, got {status!r}")
    report = load_report(path)
    base = skeleton()
    for key in ("report", "lane", "milestone", "gate_context", "kb_ids"):
        report[key] = base[key]
    if script is not None:
        payload = {**payload, "source_manifest": source_manifest([script], tools)}
    report.setdefault("sections", {})[section] = json_safe(payload)
    for key, value in (top_level or {}).items():
        report[key] = json_safe(value)
    report["generated_utc"] = base["generated_utc"]
    report["git_head"] = base["git_head"]
    report["host"] = base["host"]
    report["summary"] = summarize(report)
    manifest = source_manifest([script] if script else [])
    manifest["section_generating_scripts"] = section_script_hashes(report)
    report["source_manifest"] = json_safe(manifest)
    write_json_atomic(path, report)
    return report
