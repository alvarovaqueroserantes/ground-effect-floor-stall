"""Source manifest of a generated report: file digests, tool and package versions, UTC time and git state.

Every JSON report this tool regenerates records which code produced it. Digests are SHA-256 of the raw file bytes.
``git_dirty`` is true when any listed source is untracked or modified relative to ``HEAD`` (read-only ``git status``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ld_convert import __version__
from ld_convert.provenance import utc_timestamp

TOOL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = TOOL_ROOT.parents[1]
PACKAGES: tuple[str, ...] = ("numpy", "pyarrow", "PyYAML", "defusedxml", "huggingface-hub", "gotzl-ldparser")
_GIT_TIMEOUT_S = 30.0


def tool_sources() -> list[Path]:
    """Modules, project file and lock file of ``tools/ld_convert``."""
    return [
        *sorted((TOOL_ROOT / "src" / "ld_convert").glob("*.py")),
        TOOL_ROOT / "pyproject.toml",
        TOOL_ROOT / "uv.lock",
    ]


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def package_versions(names: Iterable[str] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_state(paths: Sequence[Path], root: Path = REPO_ROOT) -> dict[str, Any]:
    """HEAD commit and whether any of ``paths`` is untracked or modified (``git status --porcelain``)."""
    rel = [relative(p, root) for p in paths]
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_TIMEOUT_S,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all", "--", *rel],
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_TIMEOUT_S,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return {"git_commit": None, "git_dirty": None, "git_error": str(exc)}
    changed = sorted({line[3:].strip() for line in status.splitlines() if line.strip()})
    return {"git_commit": head, "git_dirty": bool(changed), "git_changed_paths_count": len(changed)}


def source_manifest(extra_files: Sequence[Path] = ()) -> dict[str, Any]:
    """Manifest of the tool sources (plus ``extra_files``) that generated a report."""
    files = [*tool_sources(), *extra_files]
    return {
        "generated_utc": utc_timestamp(),
        "tool": {"name": "adtfs-ld-convert", "version": __version__, "licence": "GPL-3.0-only"},
        "python": platform.python_version(),
        "packages": package_versions(),
        "files_sha256": {relative(p): file_digest(p) for p in files},
        **git_state(files),
    }
