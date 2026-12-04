"""Shared gate data model and report writer.

A gate is a function returning a :class:`GateReport`. Reports are JSON files under ``validation/reports``
and are the only source of numbers that documentation, dashboards and the technical report may quote.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "validation" / "reports"


class CheckResult(BaseModel):
    id: str
    passed: bool
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)


class GateReport(BaseModel):
    gate: str
    milestone: int
    passed: bool
    checks: list[CheckResult]
    started_utc: datetime
    finished_utc: datetime
    host: dict[str, str]
    gate_source_sha256: str
    git_head: str


def source_sha256(path: Path) -> str:
    """SHA-256 of a gate source file (the frozen gate specification)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> subprocess.CompletedProcess[str]:
    """Run a read-only git command in the repository root."""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=60)


def host_info() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "node": platform.node(),
    }


def run_checks(
    gate: str,
    milestone: int,
    gate_file: Path,
    checks: list[Callable[[], CheckResult]],
) -> GateReport:
    """Execute checks, converting unexpected exceptions into failed checks."""
    started = datetime.now(UTC)
    results: list[CheckResult] = []
    for check in checks:
        name = check.__name__.removeprefix("check_")
        try:
            results.append(check())
        except Exception as exc:  # a crashing check is a failed check, never a silent pass
            results.append(CheckResult(id=name, passed=False, detail=f"exception: {exc!r}"))
    head = git("rev-parse", "HEAD")
    return GateReport(
        gate=gate,
        milestone=milestone,
        passed=all(r.passed for r in results),
        checks=results,
        started_utc=started,
        finished_utc=datetime.now(UTC),
        host=host_info(),
        gate_source_sha256=source_sha256(gate_file),
        git_head=head.stdout.strip() if head.returncode == 0 else "unknown",
    )


def write_report(report: GateReport, name: str) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{name}.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
