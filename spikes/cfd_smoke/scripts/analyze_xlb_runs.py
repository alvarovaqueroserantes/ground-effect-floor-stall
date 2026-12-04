"""Convergence-tail statistics of the XLB steady runs (no solver, no GPU).

``run_xlb_wsl.py`` records the last five checks of each run. This script reads the full check history from each run's
result file under ``ADTFS_DATA_ROOT/cfd/smoke/xlb/steady`` (after verifying its provenance sidecar) and adds a
``run_tail_statistics`` block to the ``xlb_wsl2`` report section: over the last ``TAIL`` checks, the minimum, median and
maximum residual, the range of the centreline minimum and its node positions, and the lid-row mean velocity. A run whose
residual stays orders of magnitude above the float32 floor while its centreline minimum keeps moving has not reached a
steady state. The block carries its own source manifest.

Usage: ``uv run python spikes/cfd_smoke/scripts/analyze_xlb_runs.py``
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd_smoke.artifacts import smoke_root
from cfd_smoke.report import load_report, source_manifest, update_section, utc_now

from adtfs.core.provenance import verify_sidecar

SCRIPT = "spikes/cfd_smoke/scripts/analyze_xlb_runs.py"
TAIL = 25


def tail_statistics(result: dict[str, Any], tail: int = TAIL) -> dict[str, Any]:
    """Residual and centreline-minimum statistics over the last ``tail`` checks of one XLB result."""
    checks = (result.get("convergence") or {}).get("checks") or []
    window = checks[-tail:]
    residuals = [float(c["residual"]) for c in window if c.get("residual") is not None]
    minima = [float(c["centreline_u_min_over_u_lid_nodes"]) for c in window]
    nodes = sorted({int(c["centreline_argmin_node"]) for c in window})
    return {
        "checks_in_tail": len(window),
        "first_step": window[0]["step"] if window else None,
        "last_step": window[-1]["step"] if window else None,
        "residual_min": min(residuals) if residuals else None,
        "residual_median": statistics.median(residuals) if residuals else None,
        "residual_max": max(residuals) if residuals else None,
        "u_min_lowest": min(minima) if minima else None,
        "u_min_highest": max(minima) if minima else None,
        "u_min_range": (max(minima) - min(minima)) if minima else None,
        "argmin_nodes": nodes,
        "lid_row_mean_ux_over_u_lid": (result.get("echo") or {}).get("lid_row_mean_ux_over_u_lid"),
    }


def main() -> int:
    report = load_report()
    section: dict[str, Any] = report["sections"]["xlb_wsl2"]
    out_dir = smoke_root() / "xlb" / "steady"
    stats: dict[str, Any] = {}
    unverified: list[str] = []
    for run in section.get("runs", []):
        path = out_dir / f"xlb_steady_{run['key']}_result.json"
        if not path.exists():
            continue
        if not verify_sidecar(path):
            unverified.append(str(path))
            continue
        stats[run["key"]] = tail_statistics(json.loads(path.read_text(encoding="utf-8")))
    section["run_tail_statistics"] = {
        "generated_utc": utc_now(),
        "tail_checks": TAIL,
        "check_interval_steps": 2000,
        "runs": stats,
        "unverified_result_files": unverified,
        "source_manifest": source_manifest([SCRIPT]),
    }
    update_section("xlb_wsl2", section)
    for key, value in stats.items():
        print(key, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
