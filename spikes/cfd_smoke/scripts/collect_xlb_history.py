"""Rebuild the transient-history block of the ``xlb_wsl2`` report section from the fixed-step XLB runs of 2026-09-14.

Those runs stopped after 20,010 or 60,010 steps, before steady state, so they carry no pass/fail check. Their result
files stay under ``ADTFS_DATA_ROOT/cfd/smoke/xlb`` (the steady-state runs live in ``xlb/steady`` and are not read here).
This script verifies each sidecar (SHA-256), extracts backend, step count, centreline minimum and throughput, and writes
the ``transient_history_superseded`` block of the current section. It runs no solver and touches no GPU.

Usage: ``uv run python spikes/cfd_smoke/scripts/collect_xlb_history.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd_smoke.artifacts import smoke_root
from cfd_smoke.report import load_report, update_section, utc_now

from adtfs.core.provenance import ProvenanceRecord, sidecar_path, verify_sidecar

SCRIPT = "spikes/cfd_smoke/scripts/collect_xlb_history.py"
LABEL = (
    "fixed-step runs of 2026-09-14 (20,010 and 60,010 steps) that had not reached steady state; history only, "
    "superseded by the steady-state comparison of this section"
)


def summarize_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    record = ProvenanceRecord.model_validate_json(sidecar_path(path).read_text(encoding="utf-8"))
    fields = data.get("fields", {})
    phases = data.get("phases", {})
    return {
        "file": path.name,
        "sidecar_verified": verify_sidecar(path),
        "sidecar_retrieved_utc": record.retrieved_utc.isoformat(),
        "sha256": record.sha256,
        "started_utc": data.get("started_utc"),
        "backend": data.get("backend"),
        "warp_lang": (data.get("packages", {}).get("warp-lang") or {}).get("version"),
        "total_steps": phases.get("total_steps"),
        "mlups": phases.get("mlups"),
        "succeeded": data.get("succeeded"),
        "errors": [e.get("error") for e in data.get("errors", [])],
        "centreline_u_min_over_u_lid_nodes": fields.get("centreline_u_min_over_u_lid_nodes"),
        "centreline_argmin_node": fields.get("centreline_argmin_node"),
    }


def history_block(out_dir: Path) -> dict[str, Any]:
    entries = [summarize_result(p) for p in sorted(out_dir.glob("xlb_*_result.json"))]
    entries = [e for e in entries if e["succeeded"]]
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(f"{entry['backend']}_{entry['total_steps']}", []).append(entry)
    distinct: dict[str, dict[str, Any]] = {}
    for key, members in sorted(groups.items()):
        values = [m["centreline_u_min_over_u_lid_nodes"] for m in members if m["centreline_u_min_over_u_lid_nodes"]]
        distinct[key] = {
            "results": len(values),
            "distinct_u_min_values": sorted({round(v, 12) for v in values}),
            "distinct_argmin_nodes": sorted({m["centreline_argmin_node"] for m in members}),
        }
    return {
        "label": LABEL,
        "collected_utc": utc_now(),
        "source": str(out_dir),
        "results": entries,
        "distinct_values_by_backend_and_steps": distinct,
    }


def main() -> int:
    report = load_report()
    section: dict[str, Any] = report.get("sections", {}).get("xlb_wsl2")
    if not section:
        print("no xlb_wsl2 section to extend")
        return 1
    section["transient_history_superseded"] = history_block(smoke_root() / "xlb")
    section.pop("history", None)
    update_section("xlb_wsl2", section)
    print(json.dumps(section["transient_history_superseded"]["distinct_values_by_backend_and_steps"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
