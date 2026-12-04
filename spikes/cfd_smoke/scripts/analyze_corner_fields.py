"""Corner diagnostics of the Warp cavity grid study (no solver, no GPU).

Reads the float64 fields that ``run_warp_cavity.py`` saved for each top-corner treatment and grid, verifies their
provenance sidecars, and adds a ``corner_field_diagnostics`` block to the ``warp_d2q9_cavity`` report section:

- density and velocity at the two top-corner nodes and the extreme density deviation over the field;
- the largest density deviation outside a 5-node neighbourhood of the top corners, to show whether a corner treatment
  perturbs the density field only locally;
- for each pair of treatments on the same grid, the max velocity difference over the field and over the interior that
  excludes a 10 % band next to every wall.

The block carries its own source manifest; the section keeps the manifest of the solver invocation.

Usage: ``uv run python spikes/cfd_smoke/scripts/analyze_corner_fields.py``
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import numpy.typing as npt
from cfd_smoke.artifacts import smoke_root
from cfd_smoke.report import load_report, source_manifest, update_section, utc_now

from adtfs.core.provenance import verify_sidecar

SCRIPT = "spikes/cfd_smoke/scripts/analyze_corner_fields.py"
CORNER_BOX = 5
WALL_BAND = 0.1

FloatArray = npt.NDArray[np.float64]


def corner_record(rho: FloatArray, ux: FloatArray, uy: FloatArray, u_lid: float) -> dict[str, Any]:
    n = rho.shape[0]
    mask = np.ones_like(rho, dtype=bool)
    mask[:CORNER_BOX, n - CORNER_BOX :] = False
    mask[n - CORNER_BOX :, n - CORNER_BOX :] = False
    deviation = np.abs(rho - 1.0)
    return {
        "n": n,
        "rho_top_left": float(rho[0, n - 1]),
        "rho_top_right": float(rho[n - 1, n - 1]),
        "ux_over_u_lid_top_left": float(ux[0, n - 1] / u_lid),
        "ux_over_u_lid_top_right": float(ux[n - 1, n - 1] / u_lid),
        "uy_over_u_lid_top_left": float(uy[0, n - 1] / u_lid),
        "uy_over_u_lid_top_right": float(uy[n - 1, n - 1] / u_lid),
        "max_abs_rho_deviation": float(deviation.max()),
        "argmax_abs_rho_deviation": [int(v) for v in np.unravel_index(int(deviation.argmax()), rho.shape)],
        "max_abs_rho_deviation_outside_top_corner_boxes": float(deviation[mask].max()),
        "corner_box_nodes": CORNER_BOX,
    }


def interior(field: FloatArray) -> FloatArray:
    n = field.shape[0]
    band = max(1, round(WALL_BAND * n))
    return field[band : n - band, band : n - band]


def main() -> int:
    report = load_report()
    section: dict[str, Any] = report["sections"]["warp_d2q9_cavity"]
    out_dir = smoke_root() / "warp"
    acoustic = section.get("grid_study", {}).get("acoustic", {})
    runs = [run for series in acoustic.values() for run in series.get("runs", [])]
    fields: dict[tuple[str, int], dict[str, FloatArray]] = {}
    records: list[dict[str, Any]] = []
    unverified: list[str] = []
    for corner, series in section.get("grid_study", {}).get("acoustic", {}).items():
        for run in series["runs"]:
            case = run.get("case", {})
            n = case.get("n")
            path = out_dir / f"fields_acoustic_{corner}_n{n}_float64_shifted.npz"
            if not path.exists():
                continue
            if not verify_sidecar(path):
                unverified.append(str(path))
                continue
            with np.load(path) as data:
                arrays = {k: np.asarray(data[k], dtype=np.float64) for k in ("rho", "ux", "uy")}
            fields[(corner, int(n))] = arrays
            records.append(
                {"corner": corner, **corner_record(arrays["rho"], arrays["ux"], arrays["uy"], case["u_lid"])}
            )
    pairs: list[dict[str, Any]] = []
    sizes = sorted({n for _, n in fields})
    corners = sorted({c for c, _ in fields})
    for n in sizes:
        for a, b in itertools.combinations(corners, 2):
            if (a, n) not in fields or (b, n) not in fields:
                continue
            fa, fb = fields[(a, n)], fields[(b, n)]
            u_lid = 0.05
            pairs.append(
                {
                    "n": n,
                    "corners": [a, b],
                    "max_abs_du_over_u_lid": max(
                        float(np.max(np.abs(fa["ux"] - fb["ux"]))), float(np.max(np.abs(fa["uy"] - fb["uy"])))
                    )
                    / u_lid,
                    "max_abs_du_over_u_lid_interior": max(
                        float(np.max(np.abs(interior(fa["ux"]) - interior(fb["ux"])))),
                        float(np.max(np.abs(interior(fa["uy"]) - interior(fb["uy"])))),
                    )
                    / u_lid,
                    "interior_wall_band_fraction": WALL_BAND,
                }
            )
    section["corner_field_diagnostics"] = {
        "generated_utc": utc_now(),
        "scaling": "acoustic (u_lid = 0.05), float64",
        "per_run": records,
        "treatment_differences": pairs,
        "unverified_fields": unverified,
        "runs_seen": len(runs),
        "source_manifest": source_manifest([SCRIPT]),
    }
    update_section("warp_d2q9_cavity", section)
    for record in records:
        print(record)
    for pair in pairs:
        print(pair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
