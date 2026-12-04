"""Centreline comparison of a lid-driven cavity solution with Ghia, Ghia & Shin (1982) at Re = 100, and grid-convergence
helpers.

Only the value stated in the knowledge base is used (KB ``cfd-11``: u = -0.21090 at the tabulated position
y = 0.4531, the smallest tabulated u on the vertical centreline). The full Ghia table is not copied: the licence
register records the gist as "gist file not copied" and its host as an allowlist gap (``docs/license_register.md``
sections 1.4, 1.5 and Q11). The acceptance tolerance is the G5 entry "Ghia u_min +-2%" (``docs/validation_gates.md``);
G5 is an M5 gate and is not claimed by the M1 smoke test.

The primary comparison evaluates the solution at the tabulated position (cubic spline through the node values and the
wall values). The minimum of that spline is reported as a diagnostic only, because a continuous extremum and a tabulated
sample are different quantities.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

FloatArray = npt.NDArray[np.float64]

GHIA_RE100_U_MIN = -0.21090  # KB cfd-11
GHIA_RE100_Y_AT_U_MIN = 0.4531  # KB cfd-11 (tabulated position)
G5_U_MIN_REL_TOL = 0.02  # docs/validation_gates.md, G5 "Ghia u_min +-2%"


@dataclass(frozen=True)
class CentrelineProfile:
    """A velocity component along a centreline (in units of u_lid), including the wall values at both ends."""

    y: FloatArray
    u: FloatArray
    n: int

    def spline(self) -> CubicSpline:
        return CubicSpline(self.y, self.u, bc_type="not-a-knot")


def _odd_square(field: FloatArray) -> int:
    n = field.shape[0]
    if field.shape != (n, n) or n % 2 == 0:
        raise ValueError("expected a square field with an odd number of nodes per side")
    return n


def vertical_centreline(ux: FloatArray, u_lid: float) -> CentrelineProfile:
    """``u(y) / u_lid`` at ``x = L/2`` from a halfway-bounce-back field ``ux[i, j]``; walls u(0) = 0, u(1) = 1."""
    n = _odd_square(ux)
    column = (n - 1) // 2
    y_nodes = (np.arange(n, dtype=np.float64) + 0.5) / n
    u_nodes = np.asarray(ux[column, :], dtype=np.float64) / u_lid
    y = np.concatenate(([0.0], y_nodes, [1.0]))
    u = np.concatenate(([0.0], u_nodes, [1.0]))
    return CentrelineProfile(y=y, u=u, n=n)


def horizontal_centreline(uy: FloatArray, u_lid: float) -> CentrelineProfile:
    """``v(x) / u_lid`` at ``y = L/2`` (stored in the ``y``/``u`` fields as position/value); walls ``v = 0``."""
    n = _odd_square(uy)
    row = (n - 1) // 2
    x_nodes = (np.arange(n, dtype=np.float64) + 0.5) / n
    v_nodes = np.asarray(uy[:, row], dtype=np.float64) / u_lid
    x = np.concatenate(([0.0], x_nodes, [1.0]))
    v = np.concatenate(([0.0], v_nodes, [0.0]))
    return CentrelineProfile(y=x, u=v, n=n)


def profile_minimum(profile: CentrelineProfile) -> tuple[float, float]:
    """Location and value of the minimum of the cubic-spline interpolant around the smallest node value."""
    spline = profile.spline()
    k = int(np.argmin(profile.u))
    lo = profile.y[max(k - 1, 0)]
    hi = profile.y[min(k + 1, profile.y.size - 1)]
    candidates = [float(lo), float(hi), float(profile.y[k])]
    candidates.extend(float(r) for r in spline.derivative().roots(extrapolate=False) if lo <= r <= hi)
    values = [float(spline(c)) for c in candidates]
    best = int(np.argmin(values))
    return candidates[best], values[best]


def value_at(profile: CentrelineProfile, position: float) -> float:
    """Cubic-spline value of the profile at ``position``."""
    return float(profile.spline()(position))


def compare_with_ghia_re100(profile: CentrelineProfile) -> dict[str, Any]:
    """Relative error at the KB ``cfd-11`` tabulated position (primary) plus spline-minimum diagnostics."""
    u_at_ref = value_at(profile, GHIA_RE100_Y_AT_U_MIN)
    rel_error_at_ref = (u_at_ref - GHIA_RE100_U_MIN) / abs(GHIA_RE100_U_MIN)
    y_min, u_min = profile_minimum(profile)
    return {
        "reference": {"u": GHIA_RE100_U_MIN, "y_tabulated": GHIA_RE100_Y_AT_U_MIN, "kb_id": "cfd-11"},
        "u_at_tabulated_y": u_at_ref,
        "rel_error_at_tabulated_y": rel_error_at_ref,
        "abs_rel_error_at_tabulated_y": abs(rel_error_at_ref),
        "tolerance_rel": G5_U_MIN_REL_TOL,
        "within_tolerance_at_tabulated_y": abs(rel_error_at_ref) <= G5_U_MIN_REL_TOL,
        "margin_to_tolerance_rel": G5_U_MIN_REL_TOL - abs(rel_error_at_ref),
        "diagnostic_spline_minimum": {
            "u": u_min,
            "y": y_min,
            "y_offset_from_tabulated_cells": (y_min - GHIA_RE100_Y_AT_U_MIN) * profile.n,
            "note": "continuous minimum of the interpolant; not compared with the tabulated sample",
        },
        "u_min_nodes": float(np.min(profile.u)),
    }


def profile_difference(coarse: CentrelineProfile, fine: CentrelineProfile, samples: int = 201) -> dict[str, float]:
    """Max and RMS difference of two centreline profiles on a common uniform grid (spline interpolation)."""
    y = np.linspace(0.0, 1.0, samples)
    diff = fine.spline()(y) - coarse.spline()(y)
    return {"max_abs": float(np.max(np.abs(diff))), "rms": float(np.sqrt(np.mean(diff**2))), "samples": samples}


def observed_order(values: Sequence[float], spacings: Sequence[float], *, iterations: int = 100) -> dict[str, Any]:
    """Observed order and extrapolated value from three solutions on successively refined grids.

    ``values`` and ``spacings`` are ordered coarse, medium, fine. With ``e_cm = f_m - f_c`` and ``e_mf = f_f - f_m`` the
    convergence ratio ``R = e_mf / e_cm`` classifies the triplet: ``0 < R < 1`` monotone convergence, ``R < 0``
    oscillatory, ``R >= 1`` divergent, ``e_cm = 0`` undetermined. Only monotone triplets get an order and an
    extrapolation. The order solves ``e_cm / e_mf = (r_fm^p (r_cm^p - 1)) / (r_fm^p - 1)`` for unequal refinement
    ratios ``r_cm = h_c / h_m`` and ``r_fm = h_m / h_f`` (fixed-point iteration; equal ratios give
    ``p = ln(1 / R) / ln r``). The extrapolated value is ``f_f + e_mf / (r_fm^p - 1)``.
    """
    if len(values) != 3 or len(spacings) != 3:
        raise ValueError("expected three values and three spacings (coarse, medium, fine)")
    f_c, f_m, f_f = (float(v) for v in values)
    h_c, h_m, h_f = (float(h) for h in spacings)
    if not h_c > h_m > h_f > 0.0:
        raise ValueError("spacings must decrease strictly: coarse > medium > fine > 0")
    e_cm, e_mf = f_m - f_c, f_f - f_m
    r_cm, r_fm = h_c / h_m, h_m / h_f
    result: dict[str, Any] = {
        "values": [f_c, f_m, f_f],
        "spacings": [h_c, h_m, h_f],
        "differences": [e_cm, e_mf],
        "refinement_ratios": [r_cm, r_fm],
    }
    if e_cm == 0.0:
        return {**result, "ratio": None, "behaviour": "undetermined", "order": None, "extrapolated": None}
    ratio = e_mf / e_cm
    result["ratio"] = ratio
    if ratio <= 0.0:
        behaviour = "oscillatory" if ratio < 0.0 else "converged_to_round_off"
        return {**result, "behaviour": behaviour, "order": None, "extrapolated": None}
    if ratio >= 1.0:
        return {**result, "behaviour": "divergent", "order": None, "extrapolated": None}
    order = math.log(1.0 / ratio) / math.log(r_fm)
    for _ in range(iterations):
        # e_cm / e_mf = r_fm^p (r_cm^p - 1) / (r_fm^p - 1)  ->  p = ln((1/R) (r_fm^p - 1) / (r_cm^p - 1)) / ln r_fm
        updated = math.log((1.0 / ratio) * (r_fm**order - 1.0) / (r_cm**order - 1.0)) / math.log(r_fm)
        if abs(updated - order) < 1e-12:
            order = updated
            break
        order = updated
    extrapolated = f_f + e_mf / (r_fm**order - 1.0)
    return {**result, "behaviour": "monotone", "order": order, "extrapolated": extrapolated}


def norm_order(coarse_to_medium: float, medium_to_fine: float, ratio: float) -> float | None:
    """Observed order from two difference norms ``||f_m - f_c||`` and ``||f_f - f_m||`` at a mean refinement ratio."""
    if coarse_to_medium <= 0.0 or medium_to_fine <= 0.0 or ratio <= 1.0:
        return None
    return math.log(coarse_to_medium / medium_to_fine) / math.log(ratio)
