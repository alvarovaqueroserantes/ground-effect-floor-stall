"""Tests for the Ghia (1982) centreline comparison and the grid-convergence helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from cfd_smoke.ghia import (
    G5_U_MIN_REL_TOL,
    GHIA_RE100_U_MIN,
    GHIA_RE100_Y_AT_U_MIN,
    CentrelineProfile,
    compare_with_ghia_re100,
    horizontal_centreline,
    norm_order,
    observed_order,
    profile_difference,
    profile_minimum,
    value_at,
    vertical_centreline,
)


def test_reference_values_match_the_knowledge_base_and_gate() -> None:
    # KB cfd-11 and docs/validation_gates.md G5; guards against transcription errors.
    assert GHIA_RE100_U_MIN == -0.21090
    assert GHIA_RE100_Y_AT_U_MIN == 0.4531
    assert G5_U_MIN_REL_TOL == 0.02


def field_from(profile: np.ndarray, n: int, u_lid: float) -> np.ndarray:
    field = np.zeros((n, n))
    field[(n - 1) // 2, :] = profile * u_lid
    return field


def test_vertical_centreline_uses_halfway_node_positions_and_wall_values() -> None:
    n, u_lid = 9, 0.05
    y_nodes = (np.arange(n) + 0.5) / n
    profile = vertical_centreline(field_from(y_nodes**2, n, u_lid), u_lid)
    assert profile.n == n
    assert (profile.y[0], profile.y[-1], profile.u[0], profile.u[-1]) == (0.0, 1.0, 0.0, 1.0)
    np.testing.assert_allclose(profile.y[1:-1], y_nodes)
    np.testing.assert_allclose(profile.u[1:-1], y_nodes**2)


def test_horizontal_centreline_reads_the_middle_row_with_zero_walls() -> None:
    n, u_lid = 9, 0.05
    uy = np.zeros((n, n))
    x_nodes = (np.arange(n) + 0.5) / n
    uy[:, (n - 1) // 2] = np.sin(np.pi * x_nodes) * u_lid
    profile = horizontal_centreline(uy, u_lid)
    assert (profile.u[0], profile.u[-1]) == (0.0, 0.0)
    np.testing.assert_allclose(profile.u[1:-1], np.sin(np.pi * x_nodes))


def test_centreline_rejects_even_grids() -> None:
    with pytest.raises(ValueError, match="odd"):
        vertical_centreline(np.zeros((8, 8)), 0.05)
    with pytest.raises(ValueError, match="odd"):
        horizontal_centreline(np.zeros((8, 8)), 0.05)


def parabola_profile(n: int, y0: float, u0: float) -> CentrelineProfile:
    y_nodes = (np.arange(n) + 0.5) / n
    u_nodes = u0 + 3.0 * (y_nodes - y0) ** 2
    y = np.concatenate(([0.0], y_nodes, [1.0]))
    u = np.concatenate(([u0 + 3.0 * y0**2], u_nodes, [u0 + 3.0 * (1.0 - y0) ** 2]))
    return CentrelineProfile(y=y, u=u, n=n)


def test_profile_minimum_recovers_an_off_node_parabola_minimum() -> None:
    y_min, u_min = profile_minimum(parabola_profile(33, 0.4531, -0.2109))
    assert y_min == pytest.approx(0.4531, abs=1e-9)
    assert u_min == pytest.approx(-0.2109, abs=1e-12)


def test_comparison_is_made_at_the_tabulated_position_not_at_the_spline_minimum() -> None:
    # Minimum at y = 0.4581 (off the tabulated position): the primary value is the profile at y = 0.4531.
    profile = parabola_profile(129, 0.4581, -0.2140)
    result = compare_with_ghia_re100(profile)
    expected_at_ref = -0.2140 + 3.0 * (0.4531 - 0.4581) ** 2
    assert result["u_at_tabulated_y"] == pytest.approx(expected_at_ref, abs=1e-12)
    assert result["rel_error_at_tabulated_y"] == pytest.approx((expected_at_ref + 0.21090) / 0.21090)
    assert result["diagnostic_spline_minimum"]["u"] == pytest.approx(-0.2140, abs=1e-12)
    assert result["diagnostic_spline_minimum"]["y"] == pytest.approx(0.4581, abs=1e-9)
    assert result["reference"]["kb_id"] == "cfd-11"
    assert result["within_tolerance_at_tabulated_y"]
    assert result["margin_to_tolerance_rel"] == pytest.approx(0.02 - abs(result["rel_error_at_tabulated_y"]))


def test_comparison_rejects_a_large_error() -> None:
    bad = compare_with_ghia_re100(parabola_profile(65, GHIA_RE100_Y_AT_U_MIN, -0.25))
    assert bad["rel_error_at_tabulated_y"] == pytest.approx((-0.25 + 0.21090) / 0.21090)
    assert not bad["within_tolerance_at_tabulated_y"]
    assert value_at(parabola_profile(65, 0.5, -0.2), 0.5) == pytest.approx(-0.2)


def test_profile_difference() -> None:
    a = parabola_profile(33, 0.45, -0.2)
    assert profile_difference(a, a)["max_abs"] == 0.0
    b = CentrelineProfile(y=a.y, u=a.u + 0.01, n=a.n)
    assert profile_difference(a, b)["rms"] == pytest.approx(0.01)


@pytest.mark.parametrize("order", [1.0, 1.3, 2.0])
def test_observed_order_recovers_order_and_limit_for_unequal_ratios(order: float) -> None:
    exact, slope = -0.2140, 5.0
    sizes = (65, 129, 257)
    spacings = [1.0 / n for n in sizes]
    values = [exact + slope * h**order for h in spacings]
    result = observed_order(values, spacings)
    assert result["behaviour"] == "monotone"
    assert result["order"] == pytest.approx(order, rel=1e-9)
    assert result["extrapolated"] == pytest.approx(exact, abs=1e-12)


def test_observed_order_classifies_non_monotone_triplets() -> None:
    spacings = [1 / 65, 1 / 129, 1 / 257]
    oscillatory = observed_order([-0.2140, -0.2141, -0.2140], spacings)
    assert oscillatory["behaviour"] == "oscillatory"
    assert oscillatory["order"] is None
    assert oscillatory["extrapolated"] is None
    divergent = observed_order([-0.2140, -0.2141, -0.2143], spacings)
    assert divergent["behaviour"] == "divergent"
    assert observed_order([-0.2, -0.2, -0.3], spacings)["behaviour"] == "undetermined"
    assert observed_order([-0.2, -0.3, -0.3], spacings)["behaviour"] == "converged_to_round_off"


def test_observed_order_validates_inputs() -> None:
    with pytest.raises(ValueError, match="three"):
        observed_order([1.0, 2.0], [0.1, 0.05])
    with pytest.raises(ValueError, match="decrease"):
        observed_order([1.0, 2.0, 3.0], [0.05, 0.1, 0.025])


def test_norm_order() -> None:
    assert norm_order(4e-3, 1e-3, 2.0) == pytest.approx(2.0)
    assert norm_order(1e-3, 1e-3, 2.0) == pytest.approx(0.0)
    assert norm_order(0.0, 1e-3, 2.0) is None
    assert math.isclose(norm_order(2e-3, 1e-3, 2.0) or 0.0, 1.0)
