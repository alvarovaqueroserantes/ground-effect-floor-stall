"""Tests for the Warp D2Q9 cavity: lattice constants, host helpers and the kernel on the Warp CPU device.

GPU tests carry the ``gpu`` marker and hold the GPU lock.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from cfd_smoke.ghia import compare_with_ghia_re100, vertical_centreline
from cfd_smoke.lbm_warp import (
    CORNER_TREATMENTS,
    CS2,
    CX,
    CY,
    OPPOSITE,
    WEIGHTS,
    CavityCase,
    centreline_u_min,
    initial_populations,
    iterative_error_estimate,
    kernel_inputs,
    moments,
    per_step_mass_drift,
    population_sum,
    run_cavity,
    total_mass,
    velocity_residual,
)


def equilibrium(rho: float, ux: float, uy: float) -> np.ndarray:
    cx = np.asarray(CX, dtype=np.float64)
    cy = np.asarray(CY, dtype=np.float64)
    w = np.asarray(WEIGHTS, dtype=np.float64)
    cu = cx * ux + cy * uy
    return w * rho * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * (ux * ux + uy * uy))


def test_d2q9_lattice_isotropy_and_opposites() -> None:
    w = np.asarray(WEIGHTS)
    cx = np.asarray(CX, dtype=np.float64)
    cy = np.asarray(CY, dtype=np.float64)
    assert w.sum() == pytest.approx(1.0)
    assert (w * cx).sum() == pytest.approx(0.0)
    assert (w * cx * cx).sum() == pytest.approx(CS2)
    assert (w * cx * cy).sum() == pytest.approx(0.0)
    for k, o in enumerate(OPPOSITE):
        assert (CX[o], CY[o]) == (-CX[k], -CY[k])
        assert WEIGHTS[o] == WEIGHTS[k]


def test_case_derived_quantities() -> None:
    case = CavityCase(n=129, reynolds=100.0, u_lid=0.05)
    assert case.nu == pytest.approx(0.05 * 129 / 100)
    assert case.tau == pytest.approx(3 * case.nu + 0.5)
    assert case.omega == pytest.approx(1 / case.tau)
    assert case.mach == pytest.approx(0.05 * math.sqrt(3))
    record = case.as_dict()
    assert record["consecutive_checks"] == 3
    assert record["corner"] == case.corner
    assert (record["corner_link_scale"], record["corner_node_scale"]) == CORNER_TREATMENTS[case.corner]


def test_corner_treatments_and_kernel_inputs() -> None:
    assert CORNER_TREATMENTS == {"lid": (1.0, 1.0), "stationary_link": (0.0, 1.0), "stationary_node": (0.0, 0.0)}
    case = CavityCase(n=17, corner="stationary_node")
    inputs = kernel_inputs(case, "src", "dst")
    assert inputs == ["src", "dst", 17, 17, case.omega, case.u_lid, case.rho_offset, 0.0, 0.0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 128}, "odd"),
        ({"n": 129, "check_interval": 1001}, "even"),
        ({"n": 129, "u_lid": 0.1}, "Mach"),
        ({"n": 129, "consecutive_checks": 0}, "consecutive"),
        ({"n": 129, "ratio_window": 0}, "ratio_window"),
        ({"n": 129, "corner": "moving"}, "corner"),
    ],
)
def test_case_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CavityCase(**kwargs)  # type: ignore[arg-type]


def test_high_mach_can_be_allowed_explicitly() -> None:
    assert CavityCase(n=129, u_lid=0.1, allow_high_mach=True).mach > 0.1


@pytest.mark.parametrize("shifted", [True, False])
def test_moments_recover_equilibrium_state(shifted: bool) -> None:
    rho, ux, uy = 1.02, 0.03, -0.01
    f = np.broadcast_to(equilibrium(rho, ux, uy), (5, 5, 9)).copy()
    offset = 1.0 if shifted else 0.0
    stored = f - offset * np.asarray(WEIGHTS)
    r, u, v = moments(stored, offset)
    np.testing.assert_allclose(r, rho)
    np.testing.assert_allclose(u, ux, atol=1e-15)
    np.testing.assert_allclose(v, uy, atol=1e-15)
    assert total_mass(stored, offset) == pytest.approx(25 * rho)
    assert population_sum(stored) == pytest.approx(25 * (rho - offset))


def test_initial_populations_are_rest_state() -> None:
    shifted = initial_populations(CavityCase(n=5, min_steps=0))
    plain = initial_populations(CavityCase(n=5, shifted=False, min_steps=0))
    assert shifted.dtype == np.float32
    assert not shifted.any()
    np.testing.assert_allclose(plain.sum(axis=2), 1.0, rtol=1e-6)


def test_velocity_residual_and_centreline_minimum() -> None:
    a = np.zeros((5, 5))
    b = np.zeros((5, 5))
    b[2, 3] = 0.001
    assert velocity_residual(b, a, a, a, u_lid=0.05, interval=10) == pytest.approx(0.001 / 0.5)
    field = np.zeros((5, 5))
    field[2, 1] = -0.01
    field[0, 0] = -1.0  # off the centreline column
    assert centreline_u_min(field, 0.05) == pytest.approx(-0.2)


def test_iterative_error_estimate_sums_the_geometric_tail() -> None:
    residuals = [math.inf] + [1e-6 * 0.5**k for k in range(8)]
    ratio, remaining = iterative_error_estimate(residuals, interval=100, window=5)
    assert ratio == pytest.approx(0.5)
    assert remaining == pytest.approx(residuals[-1] * 100 * 0.5 / 0.5)
    assert iterative_error_estimate(residuals[:5], interval=100, window=5) == (
        pytest.approx(math.nan, nan_ok=True),
        math.inf,
    )
    growing = [1e-6 * 1.1**k for k in range(8)]
    assert iterative_error_estimate(growing, interval=100, window=5)[1] == math.inf
    with_inf = [1.0, 1.0, 1.0, 1.0, 1.0, math.inf, 1e-6]
    assert iterative_error_estimate(with_inf, interval=100, window=1)[1] == math.inf


def cpu_case(**overrides: object) -> CavityCase:
    base: dict[str, object] = {
        "n": 17,
        "device": "cpu",
        "use_cuda_graph": False,
        "min_steps": 0,
        "max_steps": 400,
        "check_interval": 200,
        "tolerance": 0.0,
        "precision": "float64",
    }
    base.update(overrides)
    return CavityCase(**base)  # type: ignore[arg-type]


def test_corner_treatments_change_the_solution_and_conserve_total_mass_on_cpu() -> None:
    runs = {corner: run_cavity(cpu_case(corner=corner)) for corner in CORNER_TREATMENTS}
    for run in runs.values():
        assert np.isfinite(run.ux).all()
        assert run.stepping_windows
        assert run.stepping_windows[0][0] <= run.stepping_windows[-1][1]
    assert not np.array_equal(runs["lid"].ux, runs["stationary_link"].ux)
    assert not np.array_equal(runs["stationary_link"].ux, runs["stationary_node"].ux)
    for run in runs.values():
        assert run.mass_max_abs_rel_drift < 1e-14  # every treatment conserves total mass in float64


def test_per_step_mass_drift_on_cpu() -> None:
    drift = per_step_mass_drift(cpu_case(corner="stationary_link"), 20)
    assert drift.steps == 20
    assert drift.max_abs_rel_change_per_step < 1e-14
    assert drift.max_abs_rel_drift < 1e-14


def test_iterative_tolerance_delays_convergence_on_cpu() -> None:
    loose = run_cavity(cpu_case(n=9, max_steps=200_000, tolerance=1e-4, min_steps=0, check_interval=100))
    tight = run_cavity(
        cpu_case(n=9, max_steps=200_000, tolerance=1e-4, min_steps=0, check_interval=100, iterative_tolerance=1e-10)
    )
    assert loose.converged
    assert tight.converged
    assert tight.steps > loose.steps
    assert tight.checks[-1].iterative_error <= 1e-10


@pytest.mark.gpu
@pytest.mark.usefixtures("gpu_lock")
def test_float64_cavity_conserves_mass_to_round_off() -> None:
    case = CavityCase(n=33, precision="float64", min_steps=0, max_steps=4000, check_interval=1000, tolerance=0.0)
    run = run_cavity(case)
    assert np.isfinite(run.ux).all()
    assert run.mass_max_abs_rel_drift < 1e-14
    assert run.ux[(33 - 1) // 2, -1] > 0.0  # fluid under the lid moves with it
    assert centreline_u_min(run.ux, case.u_lid) < 0.0  # return flow in the core


@pytest.mark.gpu
@pytest.mark.usefixtures("gpu_lock")
def test_cuda_graph_replay_is_bitwise_identical_to_plain_launches() -> None:
    common = {"n": 17, "min_steps": 0, "max_steps": 400, "check_interval": 200, "tolerance": 0.0}
    with_graph = run_cavity(CavityCase(use_cuda_graph=True, **common))  # type: ignore[arg-type]
    without_graph = run_cavity(CavityCase(use_cuda_graph=False, **common))  # type: ignore[arg-type]
    np.testing.assert_array_equal(with_graph.ux, without_graph.ux)
    np.testing.assert_array_equal(with_graph.rho, without_graph.rho)


@pytest.mark.gpu
@pytest.mark.usefixtures("gpu_lock")
def test_gpu_and_cpu_kernels_agree() -> None:
    common = {
        "n": 17,
        "min_steps": 0,
        "max_steps": 400,
        "check_interval": 200,
        "tolerance": 0.0,
        "precision": "float64",
    }
    gpu = run_cavity(CavityCase(**common))  # type: ignore[arg-type]
    cpu = run_cavity(CavityCase(device="cpu", use_cuda_graph=False, **common))  # type: ignore[arg-type]
    np.testing.assert_allclose(gpu.ux, cpu.ux, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.usefixtures("gpu_lock")
def test_float32_and_float64_agree_on_a_short_run() -> None:
    common = {"n": 33, "min_steps": 0, "max_steps": 2000, "check_interval": 1000, "tolerance": 0.0}
    single = run_cavity(CavityCase(precision="float32", **common))  # type: ignore[arg-type]
    double = run_cavity(CavityCase(precision="float64", **common))  # type: ignore[arg-type]
    assert float(np.max(np.abs(single.ux - double.ux))) < 1e-5


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.usefixtures("gpu_lock")
def test_n129_steady_cavity_matches_ghia_at_the_tabulated_position_within_g5_tolerance() -> None:
    case = CavityCase(n=129)
    run = run_cavity(case)
    assert run.converged
    result = compare_with_ghia_re100(vertical_centreline(run.ux, case.u_lid))
    assert result["within_tolerance_at_tabulated_y"], result
