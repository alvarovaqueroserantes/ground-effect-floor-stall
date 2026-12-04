"""Numerical tests of the numba IMM prototype tick (linear algebra, discrete gradient, filter sanity, allocations)."""

from __future__ import annotations

import numpy as np
import pytest
from numba import njit

from benchmarks.spikes import imm_kernel as k
from benchmarks.spikes import imm_scenario as sc


def _spd(rng: np.random.Generator, n: int = k.NX) -> np.ndarray:
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def test_layout_constants() -> None:
    assert k.S_X == 0  # mech_update passes st directly as q
    assert k.P_XS + k.NX == k.P_TOL
    assert k.I_KR + k.NCORNER == k.N_IN
    assert k.C_HIST + k.MAX_NEWTON + 1 == k.C_NONCONV


def test_read_tsc_uses_rdtscp() -> None:
    @njit(cache=False, nogil=True, fastmath=False)
    def uncached_read() -> np.uint64:
        return k.rdtscp()

    first = int(uncached_read())
    second = int(uncached_read())

    assert second > first
    assembly = uncached_read.inspect_asm(uncached_read.signatures[0]).lower()
    assert "rdtscp" in assembly


@pytest.mark.skipif(not k.QPC_AVAILABLE, reason="Windows QueryPerformanceCounter timer")
def test_windows_tick_timer_uses_qpc_and_is_monotonic() -> None:
    @njit(cache=False, nogil=True, fastmath=False)
    def uncached_qpc_read() -> np.uint64:
        return k.query_performance_counter()

    first = int(k.tick_timer())
    second = int(k.tick_timer())
    compiled = int(uncached_qpc_read())

    assert k.TICK_TIMER_NAME == "QueryPerformanceCounter"
    assert k.QPC_COUNTER_FREQUENCY > 0
    assert k.QPC_TICKS_PER_NS > 0.0
    assert first > 0
    assert second >= first
    assert compiled >= second
    assembly = uncached_qpc_read.inspect_asm(uncached_qpc_read.signatures[0]).lower()
    assert "callq" in assembly


def test_timer_read_diagnostic_kernels_compile_and_preserve_the_control_sink() -> None:
    assert int(k.timer_read_loop(0)) == 0
    assert int(k.timer_read_control_loop(0)) == 0
    assert int(k.timer_read_control_loop(4)) == 4
    k.timer_read_loop(8)
    assert k.timer_read_loop.nopython_signatures


def test_lu_matches_numpy_with_pivoting() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((k.NX, k.NX))
    a[0, 0] = 0.0  # forces a row exchange
    b = rng.standard_normal(k.NX)
    lu = a.copy()
    piv = np.zeros(k.NX, dtype=np.int64)
    assert k.lu_factor(lu, piv, k.NX)
    x = b.copy()
    k.lu_solve(lu, piv, x, k.NX)
    np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
    assert not k.lu_factor(np.zeros((k.NX, k.NX)), piv, k.NX)


def test_joseph_scalar_equals_literal_joseph_form() -> None:
    rng = np.random.default_rng(1)
    p = _spd(rng)
    h = rng.standard_normal(k.NX)
    r = 0.7
    expected_gain = p @ h / (h @ p @ h + r)
    ident = np.eye(k.NX)
    literal = (ident - np.outer(expected_gain, h)) @ p @ (ident - np.outer(expected_gain, h)).T
    literal += r * np.outer(expected_gain, expected_gain)
    work_p = p.copy()
    u = np.zeros(k.NX)
    gain = np.zeros(k.NX)
    s = k.joseph_scalar(work_p, h, r, u, gain, k.NX)
    assert s == pytest.approx(h @ p @ h + r)
    np.testing.assert_allclose(gain, expected_gain, rtol=1e-12)
    np.testing.assert_allclose(work_p, literal, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(work_p, work_p.T)


def test_cholesky_check() -> None:
    rng = np.random.default_rng(2)
    lmat = np.zeros((k.NX, k.NX))
    p = _spd(rng)
    assert k.cholesky_ok(p, lmat, k.NX)
    np.testing.assert_allclose(np.tril(lmat), np.linalg.cholesky(p), rtol=1e-10)
    p[3, 3] = -1.0
    assert not k.cholesky_ok(p, lmat, k.NX)


def test_quad_form() -> None:
    rng = np.random.default_rng(3)
    p = _spd(rng)
    v = rng.standard_normal(k.NX)
    assert k.quad_form(p, v, k.NX) == pytest.approx(v @ p @ v, rel=1e-12)


@pytest.mark.parametrize("u", [-0.05, -1e-3, -1e-5, 0.0, 1e-5, 2e-3, 0.04])
def test_smooth_ramp_and_potential_derivatives(u: float) -> None:
    eps, k1, k2 = 2e-4, 4e5, 4e7
    r, dr = k.smooth_ramp(u, eps)
    assert r >= 0.0
    h = 1e-7
    fd = (k.smooth_ramp(u + h, eps)[0] - k.smooth_ramp(u - h, eps)[0]) / (2 * h)
    assert dr == pytest.approx(fd, rel=1e-5, abs=1e-7)
    # The antiderivative cancels terms of order k1 u^2 for u << 0, so the step and the absolute tolerance scale with
    # |u| and with the force scale k1 * eps (roundoff of the difference quotient, not of the potential difference).
    hp = 1e-3 * max(abs(u), eps)
    dpot = (k.ramp_potential(u + hp, eps, k1, k2) - k.ramp_potential(u - hp, eps, k1, k2)) / (2 * hp)
    assert dpot == pytest.approx(k1 * r + k2 * r * r, rel=1e-5, abs=1e-7 * k1 * eps)


def test_damper_is_dissipative_and_tangent_consistent() -> None:
    par = sc.build_params()
    for v in np.linspace(-0.5, 0.5, 41):
        secant = k.damper_secant(float(v), par)
        assert secant * v * v >= 0.0
    for v in (-0.3, -0.02, 0.01, 0.2):
        force = lambda s: k.damper_secant(s, par) * s  # noqa: E731
        fd = (force(v + 1e-6) - force(v - 1e-6)) / 2e-6
        assert k.damper_tangent(v, par) == pytest.approx(fd, rel=1e-6)


@pytest.fixture(scope="module")
def small_scenario() -> sc.Scenario:
    return sc.build_scenario(n_rows=8192, laps=2)


@pytest.fixture
def buffers() -> sc.KernelState:
    return sc.KernelState.allocate()


def _state_at(scenario: sc.Scenario, rng: np.random.Generator) -> np.ndarray:
    x = scenario.truth_x[rng.integers(0, scenario.truth_x.shape[0])].copy()
    return x


@pytest.mark.slow
def test_gradient_and_stiffness_match_energy_differences(small_scenario: sc.Scenario, buffers: sc.KernelState) -> None:
    rng = np.random.default_rng(4)
    par, geo = small_scenario.par, small_scenario.geo
    row = small_scenario.rows[100]
    x = _state_at(small_scenario, rng)
    attach = np.ones(k.NREG)
    k.gradient_and_linearization(x, row, 0.0, attach, par, geo, buffers.vec, buffers.mat)
    grad = buffers.vec[k.V_GM].copy()
    stiffness = buffers.mat[k.M_K, : k.NQ, : k.NQ].copy()
    scale = par[k.P_XS : k.P_XS + k.NX]
    for i in range(k.NX):
        step = 1e-6 * scale[i]
        lo, hi = x.copy(), x.copy()
        lo[i] -= step
        hi[i] += step
        fd = k.energy_difference(lo, hi, row, 0.0, par, geo, buffers.vec) / (2 * step)
        assert grad[i] == pytest.approx(fd, rel=1e-6, abs=1e-6 * max(1.0, abs(grad[i])))
    for j in range(k.NQ):
        step = 1e-7
        lo, hi = x.copy(), x.copy()
        lo[j] -= step
        hi[j] += step
        k.gradient_and_linearization(hi, row, 0.0, attach, par, geo, buffers.vec, buffers.mat)
        g_hi = buffers.vec[k.V_GM, : k.NQ].copy()
        k.gradient_and_linearization(lo, row, 0.0, attach, par, geo, buffers.vec, buffers.mat)
        g_lo = buffers.vec[k.V_GM, : k.NQ].copy()
        np.testing.assert_allclose(stiffness[:, j], (g_hi - g_lo) / (2 * step), rtol=1e-4, atol=1.0)


@pytest.mark.slow
def test_gonzalez_step_satisfies_discrete_gradient_identity(
    small_scenario: sc.Scenario, buffers: sc.KernelState
) -> None:
    rng = np.random.default_rng(5)
    par, geo = small_scenario.par, small_scenario.geo
    t = 2000
    x = small_scenario.truth_x[t - 1].copy()
    dxp = small_scenario.truth_x[t - 1] - small_scenario.truth_x[t - 2]
    attach = small_scenario.truth_attach[t].copy()
    corrections = k.gonzalez_step(
        x, dxp, small_scenario.rows[t], 0.0, attach, par, geo, buffers.vec, buffers.mat, buffers.piv, buffers.cnt, False
    )
    assert corrections <= 3
    assert buffers.cnt[k.C_NONCONV] == 0
    xn = buffers.vec[k.V_XN].copy()
    # Discrete-gradient property of the returned gradient: g . dx == H(xn) - H(x).
    dx = xn - x
    g = buffers.vec[k.V_G]
    dh = k.energy_difference(x, xn, small_scenario.rows[t], 0.0, par, geo, buffers.vec)
    assert float(g @ dx) == pytest.approx(dh, rel=1e-9, abs=1e-9)
    assert np.max(np.abs(xn - small_scenario.truth_x[t]) / par[k.P_XS : k.P_XS + k.NX]) < 1e-8
    del rng


@pytest.mark.slow
def test_filter_run_is_sane(small_scenario: sc.Scenario, buffers: sc.KernelState) -> None:
    par, geo, rows = small_scenario.par, small_scenario.geo, small_scenario.rows
    buffers.initialize(small_scenario.truth_x[-1], par)
    durations = np.zeros(rows.shape[0], dtype=np.uint64)
    nis = []
    row = 0
    for chunk in range(0, rows.shape[0], 512):
        row = k.run_timed(
            rows, row, 512, *buffers.args(), par, geo, buffers.vec, buffers.mat, buffers.piv, buffers.cnt,
            buffers.emit, False, False, durations, chunk,
        )  # fmt: skip
        nis.append(buffers.emit[k.E_NIS])
        assert np.all(np.isfinite(buffers.emit))
    cnt = buffers.cnt
    assert cnt[k.C_TICKS] == rows.shape[0]
    assert cnt[k.C_CHOLFAIL] == 0
    assert cnt[k.C_LUFAIL] == 0
    assert cnt[k.C_NONCONV] <= 0.01 * rows.shape[0]
    np.testing.assert_array_equal(buffers.p, buffers.p.T)
    assert np.all(np.linalg.eigvalsh(buffers.p) > 0.0)
    mu = buffers.st[k.S_MU : k.S_MU + k.NREG]
    assert np.all((mu > 0.0) & (mu < 1.0))
    assert 0.1 < float(np.median(nis)) < 30.0
    assert np.all(durations > 0)


@pytest.mark.slow
def test_kerb_variant_and_paced_runner(small_scenario: sc.Scenario, buffers: sc.KernelState) -> None:
    par, geo, rows = small_scenario.par, small_scenario.geo, small_scenario.rows
    buffers.initialize(small_scenario.truth_x[-1], par)
    durations = np.zeros(2048, dtype=np.uint64)
    k.run_timed(
        rows, 0, 2048, *buffers.args(), par, geo, buffers.vec, buffers.mat, buffers.piv, buffers.cnt, buffers.emit,
        False, True, durations, 0,
    )  # fmt: skip
    assert buffers.cnt[k.C_MECH] == 2 * 2048
    assert 0.0 <= buffers.st[k.S_W] <= 1.0
    assert np.all(np.isfinite(buffers.p))
    start_late = np.zeros(64, dtype=np.int64)
    emit_late = np.zeros(64, dtype=np.int64)
    tsc0 = float(k.read_tsc())
    k.run_paced(
        rows, 0, 64, buffers.st, buffers.p, buffers.off, par, geo, buffers.vec, buffers.mat, buffers.piv, buffers.cnt,
        buffers.emit, tsc0, 2000.0, 0, start_late, emit_late, 0,
    )  # fmt: skip
    assert np.all(start_late >= 0)
    assert np.all(emit_late >= start_late)


@pytest.mark.slow
def test_ticks_do_not_allocate(small_scenario: sc.Scenario, buffers: sc.KernelState) -> None:
    from numba.core.runtime import _nrt_python, rtsys

    par, geo, rows = small_scenario.par, small_scenario.geo, small_scenario.rows
    buffers.initialize(small_scenario.truth_x[-1], par)
    durations = np.zeros(1000, dtype=np.uint64)
    args = (par, geo, buffers.vec, buffers.mat, buffers.piv, buffers.cnt, buffers.emit)

    def call(n: int, kerb: bool) -> None:
        k.run_timed(rows, 0, n, *buffers.args(), *args, False, kerb, durations, 0)

    call(10, False)
    call(10, True)
    _nrt_python.memsys_enable_stats()
    for kerb in (False, True):
        s0 = rtsys.get_allocation_stats()
        for _ in range(20):
            call(0, kerb)
        s1 = rtsys.get_allocation_stats()
        for _ in range(20):
            call(1000, kerb)
        s2 = rtsys.get_allocation_stats()
        for field in s0._fields:
            assert getattr(s2, field) - getattr(s1, field) == getattr(s1, field) - getattr(s0, field), field


# ------------------------------------------------------------------------------------------ composite worst-case tick


def test_composite_layout_constants() -> None:
    assert k.CC_HIST + k.MAX_NEWTON_PLAN + 1 == k.CC_NONCONV
    assert k.CP_RMD + k.NMEAS_DENSE <= k.CP_FDSTEP < k.N_CPAR
    assert k.CS_HF + k.NHOLE == k.N_CST
    assert k.CS_AS + k.NREG * k.N_AS_CHANNELS == k.CS_HF
    assert len(sc.F2_HOLES_XF_Y_D_MM) == k.NHOLE


def test_composite_params_place_holes_on_the_plank() -> None:
    par = sc.build_params()
    cpar = sc.build_composite_params(par)
    a, b = sc.geometry_lengths()
    xs = cpar[k.CP_HX : k.CP_HX + k.NHOLE]
    assert np.all((xs < a) & (xs > -b))
    assert cpar[k.CP_TPL] == pytest.approx(0.005)
    np.testing.assert_allclose(cpar[k.CP_HAREA : k.CP_HAREA + 3][:2], np.pi * 0.04**2)
    assert cpar[k.CP_EVMIN] > 1.0


@pytest.mark.parametrize("dz", [-0.03, -0.028, 0.0])
def test_contact_gradient_and_stiffness_match_energy(dz: float) -> None:
    par = sc.build_params()
    cpar = sc.build_composite_params(par)
    vec = np.zeros((k.N_VEC, k.NX))
    mat = np.zeros((k.N_MAT, k.NX, k.NX))
    forces = np.zeros(k.NX)
    x = np.zeros(k.NX)
    x[k.IZ] = dz
    x[k.ITH] = 0.004
    x[k.IPH] = -0.002
    k.contact_terms(x, cpar, vec, mat, forces)
    grad = vec[k.V_GM, :3].copy()
    stiffness = mat[k.M_K, :3, :3].copy()
    assert np.all(forces[: k.NHOLE] >= 0.0)
    for i in range(3):
        step = 1e-7
        lo, hi = x.copy(), x.copy()
        lo[i] -= step
        hi[i] += step
        fd = k.contact_energy_difference(lo, hi, cpar) / (2 * step)
        assert grad[i] == pytest.approx(fd, rel=1e-5, abs=1e-3)
        vec_hi = np.zeros_like(vec)
        mat_hi = np.zeros_like(mat)
        vec_lo = np.zeros_like(vec)
        mat_lo = np.zeros_like(mat)
        k.contact_terms(hi, cpar, vec_hi, mat_hi, forces)
        k.contact_terms(lo, cpar, vec_lo, mat_lo, forces)
        np.testing.assert_allclose(
            stiffness[:, i], (vec_hi[k.V_GM, :3] - vec_lo[k.V_GM, :3]) / (2 * step), rtol=1e-4, atol=1.0
        )
    if dz <= -0.028:
        assert forces[: k.NHOLE].max() > 1.0


@pytest.fixture(scope="module")
def composite_setup(small_scenario: sc.Scenario) -> tuple[sc.KernelState, sc.CompositeState]:
    ks = sc.KernelState.allocate()
    ks.initialize(small_scenario.truth_x[-1], small_scenario.par)
    comp = sc.CompositeState.build(small_scenario)
    comp.initialize(float(small_scenario.rows[0, k.I_V]))
    return ks, comp


def _run_composite(  # noqa: PLR0917
    scenario: sc.Scenario,
    ks: sc.KernelState,
    comp: sc.CompositeState,
    row: int,
    n: int,
    n_sub: int,
    n_fixed: int,
    depth: int,
    force: bool,
) -> int:
    durations = np.zeros(max(n, 1), dtype=np.uint64)
    return int(
        k.run_timed_composite(
            scenario.rows, comp.yx, row, n, *ks.args(), scenario.par, scenario.geo, ks.vec, ks.mat, ks.piv, ks.emit,
            comp.cpar, comp.cst, comp.cvec, comp.kmat, comp.table, comp.ccnt, n_sub, n_fixed, k.MAX_NEWTON_PLAN, depth,
            force, k.NMEAS_DENSE, durations, 0,
        )
    )  # fmt: skip


@pytest.mark.slow
def test_composite_worst_case_does_the_planned_work(
    small_scenario: sc.Scenario, composite_setup: tuple[sc.KernelState, sc.CompositeState]
) -> None:
    ks, comp = composite_setup
    comp.ccnt[:] = 0
    ticks = 300
    _run_composite(small_scenario, ks, comp, 0, ticks, 2, k.MAX_NEWTON_PLAN, k.BISECTION_DEPTH_PLAN, True)
    cc = comp.ccnt
    substeps = 2 * 2 * ticks
    assert cc[k.CC_TICKS] == ticks
    assert cc[k.CC_MECH] == 2 * ticks
    assert cc[k.CC_SUBSTEPS] == substeps
    assert cc[k.CC_HIST + k.MAX_NEWTON_PLAN] == substeps
    assert cc[k.CC_TRIALS] == substeps * k.MAX_NEWTON_PLAN * (k.BISECTION_DEPTH_PLAN + 1)
    assert cc[k.CC_LUFAIL] == 0
    assert cc[k.CC_CHOLFAIL] == 0
    assert np.all(np.isfinite(ks.emit))
    assert np.all(np.isfinite(comp.cst))
    np.testing.assert_array_equal(ks.p, ks.p.T)
    assert np.all(np.linalg.eigvalsh(ks.p) > 0.0)
    assert np.all(np.linalg.eigvalsh(comp.kmat[k.KM_P]) > 0.0)
    iota = comp.cst[k.CS_IOTA : k.CS_IOTA + k.NREG]
    assert np.all((iota >= 0.0) & (iota <= 1.0))


@pytest.mark.slow
def test_composite_adaptive_step_keeps_the_discrete_gradient_identity(small_scenario: sc.Scenario) -> None:
    par, geo = small_scenario.par, small_scenario.geo
    cpar = sc.build_composite_params(par)
    vec = np.zeros((k.N_VEC, k.NX))
    mat = np.zeros((k.N_MAT, k.NX, k.NX))
    cvec = np.zeros((k.N_CVEC, k.NX))
    ccnt = np.zeros(k.N_CCNT, dtype=np.int64)
    piv = np.zeros(k.NX, dtype=np.int64)
    t = 3000
    x = small_scenario.truth_x[t - 1].copy()
    x[k.IZ] -= 0.02  # push the plank towards the ground so that contact forces are not negligible
    dxp = small_scenario.truth_x[t - 1] - small_scenario.truth_x[t - 2]
    attach = small_scenario.truth_attach[t].copy()
    row = small_scenario.rows[t]
    corrections = k.gonzalez_step_composite(
        x, dxp, row, 0.0, attach, par, cpar, geo, vec, mat, piv, cvec, ccnt, par[k.P_DT], 0, k.MAX_NEWTON_PLAN, 3,
        False,
    )  # fmt: skip
    assert corrections <= k.MAX_NEWTON_PLAN
    assert ccnt[k.CC_NONCONV] == 0
    xn = vec[k.V_XN].copy()
    dh = k.energy_difference(x, xn, row, 0.0, par, geo, vec) + k.contact_energy_difference(x, xn, cpar)
    assert float(vec[k.V_G] @ (xn - x)) == pytest.approx(dh, rel=1e-9, abs=1e-9)


@pytest.mark.slow
def test_composite_ticks_do_not_allocate(
    small_scenario: sc.Scenario, composite_setup: tuple[sc.KernelState, sc.CompositeState]
) -> None:
    from numba.core.runtime import _nrt_python, rtsys

    ks, comp = composite_setup
    _run_composite(small_scenario, ks, comp, 0, 5, 2, 8, 3, True)
    _nrt_python.memsys_enable_stats()
    s0 = rtsys.get_allocation_stats()
    for _ in range(10):
        _run_composite(small_scenario, ks, comp, 0, 0, 2, 8, 3, True)
    s1 = rtsys.get_allocation_stats()
    for _ in range(10):
        _run_composite(small_scenario, ks, comp, 0, 20, 2, 8, 3, True)
    s2 = rtsys.get_allocation_stats()
    for field in s0._fields:
        assert getattr(s2, field) - getattr(s1, field) == getattr(s1, field) - getattr(s0, field), field
