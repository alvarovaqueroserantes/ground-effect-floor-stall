"""Synthetic replay scenario for the IMM latency spike: parameters, geometry, lap inputs, truth and measurements.

The scenario only has to exercise the tick's code paths realistically (Newton iteration counts, packer and tyre
nonlinearity, kerb strikes, mode hazards near thresholds, 1 kHz measurement updates). It is not a vehicle pack and
is never evidence about F2/F3 physics. Sourced scales carry knowledge-base ids; every other value is a spike assumption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import njit

from benchmarks.spikes import imm_kernel as k

DT = 1e-3
LAP_ROWS = 1 << 17

# Sourced scales (docs/knowledge_base.md).
F2_OVERALL_MASS_KG = 795.0  # vehicle-05: overall weight 795 kg with the driver on board
F2_WHEELBASE_M = 3.135  # vehicle-05: wheelbase 3135 mm
F2_OVERALL_WIDTH_M = 1.900  # vehicle-05: width 1900 mm (half-tracks below are assumptions inside this width)

PROVENANCE: dict[str, str] = {
    "mass_total_kg": "vehicle-05 (F2 overall weight with driver, 795 kg)",
    "wheelbase_m": "vehicle-05 (F2 wheelbase 3135 mm)",
    "wheel_rates_N_per_m": "spike assumption sized to the ~100-185 N/mm per corner inference of vehicle-14",
    "tyre_rate_N_per_m": "spike assumption inside the 450-600 N/mm F1 front tyre range of vehicle-18 (unverifiable)",
    "packer_smoothing_m": "docs/equations.md section 3 (0.2 mm softplus width); smooth ramp with closed-form potential",
    "kerb_profile": "docs/equations.md section 2 FIM baseline (0 to +25 mm sawtooth on 0.8 m blocks, 12 m zones)",
    "hazard_structure": "docs/equations.md section 5 (switching, intrinsic lambda0 = c0 kappa_env U/L_f, Rice term)",
    "lag_constants": "docs/equations.md section 5 (c in [1, 8]); c_att=4, c_sep=2 chosen",
    "L_f_m": "docs/equations.md section 0 prior 0.5-1.5 m; 1.0 m chosen",
    "everything_else": "spike assumption (aero coefficients, gaps, thresholds, dampers, noise levels)",
}


def build_params() -> np.ndarray:
    """Parameter vector for :mod:`benchmarks.spikes.imm_kernel` (index constants ``P_*``)."""
    par = np.zeros(k.N_PAR)
    m_u = 38.0
    m_s = F2_OVERALL_MASS_KG - 4.0 * m_u
    a, b = geometry_lengths()
    par[k.P_DT] = DT
    par[k.P_MS] = m_s
    par[k.P_IYY] = 750.0
    par[k.P_IXX] = 250.0
    par[k.P_MU] = m_u
    par[k.P_G] = 9.81
    par[k.P_KW : k.P_KW + 4] = [120e3, 120e3, 140e3, 140e3]
    par[k.P_KP] = 400e3
    par[k.P_KP2] = 4e7
    par[k.P_GAPP] = 0.025
    par[k.P_EPSP] = 2e-4
    par[k.P_KT1] = 500e3
    par[k.P_KT2] = 5e6
    par[k.P_EPST] = 5e-4
    par[k.P_KARBF] = 40e3
    par[k.P_KARBR] = 25e3
    par[k.P_CB1] = 4500.0
    par[k.P_CB2] = 1800.0
    par[k.P_VKB] = 0.05
    par[k.P_CR1] = 7000.0
    par[k.P_CR2] = 2800.0
    par[k.P_VKR] = 0.05
    par[k.P_CPARZ] = 150.0
    par[k.P_CPARTH] = 150.0
    par[k.P_CPARPH] = 80.0
    par[k.P_CTYRE] = 120.0
    par[k.P_RHO] = 1.2
    par[k.P_H0R : k.P_H0R + 3] = [0.040, 0.040, 0.052]
    par[k.P_CZA : k.P_CZA + 3] = [0.95, 0.95, 1.10]
    par[k.P_HREF] = 0.030
    par[k.P_HOFF] = 0.012
    par[k.P_HMIN] = 0.002
    par[k.P_LOSS : k.P_LOSS + 3] = [0.25, 0.25, 0.15]
    par[k.P_HPITCH] = 0.22
    par[k.P_HROLL] = 0.18
    par[k.P_HS : k.P_HS + 3] = [0.020, 0.020, 0.030]
    par[k.P_BAND] = 0.005
    par[k.P_WS] = 5e-4
    par[k.P_LSW] = 500.0
    par[k.P_C0] = 0.01
    par[k.P_KENV] = 10.0
    par[k.P_LF] = 1.0
    par[k.P_BTH] = 0.1
    par[k.P_BPH] = 0.05
    par[k.P_BRE] = 0.001
    par[k.P_V0] = 60.0
    par[k.P_SZR] = 5e-4
    par[k.P_SZDR] = 0.02
    par[k.P_CATT] = 4.0
    par[k.P_CSEP] = 2.0
    par[k.P_RM : k.P_RM + 3] = [(2e-4) ** 2, (2e-4) ** 2, 30.0**2]
    masses = np.array([m_s, 750.0, 250.0, m_u, m_u, m_u, m_u])
    par[k.P_QD : k.P_QD + 7] = 1e-12
    par[k.P_QD + 7 : k.P_QD + 14] = (masses * np.array([0.002, 0.002, 0.002, 0.02, 0.02, 0.02, 0.02])) ** 2
    par[k.P_XS : k.P_XS + 7] = 0.01
    par[k.P_XS + 7 : k.P_XS + 14] = masses * 0.1
    # Scaled-residual tolerance: the float64 floor of this residual scaling is ~1e-13 to 1e-12 (measured while
    # building the spike), so 1e-10 is used instead of the 1e-13 of docs/equations.md section 3.
    par[k.P_TOL] = 1e-10
    par[k.P_JIT] = 1e-9
    par[k.P_CUSUM] = 0.01
    par[k.P_H0RR] = 0.060
    par[k.P_MUMIN] = 1e-9
    # Static preloads: corner springs carry the sprung weight at x = 0; tyres carry spring load plus unsprung weight.
    g = par[k.P_G]
    corner_load = np.array([b, b, a, a]) / F2_WHEELBASE_M * m_s * g / 2.0
    par[k.P_DEL0 : k.P_DEL0 + 4] = corner_load / par[k.P_KW : k.P_KW + 4]
    for i in range(4):
        par[k.P_DT0 + i] = _tyre_compression_for(corner_load[i] + m_u * g, par)
    return par


def geometry_lengths() -> tuple[float, float]:
    """Front and rear axle distances from the centre of gravity (46 % of the wheelbase ahead: spike assumption)."""
    a = 0.46 * F2_WHEELBASE_M
    return a, F2_WHEELBASE_M - a


def build_geometry() -> np.ndarray:
    """Constant sensitivity rows (corner deflection, region gap, rear ride height) with respect to q."""
    a, b = geometry_lengths()
    half_track = (0.80, 0.78)
    corners = [(a, half_track[0]), (a, -half_track[0]), (-b, half_track[1]), (-b, -half_track[1])]
    regions = [(-0.35, 0.40), (-0.35, -0.40), (1.10, 0.0)]
    geo = np.zeros((k.N_GEO, k.NQ))
    for i, (xc, yc) in enumerate(corners):
        geo[k.G_CORNER + i, k.IZ] = -1.0
        geo[k.G_CORNER + i, k.ITH] = xc
        geo[k.G_CORNER + i, k.IPH] = -yc
        geo[k.G_CORNER + i, k.IZU + i] = 1.0
    for r, (xr, yr) in enumerate(regions):
        geo[k.G_REGION + r, k.IZ] = 1.0
        geo[k.G_REGION + r, k.ITH] = -xr
        geo[k.G_REGION + r, k.IPH] = yr
    geo[k.G_REAR, k.IZ] = 1.0
    geo[k.G_REAR, k.ITH] = b
    return geo


def _tyre_compression_for(load: float, par: np.ndarray) -> float:
    lo, hi = 0.0, 0.1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        r, _ = k.smooth_ramp(mid, par[k.P_EPST])
        if par[k.P_KT1] * r + par[k.P_KT2] * r * r < load:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _periodic_noise(rng: np.random.Generator, n: int, *, dt: float, rms: float, f_lo: float, f_hi: float) -> np.ndarray:
    """Lap-periodic Gaussian signal with a 1/f^2 spectrum between f_lo and f_hi, scaled to ``rms``."""
    freqs = np.fft.rfftfreq(n, dt)
    amp = np.zeros_like(freqs)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    amp[band] = 1.0 / freqs[band]
    spectrum = amp * (rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size))
    signal = np.fft.irfft(spectrum, n)
    return signal * (rms / float(np.sqrt(np.mean(signal**2))))


@dataclass
class Scenario:
    """Inputs (with measurements), parameters, geometry, truth trajectory and metadata of one synthetic lap."""

    rows: np.ndarray
    par: np.ndarray
    geo: np.ndarray
    truth_x: np.ndarray
    truth_attach: np.ndarray
    kerb_used: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


def make_inputs(n_rows: int = LAP_ROWS, seed: int = 20260914) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Lap-periodic speed, accelerations, road heights, kerb zones and kerb-branch priors (no measurements yet)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows) * DT
    omega = 2.0 * math.pi / (n_rows * DT)
    rows = np.zeros((n_rows, k.N_IN))
    speed = 60.0 + 15.0 * np.sin(3 * omega * t) + 8.0 * np.sin(7 * omega * t + 1.0)
    rows[:, k.I_V] = speed
    rows[:, k.I_AX] = 15.0 * 3 * omega * np.cos(3 * omega * t) + 8.0 * 7 * omega * np.cos(7 * omega * t + 1.0)
    curvature = 0.003 * np.sin(5 * omega * t) + 0.001 * np.sin(11 * omega * t + 0.3)
    rows[:, k.I_AY] = speed**2 * curvature
    delay = round(F2_WHEELBASE_M / 60.0 / DT)
    left = _periodic_noise(rng, n_rows, dt=DT, rms=1.0e-3, f_lo=0.5, f_hi=100.0)
    right = _periodic_noise(rng, n_rows, dt=DT, rms=1.0e-3, f_lo=0.5, f_hi=100.0)
    bumps = np.zeros(n_rows)
    for centre in np.linspace(0.1, 0.9, 6) * n_rows:
        width = 40
        idx = np.arange(int(centre), int(centre) + width) % n_rows
        bumps[idx] += 0.5 * 0.010 * (1.0 - np.cos(2.0 * math.pi * np.arange(width) / width))
    left += bumps
    right += bumps
    rows[:, k.I_ZR + 0] = left
    rows[:, k.I_ZR + 1] = right
    rows[:, k.I_ZR + 2] = np.roll(left, delay)
    rows[:, k.I_ZR + 3] = np.roll(right, delay)
    kerb_left = np.zeros(n_rows)
    kerb_right = np.zeros(n_rows)
    kerb_prior = np.zeros(n_rows)
    kerb_used = np.zeros(n_rows)
    zone_rows = 250
    zones = []
    for z, start in enumerate((np.array([0.18, 0.41, 0.63, 0.86]) * n_rows).astype(int)):
        idx = np.arange(start, start + zone_rows) % n_rows
        block = 16  # 0.8 m at ~50 m/s and 1 kHz
        saw = 0.025 * ((np.arange(zone_rows) % block) / block)
        target = kerb_left if z % 2 == 0 else kerb_right
        target[idx] += saw
        prior_idx = np.arange(start, start + zone_rows + delay) % n_rows
        kerb_prior[prior_idx] = 0.5
        used = z != 3
        if used:
            kerb_used[prior_idx] = 1.0
        zones.append(
            {"start_row": int(start), "rows": zone_rows, "side": "left" if z % 2 == 0 else "right", "used": used}
        )
    rows[:, k.I_KR + 0] = kerb_left
    rows[:, k.I_KR + 1] = kerb_right
    rows[:, k.I_KR + 2] = np.roll(kerb_left, delay)
    rows[:, k.I_KR + 3] = np.roll(kerb_right, delay)
    rows[:, k.I_PK] = kerb_prior
    meta = {
        "rows": n_rows,
        "dt_s": DT,
        "speed_m_s": {"min": float(speed.min()), "max": float(speed.max())},
        "lateral_acc_abs_max_m_s2": float(np.abs(rows[:, k.I_AY]).max()),
        "road_rms_m": 1.0e-3,
        "rear_wheel_delay_rows": delay,
        "kerb_zones": zones,
        "seed": seed,
    }
    return rows, kerb_used, meta


# cache=False: numba does not invalidate a cached caller when a callee in another module changes, and the truth
# generator calls imm_kernel.gonzalez_step. Scenario generation is not part of the timed tick.
@njit(cache=False, nogil=True, fastmath=False)
def truth_run(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    rows: np.ndarray,
    kerb_used: np.ndarray,
    x: np.ndarray,
    attach: np.ndarray,
    stalled: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    dxp: np.ndarray,
    out_x: np.ndarray,
    out_att: np.ndarray,
) -> None:
    """Integrate the truth with a deterministic relay per region (stall below h_s, reattach above h_s + band)."""
    n = rows.shape[0]
    for t in range(n):
        speed = max(rows[t, k.I_V], 1.0)
        for r in range(k.NREG):
            gap = par[k.P_H0R + r]
            for a in range(k.NQ):
                gap += geo[k.G_REGION + r, a] * x[a]
            if stalled[r] == 0.0 and gap < par[k.P_HS + r]:
                stalled[r] = 1.0
            elif stalled[r] == 1.0 and gap > par[k.P_HS + r] + par[k.P_BAND]:
                stalled[r] = 0.0
            target = 1.0 - stalled[r]
            c_lag = par[k.P_CATT] if target > attach[r] else par[k.P_CSEP]
            tau = c_lag * par[k.P_LF] / speed
            attach[r] = target + (attach[r] - target) * math.exp(-par[k.P_DT] / tau)
        k.gonzalez_step(x, dxp, rows[t], kerb_used[t], attach, par, geo, vec, mat, piv, cnt, False)
        for i in range(k.NX):
            dxp[i] = vec[k.V_XN, i] - x[i]
            x[i] = vec[k.V_XN, i]
            out_x[t, i] = x[i]
        for r in range(k.NREG):
            out_att[t, r] = attach[r]


@njit(cache=False, nogil=True, fastmath=False)
def measure_truth(truth_x: np.ndarray, par: np.ndarray, geo: np.ndarray, out: np.ndarray) -> None:
    """Noise-free damper pots (FL, RR) and FL pushrod spring load from the truth states."""
    corn = np.zeros(k.NCORNER)
    for t in range(truth_x.shape[0]):
        k.corner_deflections(truth_x[t], par, geo, corn, 0)
        force, _ = k.spring_force(corn[0], 0, par)
        out[t, 0] = corn[0]
        out[t, 1] = corn[3]
        out[t, 2] = force


def build_scenario(n_rows: int = LAP_ROWS, seed: int = 20260914, laps: int = 3) -> Scenario:
    """Inputs for one lap, truth after ``laps`` repetitions (transients decayed), measurements with noise."""
    par = build_params()
    geo = build_geometry()
    rows, kerb_used, meta = make_inputs(n_rows, seed)
    state = KernelState.allocate()
    x = np.zeros(k.NX)
    attach = np.ones(k.NREG)
    stalled = np.zeros(k.NREG)
    dxp = np.zeros(k.NX)
    out_x = np.zeros((n_rows, k.NX))
    out_att = np.zeros((n_rows, k.NREG))
    start_of_last = np.zeros(k.NX)
    for lap in range(laps):
        if lap == laps - 1:
            start_of_last[:] = x
        truth_run(
            rows,
            kerb_used,
            x,
            attach,
            stalled,
            par,
            geo,
            state.vec,
            state.mat,
            state.piv,
            state.cnt,
            dxp,
            out_x,
            out_att,
        )
    clean = np.zeros((n_rows, 3))
    measure_truth(out_x, par, geo, clean)
    rng = np.random.default_rng(seed + 1)
    noise_sd = np.sqrt(par[k.P_RM : k.P_RM + 3])
    rows[:, k.I_Y : k.I_Y + 3] = clean + rng.standard_normal((n_rows, 3)) * noise_sd
    gaps = par[k.P_H0R : k.P_H0R + 3] + out_x[:, : k.NQ] @ geo[k.G_REGION : k.G_REGION + 3].T
    wrap = np.abs(out_x[-1] - start_of_last) / par[k.P_XS : k.P_XS + k.NX]
    meta.update(
        {
            "truth_laps_simulated": laps,
            "truth_newton_corrections_hist": state.cnt[k.C_HIST : k.C_HIST + k.MAX_NEWTON + 1].tolist(),
            "truth_region_gap_m": {
                "min": gaps.min(axis=0).tolist(),
                "max": gaps.max(axis=0).tolist(),
            },
            "truth_stalled_fraction": (out_att < 0.5).mean(axis=0).tolist(),
            "lap_wrap_state_jump_scaled_max": float(wrap.max()),
        }
    )
    return Scenario(rows=rows, par=par, geo=geo, truth_x=out_x, truth_attach=out_att, kerb_used=kerb_used, meta=meta)


@dataclass
class KernelState:
    """All preallocated kernel buffers (two mechanical copies for the kerb variant)."""

    st: np.ndarray
    p: np.ndarray
    off: np.ndarray
    st2: np.ndarray
    p2: np.ndarray
    off2: np.ndarray
    vec: np.ndarray
    mat: np.ndarray
    piv: np.ndarray
    cnt: np.ndarray
    emit: np.ndarray

    @classmethod
    def allocate(cls) -> KernelState:
        return cls(
            st=np.zeros(k.N_ST),
            p=np.zeros((k.NX, k.NX)),
            off=np.zeros((k.NREG, k.NX)),
            st2=np.zeros(k.N_ST),
            p2=np.zeros((k.NX, k.NX)),
            off2=np.zeros((k.NREG, k.NX)),
            vec=np.zeros((k.N_VEC, k.NX)),
            mat=np.zeros((k.N_MAT, k.NX, k.NX)),
            piv=np.zeros(k.NX, dtype=np.int64),
            cnt=np.zeros(k.N_CNT, dtype=np.int64),
            emit=np.zeros(k.N_EMIT),
        )

    def initialize(self, x0: np.ndarray, par: np.ndarray, mu0: float = 0.02) -> None:
        """Filter prior at the truth state of row 0: diagonal P0, zero offsets, mostly attached."""
        self.st[:] = 0.0
        self.st[k.S_X : k.S_X + k.NX] = x0
        self.st[k.S_MU : k.S_MU + k.NREG] = mu0
        self.st[k.S_XATT : k.S_XATT + k.NREG] = 1.0 - mu0
        self.p[:] = np.diag((0.1 * par[k.P_XS : k.P_XS + k.NX]) ** 2)
        self.off[:] = 0.0
        self.cnt[:] = 0
        self.emit[:] = 0.0
        self.st2[:] = self.st
        self.p2[:] = self.p
        self.off2[:] = self.off

    def reset_counters(self) -> None:
        self.cnt[:] = 0

    def args(self) -> tuple[np.ndarray, ...]:
        return (self.st, self.p, self.off, self.st2, self.p2, self.off2)


# ------------------------------------------------------------------------------------ composite worst-case tick inputs

# F2 designated plank holes (XF mm, Y mm, diameter mm): vehicle-03 and docs/equations.md section 0. The XF origin at the
# front-axle centreline is the ADR-0015 assumption (status estimated).
F2_HOLES_XF_Y_D_MM: tuple[tuple[float, float, float], ...] = (
    (1080.0, 90.0, 80.0),
    (1080.0, -90.0, 80.0),
    (2580.0, 0.0, 80.0),
    (630.0, 0.0, 50.0),
    (1830.0, 100.0, 50.0),
    (1830.0, -100.0, 50.0),
    (2310.0, 0.0, 50.0),
)
F2_PLANK_NEW_M = 0.005  # vehicle-03: 5 mm +/- 0.5 mm new

COMPOSITE_PROVENANCE: dict[str, str] = {
    "hole_positions": "vehicle-03 and docs/equations.md section 0 (F2 designated holes); XF origin per ADR-0015 "
    "(assumed front-axle centreline, status estimated); FIA Y converted to ISO y = -Y",
    "plank_thickness_m": "vehicle-03 (5 mm new)",
    "contact_stiffness_and_dead_band": "spike assumption sized to the KB verifier-added note on F1 2023 Art. 3.15.6 "
    "(~1000 N/mm after a 1 mm dead band; F1, no fact id)",
    "hole_static_ride_height_m": "spike assumption (32 mm at every hole, 27 mm static plank clearance)",
    "wear_law": "docs/equations.md section 3 form w' = k_A F v / (H_m A); k_A and H_m are spike assumptions",
    "kinematic_ou": "docs/equations.md section 1 structure (OU jerk, OU biases, correlation time 0.5-5 s); 2 s chosen",
    "road_filter": "docs/equations.md section 2 (rational shaping filters); coefficients are a spike assumption",
    "iota_table": "synthetic smooth table on a 0.5 m grid (docs/architecture.md 'CPU kernel', 0.5-1 m s-grid)",
    "events": "docs/equations.md section 7 (onset P(S) >= 0.5, offset below 0.3, minimum duration 2 tau_sep); "
    "sigma_t in the 20-50 ms range of section 1",
    "dense_channels": "spike assumption: 4 damper pots, 4 pushrod loads, 3 laser gaps (dense T2 of G10)",
}


def build_composite_params(par: np.ndarray) -> np.ndarray:
    """Composite parameter vector (``imm_kernel.CP_*``); see :data:`COMPOSITE_PROVENANCE`."""
    cpar = np.zeros(k.N_CPAR)
    a, _ = geometry_lengths()
    cpar[k.CP_KC] = 1.0e6
    cpar[k.CP_EPSC] = 2.0e-4
    cpar[k.CP_TPL] = F2_PLANK_NEW_M
    cpar[k.CP_DDB] = 1.0e-3
    cpar[k.CP_KA] = 1.0e-4
    cpar[k.CP_HM] = 1.0e8
    for i, (xf_mm, y_mm, d_mm) in enumerate(F2_HOLES_XF_Y_D_MM):
        cpar[k.CP_HX + i] = a - xf_mm / 1000.0
        cpar[k.CP_HY + i] = -y_mm / 1000.0
        cpar[k.CP_HAREA + i] = math.pi * (d_mm / 2000.0) ** 2
        cpar[k.CP_HRH0 + i] = 0.032
    cpar[k.CP_TAUJ] = 2.0
    cpar[k.CP_QJ] = 25.0
    cpar[k.CP_TAUB] = 2.0
    cpar[k.CP_QB] = 0.05
    cpar[k.CP_RKV] = 0.08**2
    cpar[k.CP_RKAX] = 0.5**2
    cpar[k.CP_RKNZ] = 0.5**2
    # Second-order low-pass biquad (normalized cutoff 0.05, Q = 0.707) as a shaping-filter cost stand-in.
    omega = 2.0 * math.pi * 0.05
    alpha = math.sin(omega) / (2.0 * 0.707)
    cos_w = math.cos(omega)
    a0 = 1.0 + alpha
    cpar[k.CP_RF : k.CP_RF + 5] = [
        (1.0 - cos_w) / 2.0 / a0,
        (1.0 - cos_w) / a0,
        (1.0 - cos_w) / 2.0 / a0,
        -2.0 * cos_w / a0,
        (1.0 - alpha) / a0,
    ]
    cpar[k.CP_DS] = 0.5
    cpar[k.CP_EVON] = 0.5
    cpar[k.CP_EVOFF] = 0.3
    cpar[k.CP_EVMIN] = 2.0 * par[k.P_CSEP] * par[k.P_LF] / 60.0 / par[k.P_DT]
    cpar[k.CP_SIGLOC] = 5.0
    cpar[k.CP_SIGT] = 0.035
    cpar[k.CP_RMD : k.CP_RMD + 4] = (2e-4) ** 2
    cpar[k.CP_RMD + 4 : k.CP_RMD + 8] = 30.0**2
    cpar[k.CP_RMD + 8 : k.CP_RMD + 11] = (3e-4) ** 2
    cpar[k.CP_FDSTEP] = 1.0e-6
    return cpar


def iota_table(n_grid: int, seed: int = 20260916) -> np.ndarray:
    """Synthetic smooth lap-periodic iota_b table in [0, 1] (3 regions x ``n_grid``)."""
    rng = np.random.default_rng(seed)
    s = np.arange(n_grid) / n_grid
    table = np.zeros((k.NREG, n_grid))
    for r in range(k.NREG):
        phases = rng.uniform(0.0, 2.0 * math.pi, 3)
        table[r] = 0.5 + 0.2 * np.sin(2 * math.pi * 3 * s + phases[0]) + 0.1 * np.sin(2 * math.pi * 17 * s + phases[1])
    return np.clip(table, 0.0, 1.0)


def dense_measurements(scenario: Scenario, cpar: np.ndarray, seed: int = 20260917) -> np.ndarray:
    """Dense channel set from the truth (4 pots, 4 pushrod spring loads, 3 region gaps) with Gaussian noise."""
    par, geo, truth = scenario.par, scenario.geo, scenario.truth_x
    q = truth[:, : k.NQ]
    deflection = q @ geo[k.G_CORNER : k.G_CORNER + k.NCORNER].T + par[k.P_DEL0 : k.P_DEL0 + k.NCORNER]
    out = np.zeros((truth.shape[0], k.NMEAS_DENSE))
    out[:, : k.NCORNER] = deflection
    for c in range(k.NCORNER):
        u = deflection[:, c] - par[k.P_GAPP]
        eps = par[k.P_EPSP]
        s = np.sqrt(u * u + eps * eps)
        ramp = np.where(u >= 0.0, 0.5 * (u + s), 0.5 * eps * eps / (s - u))
        out[:, k.NCORNER + c] = par[k.P_KW + c] * deflection[:, c] + par[k.P_KP] * ramp + par[k.P_KP2] * ramp * ramp
    out[:, 2 * k.NCORNER :] = par[k.P_H0R : k.P_H0R + k.NREG] + q @ geo[k.G_REGION : k.G_REGION + k.NREG].T
    rng = np.random.default_rng(seed)
    noise_sd = np.sqrt(cpar[k.CP_RMD : k.CP_RMD + k.NMEAS_DENSE])
    return out + rng.standard_normal(out.shape) * noise_sd


@dataclass
class CompositeState:
    """Buffers and inputs of the composite worst-case tick (the mechanical buffers stay in :class:`KernelState`)."""

    cpar: np.ndarray
    cst: np.ndarray
    cvec: np.ndarray
    kmat: np.ndarray
    ccnt: np.ndarray
    table: np.ndarray
    yx: np.ndarray
    config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def build(cls, scenario: Scenario) -> CompositeState:
        cpar = build_composite_params(scenario.par)
        speed = scenario.rows[:, k.I_V]
        lap_length_m = float(speed.sum() * scenario.par[k.P_DT])
        n_grid = max(16, math.ceil(lap_length_m / cpar[k.CP_DS]))
        state = cls(
            cpar=cpar,
            cst=np.zeros(k.N_CST),
            cvec=np.zeros((k.N_CVEC, k.NX)),
            kmat=np.zeros((k.N_KMAT, k.NK, k.NK)),
            ccnt=np.zeros(k.N_CCNT, dtype=np.int64),
            table=iota_table(n_grid),
            yx=dense_measurements(scenario, cpar),
        )
        state.config = {
            "mechanical_copies": 2,
            "substeps_per_copy": k.KERB_SUBSTEPS_PLAN,
            "newton_corrections_forced": k.MAX_NEWTON_PLAN,
            "bisection_depth_forced": k.BISECTION_DEPTH_PLAN,
            "bisection_interpretation": "step halving of each Newton correction (fractions 1, 1/2, 1/4, 1/8), all "
            "fractions evaluated on every correction, full linearization per trial, no reuse of the accepted trial",
            "plank_holes_with_contact": k.NHOLE,
            "dense_scalar_mechanical_updates": k.NMEAS_DENSE,
            "kinematic_block": f"{k.NK} states, dense predict, 3 scalar updates (placeholder, not fed back)",
            "road_filter_sections": k.NRF,
            "iota_table_points_per_region": int(n_grid),
            "margin_decomposition": "4-node Gauss-Legendre Aumann-Shapley over 4 channels per region (placeholder)",
            "provenance": COMPOSITE_PROVENANCE,
        }
        return state

    def initialize(self, speed0: float) -> None:
        self.cst[:] = 0.0
        self.cst[k.CS_K + 1] = speed0
        self.kmat[:] = 0.0
        self.kmat[k.KM_P] = np.diag([1.0, 0.25, 1.0, 10.0, 0.05, 0.05, 0.05])
        self.cvec[:] = 0.0
        self.ccnt[:] = 0

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.cst.copy(), self.kmat.copy()

    def restore(self, snap: tuple[np.ndarray, np.ndarray]) -> None:
        self.cst[:] = snap[0]
        self.kmat[:] = snap[1]
        self.ccnt[:] = 0
