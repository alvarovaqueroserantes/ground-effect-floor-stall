"""Floor-attachment state models for the model-class recovery spike (``docs/equations.md`` section 5).

Stall coordinate: zeta = -h (gap h in metres), so the floor stalls when h < h_s and reattaches when
h > h_r = h_s + Delta.
The attachment X in [0, 1] enters the (speed-normalized) load linearly per branch (ADR-0003):

    C(h, X) = C_S(h) + X * (C_A(h) - C_S(h)),  C_A = C_A0 + C_A1 * (h_ref - h),  C_S = (1 - L) * C_A.

Two families of kernels live here:

* **Truth simulators** (hard relays, exact hazard draws, Gaussian-CDF static curve for GK). They are deliberately not
  identical to the candidates (reduced inverse crime, ADR-0008).
* **Candidate kernels** used for fitting: GK with a logistic static curve; a two-mode filter (IMM-style conditional
  means per mode, ``docs/architecture.md`` ADR 1) for relay + lag + hazard; a mean-field soft-relay Preisach bank.

All kernels are float64 numba functions. KB context: GK lag ``hysteresis-01``/``hysteresis-02``, rate-only loop of GK
``hysteresis-03``/``src-solvers-19``, static loop and unstable upper branch ``hysteresis-05``, Preisach bank
``hysteresis-13``, loss prior ``aero-20``, lag prior c in [1, 8] (``docs/equations.md`` section 5).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from idspike.common import logistic, smoothstep

LOG_2PI = math.log(2.0 * math.pi)
PROB_FLOOR = 1.0e-12
SATURATION_EPS = 1.0e-9
LLR_SKIP = 40.0  # beyond this log-likelihood ratio the losing mode's posterior weight is below exp(-40)

# Class labels used across the spike.
CLASS_GK = "gk_lag"
CLASS_RELAY = "relay_lag_hazard"
CLASS_PREISACH = "preisach_lag"
CLASSES = (CLASS_GK, CLASS_RELAY, CLASS_PREISACH)


# ----------------------------------------------------------------------------------------------------------------------
# Truth simulators
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit(cache=True)
def simulate_gk_truth(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray, hdot: np.ndarray, dt: float, h_c: float, sigma_w: float, tau1: float, tau2: float
) -> np.ndarray:
    """Lag-only GK-like truth: tau1 dX/dt + X = X0(h - tau2 dh/dt), X0 = Phi((h_eff - h_c) / sigma_w).

    Exact exponential update per step with the target held at the end-of-step value.
    """
    n = h.shape[0]
    x = np.empty(n)
    a = math.exp(-dt / tau1)
    xk = _normal_cdf((h[0] - tau2 * hdot[0] - h_c) / sigma_w)
    for k in range(n):
        target = _normal_cdf((h[k] - tau2 * hdot[k] - h_c) / sigma_w)
        xk = target + (xk - target) * a
        x[k] = xk
    return x


@njit(cache=True)
def simulate_relay_truth(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray,
    dt: float,
    h_s: float,
    h_r: float,
    tau_sep: float,
    tau_att: float,
    lam0: float,
    uniforms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Relay with hard thresholds, direction-dependent convective lag and in-band intrinsic hazard lam0 (A->S only).

    Unknown in-band history initializes on the low (stalled) branch (ADR-0004 item 5). Returns (X, mode, n_hazard),
    where mode is 1 for attached and ``n_hazard`` counts hazard-triggered A->S switches.
    """
    n = h.shape[0]
    x = np.empty(n)
    mode = np.empty(n, dtype=np.int8)
    p_haz = 1.0 - math.exp(-lam0 * dt)
    a_sep = math.exp(-dt / tau_sep)
    a_att = math.exp(-dt / tau_att)
    m = 1 if h[0] > h_r else 0
    xk = float(m)
    n_hazard = 0
    for k in range(n):
        hk = h[k]
        if m == 1:
            if hk < h_s:
                m = 0
            elif hk <= h_r and uniforms[k] < p_haz:
                m = 0
                n_hazard += 1
        elif hk > h_r:
            m = 1
        xk = 1.0 + (xk - 1.0) * a_att if m == 1 else xk * a_sep
        x[k] = xk
        mode[k] = m
    return x, mode, n_hazard


@njit(cache=True)
def simulate_preisach_truth(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray,
    dt: float,
    hs: np.ndarray,
    hr: np.ndarray,
    weights: np.ndarray,
    tau_sep: float,
    tau_att: float,
) -> np.ndarray:
    """Spanwise bank of hard relays (weights sum to 1) followed by a direction-dependent convective lag."""
    n = h.shape[0]
    nr = hs.shape[0]
    state = np.zeros(nr)
    for i in range(nr):
        state[i] = 1.0 if h[0] > hr[i] else 0.0
    a_sep = math.exp(-dt / tau_sep)
    a_att = math.exp(-dt / tau_att)
    xk = 0.0
    for i in range(nr):
        xk += weights[i] * state[i]
    x = np.empty(n)
    for k in range(n):
        hk = h[k]
        xstar = 0.0
        for i in range(nr):
            if state[i] > 0.5:
                if hk < hs[i]:
                    state[i] = 0.0
            elif hk > hr[i]:
                state[i] = 1.0
            xstar += weights[i] * state[i]
        a = a_att if xstar > xk else a_sep
        xk = xstar + (xk - xstar) * a
        x[k] = xk
    return x


def load_coefficient(  # noqa: PLR0917 - conventional physics argument order
    h: np.ndarray, x: np.ndarray, c_a0: float, c_a1: float, loss: float, h_ref: float
) -> np.ndarray:
    """Speed-normalized floor load C = F/q [m^2] for gap h and attachment X (monotone in X by construction)."""
    c_attached = c_a0 + c_a1 * (h_ref - h)
    c_stalled = (1.0 - loss) * c_attached
    return c_stalled + x * (c_attached - c_stalled)


# ----------------------------------------------------------------------------------------------------------------------
# Candidate kernels
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def gk_candidate(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray, hdot: np.ndarray, dt: float, h_c: float, width: float, tau1: float, tau2: float, x_out: np.ndarray
) -> None:
    """Candidate (a): GK lag with logistic static curve X0 = S((h - tau2 dh/dt - h_c) / width)."""
    n = h.shape[0]
    a = math.exp(-dt / tau1)
    xk = logistic((h[0] - tau2 * hdot[0] - h_c) / width)
    for k in range(n):
        target = logistic((h[k] - tau2 * hdot[k] - h_c) / width)
        xk = target + (xk - target) * a
        x_out[k] = xk


@njit(cache=True)
def preisach_candidate(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray,
    dt: float,
    hs: np.ndarray,
    hr: np.ndarray,
    w_s: float,
    lam_sw: float,
    tau_sep: float,
    tau_att: float,
    x_out: np.ndarray,
) -> None:
    """Candidate (c): equal-weight bank of mean-field soft relays followed by a direction-dependent lag.

    Each relay switches up with per-step probability p_sw * S((h - hr_i)/w_s) and down with p_sw * S((hs_i - h)/w_s),
    p_sw = 1 - exp(-lam_sw dt); the bank output is the expected fraction of attached relays.
    """
    n = h.shape[0]
    nr = hs.shape[0]
    inv_ws = 1.0 / w_s
    p_sw = 1.0 - math.exp(-lam_sw * dt)
    a_sep = math.exp(-dt / tau_sep)
    a_att = math.exp(-dt / tau_att)
    r = np.empty(nr)
    acc = 0.0
    for i in range(nr):
        r[i] = smoothstep((h[0] - hr[i]) * inv_ws)
        acc += r[i]
    xk = acc / nr
    for k in range(n):
        hk = h[k]
        acc = 0.0
        for i in range(nr):
            ri = r[i]
            # Saturated relays far from their switching threshold cannot change: skip the smooth-step evaluation.
            if ri == 1.0 and hk >= hs[i] + w_s:
                acc += 1.0
                continue
            if ri == 0.0 and hk <= hr[i] - w_s:
                continue
            up = p_sw * smoothstep((hk - hr[i]) * inv_ws)
            down = p_sw * smoothstep((hs[i] - hk) * inv_ws)
            ri = ri + (1.0 - ri) * up - ri * down
            if ri > 1.0 - SATURATION_EPS:
                ri = 1.0
            elif ri < SATURATION_EPS:
                ri = 0.0
            r[i] = ri
            acc += ri
        xstar = acc / nr
        a = a_att if xstar > xk else a_sep
        xk = xstar + (xk - xstar) * a
        x_out[k] = xk


@njit(cache=True)
def _relay_switch_probs(  # noqa: PLR0917 - numba kernels take positional arguments
    hk: float, h_s: float, h_r: float, inv_ws: float, p_sw: float, p_haz: float
) -> tuple[float, float]:
    s_down = smoothstep((h_s - hk) * inv_ws)
    s_up = smoothstep((hk - h_r) * inv_ws)
    in_band = (1.0 - s_down) * (1.0 - s_up)
    p_as = 1.0 - (1.0 - p_sw * s_down) * (1.0 - p_haz * in_band)
    p_sa = p_sw * s_up
    return p_as, p_sa


@njit(cache=True)
def relay_meanfield(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray,
    dt: float,
    h_s: float,
    h_r: float,
    w_s: float,
    lam_sw: float,
    lam0: float,
    tau_sep: float,
    tau_att: float,
    x_out: np.ndarray,
) -> None:
    """Open-loop (gap-only) expected attachment E[X] of candidate (b), for initialization and held-out prediction."""
    n = h.shape[0]
    inv_ws = 1.0 / w_s
    p_sw = 1.0 - math.exp(-lam_sw * dt)
    p_haz = 1.0 - math.exp(-lam0 * dt)
    a_sep = math.exp(-dt / tau_sep)
    a_att = math.exp(-dt / tau_att)
    mu_a = smoothstep((h[0] - h_r) * inv_ws)
    xa = 1.0
    xs = 0.0
    for k in range(n):
        p_as, p_sa = _relay_switch_probs(h[k], h_s, h_r, inv_ws, p_sw, p_haz)
        mu_s = 1.0 - mu_a
        pa = mu_a * (1.0 - p_as) + mu_s * p_sa
        ps = 1.0 - pa
        xa_m = (mu_a * (1.0 - p_as) * xa + mu_s * p_sa * xs) / pa if pa > PROB_FLOOR else xa
        xs_m = (mu_a * p_as * xa + mu_s * (1.0 - p_sa) * xs) / ps if ps > PROB_FLOOR else xs
        xa = 1.0 + (xa_m - 1.0) * a_att
        xs = xs_m * a_sep
        mu_a = pa
        x_out[k] = pa * xa + ps * xs


@njit(cache=True)
def relay_filter(  # noqa: PLR0917 - numba kernels take positional arguments
    h: np.ndarray,
    dh: np.ndarray,
    y: np.ndarray,
    dt: float,
    h_s: float,
    h_r: float,
    w_s: float,
    lam_sw: float,
    lam0: float,
    tau_sep: float,
    tau_att: float,
    beta: np.ndarray,
    sigma: float,
    post_a: np.ndarray,
    xbar_a: np.ndarray,
    xbar_s: np.ndarray,
) -> float:
    """Candidate (b) log-likelihood by a two-mode forward filter with per-mode conditional attachment means.

    Emission per mode m: y_k ~ N(b0 + b1 dh_k + xbar_m (d0 + d1 dh_k), sigma^2) with beta = (b0, b1, d0, d1). The mode
    posterior and conditional means are written to ``post_a``, ``xbar_a`` and ``xbar_s`` (used by the M-step).
    """
    n = h.shape[0]
    inv_ws = 1.0 / w_s
    p_sw = 1.0 - math.exp(-lam_sw * dt)
    p_haz = 1.0 - math.exp(-lam0 * dt)
    a_sep = math.exp(-dt / tau_sep)
    a_att = math.exp(-dt / tau_att)
    inv_2s2 = 0.5 / (sigma * sigma)
    log_norm = -0.5 * LOG_2PI - math.log(sigma)
    mu_a = smoothstep((h[0] - h_r) * inv_ws)
    xa = 1.0
    xs = 0.0
    ll = 0.0
    for k in range(n):
        p_as, p_sa = _relay_switch_probs(h[k], h_s, h_r, inv_ws, p_sw, p_haz)
        mu_s = 1.0 - mu_a
        pa = mu_a * (1.0 - p_as) + mu_s * p_sa
        pa = min(max(pa, PROB_FLOOR), 1.0 - PROB_FLOOR)
        ps = 1.0 - pa
        xa_m = (mu_a * (1.0 - p_as) * xa + mu_s * p_sa * xs) / pa
        xs_m = (mu_a * p_as * xa + mu_s * (1.0 - p_sa) * xs) / ps
        xa = 1.0 + (xa_m - 1.0) * a_att
        xs = xs_m * a_sep
        base = beta[0] + beta[1] * dh[k]
        gain = beta[2] + beta[3] * dh[k]
        ra = y[k] - (base + xa * gain)
        rs = y[k] - (base + xs * gain)
        ea = ra * ra * inv_2s2
        es = rs * rs * inv_2s2
        d = es - ea  # log-likelihood ratio in favour of the attached mode
        if d >= 0.0:
            if d > LLR_SKIP:
                mu_a = 1.0
                ll += log_norm - ea + (math.log(pa) if ps > 1.0e-8 else -ps)
            else:
                total = pa + ps * math.exp(-d)
                mu_a = pa / total
                ll += log_norm - ea + math.log(total)
        elif d < -LLR_SKIP:
            mu_a = 0.0
            ll += log_norm - es + (math.log(ps) if pa > 1.0e-8 else -pa)
        else:
            wa = pa * math.exp(d)
            total = wa + ps
            mu_a = wa / total
            ll += log_norm - es + math.log(total)
        post_a[k] = mu_a
        xbar_a[k] = xa
        xbar_s[k] = xs
    return ll


# ----------------------------------------------------------------------------------------------------------------------
# Linear map estimation (variable projection)
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _solve4(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    ridge = 1.0e-10 * (gram[0, 0] + gram[1, 1] + gram[2, 2] + gram[3, 3]) + 1.0e-300
    g = gram.copy()
    for i in range(4):
        g[i, i] += ridge
    return np.linalg.solve(g, rhs)


@njit(cache=True)
def map_least_squares(y: np.ndarray, dh: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares branch map for regressors (1, dh, X, X dh); returns (beta, residual sum of squares)."""
    n = y.shape[0]
    gram = np.zeros((4, 4))
    rhs = np.zeros(4)
    phi = np.empty(4)
    for k in range(n):
        phi[0] = 1.0
        phi[1] = dh[k]
        phi[2] = x[k]
        phi[3] = x[k] * dh[k]
        for i in range(4):
            rhs[i] += phi[i] * y[k]
            for j in range(i, 4):
                gram[i, j] += phi[i] * phi[j]
    for i in range(4):
        for j in range(i):
            gram[i, j] = gram[j, i]
    beta = _solve4(gram, rhs)
    rss = 0.0
    for k in range(n):
        r = y[k] - (beta[0] + beta[1] * dh[k] + x[k] * (beta[2] + beta[3] * dh[k]))
        rss += r * r
    return beta, rss


@njit(cache=True)
def two_mode_least_squares(
    y: np.ndarray, dh: np.ndarray, post_a: np.ndarray, xbar_a: np.ndarray, xbar_s: np.ndarray
) -> tuple[np.ndarray, float]:
    """Posterior-weighted least squares over both modes (M-step of candidate (b)); returns (beta, sigma)."""
    n = y.shape[0]
    gram = np.zeros((4, 4))
    rhs = np.zeros(4)
    for k in range(n):
        for mode in range(2):
            w = post_a[k] if mode == 0 else 1.0 - post_a[k]
            if w <= 0.0:
                continue
            xm = xbar_a[k] if mode == 0 else xbar_s[k]
            p0 = 1.0
            p1 = dh[k]
            p2 = xm
            p3 = xm * dh[k]
            ph = (p0, p1, p2, p3)
            for i in range(4):
                rhs[i] += w * ph[i] * y[k]
                for j in range(i, 4):
                    gram[i, j] += w * ph[i] * ph[j]
    for i in range(4):
        for j in range(i):
            gram[i, j] = gram[j, i]
    beta = _solve4(gram, rhs)
    wrss = 0.0
    for k in range(n):
        base = beta[0] + beta[1] * dh[k]
        gain = beta[2] + beta[3] * dh[k]
        ra = y[k] - (base + xbar_a[k] * gain)
        rs = y[k] - (base + xbar_s[k] * gain)
        wrss += post_a[k] * ra * ra + (1.0 - post_a[k]) * rs * rs
    sigma = math.sqrt(max(wrss / n, 1.0e-300))
    return beta, sigma


def gaussian_profile_loglik(rss: float, n: int) -> float:
    """Gaussian log-likelihood with the noise variance profiled out (sigma^2 = RSS / n)."""
    var = max(rss / n, 1.0e-300)
    return -0.5 * n * (math.log(2.0 * math.pi * var) + 1.0)
