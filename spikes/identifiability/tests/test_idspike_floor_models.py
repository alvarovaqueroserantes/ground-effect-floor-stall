"""Unit tests for the floor-attachment kernels of the model-class recovery spike."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest
from idspike.common import MM, logistic, smoothstep, wilson_interval
from idspike.floor_models import (
    gk_candidate,
    load_coefficient,
    map_least_squares,
    preisach_candidate,
    relay_filter,
    relay_meanfield,
    simulate_gk_truth,
    simulate_preisach_truth,
    simulate_relay_truth,
    two_mode_least_squares,
)

DT = 1.0e-3


def _sweep(levels_mm: list[float], seconds_per_leg: float) -> np.ndarray:
    """Piecewise-linear gap trace through the given levels (metres)."""
    pieces = []
    for a, b in pairwise(levels_mm):
        n = round(seconds_per_leg / DT)
        pieces.append(np.linspace(a, b, n, endpoint=False))
    pieces.append(np.array([levels_mm[-1]]))
    return np.concatenate(pieces) * MM


def test_smoothstep_and_logistic_limits() -> None:
    assert smoothstep(-2.0) == 0.0
    assert smoothstep(2.0) == 1.0
    assert smoothstep(0.0) == pytest.approx(0.5)
    xs = np.linspace(-1.0, 1.0, 101)
    vals = np.array([smoothstep(float(x)) for x in xs])
    assert np.all(np.diff(vals) >= 0.0)
    assert logistic(0.0) == pytest.approx(0.5)
    assert logistic(800.0) == pytest.approx(1.0)
    assert logistic(-800.0) == pytest.approx(0.0)


def test_wilson_interval_contains_rate() -> None:
    lo, hi = wilson_interval(18, 20)
    assert lo < 0.9 < hi
    assert wilson_interval(20, 20)[1] == 1.0


def test_relay_truth_static_loop_without_hazard() -> None:
    h = _sweep([30.0, 5.0, 30.0], 5.0)
    x, mode, n_hazard = simulate_relay_truth(h, DT, 14.0 * MM, 20.0 * MM, 0.01, 0.02, 0.0, np.ones(h.shape[0]))
    assert n_hazard == 0
    assert np.all((x >= 0.0) & (x <= 1.0))
    down = slice(0, h.shape[0] // 2)
    up = slice(h.shape[0] // 2, h.shape[0])
    # descending: attached until below h_s; ascending: stalled until above h_r
    stall_gap = h[down][np.argmax(mode[down] == 0)]
    reattach_gap = h[up][np.argmax(mode[up] == 1)]
    assert stall_gap == pytest.approx(14.0 * MM, abs=0.02 * MM)
    assert reattach_gap == pytest.approx(20.0 * MM, abs=0.02 * MM)


def test_relay_truth_unknown_history_starts_low_and_hazard_collapses_upper_branch() -> None:
    h_band = np.full(20_000, 17.0 * MM)
    x, mode, _ = simulate_relay_truth(h_band, DT, 14.0 * MM, 20.0 * MM, 0.01, 0.02, 0.0, np.ones(h_band.shape[0]))
    assert mode[0] == 0
    assert x[-1] < 1e-6
    # enter the band from above with a hazard of 2 1/s: the attached branch must collapse at the hazard rate
    rng = np.random.default_rng(0)
    lifetimes = []
    h = np.concatenate([np.full(10, 25.0 * MM), np.full(20_000, 17.0 * MM)])
    for _ in range(300):
        _, mode, n_hazard = simulate_relay_truth(h, DT, 14.0 * MM, 20.0 * MM, 0.01, 0.02, 2.0, rng.random(h.shape[0]))
        assert n_hazard <= 1
        attached = np.nonzero(mode[10:] == 0)[0]
        lifetimes.append((attached[0] if attached.size else h.shape[0]) * DT)
    assert np.mean(lifetimes) == pytest.approx(0.5, rel=0.2)


def test_gk_truth_loop_vanishes_at_slow_rates() -> None:
    def loop_area(seconds_per_leg: float) -> float:
        h = _sweep([30.0, 5.0, 30.0], seconds_per_leg)
        hdot = np.gradient(h, DT)
        x = simulate_gk_truth(h, hdot, DT, 17.0 * MM, 1.0 * MM, 0.05, 0.03)
        half = h.shape[0] // 2
        grid = np.linspace(8.0, 27.0, 200) * MM
        x_down = np.interp(grid, h[:half][::-1], x[:half][::-1])
        x_up = np.interp(grid, h[half:], x[half:])
        return float(np.mean(np.abs(x_up - x_down)))

    fast = loop_area(0.5)
    slow = loop_area(20.0)
    assert fast > 5.0 * slow
    assert slow < 0.02


def test_preisach_truth_partial_states_and_wiping_out() -> None:
    hs = np.linspace(12.0, 16.0, 8) * MM
    hr = hs + 5.0 * MM
    w = np.full(8, 1.0 / 8.0)
    h = _sweep([30.0, 14.0, 30.0, 5.0, 30.0], 4.0)
    x = simulate_preisach_truth(h, DT, hs, hr, w, 0.005, 0.01)
    n_leg = round(4.0 / DT)
    partial = x[n_leg]  # at 14 mm on the way down only the relays above 14 mm have stalled
    assert 0.2 < partial < 0.8
    assert x[2 * n_leg] == pytest.approx(1.0, abs=1e-3)  # back to 30 mm: fully attached again (wiping out)
    assert x[3 * n_leg] == pytest.approx(0.0, abs=1e-3)
    assert np.all((x >= 0.0) & (x <= 1.0))


def test_load_coefficient_is_monotone_in_attachment() -> None:
    h = np.full(5, 18.0 * MM)
    x = np.linspace(0.0, 1.0, 5)
    c = load_coefficient(h, x, 1.2, 15.0, 0.3, 20.0 * MM)
    assert np.all(np.diff(c) > 0.0)
    assert c[0] == pytest.approx(0.7 * c[-1])


def test_map_least_squares_recovers_linear_branches() -> None:
    rng = np.random.default_rng(1)
    n = 5000
    dh = rng.uniform(-0.01, 0.01, n)
    x = rng.uniform(0.0, 1.0, n)
    beta_true = np.array([0.9, 12.0, 0.3, 4.0])
    y = beta_true[0] + beta_true[1] * dh + x * (beta_true[2] + beta_true[3] * dh)
    beta, rss = map_least_squares(y, dh, x)
    assert np.allclose(beta, beta_true, rtol=1e-4, atol=1e-6)  # tiny ridge
    assert rss < 1e-8


def test_candidates_stay_in_unit_interval() -> None:
    rng = np.random.default_rng(2)
    h = (18.0 + 8.0 * np.sin(np.linspace(0.0, 40.0, 8000)) + rng.normal(0.0, 0.3, 8000)) * MM
    hdot = np.gradient(h, DT)
    out = np.empty(h.shape[0])
    gk_candidate(h, hdot, DT, 17.0 * MM, 0.5 * MM, 0.03, 0.02, out)
    assert np.all((out >= 0.0) & (out <= 1.0))
    hs = (15.0 + np.linspace(-1.0, 1.0, 6)) * MM
    preisach_candidate(h, DT, hs, hs + 4.0 * MM, 0.2 * MM, 500.0, 0.01, 0.02, out)
    assert np.all((out >= 0.0) & (out <= 1.0))
    relay_meanfield(h, DT, 15.0 * MM, 19.0 * MM, 0.2 * MM, 500.0, 1.0, 0.01, 0.02, out)
    assert np.all((out >= -1e-12) & (out <= 1.0 + 1e-12))


def _relay_record() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Noisy load record of a hazard-free relay (h_s = 14 mm, h_r = 21 mm) plus its mean-field map fit."""
    rng = np.random.default_rng(3)
    h = _sweep([30.0, 6.0, 30.0, 6.0, 30.0], 6.0)
    x_true, _, _ = simulate_relay_truth(h, DT, 14.0 * MM, 21.0 * MM, 0.015, 0.03, 0.0, np.ones(h.shape[0]))
    dh = 20.0 * MM - h
    y = load_coefficient(h, x_true, 1.2, 15.0, 0.25, 20.0 * MM) + rng.normal(0.0, 0.01, h.shape[0])
    x_mf = np.empty(h.shape[0])
    relay_meanfield(h, DT, 14.0 * MM, 21.0 * MM, 0.15 * MM, 500.0, 1e-6, 0.015, 0.03, x_mf)
    beta, rss = map_least_squares(y, dh, x_mf)
    return h, dh, y, beta, math.sqrt(rss / h.shape[0])


def test_relay_filter_prefers_true_thresholds_and_em_step_is_consistent() -> None:
    h, dh, y, beta, sigma = _relay_record()
    n = h.shape[0]
    post, xa, xs = np.empty(n), np.empty(n), np.empty(n)
    rest = (0.15 * MM, 500.0, 1e-6, 0.015, 0.03)
    ll_true = relay_filter(h, dh, y, DT, 14.0 * MM, 21.0 * MM, *rest, beta, sigma, post, xa, xs)
    beta2, sigma2 = two_mode_least_squares(y, dh, post, xa, xs)
    assert sigma2 == pytest.approx(0.01, rel=0.2)
    assert np.all((post >= 0.0) & (post <= 1.0))
    ll_true_em = relay_filter(h, dh, y, DT, 14.0 * MM, 21.0 * MM, *rest, beta2, sigma2, post, xa, xs)
    assert ll_true_em >= ll_true - 1.0  # the M-step does not degrade the likelihood
    ll_shifted = relay_filter(h, dh, y, DT, 16.0 * MM, 19.0 * MM, *rest, beta, sigma, post, xa, xs)
    assert ll_true > ll_shifted + 100.0


def test_finite_switching_rate_prices_delayed_switches() -> None:
    """Delaying switches that shifted thresholds require costs about lambda_sw per second of delay (not a hard ban)."""
    h, dh, y, beta, sigma = _relay_record()
    n = h.shape[0]
    post, xa, xs = np.empty(n), np.empty(n), np.empty(n)
    gaps = {}
    for lam_sw in (500.0, 5000.0):
        rest = (0.15 * MM, lam_sw, 1e-6, 0.015, 0.03)
        ll_true = relay_filter(h, dh, y, DT, 14.0 * MM, 21.0 * MM, *rest, beta, sigma, post, xa, xs)
        ll_shifted = relay_filter(h, dh, y, DT, 16.0 * MM, 19.0 * MM, *rest, beta, sigma, post, xa, xs)
        gaps[lam_sw] = ll_true - ll_shifted
    # 2 mm threshold shifts at 4 mm/s are 0.5 s delays per crossing; the penalty grows with the switching rate
    assert gaps[5000.0] > 3.0 * gaps[500.0]
    assert gaps[500.0] < 5000.0
