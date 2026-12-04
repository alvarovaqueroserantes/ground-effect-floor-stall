from __future__ import annotations

import math

import numpy as np
import pytest

from ld_convert.signals import (
    band_grams,
    block_bootstrap,
    block_gram,
    change_fraction,
    contiguous_runs,
    distance_ratio_windows,
    fit_line,
    gram_corr,
    gram_ols,
    interval_histogram,
    lap_ids,
    pearson,
    same_position_pairs,
    signed_area,
    smooth,
    update_rows,
    update_rows_any,
)


def test_update_rows_on_sample_and_hold() -> None:
    clock = np.repeat(np.arange(10, dtype=np.float64), 2)
    rows = update_rows(clock)
    assert rows.tolist() == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    assert interval_histogram(rows) == {2: 9}
    assert change_fraction(clock) == pytest.approx(9 / 19)


def test_update_rows_any_survives_a_frozen_clock() -> None:
    frozen = np.zeros(6)
    moving = np.arange(6, dtype=np.float64)
    assert update_rows(frozen).tolist() == [0]
    assert update_rows_any([frozen, moving]).tolist() == [0, 1, 2, 3, 4, 5]


def test_smooth_preserves_constants_at_edges() -> None:
    np.testing.assert_allclose(smooth(np.full(20, 3.0), 7), 3.0)


def test_pearson_and_fit_guards() -> None:
    x = np.arange(50, dtype=np.float64)
    assert pearson(x, 2 * x + 1) == pytest.approx(1.0)
    assert math.isnan(pearson(x[:5], x[:5]))
    assert math.isnan(pearson(x, np.ones(50)))
    fit = fit_line(x, 3 * x - 2)
    assert fit.slope == pytest.approx(3.0)
    assert fit.intercept == pytest.approx(-2.0)
    assert fit.r2 == pytest.approx(1.0)
    assert math.isnan(fit_line(x[:3], x[:3]).slope)


def test_lap_ids_increment_on_resets() -> None:
    lap_time = np.array([0.0, 50.0, 100.0, 0.1, 50.0, 0.2])
    assert lap_ids(lap_time).tolist() == [0, 0, 0, 1, 1, 2]


def test_signed_area_orientation() -> None:
    x = np.array([0.0, 1.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert signed_area(x, y) == pytest.approx(1.0)
    assert signed_area(x[::-1], y[::-1]) == pytest.approx(-1.0)


def test_same_position_pairs_matches_repeated_laps() -> None:
    theta = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x = np.tile(100 * np.cos(theta), 2)
    y = np.tile(100 * np.sin(theta), 2)
    z = np.zeros_like(x)
    laps = np.repeat([0, 1], 400)
    a, b = same_position_pairs(x, y, z, laps, np.ones(800, dtype=bool), decimate=1, min_points=10)
    assert len(a) == 400
    np.testing.assert_array_equal(b - a, 400)


def test_block_gram_statistics_match_direct_estimates() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    y = 2.5 * x + 0.7 + rng.normal(scale=0.5, size=600)
    x[5] = np.nan
    blocks = np.repeat(np.arange(6), 100)
    grams = block_gram([x, y], blocks)
    assert grams.block_rows.tolist() == [99, 100, 100, 100, 100, 100]
    total = grams.total
    finite = np.isfinite(x)
    assert float(gram_corr(total, 0, 1)) == pytest.approx(pearson(x, y))
    slope, intercept = gram_ols(total, 1, [0], intercept=True)
    reference = fit_line(x[finite], y[finite])
    assert slope == pytest.approx(reference.slope)
    assert intercept == pytest.approx(reference.intercept)
    stacked = np.stack([total, total])
    np.testing.assert_allclose(gram_corr(stacked, 0, 1), float(gram_corr(total, 0, 1)))


def test_block_bootstrap_interval_and_guards() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=2000)
    y = 0.6 * x + rng.normal(size=2000)
    grams = block_gram([x, y], np.repeat(np.arange(20), 100))
    result = block_bootstrap(
        grams, lambda g: gram_corr(g, 0, 1), n_boot=400, rng=np.random.default_rng(1), min_block_rows=50
    )
    assert result.n_blocks == 20
    assert result.ci95[0] < result.estimate < result.ci95[1]
    assert 0.0 < result.se < 0.05
    single = block_bootstrap(
        block_gram([x, y], np.zeros(2000, dtype=np.int64)),
        lambda g: gram_corr(g, 0, 1),
        n_boot=10,
        rng=np.random.default_rng(1),
        min_block_rows=50,
    )
    assert math.isnan(single.se)
    assert single.n_blocks == 1


def test_contiguous_runs_split_on_breaks_and_ineligible_rows() -> None:
    eligible = np.array([True] * 6 + [False] + [True] * 5, dtype=bool)
    breaks = np.zeros(12, dtype=bool)
    breaks[3] = True
    assert contiguous_runs(eligible, breaks, min_length=3) == [(0, 3), (3, 6), (7, 12)]
    assert contiguous_runs(eligible, breaks, min_length=4) == [(7, 12)]


def test_band_grams_place_power_in_the_right_band() -> None:
    fs = 50.0
    t = np.arange(4096) / fs
    slow = 2.0 * np.sin(2 * np.pi * 0.5 * t)
    fast = 1.0 * np.sin(2 * np.pi * 5.0 * t)
    result = band_grams([slow, fast, slow + fast], [(0, len(t))], fs_hz=fs, nperseg=512, edges_hz=(0.0, 1.0, 3.0, 25.0))
    mean = result.mean()
    assert result.windows == 15
    assert mean[0, 0, 0] == pytest.approx(2.0, rel=0.05)  # amplitude^2 / 2
    assert mean[2, 1, 1] == pytest.approx(0.5, rel=0.05)
    assert mean[2, 0, 0] < 1e-3
    assert mean[0, 1, 1] < 1e-3
    combined = np.array([1.0, 1.0])
    assert combined @ mean[0, :2, :2] @ combined == pytest.approx(mean[0, 2, 2])


def test_distance_ratio_windows() -> None:
    steps = np.full(3000, 1.0)
    ratios = distance_ratio_windows(steps * 1.01, steps, window_m=1000.0)
    assert len(ratios) == 3
    np.testing.assert_allclose(ratios, 1.01)
