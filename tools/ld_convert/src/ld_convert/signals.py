"""Numerical helpers for the channel audit: update-row detection, smoothing, robust statistics and lap matching.

Pure numpy; no ldparser import.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


def update_rows(clock: FloatArray) -> IntArray:
    """Rows where a monotone-in-time clock channel changes value (plus row 0): the true telemetry updates.

    ACTI writes every channel at the log rate and repeats the last value until the simulator publishes a new sample.
    """
    changed = np.flatnonzero(np.diff(clock) != 0) + 1
    return np.concatenate([np.zeros(1, dtype=np.int64), changed.astype(np.int64)])


def update_rows_any(channels: Sequence[FloatArray]) -> IntArray:
    """Rows where any of several continuously varying channels changes value (plus row 0).

    More robust than a single clock channel, which can freeze (e.g. a stopped lap timer) while physics channels update.
    """
    if not channels:
        return np.zeros(1, dtype=np.int64)
    changed_any = np.any(np.vstack([np.diff(values) != 0 for values in channels]), axis=0)
    changed = np.flatnonzero(changed_any) + 1
    return np.concatenate([np.zeros(1, dtype=np.int64), changed.astype(np.int64)])


def interval_histogram(rows: IntArray) -> dict[int, int]:
    """Histogram of distances (in log samples) between consecutive update rows."""
    if len(rows) < 2:
        return {}
    values, counts = np.unique(np.diff(rows), return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts, strict=True)}


def change_fraction(values: FloatArray) -> float:
    """Fraction of consecutive samples whose value changes."""
    if len(values) < 2:
        return math.nan
    return float(np.mean(np.diff(values) != 0))


def smooth(values: FloatArray, window: int) -> FloatArray:
    """Centered moving average with edge normalization (length preserved)."""
    if window <= 1:
        return values.astype(np.float64, copy=True)
    kernel = np.ones(window, dtype=np.float64)
    total = np.convolve(values, kernel, mode="same")
    weight = np.convolve(np.ones_like(values, dtype=np.float64), kernel, mode="same")
    result: FloatArray = total / weight
    return result


def highpass(values: FloatArray, short: int, long: int) -> FloatArray:
    """Band-limited signal: short smoothing minus long smoothing."""
    return smooth(values, short) - smooth(values, long)


def pearson(x: FloatArray, y: FloatArray) -> float:
    """Pearson correlation, NaN when fewer than 10 finite pairs or zero variance."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return math.nan
    xs, ys = x[mask], y[mask]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return math.nan
    return float(np.corrcoef(xs, ys)[0, 1])


@dataclass(frozen=True, slots=True)
class Fit:
    """Least-squares fit ``y = slope * x (+ intercept)``."""

    slope: float
    intercept: float
    r2: float
    corr: float
    n: int


def fit_line(x: FloatArray, y: FloatArray, *, intercept: bool = True) -> Fit:
    """Ordinary least squares of ``y`` on ``x``; NaNs when fewer than 10 finite pairs."""
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 10 or np.std(x[mask]) == 0:
        return Fit(math.nan, math.nan, math.nan, math.nan, n)
    xs, ys = x[mask], y[mask]
    design = np.column_stack([xs, np.ones(n)]) if intercept else xs[:, None]
    coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
    residual = ys - design @ coef
    total = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / total if total > 0 else math.nan
    return Fit(float(coef[0]), float(coef[1]) if intercept else 0.0, r2, pearson(xs, ys), n)


def multi_fit(columns: list[FloatArray], y: FloatArray) -> tuple[list[float], float, int]:
    """OLS of ``y`` on several regressors plus intercept; returns (coefficients incl. intercept, R^2, n)."""
    stacked = np.column_stack([*columns, np.ones_like(y)])
    mask = np.all(np.isfinite(stacked), axis=1) & np.isfinite(y)
    n = int(mask.sum())
    if n < 10 + len(columns):
        return [math.nan] * (len(columns) + 1), math.nan, n
    coef, *_ = np.linalg.lstsq(stacked[mask], y[mask], rcond=None)
    residual = y[mask] - stacked[mask] @ coef
    total = float(np.sum((y[mask] - y[mask].mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / total if total > 0 else math.nan
    return [float(c) for c in coef], r2, n


def window_starts(length: int, window: int) -> IntArray:
    """Start indices of non-overlapping windows of ``window`` samples."""
    if window <= 0 or length <= window:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, length - window, window, dtype=np.int64)


def window_mean(values: FloatArray, starts: IntArray, window: int) -> FloatArray:
    """Mean of ``values`` over each window."""
    if len(starts) == 0:
        return np.zeros(0, dtype=np.float64)
    blocks = np.stack([values[s : s + window] for s in starts])
    result: FloatArray = blocks.mean(axis=1)
    return result


def window_all(mask: BoolArray, starts: IntArray, window: int) -> BoolArray:
    """True where every sample of a window satisfies ``mask``."""
    if len(starts) == 0:
        return np.zeros(0, dtype=np.bool_)
    return np.array([bool(mask[s : s + window].all()) for s in starts], dtype=np.bool_)


def lap_ids(lap_time: FloatArray, reset_drop_s: float = 1.0) -> IntArray:
    """Lap index per sample, incremented whenever the lap-time channel drops by more than ``reset_drop_s``."""
    resets = np.concatenate([[False], np.diff(lap_time) < -reset_drop_s])
    return np.cumsum(resets).astype(np.int64)


def signed_area(x: FloatArray, y: FloatArray) -> float:
    """Shoelace signed area of a closed polyline (negative = clockwise in a right-handed x-y plane)."""
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def same_position_pairs(
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
    laps: IntArray,
    eligible: BoolArray,
    *,
    decimate: int = 5,
    max_distance_m: float = 0.5,
    min_points: int = 100,
    max_laps: int = 8,
    chunk: int = 512,
) -> tuple[IntArray, IntArray]:
    """Index pairs of samples from different laps taken at (nearly) the same 3D position.

    Differencing a quantity across such pairs cancels everything that depends only on the position on track (road
    grade, bank, crossfall), which isolates the car's own response.
    """
    candidates = np.flatnonzero(eligible)[::decimate]
    lap_values = [int(v) for v in np.unique(laps[candidates])]
    lap_values = [v for v in lap_values if int(np.sum(laps[candidates] == v)) >= min_points][:max_laps]
    first: list[IntArray] = []
    second: list[IntArray] = []
    for i, lap_a in enumerate(lap_values):
        rows_a = candidates[laps[candidates] == lap_a]
        for lap_b in lap_values[i + 1 :]:
            rows_b = candidates[laps[candidates] == lap_b]
            for start in range(0, len(rows_a), chunk):
                part = rows_a[start : start + chunk]
                dist = np.sqrt(
                    (x[part, None] - x[None, rows_b]) ** 2
                    + (y[part, None] - y[None, rows_b]) ** 2
                    + (z[part, None] - z[None, rows_b]) ** 2
                )
                nearest = np.argmin(dist, axis=1)
                keep = dist[np.arange(len(part)), nearest] < max_distance_m
                first.append(part[keep])
                second.append(rows_b[nearest[keep]])
    if not first:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(first).astype(np.int64), np.concatenate(second).astype(np.int64)


@dataclass(frozen=True, slots=True)
class BlockGram:
    """Per-block Gram matrices of the design ``[c_0, ..., c_{m-1}, 1]`` over rows where every column is finite.

    Summing the blocks gives the full-sample Gram matrix, so any least-squares or correlation statistic can be
    recomputed for block-bootstrap replicates by re-weighting blocks, without touching the rows again.
    """

    grams: FloatArray
    block_rows: IntArray
    block_ids: IntArray

    @property
    def total(self) -> FloatArray:
        total: FloatArray = self.grams.sum(axis=0)
        return total

    def blocks_with_rows(self, min_rows: int) -> int:
        return int(np.sum(self.block_rows >= min_rows))


def block_gram(columns: Sequence[FloatArray], blocks: IntArray) -> BlockGram:
    """Build per-block Gram matrices of ``columns`` plus an intercept column, grouped by the block labels."""
    design = np.column_stack([*columns, np.ones(len(blocks), dtype=np.float64)])
    keep = np.all(np.isfinite(design), axis=1)
    design, labels = design[keep], blocks[keep]
    ids, inverse = np.unique(labels, return_inverse=True)
    k, d = len(ids), design.shape[1]
    grams = np.zeros((k, d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i, d):
            sums = np.bincount(inverse, weights=design[:, i] * design[:, j], minlength=k)
            grams[:, i, j] = sums
            grams[:, j, i] = sums
    rows = np.bincount(inverse, minlength=k).astype(np.int64)
    return BlockGram(grams=grams, block_rows=rows, block_ids=ids.astype(np.int64))


def gram_corr(gram: FloatArray, i: int, j: int) -> FloatArray:
    """Pearson correlation of design columns ``i`` and ``j`` from (a stack of) Gram matrices with intercept last."""
    n = gram[..., -1, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_i, mean_j = gram[..., i, -1] / n, gram[..., j, -1] / n
        cov = gram[..., i, j] / n - mean_i * mean_j
        var_i = gram[..., i, i] / n - mean_i**2
        var_j = gram[..., j, j] / n - mean_j**2
        result: FloatArray = cov / np.sqrt(var_i * var_j)
    return result


def gram_ols(gram: FloatArray, y: int, xs: Sequence[int], *, intercept: bool) -> FloatArray:
    """Least-squares coefficients of column ``y`` on columns ``xs`` (intercept last when requested)."""
    idx = [*xs, gram.shape[-1] - 1] if intercept else list(xs)
    normal = gram[..., idx, :][..., :, idx]
    rhs = gram[..., idx, y]
    coef: FloatArray = (np.linalg.pinv(normal) @ rhs[..., None])[..., 0]
    return coef


@dataclass(frozen=True, slots=True)
class BootstrapEstimate:
    """Point estimate with a block-bootstrap standard error and percentile interval."""

    estimate: float
    se: float
    ci95: tuple[float, float]
    n_rows: int
    n_blocks: int
    n_blocks_total: int
    n_boot: int


def block_bootstrap(
    blocks: BlockGram,
    statistic: Callable[[FloatArray], FloatArray],
    *,
    n_boot: int,
    rng: np.random.Generator,
    min_block_rows: int,
) -> BootstrapEstimate:
    """Resample whole blocks with replacement; the statistic maps Gram matrices ``[..., d, d]`` to values ``[...]``.

    ``n_blocks`` counts blocks with at least ``min_block_rows`` rows; smaller blocks still take part in resampling.
    """
    k = len(blocks.block_rows)
    n_rows = int(blocks.block_rows.sum())
    usable = blocks.blocks_with_rows(min_block_rows)
    if k == 0:
        return BootstrapEstimate(math.nan, math.nan, (math.nan, math.nan), 0, 0, 0, 0)
    estimate = float(statistic(blocks.total))
    if k < 2:
        return BootstrapEstimate(estimate, math.nan, (math.nan, math.nan), n_rows, usable, k, 0)
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
    replicates = np.asarray(statistic(np.einsum("bk,kij->bij", counts, blocks.grams)), dtype=np.float64)
    finite = replicates[np.isfinite(replicates)]
    if len(finite) < 0.99 * n_boot:
        return BootstrapEstimate(estimate, math.nan, (math.nan, math.nan), n_rows, usable, k, n_boot)
    low, high = np.percentile(finite, [2.5, 97.5])
    return BootstrapEstimate(
        estimate, float(np.std(finite, ddof=1)), (float(low), float(high)), n_rows, usable, k, n_boot
    )


def contiguous_runs(eligible: BoolArray, breaks: BoolArray, min_length: int) -> list[tuple[int, int]]:
    """Half-open index ranges of consecutive eligible samples; ``breaks[i]`` starts a new run at ``i``."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, ok in enumerate(eligible):
        if ok and (start is None or breaks[i]):
            if start is not None and i - start >= min_length:
                runs.append((start, i))
            start = i
        elif not ok and start is not None:
            if i - start >= min_length:
                runs.append((start, i))
            start = None
    if start is not None and len(eligible) - start >= min_length:
        runs.append((start, len(eligible)))
    return runs


@dataclass(frozen=True, slots=True)
class BandGrams:
    """Welch cross-spectral Gram matrices per frequency band, summed over windows (variance units per window)."""

    sums: FloatArray
    windows: int
    edges_hz: tuple[float, ...]
    nperseg: int
    fs_hz: float

    def mean(self) -> FloatArray:
        mean: FloatArray = self.sums / self.windows if self.windows else np.full_like(self.sums, math.nan)
        return mean


def band_grams(
    columns: Sequence[FloatArray],
    runs: Sequence[tuple[int, int]],
    *,
    fs_hz: float,
    nperseg: int,
    edges_hz: Sequence[float],
) -> BandGrams:
    """Band-limited Gram matrices of several columns from Hann-windowed, 50 %-overlapping, demeaned segments.

    For every window, ``G_b[i, j] = 2 / (N * sum(w^2)) * sum_{f in band b} Re(X_i(f) * conj(X_j(f)))``, so the diagonal
    is the one-sided band power in the column's variance units and a linear combination ``sum_i beta_i c_i`` has band
    power ``beta^T G_b beta``. Bands are half-open ``[edges[b], edges[b+1])``; the zero-frequency and Nyquist bins are
    excluded.
    """
    data = np.column_stack(columns)
    window = np.hanning(nperseg)
    norm = 2.0 / (nperseg * float(np.sum(window**2)))
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs_hz)
    interior = (freqs > 0) & (freqs < fs_hz / 2.0)
    masks = [interior & (freqs >= lo) & (freqs < hi) for lo, hi in itertools.pairwise(edges_hz)]
    m = data.shape[1]
    sums = np.zeros((len(masks), m, m), dtype=np.float64)
    windows = 0
    step = max(1, nperseg // 2)
    for start, stop in runs:
        for offset in range(start, stop - nperseg + 1, step):
            segment = data[offset : offset + nperseg]
            if not np.all(np.isfinite(segment)):
                continue
            spectrum = np.fft.rfft((segment - segment.mean(axis=0)) * window[:, None], axis=0)
            for b, mask in enumerate(masks):
                band = spectrum[mask]
                sums[b] += norm * (band.conj().T @ band).real
            windows += 1
    return BandGrams(
        sums=sums, windows=windows, edges_hz=tuple(float(e) for e in edges_hz), nperseg=nperseg, fs_hz=fs_hz
    )


def distance_ratio_windows(
    horizontal_step_m: FloatArray, integrated_step_m: FloatArray, window_m: float = 1000.0
) -> FloatArray:
    """Ratios of position-derived distance to integrated speed over consecutive windows of at least ``window_m``."""
    ratios: list[float] = []
    acc_pos = 0.0
    acc_int = 0.0
    for pos, inte in zip(horizontal_step_m, integrated_step_m, strict=True):
        acc_pos += float(pos)
        acc_int += float(inte)
        if acc_int >= window_m:
            ratios.append(acc_pos / acc_int)
            acc_pos = 0.0
            acc_int = 0.0
    return np.asarray(ratios, dtype=np.float64)
