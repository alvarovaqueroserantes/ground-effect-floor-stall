"""GPS-free localization prototype: particle filter on arc length s with a rolling-radius bias state.

Model (``docs/equations.md`` section 1, "GPS-free localization"):

* Odometry: ds = v_ws (1 + e) dt + process noise, with e a slowly varying rolling-radius/scale bias state.
* Lap beacon at s = 0: position measurement 0 (mod L) at the beacon time; if every particle is inconsistent with it
  (Gaussian log-likelihood below the outlier floor) the positions are reset to the beacon (lap-beacon reset).
* Map matching: window mean of measured a_y against v_ws^2 kappa_ref(s) along each particle's travelled window,
  with a robust (outlier-floored) Gaussian likelihood tempered by ``gamma`` to account for time-correlated line
  and bias errors. kappa_ref is either the exact truth curvature or a map built from a separate mapping drive's
  sensor streams (:func:`curvature_map_from_laps`).

The filter output at every map-matching tick is the circular weighted mean of s with the 5-95 % weighted interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from idspike.track import DriveRecord, Track, periodic_interp


@dataclass(frozen=True)
class FilterSpec:
    """Particle-filter settings (process and measurement noise are spike assumptions; gamma is calibrated)."""

    n_particles: int = 2000
    sensor_per_step: int = 2  # 100 Hz sensors -> 50 Hz filter steps
    steps_per_update: int = 10  # map-matching and output at 5 Hz
    init_s_sd: float = 5.0
    init_e_sd: float = 0.01
    q_ds: float = 3.0e-3  # [m^2 per m travelled]
    q_e: float = 1.0e-9  # [1 per m travelled]; about 0.2 % scale random walk per lap
    beacon_sd: float = 0.5
    beacon_jitter_s: float = 0.002
    beacon_outlier: float = 1.0e-3
    mm_white_sd: float = 0.5
    mm_bias_sd: float = 0.15
    mm_kappa_rel: float = 0.06
    mm_line_sd: float = 0.3
    mm_crossfall_sd: float = 0.2
    mm_outlier: float = 0.02
    mm_outlier_range: float = 60.0
    gamma: float = 0.2
    jitter_s: float = 0.1
    jitter_e: float = 2.0e-4
    roughening_bandwidth: float = 0.2  # fraction of the weighted spread added as jitter after resampling


@njit(cache=True)
def _wrap(x: float, length: float) -> float:
    """Map a distance to (-L/2, L/2]."""
    y = x - length * math.floor(x / length + 0.5)
    return y


@njit(cache=True)
def _systematic_resample(rng: np.random.Generator, s: np.ndarray, e: np.ndarray, w: np.ndarray) -> None:
    n = s.shape[0]
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = rng.random() / n
    s_new = np.empty(n)
    e_new = np.empty(n)
    j = 0
    for i in range(n):
        u = u0 + i / n
        while cdf[j] < u:
            j += 1
        s_new[i] = s[j]
        e_new[i] = e[j]
    for i in range(n):
        s[i] = s_new[i]
        e[i] = e_new[i]
        w[i] = 1.0 / n


@njit(cache=True)
def run_particle_filter(  # noqa: PLR0917 - numba kernels take positional arguments
    t: np.ndarray,
    v_ws: np.ndarray,
    a_y: np.ndarray,
    beacon_times: np.ndarray,
    kappa: np.ndarray,
    ds_map: float,
    length: float,
    use_map_matching: bool,
    init_uniform: bool,
    init_s: float,
    params: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Run the filter; returns (t_out, s_hat, lo, hi, e_mean, e_sd, ess, n_beacon_resets) at map-matching ticks.

    ``params`` packs the FilterSpec fields in the order of :func:`pack_filter_params`.
    """
    n = int(params[0])
    sensor_per_step = int(params[1])
    steps_per_update = int(params[2])
    init_s_sd = params[3]
    init_e_sd = params[4]
    q_ds = params[5]
    q_e = params[6]
    beacon_sd = params[7]
    beacon_jitter_s = params[8]
    beacon_outlier = params[9]
    mm_white_sd = params[10]
    mm_bias_sd = params[11]
    mm_kappa_rel = params[12]
    mm_line_sd = params[13]
    mm_cross_sd = params[14]
    mm_outlier = params[15]
    mm_outlier_range = params[16]
    gamma = params[17]
    jitter_s = params[18]
    jitter_e = params[19]
    bandwidth = params[20]
    n_resets = 0

    s = np.empty(n)
    e = np.empty(n)
    w = np.full(n, 1.0 / n)
    for i in range(n):
        if init_uniform:
            s[i] = rng.random() * length
        else:
            s[i] = (init_s + init_s_sd * rng.normal()) % length
        e[i] = init_e_sd * rng.normal()

    m = t.shape[0]
    n_steps = m // sensor_per_step
    n_out_max = n_steps // steps_per_update + 1
    t_out = np.empty(n_out_max)
    s_hat = np.empty(n_out_max)
    lo = np.empty(n_out_max)
    hi = np.empty(n_out_max)
    e_mean = np.empty(n_out_max)
    e_sd = np.empty(n_out_max)
    ess_out = np.empty(n_out_max)
    win_d = np.zeros(steps_per_update)
    win_v2 = np.zeros(steps_per_update)
    loglik = np.empty(n)
    offsets = np.empty(n)
    dt_sensor = t[1] - t[0]
    n_beacons = beacon_times.shape[0]
    next_beacon = 0
    n_out = 0
    ay_sum = 0.0
    ay_count = 0
    static_var = mm_white_sd * mm_white_sd / (sensor_per_step * steps_per_update)
    static_var += mm_bias_sd * mm_bias_sd + mm_line_sd * mm_line_sd + mm_cross_sd * mm_cross_sd
    log_outlier_mm = math.log(mm_outlier / mm_outlier_range)
    log_outlier_beacon = math.log(beacon_outlier / length)
    for step in range(n_steps):
        k0 = step * sensor_per_step
        d = 0.0
        v2 = 0.0
        for k in range(k0, k0 + sensor_per_step):
            d += v_ws[k] * dt_sensor
            v2 += v_ws[k] * v_ws[k]
            ay_sum += a_y[k]
            ay_count += 1
        v2 /= sensor_per_step
        d = max(d, 0.0)
        slot = step % steps_per_update
        win_d[slot] = d
        win_v2[slot] = v2
        sd_s = math.sqrt(q_ds * d)
        sd_e = math.sqrt(q_e * d)
        for i in range(n):
            s[i] = (s[i] + d * (1.0 + e[i]) + sd_s * rng.normal()) % length
            e[i] += sd_e * rng.normal()
        t_now = t[k0 + sensor_per_step - 1]
        updated = False
        # beacon update(s) inside this step
        while next_beacon < n_beacons and beacon_times[next_beacon] <= t_now:
            tb = beacon_times[next_beacon]
            next_beacon += 1
            if tb < t_now - sensor_per_step * dt_sensor - 1.0:
                continue
            v_now = v_ws[k0 + sensor_per_step - 1]
            var_b = beacon_sd * beacon_sd + (v_now * beacon_jitter_s) ** 2
            lmax = -1.0e300
            gauss_max = -1.0e300
            for i in range(n):
                back = v_now * (t_now - tb) * (1.0 + e[i])
                r = _wrap(s[i] - back, length)
                lg = -0.5 * r * r / var_b - 0.5 * math.log(2.0 * math.pi * var_b)
                gauss_max = max(gauss_max, lg)
                a = max(lg, log_outlier_beacon)
                b = min(lg, log_outlier_beacon)
                loglik[i] = a + math.log1p(math.exp(b - a))
                lmax = max(lmax, loglik[i])
            if gauss_max < log_outlier_beacon:
                # Every particle is inconsistent with the beacon: reset positions to the beacon (lap-beacon reset),
                # keep the bias states and restore uniform weights.
                sd_b = math.sqrt(var_b)
                for i in range(n):
                    s[i] = (v_now * (t_now - tb) * (1.0 + e[i]) + sd_b * rng.normal()) % length
                    w[i] = 1.0 / n
                n_resets += 1
                continue
            total = 0.0
            for i in range(n):
                w[i] *= math.exp(loglik[i] - lmax)
                total += w[i]
            for i in range(n):
                w[i] /= total
            updated = True
        if slot == steps_per_update - 1:
            if use_map_matching:
                ay_obs = ay_sum / ay_count
                lmax = -1.0e300
                for i in range(n):
                    sp = s[i]
                    pred = 0.0
                    scale = 1.0 + e[i]
                    for jj in range(steps_per_update):
                        j = steps_per_update - 1 - jj
                        dj = win_d[j] * scale
                        pred += win_v2[j] * periodic_interp(kappa, sp - 0.5 * dj, ds_map)
                        sp -= dj
                    pred /= steps_per_update
                    var = static_var + (mm_kappa_rel * pred) ** 2
                    r = ay_obs - pred
                    lg = -0.5 * r * r / var - 0.5 * math.log(2.0 * math.pi * var)
                    a = max(lg, log_outlier_mm)
                    b = min(lg, log_outlier_mm)
                    loglik[i] = gamma * (a + math.log1p(math.exp(b - a)))
                    lmax = max(lmax, loglik[i])
                total = 0.0
                for i in range(n):
                    w[i] *= math.exp(loglik[i] - lmax)
                    total += w[i]
                for i in range(n):
                    w[i] /= total
                updated = True
            ay_sum = 0.0
            ay_count = 0
            # output
            cs = 0.0
            sn = 0.0
            em = 0.0
            for i in range(n):
                ang = 2.0 * math.pi * s[i] / length
                cs += w[i] * math.cos(ang)
                sn += w[i] * math.sin(ang)
                em += w[i] * e[i]
            est = (math.atan2(sn, cs) / (2.0 * math.pi) * length) % length
            ev = 0.0
            for i in range(n):
                offsets[i] = _wrap(s[i] - est, length)
                ev += w[i] * (e[i] - em) ** 2
            order = np.argsort(offsets)
            acc = 0.0
            q05 = offsets[order[0]]
            q95 = offsets[order[n - 1]]
            found05 = False
            for idx in range(n):
                o = order[idx]
                acc += w[o]
                if not found05 and acc >= 0.05:
                    q05 = offsets[o]
                    found05 = True
                if acc >= 0.95:
                    q95 = offsets[o]
                    break
            ess = 0.0
            for i in range(n):
                ess += w[i] * w[i]
            ess = 1.0 / ess
            t_out[n_out] = t_now
            s_hat[n_out] = est
            lo[n_out] = q05
            hi[n_out] = q95
            e_mean[n_out] = em
            e_sd[n_out] = math.sqrt(ev)
            ess_out[n_out] = ess
            n_out += 1
        if updated:
            ess = 0.0
            for i in range(n):
                ess += w[i] * w[i]
            if 1.0 / ess < 0.5 * n:
                # roughening scaled to the weighted spread (kernel bandwidth factor), with floors
                cs = 0.0
                sn = 0.0
                em = 0.0
                for i in range(n):
                    ang = 2.0 * math.pi * s[i] / length
                    cs += w[i] * math.cos(ang)
                    sn += w[i] * math.sin(ang)
                    em += w[i] * e[i]
                centre = (math.atan2(sn, cs) / (2.0 * math.pi) * length) % length
                vs = 0.0
                ve = 0.0
                for i in range(n):
                    o = _wrap(s[i] - centre, length)
                    vs += w[i] * o * o
                    ve += w[i] * (e[i] - em) ** 2
                _systematic_resample(rng, s, e, w)
                js = max(jitter_s, bandwidth * math.sqrt(vs))
                je = max(jitter_e, bandwidth * math.sqrt(ve))
                for i in range(n):
                    s[i] = (s[i] + js * rng.normal()) % length
                    e[i] += je * rng.normal()
    return (
        t_out[:n_out],
        s_hat[:n_out],
        lo[:n_out],
        hi[:n_out],
        e_mean[:n_out],
        e_sd[:n_out],
        ess_out[:n_out],
        n_resets,
    )


def pack_filter_params(spec: FilterSpec) -> np.ndarray:
    return np.array(
        [
            spec.n_particles,
            spec.sensor_per_step,
            spec.steps_per_update,
            spec.init_s_sd,
            spec.init_e_sd,
            spec.q_ds,
            spec.q_e,
            spec.beacon_sd,
            spec.beacon_jitter_s,
            spec.beacon_outlier,
            spec.mm_white_sd,
            spec.mm_bias_sd,
            spec.mm_kappa_rel,
            spec.mm_line_sd,
            spec.mm_crossfall_sd,
            spec.mm_outlier,
            spec.mm_outlier_range,
            spec.gamma,
            spec.jitter_s,
            spec.jitter_e,
            spec.roughening_bandwidth,
        ],
        dtype=np.float64,
    )


@dataclass
class LocalizationRun:
    """Filter output aligned with truth."""

    t: np.ndarray
    error: np.ndarray  # wrapped (estimate - truth) [m]
    lo: np.ndarray
    hi: np.ndarray
    covered: np.ndarray
    e_mean: np.ndarray
    e_sd: np.ndarray
    ess: np.ndarray
    time_since_beacon: np.ndarray
    beacon_resets: int


@dataclass
class CurvatureMap:
    """Reference curvature map used by map matching, with its error against the truth track (diagnostic only)."""

    kappa: np.ndarray
    source: str
    laps_used: int
    diagnostics: dict[str, float]


def exact_curvature_map(track: Track) -> CurvatureMap:
    """The truth reference curvature (optimistic upper bound for map matching)."""
    return CurvatureMap(np.asarray(track.kappa, dtype=np.float64), "exact_truth_curvature", 0, {})


def curvature_map_from_laps(
    track: Track, drive: DriveRecord, *, smooth_sd_m: float = 3.0, v_min: float = 10.0
) -> CurvatureMap:
    """Curvature map built only from a mapping drive's sensor streams (wheel speed, a_y, beacons).

    Each complete beacon-to-beacon lap is placed on the map grid by odometry distance rescaled to the known lap length
    (the published circuit length is assumed known), a_y / v_ws^2 is interpolated onto the 1 m grid, the laps are
    averaged and the result is smoothed with a periodic Gaussian kernel. The map therefore contains the mapping
    drive's line variation, crossfall term, a_y bias and noise, and odometry distortions (tyre growth, braking slip).
    The truth track is used only for the error diagnostics.
    """
    ds = float(track.s[1] - track.s[0])
    n = track.s.shape[0]
    dt = float(drive.t[1] - drive.t[0])
    dist = np.concatenate([[0.0], np.cumsum(drive.v_ws[:-1] * dt)])
    beacons = np.sort(drive.beacon_times)
    d_beacon = np.interp(beacons, drive.t, dist)
    grid = np.arange(n) * ds
    laps: list[np.ndarray] = []
    for j in range(beacons.shape[0] - 1):
        sel = (drive.t >= beacons[j]) & (drive.t < beacons[j + 1])
        span = d_beacon[j + 1] - d_beacon[j]
        if np.count_nonzero(sel) < 10 or span <= 0.0:
            continue
        s_lap = (dist[sel] - d_beacon[j]) / span * track.length
        v = np.maximum(drive.v_ws[sel], v_min)
        k_lap = drive.a_y[sel] / (v * v)
        laps.append(np.interp(grid, s_lap, k_lap, period=track.length))
    if not laps:
        raise ValueError("mapping drive has no complete beacon-to-beacon lap")
    kappa = gaussian_filter1d(np.mean(np.stack(laps), axis=0), sigma=smooth_sd_m / ds, mode="wrap")
    err = kappa - track.kappa
    ay_err = track.v_ref**2 * err
    offsets = map_s_offsets(kappa, track)
    return CurvatureMap(
        kappa=np.ascontiguousarray(kappa),
        source="mapping_drive_laps",
        laps_used=len(laps),
        diagnostics={
            "rms_kappa_error_1pm": float(np.sqrt(np.mean(err**2))),
            "rms_ay_equivalent_error_mps2": float(np.sqrt(np.mean(ay_err**2))),
            "p95_abs_ay_equivalent_error_mps2": float(np.quantile(np.abs(ay_err), 0.95)),
            "correlation_with_truth": float(np.corrcoef(kappa, track.kappa)[0, 1]),
            "smooth_sd_m": smooth_sd_m,
            "windowed_s_offset_windows": int(offsets.size),
            "windowed_s_offset_median_abs_m": float(np.median(np.abs(offsets))) if offsets.size else float("nan"),
            "windowed_s_offset_p95_abs_m": float(np.quantile(np.abs(offsets), 0.95)) if offsets.size else float("nan"),
            "windowed_s_offset_max_abs_m": float(np.max(np.abs(offsets))) if offsets.size else float("nan"),
        },
    )


def map_s_offsets(
    kappa_map: np.ndarray,
    track: Track,
    *,
    half_window_m: float = 100.0,
    step_m: float = 50.0,
    max_shift_m: float = 12.0,
    shift_step_m: float = 0.25,
    min_kappa_sd: float = 1.0e-3,
) -> np.ndarray:
    """Local arc-length warp of a map: per window with a corner, the shift that best aligns it with the truth curvature.

    The shift minimizes the squared difference between the shifted map and the truth over the window (zero for an
    exact map). A positive offset means the map feature sits at larger s than the truth feature. Diagnostic only.
    """
    ds = float(track.s[1] - track.s[0])
    grid = np.arange(track.s.shape[0]) * ds
    shifts = np.arange(-max_shift_m, max_shift_m + 0.5 * shift_step_m, shift_step_m)
    out: list[float] = []
    for centre in np.arange(0.0, track.length, step_m):
        sel_s = centre + np.arange(-half_window_m, half_window_m, ds)
        truth = np.interp(sel_s, grid, track.kappa, period=track.length)
        if float(np.std(truth)) < min_kappa_sd:
            continue
        sse = [
            float(np.sum((np.interp(sel_s + shift, grid, kappa_map, period=track.length) - truth) ** 2))
            for shift in shifts
        ]
        out.append(float(shifts[int(np.argmin(sse))]))
    return np.asarray(out, dtype=np.float64)


def localize(
    track: Track,
    drive: DriveRecord,
    spec: FilterSpec,
    *,
    use_map_matching: bool,
    beacon_mask: np.ndarray,
    init_uniform: bool,
    init_s: float,
    seed: int,
    curvature_map: CurvatureMap | None = None,
) -> LocalizationRun:
    """Run the filter on a drive with the beacons selected by ``beacon_mask`` and align the output with truth.

    Map matching uses ``curvature_map`` (default: the exact truth curvature of ``track``).
    """
    beacons = drive.beacon_times[beacon_mask]
    kappa_map = (curvature_map or exact_curvature_map(track)).kappa
    t_out, s_hat, lo, hi, e_mean, e_sd, ess, n_resets = run_particle_filter(
        drive.t,
        drive.v_ws,
        drive.a_y,
        np.ascontiguousarray(beacons),
        kappa_map,
        float(track.s[1] - track.s[0]),
        track.length,
        use_map_matching,
        init_uniform,
        init_s,
        pack_filter_params(spec),
        np.random.default_rng(seed),
    )
    s_true = np.interp(t_out, drive.t, drive.s_true)
    err = s_hat - np.mod(s_true, track.length)
    err = err - track.length * np.floor(err / track.length + 0.5)
    covered = (-err >= lo) & (-err <= hi)
    used = np.sort(beacons)
    idx = np.searchsorted(used, t_out, side="right") - 1
    since = np.where(idx >= 0, t_out - used[np.clip(idx, 0, None)] if used.size else t_out, t_out)
    return LocalizationRun(t_out, err, lo, hi, covered, e_mean, e_sd, ess, since, int(n_resets))
