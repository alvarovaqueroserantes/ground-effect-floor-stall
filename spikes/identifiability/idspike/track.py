"""Synthetic closed circuits, quasi-steady-state speed profile and truth drive for the GPS-free localization spike.

Geometry: straights, clothoid transitions and constant-radius arcs whose straight lengths are solved so the lap closes
exactly in heading and position. Two hand-designed generic layouts exist: ``A`` (calibration and in-sample evaluation)
and ``B`` (held-out evaluation only). Crossfall is a property of the track (fixed per layout), not of a drive.
Elevation: a smooth periodic profile with a COTA-like total (41 m, ``track-13``) scaled down if the grade would exceed
10 %. Speed: QSS with the promotional F3 envelopes as generating values
(|a_y| <= 2.6 g, braking 1.9 g, 300 km/h, 380 hp; ``vehicle-06``) and 722 kg plus fuel (``vehicle-04``).
The truth drive adds lap-to-lap line and speed variation, path-length variation and IMU/wheel-speed error models
(OU input biases with correlation times in 0.5-5 s, ``docs/equations.md`` section 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.signal import lfilter

from idspike.common import G0

DS_FINE = 0.25  # geometry integration step [m]
DS_MAP = 1.0  # reference-map resolution [m]

# F3-like generating values (vehicle-06: 380 hp, 300 km/h, +/-2.6 g lateral, -1.9 g braking; vehicle-04: 722 kg).
A_LAT_MAX = 2.6 * G0
A_BRAKE_MAX = 1.9 * G0
V_TOP = 300.0 / 3.6
POWER_W = 380.0 * 745.7
MASS_KG = 722.0 + 40.0  # regulation minimum plus an assumed fuel load
A_TRACTION_MAX = 1.2 * G0  # spike assumption
RHO_AIR = 1.2
CDA_M2 = POWER_W / (0.5 * RHO_AIR * V_TOP**3)  # drag area that makes V_TOP the power-limited top speed


@dataclass(frozen=True)
class Corner:
    turn_deg: float  # signed heading change, + = left (ISO 8855 z up)
    radius_m: float


# Hand-designed generic layouts (not copies of any real circuit); total turning is exactly +360 deg (counter-clockwise).
# Layout A: four ~90 deg direction groups with canceling S-bends, a hairpin complex and two chicanes.
_CORNERS: tuple[Corner, ...] = (
    Corner(90.0, 45.0),
    Corner(-35.0, 160.0),
    Corner(35.0, 160.0),
    Corner(140.0, 22.0),
    Corner(-50.0, 70.0),
    Corner(-20.0, 450.0),
    Corner(20.0, 450.0),
    Corner(65.0, 70.0),
    Corner(25.0, 260.0),
    Corner(-80.0, 38.0),
    Corner(80.0, 38.0),
    Corner(55.0, 60.0),
    Corner(-30.0, 120.0),
    Corner(65.0, 75.0),
)
# Preferred straight lengths: main straight first, then the straight after each corner except the last one.
_STRAIGHT_PREF: tuple[float, ...] = (
    850.0,
    220.0,
    120.0,
    190.0,
    110.0,
    370.0,
    55.0,
    280.0,
    135.0,
    180.0,
    80.0,
    200.0,
    100.0,
    90.0,
)
# Layout B (held out): fast sweepers, a double hairpin, a right-left chicane and a long left-hand final corner.
_CORNERS_B: tuple[Corner, ...] = (
    Corner(75.0, 60.0),
    Corner(-40.0, 110.0),
    Corner(40.0, 110.0),
    Corner(110.0, 28.0),
    Corner(-65.0, 45.0),
    Corner(30.0, 250.0),
    Corner(95.0, 50.0),
    Corner(-25.0, 350.0),
    Corner(25.0, 350.0),
    Corner(-90.0, 32.0),
    Corner(125.0, 30.0),
    Corner(35.0, 140.0),
    Corner(45.0, 500.0),
)
_STRAIGHT_PREF_B: tuple[float, ...] = (
    700.0,
    160.0,
    90.0,
    240.0,
    120.0,
    300.0,
    150.0,
    60.0,
    200.0,
    110.0,
    260.0,
    90.0,
    140.0,
)
LAYOUTS: dict[str, tuple[tuple[Corner, ...], tuple[float, ...], int]] = {
    "A": (_CORNERS, _STRAIGHT_PREF, 11),  # (corners, preferred straights, elevation/crossfall seed)
    "B": (_CORNERS_B, _STRAIGHT_PREF_B, 23),
}
START_FRACTION = 0.65  # position of the start line (s = 0) along the main straight


def default_corners(layout: str = "A") -> tuple[Corner, ...]:
    corners = LAYOUTS[layout][0]
    total = sum(c.turn_deg for c in corners)
    if abs(total - 360.0) > 1e-9:
        raise ValueError(f"corner turns of layout {layout} must sum to 360 deg, got {total}")
    return corners


def corner_profile(corner: Corner, ds: float) -> np.ndarray:
    """Curvature samples of a clothoid-arc-clothoid corner with total heading change ``turn_deg``."""
    turn = math.radians(abs(corner.turn_deg))
    kappa = math.copysign(1.0 / corner.radius_m, corner.turn_deg)
    arc_equiv = corner.radius_m * turn
    ramp = min(0.35 * arc_equiv, 50.0)
    arc = arc_equiv - ramp
    n_ramp = max(1, round(ramp / ds))
    n_arc = max(0, round(arc / ds))
    up = (np.arange(n_ramp) + 0.5) / n_ramp * kappa
    prof = np.concatenate([up, np.full(n_arc, kappa), up[::-1]])
    # exact heading change after discretization
    return np.asarray(prof * (math.copysign(turn, corner.turn_deg) / (prof.sum() * ds)), dtype=np.float64)


def _integrate(kappa: np.ndarray, ds: float, heading0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heading and position by midpoint integration of curvature samples (sample k covers [k ds, (k+1) ds])."""
    dtheta = kappa * ds
    theta_end = heading0 + np.cumsum(dtheta)
    theta_mid = theta_end - 0.5 * dtheta
    x = np.cumsum(np.cos(theta_mid) * ds)
    y = np.cumsum(np.sin(theta_mid) * ds)
    return theta_end, x, y


@dataclass
class Track:
    """Reference circuit on a uniform arc-length grid (periodic)."""

    layout: str
    corners: int
    length: float
    s: np.ndarray
    kappa: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    grade: np.ndarray
    kappa_v: np.ndarray
    v_ref: np.ndarray
    crossfall: np.ndarray  # transverse incline (fraction) seen by a_y, fixed per track
    closure_error_m: float
    heading_closure_rad: float
    straight_lengths: np.ndarray
    min_radius_m: float
    self_intersections: int

    def lookup(self, field: np.ndarray, s: np.ndarray | float) -> np.ndarray:
        """Periodic linear interpolation of a map field at arc length s."""
        ss = np.mod(np.asarray(s, dtype=np.float64), self.length)
        return np.asarray(np.interp(ss, np.append(self.s, self.length), np.append(field, field[0])), dtype=np.float64)


def solve_straights(
    corners: tuple[Corner, ...], pref: tuple[float, ...], lo: float = 50.0, hi: float = 1200.0
) -> np.ndarray:
    """Straight lengths closest to ``pref`` (relative squared deviation) that close the lap in position."""
    headings = [0.0]
    disp = np.zeros(2)
    heading = 0.0
    for c in corners:
        prof = corner_profile(c, DS_FINE)
        _, cx, cy = _integrate(prof, DS_FINE, heading)
        disp += np.array([cx[-1], cy[-1]])
        heading += math.radians(c.turn_deg)
        headings.append(heading)
    # straight j follows corner j-1; straight 0 (main) has heading 0 and also absorbs the final straight (heading 2 pi)
    dirs = np.array([[math.cos(h), math.sin(h)] for h in headings[:-1]])
    pref_arr = np.asarray(pref, dtype=np.float64)

    def objective(lengths: np.ndarray) -> float:
        return float(np.sum(((lengths - pref_arr) / pref_arr) ** 2))

    cons = {"type": "eq", "fun": lambda lengths: dirs.T @ lengths + disp}
    res = minimize(
        objective,
        pref_arr,
        method="SLSQP",
        bounds=[(lo, hi)] * len(pref_arr),
        constraints=[cons],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"straight-length solve failed: {res.message}")
    return np.asarray(res.x)


def _count_self_intersections(x: np.ndarray, y: np.ndarray, step: int) -> int:
    px = x[::step]
    py = y[::step]
    n = px.shape[0]
    count = 0
    for i in range(n - 1):
        ax, ay, bx, by = px[i], py[i], px[i + 1], py[i + 1]
        j = np.arange(i + 2, n - 1)
        if i == 0:
            j = j[j < n - 2]
        cx, cy, dx, dy = px[j], py[j], px[j + 1], py[j + 1]
        d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
        d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
        d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
        count += int(np.sum((d1 * d2 < 0) & (d3 * d4 < 0)))
    return count


def qss_speed(kappa: np.ndarray, grade: np.ndarray, ds: float) -> np.ndarray:
    """Periodic quasi-steady-state speed profile (lateral limit, power/traction-limited acceleration, braking)."""
    n = kappa.shape[0]
    v_lim = np.minimum(V_TOP, np.sqrt(A_LAT_MAX / np.maximum(np.abs(kappa), 1e-9)))
    start = int(np.argmin(v_lim))
    order = np.roll(np.arange(n), -start)
    v = v_lim[order].copy()
    g_long = G0 * np.sin(np.arctan(grade[order]))
    for _ in range(2):
        for k in range(n):
            kn = (k + 1) % n
            vk = max(v[k], 0.5)
            a_acc = min(A_TRACTION_MAX, POWER_W / (MASS_KG * vk)) - 0.5 * RHO_AIR * CDA_M2 * vk * vk / MASS_KG
            a_acc -= g_long[k]
            v[kn] = min(v[kn], math.sqrt(max(v[k] ** 2 + 2.0 * max(a_acc, 0.0) * ds, 0.0)))
        for k in range(n - 1, -1, -1):
            kp = (k + 1) % n
            a_brk = A_BRAKE_MAX + g_long[k]
            v[k] = min(v[k], math.sqrt(v[kp] ** 2 + 2.0 * max(a_brk, 0.5) * ds))
    out = np.empty(n)
    out[order] = v
    return out


def build_track(
    layout: str = "A",
    elevation_range_m: float = 41.0,
    max_grade: float = 0.10,
    crossfall_sd: float = 0.02,  # 1.5-3 % transverse incline on straights (track-14)
    crossfall_corr_m: float = 80.0,
) -> Track:
    """Assemble the reference circuit of a layout on the 1 m map grid (elevation and crossfall seeded per layout)."""
    corners = default_corners(layout)
    seed = LAYOUTS[layout][2]
    lengths = solve_straights(corners, LAYOUTS[layout][1])
    pieces = [np.zeros(round(lengths[0] * (1.0 - START_FRACTION) / DS_FINE))]
    for j, c in enumerate(corners):
        pieces.append(corner_profile(c, DS_FINE))
        if j + 1 < len(lengths):
            pieces.append(np.zeros(round(lengths[j + 1] / DS_FINE)))
    pieces.append(np.zeros(round(lengths[0] * START_FRACTION / DS_FINE)))
    kappa_fine = np.concatenate(pieces)
    theta, x, y = _integrate(kappa_fine, DS_FINE, 0.0)
    closure = math.hypot(x[-1], y[-1])
    heading_err = theta[-1] - 2.0 * math.pi
    # average fine curvature into whole map cells; the sub-cell remainder lies on the final (straight) segment
    per_cell = round(DS_MAP / DS_FINE)
    n_map = kappa_fine.shape[0] // per_cell
    length = n_map * DS_MAP
    s = np.arange(n_map) * DS_MAP
    kappa = kappa_fine[: n_map * per_cell].reshape(n_map, per_cell).mean(axis=1)
    xs = np.interp(s, np.arange(1, x.shape[0] + 1) * DS_FINE, x)
    ys = np.interp(s, np.arange(1, y.shape[0] + 1) * DS_FINE, y)
    rng = np.random.default_rng(seed)
    z = np.zeros(n_map)
    for m in range(1, 5):
        z += rng.uniform(0.6, 1.0) / m**1.2 * np.sin(2.0 * np.pi * m * s / length + rng.uniform(0, 2 * np.pi))
    z = (z - z.min()) / (z.max() - z.min()) * elevation_range_m
    dz = np.gradient(z, DS_MAP)
    if np.max(np.abs(dz)) > max_grade:
        z *= max_grade / np.max(np.abs(dz))
        dz = np.gradient(z, DS_MAP)
    d2z = np.gradient(dz, DS_MAP)
    kappa_v = d2z / (1.0 + dz**2) ** 1.5
    v_ref = qss_speed(kappa, dz, DS_MAP)
    crossfall = _smooth_periodic_field(rng, n_map, DS_MAP, crossfall_sd, crossfall_corr_m)
    return Track(
        layout=layout,
        corners=len(corners),
        length=length,
        s=s,
        kappa=kappa,
        x=xs,
        y=ys,
        z=z,
        grade=dz,
        kappa_v=kappa_v,
        v_ref=v_ref,
        crossfall=crossfall,
        closure_error_m=closure,
        heading_closure_rad=heading_err,
        straight_lengths=lengths,
        min_radius_m=float(1.0 / np.max(np.abs(kappa))),
        self_intersections=_count_self_intersections(xs, ys, 10),
    )


# ----------------------------------------------------------------------------------------------------------------------
# Truth drive and sensors
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DriveSpec:
    """Truth-variation and sensor-error model (spike assumptions unless a KB id is given)."""

    laps: int = 9  # out-lap segment plus eight flying laps
    start_s: float = 250.0
    dt_truth: float = 0.005
    sensor_decimation: int = 2  # 100 Hz sensors
    speed_var_sd: float = 0.015
    speed_var_corr_m: float = 150.0
    line_kappa_rel_sd: float = 0.06
    line_kappa_corr_m: float = 40.0
    line_ay_sd: float = 0.3
    line_ay_corr_m: float = 30.0
    path_len_local_sd: float = 0.004
    path_len_corr_m: float = 60.0
    path_len_lap_sd: float = 0.0015
    radius_error: float = 0.01  # +/-1 % rolling-radius error (G9 OOD suite)
    tyre_growth_at_80: float = 0.003  # radius growth at 80 m/s (vehicle-18 form R0 + c v^2; value assumed)
    brake_slip_per_g: float = 0.005
    ws_noise_sd: float = 0.05
    ws_quantum: float = 0.02
    ay_noise_sd: float = 0.5
    ay_bias_sd: float = 0.15
    ay_bias_tau: float = 5.0  # OU input-bias correlation time 0.5-5 s (docs/equations.md section 1)
    beacon_jitter_s: float = 0.002


def _smooth_periodic_field(rng: np.random.Generator, n: int, ds: float, sd: float, corr_m: float) -> np.ndarray:
    """Zero-mean periodic Gaussian field with a Gaussian spectrum (correlation length ``corr_m``)."""
    freqs = np.fft.rfftfreq(n, d=ds)
    amp = np.exp(-0.5 * (2.0 * np.pi * freqs * corr_m / 2.0) ** 2)
    coeffs = (rng.standard_normal(freqs.shape[0]) + 1j * rng.standard_normal(freqs.shape[0])) * amp
    coeffs[0] = 0.0
    field = np.fft.irfft(coeffs, n=n)
    std = float(np.std(field))
    return field * (sd / std) if std > 0 else field


@njit(cache=True)
def periodic_interp(field: np.ndarray, s: float, ds: float) -> float:
    """Linear interpolation of a periodic grid field (spacing ``ds``) at arc length ``s`` (any real value)."""
    n = field.shape[0]
    x = s / ds
    i = math.floor(x)
    f = x - i
    i0 = int(i) % n
    i1 = (i0 + 1) % n
    return float(field[i0] * (1.0 - f) + field[i1] * f)


@njit(cache=True)
def _drive_kernel(  # noqa: PLR0917 - numba kernels take positional arguments
    v_ref: np.ndarray,
    kappa: np.ndarray,
    crossfall: np.ndarray,
    dv: np.ndarray,
    dk: np.ndarray,
    ay_line: np.ndarray,
    dl: np.ndarray,
    lap_scale: np.ndarray,
    length: float,
    ds: float,
    start_s: float,
    s_end: float,
    dt: float,
    decimation: int,
    g0: float,
    max_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    n_laps = dv.shape[0]
    out_t = np.empty(max_samples)
    out_s = np.empty(max_samples)
    out_v = np.empty(max_samples)
    out_ay = np.empty(max_samples)
    out_ax = np.empty(max_samples)
    beacons = np.empty(n_laps)
    n_out = 0
    n_beacons = 0
    s = start_s
    t = 0.0
    step = 0
    lap = 0
    v_prev = v_ref[0]
    first = True
    while s < s_end and n_out < max_samples:
        v = periodic_interp(v_ref, s, ds) * (1.0 + periodic_interp(dv[lap], s, ds))
        ratio = lap_scale[lap] * (1.0 + periodic_interp(dl[lap], s, ds))
        s_mid = s + 0.5 * dt * v / ratio
        v_mid = periodic_interp(v_ref, s_mid, ds) * (1.0 + periodic_interp(dv[lap], s_mid, ds))
        ratio_mid = lap_scale[lap] * (1.0 + periodic_interp(dl[lap], s_mid, ds))
        s_next = s + dt * v_mid / ratio_mid
        if step % decimation == 0:
            kappa_path = periodic_interp(kappa, s, ds) * (1.0 + periodic_interp(dk[lap], s, ds))
            out_t[n_out] = t
            out_s[n_out] = s
            out_v[n_out] = v
            out_ay[n_out] = (
                v * v * kappa_path + periodic_interp(ay_line[lap], s, ds) + g0 * periodic_interp(crossfall, s, ds)
            )
            out_ax[n_out] = 0.0 if first else (v - v_prev) / (dt * decimation)
            first = False
            v_prev = v
            n_out += 1
        if math.floor(s_next / length) > math.floor(s / length):
            crossing = (math.floor(s / length) + 1.0) * length
            beacons[n_beacons] = t + dt * (crossing - s) / (s_next - s)
            n_beacons += 1
            lap = min(lap + 1, n_laps - 1)
        s = s_next
        t += dt
        step += 1
    return out_t, out_s, out_v, out_ay, out_ax, beacons, n_out, n_beacons


@dataclass
class DriveRecord:
    """Truth trajectory and 100 Hz sensor streams."""

    t: np.ndarray  # sensor times [s]
    s_true: np.ndarray  # reference arc length (unwrapped) at sensor times [m]
    v_ws: np.ndarray  # wheel-speed-derived speed [m/s]
    a_y: np.ndarray  # measured lateral acceleration [m/s^2]
    beacon_times: np.ndarray  # measured start-line crossing times [s]
    radius_error: float
    lap_times: np.ndarray


def simulate_drive(track: Track, spec: DriveSpec, rng: np.random.Generator, radius_error: float) -> DriveRecord:
    """Integrate the truth car along the reference arc length and generate wheel-speed, a_y and beacon streams."""
    n = track.s.shape[0]
    ds = DS_MAP
    n_lap_fields = spec.laps + 1

    def stack(sd: float, corr: float) -> np.ndarray:
        return np.stack([_smooth_periodic_field(rng, n, ds, sd, corr) for _ in range(n_lap_fields)])

    dv = stack(spec.speed_var_sd, spec.speed_var_corr_m)
    dk = stack(spec.line_kappa_rel_sd, spec.line_kappa_corr_m)
    ay_line = stack(spec.line_ay_sd, spec.line_ay_corr_m)
    dl = stack(spec.path_len_local_sd, spec.path_len_corr_m)
    lap_scale = 1.0 + rng.normal(0.0, spec.path_len_lap_sd, n_lap_fields)
    s_end = spec.laps * track.length
    v_min = float(np.min(track.v_ref)) * (1.0 - 3.0 * spec.speed_var_sd)
    max_samples = int((s_end - spec.start_s) / max(v_min, 1.0) / (spec.dt_truth * spec.sensor_decimation)) + 10
    t, s_true, v, a_y_clean, a_x, beacons, n_out, n_beacons = _drive_kernel(
        track.v_ref,
        track.kappa,
        track.crossfall,
        dv,
        dk,
        ay_line,
        dl,
        lap_scale,
        track.length,
        ds,
        spec.start_s,
        s_end,
        spec.dt_truth,
        spec.sensor_decimation,
        G0,
        max_samples,
    )
    t = t[:n_out]
    s_true = s_true[:n_out]
    v = v[:n_out]
    a_x = a_x[:n_out]
    a_y_clean = a_y_clean[:n_out]
    beacons = beacons[:n_beacons]
    dt_s = spec.dt_truth * spec.sensor_decimation
    growth_c = spec.tyre_growth_at_80 / 80.0**2
    v_ws = v * (1.0 + radius_error) * (1.0 + growth_c * v**2)
    v_ws *= 1.0 + spec.brake_slip_per_g * np.minimum(a_x, 0.0) / G0
    v_ws += rng.normal(0.0, spec.ws_noise_sd, n_out)
    v_ws = np.round(v_ws / spec.ws_quantum) * spec.ws_quantum
    phi = math.exp(-dt_s / spec.ay_bias_tau)
    innov = rng.normal(0.0, spec.ay_bias_sd * math.sqrt(1.0 - phi * phi), n_out)
    a_bias, _ = lfilter([1.0], [1.0, -phi], innov, zi=np.array([phi * rng.normal(0.0, spec.ay_bias_sd)]))
    a_y = a_y_clean + np.asarray(a_bias) + rng.normal(0.0, spec.ay_noise_sd, n_out)
    beacon_times = beacons + rng.normal(0.0, spec.beacon_jitter_s, n_beacons)
    return DriveRecord(
        t=t,
        s_true=s_true,
        v_ws=v_ws,
        a_y=a_y,
        beacon_times=beacon_times,
        radius_error=radius_error,
        lap_times=np.diff(np.concatenate([[0.0], beacons])),
    )
