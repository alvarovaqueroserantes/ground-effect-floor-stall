"""Channel, rate, axis-convention and ride-height-dependence audit of converted AssettoCorsaGym stints (G1 AC-gym item).

Reads only the JSON manifests and Parquet tables written by :mod:`ld_convert.convert`, the listing written by
:mod:`ld_convert.listing` and the provenance sidecars (no ldparser import). Sign conventions are inferred from physical
references, never from channel names alone:

* lateral load transfer: the right-minus-left tyre load is positive in a left turn;
* brake dive and squat: the front suspension compresses relative to the rear under deceleration;
* tyre normal load rises when the car is accelerated upward (compressions) and falls over crests;
* differencing the same track position across laps cancels road grade, bank and crossfall.

Every sign test carries a lap-block bootstrap standard error. Across stints a test votes "agree" or "contrary" only when
its family-wise (Bonferroni over the tested stints) interval excludes zero; otherwise it is "undetermined". Votes are
also counted per recording session, because the channel schema (and therefore the convention) is one for all stints.

The ride-height dependence section (orchestrator decision D9) measures how much of the ACTI ``Ride Height`` variation is
a linear geometric map of the exported suspension travel and tyre loaded radius, per frequency band, with the map
fitted on Barcelona and Red Bull Ring and applied unchanged to Monza.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from ld_convert import __version__
from ld_convert.hf_dataset import (
    ALLOWED_HOSTS,
    ALLOWLIST,
    CAR_FOLDER,
    CODE_COMMIT,
    PATHS_YML_REPO_PATH,
    REDIRECT_CHAIN_START_HOST,
    REDIRECT_ONLY_HOSTS,
    is_downloadable,
    local_path,
)
from ld_convert.manifest import source_manifest
from ld_convert.provenance import (
    final_host_of,
    host_chain_from_notes,
    read_sidecar,
    sha256_file,
    sidecar_path,
    verify_sidecar,
)
from ld_convert.signals import (
    BandGrams,
    BlockGram,
    BoolArray,
    BootstrapEstimate,
    Fit,
    FloatArray,
    IntArray,
    band_grams,
    block_bootstrap,
    block_gram,
    change_fraction,
    contiguous_runs,
    distance_ratio_windows,
    fit_line,
    gram_corr,
    gram_ols,
    highpass,
    interval_histogram,
    lap_ids,
    multi_fit,
    pearson,
    same_position_pairs,
    signed_area,
    smooth,
    update_rows_any,
    window_all,
    window_mean,
    window_starts,
)

REPORT_NAME = "audit_acgym"
SCHEMA_VERSION = 2
STANDARD_GRAVITY = 9.80665  # m/s^2, defined constant (3rd CGPM, 1901)
MIN_SPEED_MPS = 15.0  # audit threshold: below this, heading and slope from positions are too noisy
MIN_SAME_POSITION_PAIRS = 100  # audit threshold for the bank-free (lap-differenced) sign tests
BOOTSTRAP_REPLICATES = 1000
MIN_BOOTSTRAP_BLOCKS = 5  # lap blocks (or lap pairs) with enough data; fewer -> the stint cannot vote
MIN_BLOCK_SECONDS = 10.0  # eligible data a lap block needs to count towards MIN_BOOTSTRAP_BLOCKS
MIN_BLOCK_WINDOWS = 10  # 1 s windows per lap block
MIN_BLOCK_PAIRS = 20  # position-matched pairs per lap pair
FAMILY_ALPHA = 0.05  # two-sided, Bonferroni-split over the stints a test is evaluated on
MIN_AGREEING_SESSIONS_PER_TRACK = 1
GRADE_COEFFICIENT_RANGE = (0.8, 1.2)
RH_WINDOW_S = 10.0  # Welch segment length for the ride-height band analysis
RH_BAND_EDGES_HZ = (0.0, 1.0, 3.0)  # G4 bands (< 1, 1-3, > 3 Hz up to Nyquist); the Nyquist edge is appended per stint
RH_BAND_NAMES = ("below_1_hz", "1_to_3_hz", "above_3_hz_to_nyquist")
RH_DEVELOPMENT_TRACKS = ("BRN", "RBR")
RH_VALIDATION_TRACK = "MNZ"
CORNERS = ("FL", "FR", "RL", "RR")
TRACKS = ("BRN", "RBR", "MNZ")
CLOCK = "Lap Time"
SPEED_KMH = "Ground Speed"
POSITION = ("Car Coord X", "Car Coord Y", "Car Coord Z")
VELOCITY = ("Chassis Velocity X", "Chassis Velocity Y", "Chassis Velocity Z")
ACC_LON, ACC_LAT, ACC_VERT = "CG Accel Longitudinal", "CG Accel Lateral", "CG Accel Vertical"
PITCH, ROLL = "Chassis Pitch Angle", "Chassis Roll Angle"
PITCH_RATE, ROLL_RATE, YAW_RATE = "Chassis Pitch Rate", "Chassis Roll Rate", "Chassis Yaw Rate"
STEERING = "Steering Angle"
OFF_TRACK, IN_PIT = "Num Tires Off Track", "In Pit"
CG_HEIGHT = "CG Height"
RAW_RATE = "Raw Data Sample Rate"


def travel(corner: str) -> str:
    return f"Suspension Travel {corner}"


def tyre_load(corner: str) -> str:
    return f"Tire Load {corner}"


def ride_height(corner: str) -> str:
    return f"Ride Height {corner}"


def loaded_radius(corner: str) -> str:
    return f"Tire Loaded Radius {corner}"


def max_travel(corner: str) -> str:
    return f"Max Sus Travel {corner}"


# concept -> (regex on lower-case channel name, expected channel count, required for the audit question)
CONCEPTS: dict[str, tuple[str, int, bool]] = {
    "suspension_travel": (r"^suspension travel (fl|fr|rl|rr)$", 4, True),
    "damper_potentiometer": (r"damper|shock|potentiometer", 4, True),
    "cg_height": (r"^cg height$", 1, True),
    "pitch": (r"^chassis pitch (angle|rate)$", 2, True),
    "roll": (r"^chassis roll (angle|rate)$", 2, True),
    "wheel_load": (r"^(tire|tyre|wheel) load (fl|fr|rl|rr)$", 4, True),
    "speed": (r"^ground speed$|^chassis velocity [xyz]$", 4, True),
    "acceleration": (r"^cg accel (longitudinal|lateral|vertical)$", 3, True),
    "damper_velocity": (r"(damper|shock|suspension) vel", 4, False),
    "world_position": (r"^car coord [xyz]$", 3, False),
    "yaw_rate": (r"^chassis yaw rate$", 1, False),
    "ride_height": (r"ride ?height", 4, False),
    "tyre_loaded_radius": (r"^tire loaded radius (fl|fr|rl|rr)$", 4, False),
    "max_suspension_travel": (r"^max sus travel (fl|fr|rl|rr)$", 4, False),
    "steering": (r"^steering angle$", 1, False),
}


def finite_or_none(value: float) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), 6)


def sanitize(obj: Any) -> Any:
    """Replace NaN/inf by None and numpy scalars by Python scalars so the report is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return sanitize(obj.item())
    if isinstance(obj, float):
        return finite_or_none(obj)
    return obj


def fit_dict(fit: Fit) -> dict[str, Any]:
    return {
        "slope": finite_or_none(fit.slope),
        "intercept": finite_or_none(fit.intercept),
        "r2": finite_or_none(fit.r2),
        "corr": finite_or_none(fit.corr),
        "n": fit.n,
    }


def match_concepts(channels: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Channels matching each audit concept, with units and rates."""
    listed = list(channels)
    result: dict[str, dict[str, Any]] = {}
    for concept, (pattern, expected, required) in CONCEPTS.items():
        regex = re.compile(pattern)
        hits = [c for c in listed if regex.search(str(c["name"]).lower())]
        result[concept] = {
            "present": len(hits) > 0,
            "complete": len(hits) >= expected,
            "expected_channels": expected,
            "required": required,
            "channels": [
                {
                    "name": c["name"],
                    "unit": c["unit"],
                    "frequency_hz": c["frequency_hz"],
                    "sample_count": c["sample_count"],
                }
                for c in hits
            ],
        }
    return result


def schema_signature(channels: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 over the ordered (name, short name, unit) list: equal signatures mean identical channel schemas.

    Log rates are compared separately because the same schema is logged at different rates.
    """
    payload = json.dumps([[c["name"], c["short_name"], c["unit"]] for c in channels])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_columns(
    stint_dir: Path, manifest: Mapping[str, Any], wanted: Iterable[str]
) -> tuple[dict[str, FloatArray], int]:
    """Read the wanted channels that share the most common rate; returns (columns, rate)."""
    by_file: dict[str, list[str]] = {}
    rates: Counter[int] = Counter()
    wanted_set = set(wanted)
    for chan in manifest["channels"]:
        if chan["name"] in wanted_set and chan["exported"]:
            by_file.setdefault(chan["parquet"], []).append(chan["column"])
            rates[int(chan["frequency_hz"])] += 1
    if not rates:
        return {}, 0
    rate = rates.most_common(1)[0][0]
    columns: dict[str, FloatArray] = {}
    rate_files = {p["file"] for p in manifest["parquet"] if int(p["frequency_hz"]) == rate}
    column_to_name = {c["column"]: c["name"] for c in manifest["channels"]}
    for file_name, cols in by_file.items():
        if file_name not in rate_files:
            continue
        table = pq.read_table(stint_dir / file_name, columns=cols)
        for col in cols:
            columns[column_to_name[col]] = np.asarray(table.column(col).to_numpy(), dtype=np.float64)
    return columns, rate


def dynamic_channels() -> tuple[str, ...]:
    """Continuously varying channels whose value changes mark a new simulator sample."""
    corners = tuple(travel(c) for c in CORNERS) + tuple(tyre_load(c) for c in CORNERS)
    return (*POSITION, SPEED_KMH, CG_HEIGHT, ACC_LON, ACC_LAT, ACC_VERT, PITCH, ROLL, *corners)


class StintSignals:
    """Channels of one stint resampled to its telemetry update rows."""

    def __init__(self, columns: Mapping[str, FloatArray], log_rate_hz: int) -> None:
        self.log_rate_hz = log_rate_hz
        self.raw = columns
        self.rows: IntArray = update_rows_any([columns[n] for n in dynamic_channels() if n in columns])
        self.t: FloatArray = self.rows / float(log_rate_hz)
        histogram = interval_histogram(self.rows)
        self.interval_histogram = histogram
        median_interval = float(np.median(np.diff(self.rows))) if len(self.rows) > 1 else math.nan
        self.median_interval_rows = median_interval
        self.effective_rate_hz = log_rate_hz / median_interval if median_interval > 0 else math.nan
        self.window = max(2, round(self.effective_rate_hz)) if math.isfinite(self.effective_rate_hz) else 50
        self.half_window = max(1, self.window // 2)
        self.speed = self.col(SPEED_KMH) / 3.6
        eligible = self.speed > MIN_SPEED_MPS
        if OFF_TRACK in columns:
            eligible &= self.col(OFF_TRACK) <= 0
        if IN_PIT in columns:
            eligible &= self.col(IN_PIT) <= 0
        edge = 2 * self.window
        eligible[:edge] = False
        eligible[-edge:] = False
        self.eligible: BoolArray = eligible
        self.laps: IntArray = lap_ids(self.col(CLOCK))

    def has(self, *names: str) -> bool:
        return all(name in self.raw for name in names)

    def col(self, name: str) -> FloatArray:
        values: FloatArray = self.raw[name][self.rows]
        return values


def rate_section(sig: StintSignals, manifest: Mapping[str, Any], concepts: Mapping[str, Any]) -> dict[str, Any]:
    total_intervals = sum(sig.interval_histogram.values())
    per_channel: dict[str, Any] = {}
    for concept in (
        "suspension_travel",
        "cg_height",
        "pitch",
        "roll",
        "wheel_load",
        "speed",
        "acceleration",
        "ride_height",
    ):
        for chan in concepts[concept]["channels"]:
            name = chan["name"]
            if name not in sig.raw:
                continue
            values = sig.raw[name]
            changed = np.flatnonzero(np.diff(values) != 0) + 1
            on_update = np.isin(changed, sig.rows).mean() if len(changed) else math.nan
            per_channel[name] = {
                "log_rate_hz": chan["frequency_hz"],
                "change_rate_hz": change_fraction(values) * sig.log_rate_hz,
                "changes_on_update_rows_fraction": on_update,
            }
    raw_rate = sig.raw.get(RAW_RATE)
    longer = sum(count for interval, count in sig.interval_histogram.items() if interval > 1)
    return {
        "log_rates_hz": manifest["rates_hz"],
        "update_detector": "rows where any of: " + ", ".join(n for n in dynamic_channels() if n in sig.raw),
        "lap_time_change_fraction": change_fraction(sig.raw[CLOCK]),
        "update_rows_fraction_of_log_rows": len(sig.rows) / len(sig.raw[CLOCK]),
        "intervals_longer_than_one_log_sample_fraction": longer / total_intervals if total_intervals else None,
        "update_interval_histogram_samples": sig.interval_histogram,
        "update_interval_share": {str(k): v / total_intervals for k, v in sig.interval_histogram.items()}
        if total_intervals
        else {},
        "effective_update_rate_hz": sig.effective_rate_hz,
        "raw_data_sample_rate_channel_hz": None
        if raw_rate is None
        else {"median": float(np.median(raw_rate)), "mean": float(np.mean(raw_rate))},
        "channels": per_channel,
    }


def _heading_change(a: FloatArray, b: FloatArray, starts: IntArray, window: int, smooth_n: int) -> FloatArray:
    heading = np.unwrap(np.arctan2(np.gradient(smooth(b, smooth_n)), np.gradient(smooth(a, smooth_n))))
    change: FloatArray = heading[starts + window] - heading[starts]
    return change


def estimate_dict(estimate: BootstrapEstimate, *, statistic: str, unit: str, block: str) -> dict[str, Any]:
    return {
        "statistic": statistic,
        "unit": unit,
        "estimate": estimate.estimate,
        "bootstrap_se": estimate.se,
        "ci95_percentile": list(estimate.ci95),
        "n": estimate.n_rows,
        "blocks_with_enough_data": estimate.n_blocks,
        "blocks_total": estimate.n_blocks_total,
        "block": block,
        "bootstrap_replicates": estimate.n_boot,
    }


def _corr01(gram: FloatArray) -> FloatArray:
    return gram_corr(gram, 0, 1)


def _slope_with_intercept(gram: FloatArray) -> FloatArray:
    slope: FloatArray = gram_ols(gram, 1, [0], intercept=True)[..., 0]
    return slope


def _slope_through_origin(gram: FloatArray) -> FloatArray:
    slope: FloatArray = gram_ols(gram, 1, [0], intercept=False)[..., 0]
    return slope


def _first_of_two_regressors(gram: FloatArray) -> FloatArray:
    coef: FloatArray = gram_ols(gram, 2, [0, 1], intercept=True)[..., 0]
    return coef


# test id -> (decision name, expected sign of the estimate for the ACTI convention stated by the decision name)
SIGN_DECISIONS: dict[str, tuple[str, int]] = {
    "vertical_points_up_from_load": ("z_vertical_acceleration_vs_total_load_highpass_corr", +1),
    "heading_counterclockwise_in_left_turns": ("xy_heading_change_vs_right_minus_left_load_corr_1s", +1),
    "accel_longitudinal_positive_forward": ("dv_dt_vs_g0_accel_longitudinal_slope_1s", +1),
    "accel_lateral_positive_left": ("accel_lateral_vs_right_minus_left_load_corr", +1),
    "accel_vertical_positive_up": ("accel_vertical_vs_total_load_highpass_corr", +1),
    "yaw_rate_positive_clockwise_from_above": ("yaw_rate_vs_right_minus_left_load_corr", -1),
    "pitch_grade_coefficient_positive": ("pitch_vs_grade_coefficient_1s", +1),
    "pitch_positive_nose_up_from_brake_dive": ("pitch_vs_dive_same_position_slope", -1),
    "pitch_positive_nose_up_from_squat": ("pitch_vs_accel_longitudinal_same_position_slope", +1),
    "roll_positive_left_side_up_vs_suspension": ("roll_vs_suspension_roll_same_position_slope", +1),
    "roll_positive_left_side_up_vs_ay": ("roll_vs_accel_lateral_same_position_slope", +1),
    "pitch_rate_same_sign_as_pitch": ("pitch_rate_vs_d_pitch_dt_corr", +1),
    "roll_rate_same_sign_as_roll": ("roll_rate_vs_d_roll_dt_corr", +1),
    "steering_positive_right_turn": ("steering_vs_right_minus_left_load_corr", -1),
    **{
        f"suspension_travel_{c.lower()}_positive_compression": (f"suspension_travel_{c.lower()}_vs_tyre_load_corr", +1)
        for c in CORNERS
    },
}
INTERVAL_DECISIONS: dict[str, tuple[str, tuple[float, float]]] = {
    "pitch_includes_road_grade": ("pitch_vs_grade_coefficient_1s", GRADE_COEFFICIENT_RANGE),
}


def axis_section(sig: StintSignals, *, seed: int = 0) -> dict[str, Any]:
    """Vertical axis, handedness, world-frame units and body-frame sign conventions with bootstrap uncertainty."""
    needed: tuple[str, ...] = (*POSITION, SPEED_KMH, ACC_LON, ACC_LAT, ACC_VERT, PITCH, ROLL, YAW_RATE)
    needed += tuple(travel(c) for c in CORNERS) + tuple(tyre_load(c) for c in CORNERS)
    if not sig.has(*needed):
        return {"status": "not_run", "missing": [n for n in needed if n not in sig.raw]}
    rng = np.random.default_rng(seed)
    el = sig.eligible
    w, hw = sig.window, sig.half_window
    t = sig.t
    v = sig.speed
    rate = sig.effective_rate_hz
    pos = {axis: sig.col(name) for axis, name in zip("XYZ", POSITION, strict=True)}
    loads = {c: sig.col(tyre_load(c)) for c in CORNERS}
    travels = {c: sig.col(travel(c)) for c in CORNERS}
    right_minus_left_load = (loads["FR"] + loads["RR"]) - (loads["FL"] + loads["RL"])
    total_load = sum(loads.values(), np.zeros_like(v))
    ax, ay, az = sig.col(ACC_LON), sig.col(ACC_LAT), sig.col(ACC_VERT)
    pitch, roll, yaw_rate = sig.col(PITCH), sig.col(ROLL), sig.col(YAW_RATE)
    dive = 0.5 * (travels["FL"] + travels["FR"]) - 0.5 * (travels["RL"] + travels["RR"])
    susp_roll = 0.5 * (travels["FR"] + travels["RR"]) - 0.5 * (travels["FL"] + travels["RL"])
    min_rows = max(10, round(MIN_BLOCK_SECONDS * rate)) if math.isfinite(rate) else 500
    sign_tests: dict[str, dict[str, Any]] = {}

    def boot(  # noqa: PLR0917 - local helper, positional arguments mirror the table of tests
        name: str,
        columns: Sequence[FloatArray],
        blocks: IntArray,
        statistic: str,
        unit: str,
        block: str,
        min_block_rows: int,
    ) -> None:
        function = {
            "pearson_corr": _corr01,
            "ols_slope_with_intercept": _slope_with_intercept,
            "ols_slope_through_origin": _slope_through_origin,
            "ols_first_coefficient_two_regressors_with_intercept": _first_of_two_regressors,
        }[statistic]
        grams: BlockGram = block_gram(columns, blocks)
        estimate = block_bootstrap(grams, function, n_boot=BOOTSTRAP_REPLICATES, rng=rng, min_block_rows=min_block_rows)
        sign_tests[name] = estimate_dict(estimate, statistic=statistic, unit=unit, block=block)

    lap_rows = sig.laps[el]

    # 1. Vertical axis: the horizontal plane must reproduce the integrated ground speed.
    steps = {axis: np.diff(smooth(values, hw)) for axis, values in pos.items()}
    step_el = el[1:] & el[:-1]
    integrated = 0.5 * (v[1:] + v[:-1]) * np.diff(t)
    plane_ratio: dict[str, float] = {}
    for a_axis, b_axis in (("X", "Y"), ("X", "Z"), ("Y", "Z")):
        path = np.hypot(steps[a_axis], steps[b_axis])
        plane_ratio[a_axis + b_axis] = float(path[step_el].sum() / integrated[step_el].sum())
    best_plane = min(plane_ratio, key=lambda p: abs(plane_ratio[p] - 1.0))
    vertical = next(axis for axis in "XYZ" if axis not in best_plane)
    spans = {axis: float(np.ptp(values[el])) for axis, values in pos.items()}
    # cyclic order keeps (a, b, vertical) right-handed
    a_name, b_name = {"Z": ("X", "Y"), "Y": ("Z", "X"), "X": ("Y", "Z")}[vertical]
    horizontal_step = np.hypot(np.diff(pos[a_name]), np.diff(pos[b_name]))[step_el]
    ratios_2d = distance_ratio_windows(horizontal_step, integrated[step_el])
    step_3d = np.sqrt(sum((np.diff(values) ** 2 for values in pos.values()), np.zeros(len(v) - 1)))[step_el]
    ratios_3d = distance_ratio_windows(step_3d, integrated[step_el])

    starts = window_starts(len(v), w)
    win_ok = window_all(el, starts, w)
    lap_windows = sig.laps[starts] if len(starts) else np.zeros(0, dtype=np.int64)
    dpsi = _heading_change(pos[a_name], pos[b_name], starts, w, hw)
    dload_w = window_mean(right_minus_left_load, starts, w)
    turn_ok = win_ok & (np.abs(dpsi) < 3.0)

    # 2. Handedness (with the vertical coordinate up): left turns must turn the heading counterclockwise.
    handed_corr = pearson(dpsi[turn_ok], dload_w[turn_ok])
    boot(
        "xy_heading_change_vs_right_minus_left_load_corr_1s",
        [dpsi[turn_ok], dload_w[turn_ok]],
        lap_windows[turn_ok],
        "pearson_corr",
        "1",
        "lap",
        MIN_BLOCK_WINDOWS,
    )

    # 3. Up direction: tyre normal load rises when the car is accelerated upward (independent of any angle convention).
    vert = smooth(pos[vertical], hw)
    vertical_acc = np.gradient(np.gradient(vert, t), t)
    load_hp = highpass(total_load, hw, 10 * w)
    vertical_acc_vs_load = pearson(vertical_acc[el], load_hp[el])
    boot(
        "z_vertical_acceleration_vs_total_load_highpass_corr",
        [vertical_acc[el], load_hp[el]],
        lap_rows,
        "pearson_corr",
        "1",
        "lap",
        min_rows,
    )

    # 4. Pitch sign: grade coefficient (its meaning depends on the global up decision, not on this stint's own up vote),
    # and brake dive / squat on same-position lap differences (bank- and grade-free). Roll from suspension roll and a_y.
    horiz_a, horiz_b = smooth(pos[a_name], hw), smooth(pos[b_name], hw)
    rise = vert[starts + w] - vert[starts]
    run = np.hypot(horiz_a[starts + w] - horiz_a[starts], horiz_b[starts + w] - horiz_b[starts])
    grade_ok = win_ok & (run > MIN_SPEED_MPS * w / rate * 0.5)
    grade_deg = np.degrees(np.arctan2(rise, np.maximum(run, 1e-9)))
    pitch_w, ax_w = window_mean(pitch, starts, w), window_mean(ax, starts, w)
    grade_coef, grade_r2, grade_n = multi_fit([grade_deg[grade_ok], ax_w[grade_ok]], pitch_w[grade_ok])
    boot(
        "pitch_vs_grade_coefficient_1s",
        [grade_deg[grade_ok], ax_w[grade_ok], pitch_w[grade_ok]],
        lap_windows[grade_ok],
        "ols_first_coefficient_two_regressors_with_intercept",
        "deg/deg",
        "lap",
        MIN_BLOCK_WINDOWS,
    )

    pair_a, pair_b = same_position_pairs(pos["X"], pos["Y"], pos["Z"], sig.laps, el)
    enough_pairs = len(pair_a) >= MIN_SAME_POSITION_PAIRS
    lap_pairs = sig.laps[pair_a] * 100_000 + sig.laps[pair_b]

    def paired_fit(x: FloatArray, y: FloatArray, name: str, unit: str) -> Fit:
        if not enough_pairs:
            sign_tests[name] = {"statistic": "ols_slope_through_origin", "unit": unit, "n": len(pair_a)}
            return Fit(math.nan, math.nan, math.nan, math.nan, len(pair_a))
        sx, sy = smooth(x, hw), smooth(y, hw)
        dx, dy = sx[pair_a] - sx[pair_b], sy[pair_a] - sy[pair_b]
        boot(name, [dx, dy], lap_pairs, "ols_slope_through_origin", unit, "lap_pair", MIN_BLOCK_PAIRS)
        return fit_line(dx, dy, intercept=False)

    pitch_vs_dive = paired_fit(dive, pitch, "pitch_vs_dive_same_position_slope", "deg/mm")
    pitch_vs_ax = paired_fit(ax, pitch, "pitch_vs_accel_longitudinal_same_position_slope", "deg/G")
    roll_vs_susp_roll = paired_fit(susp_roll, roll, "roll_vs_suspension_roll_same_position_slope", "deg/mm")
    roll_vs_ay = paired_fit(ay, roll, "roll_vs_accel_lateral_same_position_slope", "deg/G")
    susp_roll_vs_ay = fit_line(
        smooth(ay, hw)[pair_a] - smooth(ay, hw)[pair_b],
        smooth(susp_roll, hw)[pair_a] - smooth(susp_roll, hw)[pair_b],
        intercept=False,
    )

    # 5. Body-frame channels against physical references.
    dv = (smooth(v, hw)[starts + w] - smooth(v, hw)[starts]) / (w / rate)
    ax_fit = fit_line(STANDARD_GRAVITY * window_mean(ax, starts, w)[win_ok], dv[win_ok], intercept=True)
    boot(
        "dv_dt_vs_g0_accel_longitudinal_slope_1s",
        [STANDARD_GRAVITY * ax_w[win_ok], dv[win_ok]],
        lap_windows[win_ok],
        "ols_slope_with_intercept",
        "1",
        "lap",
        MIN_BLOCK_WINDOWS,
    )
    yaw_int = window_mean(np.radians(yaw_rate), starts, w) * (w / rate)
    yaw_fit = fit_line(yaw_int[turn_ok], dpsi[turn_ok], intercept=True)
    ay_vs_v_yaw = fit_line(
        window_mean(v * np.radians(yaw_rate), starts, w)[win_ok],
        STANDARD_GRAVITY * window_mean(ay, starts, w)[win_ok],
        intercept=True,
    )
    sin_grade = rise / np.maximum(np.hypot(rise, run), 1e-9)
    gravity_fit = fit_line(
        STANDARD_GRAVITY * sin_grade[grade_ok],
        (STANDARD_GRAVITY * ax_w - dv)[grade_ok],
        intercept=True,
    )
    az_smooth, load_hp5 = smooth(az, 5), highpass(total_load, 5, 10 * w)
    row_tests: list[tuple[str, FloatArray, FloatArray]] = [
        ("accel_lateral_vs_right_minus_left_load_corr", ay, right_minus_left_load),
        ("accel_vertical_vs_total_load_highpass_corr", az_smooth, load_hp5),
        ("yaw_rate_vs_right_minus_left_load_corr", yaw_rate, right_minus_left_load),
        *((f"suspension_travel_{c.lower()}_vs_tyre_load_corr", travels[c], loads[c]) for c in CORNERS),
    ]
    if sig.has(PITCH_RATE, ROLL_RATE):
        row_tests.append(
            ("pitch_rate_vs_d_pitch_dt_corr", np.gradient(smooth(pitch, 3), t), smooth(sig.col(PITCH_RATE), 3))
        )
        row_tests.append(
            ("roll_rate_vs_d_roll_dt_corr", np.gradient(smooth(roll, 3), t), smooth(sig.col(ROLL_RATE), 3))
        )
    if sig.has(STEERING):
        row_tests.append(("steering_vs_right_minus_left_load_corr", sig.col(STEERING), right_minus_left_load))
    for name, x_values, y_values in row_tests:
        boot(name, [x_values[el], y_values[el]], lap_rows, "pearson_corr", "1", "lap", min_rows)

    tests: dict[str, Any] = {
        "chassis_velocity_x_over_speed_median": float(np.median(sig.col(VELOCITY[0])[el] / v[el]))
        if sig.has(VELOCITY[0])
        else None,
        "accel_longitudinal": {"dv_dt_vs_ax_g_1s": fit_dict(ax_fit)},
        "accel_lateral": {
            "corr_with_right_minus_left_load": pearson(ay[el], right_minus_left_load[el]),
            "ay_g_vs_speed_times_yaw_rate_1s": fit_dict(ay_vs_v_yaw),
        },
        "accel_vertical": {
            "mean_g": float(np.mean(az[el])),
            "corr_with_total_load_highpass": pearson(az_smooth[el], load_hp5[el]),
        },
        "yaw_rate": {
            "corr_with_right_minus_left_load": pearson(yaw_rate[el], right_minus_left_load[el]),
            "heading_change_vs_integrated_yaw_rate_1s": fit_dict(yaw_fit),
        },
        "pitch_angle": {
            "same_position_vs_dive_deg_per_mm": fit_dict(pitch_vs_dive),
            "same_position_vs_ax_deg_per_g": fit_dict(pitch_vs_ax),
            "windowed_vs_grade_deg_and_ax_g": {
                "grade_coef": grade_coef[0],
                "ax_coef": grade_coef[1],
                "intercept_deg": grade_coef[2],
                "r2": grade_r2,
                "n_windows": grade_n,
            },
        },
        "roll_angle": {
            "same_position_vs_suspension_roll_deg_per_mm": fit_dict(roll_vs_susp_roll),
            "same_position_vs_ay_deg_per_g": fit_dict(roll_vs_ay),
            "raw_corr_with_right_minus_left_load": pearson(roll[el], right_minus_left_load[el]),
        },
        "suspension_roll_vs_ay_mm_per_g_same_position": fit_dict(susp_roll_vs_ay),
        "same_position_pairs": len(pair_a),
        "suspension_travel": {
            c: {
                "corr_with_tyre_load": pearson(travels[c][el], loads[c][el]),
                "corr_with_speed_squared": pearson(travels[c][el], v[el] ** 2),
            }
            for c in CORNERS
        },
        "dive_vs_ax_corr": pearson(dive[el], ax[el]),
        "gravity_in_accel_longitudinal": {
            "residual_vs_g_sin_grade_1s": fit_dict(gravity_fit),
            "max_abs_grade_deg": float(np.max(np.abs(grade_deg[grade_ok]))) if grade_ok.any() else None,
        },
    }
    if sig.has(PITCH_RATE, ROLL_RATE):
        tests["pitch_rate_corr_with_d_pitch_dt"] = pearson(
            np.gradient(smooth(pitch, 3), t)[el], smooth(sig.col(PITCH_RATE), 3)[el]
        )
        tests["roll_rate_corr_with_d_roll_dt"] = pearson(
            np.gradient(smooth(roll, 3), t)[el], smooth(sig.col(ROLL_RATE), 3)[el]
        )
    if sig.has(STEERING):
        tests["steering_corr_with_right_minus_left_load"] = pearson(sig.col(STEERING)[el], right_minus_left_load[el])
    if sig.has(VELOCITY[1]):
        tests["chassis_velocity_y_corr_with_right_minus_left_load"] = pearson(
            sig.col(VELOCITY[1])[el], right_minus_left_load[el]
        )
    if sig.has(CG_HEIGHT):
        tests["cg_height_corr_with_speed_squared"] = pearson(sig.col(CG_HEIGHT)[el], v[el] ** 2)

    # 6. Lap winding (complete laps only): signed area and integrated ISO yaw angle.
    iso_yaw_sign = -1.0 if tests["yaw_rate"]["corr_with_right_minus_left_load"] < 0 else 1.0
    lap_records = []
    lap_values = np.unique(sig.laps)
    for lap in lap_values[1:-1]:
        sel = sig.laps == lap
        if sel.sum() < 10 * w:
            continue
        dt = np.diff(t[sel], append=t[sel][-1])
        lap_records.append(
            {
                "lap_index": int(lap),
                "duration_s": float(t[sel][-1] - t[sel][0]),
                "signed_area_horizontal_m2": signed_area(pos[a_name][sel], pos[b_name][sel]),
                "integrated_iso_yaw_deg": float(np.sum(iso_yaw_sign * yaw_rate[sel] * dt)),
            }
        )

    return {
        "status": "ok",
        "vertical_axis": {
            "detected": POSITION["XYZ".index(vertical)],
            "horizontal_pair_right_handed_order": [POSITION["XYZ".index(a_name)], POSITION["XYZ".index(b_name)]],
            "plane_path_over_integrated_speed": plane_ratio,
            "eligible_spans_m": spans,
            "g1_style_distance_ratio_1km_horizontal": ratio_summary(ratios_2d),
            "g1_style_distance_ratio_1km_3d": ratio_summary(ratios_3d),
        },
        "up_direction": {
            "corr_vertical_acceleration_with_total_load_highpass": vertical_acc_vs_load,
            "pitch_grade_coefficient": grade_coef[0],
        },
        "handedness": {"corr_heading_change_with_right_minus_left_load_1s": handed_corr},
        "sign_tests": sign_tests,
        "tests": tests,
        "laps": lap_records,
        "_gravity_windows": {
            "g_sin_grade": (STANDARD_GRAVITY * sin_grade[grade_ok]).tolist(),
            "residual": (STANDARD_GRAVITY * ax_w - dv)[grade_ok].tolist(),
        },
    }


def ratio_summary(ratios: FloatArray) -> dict[str, Any]:
    if len(ratios) == 0:
        return {"n_windows": 0}
    return {
        "n_windows": len(ratios),
        "median": float(np.median(ratios)),
        "p05": float(np.percentile(ratios, 5)),
        "p95": float(np.percentile(ratios, 95)),
        "min": float(np.min(ratios)),
        "max": float(np.max(ratios)),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Ride-height dependence (decision D9)

RH_SOURCE_COLUMNS: tuple[str, ...] = (
    *(travel(c) for c in CORNERS),
    *(loaded_radius(c) for c in CORNERS),
    ride_height("FL"),
    ride_height("RL"),
)
RH_FEATURES: tuple[str, ...] = (
    "travel_front_mean",
    "loaded_radius_front_mean",
    "travel_rear_mean",
    "loaded_radius_rear_mean",
    *(f"travel_{c.lower()}" for c in CORNERS),
    *(f"loaded_radius_{c.lower()}" for c in CORNERS),
    "ride_height_front",
    "ride_height_rear",
)


def _rh_transform() -> FloatArray:
    """Matrix mapping the ten source columns onto :data:`RH_FEATURES` (axle means are linear combinations)."""
    a = np.zeros((len(RH_FEATURES), len(RH_SOURCE_COLUMNS)))
    a[0, [0, 1]] = 0.5
    a[1, [4, 5]] = 0.5
    a[2, [2, 3]] = 0.5
    a[3, [6, 7]] = 0.5
    for i in range(8):
        a[4 + i, i] = 1.0
    a[12, 8] = 1.0
    a[13, 9] = 1.0
    return a


RH_TRANSFORM = _rh_transform()
_Y = {"front": RH_FEATURES.index("ride_height_front"), "rear": RH_FEATURES.index("ride_height_rear")}
RH_MODELS: dict[str, dict[str, tuple[int, ...]]] = {
    "travel": {"front": (0,), "rear": (2,)},
    "travel_and_loaded_radius": {"front": (0, 1), "rear": (2, 3)},
    "four_corner_travel_and_loaded_radius": {"front": tuple(range(4, 12)), "rear": tuple(range(4, 12))},
}


def _features(gram: FloatArray) -> FloatArray:
    transformed: FloatArray = RH_TRANSFORM @ gram @ RH_TRANSFORM.T
    return transformed


def map_coefficients(gram: FloatArray, xs: Sequence[int], y: int) -> FloatArray:
    """Least-squares map (no intercept: every stint is demeaned) of feature ``y`` on features ``xs``."""
    idx = list(xs)
    coef: FloatArray = np.linalg.pinv(gram[np.ix_(idx, idx)]) @ gram[idx, y]
    return coef


def residual_power(gram: FloatArray, coef: FloatArray, xs: Sequence[int], y: int) -> float:
    """``sum (y - coef . x)^2`` from a Gram matrix (or band power from a band Gram matrix)."""
    idx = list(xs)
    value = gram[y, y] - 2.0 * float(coef @ gram[idx, y]) + float(coef @ gram[np.ix_(idx, idx)] @ coef)
    return max(float(value), 0.0)


def _band_record(band_sums: FloatArray, windows: int, coef: FloatArray, xs: Sequence[int], y: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b, name in enumerate(RH_BAND_NAMES):
        power_y = float(band_sums[b, y, y]) / windows if windows else math.nan
        power_res = residual_power(band_sums[b], coef, xs, y) / windows if windows else math.nan
        out[name] = {
            "ride_height_rms_mm": math.sqrt(power_y) if math.isfinite(power_y) else math.nan,
            "residual_rms_mm": math.sqrt(power_res) if math.isfinite(power_res) else math.nan,
            "explained_fraction": 1.0 - power_res / power_y if power_y > 0 else math.nan,
        }
    return out


def _demeaned_gram(rows: FloatArray) -> FloatArray:
    centered = rows - rows.mean(axis=0)
    gram: FloatArray = centered.T @ centered
    return gram


def ride_height_section(sig: StintSignals) -> dict[str, Any]:
    """Left/right identity of the Ride Height channels and their linear dependence on travel and loaded radius.

    The maps use eligible update rows with all four tyres loaded (a geometric contact map cannot describe airborne or
    crash samples, where the loaded radius saturates at the free radius); the in-sample fit with the zero-load rows
    kept is reported alongside so their influence stays visible.
    """
    needed = (*RH_SOURCE_COLUMNS, ride_height("FR"), ride_height("RR"), *(tyre_load(c) for c in CORNERS))
    if not sig.has(*needed):
        return {"status": "not_run", "missing": [n for n in needed if n not in sig.raw]}
    left_right: dict[str, Any] = {}
    for axle, (left, right) in {"front": ("FL", "FR"), "rear": ("RL", "RR")}.items():
        a, b = sig.raw[ride_height(left)], sig.raw[ride_height(right)]
        left_right[f"{axle}_equal_fraction_all_log_rows"] = float(np.mean(a == b))
        left_right[f"{axle}_max_abs_difference_mm"] = float(np.max(np.abs(a - b)))
    el = sig.eligible
    contact = np.all(np.stack([sig.col(tyre_load(c)) > 0 for c in CORNERS]), axis=0)
    mask = el & contact
    data = np.column_stack([sig.col(name) for name in RH_SOURCE_COLUMNS])
    n = int(mask.sum())
    rows = {
        "eligible_update_rows": int(el.sum()),
        "all_tyres_loaded_rows": n,
        "zero_load_fraction_of_eligible": float(np.mean(~contact[el])) if el.any() else math.nan,
    }
    if n < 100:
        return {"status": "not_run", "left_equals_right": left_right, "rows": rows}
    time_gram = _demeaned_gram(data[mask])
    with_zero_load = _features(_demeaned_gram(data[el]))
    fs = sig.effective_rate_hz
    nperseg = int(2 ** round(math.log2(RH_WINDOW_S * fs)))
    breaks = np.concatenate([[False], np.diff(sig.rows) > 1.5 * sig.median_interval_rows])
    runs = contiguous_runs(mask, breaks, nperseg)
    edges = (*RH_BAND_EDGES_HZ, fs / 2.0)
    bands: BandGrams = band_grams(
        [data[:, i] for i in range(data.shape[1])], runs, fs_hz=fs, nperseg=nperseg, edges_hz=edges
    )
    features = _features(time_gram)
    band_features = np.stack([_features(bands.sums[b]) for b in range(len(RH_BAND_NAMES))])
    in_sample: dict[str, Any] = {}
    kept: dict[str, Any] = {}
    for axle, y in _Y.items():
        axle_record: dict[str, Any] = {"ride_height_sd_mm": math.sqrt(features[y, y] / n), "models": {}}
        for model, spec in RH_MODELS.items():
            xs = spec[axle]
            coef = map_coefficients(features, xs, y)
            ssr = residual_power(features, coef, xs, y)
            axle_record["models"][model] = {
                "r2": 1.0 - ssr / features[y, y] if features[y, y] > 0 else math.nan,
                "residual_rms_mm": math.sqrt(ssr / n),
                "coefficients": {RH_FEATURES[i]: float(c) for i, c in zip(xs, coef, strict=True)},
                "bands": _band_record(band_features, bands.windows, coef, xs, y),
            }
        in_sample[axle] = axle_record
        xs = RH_MODELS["travel_and_loaded_radius"][axle]
        coef_all = map_coefficients(with_zero_load, xs, y)
        yy_all = with_zero_load[y, y]
        kept[axle] = {
            "ride_height_sd_mm": math.sqrt(yy_all / rows["eligible_update_rows"]),
            "travel_and_loaded_radius_r2": 1.0 - residual_power(with_zero_load, coef_all, xs, y) / yy_all
            if yy_all > 0
            else math.nan,
        }
    return {
        "status": "ok",
        "left_equals_right": left_right,
        "rows": rows,
        "in_sample_zero_load_rows_kept": kept,
        "spectral": {
            "fs_hz": fs,
            "nperseg": nperseg,
            "window_s": nperseg / fs,
            "lowest_resolved_frequency_hz": fs / nperseg,
            "band_edges_hz": list(edges),
            "contiguous_runs": len(runs),
            "windows": bands.windows,
        },
        "in_sample": in_sample,
        "_gram": {"time": features, "n": n, "bands": band_features, "windows": bands.windows},
    }


def ride_height_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Across-stint ride-height dependence: identity, in-sample maps and the BRN/RBR map applied to every track."""
    grams: list[tuple[str, dict[str, Any]]] = []
    identity_front: list[float] = []
    identity_rear: list[float] = []
    in_sample_values: dict[str, dict[str, dict[str, list[float]]]] = {}
    zero_load_fraction: list[float] = []
    kept_values: dict[str, dict[str, list[float]]] = {}
    for record in records:
        section = record.get("ride_height_dependence") or {}
        left_right = section.get("left_equals_right")
        if left_right:
            identity_front.append(left_right["front_equal_fraction_all_log_rows"])
            identity_rear.append(left_right["rear_equal_fraction_all_log_rows"])
        if section.get("status") != "ok":
            continue
        grams.append((str(record["stint"]).split("/")[0], section["_gram"]))
        zero_load_fraction.append(section["rows"]["zero_load_fraction_of_eligible"])
        for axle, values in section["in_sample_zero_load_rows_kept"].items():
            for key, value in values.items():
                kept_values.setdefault(axle, {}).setdefault(key, []).append(value)
        for axle, axle_record in section["in_sample"].items():
            for model, stats in axle_record["models"].items():
                bucket = in_sample_values.setdefault(axle, {}).setdefault(model, {})
                bucket.setdefault("r2", []).append(stats["r2"])
                bucket.setdefault("residual_rms_mm", []).append(stats["residual_rms_mm"])
                bucket.setdefault("ride_height_sd_mm", []).append(axle_record["ride_height_sd_mm"])
                for band, values in stats["bands"].items():
                    bucket.setdefault(f"{band}_explained_fraction", []).append(values["explained_fraction"])
    dev = [g for track, g in grams if track in RH_DEVELOPMENT_TRACKS]
    out_of_sample: dict[str, Any] = {}
    development_map: dict[str, Any] = {}
    if dev:
        pooled = np.sum([g["time"] for g in dev], axis=0)
        for model, spec in RH_MODELS.items():
            for axle, y in _Y.items():
                xs = spec[axle]
                coef = map_coefficients(pooled, xs, y)
                development_map.setdefault(model, {})[axle] = {
                    RH_FEATURES[i]: float(c) for i, c in zip(xs, coef, strict=True)
                }
                for track in TRACKS:
                    track_grams = [g for tr, g in grams if tr == track]
                    if not track_grams:
                        continue
                    r2_values = []
                    ssr_total = yy_total = 0.0
                    band_res = np.zeros(len(RH_BAND_NAMES))
                    band_yy = np.zeros(len(RH_BAND_NAMES))
                    windows = 0
                    for g in track_grams:
                        ssr = residual_power(g["time"], coef, xs, y)
                        yy = float(g["time"][y, y])
                        r2_values.append(1.0 - ssr / yy if yy > 0 else math.nan)
                        ssr_total += ssr
                        yy_total += yy
                        windows += g["windows"]
                        for b in range(len(RH_BAND_NAMES)):
                            band_res[b] += residual_power(g["bands"][b], coef, xs, y)
                            band_yy[b] += float(g["bands"][b][y, y])
                    entry = {
                        "role": "validation (out of sample)"
                        if track == RH_VALIDATION_TRACK
                        else "development (in sample)",
                        "stints": len(track_grams),
                        "pooled_r2": 1.0 - ssr_total / yy_total if yy_total > 0 else math.nan,
                        "per_stint_r2": summarize(r2_values),
                        "bands": {
                            name: {
                                "explained_fraction": 1.0 - band_res[b] / band_yy[b] if band_yy[b] > 0 else math.nan,
                                "ride_height_rms_mm": math.sqrt(band_yy[b] / windows) if windows else math.nan,
                                "residual_rms_mm": math.sqrt(band_res[b] / windows) if windows else math.nan,
                            }
                            for b, name in enumerate(RH_BAND_NAMES)
                        },
                    }
                    out_of_sample.setdefault(model, {}).setdefault(axle, {})[track] = entry
    return {
        "decision_ref": "orchestrator decision D9 (2026-09-16); ADR-0013 as amended",
        "question": "Is ACTI Ride Height variation separate information, or a geometric map of exported suspension "
        "travel and tyre loaded radius?",
        "method": (
            "Eligible update rows (audit_parameters.eligible_rows) with all four tyre loads above zero; airborne and "
            "crash samples are excluded because a contact map cannot describe them (the loaded radius saturates at "
            "the free radius). Every stint is demeaned (datum-free, ADR-0013). Linear maps without intercept: axle "
            "ride height (Ride Height FL for the front axle, RL for the rear) on (a) mean axle travel, (b) mean axle "
            "travel and mean axle loaded radius, (c) all four travels and loaded radii. Band powers from "
            "Hann-windowed 50 %-overlapping segments of contiguous rows of that mask; the lowest band starts at "
            "1/window. The development map is fitted on pooled BRN and RBR stints and applied unchanged to every "
            "track; MNZ is out of sample. Pooled values weight stints by ride-height variance, so a few stints with "
            "large excursions dominate them; per-stint medians are reported next to them."
        ),
        "left_equals_right": {
            "stints": len(identity_front),
            "stints_front_identical_all_rows": sum(1 for f in identity_front if f == 1.0),
            "stints_rear_identical_all_rows": sum(1 for f in identity_rear if f == 1.0),
            "front_equal_fraction_min": min(identity_front) if identity_front else None,
            "rear_equal_fraction_min": min(identity_rear) if identity_rear else None,
        },
        "zero_load_fraction_of_eligible_rows": summarize(zero_load_fraction),
        "in_sample_with_zero_load_rows_kept": {
            axle: {key: summarize(values) for key, values in stats.items()} for axle, stats in kept_values.items()
        },
        "in_sample_per_stint": {
            axle: {model: {key: summarize(values) for key, values in stats.items()} for model, stats in models.items()}
            for axle, models in in_sample_values.items()
        },
        "development_map_brn_rbr": {"coefficients": development_map, "stints": len(dev)},
        "development_map_applied": out_of_sample,
        "scoring_rules": [
            "Ride Height channels are datum-free simulator data (ADR-0013); no absolute ride-height, clearance, stall "
            "or threshold claim.",
            "BRN and RBR may be used to develop Q1 observation operators; MNZ is validation only (D9).",
            "When suspension-travel or tyre channels are estimator inputs, ride-height variation is scored only as the "
            "residual after a geometric map fitted on BRN/RBR (development_map_brn_rbr).",
            "Ride-height skill and suspension-travel skill on the same stints are correlated evidence, never "
            "independent confirmations (D9).",
        ],
    }


# ---------------------------------------------------------------------------------------------------------------------
# Quality, encoding and per-stint record


def quality_section(sig: StintSignals) -> dict[str, Any]:
    n = len(sig.rows)
    out: dict[str, Any] = {
        "log_samples": len(sig.raw[CLOCK]),
        "update_rows": n,
        "duration_s": len(sig.raw[CLOCK]) / sig.log_rate_hz,
        "eligible_fraction": float(sig.eligible.mean()),
        "laps_by_clock_resets": int(sig.laps.max()),
    }
    if sig.has(OFF_TRACK):
        out["off_track_fraction"] = float(np.mean(sig.col(OFF_TRACK) > 0))
    if sig.has(IN_PIT):
        out["in_pit_fraction"] = float(np.mean(sig.col(IN_PIT) > 0))
    travel_out: dict[str, float] = {}
    for c in CORNERS:
        if sig.has(travel(c), max_travel(c)):
            values, limit = sig.col(travel(c)), sig.col(max_travel(c))
            travel_out[c] = float(np.mean((values < 0) | (values > limit)))
    out["suspension_travel_outside_0_to_max_fraction"] = travel_out
    if sig.has(*(tyre_load(c) for c in CORNERS)):
        out["any_tyre_load_zero_fraction"] = float(
            np.mean(np.any(np.stack([sig.col(tyre_load(c)) <= 0 for c in CORNERS]), axis=0))
        )
    if sig.has(CG_HEIGHT):
        cg = sig.col(CG_HEIGHT)
        out["cg_height_mm_percentiles"] = {
            "p0_1": float(np.percentile(cg, 0.1)),
            "p50": float(np.percentile(cg, 50)),
            "p99_9": float(np.percentile(cg, 99.9)),
        }
    return out


ENCODING_CONCEPTS = (
    "suspension_travel",
    "cg_height",
    "pitch",
    "roll",
    "wheel_load",
    "speed",
    "acceleration",
    "ride_height",
    "tyre_loaded_radius",
)
_INT_LIMITS: dict[str, tuple[int, int]] = {"int16": (-32768, 32767), "int32": (-(2**31), 2**31 - 1)}


def encoding_section(
    manifest: Mapping[str, Any], columns: Mapping[str, FloatArray], concepts: Mapping[str, Any]
) -> dict[str, Any]:
    """Quantization step and integer saturation of the audited channels.

    ACTI stores these channels as integers with per-file shift/scale; values at the integer limits indicate clipping.
    Decoding (ldparser): value = (code / scale * 10**-dec + shift) * mul.
    """
    by_name = {c["name"]: c for c in manifest["channels"]}
    out: dict[str, Any] = {}
    for concept in ENCODING_CONCEPTS:
        for chan in concepts[concept]["channels"]:
            name = chan["name"]
            meta = by_name[name]
            if name not in columns or not meta["scale"] or not meta["mul"]:
                continue
            scale, dec, shift, mul = meta["scale"], meta["dec"], meta["shift"], meta["mul"]
            entry: dict[str, Any] = {"dtype": meta["dtype"], "unit": meta["unit"], "lsb": mul * 10.0**-dec / scale}
            limits = _INT_LIMITS.get(str(meta["dtype"]))
            if limits is not None:
                codes = np.rint((columns[name] / mul - shift) * scale * 10.0**dec)
                entry["saturated_fraction"] = float(np.mean((codes <= limits[0]) | (codes >= limits[1])))
                entry["representable_range"] = [(limit / scale * 10.0**-dec + shift) * mul for limit in limits]
            out[name] = entry
    return out


def stint_seed(source_sha256: str) -> int:
    """Deterministic bootstrap seed per stint (first 16 hex digits of the source digest)."""
    return int(source_sha256[:16], 16)


def analyze_stint(manifest_path: Path) -> dict[str, Any]:
    """Audit one converted stint."""
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    channels = manifest["channels"]
    concepts = match_concepts(channels)
    wanted = {c["name"] for c in channels}
    columns, rate = load_columns(manifest_path.parent, manifest, wanted)
    record: dict[str, Any] = {
        "stint": manifest["stint_label"],
        "manifest": str(manifest_path),
        "source_sha256": manifest["source"]["sha256"],
        "source_size_bytes": manifest["source"]["size_bytes"],
        "converter": manifest.get("converter"),
        "header": {k: manifest["header"][k] for k in ("vehicle_id", "venue", "event_session", "event_comment")},
        "channel_count": len(channels),
        "log_rates_hz": manifest["rates_hz"],
        "schema_signature": schema_signature(channels),
        "unexported_channels": [c["name"] for c in channels if not c["exported"]],
        "concepts_present": {k: v["present"] for k, v in concepts.items()},
        "laps_info_rows": len(manifest["laps_info"]["rows"]) if manifest.get("laps_info") else None,
        "ldx_details": manifest["ldx"]["details"] if manifest.get("ldx") else None,
    }
    if CLOCK not in columns or SPEED_KMH not in columns:
        record["status"] = "not_run"
        return record
    sig = StintSignals(columns, rate)
    record["status"] = "ok"
    record["rates"] = rate_section(sig, manifest, concepts)
    record["quality"] = quality_section(sig)
    record["encoding"] = encoding_section(manifest, columns, concepts)
    record["axes"] = axis_section(sig, seed=stint_seed(record["source_sha256"]))
    record["ride_height_dependence"] = ride_height_section(sig)
    record["_concepts"] = concepts
    record["_channel_inventory"] = [{"name": c["name"], "unit": c["unit"]} for c in channels]
    return record


def encoding_summary(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Per channel across stints: quantization step range and worst saturation."""
    collected: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        for name, entry in (record.get("encoding") or {}).items():
            collected.setdefault(name, []).append(entry)
    summary: dict[str, Any] = {}
    for name, entries in sorted(collected.items()):
        saturation = [e["saturated_fraction"] for e in entries if "saturated_fraction" in e]
        summary[name] = {
            "unit": entries[0]["unit"],
            "dtypes": sorted({str(e["dtype"]) for e in entries}),
            "lsb_min": min(e["lsb"] for e in entries),
            "lsb_max": max(e["lsb"] for e in entries),
            "saturated_fraction_max": max(saturation) if saturation else None,
            "stints_with_saturation": sum(1 for s in saturation if s > 0),
            "stints": len(entries),
        }
    return summary


COMPACT_PATHS: dict[str, str] = {
    "effective_update_rate_hz": "rates.effective_update_rate_hz",
    "intervals_longer_than_one_log_sample_fraction": "rates.intervals_longer_than_one_log_sample_fraction",
    "raw_data_sample_rate_channel_median_hz": "rates.raw_data_sample_rate_channel_hz.median",
    "duration_s": "quality.duration_s",
    "laps_by_clock_resets": "quality.laps_by_clock_resets",
    "eligible_fraction": "quality.eligible_fraction",
    "off_track_fraction": "quality.off_track_fraction",
    "vertical_axis": "axes.vertical_axis.detected",
    "g1_style_ratio_1km_horizontal_median": "axes.vertical_axis.g1_style_distance_ratio_1km_horizontal.median",
    "roll_vs_suspension_roll_slope": "axes.tests.roll_angle.same_position_vs_suspension_roll_deg_per_mm.slope",
    "roll_vs_ay_slope": "axes.tests.roll_angle.same_position_vs_ay_deg_per_g.slope",
    "same_position_pairs": "axes.tests.same_position_pairs",
    "ride_height_front_r2_travel_and_loaded_radius": (
        "ride_height_dependence.in_sample.front.models.travel_and_loaded_radius.r2"
    ),
    "ride_height_rear_r2_travel_and_loaded_radius": (
        "ride_height_dependence.in_sample.rear.models.travel_and_loaded_radius.r2"
    ),
    "ride_height_front_left_equals_right_fraction": (
        "ride_height_dependence.left_equals_right.front_equal_fraction_all_log_rows"
    ),
    "ride_height_rear_left_equals_right_fraction": (
        "ride_height_dependence.left_equals_right.rear_equal_fraction_all_log_rows"
    ),
}


def compact_record(record: Mapping[str, Any], bands: Mapping[str, Mapping[str, str]] | None = None) -> dict[str, Any]:
    """Key per-stint numbers for the committed report (the sample and reference stints are reported in full)."""
    compact = {
        "stint": record["stint"],
        "status": record.get("status"),
        "source_sha256": record["source_sha256"],
        "log_rates_hz": record["log_rates_hz"],
        "channel_count": record["channel_count"],
        "schema_signature": record["schema_signature"],
        "laps_info_rows": record["laps_info_rows"],
    }
    compact.update({key: dig(record, path) for key, path in COMPACT_PATHS.items()})
    tests = dig(record, "axes.sign_tests") or {}
    compact["sign_tests"] = {
        name: {
            "estimate": entry.get("estimate"),
            "bootstrap_se": entry.get("bootstrap_se"),
            "blocks": entry.get("blocks_with_enough_data"),
        }
        for name, entry in sorted(tests.items())
    }
    compact["family_wise_votes"] = dict(sorted((bands or {}).get(str(record["stint"]), {}).items()))
    return compact


def summarize(values: Iterable[float | None]) -> dict[str, Any]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"n": 0}
    arr = np.asarray(finite)
    return {
        "n": len(finite),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "fraction_positive": float(np.mean(arr > 0)),
    }


def dig(record: Mapping[str, Any], path: str) -> Any:
    node: Any = record
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


AGGREGATE_PATHS: tuple[str, ...] = (
    "rates.effective_update_rate_hz",
    "axes.vertical_axis.plane_path_over_integrated_speed.XY",
    "axes.vertical_axis.plane_path_over_integrated_speed.XZ",
    "axes.vertical_axis.plane_path_over_integrated_speed.YZ",
    "axes.vertical_axis.g1_style_distance_ratio_1km_horizontal.median",
    "axes.vertical_axis.g1_style_distance_ratio_1km_3d.median",
    "axes.vertical_axis.eligible_spans_m.X",
    "axes.vertical_axis.eligible_spans_m.Y",
    "axes.vertical_axis.eligible_spans_m.Z",
    "axes.up_direction.pitch_grade_coefficient",
    "axes.up_direction.corr_vertical_acceleration_with_total_load_highpass",
    "axes.handedness.corr_heading_change_with_right_minus_left_load_1s",
    "axes.tests.chassis_velocity_x_over_speed_median",
    "axes.tests.accel_longitudinal.dv_dt_vs_ax_g_1s.slope",
    "axes.tests.accel_longitudinal.dv_dt_vs_ax_g_1s.corr",
    "axes.tests.accel_lateral.corr_with_right_minus_left_load",
    "axes.tests.accel_lateral.ay_g_vs_speed_times_yaw_rate_1s.slope",
    "axes.tests.accel_vertical.mean_g",
    "axes.tests.accel_vertical.corr_with_total_load_highpass",
    "axes.tests.yaw_rate.corr_with_right_minus_left_load",
    "axes.tests.yaw_rate.heading_change_vs_integrated_yaw_rate_1s.slope",
    "axes.tests.pitch_angle.same_position_vs_dive_deg_per_mm.slope",
    "axes.tests.pitch_angle.same_position_vs_dive_deg_per_mm.corr",
    "axes.tests.pitch_angle.same_position_vs_ax_deg_per_g.slope",
    "axes.tests.pitch_angle.windowed_vs_grade_deg_and_ax_g.grade_coef",
    "axes.tests.pitch_angle.windowed_vs_grade_deg_and_ax_g.r2",
    "axes.tests.roll_angle.same_position_vs_suspension_roll_deg_per_mm.slope",
    "axes.tests.roll_angle.same_position_vs_suspension_roll_deg_per_mm.corr",
    "axes.tests.roll_angle.same_position_vs_ay_deg_per_g.slope",
    "axes.tests.roll_angle.same_position_vs_ay_deg_per_g.corr",
    "axes.tests.roll_angle.raw_corr_with_right_minus_left_load",
    "axes.tests.suspension_roll_vs_ay_mm_per_g_same_position.slope",
    "axes.tests.dive_vs_ax_corr",
    "axes.tests.pitch_rate_corr_with_d_pitch_dt",
    "axes.tests.roll_rate_corr_with_d_roll_dt",
    "axes.tests.steering_corr_with_right_minus_left_load",
    "axes.tests.chassis_velocity_y_corr_with_right_minus_left_load",
    "axes.tests.cg_height_corr_with_speed_squared",
    "axes.tests.gravity_in_accel_longitudinal.residual_vs_g_sin_grade_1s.slope",
    "axes.tests.suspension_travel.FL.corr_with_tyre_load",
    "axes.tests.suspension_travel.FR.corr_with_tyre_load",
    "axes.tests.suspension_travel.RL.corr_with_tyre_load",
    "axes.tests.suspension_travel.RR.corr_with_tyre_load",
    "axes.tests.suspension_travel.FL.corr_with_speed_squared",
    "axes.tests.suspension_travel.RL.corr_with_speed_squared",
    "quality.eligible_fraction",
    "quality.off_track_fraction",
    "quality.any_tyre_load_zero_fraction",
)


# ---------------------------------------------------------------------------------------------------------------------
# Significance-banded votes


def session_key(stint_label: str) -> str:
    track, session, *_ = str(stint_label).split("/")
    return f"{track}/{session}"


def family_z(tested: int, alpha: float = FAMILY_ALPHA) -> float:
    """Two-sided normal quantile with the level Bonferroni-split over ``tested`` stints."""
    return NormalDist().inv_cdf(1.0 - alpha / (2.0 * max(tested, 1)))


def _usable(entry: Mapping[str, Any] | None) -> bool:
    if not entry:
        return False
    se, estimate = entry.get("bootstrap_se"), entry.get("estimate")
    blocks = entry.get("blocks_with_enough_data") or 0
    return (
        blocks >= MIN_BOOTSTRAP_BLOCKS
        and se is not None
        and estimate is not None
        and math.isfinite(float(se))
        and math.isfinite(float(estimate))
    )


def sign_band(entry: Mapping[str, Any] | None, expected_sign: int, z: float) -> str:
    """``agree``/``contrary`` when ``estimate +- z * se`` excludes zero on the expected/opposite side."""
    if not _usable(entry):
        return "undetermined"
    assert entry is not None
    low = float(entry["estimate"]) - z * float(entry["bootstrap_se"])
    high = float(entry["estimate"]) + z * float(entry["bootstrap_se"])
    if low > 0:
        return "agree" if expected_sign > 0 else "contrary"
    if high < 0:
        return "agree" if expected_sign < 0 else "contrary"
    return "undetermined"


def interval_band(entry: Mapping[str, Any] | None, bounds: tuple[float, float], z: float) -> str:
    """``agree`` when the family-wise interval lies inside ``bounds``, ``contrary`` when it lies outside."""
    if not _usable(entry):
        return "undetermined"
    assert entry is not None
    low = float(entry["estimate"]) - z * float(entry["bootstrap_se"])
    high = float(entry["estimate"]) + z * float(entry["bootstrap_se"])
    if bounds[0] < low and high < bounds[1]:
        return "agree"
    if high <= bounds[0] or low >= bounds[1]:
        return "contrary"
    return "undetermined"


def unadjusted_band(entry: Mapping[str, Any] | None, expected_sign: int) -> str:
    """Per-stint 95 % percentile-interval band, reported for transparency only."""
    if not entry or (entry.get("blocks_with_enough_data") or 0) < MIN_BOOTSTRAP_BLOCKS:
        return "undetermined"
    low, high = entry.get("ci95_percentile") or (None, None)
    if low is None or high is None:
        return "undetermined"
    if low > 0:
        return "agree" if expected_sign > 0 else "contrary"
    if high < 0:
        return "agree" if expected_sign < 0 else "contrary"
    return "undetermined"


def combine_votes(bands: Mapping[str, str], tracks: Sequence[str]) -> dict[str, Any]:
    """Stint and session counts and the decision rule: zero significant contrary stints and agreement on every track."""
    stint_counts = Counter(bands.values())
    by_session: dict[str, set[str]] = {}
    for stint, band in bands.items():
        by_session.setdefault(session_key(stint), set()).add(band)
    session_votes: dict[str, str] = {}
    for session, seen in by_session.items():
        if "agree" in seen and "contrary" in seen:
            session_votes[session] = "conflict"
        elif "agree" in seen:
            session_votes[session] = "agree"
        elif "contrary" in seen:
            session_votes[session] = "contrary"
        else:
            session_votes[session] = "undetermined"
    agree_tracks = {
        tr: sum(1 for s, v in session_votes.items() if v == "agree" and s.startswith(tr + "/")) for tr in tracks
    }
    contrary_tracks = {
        tr: sum(1 for s, v in session_votes.items() if v == "contrary" and s.startswith(tr + "/")) for tr in tracks
    }
    agree, contrary = stint_counts["agree"], stint_counts["contrary"]
    if contrary == 0 and tracks and all(agree_tracks[tr] >= MIN_AGREEING_SESSIONS_PER_TRACK for tr in tracks):
        decision = "agree"
    elif agree == 0 and tracks and all(contrary_tracks[tr] >= MIN_AGREEING_SESSIONS_PER_TRACK for tr in tracks):
        decision = "contrary"
    elif agree > 0 and contrary > 0:
        decision = "conflict"
    else:
        decision = "undetermined"
    return {
        "stints": {key: stint_counts[key] for key in ("agree", "contrary", "undetermined")},
        "contrary_stints": sorted(s for s, b in bands.items() if b == "contrary"),
        "sessions": {
            key: sum(1 for v in session_votes.values() if v == key)
            for key in ("agree", "contrary", "conflict", "undetermined")
        },
        "agreeing_sessions_per_track": agree_tracks,
        "decision": decision,
    }


def conventions(records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Banded sign decisions across stints and sessions; also returns the per-stint family-wise bands."""
    ok = [r for r in records if r.get("status") == "ok" and dig(r, "axes.status") == "ok"]
    tracks = [tr for tr in TRACKS if any(str(r["stint"]).startswith(tr + "/") for r in ok)]
    if not tracks:
        tracks = sorted({str(r["stint"]).split("/")[0] for r in ok})
    per_stint: dict[str, dict[str, str]] = {str(r["stint"]): {} for r in ok}
    decisions: dict[str, Any] = {"vertical_axis": dict(Counter(dig(r, "axes.vertical_axis.detected") for r in ok))}

    def evaluate(decision: str, test: str, band_of: Any, expected: str) -> None:
        entries = {str(r["stint"]): dig(r, f"axes.sign_tests.{test}") for r in ok}
        tested = sum(1 for e in entries.values() if _usable(e))
        z = family_z(tested)
        bands = {stint: band_of(entry, z) for stint, entry in entries.items()}
        for stint, band in bands.items():
            per_stint[stint][decision] = band
        estimates = [e.get("estimate") for e in entries.values() if e]
        decisions[decision] = {
            "test": test,
            "expected": expected,
            "stints_evaluated": sum(1 for e in estimates if e is not None),
            "stints_with_enough_blocks": tested,
            "family_z": z,
            "estimate": summarize(estimates),
            **combine_votes(bands, tracks),
        }

    for decision, (test, expected_sign) in SIGN_DECISIONS.items():
        evaluate(
            decision,
            test,
            lambda entry, z, s=expected_sign: sign_band(entry, s, z),
            "estimate > 0" if expected_sign > 0 else "estimate < 0",
        )
        entries = {str(r["stint"]): dig(r, f"axes.sign_tests.{test}") for r in ok}
        decisions[decision]["unadjusted_95pct_stints"] = dict(
            Counter(unadjusted_band(e, expected_sign) for e in entries.values())
        )
    for decision, (test, bounds) in INTERVAL_DECISIONS.items():
        evaluate(
            decision,
            test,
            lambda entry, z, b=bounds: interval_band(entry, b, z),
            f"{bounds[0]} < estimate < {bounds[1]}",
        )
    decisions["derived"] = derived_decisions(decisions)
    return decisions, per_stint


def _flip(decision: str) -> str:
    return {"agree": "contrary", "contrary": "agree"}.get(decision, decision)


def derived_decisions(decisions: Mapping[str, Any]) -> dict[str, Any]:
    """Frame-level conclusions derived from the global up decision (never from a stint's own up vote)."""
    up = decisions["vertical_points_up_from_load"]["decision"]
    heading = decisions["heading_counterclockwise_in_left_turns"]["decision"]
    grade = decisions["pitch_grade_coefficient_positive"]["decision"]
    if up == "agree":
        right_handed = heading
        pitch_from_grade = grade
    elif up == "contrary":
        right_handed = _flip(heading)
        pitch_from_grade = _flip(grade)
    else:
        right_handed = pitch_from_grade = "undetermined"
    return {
        "world_frame_z_up": up,
        "world_frame_right_handed": right_handed,
        "pitch_positive_nose_up_from_grade": pitch_from_grade,
        "rule": "Car Coord Z up decides whether a counterclockwise XY heading means right-handed and whether a "
        "positive grade coefficient means nose-up positive pitch; a contrary global up decision flips both.",
    }


def iso_mapping(decisions: Mapping[str, Any]) -> dict[str, str]:
    """ISO 8855 (x forward, y left, z up; theta > 0 nose-down; phi > 0 lifts the left side) expressions per channel."""

    def decided(key: str) -> str:
        if key in decisions.get("derived", {}):
            return str(decisions["derived"][key])
        return str(decisions[key]["decision"])

    def symbol(key: str, *, invert: bool = False) -> str | None:
        state = decided(key)
        if state not in ("agree", "contrary"):
            return None
        positive = (state == "agree") != invert
        return "+" if positive else "-"

    def expression(sign: str | None, body: str) -> str:
        return f"{sign}{body}" if sign else f"undetermined (no significant consensus): {body}"

    pitch = symbol("pitch_positive_nose_up_from_grade", invert=True)
    roll = symbol("roll_positive_left_side_up_vs_suspension")
    yaw = symbol("yaw_rate_positive_clockwise_from_above", invert=True)

    def rate_sign(angle: str | None, key: str) -> str | None:
        same = symbol(key)
        if angle is None or same is None:
            return None
        return angle if same == "+" else ("-" if angle == "+" else "+")

    frame_ok = decided("world_frame_z_up") == "agree" and decided("world_frame_right_handed") == "agree"
    travel_signs = {symbol(f"suspension_travel_{c.lower()}_positive_compression") for c in CORNERS}
    travel_sign = travel_signs.pop() if len(travel_signs) == 1 else None
    return {
        "world_position": "Car Coord X, Y, Z are a right-handed frame with Z up; no mirror needed"
        if frame_ok
        else "undetermined (world frame decision not significant)",
        "a_x [m/s^2]": expression(symbol("accel_longitudinal_positive_forward"), "g0 * CG Accel Longitudinal [G]"),
        "a_y [m/s^2]": expression(symbol("accel_lateral_positive_left"), "g0 * CG Accel Lateral [G]"),
        "a_z [m/s^2]": expression(
            symbol("accel_vertical_positive_up"), "g0 * CG Accel Vertical [G] (mean near 0 g: no gravity)"
        ),
        "r [rad/s]": expression(yaw, "(pi/180) * Chassis Yaw Rate [deg/s]"),
        "theta [rad]": expression(
            pitch, "(pi/180) * Chassis Pitch Angle [deg] (world-referenced: includes road grade)"
        ),
        "q [rad/s]": expression(
            rate_sign(pitch, "pitch_rate_same_sign_as_pitch"), "(pi/180) * Chassis Pitch Rate [deg/s]"
        ),
        "phi [rad]": expression(
            roll, "(pi/180) * Chassis Roll Angle [deg] (world-referenced: includes bank and crossfall)"
        ),
        "p [rad/s]": expression(rate_sign(roll, "roll_rate_same_sign_as_roll"), "(pi/180) * Chassis Roll Rate [deg/s]"),
        "steering [rad]": expression(
            symbol("steering_positive_right_turn", invert=True),
            "(pi/180) * Steering Angle [deg] (ISO: positive for a left turn)",
        ),
        "v_x [m/s]": "+Chassis Velocity X [m/s] (equals Ground Speed / 3.6 when moving)",
        "suspension_travel [m]": expression(travel_sign, "1e-3 * Suspension Travel [mm] (positive = compression)"),
        "cg_height [m]": "+1e-3 * CG Height [mm]",
        "tyre_load [N]": "+Tire Load [N]",
    }


# ---------------------------------------------------------------------------------------------------------------------
# Downloads and hosts (decision D1)


def _allowed_request(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(entry.matches(host, parts.path) for entry in ALLOWLIST)


def _hop_allowed(host: str, chain: Sequence[str]) -> bool:
    """Host-level hop check (hop paths were not recorded before decision D1)."""
    if host in ALLOWED_HOSTS:
        return True
    return host in REDIRECT_ONLY_HOSTS and bool(chain) and chain[0] == REDIRECT_CHAIN_START_HOST


def audit_downloads(listing: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
    raw = data_root / "raw" / "acgym"
    files: list[dict[str, Any]] = []
    request_hosts: Counter[str] = Counter()
    chains: Counter[str] = Counter()
    final_hosts: Counter[str] = Counter()
    outside: Counter[str] = Counter()
    by_type: dict[str, dict[str, int]] = {}
    with_field = consistent = redirect_only_violations = same_host_redirects = 0
    request_outside: list[str] = []
    for session in listing["f317_selection"]["sessions"]:
        if not session["is_human"]:
            continue
        for entry in session["files"]:
            if not is_downloadable(entry["path"]):
                continue
            path = local_path(raw, entry["path"])
            present = path.exists()
            verified = verify_sidecar(path) if present else False
            method = None
            if present and verified:
                record = read_sidecar(path)
                chain = host_chain_from_notes(record.notes) or ()
                request_hosts[(urllib.parse.urlsplit(record.source_url).hostname or "").lower()] += 1
                if not _allowed_request(record.source_url):
                    request_outside.append(entry["path"])
                chains[" -> ".join(chain)] += 1
                with_field += int(record.is_download)
                if not record.is_download:
                    final_hosts["final_host field missing"] += 1
                else:
                    final_hosts[record.final_host or "none (no redirect)"] += 1
                consistent += int(record.is_download and record.final_host == final_host_of(chain))
                for index, host in enumerate(chain):
                    if index == 0:
                        if host in REDIRECT_ONLY_HOSTS:
                            redirect_only_violations += 1
                        continue
                    if not _hop_allowed(host, chain):
                        outside[host] += 1
                        if host in REDIRECT_ONLY_HOSTS:
                            redirect_only_violations += 1
                    if host == chain[index - 1] == REDIRECT_CHAIN_START_HOST:
                        same_host_redirects += 1
                method_match = re.search(r"Verification: ([^.]+)\.", record.notes)
                method = method_match.group(1) if method_match else None
            kind = "laps_info.csv" if entry["path"].endswith("laps_info.csv") else Path(entry["path"]).suffix.lower()
            bucket = by_type.setdefault(kind, {"files": 0, "bytes": 0})
            if present:
                bucket["files"] += 1
                bucket["bytes"] += int(entry["size"] or 0)
            files.append(
                {
                    "repo_path": entry["path"],
                    "size_bytes": entry["size"],
                    "present": present,
                    "sidecar_verified": verified,
                    "verification": method,
                }
            )
    pickles = sorted(str(p) for p in raw.rglob("*.pkl")) + sorted(str(p) for p in raw.rglob("*.pickle"))
    present_files = [f for f in files if f["present"]]
    paths_yml = raw / "reference" / f"assetto_corsa_gym@{CODE_COMMIT[:12]}" / PATHS_YML_REPO_PATH
    reference: dict[str, Any] = {"file": str(paths_yml), "present": paths_yml.exists()}
    if paths_yml.exists() and sidecar_path(paths_yml).exists():
        ref_record = read_sidecar(paths_yml)
        reference.update(
            {
                "sidecar_verified": verify_sidecar(paths_yml),
                "request_allowed": _allowed_request(ref_record.source_url),
                "host_chain": list(host_chain_from_notes(ref_record.notes) or ()),
                "final_host": ref_record.final_host,
                "sidecar_has_final_host_field": ref_record.is_download,
                "licence": ref_record.licence,
                "parser": "yaml.safe_load only (decision D1)",
            }
        )
    return {
        "decision_ref": "orchestrator decision D1 (2026-09-16): us.aws.cdn.hf.co is a redirect-only allowlisted host; "
        "the 114 .ld files downloaded through it are accepted; file scope .ld, .ldx and laps_info.csv",
        "planned_files": len(files),
        "present_files": len(present_files),
        "present_bytes": sum(f["size_bytes"] or 0 for f in present_files),
        "present_by_type": dict(sorted(by_type.items())),
        "all_present_verified": all(f["sidecar_verified"] for f in present_files),
        "verification_methods": dict(Counter(f["verification"] for f in present_files)),
        "sidecars_with_final_host_field": with_field,
        "final_host_consistent_with_recorded_chain": consistent,
        "observed_request_hosts": dict(request_hosts),
        "observed_host_chains": dict(chains),
        "observed_final_hosts": dict(final_hosts),
        "request_urls_outside_docs_allowlist": request_outside,
        "hosts_outside_docs_allowlist": dict(outside),
        "redirect_only_host_violations": redirect_only_violations,
        "same_host_redirects_within_huggingface_co": same_host_redirects,
        "same_host_redirect_note": "These redirects stayed on huggingface.co; the redirect path was not recorded "
        "before decision D1, so conformance to the path-prefixed huggingface.co entries is checked for the request "
        "URL only. The downloader now checks every hop against host and path prefix.",
        "docs_allowlist_mirror": {
            "entries": [entry.spelling for entry in ALLOWLIST],
            "redirect_only_hosts": sorted(REDIRECT_ONLY_HOSTS),
            "redirect_chain_start_host": REDIRECT_CHAIN_START_HOST,
        },
        "reference_index_paths_yml": reference,
        "pickle_files_on_disk": pickles,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Report


def run_audit(data_root: Path, report_path: Path, sample_label: str = "BRN/20240229_HC/stint_1") -> dict[str, Any]:
    """Audit every converted F317 stint and write the G1 AC-gym report.

    The ``main_env_file_exchange_check`` section is written by the main-environment script
    ``tests/unit/boundary/acgym_exchange_check.py``; an existing section is carried over unchanged and flagged
    ``carried_over_from_previous_report`` until that script runs again.
    """
    listing_path = data_root / "raw" / "acgym" / "listing.json"
    listing: dict[str, Any] = json.loads(listing_path.read_text(encoding="utf-8"))
    manifests = sorted((data_root / "processed" / "acgym" / CAR_FOLDER).glob("*/*/*/channels.json"))
    records = [analyze_stint(m) for m in manifests]
    sample = next((r for r in records if r["stint"] == sample_label), records[0] if records else None)
    concept_table = sample.pop("_concepts") if sample else {}
    inventory = sample.pop("_channel_inventory") if sample else []
    gravity_x: list[float] = []
    gravity_y: list[float] = []
    for record in records:
        record.pop("_concepts", None)
        record.pop("_channel_inventory", None)
        windows = record.get("axes", {}).pop("_gravity_windows", None)
        if windows:
            gravity_x.extend(windows["g_sin_grade"])
            gravity_y.extend(windows["residual"])
    pooled_gravity = fit_line(np.asarray(gravity_x), np.asarray(gravity_y), intercept=True)
    ride_height = ride_height_summary(records)
    for record in records:
        (record.get("ride_height_dependence") or {}).pop("_gram", None)
    report = build_report(
        listing,
        listing_path=listing_path,
        data_root=data_root,
        records=records,
        sample=sample,
        concept_table=concept_table,
    )
    reference = max(
        (r for r in records if r.get("status") == "ok" and r.get("log_rates_hz") == [50]),
        key=lambda r: dig(r, "axes.tests.same_position_pairs") or 0,
        default=None,
    )
    report["reference_50hz_stint"] = reference
    report["channels"]["encoding_across_stints"] = encoding_summary(records)
    report["channels"]["inventory_sample_stint"] = inventory
    report["ride_height_dependence"] = ride_height
    report["axis_conventions"]["gravity_in_accel_longitudinal_pooled"] = {
        **fit_dict(pooled_gravity),
        "model": "(g0 * CG Accel Longitudinal - dv/dt) = slope * g0 * sin(grade) + intercept over 1 s windows",
        "interpretation": "slope near 0: kinematic acceleration (gravity excluded); slope near 1: specific force",
    }
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        exchange = previous.get("main_env_file_exchange_check")
        if exchange is not None:
            report["main_env_file_exchange_check"] = {**exchange, "carried_over_from_previous_report": True}
    report["source_manifest"] = source_manifest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(sanitize(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


AUDIT_PARAMETERS: dict[str, Any] = {
    "standard_gravity_m_s2": STANDARD_GRAVITY,
    "eligible_rows": f"speed > {MIN_SPEED_MPS} m/s, Num Tires Off Track == 0, In Pit == 0, not in first/last 2 s",
    "min_speed_m_s": MIN_SPEED_MPS,
    "analysis_window_s": 1.0,
    "position_smoothing_window_s": 0.5,
    "load_highpass_long_window_s": 10.0,
    "same_position_pairs": {
        "decimation_update_rows": 5,
        "max_distance_m": 0.5,
        "min_points_per_lap": 100,
        "max_laps": 8,
        "min_pairs_for_sign_test": MIN_SAME_POSITION_PAIRS,
    },
    "distance_ratio_window_m": 1000.0,
    "sign_test_uncertainty": {
        "method": "block bootstrap over laps (lap-time resets); position-matched pairs are grouped by lap pair",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": "first 16 hex digits of the stint's source SHA-256",
        "min_blocks_with_enough_data": MIN_BOOTSTRAP_BLOCKS,
        "enough_data_per_block": {
            "rows_s": MIN_BLOCK_SECONDS,
            "windows_1s": MIN_BLOCK_WINDOWS,
            "position_matched_pairs": MIN_BLOCK_PAIRS,
        },
        "family_alpha_two_sided": FAMILY_ALPHA,
        "band_rule": "agree/contrary when estimate +- z * bootstrap_se excludes zero, z = Phi^-1(1 - alpha / (2 m)) "
        "with m = stints with enough blocks for that test (Bonferroni); otherwise undetermined",
        "decision_rule": "agree when no stint is significantly contrary and at least "
        f"{MIN_AGREEING_SESSIONS_PER_TRACK} recording session per track agrees significantly; conflict when both "
        "occur; undetermined otherwise",
    },
    "ride_height_dependence": {
        "welch_window_s": RH_WINDOW_S,
        "welch_overlap": 0.5,
        "window": "hann",
        "band_edges_hz": [*RH_BAND_EDGES_HZ, "nyquist"],
        "development_tracks": list(RH_DEVELOPMENT_TRACKS),
        "validation_track": RH_VALIDATION_TRACK,
        "row_mask": "eligible rows with Tire Load FL, FR, RL and RR all > 0",
        "run_break": "update interval > 1.5 x median, or a row outside the row mask",
    },
    "decision_thresholds": {
        "g1_style_ratio_tolerance": 0.02,
        "effective_rate_min_hz": 25.0,
        "pitch_includes_grade_coefficient_range": list(GRADE_COEFFICIENT_RANGE),
    },
}

KB_FACT_NOTES = {
    "groundtruth-12": (
        "Paper: SuspensionTravel, wheel load, loaded radius and CG height recorded; 25 Hz control rate; "
        "AC physics 300 Hz; CC BY 4.0 (unchecked)."
    ),
    "groundtruth-13": "HF card licence CC BY 4.0; full clone about 120 GB (unchecked).",
}
DAMPER_NOTE = (
    "No dedicated damper-potentiometer or damper-velocity channel exists in the ACTI export. The AssettoCorsaGym "
    "plugin defines its damper potentiometers as SuspensionTravel (structures.py, reference only), so damper-position "
    "truth equals the Suspension Travel channels and damper velocity can only be differentiated from them."
)
RIDE_HEIGHT_NOTE = (
    "Ride Height FL/FR/RL/RR channels exist in the ACTI export. Under ADR-0013 as amended by decision D9 they are "
    "datum-free simulator data: BRN/RBR may develop Q1 observation operators, MNZ is validation only, and they are "
    "never absolute ride-height, clearance or stall truth. Their dependence on suspension travel and loaded radius is "
    "quantified in ride_height_dependence; when travel or tyre channels are estimator inputs only the residual after "
    "the BRN/RBR geometric map is scored, and ride-height and travel skill are correlated evidence."
)
RATE_NOTE = (
    "ACTI writes every channel at one log rate and repeats the last value until the simulator publishes the next "
    "sample (or keeps the latest sample when the source is faster). Update rows are rows where any dynamic channel "
    "changes; effective rate = log rate / median distance between update rows. 'Raw Data Sample Rate' is the channel "
    "ACTI logs about its input."
)
NATIVE_FRAME_NOTE = (
    "The native Assetto Corsa frame is Y-up (G1 wording). The ACTI .ld export is already Z-up: Car Coord Z is "
    "vertical. The AssettoCorsaGym reference code maps world_position_x = Car Coord Y and world_position_y = "
    "-Car Coord X, with world_position_x/y = native z/x, which implies native (x, y, z) = (-X, Z, Y). Native "
    "handedness is not observable in .ld files and is not needed for ingestion."
)
PRE_L0_NOTE = (
    "The processed Parquet under processed/acgym is a pre-L0 exchange format, not a StreamFrame: one table per log "
    "rate with sample_index and float time_s (seconds from the stint start), sample-and-hold rows at the log rate and "
    "raw ACTI channel names and units. The L0 importer applies configs/channel_maps/acgym_ld.yaml (units, ISO signs), "
    "keeps update rows only, writes t_ns and the __measured masks, and leaves grade and bank removal from the world-"
    "referenced pitch and roll to the track twin downstream (ChannelSpec has no derived channels)."
)


def build_report(
    listing: Mapping[str, Any],
    *,
    listing_path: Path,
    data_root: Path,
    records: list[dict[str, Any]],
    sample: Mapping[str, Any] | None,
    concept_table: Mapping[str, Any],
) -> dict[str, Any]:
    ok = [r for r in records if r.get("status") == "ok"]
    by_track: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_track.setdefault(str(record["stint"]).split("/")[0], []).append(record)
    signatures = Counter(r["schema_signature"] for r in records)
    concept_presence = {concept: sum(1 for r in records if r["concepts_present"].get(concept)) for concept in CONCEPTS}
    required = [c for c, (_, _, req) in CONCEPTS.items() if req]
    missing_required = [c for c in required if concept_presence[c] < len(records)]
    decisions, per_stint_bands = conventions(records)
    effective_rates = [dig(r, "rates.effective_update_rate_hz") for r in ok]
    g1_ratios = [dig(r, "axes.vertical_axis.g1_style_distance_ratio_1km_horizontal.median") for r in ok]
    rate_summary = summarize(effective_rates)
    ratio_summary_all = summarize(g1_ratios)
    core_missing = [c for c in missing_required if c != "damper_potentiometer"]
    vertical_ok = decisions["vertical_axis"] == {"Car Coord Z": len(ok)} and len(ok) > 0
    derived = decisions["derived"]
    frame_ok = derived["world_frame_z_up"] == "agree" and derived["world_frame_right_handed"] == "agree"
    ratio_ok = ratio_summary_all.get("n", 0) > 0 and abs(ratio_summary_all["median"] - 1.0) <= 0.02
    rate_ok = rate_summary.get("n", 0) > 0 and rate_summary["min"] >= 25.0
    body_keys = [k for k in (*SIGN_DECISIONS, *INTERVAL_DECISIONS) if k not in ("vertical_points_up_from_load",)]
    not_agreed = {k: decisions[k]["decision"] for k in body_keys if decisions[k]["decision"] != "agree"}
    if derived["pitch_positive_nose_up_from_grade"] != "agree":
        not_agreed["pitch_positive_nose_up_from_grade"] = derived["pitch_positive_nose_up_from_grade"]
    proceed = bool(records) and not core_missing and vertical_ok and frame_ok and ratio_ok and rate_ok
    downloads = audit_downloads(listing, data_root)
    sessions: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        track, session_id, _ = str(record["stint"]).split("/")
        sessions.setdefault((track, session_id), record)
    converters = Counter(
        json.dumps(
            {
                "version": dig(r, "converter.version"),
                "ldparser_commit": dig(r, "converter.ldparser.commit"),
                "ldparser_matches_pinned_sha256": dig(r, "converter.ldparser.matches_pinned_sha256"),
            },
            sort_keys=True,
        )
        for r in records
    )
    return {
        "report": REPORT_NAME,
        "schema_version": SCHEMA_VERSION,
        "milestone": "M1",
        "gate_item": "G1: AC-gym audit (.ld channel list and axis conventions)",
        "question": "Can AssettoCorsaGym serve as suspension-travel / damper / CG-height truth, and what do its "
        "datum-free Ride Height channels add? (Never absolute ride-height or stall truth.)",
        "generated_by": {"tool": "tools/ld_convert (GPL-3.0, external process)", "version": __version__},
        "audit_parameters": AUDIT_PARAMETERS,
        "scope_rules": [
            "No absolute ride-height, clearance or stall truth is claimed from AssettoCorsaGym (CLAUDE.md, ADR-0013 "
            "as amended by decision D9).",
            "Third-party .pkl files were neither downloaded nor opened (lead-engineer override 4; ADR-0009). "
            "The G1 wording about a .pkl static scan and sandboxed load is superseded by override 4.",
            "ldparser (GPL-3.0) ran only inside tools/ld_convert; adtfs never imports it "
            "(tests/unit/boundary/test_gpl_boundary.py in the main environment).",
            "Downloads: decision D1 (redirect-only host us.aws.cdn.hf.co; .ld, .ldx and laps_info.csv of F317 "
            "BRN/RBR/MNZ human stints; data/paths.yml read with yaml.safe_load only).",
        ],
        "kb_facts": KB_FACT_NOTES,
        "dataset": {
            "repo_id": listing["dataset"]["repo_id"],
            "revision": listing["dataset"]["revision"],
            "last_modified_utc": listing["dataset"]["last_modified_utc"],
            "licence_on_card": listing["dataset"]["licence_on_card"],
            "card_sample_rate_mentions": listing["dataset"]["card"]["sample_rate_mentions"],
            "listing_file": str(listing_path),
            "listing_sha256": sha256_file(listing_path),
            "entries": listing["summary"]["entries"],
            "total_file_bytes": listing["summary"]["total_file_bytes"],
            "by_extension": listing["summary"]["by_extension"],
        },
        "selection": {
            "car": CAR_FOLDER,
            "per_track": listing["f317_selection"]["per_track"],
            "human_sessions": listing["f317_selection"]["human_sessions"],
            "human_stints_ld": listing["f317_selection"]["human_stints_ld"],
            "download_plan": listing["f317_selection"]["human_download_plan"],
            "label_discrepancies": listing["f317_selection"]["label_discrepancies"],
            "session_labels_source": listing["session_labels"],
        },
        "downloads": downloads,
        "conversion": {
            "stints_converted": len(records),
            "stints_analyzed": len(ok),
            "per_track_stints": {k: len(v) for k, v in by_track.items()},
            "recording_sessions": len(sessions),
            "stints_per_session_max": max(Counter(session_key(r["stint"]) for r in records).values(), default=0),
            "schema_signatures": dict(signatures),
            "schema_identical_across_stints": len(signatures) == 1,
            "channel_counts": dict(Counter(r["channel_count"] for r in records)),
            "unexported_channels": sorted({c for r in records for c in r["unexported_channels"]}),
            "converter_versions": dict(converters),
            "parquet_bytes": sum(
                p.stat().st_size for p in (data_root / "processed" / "acgym" / CAR_FOLDER).rglob("*.parquet")
            ),
            "exchange_format_note": PRE_L0_NOTE,
        },
        "channels": {
            "sample_stint": sample["stint"] if sample else None,
            "concepts": concept_table,
            "stints_with_concept": concept_presence,
            "required_concepts": required,
            "missing_required_concepts": missing_required,
            "damper_note": DAMPER_NOTE,
            "ride_height_note": RIDE_HEIGHT_NOTE,
        },
        "rates": {
            "log_rates_hz": sorted({rate for r in records for rate in (dig(r, "rates.log_rates_hz") or [])}),
            "stints_per_log_rate_hz": dict(Counter(str(r["log_rates_hz"]) for r in records)),
            "log_rate_by_stint_hz": {r["stint"]: r["log_rates_hz"] for r in records},
            "effective_update_rate_hz": rate_summary,
            "update_rows_fraction_of_log_rows": summarize(dig(r, "rates.update_rows_fraction_of_log_rows") for r in ok),
            "intervals_longer_than_one_log_sample_fraction": summarize(
                dig(r, "rates.intervals_longer_than_one_log_sample_fraction") for r in ok
            ),
            "raw_data_sample_rate_channel_median_hz": summarize(
                dig(r, "rates.raw_data_sample_rate_channel_hz.median") for r in ok
            ),
            "note": RATE_NOTE,
        },
        "axis_conventions": {
            "decisions": decisions,
            "iso8855_mapping": iso_mapping(decisions) if ok else {},
            "aggregate_statistics": {path: summarize(dig(r, path) for r in ok) for path in AGGREGATE_PATHS},
            "native_ac_frame_note": NATIVE_FRAME_NOTE,
        },
        "laps": {
            track: {
                "stints": len(recs),
                "sessions": sum(1 for key in sessions if key[0] == track),
                "laps_info_rows_per_session_sum": sum(
                    rec["laps_info_rows"] or 0 for key, rec in sessions.items() if key[0] == track
                ),
                "lap_time_resets_sum": sum(dig(r, "quality.laps_by_clock_resets") or 0 for r in recs),
                "duration_s": sum(dig(r, "quality.duration_s") or 0.0 for r in recs),
                "note": "laps_info.csv is a session-level file (it does not map one-to-one to stints); lap-time resets "
                "count lap boundaries in each stint, including out-laps.",
            }
            for track, recs in sorted(by_track.items())
        },
        "sample_stint": sample,
        "stints": [compact_record(r, per_stint_bands) for r in records],
        "recommendation": {
            "decision": "proceed" if proceed else "fallback_adr",
            "criteria": {
                "core_required_concepts_present_in_all_stints": not core_missing,
                "vertical_axis_car_coord_z_in_all_stints": vertical_ok,
                "world_frame_z_up_and_right_handed_significant_without_contrary_stints": frame_ok,
                "g1_style_distance_ratio_median_within_1_00_pm_0_02": ratio_ok,
                "effective_update_rate_at_least_25_hz_in_all_stints": rate_ok,
            },
            "missing_required_concepts": missing_required,
            "sign_decisions_not_agreed": not_agreed,
            "note": "Body-channel sign decisions that are not 'agree' leave the corresponding ISO mapping entry "
            "undetermined; they do not change the proceed decision, which rests on the world frame, units, rates "
            "and channel presence.",
        },
    }
