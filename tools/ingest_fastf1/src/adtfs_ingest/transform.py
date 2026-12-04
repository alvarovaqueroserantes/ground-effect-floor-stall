"""Pure transforms from FastF1 native per-driver frames (plus raw stream codes) to the AD-TFS Parquet contract.

Inputs are ``Session.car_data[drv]``, ``Session.pos_data[drv]`` and ``Session.laps``; merged or resampled telemetry
(``get_telemetry``, ``merge_channels``, ``resample_channels``) is never used (telemetry-05, telemetry-11).

Row policy for both streams:

* rows that FastF1 fabricated for drivers missing from a feed entry (``Source`` is not ``'car'``/``'pos'``; FastF1
  zero-fills them) are dropped and counted;
* rows are sorted by ``Date`` with a stable sort and duplicate timestamps are dropped keeping the first occurrence
  (telemetry-04: the raw ``Time`` has duplicates; ``Date`` is used as the only time axis);
* invalid channel values become NaN (or null for integer columns) and their ``*_measured`` mask is ``False``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

from adtfs_ingest import schema
from adtfs_ingest.raw_streams import RawCarSamples, RawPosSamples, first_occurrence_index

GAP_FLAG_NS = 1_000_000_000
"""Sampling intervals longer than 1 s are flagged as gaps."""

I64 = npt.NDArray[np.int64]
F64 = npt.NDArray[np.float64]
BOOL = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class _Dedup:
    order: I64
    keep: BOOL
    group_first: I64
    n_non_monotonic: int

    @property
    def selected(self) -> I64:
        return np.asarray(self.order[self.keep], dtype=np.int64)

    @property
    def n_duplicates(self) -> int:
        return int(np.count_nonzero(~self.keep))


def _dedup(t_ns: I64) -> _Dedup:
    n_non_monotonic = int(np.count_nonzero(np.diff(t_ns) < 0)) if t_ns.size > 1 else 0
    order = np.asarray(np.argsort(t_ns, kind="stable"), dtype=np.int64)
    t_sorted = t_ns[order]
    keep = np.ones(t_sorted.size, dtype=bool)
    if t_sorted.size > 1:
        keep[1:] = t_sorted[1:] != t_sorted[:-1]
    positions = np.arange(t_sorted.size, dtype=np.int64)
    group_first = np.asarray(np.maximum.accumulate(np.where(keep, positions, 0)), dtype=np.int64)
    return _Dedup(order=order, keep=keep, group_first=group_first, n_non_monotonic=n_non_monotonic)


def _count_conflicts(dedup: _Dedup, columns: list[npt.NDArray[Any]]) -> int:
    """Number of dropped duplicate rows whose values differ from the kept first occurrence (NaN equals NaN)."""
    if dedup.n_duplicates == 0:
        return 0
    conflict = np.zeros(dedup.keep.size, dtype=bool)
    for column in columns:
        values = column[dedup.order]
        first = values[dedup.group_first]
        if np.issubdtype(values.dtype, np.floating):
            differs = ~((values == first) | (np.isnan(values) & np.isnan(first)))
        else:
            differs = values != first
        conflict |= differs
    return int(np.count_nonzero(conflict & ~dedup.keep))


def _interval_stats(t_ns: I64) -> dict[str, Any]:
    if t_ns.size < 2:
        return {"dt_median_ms": None, "dt_mean_ms": None, "dt_p05_ms": None, "dt_p95_ms": None, "n_gaps_gt_1s": 0}
    dt_ms = np.diff(t_ns).astype(np.float64) / 1e6
    return {
        "dt_median_ms": float(np.median(dt_ms)),
        "dt_mean_ms": float(np.mean(dt_ms)),
        "dt_p05_ms": float(np.percentile(dt_ms, 5)),
        "dt_p95_ms": float(np.percentile(dt_ms, 95)),
        "n_gaps_gt_1s": int(np.count_nonzero(np.diff(t_ns) > GAP_FLAG_NS)),
    }


def _value_counts(values: npt.NDArray[Any], limit: int = 20) -> dict[str, int]:
    counts = Counter(values.tolist())
    return {str(k): int(v) for k, v in counts.most_common(limit)}


def _session_time_ns(frame: pd.DataFrame) -> tuple[I64, BOOL]:
    raw = frame["SessionTime"].to_numpy(dtype="timedelta64[ns]")
    missing = np.isnat(raw)
    return np.where(missing, 0, raw.astype(np.int64)).astype(np.int64), missing


def _measured_rows(frame: pd.DataFrame, source_label: str) -> tuple[BOOL, int, int]:
    source = frame["Source"].astype(str).to_numpy()
    date = frame["Date"].to_numpy(dtype="datetime64[ns]")
    is_source = source == source_label
    measured = is_source & ~np.isnat(date)
    return measured, int(np.count_nonzero(~is_source)), int(np.count_nonzero(is_source & np.isnat(date)))


def _match_raw(raw_t_ms_ns: I64, t_out: I64) -> tuple[BOOL, I64, I64]:
    """Match output timestamps to the first raw sample with the same millisecond timestamp.

    Returns ``(matched, raw_index, raw_unique_t)`` where ``raw_index`` is only meaningful where ``matched``.
    """
    raw_unique_t, raw_first_idx = first_occurrence_index(raw_t_ms_ns)
    if raw_unique_t.size == 0:
        return np.zeros(t_out.size, dtype=bool), np.zeros(t_out.size, dtype=np.int64), raw_unique_t
    pos = np.minimum(np.searchsorted(raw_unique_t, t_out), raw_unique_t.size - 1)
    matched = raw_unique_t[pos] == t_out
    return matched, np.asarray(raw_first_idx[pos], dtype=np.int64), raw_unique_t


def build_car_table(frame: pd.DataFrame, raw: RawCarSamples | None) -> tuple[pa.Table, dict[str, Any]]:
    """Convert ``Session.car_data[drv]`` (plus the raw brake code) to the ``adtfs.fastf1.car.v1`` table."""
    measured, n_fill, n_nat = _measured_rows(frame, "car")
    sub = frame.loc[measured]
    t_ns = sub["Date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    session_time_ns, session_time_missing = _session_time_ns(sub)
    speed_kph = sub["Speed"].to_numpy(dtype=np.float64)
    rpm = sub["RPM"].to_numpy(dtype=np.float64)
    gear = sub["nGear"].to_numpy(dtype=np.int64)
    throttle = sub["Throttle"].to_numpy(dtype=np.float64)
    drs = sub["DRS"].to_numpy(dtype=np.int64)
    brake_bool = sub["Brake"].to_numpy(dtype=bool)

    dedup = _dedup(t_ns)
    n_conflicts = _count_conflicts(dedup, [speed_kph, rpm, gear, throttle, drs, brake_bool])
    sel = dedup.selected
    t_out = t_ns[sel]
    session_time_ns, session_time_missing = session_time_ns[sel], session_time_missing[sel]
    speed_kph, rpm, gear, throttle, drs, brake_bool = (
        speed_kph[sel],
        rpm[sel],
        gear[sel],
        throttle[sel],
        drs[sel],
        brake_bool[sel],
    )

    if raw is not None and len(raw) > 0:
        matched, raw_idx, raw_unique_t = _match_raw(raw.t_ms_ns, t_out)
        brake_raw = np.where(matched, raw.brake[raw_idx], 0).astype(np.int64)
        mismatch = matched & (
            (raw.speed_kph[raw_idx].astype(np.float64) != speed_kph)
            | (raw.rpm[raw_idx].astype(np.float64) != rpm)
            | (raw.gear[raw_idx] != gear)
            | (raw.throttle[raw_idx].astype(np.float64) != throttle)
            | (raw.drs[raw_idx] != drs)
            | ((raw.brake[raw_idx] > 0) != brake_bool)
        )
        n_raw_mismatch = int(np.count_nonzero(mismatch))
        n_raw_samples = len(raw)
        n_raw_unique = int(raw_unique_t.size)
        n_raw_missing = int(raw_unique_t.size - np.count_nonzero(np.isin(raw_unique_t, t_out)))
    else:
        matched = np.zeros(t_out.size, dtype=bool)
        brake_raw = np.zeros(t_out.size, dtype=np.int64)
        n_raw_mismatch = 0
        n_raw_samples = 0
        n_raw_unique = 0
        n_raw_missing = 0

    speed_ok = np.isfinite(speed_kph) & (speed_kph >= 0.0)
    rpm_ok = np.isfinite(rpm) & (rpm >= 0.0)
    gear_ok = (gear >= schema.GEAR_MIN) & (gear <= schema.GEAR_MAX)
    throttle_ok = np.isfinite(throttle) & (throttle >= 0.0) & (throttle <= schema.THROTTLE_MAX_PCT)
    brake_ok = matched & ((brake_raw == schema.BRAKE_OFF_RAW) | (brake_raw == schema.BRAKE_ON_RAW))
    drs_ok = drs >= 0

    table = pa.table(
        {
            "t_ns": pa.array(t_out, type=pa.int64()),
            "session_time_ns": pa.array(session_time_ns, type=pa.int64(), mask=session_time_missing),
            "speed_mps": pa.array(np.where(speed_ok, speed_kph * schema.KPH_TO_MPS, np.nan), type=pa.float64()),
            "rpm": pa.array(np.where(rpm_ok, rpm, np.nan), type=pa.float64()),
            "n_gear": pa.array(gear.astype(np.int16), type=pa.int16(), mask=~gear_ok),
            "throttle_pct": pa.array(np.where(throttle_ok, throttle, np.nan), type=pa.float64()),
            "brake": pa.array(
                np.where(brake_ok, (brake_raw == schema.BRAKE_ON_RAW).astype(np.float64), np.nan), type=pa.float64()
            ),
            "brake_raw": pa.array(brake_raw.astype(np.int16), type=pa.int16(), mask=~matched),
            "drs": pa.array(drs.astype(np.int16), type=pa.int16(), mask=~drs_ok),
            "speed_measured": pa.array(speed_ok, type=pa.bool_()),
            "rpm_measured": pa.array(rpm_ok, type=pa.bool_()),
            "gear_measured": pa.array(gear_ok, type=pa.bool_()),
            "throttle_measured": pa.array(throttle_ok, type=pa.bool_()),
            "brake_measured": pa.array(brake_ok, type=pa.bool_()),
            "drs_measured": pa.array(drs_ok, type=pa.bool_()),
        }
    )
    stats: dict[str, Any] = {
        "n_rows_fastf1": len(frame),
        "n_fastf1_fill_rows_dropped": n_fill,
        "n_nat_dates_dropped": n_nat,
        "n_non_monotonic_steps": dedup.n_non_monotonic,
        "n_duplicate_timestamps_dropped": dedup.n_duplicates,
        "n_duplicate_value_conflicts": n_conflicts,
        "n_rows_written": int(t_out.size),
        "n_speed_invalid": int(np.count_nonzero(~speed_ok)),
        "n_rpm_invalid": int(np.count_nonzero(~rpm_ok)),
        "n_gear_invalid": int(np.count_nonzero(~gear_ok)),
        "n_throttle_invalid": int(np.count_nonzero(~throttle_ok)),
        "throttle_invalid_value_counts": _value_counts(throttle[~throttle_ok]),
        "n_brake_invalid": int(np.count_nonzero(~brake_ok)),
        "brake_raw_value_counts": _value_counts(brake_raw[matched]),
        "n_brake_raw_unmatched": int(np.count_nonzero(~matched)),
        "n_drs_invalid": int(np.count_nonzero(~drs_ok)),
        "drs_value_counts": _value_counts(drs),
        "n_raw_samples": n_raw_samples,
        "n_raw_unique_timestamps": n_raw_unique,
        "n_raw_timestamps_missing_in_fastf1": n_raw_missing,
        "n_raw_value_mismatches": n_raw_mismatch,
        "t_first_ns": int(t_out[0]) if t_out.size else None,
        "t_last_ns": int(t_out[-1]) if t_out.size else None,
        **_interval_stats(t_out),
    }
    return table, stats


def build_pos_table(frame: pd.DataFrame, raw: RawPosSamples | None) -> tuple[pa.Table, dict[str, Any]]:
    """Convert ``Session.pos_data[drv]`` to the ``adtfs.fastf1.pos.v1`` table (metres, 1/10 m source units)."""
    measured, n_fill, n_nat = _measured_rows(frame, "pos")
    sub = frame.loc[measured]
    t_ns = sub["Date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    session_time_ns, session_time_missing = _session_time_ns(sub)
    x = sub["X"].to_numpy(dtype=np.float64)
    y = sub["Y"].to_numpy(dtype=np.float64)
    z = sub["Z"].to_numpy(dtype=np.float64)
    status_raw = sub["Status"].to_numpy(dtype=object)

    dedup = _dedup(t_ns)
    n_conflicts = _count_conflicts(dedup, [x, y, z, status_raw.astype(str)])
    sel = dedup.selected
    t_out = t_ns[sel]
    session_time_ns, session_time_missing = session_time_ns[sel], session_time_missing[sel]
    x, y, z, status_raw = x[sel], y[sel], z[sel], status_raw[sel]
    status: list[str | None] = [None if (s is None or str(s) in ("", "nan", "None")) else str(s) for s in status_raw]

    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    all_zero = finite & (x == 0.0) & (y == 0.0) & (z == 0.0)
    xyz_ok = finite & ~all_zero

    if raw is not None and len(raw) > 0:
        matched, raw_idx, raw_unique_t = _match_raw(raw.t_ms_ns, t_out)
        mismatch = matched & (
            (raw.x[raw_idx].astype(np.float64) != x)
            | (raw.y[raw_idx].astype(np.float64) != y)
            | (raw.z[raw_idx].astype(np.float64) != z)
        )
        n_raw_mismatch = int(np.count_nonzero(mismatch))
        n_raw_unmatched = int(np.count_nonzero(~matched))
        n_raw_samples = len(raw)
        n_raw_unique = int(raw_unique_t.size)
        n_raw_missing = int(raw_unique_t.size - np.count_nonzero(np.isin(raw_unique_t, t_out)))
    else:
        n_raw_mismatch = n_raw_unmatched = n_raw_samples = n_raw_unique = n_raw_missing = 0

    table = pa.table(
        {
            "t_ns": pa.array(t_out, type=pa.int64()),
            "session_time_ns": pa.array(session_time_ns, type=pa.int64(), mask=session_time_missing),
            "x_m": pa.array(np.where(xyz_ok, x * schema.POSITION_UNIT_M, np.nan), type=pa.float64()),
            "y_m": pa.array(np.where(xyz_ok, y * schema.POSITION_UNIT_M, np.nan), type=pa.float64()),
            "z_m": pa.array(np.where(xyz_ok, z * schema.POSITION_UNIT_M, np.nan), type=pa.float64()),
            "status": pa.array(status, type=pa.string()),
            "xyz_measured": pa.array(xyz_ok, type=pa.bool_()),
        }
    )
    stats: dict[str, Any] = {
        "n_rows_fastf1": len(frame),
        "n_fastf1_fill_rows_dropped": n_fill,
        "n_nat_dates_dropped": n_nat,
        "n_non_monotonic_steps": dedup.n_non_monotonic,
        "n_duplicate_timestamps_dropped": dedup.n_duplicates,
        "n_duplicate_value_conflicts": n_conflicts,
        "n_rows_written": int(t_out.size),
        "n_xyz_all_zero": int(np.count_nonzero(all_zero)),
        "n_xyz_non_finite": int(np.count_nonzero(~finite)),
        "status_counts": _value_counts(np.asarray([str(s) for s in status], dtype=object)),
        "n_raw_samples": n_raw_samples,
        "n_raw_unique_timestamps": n_raw_unique,
        "n_raw_timestamps_missing_in_fastf1": n_raw_missing,
        "n_rows_unmatched_in_raw": n_raw_unmatched,
        "n_raw_value_mismatches": n_raw_mismatch,
        "t_first_ns": int(t_out[0]) if t_out.size else None,
        "t_last_ns": int(t_out[-1]) if t_out.size else None,
        **_interval_stats(t_out),
    }
    return table, stats


def _all_null(series: pd.Series) -> pa.Array:
    return pa.nulls(len(series), type=pa.int64())


def _timedelta_ns(series: pd.Series) -> pa.Array:
    if bool(series.isna().all()):
        return _all_null(series)
    values = pd.to_timedelta(series).to_numpy(dtype="timedelta64[ns]")
    missing = np.isnat(values)
    return pa.array(np.where(missing, 0, values.astype(np.int64)), type=pa.int64(), mask=missing)


def _datetime_ns(series: pd.Series) -> pa.Array:
    if bool(series.isna().all()):
        return _all_null(series)
    values = pd.to_datetime(series).to_numpy(dtype="datetime64[ns]")
    missing = np.isnat(values)
    return pa.array(np.where(missing, 0, values.astype(np.int64)), type=pa.int64(), mask=missing)


def _optional_str(series: pd.Series) -> pa.Array:
    out: list[str | None] = []
    for value in series.tolist():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            out.append(None)
            continue
        text = str(value)
        out.append(None if text in ("", "nan", "None", "NaT") else text)
    return pa.array(out, type=pa.string())


def _optional_bool(series: pd.Series) -> pa.Array:
    out: list[bool | None] = []
    for value in series.tolist():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            out.append(None)
        else:
            out.append(bool(value))
    return pa.array(out, type=pa.bool_())


def _optional_int16(series: pd.Series) -> pa.Array:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    missing = ~np.isfinite(values)
    return pa.array(np.where(missing, 0, values).astype(np.int16), type=pa.int16(), mask=missing)


def _float(series: pd.Series) -> pa.Array:
    return pa.array(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64), type=pa.float64())


def build_laps_table(laps: pd.DataFrame) -> tuple[pa.Table, dict[str, Any]]:
    """Convert ``Session.laps`` to the ``adtfs.fastf1.laps.v1`` table (durations as int64 ns, nullable)."""
    columns: dict[str, pa.Array] = {
        "driver_number": _optional_str(laps["DriverNumber"]),
        "driver": _optional_str(laps["Driver"]),
        "team": _optional_str(laps["Team"]),
        "lap_number": _optional_int16(laps["LapNumber"]),
        "stint": _optional_int16(laps["Stint"]),
        "lap_start_date_ns": _datetime_ns(laps["LapStartDate"]),
        "lap_start_session_time_ns": _timedelta_ns(laps["LapStartTime"]),
        "lap_end_session_time_ns": _timedelta_ns(laps["Time"]),
        "lap_time_ns": _timedelta_ns(laps["LapTime"]),
        "sector1_time_ns": _timedelta_ns(laps["Sector1Time"]),
        "sector2_time_ns": _timedelta_ns(laps["Sector2Time"]),
        "sector3_time_ns": _timedelta_ns(laps["Sector3Time"]),
        "sector1_session_time_ns": _timedelta_ns(laps["Sector1SessionTime"]),
        "sector2_session_time_ns": _timedelta_ns(laps["Sector2SessionTime"]),
        "sector3_session_time_ns": _timedelta_ns(laps["Sector3SessionTime"]),
        "pit_in_session_time_ns": _timedelta_ns(laps["PitInTime"]),
        "pit_out_session_time_ns": _timedelta_ns(laps["PitOutTime"]),
        "track_status": _optional_str(laps["TrackStatus"]),
        "is_accurate": _optional_bool(laps["IsAccurate"]),
        "deleted": _optional_bool(laps["Deleted"]),
        "deleted_reason": _optional_str(laps["DeletedReason"]),
        "fastf1_generated": _optional_bool(laps["FastF1Generated"]),
        "compound": _optional_str(laps["Compound"]),
        "tyre_life_laps": _float(laps["TyreLife"]),
        "fresh_tyre": _optional_bool(laps["FreshTyre"]),
        "is_personal_best": _optional_bool(laps["IsPersonalBest"]),
        "position": _float(laps["Position"]),
        "speed_i1_kph": _float(laps["SpeedI1"]),
        "speed_i2_kph": _float(laps["SpeedI2"]),
        "speed_fl_kph": _float(laps["SpeedFL"]),
        "speed_st_kph": _float(laps["SpeedST"]),
    }
    table = pa.table(columns)
    stats: dict[str, Any] = {
        "n_laps": table.num_rows,
        "n_is_accurate": int(np.count_nonzero(laps["IsAccurate"].fillna(False).to_numpy(dtype=bool))),
        "n_deleted_true": int(sum(1 for v in columns["deleted"].to_pylist() if v is True)),
        "n_deleted_null": int(columns["deleted"].null_count),
        "n_lap_time_null": int(columns["lap_time_ns"].null_count),
        "n_lap_start_date_null": int(columns["lap_start_date_ns"].null_count),
        "track_status_counts": _value_counts(
            np.asarray([str(v) for v in columns["track_status"].to_pylist()], dtype=object)
        ),
    }
    return table, stats
