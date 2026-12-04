"""Transforms from FastF1-shaped frames to the Parquet contract, plus pinned FastF1 3.8.3 parser behaviour."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from adtfs_ingest import schema
from adtfs_ingest.raw_streams import RawCarSamples, RawPosSamples, decode_car_records
from adtfs_ingest.transform import build_car_table, build_laps_table, build_pos_table
from fastf1 import _api as ff1_api
from fastf1.core import Telemetry
from fastf1.req import Cache
from ff1_records import car_entry, channels, encode_record

T0 = pd.Timestamp("2024-06-22T13:48:04.439")
MS = pd.Timedelta(milliseconds=1)


def _car_frame(rows: list[tuple[int, float, float, int, float, bool, int, str]]) -> pd.DataFrame:
    """rows: (offset_ms, rpm, speed_kph, gear, throttle, brake, drs, source)."""
    dates = [T0 + r[0] * MS for r in rows]
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "RPM": [r[1] for r in rows],
            "Speed": [r[2] for r in rows],
            "nGear": np.array([r[3] for r in rows], dtype=np.int64),
            "Throttle": [r[4] for r in rows],
            "Brake": [r[5] for r in rows],
            "DRS": np.array([r[6] for r in rows], dtype=np.int64),
            "Source": [r[7] for r in rows],
            "SessionTime": [d - T0 for d in dates],
        }
    )


def _raw_car(
    offsets_ms: list[int], speed: list[int], rpm: list[int], throttle: list[int], brake: list[int]
) -> RawCarSamples:
    t = np.array([T0.value + o * 1_000_000 for o in offsets_ms], dtype=np.int64)
    n = t.size
    return RawCarSamples(
        t_utc_ns=t,
        t_ms_ns=t,
        rpm=np.array(rpm, dtype=np.int64),
        speed_kph=np.array(speed, dtype=np.int64),
        gear=np.full(n, 7, dtype=np.int64),
        throttle=np.array(throttle, dtype=np.int64),
        brake=np.array(brake, dtype=np.int64),
        drs=np.full(n, 8, dtype=np.int64),
    )


def test_car_table_masks_duplicates_fill_rows_and_invalid_codes() -> None:
    frame = _car_frame(
        [
            (0, 11000.0, 290.0, 7, 100.0, False, 8, "car"),
            (240, 11100.0, 292.0, 7, 100.0, True, 8, "car"),
            (240, 11100.0, 999.0, 7, 100.0, True, 8, "car"),  # duplicate timestamp with a conflicting value
            (480, 0.0, 0.0, 0, 0.0, False, 0, "nan"),  # FastF1 zero-fill row
            (720, 0.0, 0.0, 7, 104.0, True, 8, "car"),  # throttle/brake error code 104
        ]
    )
    raw = _raw_car(
        [0, 240, 720], speed=[290, 292, 0], rpm=[11000, 11100, 0], throttle=[100, 100, 104], brake=[0, 100, 104]
    )
    table, stats = build_car_table(frame, raw)
    assert tuple(table.column_names) == schema.CAR_COLUMNS
    assert table.num_rows == 3
    assert stats["n_fastf1_fill_rows_dropped"] == 1
    assert stats["n_duplicate_timestamps_dropped"] == 1
    assert stats["n_duplicate_value_conflicts"] == 1
    assert stats["n_throttle_invalid"] == 1
    assert stats["throttle_invalid_value_counts"] == {"104.0": 1}
    assert stats["n_brake_invalid"] == 1
    assert stats["brake_raw_value_counts"] == {"0": 1, "100": 1, "104": 1}
    assert stats["n_raw_value_mismatches"] == 0
    assert stats["n_brake_raw_unmatched"] == 0
    speed = table.column("speed_mps").to_numpy()
    assert speed[:2] == pytest.approx([290 / 3.6, 292 / 3.6])
    assert table.column("brake").to_pylist()[:2] == [0.0, 1.0]
    assert np.isnan(table.column("brake").to_numpy()[2])
    assert table.column("brake_measured").to_pylist() == [True, True, False]
    assert table.column("brake_raw").to_pylist() == [0, 100, 104]
    assert np.isnan(table.column("throttle_pct").to_numpy()[2])
    assert table.column("throttle_measured").to_pylist() == [True, True, False]
    assert table.column("t_ns").to_pylist() == [T0.value, T0.value + 240_000_000, T0.value + 720_000_000]
    assert table.column("session_time_ns").to_pylist() == [0, 240_000_000, 720_000_000]


def test_car_table_without_raw_codes_has_no_valid_brake() -> None:
    frame = _car_frame([(240, 1.0, 10.0, 1, 5.0, True, 0, "car"), (0, 1.0, 12.0, 9, 5.0, False, 0, "car")])
    table, stats = build_car_table(frame, None)
    assert stats["n_non_monotonic_steps"] == 1
    assert table.column("t_ns").to_pylist() == [T0.value, T0.value + 240_000_000]
    assert table.column("brake_measured").to_pylist() == [False, False]
    assert stats["n_brake_raw_unmatched"] == 2
    assert table.column("gear_measured").to_pylist() == [False, True]  # gear 9 is outside 0-8
    assert table.column("n_gear").to_pylist() == [None, 1]


def test_pos_table_units_and_zero_triples() -> None:
    dates = [T0 + k * 220 * MS for k in range(4)]
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Status": ["OnTrack", "OnTrack", "OffTrack", "nan"],
            "X": [0.0, 1234.0, 1240.0, 0.0],
            "Y": [0.0, -50.0, -52.0, 0.0],
            "Z": [0.0, 188.0, 189.0, 0.0],
            "Source": ["pos", "pos", "pos", "nan"],
            "SessionTime": [d - T0 for d in dates],
        }
    )
    raw = RawPosSamples(
        t_utc_ns=np.array([d.value for d in dates[:3]], dtype=np.int64),
        t_ms_ns=np.array([d.value for d in dates[:3]], dtype=np.int64),
        x=np.array([0, 1234, 1240]),
        y=np.array([0, -50, -52]),
        z=np.array([0, 188, 189]),
        status=("OnTrack", "OnTrack", "OffTrack"),
    )
    table, stats = build_pos_table(frame, raw)
    assert tuple(table.column_names) == schema.POS_COLUMNS
    assert table.num_rows == 3
    assert stats["n_fastf1_fill_rows_dropped"] == 1
    assert stats["n_xyz_all_zero"] == 1
    assert stats["n_raw_value_mismatches"] == 0
    assert table.column("xyz_measured").to_pylist() == [False, True, True]
    assert np.isnan(table.column("x_m").to_numpy()[0])
    assert table.column("x_m").to_pylist()[1:] == pytest.approx([123.4, 124.0])
    assert table.column("z_m").to_pylist()[1:] == pytest.approx([18.8, 18.9])
    assert table.column("status").to_pylist() == ["OnTrack", "OnTrack", "OffTrack"]


def test_laps_table_nulls() -> None:
    laps = pd.DataFrame(
        {
            "Time": [pd.Timedelta(seconds=100), pd.NaT],
            "Driver": ["VER", "LEC"],
            "DriverNumber": ["1", "16"],
            "LapTime": [pd.Timedelta(seconds=80.123), pd.NaT],
            "LapNumber": [3.0, np.nan],
            "Stint": [1.0, 2.0],
            "PitOutTime": [pd.NaT, pd.Timedelta(seconds=5)],
            "PitInTime": pd.Series([pd.NaT, pd.NaT], dtype="timedelta64[ns]"),
            "Sector1Time": [pd.Timedelta(seconds=25), pd.NaT],
            "Sector2Time": [pd.Timedelta(seconds=30), pd.NaT],
            "Sector3Time": [pd.Timedelta(seconds=25.123), pd.NaT],
            "Sector1SessionTime": pd.Series([pd.NaT, pd.NaT], dtype="timedelta64[ns]"),
            "Sector2SessionTime": pd.Series([pd.NaT, pd.NaT], dtype="timedelta64[ns]"),
            "Sector3SessionTime": pd.Series([pd.NaT, pd.NaT], dtype="timedelta64[ns]"),
            "SpeedI1": [300.0, np.nan],
            "SpeedI2": [310.0, np.nan],
            "SpeedFL": [290.0, np.nan],
            "SpeedST": [320.0, np.nan],
            "IsPersonalBest": [True, False],
            "Compound": ["SOFT", "nan"],
            "TyreLife": [2.0, np.nan],
            "FreshTyre": [True, False],
            "Team": ["Red Bull Racing", "Ferrari"],
            "LapStartTime": [pd.Timedelta(seconds=20), pd.NaT],
            "LapStartDate": [T0, pd.NaT],
            "TrackStatus": ["1", "nan"],
            "Position": [np.nan, np.nan],
            "Deleted": [False, None],
            "DeletedReason": ["", ""],
            "FastF1Generated": [False, False],
            "IsAccurate": [True, False],
        }
    )
    table, stats = build_laps_table(laps)
    assert tuple(table.column_names) == schema.LAPS_COLUMNS
    assert table.column("lap_time_ns").to_pylist() == [80_123_000_000, None]
    assert table.column("lap_start_date_ns").to_pylist() == [T0.value, None]
    assert table.column("pit_out_session_time_ns").to_pylist() == [None, 5_000_000_000]
    assert table.column("deleted").to_pylist() == [False, None]
    assert table.column("track_status").to_pylist() == ["1", None]
    assert table.column("compound").to_pylist() == ["SOFT", None]
    assert table.column("lap_number").to_pylist() == [3, None]
    assert stats["n_deleted_null"] == 1
    assert stats["n_is_accurate"] == 1


def test_fastf1_parser_zero_fills_and_casts_brake() -> None:
    """Pin FastF1 3.8.3 behaviour the transforms rely on (offline: the response is passed in)."""
    records = [
        encode_record(
            "00:00:01.000",
            {
                "Entries": [
                    car_entry(
                        "2024-06-22T13:48:04.4385994Z",
                        {"1": channels((11000, 290, 7, 100, 0)), "2": channels((0, 0, 0, 104, 104))},
                    ),
                    car_entry("2024-06-22T13:48:04.6785513Z", {"1": channels((11100, 292, 7, 100, 100))}),
                ]
            },
        )
    ]
    with Cache.disabled():
        parsed = ff1_api.car_data("", response=records)
    driver2 = Telemetry(
        parsed["2"].drop(labels="Time", axis=1), driver="2", drop_unknown_channels=True, _cast_default_cols=True
    )
    assert driver2["Source"].tolist() == ["car", "nan"]  # the missing sample was fabricated with zeros
    assert driver2["Brake"].tolist() == [True, False]  # raw brake code 104 became True
    raw, _ = decode_car_records(records)
    assert raw["2"].brake.tolist() == [104]
    driver2["Date"] = driver2["Date"].dt.round("ms")  # as Session._load_telemetry does
    table, stats = build_car_table(driver2.assign(SessionTime=driver2["Date"] - T0), raw["2"])
    assert stats["n_fastf1_fill_rows_dropped"] == 1
    assert stats["n_brake_raw_unmatched"] == 0
    assert stats["n_raw_value_mismatches"] == 0
    assert table.column("brake_raw").to_pylist() == [104]
    assert table.column("brake_measured").to_pylist() == [False]
