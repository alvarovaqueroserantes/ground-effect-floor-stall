"""Raw live-timing stream decoding and FastF1 timestamp semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from adtfs_ingest.raw_streams import (
    decode_car_records,
    decode_pos_records,
    fastf1_date_ns,
    first_occurrence_index,
    parse_utc_ns,
    round_ns_to_ms_half_even,
)
from fastf1.utils import to_datetime
from ff1_records import car_entry, channels, encode_record
from hypothesis import given, settings
from hypothesis import strategies as st


def test_decode_car_records_per_driver() -> None:
    records = [
        encode_record(
            "00:00:01.000",
            {
                "Entries": [
                    car_entry(
                        "2024-06-22T13:48:04.4385994Z",
                        {"1": channels((11000, 290, 7, 100, 0)), "4": channels((0, 0, 0, 104, 104))},
                    ),
                    car_entry("2024-06-22T13:48:04.6785513Z", {"1": channels((11100, 292, 7, 100, 100), drs=None)}),
                ]
            },
        ),
        encode_record("00:00:01.240", {"Entries": [car_entry("2024-06-22T13:48:04.9185Z", {"1": {"0": 1, "2": 2}})]}),
        "00:00:01.480" + '"not-base64"',
    ]
    decoded, stats = decode_car_records(records)
    assert stats.n_records == 3
    assert stats.n_records_failed == 1
    assert stats.n_entries == 3
    assert stats.n_samples_skipped_missing_channels == 1
    assert stats.drivers == ["1", "4"]
    one = decoded["1"]
    assert len(one) == 2
    assert one.speed_kph.tolist() == [290, 292]
    assert one.brake.tolist() == [0, 100]
    assert one.drs.tolist() == [8, 0]  # DRS defaults to 0 when the channel is absent, as in FastF1
    assert decoded["4"].throttle.tolist() == [104]
    assert decoded["4"].brake.tolist() == [104]


def test_decode_pos_records_with_legacy_status() -> None:
    message = {
        "Position": [
            {
                "Timestamp": "2024-06-22T13:47:20.8990000Z",
                "Entries": {
                    "1": {"Status": "OnTrack", "X": 10, "Y": -20, "Z": 30},
                    "2": {"Status": "1", "X": 0, "Y": 0, "Z": 0},
                },
            },
            {"Timestamp": "2024-06-22T13:47:21.079Z", "Entries": {"1": {"X": 11, "Y": -21, "Z": 31}, "3": {"X": 5}}},
        ]
    }
    decoded, stats = decode_pos_records([encode_record("00:00:47.982", message)])
    assert stats.n_entries == 2
    assert stats.n_samples_skipped_missing_channels == 1
    assert decoded["1"].x.tolist() == [10, 11]
    assert decoded["1"].status == ("OnTrack", None)
    assert decoded["2"].status == ("OffTrack",)


def test_parse_utc_variable_precision() -> None:
    stamps = ["2024-06-22T13:48:04Z", "2024-06-22T13:48:04.5Z", "2024-06-22T13:48:04.4385994Z"]
    parsed = parse_utc_ns(stamps)
    base = pd.Timestamp("2024-06-22T13:48:04").value
    assert parsed.tolist() == [base, base + 500_000_000, base + 438_599_400]


def test_round_half_even_matches_pandas() -> None:
    values = np.array([1_500_000, 2_500_000, 2_500_001, 3_499_999, 0, 999_999_999_500_000], dtype=np.int64)
    expected = pd.Series(pd.to_datetime(values)).dt.round("ms").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    assert round_ns_to_ms_half_even(values).tolist() == expected.tolist()


@settings(max_examples=200, deadline=None)
@given(fraction=st.integers(min_value=0, max_value=9_999_999), second=st.integers(min_value=0, max_value=59))
def test_fastf1_date_semantics(fraction: int, second: int) -> None:
    stamp = f"2024-06-22T13:48:{second:02d}.{fraction:07d}Z"
    ours = int(fastf1_date_ns(parse_utc_ns([stamp]))[0])
    reference = pd.Series([pd.Timestamp(to_datetime(stamp))]).dt.round("ms").to_numpy(dtype="datetime64[ns]")
    assert ours == int(reference.astype(np.int64)[0])


def test_first_occurrence_is_stable() -> None:
    t = np.array([30, 10, 20, 10, 30], dtype=np.int64)
    unique, index = first_occurrence_index(t)
    assert unique.tolist() == [10, 20, 30]
    assert index.tolist() == [1, 2, 0]
    empty_unique, empty_index = first_occurrence_index(np.array([], dtype=np.int64))
    assert empty_unique.size == 0
    assert empty_index.size == 0
