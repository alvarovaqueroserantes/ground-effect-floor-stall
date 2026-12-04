"""Channel maps, SI unit strings and Parquet stream-frame conventions."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pytest
from contract_factories import deep, fastf1_channel_map_payload, marelli_channel_map_payload, stream_frame_payload
from pydantic import ValidationError

from adtfs.contracts import ChannelMap, ChannelSpec, StreamFrameSpec, TimeUnit
from adtfs.contracts.stream import normalize_dtype

VALID_UNITS = ["1", "m", "m/s", "m/s^2", "m/s^3", "kg", "kg*m^2", "N/m", "N*s/m", "N*s", "Pa", "J", "rad", "Hz", "1/m"]
INVALID_UNITS = ["", "mm", "km/h", "deg", "%", "g", "psi", "bar", "ms", "m s", "m/s**2", "N.m", "1/10 m", "kN"]


def _channel(**overrides: Any) -> dict[str, Any]:
    channel: dict[str, Any] = deep(fastf1_channel_map_payload()["channels"][0])
    channel.update(overrides)
    return channel


@pytest.mark.parametrize("unit", VALID_UNITS)
def test_si_unit_strings_are_accepted(unit: str) -> None:
    assert ChannelSpec.model_validate(_channel(unit=unit)).unit == unit


@pytest.mark.parametrize("unit", INVALID_UNITS)
def test_non_si_unit_strings_are_rejected(unit: str) -> None:
    with pytest.raises(ValidationError, match="unit"):
        ChannelSpec.model_validate(_channel(unit=unit))


def test_channel_conversion_to_si() -> None:
    speed = ChannelSpec.model_validate(_channel())
    # FastF1 Speed is km/h (KB telemetry-03): 360 km/h is 100 m/s.
    assert speed.to_si(360.0) == pytest.approx(100.0)
    assert speed.nominal_nyquist_hz == pytest.approx(0.5 / 0.240)
    assert not hasattr(speed, "nyquist_hz")  # renamed in 1.1.0: the nominal rate never sets the model-generated band
    lateral = ChannelSpec.model_validate(
        _channel(canonical_name="y_iso", source_name="Y_FIA", unit="m", scale=0.001, offset=0.0, sign=-1)
    )
    assert lateral.to_si(90.0) == pytest.approx(-0.090)  # FIA Y (right, mm) -> ISO y (left, m)
    with pytest.raises(ValidationError, match="non-zero"):
        ChannelSpec.model_validate(_channel(scale=0.0))
    with pytest.raises(ValidationError, match="sign"):
        ChannelSpec.model_validate(_channel(sign=2))
    with pytest.raises(ValidationError, match="nominal_rate_hz"):
        ChannelSpec.model_validate(_channel(nominal_rate_hz=0.0))


def test_valid_channel_maps() -> None:
    fastf1 = ChannelMap.model_validate(fastf1_channel_map_payload())
    assert fastf1.channel("x").scale == pytest.approx(0.1)
    assert fastf1.time.unit.nanoseconds == 1
    with pytest.raises(KeyError):
        fastf1.channel("ride_height_front")
    marelli = ChannelMap.model_validate(marelli_channel_map_payload())
    sensor = marelli.channel("damper_fl").sensor
    assert sensor is not None
    assert sensor.location_iso_m is not None
    assert TimeUnit.S.nanoseconds == 1_000_000_000


def test_team_exports_cannot_declare_gps_localization() -> None:
    payload = deep(marelli_channel_map_payload())
    payload["localization_sources"].append({"source": "gps"})
    with pytest.raises(ValidationError, match="GPS"):
        ChannelMap.model_validate(payload)


def test_public_profiles_are_research_only_and_use_utc_date() -> None:
    payload = deep(fastf1_channel_map_payload())
    payload["research_only"] = False
    with pytest.raises(ValidationError, match="research-only"):
        ChannelMap.model_validate(payload)
    payload = deep(fastf1_channel_map_payload())
    payload["profile"] = "openf1"
    payload["research_only"] = False
    with pytest.raises(ValidationError, match="research-only"):
        ChannelMap.model_validate(payload)
    payload = deep(fastf1_channel_map_payload())
    payload["time"]["reference"] = "session_relative"
    with pytest.raises(ValidationError, match="UTC"):
        ChannelMap.model_validate(payload)


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("duplicate canonical", lambda p: p["channels"].append(deep(p["channels"][0])), "duplicate"),
        ("unknown localization channel", lambda p: p["localization_sources"][0]["channels"].append("z"), "unknown"),
        ("duplicate localization", lambda p: p["localization_sources"].append({"source": "gps"}), "duplicate"),
        ("no localization", lambda p: p.update(localization_sources=[]), "localization_sources"),
        ("no channels", lambda p: p.update(channels=[]), "channels"),
        ("verified without sample", lambda p: p.update(verified_against_sample=True), "sample_ref"),
        ("unknown profile", lambda p: p.update(profile="marelli_wintax_export"), "profile"),
        ("bad contract version", lambda p: p.update(contract_version="2.0.0"), "contract_version"),
    ],
)
def test_channel_map_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(fastf1_channel_map_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        ChannelMap.model_validate(payload)


def test_stream_frame_expected_columns() -> None:
    spec = StreamFrameSpec.model_validate(stream_frame_payload())
    assert spec.expected_columns() == (
        ("t_ns", "int64"),
        ("source", "string"),
        ("speed", "float64"),
        ("speed__measured", "bool"),
        ("brake_on", "float64"),
        ("brake_on__measured", "bool"),
        ("x", "float64"),
        ("x__measured", "bool"),
    )


def test_stream_frame_check_columns_against_an_arrow_table() -> None:
    spec = StreamFrameSpec.model_validate(stream_frame_payload())
    nan = float("nan")
    table = pa.table(
        {
            "t_ns": pa.array([10, 20, 30], type=pa.int64()),
            "source": pa.array(["car", "pos", "car"], type=pa.string()),
            "speed": pa.array([80.0, nan, 81.0], type=pa.float64()),
            "speed__measured": pa.array([True, False, True]),
            "brake_on": pa.array([0.0, nan, 1.0], type=pa.float64()),
            "brake_on__measured": pa.array([True, False, True]),
            "x": pa.array([nan, 12.5, nan], type=pa.float64()),
            "x__measured": pa.array([False, True, False]),
        }
    )
    columns = {field.name: str(field.type) for field in table.schema}
    assert spec.check_columns(columns) == []
    broken = dict(columns)
    del broken["x__measured"]
    broken["speed"] = "float"
    broken["interp_flag"] = "bool"
    problems = spec.check_columns(broken)
    assert "missing column 'x__measured'" in problems
    assert any(problem.startswith("column 'speed' has dtype") for problem in problems)
    assert "unexpected column 'interp_flag'" in problems
    assert normalize_dtype("large_string") == "string"


def test_measured_cadence_sets_the_model_generated_boundary() -> None:
    spec = StreamFrameSpec.model_validate(stream_frame_payload())
    nominal = ChannelMap.model_validate(fastf1_channel_map_payload()).channel("speed").nominal_nyquist_hz
    measured = spec.measured_nyquist_hz("car")
    assert measured == pytest.approx(0.5 / 0.265)
    assert measured < nominal  # the feed runs slower than its nominal 240 ms (ADR-0012)
    with pytest.raises(KeyError):
        StreamFrameSpec.model_validate(deep(stream_frame_payload()) | {"source_cadence": []}).measured_nyquist_hz("car")


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        (
            "undeclared cadence label",
            lambda p: p["source_cadence"].append({"source_label": "lap", "median_interval_s": 1.0, "n_intervals": 3}),
            "undeclared",
        ),
        ("duplicate cadence", lambda p: p["source_cadence"].append(deep(p["source_cadence"][0])), "duplicate"),
        ("zero interval", lambda p: p["source_cadence"][0].update(median_interval_s=0.0), "median_interval_s"),
    ],
)
def test_source_cadence_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(stream_frame_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        StreamFrameSpec.model_validate(payload)


@pytest.mark.parametrize("label", ["interpolation", "interpolated", "resampled"])
def test_stream_frame_rejects_synthetic_source_labels(label: str) -> None:
    payload = deep(stream_frame_payload())
    payload["source_labels"].append(label)
    with pytest.raises(ValidationError, match="synthetic source labels"):
        StreamFrameSpec.model_validate(payload)


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        (
            "mask-like name",
            lambda p: p["channels"].append({"name": "x__measured", "unit": "1", "source_label": "pos"}),
            "__",
        ),
        (
            "reserved name",
            lambda p: p["channels"].append({"name": "source", "unit": "1", "source_label": "pos"}),
            "reserved",
        ),
        (
            "undeclared label",
            lambda p: p["channels"].append({"name": "rpm", "unit": "Hz", "source_label": "engine"}),
            "undeclared",
        ),
        ("duplicate channel", lambda p: p["channels"].append(deep(p["channels"][0])), "duplicate"),
        ("time column renamed", lambda p: p.update(time_column="Date"), "time_column"),
        ("non-UTC start", lambda p: p["session"].update(start_utc="2023-09-16T15:00:00+02:00"), "UTC"),
        ("naive start", lambda p: p["session"].update(start_utc="2023-09-16T13:00:00"), "start_utc"),
        ("end before start", lambda p: p["session"].update(end_utc="2023-09-16T12:00:00Z"), "precedes"),
        ("public not research-only", lambda p: p["session"].update(research_only=False), "research-only"),
        ("bad sha", lambda p: p["session"]["source_files"][0].update(sha256="xyz"), "sha256"),
    ],
)
def test_stream_frame_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(stream_frame_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        StreamFrameSpec.model_validate(payload)
