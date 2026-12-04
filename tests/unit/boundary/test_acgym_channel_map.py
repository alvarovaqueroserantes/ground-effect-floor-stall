"""The ``acgym_ld`` channel map agrees with the AC-gym audit report it was derived from (finding 30, decision D9)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from adtfs.contracts import ChannelMap
from adtfs.contracts.enums import ChannelProfile, LocalizationSource, TimeReference

REPO_ROOT = Path(__file__).resolve().parents[3]
MAP_PATH = REPO_ROOT / "configs" / "channel_maps" / "acgym_ld.yaml"
REPORT_PATH = REPO_ROOT / "validation" / "reports" / "audit_acgym.json"
# ISO mapping key in audit_acgym.json axis_conventions.iso8855_mapping -> canonical channels that must carry that sign
MAPPING_KEYS: dict[str, tuple[str, ...]] = {
    "a_x [m/s^2]": ("a_x",),
    "a_y [m/s^2]": ("a_y",),
    "a_z [m/s^2]": ("a_z",),
    "r [rad/s]": ("yaw_rate",),
    "theta [rad]": ("pitch_world",),
    "q [rad/s]": ("pitch_rate",),
    "phi [rad]": ("roll_world",),
    "p [rad/s]": ("roll_rate",),
    "steering [rad]": ("steering_angle",),
    "v_x [m/s]": ("v_x",),
    "suspension_travel [m]": tuple(f"suspension_travel_{c}" for c in ("fl", "fr", "rl", "rr")),
    "cg_height [m]": ("cg_height",),
    "tyre_load [N]": tuple(f"tyre_load_{c}" for c in ("fl", "fr", "rl", "rr")),
}


@pytest.fixture(scope="module")
def channel_map() -> ChannelMap:
    return ChannelMap.model_validate(yaml.safe_load(MAP_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return payload


def test_map_is_a_valid_acgym_profile(channel_map: ChannelMap) -> None:
    assert channel_map.profile is ChannelProfile.ACGYM_LD
    assert channel_map.time.source_name == "time_s"
    assert channel_map.time.reference is TimeReference.SESSION_RELATIVE
    assert not channel_map.research_only
    assert channel_map.verified_against_sample
    assert {loc.source for loc in channel_map.localization_sources} == {
        LocalizationSource.GPS,
        LocalizationSource.MAP_MATCHING,
    }


def test_signs_match_the_audited_iso_mapping(channel_map: ChannelMap, report: dict[str, Any]) -> None:
    mapping = report["axis_conventions"]["iso8855_mapping"]
    assert mapping["world_position"].startswith("Car Coord X, Y, Z are a right-handed frame with Z up")
    for key, canonical_names in MAPPING_KEYS.items():
        expression = mapping[key]
        assert expression[0] in "+-", f"{key} is not decided in the report: {expression}"
        expected = 1 if expression[0] == "+" else -1
        for name in canonical_names:
            assert channel_map.channel(name).sign == expected, name


def test_sign_decisions_behind_the_map_are_significant(report: dict[str, Any]) -> None:
    decisions = report["axis_conventions"]["decisions"]
    assert decisions["derived"]["world_frame_z_up"] == "agree"
    assert decisions["derived"]["world_frame_right_handed"] == "agree"
    assert decisions["derived"]["pitch_positive_nose_up_from_grade"] == "agree"
    for name in (
        "accel_longitudinal_positive_forward",
        "accel_lateral_positive_left",
        "accel_vertical_positive_up",
        "yaw_rate_positive_clockwise_from_above",
        "pitch_rate_same_sign_as_pitch",
        "roll_positive_left_side_up_vs_suspension",
        "roll_rate_same_sign_as_roll",
        "steering_positive_right_turn",
        "suspension_travel_fl_positive_compression",
    ):
        assert decisions[name]["decision"] == "agree", name
        assert decisions[name]["stints"]["contrary"] == 0, name


def test_units_and_scales_follow_the_source_units(channel_map: ChannelMap, report: dict[str, Any]) -> None:
    inventory = {item["name"]: item["unit"] for item in report["channels"]["inventory_sample_stint"]}
    g0 = report["audit_parameters"]["standard_gravity_m_s2"]
    scales = {"deg": math.pi / 180.0, "deg/s": math.pi / 180.0, "km/h": 1 / 3.6, "G": g0, "mm": 1e-3}
    for spec in channel_map.channels:
        assert spec.source_name in inventory, spec.source_name
        assert spec.offset == 0.0
        if spec.source_unit is None:
            assert inventory[spec.source_name] == ""
            assert spec.discrete
            continue
        assert inventory[spec.source_name] == spec.source_unit, spec.source_name
        assert spec.scale == pytest.approx(scales.get(spec.source_unit, 1.0), rel=1e-12), spec.source_name
        assert spec.nominal_rate_hz == report["rates"]["effective_update_rate_hz"]["median"]


def test_ride_height_channels_are_flagged_datum_free(channel_map: ChannelMap, report: dict[str, Any]) -> None:
    for name in ("ride_height_front_sim", "ride_height_rear_sim"):
        notes = channel_map.channel(name).notes
        assert "ADR-0013" in notes
        assert "D9" in notes
    mapped = {spec.source_name for spec in channel_map.channels}
    assert "Ride Height FR" not in mapped
    assert "Ride Height RR" not in mapped
    identity = report["ride_height_dependence"]["left_equals_right"]
    assert identity["stints_front_identical_all_rows"] == identity["stints"]
    assert identity["stints_rear_identical_all_rows"] == identity["stints"]
