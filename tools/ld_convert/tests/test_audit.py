from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from ld_convert.audit import (
    CONCEPTS,
    MIN_BOOTSTRAP_BLOCKS,
    SIGN_DECISIONS,
    StintSignals,
    axis_section,
    combine_votes,
    compact_record,
    conventions,
    derived_decisions,
    family_z,
    interval_band,
    iso_mapping,
    match_concepts,
    quality_section,
    ride_height_section,
    ride_height_summary,
    sanitize,
    schema_signature,
    sign_band,
)
from synthetic import RADIUS_SLOPE, TRAVEL_SLOPE, acti_like_stint

LAPS = 6


@pytest.fixture(scope="module")
def synthetic_axes() -> dict[str, Any]:
    columns = acti_like_stint(laps=LAPS)
    sig = StintSignals(columns, 100)
    return {
        "sig": sig,
        "axes": axis_section(sig, seed=11),
        "quality": quality_section(sig),
        "ride_height": ride_height_section(sig),
    }


def test_effective_rate_from_sample_and_hold(synthetic_axes: dict[str, Any]) -> None:
    sig = synthetic_axes["sig"]
    assert sig.effective_rate_hz == pytest.approx(50.0)
    assert sig.window == 50


def test_axis_audit_recovers_known_conventions(synthetic_axes: dict[str, Any]) -> None:
    axes = synthetic_axes["axes"]
    assert axes["status"] == "ok"
    assert axes["vertical_axis"]["detected"] == "Car Coord Z"
    assert axes["vertical_axis"]["plane_path_over_integrated_speed"]["XY"] == pytest.approx(1.0, abs=0.02)
    tests = axes["tests"]
    assert tests["accel_lateral"]["corr_with_right_minus_left_load"] > 0.5
    assert tests["yaw_rate"]["corr_with_right_minus_left_load"] < -0.5
    assert tests["roll_angle"]["same_position_vs_suspension_roll_deg_per_mm"]["slope"] > 0
    assert tests["pitch_angle"]["windowed_vs_grade_deg_and_ax_g"]["grade_coef"] == pytest.approx(1.0, abs=0.1)
    assert tests["steering_corr_with_right_minus_left_load"] < 0
    assert tests["suspension_travel"]["FL"]["corr_with_tyre_load"] > 0.9
    laps = axes["laps"]
    assert laps
    assert all(lap["signed_area_horizontal_m2"] < 0 for lap in laps)
    assert all(lap["integrated_iso_yaw_deg"] == pytest.approx(-360.0, abs=40.0) for lap in laps)


def test_sign_tests_carry_bootstrap_uncertainty(synthetic_axes: dict[str, Any]) -> None:
    sign_tests = synthetic_axes["axes"]["sign_tests"]
    assert {test for test, _ in SIGN_DECISIONS.values()} <= set(sign_tests)
    grade = sign_tests["pitch_vs_grade_coefficient_1s"]
    assert grade["estimate"] == pytest.approx(
        synthetic_axes["axes"]["tests"]["pitch_angle"]["windowed_vs_grade_deg_and_ax_g"]["grade_coef"]
    )
    assert grade["blocks_with_enough_data"] >= MIN_BOOTSTRAP_BLOCKS
    assert grade["ci95_percentile"][0] <= grade["estimate"] <= grade["ci95_percentile"][1]
    assert grade["bootstrap_se"] > 0
    lateral = sign_tests["accel_lateral_vs_right_minus_left_load_corr"]
    assert lateral["estimate"] == pytest.approx(
        synthetic_axes["axes"]["tests"]["accel_lateral"]["corr_with_right_minus_left_load"]
    )
    assert sign_tests["pitch_vs_dive_same_position_slope"]["block"] == "lap_pair"


def test_axis_section_is_reproducible_for_a_seed(synthetic_axes: dict[str, Any]) -> None:
    again = axis_section(synthetic_axes["sig"], seed=11)["sign_tests"]
    first = synthetic_axes["axes"]["sign_tests"]
    assert (
        again["z_vertical_acceleration_vs_total_load_highpass_corr"]
        == first["z_vertical_acceleration_vs_total_load_highpass_corr"]
    )


def test_conventions_and_iso_mapping(synthetic_axes: dict[str, Any]) -> None:
    record = {"stint": "SYN/s/stint_1", "status": "ok", "axes": synthetic_axes["axes"]}
    decisions, per_stint = conventions([record])
    assert decisions["vertical_axis"] == {"Car Coord Z": 1}
    assert decisions["yaw_rate_positive_clockwise_from_above"]["decision"] == "agree"
    assert decisions["accel_lateral_positive_left"]["decision"] == "agree"
    assert decisions["pitch_includes_road_grade"]["decision"] == "agree"
    assert decisions["derived"]["world_frame_z_up"] == "agree"
    assert decisions["derived"]["world_frame_right_handed"] == "agree"
    assert decisions["derived"]["pitch_positive_nose_up_from_grade"] == "agree"
    assert per_stint["SYN/s/stint_1"]["accel_lateral_positive_left"] == "agree"
    mapping = iso_mapping(decisions)
    assert mapping["r [rad/s]"].startswith("-")
    assert mapping["theta [rad]"].startswith("-")
    assert mapping["q [rad/s]"].startswith("-")
    assert mapping["phi [rad]"].startswith("+")
    assert mapping["a_y [m/s^2]"].startswith("+")
    assert mapping["steering [rad]"].startswith("-")
    assert mapping["suspension_travel [m]"].startswith("+")
    assert mapping["world_position"].startswith("Car Coord")


def _entry(estimate: float, se: float, blocks: int = 8) -> dict[str, Any]:
    return {
        "estimate": estimate,
        "bootstrap_se": se,
        "blocks_with_enough_data": blocks,
        "ci95_percentile": [estimate - 2 * se, estimate + 2 * se],
    }


def test_sign_band_uses_family_interval_and_minimum_blocks() -> None:
    z = family_z(100)
    assert z > 3.2
    assert sign_band(_entry(0.3, 0.01), +1, z) == "agree"
    assert sign_band(_entry(0.3, 0.01), -1, z) == "contrary"
    assert sign_band(_entry(-0.032, 0.147), +1, z) == "undetermined"  # a null correlation is not a contrary vote
    assert sign_band(_entry(0.3, 0.01, blocks=MIN_BOOTSTRAP_BLOCKS - 1), +1, z) == "undetermined"
    assert sign_band(_entry(0.3, math.nan), +1, z) == "undetermined"
    assert sign_band(None, +1, z) == "undetermined"
    assert interval_band(_entry(1.0, 0.01), (0.8, 1.2), z) == "agree"
    assert interval_band(_entry(0.5, 0.01), (0.8, 1.2), z) == "contrary"
    assert interval_band(_entry(0.8, 0.05), (0.8, 1.2), z) == "undetermined"


def test_combine_votes_counts_sessions_and_requires_zero_contrary() -> None:
    tracks = ["BRN", "MNZ"]
    many_stints_one_session = {f"BRN/X/stint_{i}": "agree" for i in range(40)}
    agree = combine_votes({**many_stints_one_session, "MNZ/A/stint_1": "agree"}, tracks)
    assert agree["decision"] == "agree"
    assert agree["stints"]["agree"] == 41
    assert agree["sessions"]["agree"] == 2
    assert agree["agreeing_sessions_per_track"] == {"BRN": 1, "MNZ": 1}
    one_contrary = combine_votes(
        {**many_stints_one_session, "MNZ/A/stint_1": "agree", "MNZ/B/stint_1": "contrary"}, tracks
    )
    assert one_contrary["decision"] == "conflict"
    assert one_contrary["contrary_stints"] == ["MNZ/B/stint_1"]
    missing_track = combine_votes({**many_stints_one_session, "MNZ/A/stint_1": "undetermined"}, tracks)
    assert missing_track["decision"] == "undetermined"
    mixed_session = combine_votes({"BRN/X/stint_1": "agree", "BRN/X/stint_2": "contrary"}, ["BRN"])
    assert mixed_session["sessions"]["conflict"] == 1
    reversed_convention = combine_votes({"BRN/X/stint_1": "contrary", "MNZ/A/stint_1": "contrary"}, tracks)
    assert reversed_convention["decision"] == "contrary"


def test_derived_decisions_follow_the_global_up_decision() -> None:
    def state(up: str, heading: str, grade: str) -> dict[str, Any]:
        return {
            "vertical_points_up_from_load": {"decision": up},
            "heading_counterclockwise_in_left_turns": {"decision": heading},
            "pitch_grade_coefficient_positive": {"decision": grade},
        }

    agree = derived_decisions(state("agree", "agree", "agree"))
    assert agree["world_frame_right_handed"] == "agree"
    assert agree["pitch_positive_nose_up_from_grade"] == "agree"
    flipped = derived_decisions(state("contrary", "agree", "agree"))
    assert flipped["world_frame_right_handed"] == "contrary"
    assert flipped["pitch_positive_nose_up_from_grade"] == "contrary"
    unknown = derived_decisions(state("undetermined", "agree", "agree"))
    assert unknown["pitch_positive_nose_up_from_grade"] == "undetermined"


def test_quality_section(synthetic_axes: dict[str, Any]) -> None:
    quality = synthetic_axes["quality"]
    assert quality["off_track_fraction"] == 0.0
    assert quality["laps_by_clock_resets"] == LAPS - 1
    assert quality["suspension_travel_outside_0_to_max_fraction"]["FL"] == 0.0


def test_ride_height_section_recovers_the_geometric_map(synthetic_axes: dict[str, Any]) -> None:
    section = synthetic_axes["ride_height"]
    assert section["status"] == "ok"
    assert section["left_equals_right"]["front_equal_fraction_all_log_rows"] == 1.0
    assert section["left_equals_right"]["rear_max_abs_difference_mm"] == 0.0
    assert section["rows"]["zero_load_fraction_of_eligible"] == 0.0
    assert section["in_sample_zero_load_rows_kept"]["front"]["travel_and_loaded_radius_r2"] > 0.95
    assert section["spectral"]["nperseg"] == 512
    assert section["spectral"]["windows"] > 0
    front = section["in_sample"]["front"]["models"]["travel_and_loaded_radius"]
    assert front["r2"] > 0.95
    assert front["coefficients"]["travel_front_mean"] == pytest.approx(TRAVEL_SLOPE, abs=0.05)
    assert front["coefficients"]["loaded_radius_front_mean"] == pytest.approx(RADIUS_SLOPE, abs=0.1)
    assert front["bands"]["below_1_hz"]["explained_fraction"] > 0.9
    travel_only = section["in_sample"]["front"]["models"]["travel"]
    assert travel_only["r2"] < front["r2"]


def test_ride_height_summary_applies_development_map_out_of_sample(synthetic_axes: dict[str, Any]) -> None:
    section = synthetic_axes["ride_height"]
    records = [
        {"stint": "BRN/s/stint_1", "ride_height_dependence": section},
        {"stint": "MNZ/s/stint_1", "ride_height_dependence": section},
    ]
    summary = ride_height_summary(records)
    assert summary["left_equals_right"]["stints_front_identical_all_rows"] == 2
    applied = summary["development_map_applied"]["travel_and_loaded_radius"]["front"]
    assert applied["MNZ"]["role"].startswith("validation")
    assert applied["MNZ"]["pooled_r2"] > 0.95
    assert applied["BRN"]["role"].startswith("development")
    coefficients = summary["development_map_brn_rbr"]["coefficients"]["travel_and_loaded_radius"]["front"]
    assert coefficients["travel_front_mean"] == pytest.approx(TRAVEL_SLOPE, abs=0.05)
    cleaned = sanitize({k: v for k, v in section.items() if k != "_gram"})
    assert isinstance(cleaned["in_sample"]["front"]["ride_height_sd_mm"], float)


def test_axis_section_reports_missing_channels() -> None:
    columns = acti_like_stint(laps=2)
    del columns["Chassis Roll Angle"]
    result = axis_section(StintSignals(columns, 100))
    assert result["status"] == "not_run"
    assert "Chassis Roll Angle" in result["missing"]


def test_ride_height_section_reports_missing_channels() -> None:
    columns = acti_like_stint(laps=2)
    del columns["Ride Height RR"]
    result = ride_height_section(StintSignals(columns, 100))
    assert result["status"] == "not_run"
    assert "Ride Height RR" in result["missing"]


def test_concepts_and_schema_signature() -> None:
    channels = [
        {"name": "Suspension Travel FL", "short_name": "STravel", "unit": "mm", "frequency_hz": 50, "sample_count": 9},
        {"name": "Ride Height FL", "short_name": "RHeight", "unit": "mm", "frequency_hz": 50, "sample_count": 9},
        {"name": "CG Height", "short_name": "CG_hght", "unit": "mm", "frequency_hz": 50, "sample_count": 9},
    ]
    concepts = match_concepts(channels)
    assert set(concepts) == set(CONCEPTS)
    assert concepts["suspension_travel"]["present"]
    assert not concepts["suspension_travel"]["complete"]
    assert concepts["ride_height"]["present"]
    assert not concepts["damper_potentiometer"]["present"]
    other_rate = [dict(c, frequency_hz=100) for c in channels]
    assert schema_signature(channels) == schema_signature(other_rate)
    renamed = [dict(channels[0], unit="m"), *channels[1:]]
    assert schema_signature(channels) != schema_signature(renamed)


def test_sanitize_and_compact_record() -> None:
    cleaned = sanitize({"a": math.nan, "b": [np.float64(1.5), math.inf], "c": np.int64(3), "d": np.array([1.0, 2.0])})
    assert cleaned == {"a": None, "b": [1.5, None], "c": 3, "d": [1.0, 2.0]}
    record = {
        "stint": "X/y/stint_1",
        "status": "ok",
        "source_sha256": "0" * 64,
        "log_rates_hz": [50],
        "channel_count": 169,
        "schema_signature": "s",
        "laps_info_rows": None,
        "rates": {"effective_update_rate_hz": 50.0},
        "axes": {"sign_tests": {"t": {"estimate": 0.5, "bootstrap_se": 0.1, "blocks_with_enough_data": 6}}},
    }
    compact = compact_record(record, {"X/y/stint_1": {"decision_a": "agree"}})
    assert compact["effective_update_rate_hz"] == 50.0
    assert compact["vertical_axis"] is None
    assert compact["sign_tests"]["t"] == {"estimate": 0.5, "bootstrap_se": 0.1, "blocks": 6}
    assert compact["family_wise_votes"] == {"decision_a": "agree"}


def test_encoding_section_detects_int16_saturation() -> None:
    from ld_convert.audit import encoding_section, encoding_summary

    # value = (code / scale * 10**-dec + shift) * mul with scale=1, dec=3, shift=5 -> range [-27.768, 37.767] mm
    codes = np.array([0, 1000, 32767, -32768, 32767], dtype=np.float64)
    values = codes / 1 * 10.0**-3 + 5.0
    manifest = {
        "channels": [
            {"name": "Suspension Travel FL", "unit": "mm", "dtype": "int16", "shift": 5, "mul": 1, "scale": 1, "dec": 3}
        ]
    }
    concepts = match_concepts(
        [{"name": "Suspension Travel FL", "unit": "mm", "frequency_hz": 50, "sample_count": len(values)}]
    )
    encoding = encoding_section(manifest, {"Suspension Travel FL": values}, concepts)
    entry = encoding["Suspension Travel FL"]
    assert entry["lsb"] == pytest.approx(0.001)
    assert entry["saturated_fraction"] == pytest.approx(3 / 5)
    assert entry["representable_range"] == pytest.approx([-27.768, 37.767])
    summary = encoding_summary([{"encoding": encoding}, {"encoding": encoding}])
    assert summary["Suspension Travel FL"]["stints_with_saturation"] == 2
