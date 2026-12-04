"""Track lookup results, kinematic posterior specs and model specs."""

from __future__ import annotations

from typing import Any

import pytest
from contract_factories import deep, kinematic_spec_payload, model_spec_payload, track_lookup_payload
from pydantic import ValidationError

from adtfs.contracts import (
    FloorRegion,
    KinematicPosteriorSpec,
    ModelSpec,
    StallCoordinate,
    TrackLookupResult,
    VehicleModelOrder,
)
from adtfs.contracts.kinematics import BASE_KINEMATIC_STATE
from adtfs.contracts.track import ISO8608_REFERENCE_SPATIAL_FREQUENCY_PER_M


def test_track_lookup_fixture() -> None:
    result = TrackLookupResult.model_validate(track_lookup_payload())
    assert result.kerbs[0].height_m.mean == pytest.approx(0.025)
    assert result.roughness.waviness.mean == pytest.approx(2.6)
    assert ISO8608_REFERENCE_SPATIAL_FREQUENCY_PER_M == 0.1  # KB track-17


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("s beyond lap", lambda p: p.update(s_m=7004.0), "s_m"),
        ("negative width", lambda p: p["width_left_m"].update(mean=-1.0), "widths"),
        ("negative sigma", lambda p: p["kappa_v_per_m"].update(sigma=-0.1), "sigma"),
        ("kerb beyond lap", lambda p: p["kerbs"][0].update(s_end_m=8000.0), "lap length"),
        (
            "wrapping kerb without lap length",
            lambda p: p["kerbs"][0].update(s_start_m=7000.0, s_end_m=10.0, lap_length_m=None),
            "start line",
        ),
        ("empty kerb", lambda p: p["kerbs"][0].update(s_end_m=1220.0), "empty"),
        ("negative kerb height", lambda p: p["kerbs"][0]["height_m"].update(mean=-0.025), "magnitude"),
        ("use probability above one", lambda p: p["kerbs"][0].update(use_probability=1.2), "use_probability"),
        ("unknown kerb profile", lambda p: p["kerbs"][0].update(profile="rumble_strip"), "profile"),
        ("zero bump length", lambda p: p["bumps"][0]["length_m"].update(mean=0.0), "length"),
        ("non-positive roughness", lambda p: p["roughness"]["gd_n0_m3"].update(mean=0.0), "roughness"),
        ("kerb on another lap length", lambda p: p["kerbs"][0].update(lap_length_m=7000.0), "different lap length"),
        ("duplicate bump", lambda p: p["bumps"].append(deep(p["bumps"][0])), "duplicate"),
    ],
)
def test_track_lookup_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(track_lookup_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        TrackLookupResult.model_validate(payload)


def test_wrapping_kerb_with_lap_length_is_allowed() -> None:
    payload = deep(track_lookup_payload())
    payload["kerbs"][0].update(s_start_m=7000.0, s_end_m=10.0)
    TrackLookupResult.model_validate(payload)


def test_kinematic_posterior_columns() -> None:
    spec = KinematicPosteriorSpec.model_validate(kinematic_spec_payload())
    assert spec.state_dimension == 7
    # 7 states carry 28 packed covariance terms (docs/architecture.md "CPU kernel").
    assert len(spec.covariance_columns()) == 28
    assert spec.covariance_columns()[:3] == ("cov_0_0", "cov_1_0", "cov_1_1")
    columns = spec.column_names()
    assert columns[0] == "t_ns"
    assert columns[1 : 1 + len(BASE_KINEMATIC_STATE)] == tuple(f"{name}_mean" for name, _ in BASE_KINEMATIC_STATE)
    assert columns[-4:] == ("a_y_mean", "a_y_sigma", "n_z_mean", "n_z_sigma")
    assert len(set(columns)) == len(columns)


def test_rolling_radius_bias_state_requires_wheel_speed_localization() -> None:
    payload = deep(kinematic_spec_payload())
    payload["state"].append({"name": "eps_r", "unit": "1"})
    with pytest.raises(ValidationError, match="wheel_speed"):
        KinematicPosteriorSpec.model_validate(payload)
    payload.update(data_tier="T1", grade="B", localization_sources=["wheel_speed", "beacon", "map_matching"])
    spec = KinematicPosteriorSpec.model_validate(payload)
    assert spec.state_dimension == 8
    assert len(spec.covariance_columns()) == 36


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("grade above tier", lambda p: p.update(grade="B"), "exceeds"),
        ("state out of order", lambda p: p["state"].reverse(), "base kinematic state"),
        ("wrong unit", lambda p: p["state"][1].update(unit="m/s^2"), "base kinematic state"),
        ("unknown extra state", lambda p: p["state"].append({"name": "b_ws", "unit": "1"}), "may follow"),
        ("missing load", lambda p: p["derived_loads"].pop(), "derived_loads"),
        ("uniform without rate", lambda p: p.update(time_grid="uniform"), "uniform_rate_hz"),
        ("native with rate", lambda p: p.update(uniform_rate_hz=200.0), "uniform_rate_hz"),
        ("duplicate localization", lambda p: p["localization_sources"].append("gps"), "duplicate"),
        ("covariance layout", lambda p: p.update(covariance_layout="dense"), "covariance_layout"),
    ],
)
def test_kinematic_posterior_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(kinematic_spec_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        KinematicPosteriorSpec.model_validate(payload)


def test_model_spec_defaults_and_dimensions() -> None:
    spec = ModelSpec.model_validate(model_spec_payload())
    assert spec.integrator == "gonzalez"
    assert spec.regions == (FloorRegion.L, FloorRegion.R, FloorRegion.F)
    assert spec.mechanical_state_dimension == 14
    rm4 = ModelSpec.model_validate(model_spec_payload() | {"vehicle_model": "RM4"})
    assert rm4.vehicle_model is VehicleModelOrder.RM4
    assert rm4.mechanical_state_dimension == 8
    assert StallCoordinate.AR.unit == "1"
    assert StallCoordinate.H_HAT.unit == "m"


def test_itoh_abe_only_in_ablations() -> None:
    with pytest.raises(ValidationError, match="ablation"):
        ModelSpec.model_validate(model_spec_payload() | {"integrator": "itoh_abe"})
    spec = ModelSpec.model_validate(model_spec_payload() | {"integrator": "itoh_abe", "ablation_id": "B16"})
    assert spec.ablation_id == "B16"
    with pytest.raises(ValidationError, match="ablation_id"):
        ModelSpec.model_validate(model_spec_payload() | {"ablation_id": "ablation-16"})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"hysteresis_class": "lag_only", "loop_width": "positive"}, "lag-only"),
        ({"regions": ["L", "L"]}, "duplicate"),
        ({"regions": []}, "regions"),
        ({"stall_coordinate": "h"}, "stall_coordinate"),
        ({"floor_variant": "prandtl_glauert"}, "floor_variant"),
    ],
)
def test_model_spec_rules(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ModelSpec.model_validate(model_spec_payload() | overrides)


def test_lag_only_model_with_zero_loop_width_is_valid() -> None:
    spec = ModelSpec.model_validate(model_spec_payload() | {"hysteresis_class": "lag_only", "loop_width": "zero"})
    assert spec.loop_width == "zero"
