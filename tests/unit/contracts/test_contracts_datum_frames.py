"""Datum handling (reference plane vs plank bottom) and FIA-to-ISO 8855 frame conversion."""

from __future__ import annotations

import math
from typing import Any

import pytest
from contract_factories import datum_origin, deep, f2_pack_payload, synthetic_parameter
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from adtfs.contracts import (
    Datum,
    DatumHeight,
    FiaFrameConversion,
    FiaLongitudinalDatum,
    FiaPoint,
    HeightEstimate,
    ParameterSpec,
    ParameterStatus,
    VehiclePack,
    convert_height_datum,
)

# F2/F3 plank: 5 mm new, 4 mm minimum; F1: 10 mm new, 9 mm minimum (KB vehicle-02, vehicle-03).
F2_PLANK_NEW_M = 0.005
F1_PLANK_NEW_M = 0.010


def test_reference_plane_to_plank_bottom_subtracts_plank_thickness() -> None:
    height = DatumHeight(value_m=0.0237, datum=Datum.REFERENCE_PLANE)
    converted = height.to_datum(Datum.PLANK_BOTTOM, plank_thickness_m=F2_PLANK_NEW_M)
    assert converted.datum is Datum.PLANK_BOTTOM
    assert converted.value_m == pytest.approx(0.0187, abs=1e-15)
    back = converted.to_datum(Datum.REFERENCE_PLANE, plank_thickness_m=F2_PLANK_NEW_M)
    assert back.value_m == pytest.approx(height.value_m, abs=1e-15)


def test_series_plank_thickness_changes_the_datum_offset() -> None:
    value = 0.0311
    f2 = convert_height_datum(value, Datum.PLANK_BOTTOM, Datum.REFERENCE_PLANE, F2_PLANK_NEW_M)
    f1 = convert_height_datum(value, Datum.PLANK_BOTTOM, Datum.REFERENCE_PLANE, F1_PLANK_NEW_M)
    assert f1 - f2 == pytest.approx(F1_PLANK_NEW_M - F2_PLANK_NEW_M)


def test_same_datum_is_identity_and_accepts_string_values() -> None:
    assert convert_height_datum(0.02, Datum.REFERENCE_PLANE, Datum.REFERENCE_PLANE, F2_PLANK_NEW_M) == 0.02
    assert convert_height_datum(0.02, "reference_plane", "plank_bottom", F2_PLANK_NEW_M) == pytest.approx(0.015)  # type: ignore[arg-type]


@pytest.mark.parametrize("thickness", [0.0, -0.001, math.nan, math.inf])
def test_invalid_plank_thickness_is_rejected(thickness: float) -> None:
    with pytest.raises(ValueError, match="plank thickness"):
        convert_height_datum(0.02, Datum.REFERENCE_PLANE, Datum.PLANK_BOTTOM, thickness)


@settings(deadline=None)  # pure arithmetic; avoid timing flakes when other agents load the machine
@given(
    value=st.floats(-0.1, 0.3, allow_nan=False),
    thickness=st.floats(1e-4, 0.02),
    source=st.sampled_from(list(Datum)),
    target=st.sampled_from(list(Datum)),
)
def test_datum_conversion_round_trips(value: float, thickness: float, source: Datum, target: Datum) -> None:
    there = convert_height_datum(value, source, target, thickness)
    back = convert_height_datum(there, target, source, thickness)
    assert back == pytest.approx(value, abs=1e-12)
    if source is Datum.REFERENCE_PLANE and target is Datum.PLANK_BOTTOM:
        assert value - there == pytest.approx(thickness, abs=1e-12)


def test_height_estimate_shifts_band_and_adds_thickness_uncertainty() -> None:
    estimate = HeightEstimate(
        mean_m=0.030, sigma_m=0.0012, datum=Datum.REFERENCE_PLANE, credible_level=0.9, lower_m=0.028, upper_m=0.032
    )
    exact = estimate.to_datum(Datum.PLANK_BOTTOM, plank_thickness_m=F2_PLANK_NEW_M)
    assert (exact.mean_m, exact.lower_m, exact.upper_m) == pytest.approx((0.025, 0.023, 0.027))
    assert exact.sigma_m == pytest.approx(0.0012)
    uncertain = estimate.to_datum(Datum.PLANK_BOTTOM, plank_thickness_m=F2_PLANK_NEW_M, plank_thickness_sigma_m=0.0005)
    assert uncertain.sigma_m == pytest.approx(math.hypot(0.0012, 0.0005))
    assert uncertain.credible_level is None
    assert uncertain.lower_m is None
    assert estimate.to_datum(Datum.REFERENCE_PLANE, plank_thickness_m=F2_PLANK_NEW_M) is estimate


def test_height_estimate_band_must_be_complete_and_ordered() -> None:
    with pytest.raises(ValidationError, match="together"):
        HeightEstimate(mean_m=0.03, sigma_m=0.001, datum=Datum.REFERENCE_PLANE, lower_m=0.02)
    with pytest.raises(ValidationError, match="lower_m <= upper_m"):
        HeightEstimate(
            mean_m=0.03, sigma_m=0.001, datum=Datum.REFERENCE_PLANE, credible_level=0.9, lower_m=0.04, upper_m=0.02
        )


def test_height_without_datum_is_rejected() -> None:
    with pytest.raises(ValidationError):
        HeightEstimate.model_validate({"mean_m": 0.03, "sigma_m": 0.001})
    with pytest.raises(ValidationError):
        DatumHeight.model_validate({"value_m": 0.03, "datum": "plank_top"})


def test_parameter_datum_only_for_heights_in_metres() -> None:
    ParameterSpec.model_validate(synthetic_parameter("stall_threshold_front", unit="m", datum="plank_bottom"))
    with pytest.raises(ValidationError, match="datum"):
        ParameterSpec.model_validate(synthetic_parameter("stall_threshold_ratio", unit="1", datum="reference_plane"))


def test_vehicle_pack_datum_is_always_the_reference_plane() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    assert pack.datum is Datum.REFERENCE_PLANE
    payload = deep(f2_pack_payload())
    payload["datum"] = "plank_bottom"
    with pytest.raises(ValidationError):
        VehiclePack.model_validate(payload)


def test_plank_clearance_uses_new_thickness_minus_wear() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    # nominal new thickness is the mean of the regulation tolerance prior U(4.5, 5.5) mm (KB vehicle-03)
    assert pack.plank.thickness_new_m == pytest.approx(0.005)
    assert pack.plank.thickness_min_m == pytest.approx(0.004)
    ride_height = HeightEstimate(mean_m=0.0213, sigma_m=0.001, datum=Datum.REFERENCE_PLANE)
    new_plank = pack.plank_clearance(ride_height)
    worn_plank = pack.plank_clearance(ride_height, wear_m=0.0007)
    assert new_plank.datum is Datum.PLANK_BOTTOM
    assert new_plank.mean_m == pytest.approx(0.0163)
    assert worn_plank.mean_m == pytest.approx(0.0170)
    with pytest.raises(ValueError, match="wear"):
        pack.plank_clearance(ride_height, wear_m=-0.001)
    with pytest.raises(ValueError, match="wear sigma"):
        pack.plank_clearance(ride_height, wear_sigma_m=math.nan)


def test_plank_clearance_propagates_plank_thickness_uncertainty() -> None:
    # Review probe (finding 41): RH sigma 0.8 mm gave a clearance sigma of 0.8 mm and an exactly shifted 90 % band,
    # ignoring the U(4.5, 5.5) mm new-plank tolerance (sigma = 1 mm / sqrt(12) = 0.289 mm; KB vehicle-03).
    pack = VehiclePack.model_validate(f2_pack_payload())
    thickness_sigma = 0.001 / math.sqrt(12.0)
    assert pack.plank.thickness_new_sigma_m == pytest.approx(thickness_sigma)
    assert pack.plank.thickness_min_sigma_m == 0.0
    ride_height = HeightEstimate(
        mean_m=0.0213, sigma_m=0.0008, datum=Datum.REFERENCE_PLANE, credible_level=0.9, lower_m=0.020, upper_m=0.0226
    )
    clearance = pack.plank_clearance(ride_height)
    assert clearance.sigma_m == pytest.approx(math.hypot(0.0008, thickness_sigma))
    assert clearance.credible_level is None  # the band can no longer be shifted exactly
    worn = pack.plank_clearance(ride_height, wear_m=0.0005, wear_sigma_m=0.0002)
    assert worn.sigma_m == pytest.approx(math.sqrt(0.0008**2 + thickness_sigma**2 + 0.0002**2))
    at_bottom = HeightEstimate(mean_m=0.002, sigma_m=0.0008, datum=Datum.PLANK_BOTTOM)
    assert pack.plank_clearance(at_bottom) is at_bottom


def test_wear_allowance_carries_the_new_thickness_tolerance() -> None:
    plank = VehiclePack.model_validate(f2_pack_payload()).plank
    allowance = plank.wear_allowance()
    assert allowance.mean == pytest.approx(0.001)
    assert allowance.sigma == pytest.approx(0.001 / math.sqrt(12.0))
    assert plank.wear_allowance_bounds_m() == pytest.approx((0.0005, 0.0015))
    assert len(plank.holes_for_wear()) == 7


def _origin(plane: str, mu: float, **overrides: object) -> dict[str, object]:
    return datum_origin(plane, mu) | overrides


def test_fia_to_iso_conversion_flips_x_and_y() -> None:
    frame = FiaFrameConversion.model_validate(
        {
            "origin_description": "front axle plane (assumed, ADR-0015)",
            "xf_origin": datum_origin("XF", 0.0),
            "xr_origin": datum_origin("XR", -3.135),
        }
    )
    # F2 80 mm hole at (XF 1080 mm, Y +90 mm) (docs/equations.md §0; KB vehicle-03)
    iso = frame.to_iso(FiaPoint(x_datum=FiaLongitudinalDatum.XF, x_m=1.080, y_m=0.090, z_m=0.0))
    assert (iso.x_m, iso.y_m, iso.z_m) == pytest.approx((-1.080, -0.090, 0.0))
    # The same longitudinal position expressed from the rear axle plane (XR = XF - wheelbase) maps identically.
    via_xr = frame.to_iso(FiaPoint(x_datum=FiaLongitudinalDatum.XR, x_m=1.080 - 3.135, y_m=0.090))
    assert via_xr.x_m == pytest.approx(iso.x_m)
    assert frame.xf_origin_x_m == 0.0
    assert frame.xr_origin_x_m == pytest.approx(-3.135)
    assert frame.xa_origin_x_m is None
    assert frame.origin_spec(FiaLongitudinalDatum.XR).sigma == pytest.approx(0.05)
    with pytest.raises(KeyError):
        frame.to_iso(FiaPoint(x_datum=FiaLongitudinalDatum.XA, x_m=0.0, y_m=0.0))
    with pytest.raises(ValidationError, match="at least one"):
        FiaFrameConversion(origin_description="nothing placed")


@pytest.mark.parametrize(
    ("label", "overrides", "message"),
    [
        ("legacy float field", {"xf_origin_x_m": 0.0}, "replaced in contracts 1.1.0"),
        ("wrong name", {"xf_origin": _origin("XF", 0.0, name="front_axle_x")}, "xf_origin_x"),
        (
            "assumed origin as exact value",
            {"xf_origin": _origin("XF", 0.0, prior=None, value=0.0)},
            "non-degenerate prior",
        ),
        (
            "ADR-0015 with a narrow prior",
            {"xf_origin": _origin("XF", 0.0, prior={"kind": "normal", "mu": 0.0, "sigma": 0.01})},
            "sigma >= 0.05",
        ),
        (
            "ADR-0015 with a uniform prior",
            {"xf_origin": _origin("XF", 0.0, prior={"kind": "uniform", "lower": -0.1, "upper": 0.1})},
            "Normal prior",
        ),
        (
            "ADR-0015 claimed as official",
            {
                "xf_origin": _origin(
                    "XF", 0.0, status="official", provenance_class="official_spec", kb_fact_ids=["vehicle-05"]
                )
            },
            "estimated",
        ),
        ("vertical datum on a position", {"xf_origin": _origin("XF", 0.0, datum="reference_plane")}, "vertical datum"),
    ],
)
def test_datum_placement_rules(label: str, overrides: dict[str, object], message: str) -> None:
    payload: dict[str, object] = {"origin_description": "front axle plane", "xf_origin": datum_origin("XF", 0.0)}
    payload |= overrides
    with pytest.raises(ValidationError, match=message):
        FiaFrameConversion.model_validate(payload)


def test_confirmed_datum_placement_may_be_exact() -> None:
    confirmed = datum_origin("XF", 0.0) | {
        "prior": None,
        "value": 0.0,
        "adr_refs": [],
        "status": "official",
        "provenance_class": "official_spec",
        "kb_fact_ids": ["vehicle-05"],
    }
    frame = FiaFrameConversion.model_validate({"origin_description": "confirmed by manual", "xf_origin": confirmed})
    assert frame.origin_spec(FiaLongitudinalDatum.XF).is_point_mass


def test_pack_hole_positions_convert_to_iso() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    positions = pack.plank_hole_positions_iso()
    assert len(positions) == 7
    right = positions["hole_80_xf1080_right"]
    left = positions["hole_80_xf1080_left"]
    assert right.y_m == pytest.approx(-0.090)  # FIA Y to the right -> ISO y negative
    assert left.y_m == pytest.approx(0.090)
    assert positions["hole_50_xf2310_centre"].x_m == pytest.approx(-2.310)


def test_xr_rule_is_an_assumption_tagged_check_not_a_validator() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    (check,) = pack.datum_assumption_checks()
    assert check.check_id == "xr_is_xf_minus_wheelbase"
    assert check.adr_refs == ("ADR-0015",)
    assert check.applicable
    assert check.passed
    assert check.residual_m == pytest.approx(0.0, abs=1e-12)
    assert check.residual_sigma_m == pytest.approx(math.hypot(0.05, 0.05))

    payload = deep(f2_pack_payload())
    payload["fia_frame"]["xr_origin"]["prior"]["mu"] = -3.0
    shifted = VehiclePack.model_validate(payload)  # a different XR placement is a reported assumption failure
    (failed,) = shifted.datum_assumption_checks()
    assert failed.applicable
    assert failed.passed is False
    assert failed.residual_m == pytest.approx(0.135)

    payload = deep(f2_pack_payload())
    del payload["fia_frame"]["xr_origin"]
    (unplaced,) = VehiclePack.model_validate(payload).datum_assumption_checks()
    assert not unplaced.applicable
    assert unplaced.passed is None
    assert "XR" in unplaced.detail


def test_pack_rejects_unplaced_hole_datums() -> None:
    payload = deep(f2_pack_payload())
    payload["plank"]["holes"][0]["position"]["x_datum"] = "XA"
    with pytest.raises(ValidationError, match="not placed"):
        VehiclePack.model_validate(payload)


def _hole_position(payload: dict[str, Any]) -> dict[str, Any]:
    position: dict[str, Any] = payload["plank"]["holes"][0]["longitudinal_position"]
    return position


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("nominal off the converted position", lambda p: _hole_position(p)["prior"].update(mu=-1.0), "differs"),
        (
            "exact position under an assumed datum",
            lambda p: _hole_position(p).update(
                prior=None,
                value=-1.080,
                adr_refs=[],
                status="calibrated",
                calibration_ref="validation/reports/synthetic.json",
            ),
            "sigma",
        ),
        (
            "narrower than the datum placement",
            lambda p: _hole_position(p).update(adr_refs=[], prior={"kind": "normal", "mu": -1.080, "sigma": 0.01}),
            "below the XF placement sigma",
        ),
        ("missing ADR citation", lambda p: _hole_position(p).update(adr_refs=[], status="estimated"), "cite ADR-0015"),
        (
            "fixed by regulation under an estimated datum",
            lambda p: _hole_position(p).update(
                adr_refs=[], status="fixed_by_regulation", prior={"kind": "normal", "mu": -1.080, "sigma": 0.06}
            ),
            "stronger than the estimated placement",
        ),
    ],
)
def test_hole_positions_never_claim_more_than_the_assumed_datum(label: str, mutate: Any, message: str) -> None:
    payload = deep(f2_pack_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        VehiclePack.model_validate(payload)


def test_hole_positions_are_pack_parameters_counted_for_g1() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    groups = [group for group, _ in pack.iter_parameters()]
    assert groups.count("fia_frame") == 2
    assert groups.count("plank_holes") == 7
    position = pack.parameter("hole_80_xf2580_centre_iso_x")
    assert position.nominal == pytest.approx(pack.plank_hole_positions_iso()["hole_80_xf2580_centre"].x_m)
    assert position.adr_refs == ("ADR-0015",)
    assert pack.parameter("xr_origin_x").status is ParameterStatus.ESTIMATED
    payload = deep(f2_pack_payload())
    payload["geometry"].append(synthetic_parameter("xf_origin_x", unit="m"))
    with pytest.raises(ValidationError, match="duplicate parameter names"):
        VehiclePack.model_validate(payload)
