"""Scenario configs: explicit datums, both readings of the 16/22 mm what-if, the null floor and leak detection."""

from __future__ import annotations

from typing import Any

import pytest
from packs_testkit import SCENARIO_IDS, find_entry, pack_payload, packs, scenario_payload, scenarios
from pydantic import ValidationError

from adtfs.contracts import Datum, HysteresisClass, LoopWidthClass, StallCoordinate, VehiclePack
from adtfs.contracts.scenario import ScenarioConfig as ContractScenarioConfig
from adtfs.core.packs import ScenarioConfig, ScenarioKind, check_scenario_leaks


def test_both_scenarios_load_and_apply_to_known_packs() -> None:
    loaded = scenarios()
    assert tuple(sorted(loaded)) == SCENARIO_IDS
    assert ScenarioConfig is ContractScenarioConfig  # adtfs.core.packs re-exports the frozen contract
    for scenario in loaded.values():
        assert scenario.scenario_only is True
        assert scenario.contract_version == "1.1.0"
        assert set(scenario.applies_to_packs) <= set(packs())
        for variant in scenario.variants:
            assert variant.datum in (Datum.REFERENCE_PLANE, Datum.PLANK_BOTTOM)


def test_stall_what_if_states_both_datums_explicitly() -> None:
    scenario = scenarios()["stall_16_22mm"]
    assert scenario.kind is ScenarioKind.FLOOR_STALL_WHAT_IF
    assert scenario.stall_coordinate is StallCoordinate.H_HAT
    assert set(scenario.ride_height_locations) == {"front_axle", "rear_axle"}
    assert {variant.datum for variant in scenario.variants} == {Datum.REFERENCE_PLANE, Datum.PLANK_BOTTOM}
    for variant in scenario.variants:
        assert variant.thresholds is not None
        assert variant.thresholds.stall_onset.datum is variant.datum
        assert variant.thresholds.reattachment.datum is variant.datum
        assert variant.thresholds.stall_onset.value_m == pytest.approx(0.016)
        assert variant.thresholds.reattachment.value_m == pytest.approx(0.022)
        assert variant.thresholds.loop_width_m == pytest.approx(0.006)
        assert variant.downforce_loss_fraction_max == pytest.approx(0.30)
        assert variant.loss_reference == "total_downforce"
        assert variant.hysteresis_class is HysteresisClass.RELAY_LAG_HAZARD
        assert variant.loop_width_class is LoopWidthClass.POSITIVE


@pytest.mark.parametrize(
    ("pack_id", "plank_bottom_as_reference", "reference_as_plank_bottom"),
    [
        ("f2_2024", (0.021, 0.027), (0.011, 0.017)),
        ("f3_2025", (0.021, 0.027), (0.011, 0.017)),
        ("f1_2022", (0.026, 0.032), (0.006, 0.012)),
        ("f1_2023plus", (0.026, 0.032), (0.006, 0.012)),
    ],
)
def test_datum_variants_differ_by_one_plank_thickness(
    pack_id: str, plank_bottom_as_reference: tuple[float, float], reference_as_plank_bottom: tuple[float, float]
) -> None:
    scenario = scenarios()["stall_16_22mm"]
    thickness = packs()[pack_id].plank.thickness_new_m
    plank_variant = scenario.variant_for_datum(Datum.PLANK_BOTTOM).thresholds
    reference_variant = scenario.variant_for_datum(Datum.REFERENCE_PLANE).thresholds
    assert plank_variant is not None
    assert reference_variant is not None
    converted = plank_variant.to_datum(Datum.REFERENCE_PLANE, thickness)
    assert (converted.stall_onset.value_m, converted.reattachment.value_m) == pytest.approx(plank_bottom_as_reference)
    back = reference_variant.to_datum(Datum.PLANK_BOTTOM, thickness)
    assert (back.stall_onset.value_m, back.reattachment.value_m) == pytest.approx(reference_as_plank_bottom)
    assert converted.loop_width_m == pytest.approx(plank_variant.loop_width_m)
    assert converted.to_datum(Datum.PLANK_BOTTOM, thickness).stall_onset.value_m == pytest.approx(0.016)


def test_null_floor_never_stalls() -> None:
    scenario = scenarios()["null_floor"]
    assert scenario.kind is ScenarioKind.NULL_FLOOR
    assert set(scenario.applies_to_packs) == set(packs())
    for variant in scenario.variants:
        assert not variant.floor_stall_enabled
        assert variant.thresholds is None
        assert variant.hysteresis_class is None
        assert variant.downforce_loss_fraction_max == 0.0
        assert variant.loop_width_class is LoopWidthClass.ZERO
    with pytest.raises(KeyError):
        scenario.variant("plank_bottom")


def _variant(payload: dict[str, Any], variant_id: str) -> dict[str, Any]:
    return find_entry(payload["variants"], "variant_id", variant_id)


def test_what_if_requires_both_variants_and_consistent_datums() -> None:
    payload = scenario_payload("stall_16_22mm")
    payload["variants"] = [_variant(payload, "reference_plane")]
    with pytest.raises(ValidationError, match="both reference_plane and plank_bottom"):
        ScenarioConfig.model_validate(payload)

    payload = scenario_payload("stall_16_22mm")
    _variant(payload, "plank_bottom")["thresholds"]["reattachment"]["datum"] = "reference_plane"
    with pytest.raises(ValidationError, match="same datum"):
        ScenarioConfig.model_validate(payload)

    payload = scenario_payload("stall_16_22mm")
    _variant(payload, "plank_bottom")["datum"] = "reference_plane"
    with pytest.raises(ValidationError, match=r"variant datum|duplicate scenario variant datums"):
        ScenarioConfig.model_validate(payload)

    payload = scenario_payload("stall_16_22mm")
    _variant(payload, "reference_plane")["thresholds"]["reattachment"]["value_m"] = 0.016
    with pytest.raises(ValidationError, match="must exceed"):
        ScenarioConfig.model_validate(payload)

    payload = scenario_payload("stall_16_22mm")
    del _variant(payload, "reference_plane")["thresholds"]["stall_onset"]["datum"]
    with pytest.raises(ValidationError, match="datum"):
        ScenarioConfig.model_validate(payload)

    payload = scenario_payload("stall_16_22mm")
    payload["scenario_only"] = False
    with pytest.raises(ValidationError, match="scenario_only"):
        ScenarioConfig.model_validate(payload)


def test_null_floor_cannot_lose_downforce_or_carry_thresholds() -> None:
    payload = scenario_payload("null_floor")
    payload["variants"][0]["downforce_loss_fraction_max"] = 0.1
    with pytest.raises(ValidationError, match="loses no downforce"):
        ScenarioConfig.model_validate(payload)
    payload = scenario_payload("null_floor")
    payload["variants"][0]["thresholds"] = scenario_payload("stall_16_22mm")["variants"][0]["thresholds"]
    with pytest.raises(ValidationError, match="no thresholds"):
        ScenarioConfig.model_validate(payload)


def test_scenario_values_do_not_leak_into_packs() -> None:
    assert check_scenario_leaks(packs().values(), scenarios().values()) == []

    payload = pack_payload("f2_2024")
    find_entry(payload["geometry"], "name", "static_ride_height_front_axle")["prior"]["lower"] = 0.016
    find_entry(payload["floor_geometry"], "name", "floor_stall_loss_fraction")["prior"]["upper"] = 0.30
    leaked = VehiclePack.model_validate(payload)
    issues = check_scenario_leaks([leaked], scenarios().values())
    assert any("geometry.static_ride_height_front_axle reuses scenario value 0.016" in i for i in issues)
    assert any("floor_geometry.floor_stall_loss_fraction reuses scenario value 0.3" in i for i in issues)
