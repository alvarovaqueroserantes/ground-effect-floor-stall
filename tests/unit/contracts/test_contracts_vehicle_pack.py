"""Parameter specs, vehicle packs and the legal setup space."""

from __future__ import annotations

from typing import Any

import pytest
from contract_factories import deep, f2_pack_payload, synthetic_parameter
from pydantic import ValidationError

from adtfs import contracts
from adtfs.contracts import (
    GroundCondition,
    Legality,
    LeverSetting,
    ParameterSpec,
    ParameterStatus,
    ProvenanceClass,
    SetupLeverKind,
    SetupSpace,
    VehiclePack,
)
from adtfs.contracts.vehicle import PARAMETER_GROUPS


def test_f2_pack_fixture_is_valid_and_complete() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    groups = pack.parameter_groups()
    assert tuple(groups) == PARAMETER_GROUPS
    names = [spec.name for _, spec in pack.iter_parameters()]
    assert "wheelbase" in names
    assert "plank_thickness_new" in names
    assert pack.parameter("wheelbase").value == pytest.approx(3.135)
    assert pack.find_parameter("does_not_exist") is None
    with pytest.raises(KeyError):
        pack.parameter("does_not_exist")
    # G1: every pack parameter (datum placements, hole positions and catalogue properties included) carries a prior, a
    # source or placeholder note, a status, a provenance class and a ground condition.
    specs = [spec for _, spec in pack.iter_parameters()] + [spec for _, _, spec in pack.iter_catalogue_parameters()]
    assert len(specs) == 7 + 2 + 7 + 2  # group parameters, XF/XR placements, hole positions, catalogue properties
    for spec in specs:
        assert spec.effective_prior is not None
        assert spec.has_source or spec.status is ParameterStatus.PLACEHOLDER
        assert spec.status in ParameterStatus
        assert spec.provenance_class in ProvenanceClass
        assert spec.ground_condition in GroundCondition
    assert tuple(group for group, _ in pack.iter_position_parameters()) == ("fia_frame",) * 2 + ("plank_holes",) * 7
    assert pack.setup_space.uses_placeholder_catalogue


def test_plank_holes_have_independent_purpose_flags() -> None:
    pack = VehiclePack.model_validate(f2_pack_payload())
    by_id = {hole.hole_id: hole for hole in pack.plank.holes}
    both = by_id["hole_80_xf2580_centre"]  # 2025 texts: reference support and wear measurement (M1 regulation audit)
    assert both.reference_plane_support
    assert both.wear_measurement
    assert not by_id["hole_50_xf630_centre"].reference_plane_support
    assert "PlankHoleRole" not in dir(contracts)
    payload = deep(f2_pack_payload())
    payload["plank"]["holes"][0]["role"] = "reference_measurement"
    with pytest.raises(ValidationError, match=r"replaced in contracts 1\.1\.0"):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    payload["plank"]["holes"][0].update(reference_plane_support=False, wear_measurement=False)
    with pytest.raises(ValidationError, match="or both"):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    del payload["plank"]["holes"][0]["wear_measurement"]
    with pytest.raises(ValidationError, match="wear_measurement"):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    payload["plank"]["holes"][0]["longitudinal_position"]["name"] = "hole_x"
    with pytest.raises(ValidationError, match="hole_80_xf1080_right_iso_x"):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    payload["plank"]["holes"][0]["hole_id"] = "h" * 59
    with pytest.raises(ValidationError, match="hole_id"):
        VehiclePack.model_validate(payload)


@pytest.mark.parametrize(
    ("provenance", "allowed"),
    [
        ("cfd_moving_ground", {"moving"}),
        ("wind_tunnel_moving_ground", {"moving"}),
        ("cfd_fixed_ground", {"fixed"}),
        ("wind_tunnel_fixed_ground", {"fixed"}),
        ("regulation", {"not_applicable"}),
        ("literature_estimate", {"moving", "fixed", "unknown", "not_applicable"}),
        ("measured", {"moving", "fixed", "unknown", "not_applicable"}),
    ],
)
def test_ground_condition_follows_the_provenance_class(provenance: str, allowed: set[str]) -> None:
    sources = {"kb_fact_ids": ["aero-06"], "regulation_ref": "synthetic article"}
    for condition in GroundCondition:
        payload = synthetic_parameter(
            provenance_class=provenance, status="estimated", ground_condition=condition.value, **sources
        )
        if condition.value in allowed:
            assert ParameterSpec.model_validate(payload).ground_condition is condition
        else:
            with pytest.raises(ValidationError, match="ground_condition"):
                ParameterSpec.model_validate(payload)
    with pytest.raises(ValidationError, match="ground_condition"):
        ParameterSpec.model_validate({k: v for k, v in synthetic_parameter().items() if k != "ground_condition"})


def test_adr_reference_counts_as_a_source_and_station_needs_a_length() -> None:
    spec = ParameterSpec.model_validate(
        synthetic_parameter(
            status="estimated", provenance_class="literature_estimate", calibration_ref=None, adr_refs=["ADR-0015"]
        )
    )
    assert spec.has_source
    with pytest.raises(ValidationError, match="adr_refs"):
        ParameterSpec.model_validate(synthetic_parameter(adr_refs=["ADR-15"]))
    with pytest.raises(ValidationError, match="duplicate ADR"):
        ParameterSpec.model_validate(synthetic_parameter(adr_refs=["ADR-0015", "ADR-0015"]))
    margin = ParameterSpec.model_validate(synthetic_parameter("stall_margin_gap", unit="m", station="rear_axle"))
    assert margin.station == "rear_axle"
    with pytest.raises(ValidationError, match="station"):
        ParameterSpec.model_validate(synthetic_parameter("stall_margin_ratio", station="rear_axle"))


@pytest.mark.parametrize(
    ("label", "overrides", "message"),
    [
        ("value and prior", {"prior": {"kind": "normal", "mu": 1.0, "sigma": 0.1}}, "exactly one"),
        ("neither", {"value": None}, "exactly one"),
        (
            "regulation without ref",
            {"status": "fixed_by_regulation", "provenance_class": "regulation"},
            "regulation_ref",
        ),
        (
            "regulation wrong provenance",
            {"status": "fixed_by_regulation", "provenance_class": "measured", "regulation_ref": "Art. 1"},
            "regulation",
        ),
        ("official wrong provenance", {"status": "official", "provenance_class": "literature_estimate"}, "official"),
        ("placeholder status only", {"status": "placeholder"}, "placeholder"),
        ("placeholder provenance only", {"provenance_class": "placeholder"}, "placeholder"),
        (
            "placeholder without notes",
            {"status": "placeholder", "provenance_class": "placeholder", "notes": "  "},
            "notes",
        ),
        ("calibrated without record", {"calibration_ref": None}, "calibration_ref"),
        (
            "estimated without source",
            {"status": "estimated", "provenance_class": "literature_estimate", "calibration_ref": None},
            "source",
        ),
        ("duplicate kb ids", {"kb_fact_ids": ["vehicle-03", "vehicle-03"]}, "duplicate"),
        ("bad kb id", {"kb_fact_ids": ["vehicle-3"]}, "kb_fact_ids"),
        ("unknown kb topic", {"kb_fact_ids": ["physics-01"]}, "kb_fact_ids"),
        ("non-SI unit", {"unit": "mm"}, "unit"),
        ("bad name", {"name": "Wheel Base"}, "name"),
        ("extra field", {"source": "somewhere"}, "source"),
    ],
)
def test_parameter_spec_rules(label: str, overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ParameterSpec.model_validate(synthetic_parameter(**overrides))


def test_placeholder_parameter_needs_no_source() -> None:
    spec = ParameterSpec.model_validate(
        synthetic_parameter(
            status="placeholder", provenance_class="placeholder", calibration_ref=None, notes="pending user manual"
        )
    )
    assert not spec.has_source


def test_parameter_names_are_unique_across_groups() -> None:
    payload = deep(f2_pack_payload())
    payload["suspension"].append(deep(payload["geometry"][0]))
    with pytest.raises(ValidationError, match="duplicate parameter names"):
        VehiclePack.model_validate(payload)


@pytest.mark.parametrize(
    ("series", "role", "ok"),
    [
        ("F1", "validation_bench", True),
        ("F1", "primary", False),
        ("GP2", "reference_diagnostic", True),
        ("GP2", "validation_bench", False),
        ("F3", "primary", True),
        ("F2", "reference_diagnostic", True),
    ],
)
def test_series_role_consistency(series: str, role: str, ok: bool) -> None:
    payload = deep(f2_pack_payload())
    payload["series"], payload["role"] = series, role
    if ok:
        VehiclePack.model_validate(payload)
    else:
        with pytest.raises(ValidationError, match="only"):
            VehiclePack.model_validate(payload)


def test_plank_group_requires_ordered_thickness_parameters_in_metres() -> None:
    payload = deep(f2_pack_payload())
    del payload["plank"]["parameters"][1]
    payload["plank"]["parameters"].append(synthetic_parameter("plank_material_density", unit="kg/m^3"))
    with pytest.raises(ValidationError, match="plank_thickness_min"):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    payload["plank"]["parameters"][1]["value"] = 0.006
    with pytest.raises(ValidationError, match="smaller"):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    payload["plank"]["parameters"][1]["value"] = -0.004
    with pytest.raises(ValidationError, match="positive"):
        VehiclePack.model_validate(payload)


def test_regulation_date_is_null_only_for_reference_packs() -> None:
    payload = deep(f2_pack_payload()) | {"regulation_date": None}
    with pytest.raises(ValidationError, match="reference_diagnostic"):
        VehiclePack.model_validate(payload)
    reference = VehiclePack.model_validate(payload | {"series": "GP2", "role": "reference_diagnostic"})
    assert reference.regulation_date is None
    without_key = {key: value for key, value in f2_pack_payload().items() if key != "regulation_date"}
    with pytest.raises(ValidationError, match="regulation_date"):
        VehiclePack.model_validate(without_key)


def test_pack_frame_and_version_fields() -> None:
    payload = deep(f2_pack_payload())
    payload["frame"] = "SAE"
    with pytest.raises(ValidationError):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    payload["version"] = "1.0"
    with pytest.raises(ValidationError):
        VehiclePack.model_validate(payload)
    payload = deep(f2_pack_payload())
    del payload["hysteresis_priors"]
    with pytest.raises(ValidationError, match="hysteresis_priors"):
        VehiclePack.model_validate(payload)


def _space(payload: dict[str, Any]) -> SetupSpace:
    return SetupSpace.model_validate(payload)


def test_setup_space_references_and_baselines() -> None:
    base = f2_pack_payload()["setup_space"]
    space = _space(deep(base))
    assert space.lever("rear_packer_gap").kind is SetupLeverKind.PACKER_GAP
    assert space.catalogue("front_torsion_bars").entry("tb_placeholder_b").properties[0].unit == "N/m"

    missing = deep(base)
    missing["levers"][0]["domain"]["catalogue_id"] = "rear_springs"
    with pytest.raises(ValidationError, match="unknown catalogue"):
        _space(missing)

    wrong_kind = deep(base)
    wrong_kind["catalogues"][0]["lever_kind"] = "spring"
    with pytest.raises(ValidationError, match="catalogue"):
        _space(wrong_kind)

    bad_entry = deep(base)
    bad_entry["levers"][0]["baseline"] = "tb_placeholder_z"
    with pytest.raises(ValidationError, match="baseline"):
        _space(bad_entry)

    outside = deep(base)
    outside["levers"][1]["baseline"] = 0.05
    with pytest.raises(ValidationError, match="outside"):
        _space(outside)

    fractional_clicks = deep(base)
    fractional_clicks["levers"][2]["baseline"] = 5.5
    with pytest.raises(ValidationError, match="outside"):
        _space(fractional_clicks)

    catalogue_unit = deep(base)
    catalogue_unit["levers"][0]["unit"] = "N/m"
    with pytest.raises(ValidationError, match="unit '1'"):
        _space(catalogue_unit)

    duplicate = deep(base)
    duplicate["levers"].append(deep(base["levers"][1]))
    with pytest.raises(ValidationError, match="duplicate lever names"):
        _space(duplicate)


def test_no_independent_heave_spring_lever() -> None:
    # "Heave spring" maps to spring/torsion-bar rate plus packer/bump-rubber gap (architecture override 7).
    assert "heave_spring" not in {kind.value for kind in SetupLeverKind}
    payload = deep(f2_pack_payload()["setup_space"])
    payload["levers"][1]["kind"] = "heave_spring"
    with pytest.raises(ValidationError):
        _space(payload)


def test_legality_classification() -> None:
    space = _space(deep(f2_pack_payload()["setup_space"]))
    placeholder = Legality.LEGAL_PLACEHOLDER_CATALOGUE
    assert space.legality(LeverSetting(lever="rear_packer_gap", value=0.01)) is placeholder
    assert space.legality(LeverSetting(lever="rear_packer_gap", value=0.03)) is Legality.ILLEGAL
    assert space.legality(LeverSetting(lever="front_torsion_bar", entry_id="tb_placeholder_b")) is placeholder
    assert space.legality(LeverSetting(lever="front_torsion_bar", entry_id="tb_unknown")) is Legality.ILLEGAL
    assert space.legality(LeverSetting(lever="front_torsion_bar", value=1.0)) is Legality.ILLEGAL
    assert space.legality(LeverSetting(lever="rear_damper_bump_clicks", value=3)) is placeholder
    assert space.legality(LeverSetting(lever="rear_damper_bump_clicks", value=3.5)) is Legality.ILLEGAL
    assert space.legality(LeverSetting(lever="heave_spring", value=1.0)) is Legality.ILLEGAL

    verified = _space(
        {
            "levers": [
                {
                    "name": "front_tyre_pressure",
                    "kind": "tyre_pressure",
                    "axle": "front",
                    "unit": "Pa",
                    "domain": {"kind": "continuous", "lower": 100000.0, "upper": 200000.0},
                    "baseline": 150000.0,
                    "status": "official",
                    "provenance_class": "official_spec",
                    "regulation_ref": "synthetic test regulation",
                }
            ]
        }
    )
    assert not verified.uses_placeholder_catalogue
    assert verified.legality(LeverSetting(lever="front_tyre_pressure", value=120000.0)) is Legality.LEGAL
    assert verified.legality(LeverSetting(lever="front_tyre_pressure", value=90000.0)) is Legality.ILLEGAL


def test_lever_setting_needs_exactly_one_value() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        LeverSetting(lever="rear_packer_gap")
    with pytest.raises(ValidationError, match="exactly one"):
        LeverSetting(lever="rear_packer_gap", value=0.01, entry_id="tb_placeholder_a")


def test_non_placeholder_catalogue_and_lever_need_a_source() -> None:
    payload = deep(f2_pack_payload()["setup_space"])
    payload["catalogues"][0].update({"status": "official", "provenance_class": "official_spec"})
    with pytest.raises(ValidationError, match="cite"):
        _space(payload)
    payload = deep(f2_pack_payload()["setup_space"])
    payload["levers"][2].update({"status": "estimated", "provenance_class": "literature_estimate"})
    with pytest.raises(ValidationError, match="cite"):
        _space(payload)
