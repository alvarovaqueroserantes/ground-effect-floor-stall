"""Vehicle packs: contract validity, G1 completeness, explicit datums, KB-backed values and evidence-strength checks."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from packs_testkit import (
    F1_PACK_IDS,
    FAST_MC,
    PACK_IDS,
    PRIMARY_PACK_IDS,
    REGULATION_AUDIT_REPORT,
    STALL_PACK_IDS,
    audits,
    kb,
    pack_parameter_payload,
    pack_payload,
    packs,
)
from pydantic import ValidationError

from adtfs.contracts import (
    Datum,
    GroundCondition,
    Legality,
    LeverSetting,
    LogUniform,
    Normal,
    PackRole,
    ParameterStatus,
    Series,
    SetupLeverKind,
    SpikeAndSlab,
    TruncatedNormal,
    Uniform,
    VehiclePack,
)
from adtfs.contracts.base import SI_UNIT_PATTERN
from adtfs.contracts.setup_space import CatalogueDomain
from adtfs.core.packs import (
    KBConfidence,
    KBFact,
    KBVerdict,
    KnowledgeBaseIndex,
    audit_pack,
    check_pack_evidence,
    load_vehicle_pack,
    read_yaml,
)

HEIGHT_MARKERS = ("ride_height", "clearance")


def _all_specs(pack: VehiclePack) -> list[tuple[str, Any]]:
    specs: list[tuple[str, Any]] = [(f"{group}.{spec.name}", spec) for group, spec in pack.iter_parameters()]
    specs += [(f"{cat}.{entry}.{spec.name}", spec) for cat, entry, spec in pack.iter_catalogue_parameters()]
    return specs


def _param(payload: dict[str, Any], group: str, name: str) -> dict[str, Any]:
    return pack_parameter_payload(payload, group, name)


def test_every_expected_pack_loads_with_the_right_role() -> None:
    loaded = packs()
    assert tuple(sorted(loaded)) == PACK_IDS
    roles = {pack_id: pack.role for pack_id, pack in loaded.items()}
    assert roles == {
        "f1_2022": PackRole.VALIDATION_BENCH,
        "f1_2023plus": PackRole.VALIDATION_BENCH,
        "f2_2024": PackRole.PRIMARY,
        "f3_2025": PackRole.PRIMARY,
        "gp2_f2_2018_ref": PackRole.REFERENCE_DIAGNOSTIC,
    }
    assert loaded["f2_2024"].series is Series.F2
    assert loaded["f3_2025"].series is Series.F3
    for pack in loaded.values():
        assert pack.datum is Datum.REFERENCE_PLANE
        assert pack.frame == "ISO8855"


@pytest.mark.parametrize("pack_id", PACK_IDS)
def test_every_parameter_has_unit_source_status_and_provenance(pack_id: str) -> None:
    pack = packs()[pack_id]
    specs = _all_specs(pack)
    assert specs
    for owner, spec in specs:
        assert re.fullmatch(SI_UNIT_PATTERN, spec.unit), owner
        assert spec.effective_prior is not None, owner
        assert spec.status in ParameterStatus, owner
        assert spec.provenance_class is not None, owner
        assert spec.ground_condition in spec.provenance_class.allowed_ground_conditions, owner
        if spec.status is ParameterStatus.PLACEHOLDER:
            assert spec.notes.strip(), f"{owner}: placeholder without an explanation"
        else:
            assert spec.has_source, f"{owner}: no KB fact, regulation or calibration source"
    summary = audit_pack(pack, kb(), audits(), FAST_MC)
    assert summary.g1_complete_fraction == 1.0
    assert summary.g1.inclusive_fraction == 1.0
    assert summary.issues == ()
    assert summary.n_group_parameters + summary.n_position_parameters + summary.n_catalogue_properties == len(specs)
    assert summary.contract_version == "1.1.0"


@pytest.mark.parametrize("pack_id", PACK_IDS)
def test_heights_carry_an_explicit_datum(pack_id: str) -> None:
    pack = packs()[pack_id]
    for group, spec in pack.iter_parameters():
        is_margin = spec.name.endswith("_margin")
        is_height = spec.unit == "m" and (
            any(marker in spec.name for marker in HEIGHT_MARKERS)
            or (group == "hysteresis_priors" and "threshold" in spec.name and not is_margin)
        )
        if is_height:
            assert spec.datum in (Datum.REFERENCE_PLANE, Datum.PLANK_BOTTOM), spec.name
        if spec.datum is not None:
            assert spec.unit == "m"
        if is_margin:
            assert spec.datum is None, spec.name  # a height difference; the threshold takes its reference's datum
    names = {spec.name for _, spec in pack.iter_parameters()}
    if pack_id != "gp2_f2_2018_ref":
        margin = pack.parameter("stall_threshold_gap_margin")
        assert margin.station == "front_axle"
        assert pack.parameter(f"static_ride_height_{margin.station}").datum is Datum.REFERENCE_PLANE
        assert {"static_ride_height_front_axle", "static_ride_height_rear_axle"} <= names
        assert "stall_threshold_gap_height" not in names
        assert "stall_threshold_area_ratio" not in names


def test_primary_pack_regulation_values() -> None:
    f2, f3 = packs()["f2_2024"], packs()["f3_2025"]
    assert f2.parameter("mass_min_with_driver_no_fuel").value == 788.0
    assert f3.parameter("mass_min_with_driver_no_fuel").value == 725.0
    assert "Issue 5" in f3.regulation_issue
    assert f2.parameter("wheelbase").value == pytest.approx(3.135)
    assert f2.fia_frame.xr_origin_x_m == pytest.approx(-3.135)
    assert f2.fia_frame.xf_origin_x_m == pytest.approx(0.0)
    assert f3.fia_frame.xr_origin is None  # F3 2025 wheelbase unknown: XR unplaced (ADR-0015 decision 3)
    for check in f2.datum_assumption_checks():
        assert check.applicable
        assert check.passed is True
    assert f2.regulation_date is not None
    assert packs()["gp2_f2_2018_ref"].regulation_date is None  # no placeholder date (contracts 1.1.0)
    for pack in (f2, f3):
        new = pack.plank.parameters[0]
        assert new.name == "plank_thickness_new"
        assert new.prior == Uniform(lower=0.0045, upper=0.0055)
        assert pack.plank.thickness_new_m == pytest.approx(0.005)
        assert pack.plank.thickness_min_m == pytest.approx(0.004)
        assert pack.parameter("floor_bodywork_positional_tolerance").value == pytest.approx(0.005)
        for name in ("mass_min_with_driver_no_fuel", "plank_thickness_new", "plank_thickness_min"):
            assert pack.parameter(name).status is ParameterStatus.FIXED_BY_REGULATION
    assert f2.parameter("plank_front_edge_x_from_xf").value == pytest.approx(0.480)
    assert f2.parameter("plank_rear_edge_x_from_xr").value == pytest.approx(-0.434)
    assert f3.parameter("plank_front_edge_x_from_xf").value == pytest.approx(0.506)
    assert f3.parameter("plank_rear_edge_x_from_xr").value == pytest.approx(-0.239)


def test_f1_bench_constants_are_not_copied_from_f2() -> None:
    for pack_id in F1_PACK_IDS:
        pack = packs()[pack_id]
        assert pack.plank.thickness_new_m == pytest.approx(0.010)
        assert pack.plank.thickness_min_m == pytest.approx(0.009)
    assert packs()["f1_2022"].parameter("plank_thickness_new").status is ParameterStatus.ESTIMATED
    bench = packs()["f1_2023plus"]
    assert bench.parameter("plank_thickness_new").status is ParameterStatus.FIXED_BY_REGULATION
    mass = bench.parameter("mass_min_with_driver_no_fuel")
    assert mass.prior == Uniform(lower=796.0, upper=800.0)  # 2023 Iss.4 796 kg to 2025 Iss.2 800 kg (finding 62)
    assert mass.status is ParameterStatus.ESTIMATED
    assert bench.parameter("floor_edge_raise_vs_2022").value == pytest.approx(0.015)
    gp2 = packs()["gp2_f2_2018_ref"]
    new, low = (
        gp2.parameter("plank_thickness_new").effective_prior,
        gp2.parameter("plank_thickness_min").effective_prior,
    )
    assert new.support()[0] >= low.support()[1]  # disjoint supports: min < new for every draw


def test_designated_plank_holes_match_the_regulation_audit() -> None:
    f2, f3 = packs()["f2_2024"], packs()["f3_2025"]
    assert len(f2.plank.holes) == 7
    assert len(f3.plank.holes) == 3
    expected = {
        "f2_2024": {(1.080, 0.090, 0.080), (1.080, -0.090, 0.080), (2.580, 0.0, 0.080), (0.630, 0.0, 0.050),
                    (1.830, 0.100, 0.050), (1.830, -0.100, 0.050), (2.310, 0.0, 0.050)},
        "f3_2025": {(1.200, 0.090, 0.082), (1.200, -0.090, 0.082), (2.700, 0.0, 0.082)},
    }  # fmt: skip
    documents = {"f2_2024": "f2_2025_iss3", "f3_2025": "f3_2025_iss5"}
    report = json.loads(REGULATION_AUDIT_REPORT.read_text(encoding="utf-8"))
    for pack_id in PRIMARY_PACK_IDS:
        pack = packs()[pack_id]
        found = {(round(h.position.x_m, 6), round(h.position.y_m, 6), round(h.diameter_m, 6)) for h in pack.plank.holes}
        assert found == expected[pack_id]
        entry = report["sections"]["regulations"]["checks"]["plank_assembly"]["per_document"][documents[pack_id]]
        audited = {
            (position["x_f_mm"] / 1000.0, position["y_mm"] / 1000.0, group["diameter_mm"] / 1000.0)
            for group in entry["values"]["hole_groups"]
            for position in group["positions"]
        }
        assert found == {(round(x, 6), round(y, 6), round(d, 6)) for x, y, d in audited}
        flags = {
            (round(position["x_f_mm"] / 1000.0, 6), round(position["y_mm"] / 1000.0, 6)): (
                group["used_for_reference_plane_support"],
                group["used_for_wear_measurement"],
            )
            for group in entry["values"]["hole_groups"]
            for position in group["positions"]
        }
        for hole in pack.plank.holes:
            key = (round(hole.position.x_m, 6), round(hole.position.y_m, 6))
            assert (hole.reference_plane_support, hole.wear_measurement) == flags[key]
        assert len(pack.plank.holes_for_wear()) == len(pack.plank.holes)  # 2025 texts: every designated hole
        iso = pack.plank_hole_positions_iso()
        for hole in pack.plank.holes:
            assert iso[hole.hole_id].x_m == pytest.approx(-hole.position.x_m)
            assert iso[hole.hole_id].y_m == pytest.approx(-hole.position.y_m)
            side = "right" if hole.position.y_m > 0 else "left" if hole.position.y_m < 0 else "centre"
            assert hole.hole_id.endswith(side)
            position = hole.longitudinal_position
            assert isinstance(position.prior, Normal)
            assert position.prior.sigma == pytest.approx(0.05)  # ADR-0015 decision 2: +/-50 mm (1 sigma)
            assert position.status is ParameterStatus.ESTIMATED
            assert position.adr_refs == ("ADR-0015",)
            assert position.ground_condition is GroundCondition.NOT_APPLICABLE


@pytest.mark.parametrize("pack_id", STALL_PACK_IDS)
def test_design_priors_follow_docs_equations(pack_id: str) -> None:
    pack = packs()[pack_id]
    assert pack.parameter("intrinsic_hazard_c0").prior == LogUniform(lower=1e-4, upper=0.1)
    assert pack.parameter("environment_hazard_multiplier").prior == LogUniform(lower=1.0, upper=100.0)
    for name in ("lag_constant_separation", "lag_constant_attachment"):
        prior = pack.parameter(name).prior
        assert isinstance(prior, TruncatedNormal)
        assert (prior.mu, prior.lower, prior.upper) == (4.24, 1.0, 8.0)
    for name in ("tyre_vertical_stiffness_front", "tyre_vertical_stiffness_rear"):
        assert pack.parameter(name).prior == LogUniform(lower=1.5e5, upper=4.0e5)
    for name in ("loop_width_gap", "loop_width_area_ratio"):
        prior = pack.parameter(name).prior
        assert isinstance(prior, SpikeAndSlab)
        assert prior.spike_value == 0.0
    rake = pack.parameter("rake_shift_gap").prior
    assert isinstance(rake, Normal)
    assert math.erfc(rake.mu / rake.sigma / math.sqrt(2.0)) / 2.0 == pytest.approx(0.10, abs=5e-4)  # P(beta < 0)
    loss = pack.parameter("floor_stall_loss_fraction").effective_prior.support()
    share = pack.parameter("floor_downforce_share").effective_prior.support()
    assert loss[0] == 0.0  # zero loss allowed: floors may not stall
    assert loss[1] * share[1] > 0.30  # whole-car tail contains the scenario-only 30 %


def test_f3_design_intent_spike_mass_exceeds_f2() -> None:
    f2, f3 = packs()["f2_2024"], packs()["f3_2025"]
    for name in ("loop_width_gap", "loop_width_area_ratio"):
        f2_prior, f3_prior = f2.parameter(name).prior, f3.parameter(name).prior
        assert isinstance(f2_prior, SpikeAndSlab)
        assert isinstance(f3_prior, SpikeAndSlab)
        assert f3_prior.pi0 > f2_prior.pi0


@pytest.mark.parametrize("pack_id", PRIMARY_PACK_IDS)
def test_setup_space_is_the_legal_placeholder_catalogue(pack_id: str) -> None:
    space = packs()[pack_id].setup_space
    assert space.uses_placeholder_catalogue
    kinds = {lever.kind for lever in space.levers}
    assert {
        SetupLeverKind.PACKER_GAP,
        SetupLeverKind.BUMP_RUBBER,
        SetupLeverKind.DAMPER_CLICKS,
        SetupLeverKind.DAMPER_VALVE,
        SetupLeverKind.ANTI_ROLL_BAR,
        SetupLeverKind.WING_CONFIGURATION,
        SetupLeverKind.TYRE_PRESSURE,
        SetupLeverKind.CAMBER_SPACER,
    } <= kinds
    assert not any("heave" in lever.name for lever in space.levers)
    for axle in ("front", "rear"):
        axle_kinds = {lever.kind for lever in space.levers if lever.axle == axle}
        # 'heave spring' = spring/torsion-bar rate plus packer/bump-rubber gap (lead-engineer override 7)
        assert axle_kinds & {SetupLeverKind.SPRING, SetupLeverKind.TORSION_BAR}
        assert SetupLeverKind.PACKER_GAP in axle_kinds
    for catalogue in space.catalogues:
        assert catalogue.is_placeholder
        assert "PLACEHOLDER CATALOGUE" in catalogue.notes
    for lever in space.levers:
        assert lever.status is ParameterStatus.PLACEHOLDER
        if lever.kind is SetupLeverKind.TYRE_PRESSURE:
            assert lever.unit == "Pa"
            assert "minimum" in lever.notes
        if isinstance(lever.domain, CatalogueDomain):
            setting = LeverSetting(lever=lever.name, entry_id=str(lever.baseline))
        else:
            setting = LeverSetting(lever=lever.name, value=float(lever.baseline))
        assert space.legality(setting) is Legality.LEGAL_PLACEHOLDER_CATALOGUE
    assert space.legality(LeverSetting(lever="heave_spring", value=1.0)) is Legality.ILLEGAL


def test_f2_layout_levers_follow_the_official_car_page() -> None:
    space = packs()["f2_2024"].setup_space
    assert space.lever("front_torsion_bar").kind is SetupLeverKind.TORSION_BAR
    assert space.lever("rear_spring").kind is SetupLeverKind.SPRING
    front_clicks = [
        lever for lever in space.levers if lever.kind is SetupLeverKind.DAMPER_CLICKS and lever.axle == "front"
    ]
    rear_clicks = [
        lever for lever in space.levers if lever.kind is SetupLeverKind.DAMPER_CLICKS and lever.axle == "rear"
    ]
    assert (len(front_clicks), len(rear_clicks)) == (2, 4)  # 2-way front, 4-way rear (KB vehicle-05)


# ------------------------------------------------------------------------------------------------ negative checks


def _issues_for(payload: dict[str, Any], index: KnowledgeBaseIndex | None = None) -> list[str]:
    return check_pack_evidence(VehiclePack.model_validate(payload), index or kb(), audits())


def test_repository_packs_have_no_evidence_issues() -> None:
    for pack in packs().values():
        assert check_pack_evidence(pack, kb(), audits()) == []


def test_unverifiable_fact_cannot_back_an_official_value() -> None:
    payload = pack_payload("f2_2024")
    _param(payload, "geometry", "wheelbase")["kb_fact_ids"] = ["vehicle-18"]
    issues = _issues_for(payload)
    assert any("geometry.wheelbase claims status official" in issue and "unverifiable" in issue for issue in issues)


def test_unchecked_fact_alone_cannot_back_a_regulation_value() -> None:
    payload = pack_payload("f2_2024")
    mass = _param(payload, "mass_inertia", "mass_min_with_driver_no_fuel")
    mass["regulation_ref"] = "FIA F2 TR 2025 Iss.3 Art. 4.1"
    issues = _issues_for(payload)
    assert any("mass_min_with_driver_no_fuel claims status fixed_by_regulation" in issue for issue in issues)
    assert any("vehicle-04 [unchecked/high]" in issue for issue in issues)


@pytest.mark.parametrize(
    ("pointer", "message"),
    [
        ("minimum_mass/f3_2025_iss5/min_mass_kg", "differs from audited"),
        ("minimum_mass/f2_2025_iss3/no_such_value", "has no value"),
        ("no_such_check/f2_2025_iss3", "does not exist"),
        ("plank_assembly/f2_2025_iss3/thickness_new_mm", "is in 'm'"),
    ],
)
def test_audit_pointers_must_resolve_to_matching_verified_values(pointer: str, message: str) -> None:
    payload = pack_payload("f2_2024")
    mass = _param(payload, "mass_inertia", "mass_min_with_driver_no_fuel")
    mass["regulation_ref"] = (
        f"FIA F2 TR 2025 Iss.3 Art. 4.1 [audit: validation/reports/audit_regs_results_dem.json#{pointer}]"
    )
    issues = _issues_for(payload)
    assert any(message in issue for issue in issues), issues
    assert any("claims status fixed_by_regulation" in issue for issue in issues)


def test_missing_audit_report_is_an_issue() -> None:
    payload = pack_payload("f2_2024")
    mass = _param(payload, "mass_inertia", "mass_min_with_driver_no_fuel")
    mass["regulation_ref"] = "Art. 4.1 [audit: validation/reports/does_not_exist.json#minimum_mass/f2_2025_iss3]"
    assert any("is missing" in issue for issue in _issues_for(payload))


def test_unknown_and_refuted_facts_are_rejected() -> None:
    payload = pack_payload("f2_2024")
    _param(payload, "aero_maps", "front_wing_downforce_share")["kb_fact_ids"] = ["hysteresis-99"]
    assert any("unknown KB fact hysteresis-99" in issue for issue in _issues_for(payload))
    facts = dict(kb().facts)
    facts["hysteresis-07"] = KBFact.model_validate(
        {**facts["hysteresis-07"].model_dump(), "verdict": KBVerdict.REFUTED, "confidence": KBConfidence.LOW}
    )
    refuted = KnowledgeBaseIndex(path=kb().path, sha256=kb().sha256, facts=facts)
    assert any("REFUTED KB fact hysteresis-07" in issue for issue in _issues_for(pack_payload("f2_2024"), refuted))


def test_missing_datum_calibration_and_regulation_references_are_rejected() -> None:
    payload = pack_payload("f2_2024")
    _param(payload, "hysteresis_priors", "switching_width_gap")["name"] = "stall_threshold_gap_height"
    ride = _param(payload, "geometry", "static_ride_height_rear_axle")
    del ride["datum"]
    share = _param(payload, "floor_geometry", "floor_downforce_share")
    share.update(status="calibrated", calibration_ref="validation/reports/no_such_calibration.json")
    tolerance = _param(payload, "geometry", "floor_bodywork_positional_tolerance")
    tolerance.update(status="estimated", regulation_ref=None, kb_fact_ids=["vehicle-03"])
    issues = _issues_for(payload)
    assert any("stall_threshold_gap_height is a height above the road but has no explicit datum" in i for i in issues)
    assert any("static_ride_height_rear_axle is a height above the road" in issue for issue in issues)
    assert any("floor_downforce_share is calibrated but its calibration_ref" in issue for issue in issues)
    assert any("provenance 'regulation' without a regulation_ref" in issue for issue in issues)


def test_contract_rejects_placeholder_without_notes_and_series_role_mixups() -> None:
    payload = pack_payload("f3_2025")
    _param(payload, "geometry", "track_front")["notes"] = " "
    with pytest.raises(ValidationError, match="placeholder must explain"):
        VehiclePack.model_validate(payload)
    payload = pack_payload("f1_2022")
    payload["role"] = "primary"
    with pytest.raises(ValidationError, match="validation bench only"):
        VehiclePack.model_validate(payload)


def test_loader_rejects_duplicate_keys_and_mismatched_file_names(tmp_path: Path) -> None:
    duplicated = tmp_path / "dup.yaml"
    duplicated.write_text("pack_id: a\npack_id: b\n", encoding="utf-8")
    with pytest.raises(Exception, match="duplicate key"):
        read_yaml(duplicated)
    listed = tmp_path / "list.yaml"
    listed.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        read_yaml(listed)
    renamed = tmp_path / "f2_renamed.yaml"
    renamed.write_text(json.dumps(pack_payload("f2_2024"), default=str), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the file name"):
        load_vehicle_pack(renamed)
    assert read_yaml(renamed)["pack_id"] == "f2_2024"
