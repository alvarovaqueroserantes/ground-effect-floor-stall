"""Circularity registry: single roles, disjoint prior/evaluation subsets, scope restrictions and pack cross-checks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pytest
from packs_testkit import (
    RENAMED_PACK_CONSUMERS,
    circularity,
    circularity_payload,
    current_circularity,
    current_circularity_payload,
    find_entry,
    kb,
    pack_payload,
    packs,
)
from pydantic import ValidationError

from adtfs.contracts import VehiclePack
from adtfs.contracts.registries import CircularityRegistry as ContractCircularityRegistry
from adtfs.core.packs import CircularityRegistry, EvidenceRole, check_circularity, unmatched_pack_consumers

EVALUATION = {EvidenceRole.VALIDATION, EvidenceRole.PLAUSIBILITY}


def _item(payload: dict[str, Any], item_id: str) -> dict[str, Any]:
    return find_entry(payload["items"], "item_id", item_id)


def test_registry_roles_are_disjoint_per_dataset_subset() -> None:
    registry = circularity()
    assert CircularityRegistry is ContractCircularityRegistry  # adtfs.core.packs re-exports the frozen contract
    assert registry.role_conflicts() == []
    roles: dict[tuple[str, str], set[EvidenceRole]] = defaultdict(set)
    for item in registry.items:
        roles[(item.dataset_key, item.subset_key)].add(item.role)
    for found in roles.values():
        assert not (EvidenceRole.PRIOR in found and found & EVALUATION)
    counts = {role: sum(1 for item in registry.items if item.role is role) for role in EvidenceRole}
    assert counts[EvidenceRole.PRIOR] > 0
    assert counts[EvidenceRole.VALIDATION] > 0


@pytest.mark.parametrize(
    ("item_id", "role", "facts"),
    [
        ("southampton_17deg_loop_prior", EvidenceRole.PRIOR, {"hysteresis-05", "src-aero-03"}),
        ("held_out_diffuser_angles", EvidenceRole.VALIDATION, {"aero-03", "hysteresis-06"}),
        ("acgym_f317_mnz_test_split", EvidenceRole.VALIDATION, {"groundtruth-12", "groundtruth-13"}),
        ("gadola_porpoising_and_setup_trends", EvidenceRole.PLAUSIBILITY, {"aero-09"}),
        ("f2_top_speed_monza", EvidenceRole.VALIDATION, {"vehicle-05"}),
        ("symonds_2022_f1_frequencies", EvidenceRole.PLAUSIBILITY, {"vehicle-13", "aero-10"}),
        ("problem_statement_stall_values", EvidenceRole.SCENARIO_ONLY, {"aero-20"}),
    ],
)
def test_required_evidence_items_have_their_roles(item_id: str, role: EvidenceRole, facts: set[str]) -> None:
    item = circularity().item(item_id)
    assert item.role is role
    assert facts <= set(item.kb_fact_ids)


def test_gadola_trends_are_scoped_to_the_gp2_reference_pack() -> None:
    registry = circularity()
    assert registry.item("gadola_porpoising_and_setup_trends").applies_to_packs == ("gp2_f2_2018_ref",)
    restriction = next(r for r in registry.scope_restrictions if r.restriction_id == "gadola_map_reference_pack_only")
    assert restriction.allowed_packs == ("gp2_f2_2018_ref",)
    assert {"aero-06", "aero-07", "aero-08", "aero-09"} <= set(restriction.kb_fact_ids)
    for pack_id, pack in packs().items():
        if pack_id == "gp2_f2_2018_ref":
            continue
        cited = {fact for _, spec in pack.iter_parameters() for fact in spec.kb_fact_ids}
        assert not cited & set(restriction.kb_fact_ids), pack_id


def test_labelled_circular_items_point_at_prior_items() -> None:
    registry = circularity()
    circular = [item for item in registry.items if item.role is EvidenceRole.LABELLED_CIRCULAR]
    assert {item.item_id for item in circular} >= {"f3_le_f2_comparison", "f1_2022_to_2023_exposure_drop"}
    for item in circular:
        for other in item.circular_with:
            assert registry.item(other).role is EvidenceRole.PRIOR


def test_repository_packs_pass_the_circularity_cross_check() -> None:
    # Real repository state: fails until configs/provenance/circularity.yaml renames the consumers of the D7 threshold
    # margins (packs_testkit.RENAMED_PACK_CONSUMERS; the evidence registry belongs to the data steward).
    assert check_circularity(circularity(), packs(), kb()) == []
    assert unmatched_pack_consumers(circularity(), packs()) == []


def test_renamed_threshold_consumers_close_the_cross_check() -> None:
    assert check_circularity(current_circularity(), packs(), kb()) == []
    assert unmatched_pack_consumers(current_circularity(), packs()) == []
    stale = [
        consumer
        for item in circularity_payload()["items"]
        for consumer in item["consumers"]
        if consumer in RENAMED_PACK_CONSUMERS
    ]
    issues = check_circularity(circularity(), packs(), kb()) + unmatched_pack_consumers(circularity(), packs())
    assert len(issues) == len(stale)  # every remaining registry issue is one of the pending consumer renames


def test_wildcard_consumers_that_match_nothing_are_reported() -> None:
    payload = current_circularity_payload()
    _item(payload, "public_f1_braking_samples")["consumers"].append("pack:*.no_such_parameter")
    registry = CircularityRegistry.model_validate(payload)
    assert unmatched_pack_consumers(registry, packs()) == [
        "circularity:public_f1_braking_samples consumer pack:*.no_such_parameter matches no pack element"
    ]


def test_prior_and_validation_on_the_same_subset_is_rejected() -> None:
    payload = circularity_payload()
    held_out = _item(payload, "held_out_diffuser_angles")
    held_out["subset_key"] = _item(payload, "southampton_17deg_loop_prior")["subset_key"]
    with pytest.raises(ValidationError, match="used both as prior and as"):
        CircularityRegistry.model_validate(payload)


def test_evaluation_items_cannot_feed_packs_and_circular_items_need_targets() -> None:
    payload = circularity_payload()
    _item(payload, "acgym_f317_mnz_test_split")["consumers"].append("pack:f2_2024.wheelbase")
    with pytest.raises(ValidationError, match="cannot be consumed by pack parameters"):
        CircularityRegistry.model_validate(payload)

    payload = circularity_payload()
    _item(payload, "f3_le_f2_comparison")["circular_with"] = []
    with pytest.raises(ValidationError, match="circular_with"):
        CircularityRegistry.model_validate(payload)

    payload = circularity_payload()
    _item(payload, "f3_le_f2_comparison")["circular_with"] = ["held_out_diffuser_angles"]
    with pytest.raises(ValidationError, match="not a prior item"):
        CircularityRegistry.model_validate(payload)

    payload = circularity_payload()
    _item(payload, "symonds_2022_f1_frequencies")["applies_to_packs"] = []
    with pytest.raises(ValidationError, match="must name the packs"):
        CircularityRegistry.model_validate(payload)

    payload = circularity_payload()
    _item(payload, "red_team_truth_worlds")["consumers"] = ["G4 without a prefix"]
    with pytest.raises(ValidationError, match="malformed consumer"):
        CircularityRegistry.model_validate(payload)


def _packs_with(pack_id: str, group: str, name: str, facts: list[str]) -> dict[str, VehiclePack]:
    payload = pack_payload(pack_id)
    find_entry(payload[group], "name", name)["kb_fact_ids"] = facts
    mutated = dict(packs())
    mutated[pack_id] = VehiclePack.model_validate(payload)
    return mutated


def test_scope_restrictions_catch_forbidden_citations() -> None:
    gadola = _packs_with("f2_2024", "aero_maps", "cz_a_reference", ["aero-07"])
    issues = check_circularity(current_circularity(), gadola, kb())
    assert any(
        "aero_maps.cz_a_reference violates scope restriction gadola_map_reference_pack_only" in i for i in issues
    )

    canonical = _packs_with("f3_2025", "hysteresis_priors", "loop_width_gap", ["hysteresis-05"])
    issues = check_circularity(current_circularity(), canonical, kb())
    assert any("canonical_loop_limits_not_in_vehicle_packs" in issue for issue in issues)

    # the renamed stall-threshold margins keep the 'stall_threshold' marker, so the restriction still covers them
    margin = _packs_with("f2_2024", "hysteresis_priors", "stall_threshold_gap_margin", ["hysteresis-06"])
    issues = check_circularity(current_circularity(), margin, kb())
    assert any(
        "stall_threshold_gap_margin violates scope restriction canonical_loop_limits_not_in_vehicle_packs" in issue
        for issue in issues
    )

    # hysteresis-05 may bound the intrinsic hazard (no loop-width or threshold marker in the name)
    hazard = _packs_with("f3_2025", "hysteresis_priors", "intrinsic_hazard_c0", ["hysteresis-05"])
    assert check_circularity(current_circularity(), hazard, kb()) == []

    symonds = _packs_with("f1_2022", "suspension", "front_wheel_rate", ["vehicle-14"])
    issues = check_circularity(current_circularity(), symonds, kb())
    assert any("symonds_frequencies_not_priors" in issue for issue in issues)
    assert any("evaluation evidence in ['symonds_2022_f1_frequencies']" in issue for issue in issues)


def test_evaluation_facts_in_packs_need_a_declared_prior_subset() -> None:
    payload = current_circularity_payload()
    item = _item(payload, "f2_official_car_page_specification")
    item["consumers"].remove("pack:f2_2024.wheelbase")
    registry = CircularityRegistry.model_validate(payload)
    issues = check_circularity(registry, packs(), kb())
    assert issues == [
        "f2_2024:geometry.wheelbase cites vehicle-05, which is evaluation evidence in ['f2_top_speed_monza'], "
        "without a prior item that declares this consumer on a separate subset"
    ]


def test_consumers_must_name_existing_packs_and_elements() -> None:
    payload = current_circularity_payload()
    item = _item(payload, "public_f1_braking_samples")
    item["consumers"] = ["pack:f4_2030.longitudinal_deceleration_hard_bound", "pack:f2_2024.no_such_parameter"]
    registry = CircularityRegistry.model_validate(payload)
    issues = check_circularity(registry, packs(), kb())
    assert any("unknown pack 'f4_2030'" in issue for issue in issues)
    assert any("unknown element f2_2024.no_such_parameter" in issue for issue in issues)
