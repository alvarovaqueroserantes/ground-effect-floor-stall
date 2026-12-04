"""Streaming outputs, event records, attribution records, fix cards and Pareto reports."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from contract_factories import (
    attribution_payload,
    deep,
    event_record_payload,
    fix_card_payload,
    kinematic_spec_payload,
    localization_payload,
    pareto_report_payload,
    stream_output_payload,
)
from pydantic import BaseModel, ValidationError

from adtfs.contracts import (
    SYNTHETIC_MAX_GRADE,
    AttributionRecord,
    DataTier,
    EventRecord,
    EvidenceGrade,
    FixCard,
    InformationBand,
    KinematicPosteriorSpec,
    LocalizationPosterior,
    ObjectiveKind,
    ParetoReport,
    StreamOutput,
    check_grade_within_tier,
    max_grade,
)


@pytest.mark.parametrize(
    ("tier", "best"),
    [(DataTier.T0, EvidenceGrade.C), (DataTier.T1, EvidenceGrade.B), (DataTier.T2, EvidenceGrade.A)],
)
def test_grade_cap_per_tier(tier: DataTier, best: EvidenceGrade) -> None:
    assert tier.max_grade is best
    for grade in EvidenceGrade:
        if grade.is_at_least(best) and grade is not best:
            with pytest.raises(ValueError, match="exceeds"):
                check_grade_within_tier(grade, tier)
        else:
            check_grade_within_tier(grade, tier)
    assert EvidenceGrade.A.quality_rank > EvidenceGrade.B.quality_rank > EvidenceGrade.C.quality_rank
    assert EvidenceGrade.C.quality_rank > EvidenceGrade.D.quality_rank


def test_stream_output_fixture() -> None:
    output = StreamOutput.model_validate(stream_output_payload())
    assert output.provisional is True
    assert {ratio.band for ratio in output.iota_b} == set(InformationBand)
    assert InformationBand.ABOVE_3_HZ.edges_hz[0] == 3.0


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("public data claims grade A", lambda p: p.update(data_tier="T0", grade="A"), "exceeds"),
        ("datum mismatch", lambda p: p["rrh"].update(datum="plank_bottom"), "datum"),
        ("missing band", lambda p: p["iota_b"].pop(), "one ratio per information band"),
        ("duplicate band", lambda p: p["iota_b"].append({"band": "below_1_hz", "iota": 0.1}), "duplicate"),
        ("iota above one", lambda p: p["iota_b"][0].update(iota=1.2), "iota"),
        ("duplicate region", lambda p: p["regions"].append(deep(p["regions"][0])), "duplicate"),
        ("probability above one", lambda p: p["regions"][0].update(p_stalled=1.01), "p_stalled"),
        ("flag without update", lambda p: p.update(nis=None, nis_flag=True), "measurement update"),
        ("not provisional", lambda p: p.update(provisional=False), "provisional"),
        ("decomposition identity", lambda p: p["margin_decomposition"][0].update(residual=0.05), "sum"),
        ("decomposition unit", lambda p: p["margin_decomposition"][0].update(unit="m"), "unit"),
        (
            "decomposition duplicate channel",
            lambda p: p["margin_decomposition"][0]["terms"].append({"channel": "kerb_input_off", "contribution": 0.0}),
            "duplicate",
        ),
        ("decomposition unknown region", lambda p: p.update(regions=p["regions"][:1]), "without stream state"),
        ("negative time", lambda p: p.update(t_ns=-1), "t_ns"),
        ("nan loss", lambda p: p["regions"][0].update(expected_loss_n=float("nan")), "expected_loss_n"),
    ],
)
def test_stream_output_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(stream_output_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        StreamOutput.model_validate(payload)


def test_event_record_fixture() -> None:
    event = EventRecord.model_validate(event_record_payload())
    assert event.hysteresis_cost.unit == "N*s"
    assert event.min_plank_clearance.datum == "plank_bottom"


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("grade above tier", lambda p: p.update(grade="A"), "exceeds"),
        (
            "offset before onset",
            lambda p: p["offset"].update(
                mean_t_ns=p["onset"]["mean_t_ns"] - 1, lower_t_ns=p["onset"]["mean_t_ns"] - 10
            ),
            "precedes",
        ),
        (
            "unordered time posterior",
            lambda p: p["onset"].update(lower_t_ns=p["onset"]["upper_t_ns"] + 1),
            "lower_t_ns",
        ),
        ("public data not prior-driven", lambda p: p.update(data_tier="T0", grade="C"), "prior-driven"),
        ("grade D not prior-driven", lambda p: p.update(grade="D"), "prior-driven"),
        ("class probabilities exceed one", lambda p: p["class_probabilities"][1].update(probability=0.5), "sum"),
        ("class probabilities miss class", lambda p: p.update(event_class="roll"), "include event_class"),
        ("hysteresis efficiency", lambda p: p["hysteresis_cost"]["memory"].update(value=31.0), "efficiency_residual"),
        ("negative contact energy", lambda p: p["plank_contact_energy_j"].update(value=-1.0), "non-negative"),
        ("negative wear", lambda p: p["hole_wear"][0]["wear_depth_m"].update(value=-1e-6), "non-negative"),
        (
            "wrapping interval without lap",
            lambda p: p["s_interval"].update(s_start_m=7000.0, s_end_m=5.0, lap_length_m=None),
            "lap_length_m",
        ),
        ("unknown class", lambda p: p.update(event_class="floor_flex"), "event_class"),
        ("no regions", lambda p: p.update(regions=[]), "regions"),
        ("min clearance without datum", lambda p: p["min_plank_clearance"].pop("datum"), "datum"),
    ],
)
def test_event_record_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(event_record_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        EventRecord.model_validate(payload)


def test_prior_driven_public_event_is_valid() -> None:
    payload = deep(event_record_payload()) | {"data_tier": "T0", "grade": "C", "in_band_branch_prior_driven": True}
    assert EventRecord.model_validate(payload).in_band_branch_prior_driven


def test_attribution_record_fixture_and_efficiency() -> None:
    record = AttributionRecord.model_validate(attribution_payload())
    total = sum(item.shapley_value.value for item in record.channels)
    assert total == pytest.approx(record.outcome_factual.value - record.outcome_all_reference.value, abs=1e-12)
    assert record.efficiency_residual <= 1e-12
    assert record.shared_switching_clocks is True


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        (
            "inconsistent residual",
            lambda p: p["channels"][0]["shapley_value"].update(value=0.60),
            "efficiency_residual",
        ),
        ("stored residual wrong", lambda p: p.update(efficiency_residual=0.01), "efficiency_residual"),
        ("duplicate channel", lambda p: p["channels"].append(deep(p["channels"][1])), "duplicate"),
        ("unknown channel", lambda p: p["channels"][1].update(channel="driver_input_off"), "channel"),
        ("severity unit", lambda p: p.update(outcome="severity_impulse"), "unit"),
        ("prior-driven without sobol", lambda p: p["channels"][2].pop("sobol_total_index"), "Sobol"),
        ("clocks not shared", lambda p: p.update(shared_switching_clocks=False), "shared_switching_clocks"),
        ("pn above one", lambda p: p["channels"][0]["probability_of_necessity"].update(value=1.5), "value"),
        ("no channels", lambda p: p.update(channels=[]), "channels"),
    ],
)
def test_attribution_record_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(attribution_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        AttributionRecord.model_validate(payload)


def test_attribution_records_the_residual_it_actually_has() -> None:
    payload = deep(attribution_payload())
    payload["channels"][0]["shapley_value"]["value"] = 0.60
    shapley = [item["shapley_value"]["value"] for item in payload["channels"]]
    target = payload["outcome_factual"]["value"] - payload["outcome_all_reference"]["value"]
    payload["efficiency_residual"] = abs(sum(shapley) - target)
    record = AttributionRecord.model_validate(payload)
    assert record.efficiency_residual == pytest.approx(0.05)


def test_fix_card_fixture() -> None:
    card = FixCard.model_validate(fix_card_payload())
    assert card.delta_unit == "m"


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("setting for another lever", lambda p: p["to_setting"].update(lever="front_torsion_bar"), "lever"),
        ("no change", lambda p: p["to_setting"].update(value=0.005), "change"),
        (
            "mixed setting kinds",
            lambda p: p.update(to_setting={"lever": "rear_packer_gap", "entry_id": "gap_b"}),
            "both",
        ),
        ("zero delta", lambda p: p.update(delta=0.0), "non-zero"),
        ("illegal without notes", lambda p: p.update(legality="illegal"), "notes"),
        ("non-SI delta unit", lambda p: p.update(delta_unit="mm"), "delta_unit"),
    ],
)
def test_fix_card_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(fix_card_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        FixCard.model_validate(payload)


def test_pareto_report_fixture() -> None:
    report = ParetoReport.model_validate(pareto_report_payload())
    assert report.kerb_advice_suppressed
    assert not report.kerb_advice
    candidate = report.candidates[1]
    assert candidate.objective(ObjectiveKind.CVAR_STALL_SEVERITY).value == pytest.approx(40.0)
    assert candidate.wear[0].is_satisfied(report.wear_violation_epsilon)
    assert not candidate.wear[0].is_satisfied(0.01, z_score=2.0)
    assert report.objectives[0].sense == "maximize"
    assert report.objectives[1].sense == "minimize"


_KERB_ADVICE = {
    "kerb_segment_id": "kerb_t5_right",
    "recommendation": "avoid",
    "stall_risk_change_ns": {"value": -5.0, "mc_standard_error": 1.0, "n_samples": 1000},
}


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("kerb advice below grade B", lambda p: p.update(kerb_advice_suppressed=False), "grade B"),
        ("suppressed but present", lambda p: p.update(kerb_advice=[_KERB_ADVICE]), "empty"),
        (
            "missing cvar objective",
            lambda p: p.update(objectives=[p["objectives"][0], {"kind": "lap_time_proxy", "unit": "s"}]),
            "cvar_stall_severity",
        ),
        ("objective unit", lambda p: p["objectives"][0].update(unit="kg"), "unit"),
        ("candidate objectives differ", lambda p: p["candidates"][0]["objective_values"].pop(), "report objectives"),
        ("illegal candidate", lambda p: p["candidates"][0].update(legality="illegal"), "illegal"),
        ("placeholder flag", lambda p: p.update(catalogue_placeholder=False), "catalogue_placeholder"),
        ("memoryless coverage", lambda p: p["memoryless_comparison"]["candidates"].pop(), "memoryless"),
        ("duplicate candidate", lambda p: p["candidates"].append(deep(p["candidates"][0])), "duplicate"),
        (
            "duplicate lever setting",
            lambda p: p["candidates"][0]["settings"].append({"lever": "rear_packer_gap", "value": 0.006}),
            "duplicate",
        ),
        ("cvar alpha bounds", lambda p: p.update(cvar_alpha=1.0), "cvar_alpha"),
        ("no wear constraint", lambda p: p["candidates"][0].update(wear=[]), "wear"),
    ],
)
def test_pareto_report_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(pareto_report_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        ParetoReport.model_validate(payload)


def test_kerb_advice_is_allowed_from_grade_b() -> None:
    payload = deep(pareto_report_payload()) | {
        "data_tier": "T1",
        "grade": "B",
        "kerb_advice_suppressed": False,
        "kerb_advice": [_KERB_ADVICE],
    }
    report = ParetoReport.model_validate(payload)
    assert report.kerb_advice[0].recommendation == "avoid"


def test_kerb_advice_gate_cannot_be_passed_by_a_declared_grade() -> None:
    # Review probe: a grade-D prior-predictive report relabelled grade A with kerb advice enabled was accepted in 1.0.0.
    payload = deep(pareto_report_payload()) | {"grade": "A", "kerb_advice_suppressed": False}
    with pytest.raises(ValidationError, match="exceeds"):
        ParetoReport.model_validate(payload)
    payload = deep(pareto_report_payload()) | {"data_tier": "T2", "synthetic": True, "grade": "A"}
    with pytest.raises(ValidationError, match="synthetic"):
        ParetoReport.model_validate(payload)


def test_synthetic_capped_grade() -> None:
    assert max_grade(DataTier.T2) is EvidenceGrade.A
    assert max_grade(DataTier.T2, synthetic=True) is SYNTHETIC_MAX_GRADE is EvidenceGrade.B
    assert max_grade(DataTier.T0, synthetic=True) is EvidenceGrade.C
    check_grade_within_tier(EvidenceGrade.B, DataTier.T2, synthetic=True)
    with pytest.raises(ValueError, match="synthetic T2 data"):
        check_grade_within_tier(EvidenceGrade.A, DataTier.T2, synthetic=True)


_GRADED_DOCUMENTS: list[tuple[type[BaseModel], Callable[[], dict[str, Any]]]] = [
    (StreamOutput, stream_output_payload),
    (EventRecord, event_record_payload),
    (AttributionRecord, attribution_payload),
    (FixCard, fix_card_payload),
    (ParetoReport, pareto_report_payload),
    (KinematicPosteriorSpec, kinematic_spec_payload),
    (LocalizationPosterior, localization_payload),
]


@pytest.mark.parametrize(("model", "factory"), _GRADED_DOCUMENTS, ids=lambda item: getattr(item, "__name__", ""))
def test_every_graded_document_caps_grade_by_tier_and_synthetic_flag(
    model: type[BaseModel], factory: Callable[[], dict[str, Any]]
) -> None:
    base = deep(factory())
    for field in ("data_tier", "synthetic", "grade"):
        assert field in model.model_fields
        missing = {key: value for key, value in base.items() if key != field}
        with pytest.raises(ValidationError, match=field):
            model.model_validate(missing)
    in_band_label = {"in_band_branch_prior_driven": True} if model is EventRecord else {}
    with pytest.raises(ValidationError, match="exceeds"):
        model.model_validate(base | {"data_tier": "T0", "grade": "B", "synthetic": False} | in_band_label)
    with pytest.raises(ValidationError, match="synthetic"):
        model.model_validate(base | {"data_tier": "T2", "grade": "A", "synthetic": True})
    real_laser = base | {"data_tier": "T2", "grade": "A", "synthetic": False}
    if model is ParetoReport:
        real_laser |= {"kerb_advice_suppressed": True}
    assert getattr(model.model_validate(real_laser), "grade") is EvidenceGrade.A  # noqa: B009


def test_event_min_plank_clearance_must_use_the_plank_bottom_datum() -> None:
    payload = deep(event_record_payload())
    payload["min_plank_clearance"]["datum"] = "reference_plane"
    with pytest.raises(ValidationError, match="plank_bottom"):
        EventRecord.model_validate(payload)
