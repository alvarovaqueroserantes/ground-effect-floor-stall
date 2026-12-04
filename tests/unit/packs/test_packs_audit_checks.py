"""Pack audit checks added at the M1 close-out: hole purpose flags, ADR-0015 positions, ground conditions, stall
thresholds by construction (decision D7), hole placement, load-line bounds, G1 fractions (decision D10) and the
reference-attitude diagnostics of the what-if scenario."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from packs_testkit import (
    FAST_MC,
    PACK_IDS,
    PRIMARY_PACK_IDS,
    STALL_PACK_IDS,
    audits,
    kb,
    pack_parameter_payload,
    pack_payload,
    packs,
    scenarios,
)
from pydantic import ValidationError

from adtfs.contracts import (
    Datum,
    Fixed,
    LogNormal,
    LogUniform,
    Normal,
    ParameterStatus,
    SpikeAndSlab,
    StallCoordinate,
    TruncatedNormal,
    Uniform,
    VehiclePack,
)
from adtfs.core.packs import (
    MonteCarloSettings,
    audit_pack,
    check_floor_state_construction,
    check_ground_conditions,
    check_plank_holes_against_audit,
    check_position_assumptions,
    g1_completeness,
    hole_placement_report,
    plank_load_line_report,
    sample_prior,
    scenario_reference_attitudes,
    threshold_construction_reports,
)


def _pack(payload: dict[str, Any]) -> VehiclePack:
    return VehiclePack.model_validate(payload)


def _within(estimate: float, expected: float, standard_error: float, *, sigmas: float = 5.0) -> bool:
    return abs(estimate - expected) <= sigmas * max(standard_error, 1e-12)


# ------------------------------------------------------------------------------------------------ sampling


@pytest.mark.parametrize(
    "prior",
    [
        Fixed(value=0.004),
        Normal(mu=0.2563, sigma=0.2),
        LogNormal(mu_log=-1.0, sigma_log=0.4),
        Uniform(lower=0.0045, upper=0.0055),
        LogUniform(lower=1.0e6, upper=5.0e6),
        TruncatedNormal(mu=4.24, sigma=2.0, lower=1.0, upper=8.0),
        TruncatedNormal(mu=0.0, sigma=15.0, lower=0.0),
        SpikeAndSlab(pi0=0.5, spike_value=0.0, slab=LogUniform(lower=1.0e-4, upper=3.0e-2)),
    ],
)
def test_prior_sampler_matches_closed_form_moments(prior: Any) -> None:
    draws = 200_000
    samples = sample_prior(prior, draws, np.random.default_rng(7))
    low, high = prior.support()
    assert samples.shape == (draws,)
    assert float(samples.min()) >= low
    assert float(samples.max()) <= high
    standard_error = prior.std() / math.sqrt(draws)
    assert _within(float(samples.mean()), prior.mean(), standard_error)
    if prior.std() > 0.0:
        assert float(samples.std()) == pytest.approx(prior.std(), rel=0.02)


def test_monte_carlo_generators_are_stable_per_key() -> None:
    settings = MonteCarloSettings(draws=10, seed=3)
    first = settings.rng("f2_2024", "wheelbase").random(5)
    assert np.array_equal(first, settings.rng("f2_2024", "wheelbase").random(5))
    assert not np.array_equal(first, settings.rng("f3_2025", "wheelbase").random(5))
    assert not np.array_equal(first, MonteCarloSettings(draws=10, seed=4).rng("f2_2024", "wheelbase").random(5))


# ------------------------------------------------------------------------------------------------ findings 20 and 59


@pytest.mark.parametrize("pack_id", PACK_IDS)
def test_hole_flags_follow_the_regulation_audit(pack_id: str) -> None:
    assert check_plank_holes_against_audit(packs()[pack_id], audits()) == []


def test_hole_flag_and_count_mismatches_are_reported() -> None:
    payload = pack_payload("f2_2024")
    payload["plank"]["holes"][2]["wear_measurement"] = False  # 80 mm hole at X_F 2580: a wear hole in 2025
    issues = check_plank_holes_against_audit(_pack(payload), audits())
    assert issues == [
        "f2_2024:hole.hole_80_xf2580_centre has wear_measurement=False but f2_2025_iss3 sets "
        "used_for_wear_measurement=True"
    ]

    payload = pack_payload("f3_2025")
    del payload["plank"]["holes"][0]
    issues = check_plank_holes_against_audit(_pack(payload), audits())
    assert issues == ["f3_2025: f3_2025_iss5 designates 3 plank holes but the pack matches 2"]

    payload = pack_payload("f2_2024")  # the 2024 Issue 4.1 text checked wear only at the 50 mm holes
    for hole in payload["plank"]["holes"]:
        hole["regulation_ref"] = hole["regulation_ref"].replace("f2_2025_iss3", "f2_2024_iss4_1")
    issues = check_plank_holes_against_audit(_pack(payload), audits())
    assert len(issues) == 3
    assert all("sets used_for_wear_measurement=False" in issue for issue in issues)

    payload = pack_payload("f2_2024")
    payload["plank"]["holes"][0]["regulation_ref"] = "FIA F2 TR 2025 Iss.3 Art. 3.2.2"
    issues = check_plank_holes_against_audit(_pack(payload), audits())
    assert any("hole_80_xf1080_right has no [audit:" in issue for issue in issues)


# ------------------------------------------------------------------------------------------------ findings 11 and 21


@pytest.mark.parametrize("pack_id", PACK_IDS)
def test_assumed_datum_positions_cite_adr_0015(pack_id: str) -> None:
    pack = packs()[pack_id]
    assert check_position_assumptions(pack) == []
    for _, spec in pack.iter_position_parameters():
        if pack_id == "gp2_f2_2018_ref":
            assert spec.status is ParameterStatus.PLACEHOLDER  # no FIA coordinate is converted in this pack
            continue
        assert spec.status is ParameterStatus.ESTIMATED
        assert "ADR-0015" in spec.adr_refs
        assert isinstance(spec.prior, Normal)
        assert spec.prior.sigma >= 0.05


def test_unassumed_placement_in_a_pack_with_holes_is_reported() -> None:
    payload = pack_payload("f3_2025")
    origin = payload["fia_frame"]["xf_origin"]
    for key in ("adr_refs", "regulation_ref", "kb_fact_ids"):
        origin.pop(key)
    origin.update(status="placeholder", provenance_class="placeholder")
    issues = check_position_assumptions(_pack(payload))
    assert issues == [
        "f3_2025:fia_frame.xf_origin_x depends on the assumed FIA X_F / X_R origins but does not cite ADR-0015 "
        "(status estimated, Normal prior with sigma >= 0.05 m)"
    ]
    payload = pack_payload("f2_2024")
    payload["fia_frame"]["xf_origin"]["prior"] = {"kind": "normal", "mu": 0.0, "sigma": 0.01}
    with pytest.raises(ValidationError, match=r"sigma >= 0.05"):
        _pack(payload)


# ------------------------------------------------------------------------------------------------ finding 56


@pytest.mark.parametrize("pack_id", PACK_IDS)
def test_aero_evidence_states_its_ground_condition(pack_id: str) -> None:
    assert check_ground_conditions(packs()[pack_id]) == []


def test_aero_literature_value_without_ground_condition_is_reported() -> None:
    gp2 = packs()["gp2_f2_2018_ref"]
    for _, spec in gp2.iter_parameters():
        if spec.name.startswith("map_"):
            assert spec.ground_condition == "unknown"  # CFD map whose ground simulation the KB does not report
    payload = pack_payload("f2_2024")
    pack_parameter_payload(payload, "floor_geometry", "floor_downforce_share")["ground_condition"] = "not_applicable"
    issues = check_ground_conditions(_pack(payload))
    assert issues == [
        "f2_2024:floor_geometry.floor_downforce_share cites aero evidence ['src-aero-14'] but declares "
        "ground_condition not_applicable; classify it as moving, fixed or unknown"
    ]


# ------------------------------------------------------------------------------------------------ D7, findings 24, 61


@pytest.mark.parametrize("pack_id", STALL_PACK_IDS)
def test_stall_thresholds_are_attached_at_the_reference_attitude_by_construction(pack_id: str) -> None:
    pack = packs()[pack_id]
    assert check_floor_state_construction(pack) == []
    reports = {report.coordinate: report for report in threshold_construction_reports(pack, FAST_MC)}
    assert set(reports) == {StallCoordinate.H_HAT, StallCoordinate.AR}
    gap, area_ratio = reports[StallCoordinate.H_HAT], reports[StallCoordinate.AR]
    for report in (gap, area_ratio):
        assert report.p_stalled_at_reference.value == 0.0
        assert report.margin_support[0] > 0.0
        assert report.p_reference_inside_hysteresis_band is not None
        assert report.p_stalled_at_static_rake_if_rake_is_absolute is not None
    assert (gap.datum, gap.station, gap.reference_parameter) == (
        Datum.REFERENCE_PLANE,
        "front_axle",
        "static_ride_height_front_axle",
    )
    assert "zeta_s0 = -h_s0" in gap.threshold_definition
    assert gap.p_threshold_at_or_below_plank_contact is not None
    assert area_ratio.datum is None
    assert area_ratio.reference_parameter == "tunnel_area_ratio_reference"


def test_legacy_independent_threshold_prior_was_often_stalled_at_rest() -> None:
    rng = np.random.default_rng(11)
    draws = 400_000
    threshold = sample_prior(Uniform(lower=0.002, upper=0.040), draws, rng)
    static_front = sample_prior(Uniform(lower=0.010, upper=0.035), draws, rng)
    stalled = float(np.mean(threshold >= static_front))
    assert stalled == pytest.approx((0.040 - 0.0225) / 0.038, abs=0.005)  # 0.461, M1 review finding 24


@pytest.mark.parametrize("pack_id", STALL_PACK_IDS)
def test_threshold_shift_notes_state_the_height_sign(pack_id: str) -> None:
    pack = packs()[pack_id]
    assert "beta_theta > 0 lowers the stall height" in pack.parameter("rake_shift_gap").notes
    assert "roll raises the stall height" in pack.parameter("roll_shift_gap").notes
    assert "roll lowers the stall threshold" not in pack.parameter("roll_shift_gap").notes


def test_free_or_non_positive_stall_thresholds_are_reported() -> None:
    payload = pack_payload("f2_2024")
    margin = pack_parameter_payload(payload, "hysteresis_priors", "stall_threshold_gap_margin")
    margin.update(name="stall_threshold_gap_height", datum="reference_plane")
    margin.pop("station")
    issues = check_floor_state_construction(_pack(payload))
    assert len(issues) == 1
    assert "stall_threshold_gap_height is a free stall-threshold prior" in issues[0]

    payload = pack_payload("f2_2024")
    margin = pack_parameter_payload(payload, "hysteresis_priors", "stall_threshold_gap_margin")
    margin["prior"] = {"kind": "uniform", "lower": -0.002, "upper": 0.030}
    pack = _pack(payload)
    assert any("must be strictly positive" in issue for issue in check_floor_state_construction(pack))
    summary = audit_pack(pack, kb(), audits(), FAST_MC)
    assert any("leaves a stalled reference attitude with prior probability" in issue for issue in summary.issues)

    payload = pack_payload("f3_2025")
    margin = pack_parameter_payload(payload, "hysteresis_priors", "stall_threshold_gap_margin")
    margin.pop("station")
    margin["datum"] = "reference_plane"
    issues = check_floor_state_construction(_pack(payload))
    assert any("must name the station" in issue for issue in issues)
    assert any("carries no datum" in issue for issue in issues)


# ------------------------------------------------------------------------------------------------ finding 58


def test_designated_holes_lie_on_the_plank_under_the_axle_datum_assumption() -> None:
    f2 = hole_placement_report(packs()["f2_2024"], FAST_MC)
    f3 = hole_placement_report(packs()["f3_2025"], FAST_MC)
    assert f2.min_wheelbase_m == pytest.approx(2.620 + 0.434)
    assert f3.min_wheelbase_m == pytest.approx(2.741 + 0.239)
    for report in (f2, f3):
        assert report.applicable
        assert report.front_edges_clear is True
        assert report.p_all_holes_on_plank is not None
        assert report.p_all_holes_on_plank.value == 1.0
        assert report.adr_refs == ("ADR-0015",)
    for pack_id in ("f1_2022", "f1_2023plus", "gp2_f2_2018_ref"):
        assert not hole_placement_report(packs()[pack_id], FAST_MC).applicable

    payload = pack_payload("f3_2025")
    pack_parameter_payload(payload, "geometry", "wheelbase")["prior"] = {
        "kind": "uniform",
        "lower": 2.70,
        "upper": 3.20,
    }
    widened = _pack(payload)
    report = hole_placement_report(widened, FAST_MC)
    assert report.p_all_holes_on_plank is not None
    probability = report.p_all_holes_on_plank
    assert _within(probability.value, (3.20 - 2.98) / 0.50, probability.mc_standard_error)  # 0.44 on the plank
    summary = audit_pack(widened, kb(), audits(), FAST_MC)
    assert any("wheelbase prior reaches 2.7 m, below the 2.9800 m" in issue for issue in summary.issues)


# ------------------------------------------------------------------------------------------------ finding 60


def test_plank_contact_priors_respect_the_front_plank_load_line() -> None:
    report = plank_load_line_report(packs()["f1_2023plus"], FAST_MC)
    assert report is not None
    assert report.p_compliant.value == 1.0
    assert report.p_dead_band_beyond_line_knee.value == 0.0
    assert report.p_stiffness_below_line_slope.value == 0.0
    for pack_id in ("f1_2022", "f2_2024", "f3_2025", "gp2_f2_2018_ref"):
        assert plank_load_line_report(packs()[pack_id], FAST_MC) is None  # no prior cites Art. 3.15.6

    payload = pack_payload("f1_2023plus")  # the pre-review priors centred on the line
    pack_parameter_payload(payload, "plank", "plank_contact_stiffness")["prior"] = {
        "kind": "loguniform",
        "lower": 5.0e5,
        "upper": 2.0e6,
    }
    pack_parameter_payload(payload, "plank", "plank_contact_dead_band")["prior"] = {
        "kind": "uniform",
        "lower": 0.0005,
        "upper": 0.0015,
    }
    legacy = _pack(payload)
    settings = MonteCarloSettings(draws=400_000)
    report = plank_load_line_report(legacy, settings)
    assert report is not None
    # Compliance needs delta_db <= 1 mm and k_c >= 4000 N / (5 mm - delta_db); with delta_db ~ U(0.5, 1.5) mm and
    # k_c ~ logU(5e5, 2e6) N/m the closed form is the integral of ln((5 - d) / 2) / ln 4 over d in [0.5, 1] mm.
    closed_form = ((4.5 * math.log(2.25) - 4.5) - (4.0 * math.log(2.0) - 4.0)) / math.log(4.0)
    assert _within(report.p_compliant.value, closed_form, report.p_compliant.mc_standard_error)
    assert report.p_dead_band_beyond_line_knee.value == pytest.approx(0.5, abs=0.01)
    assert report.p_stiffness_below_line_slope.value == pytest.approx(0.5, abs=0.01)
    summary = audit_pack(legacy, kb(), audits(), FAST_MC)
    assert any("respect its minimum-resistance line" in issue for issue in summary.issues)


# ------------------------------------------------------------------------------------------------ D10, finding 22


@pytest.mark.parametrize("pack_id", PACK_IDS)
def test_g1_reports_strict_and_inclusive_fractions(pack_id: str) -> None:
    pack = packs()[pack_id]
    completeness = g1_completeness(pack)
    n_catalogue = sum(1 for _ in pack.iter_catalogue_parameters())
    assert completeness.n_parameters == sum(1 for _ in pack.iter_parameters()) + n_catalogue
    for count in (
        completeness.n_with_value_or_prior,
        completeness.n_with_status,
        completeness.n_with_provenance_class,
        completeness.n_with_ground_condition,
    ):
        assert count == completeness.n_parameters
    assert completeness.inclusive_fraction == 1.0
    assert completeness.n_strict_source + completeness.n_placeholder_rationale_only == completeness.n_parameters
    assert completeness.strict_source_fraction == pytest.approx(
        completeness.n_strict_source / completeness.n_parameters
    )
    catalogue_specs = {
        f"catalogue.{catalogue}.{entry}.{spec.name}": spec
        for catalogue, entry, spec in pack.iter_catalogue_parameters()
    }
    for label in completeness.placeholder_rationale_only:
        spec = catalogue_specs.get(label) or pack.find_parameter(label.split(".", 1)[1])
        assert spec is not None, label
        assert spec.status is ParameterStatus.PLACEHOLDER
        assert not spec.has_source


def test_citing_a_source_moves_a_placeholder_into_the_strict_fraction() -> None:
    payload = pack_payload("f2_2024")
    before = g1_completeness(_pack(payload))
    pack_parameter_payload(payload, "geometry", "pitch_centre_height")["kb_fact_ids"] = ["vehicle-23"]
    after = g1_completeness(_pack(payload))
    assert after.n_strict_source == before.n_strict_source + 1
    assert after.n_placeholder_rationale_only == before.n_placeholder_rationale_only - 1
    assert after.inclusive_fraction == before.inclusive_fraction == 1.0


# ------------------------------------------------------------------------------------------------ scenario, finding 24


def test_what_if_reference_attitude_probabilities_match_closed_form() -> None:
    rows = scenario_reference_attitudes(scenarios()["stall_16_22mm"], packs(), FAST_MC)
    by_key = {(row.pack_id, row.variant_id, row.location): row for row in rows}
    assert {row.pack_id for row in rows} == set(STALL_PACK_IDS)
    for pack_id in PRIMARY_PACK_IDS:  # static front RH U(10, 35) mm, plank U(4.5, 5.5) mm
        reference = by_key[(pack_id, "reference_plane", "front_axle")].p_stalled_at_reference
        assert _within(reference.value, 0.006 / 0.025, reference.mc_standard_error)
        plank_bottom = by_key[(pack_id, "plank_bottom", "front_axle")].p_stalled_at_reference
        assert _within(plank_bottom.value, 0.011 / 0.025, plank_bottom.mc_standard_error)
        band = by_key[(pack_id, "reference_plane", "front_axle")].p_inside_band_at_reference
        assert _within(band.value, 0.006 / 0.025, band.mc_standard_error)
    assert by_key[("f2_2024", "reference_plane", "rear_axle")].p_stalled_at_reference.value == 0.0
    assert scenario_reference_attitudes(scenarios()["null_floor"], packs(), FAST_MC) == ()
