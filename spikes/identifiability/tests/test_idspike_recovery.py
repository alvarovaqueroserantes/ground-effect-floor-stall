"""Tests for truth sampling, observation tiers, candidate parameterizations and recovery aggregation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from idspike.common import MM, mcnemar_exact
from idspike.excitation import (
    DT_TRUTH,
    T1,
    T1_NOBIAS,
    T2,
    NoiseStreams,
    build_program,
    decimate_mean,
    observe,
)
from idspike.floor_models import (
    CLASS_GK,
    CLASS_PREISACH,
    CLASS_RELAY,
    CLASSES,
    gaussian_profile_loglik,
    map_least_squares,
)
from idspike.recovery import (
    CANDIDATE_SPECS,
    SEEDS_PER_OTHER_CLASS,
    FitResult,
    FitSettings,
    Job,
    Workspace,
    attachment_trace,
    cross_seeds,
    fit_has_loop,
    fit_streams,
    negative_loglik,
    observation_streams,
    physical_to_unit,
    relay_filtered_negll,
    run_job,
    sample_truth,
    simulate_world,
    truth_has_loop,
    truth_in_candidate_space,
    unit_to_physical,
    upper_branch_survival,
)
from idspike.recovery_report import (
    AMBIGUOUS,
    confusion,
    loop_confusion,
    paired_tier_comparison,
    precision_rates,
    recovery_rates,
    summarize_tier,
)


@pytest.mark.parametrize("cls", CLASSES)
def test_unit_physical_roundtrip(cls: str) -> None:
    specs = CANDIDATE_SPECS[cls]
    u = np.linspace(0.05, 0.95, len(specs))
    theta = unit_to_physical(u, specs)
    assert np.allclose(physical_to_unit(theta, specs), u)
    for s, v in zip(specs, theta, strict=True):
        assert s.lo <= v <= s.hi


@pytest.mark.parametrize("cls", CLASSES)
def test_sample_truth_within_priors(cls: str) -> None:
    rng = np.random.default_rng(4)
    for _ in range(20):
        world = sample_truth(cls, rng)
        assert 0.5 <= world.floor_length <= 1.5
        assert 0.10 <= world.loss <= 0.40
        assert 45.0 <= world.speed_train <= 75.0
        if cls == CLASS_RELAY:
            assert 1e-4 <= world.params["c0"] <= 0.1
            assert 1.0 <= world.params["kappa_env"] <= 100.0
            assert world.params["c_att"] >= world.params["c_sep"]
        if cls == CLASS_PREISACH:
            assert world.weights.sum() == pytest.approx(1.0)
            assert np.all(world.thresholds_r > world.thresholds_s)


def test_program_covers_band_and_segments() -> None:
    rng = np.random.default_rng(5)
    prog = build_program(rng, 60.0)
    assert 60.0 < prog.t[-1] < 100.0
    assert prog.h_program.min() < 8.0 * MM
    assert prog.h_program.max() > 32.0 * MM
    assert set(np.unique(prog.segment).tolist()) == {0, 1, 2, 3}
    assert np.std(prog.roughness) == pytest.approx(0.25 * MM, rel=1e-6)


def test_observation_tiers_rates_and_gap_errors() -> None:
    rng = np.random.default_rng(6)
    world = sample_truth(CLASS_GK, rng)
    prog = build_program(rng, world.speed_train)
    load, _ = simulate_world(world, prog.h_true, world.speed_train, rng)
    obs2 = observe(
        prog, load, T2, speed=world.speed_train, load_scale=world.c_a0, streams=NoiseStreams.from_generator(rng)
    )
    obs1 = observe(
        prog, load, T1, speed=world.speed_train, load_scale=world.c_a0, streams=NoiseStreams.from_generator(rng)
    )
    assert obs2.dt == pytest.approx(1e-3)
    assert obs1.dt == pytest.approx(5e-3)
    assert obs2.gap_error_rms == pytest.approx(0.1 * MM, rel=0.05)
    assert 0.4 * MM < obs1.gap_error_rms < 1.5 * MM  # inside the G4 T1 ride-height limit
    assert obs1.y.shape == obs1.h_drive.shape == obs1.dh.shape
    assert decimate_mean(np.arange(10.0), 5).tolist() == [2.0, 7.0]


def test_relay_hazard_mapping_and_loop_labels() -> None:
    rng = np.random.default_rng(7)
    world = sample_truth(CLASS_RELAY, rng)
    theta = truth_in_candidate_space(world)
    lam_truth = world.params["c0"] * world.params["kappa_env"] * world.speed_train / world.floor_length
    lam_candidate = 10.0 ** theta[4] * world.speed_train / 1.0
    assert lam_candidate == pytest.approx(lam_truth)
    loop, survival = truth_has_loop(world)
    assert survival == pytest.approx(upper_branch_survival(lam_truth, world.params["delta_mm"]))
    assert loop == (survival >= 0.05)
    assert truth_has_loop(sample_truth(CLASS_GK, rng)) == (False, 0.0)
    assert truth_has_loop(sample_truth(CLASS_PREISACH, rng))[0]
    assert math.isclose(upper_branch_survival(0.0, 5.0), 1.0)


def test_oracle_likelihood_beats_misplaced_thresholds() -> None:
    rng = np.random.default_rng(8)
    for cls in CLASSES:
        world = sample_truth(cls, rng)
        prog = build_program(rng, world.speed_train)
        load, _ = simulate_world(world, prog.h_true, world.speed_train, rng)
        obs = observe(
            prog, load, T2, speed=world.speed_train, load_scale=world.c_a0, streams=NoiseStreams.from_generator(rng)
        )
        ws = Workspace.for_obs(obs)
        oracle = truth_in_candidate_space(world)
        shifted = oracle.copy()
        shifted[0] += 4.0
        nll_oracle = negative_loglik(cls, oracle, obs, T2, ws)[0]
        nll_shifted = negative_loglik(cls, shifted, obs, T2, ws)[0]
        assert math.isfinite(nll_oracle)
        assert nll_oracle < nll_shifted


def test_fit_has_loop_rules() -> None:
    def fit(cls: str, theta: list[float]) -> FitResult:
        return FitResult(cls, np.asarray(theta), np.zeros(4), 0.01, 0.0, 0.0, 0, [], 0.0)

    assert not fit_has_loop(fit(CLASS_GK, [15.0, 1.0, 2.0, 1.0]), 60.0)[0]
    assert fit_has_loop(fit(CLASS_PREISACH, [15.0, 5.0, 1.0, 2.0, 1.5]), 60.0)[0]
    assert not fit_has_loop(fit(CLASS_PREISACH, [15.0, 0.5, 1.0, 2.0, 1.5]), 60.0)[0]
    assert fit_has_loop(fit(CLASS_RELAY, [15.0, 5.0, 2.0, 1.5, -4.0]), 60.0)[0]
    assert not fit_has_loop(fit(CLASS_RELAY, [15.0, 5.0, 2.0, 1.5, 0.0]), 60.0)[0]


def _fake_record(truth: str, rep: int, bic: str, heldout: str) -> dict[str, Any]:
    fits = {
        c: {"params": {"h_c_mm": 15.0, "h_s_mm": 15.0, "delta_mm": 5.0, "spread_mm": 1.0}, "n_evals": 100}
        for c in CLASSES
    }
    return {
        "truth_class": truth,
        "replicate": rep,
        "truth": {"h_c_mm": 15.0, "h_s_mm": 15.0, "delta_mm": 5.0, "spread_mm": 1.0},
        "truth_loop": truth != CLASS_GK,
        "truth_upper_branch_survival": 1.0,
        "truth_diagnostics_train": {"expected_hazard_stalls": 0.1},
        "tiers": {
            "T2": {
                "selected_bic": bic,
                "selected_heldout": heldout,
                "bic_margin": 10.0,
                "heldout_relative_margin": 0.1,
                "delta_bic_true_minus_best_other": -10.0 if bic == truth else 10.0,
                "optimizer_shortfall": -1.0,
                "fit_loop": {c: {"loop": c != CLASS_GK, "upper_branch_survival": 1.0} for c in CLASSES},
                "fits": {c: fits[c] | {"seconds": 1.0} for c in CLASSES},
                "gap_error_rms_mm": 0.1,
            }
        },
    }


def test_confusion_and_recovery_aggregation() -> None:
    records = [
        _fake_record(CLASS_GK, 0, CLASS_GK, CLASS_GK),
        _fake_record(CLASS_GK, 1, CLASS_RELAY, CLASS_GK),
        _fake_record(CLASS_RELAY, 0, CLASS_RELAY, CLASS_RELAY),
        _fake_record(CLASS_PREISACH, 0, CLASS_RELAY, CLASS_RELAY),
    ]
    table = confusion(records, "T2", "bic")
    assert table[CLASS_GK][CLASS_GK] == 1
    assert table[CLASS_GK][CLASS_RELAY] == 1
    rates = recovery_rates(table)
    assert rates["pooled"]["hits"] == 2
    assert rates["pooled"]["n"] == 4
    consensus = confusion(records, "T2", "consensus")
    assert consensus[CLASS_GK][AMBIGUOUS] == 1
    loops = loop_confusion(records, "T2")
    assert loops["n"] == 4
    summary = summarize_tier(records, "T2")
    assert summary["n_replicates"] == 4
    assert len(summary["misclassifications_bic"]) == 2
    assert "narrow_spread_preisach_equals_relay" in summary["failure_tag_counts_bic"]


def test_t1_nobias_is_the_paired_t1_record_without_the_bias() -> None:
    """Same keys give identical white gap noise and load noise; only the OU bias separates T1 from T1_nobias."""
    rng = np.random.default_rng(12)
    world = sample_truth(CLASS_PREISACH, rng)
    prog = build_program(rng, world.speed_train)
    load, _ = simulate_world(world, prog.h_true, world.speed_train, rng)
    job = Job(CLASS_PREISACH, 3, ("T1", "T1_nobias"), seed=99)
    kwargs: dict[str, Any] = {"speed": world.speed_train, "load_scale": world.c_a0}
    obs_bias = observe(prog, load, T1, streams=observation_streams(job, 2, T1, 0), **kwargs)
    obs_nobias = observe(prog, load, T1_NOBIAS, streams=observation_streams(job, 2, T1_NOBIAS, 0), **kwargs)
    obs_test = observe(prog, load, T1, streams=observation_streams(job, 2, T1, 1), **kwargs)
    assert np.array_equal(obs_bias.y, obs_nobias.y)
    assert not np.array_equal(obs_bias.y, obs_test.y)  # training and held-out records use different streams
    bias = obs_bias.h_obs - obs_nobias.h_obs
    assert 0.2 * MM < float(np.std(bias)) < 2.0 * MM
    assert abs(float(np.corrcoef(bias[:-1], bias[1:])[0, 1])) > 0.95  # slow OU bias, not white noise
    t2_draw = observe(prog, load, T2, streams=observation_streams(job, 2, T2, 0), **kwargs)
    assert not np.array_equal(t2_draw.y[: obs_bias.y.shape[0]], obs_bias.y)
    for cls, gen in fit_streams(job, 2, T1).items():
        assert gen.random() == fit_streams(job, 2, T1_NOBIAS)[cls].random()


def test_cross_seeds_are_symmetric_across_classes() -> None:
    thetas = {
        CLASS_GK: np.array([16.0, 1.0, 2.0, 1.0]),
        CLASS_RELAY: np.array([15.0, 4.0, 2.0, 1.5, -2.0]),
        CLASS_PREISACH: np.array([15.0, 4.0, 1.0, 2.0, 1.5]),
    }
    fits = {c: FitResult(c, th, np.zeros(4), 0.01, 0.0, 0.0, 0, [], 0.0) for c, th in thetas.items()}
    for target in CLASSES:
        others = {c: f for c, f in fits.items() if c != target}
        seeds = cross_seeds(target, others)
        assert len(seeds) == SEEDS_PER_OTHER_CLASS * len(others)
        assert all(s.shape == (len(CANDIDATE_SPECS[target]),) for s in seeds)
        for other in others:
            single = cross_seeds(target, {other: fits[other]})
            assert len(single) == SEEDS_PER_OTHER_CLASS


def test_every_class_uses_the_same_open_loop_likelihood() -> None:
    """negative_loglik is the profiled Gaussian likelihood of the open-loop trace for every class, relay included."""
    rng = np.random.default_rng(13)
    for cls in CLASSES:
        world = sample_truth(cls, rng)
        prog = build_program(rng, world.speed_train)
        load, _ = simulate_world(world, prog.h_true, world.speed_train, rng)
        obs = observe(
            prog, load, T1, speed=world.speed_train, load_scale=world.c_a0, streams=NoiseStreams.from_generator(rng)
        )
        ws = Workspace.for_obs(obs)
        theta = truth_in_candidate_space(world)
        x = attachment_trace(cls, theta, obs, T1, ws).copy()
        _, rss = map_least_squares(obs.y, obs.dh, x)
        expected = -gaussian_profile_loglik(rss, obs.y.shape[0])
        assert negative_loglik(cls, theta, obs, T1, ws)[0] == pytest.approx(expected, rel=1e-12)


def test_relay_filter_diagnostic_gets_a_closed_loop_bonus() -> None:
    """The superseded relay filter scores a hazard-active relay record far better than the open-loop likelihood."""
    rng = np.random.default_rng(14)
    world = sample_truth(CLASS_RELAY, rng)
    world.params["c0"], world.params["kappa_env"] = 0.05, 30.0  # hazard stalls expressed in the record
    prog = build_program(rng, world.speed_train)
    load, _ = simulate_world(world, prog.h_true, world.speed_train, rng)
    obs = observe(
        prog, load, T1, speed=world.speed_train, load_scale=world.c_a0, streams=NoiseStreams.from_generator(rng)
    )
    ws = Workspace.for_obs(obs)
    theta = truth_in_candidate_space(world)
    open_loop = negative_loglik(CLASS_RELAY, theta, obs, T1, ws)[0]
    filtered = relay_filtered_negll(theta, obs, T1, ws, em_iterations=10, em_tol=0.05)
    assert math.isfinite(filtered)
    assert filtered < open_loop - 10.0


def test_precision_and_paired_mcnemar() -> None:
    table = {
        CLASS_GK: {CLASS_GK: 8, CLASS_RELAY: 2, CLASS_PREISACH: 0},
        CLASS_RELAY: {CLASS_GK: 0, CLASS_RELAY: 10, CLASS_PREISACH: 0},
        CLASS_PREISACH: {CLASS_GK: 0, CLASS_RELAY: 1, CLASS_PREISACH: 9},
    }
    prec = precision_rates(table)
    assert prec[CLASS_RELAY]["hits"] == 10
    assert prec[CLASS_RELAY]["selected"] == 13
    assert prec[CLASS_GK]["rate"] == pytest.approx(1.0)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == pytest.approx(1.0)
    assert mcnemar_exact(0, 0) == 1.0
    records = []
    for rep_idx in range(6):
        rec = _fake_record(CLASS_GK, rep_idx, CLASS_GK, CLASS_GK)
        nobias = dict(rec["tiers"]["T2"])
        wrong_at_t1 = rep_idx < 4
        rec["tiers"] = {
            "T1": dict(rec["tiers"]["T2"]) | {"selected_bic": CLASS_RELAY if wrong_at_t1 else CLASS_GK},
            "T1_nobias": nobias,
        }
        records.append(rec)
    paired = paired_tier_comparison(records, "T1", "T1_nobias", "bic")
    pooled = paired["pooled"]
    assert pooled["n_pairs"] == 6
    assert pooled["only_b_correct"] == 4
    assert pooled["both_correct"] == 2
    assert pooled["mcnemar_exact_p_two_sided"] == pytest.approx(0.125)
    assert len(pooled["discordant_replicates"]) == 4
    assert paired[CLASS_RELAY]["n_pairs"] == 0


@pytest.mark.slow
def test_run_job_end_to_end_small_budget() -> None:
    settings = FitSettings(n_screen=8, n_starts=1, maxfev=60, polish_maxfev=20, refine_maxfev=20)
    record = run_job(Job(CLASS_RELAY, 0, ("T1", "T1_nobias"), seed=123, settings=settings))
    tier = record["tiers"]["T1"]
    assert tier["selected_bic"] in CLASSES
    assert all(math.isfinite(f["bic"]) for f in tier["fits"].values())
    assert {tuple(f["cross_seeds_per_pass"]) for f in tier["fits"].values()} == {(0, 2 * SEEDS_PER_OTHER_CLASS)}
    assert {tuple(f["starts_per_pass"]) for f in tier["fits"].values()} == {(1, 1 + 2 * SEEDS_PER_OTHER_CLASS)}
    assert {f["likelihood"] for f in tier["fits"].values()} == {"open_loop_gaussian_profile"}
    assert math.isfinite(tier["diagnostic_relay_filtered_negll_at_fit"])
    assert record["duration_train_s"] > 60.0
    assert pytest.approx(5e-4) == DT_TRUTH
