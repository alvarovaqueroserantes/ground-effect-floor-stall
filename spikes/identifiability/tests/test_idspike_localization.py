"""Tests for the synthetic circuit, drive simulation and particle-filter localization."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from idspike.common import G0, mean_interval
from idspike.localization import (
    FilterSpec,
    _wrap,
    curvature_map_from_laps,
    exact_curvature_map,
    localize,
    map_s_offsets,
)
from idspike.track import A_LAT_MAX, DriveSpec, build_track, periodic_interp, simulate_drive
from run_gps_free_localization import (
    bracketed_root_search,
    convergence_distribution,
    distance_to_next_corner,
)


@pytest.fixture(scope="module")
def track():  # type: ignore[no-untyped-def]
    return build_track()


def test_track_is_closed_realistic_and_simple(track) -> None:  # type: ignore[no-untyped-def]
    assert 4000.0 <= track.length <= 5000.0
    assert abs(track.heading_closure_rad) < 1e-9
    assert track.closure_error_m < 1.0
    assert track.self_intersections == 0
    assert track.min_radius_m > 15.0
    assert np.min(track.straight_lengths) >= 50.0 - 1e-6
    assert float(np.sum(track.kappa) * (track.s[1] - track.s[0])) == pytest.approx(2.0 * np.pi, abs=1e-9)
    assert np.max(np.abs(track.v_ref**2 * track.kappa)) <= A_LAT_MAX * (1.0 + 1e-9)
    assert np.ptp(track.z) == pytest.approx(41.0)
    assert np.max(np.abs(track.grade)) <= 0.10 + 1e-9


def test_periodic_helpers() -> None:
    field = np.array([0.0, 1.0, 2.0, 3.0])
    assert periodic_interp(field, 4.5, 1.0) == pytest.approx(0.5)
    assert periodic_interp(field, -0.5, 1.0) == pytest.approx(1.5)
    assert _wrap(4690.0, 4700.0) == pytest.approx(-10.0)
    assert _wrap(10.0, 4700.0) == pytest.approx(10.0)


def test_drive_beacons_and_sensor_bias(track) -> None:  # type: ignore[no-untyped-def]
    spec = DriveSpec(laps=2)
    drive = simulate_drive(track, spec, np.random.default_rng(9), 0.01)
    assert drive.beacon_times.shape[0] == 2
    assert np.all(np.diff(drive.s_true) > 0.0)
    assert np.all(np.diff(drive.t) > 0.0)
    travelled = drive.s_true[-1] - drive.s_true[0]
    odometry = float(np.sum(drive.v_ws) * (drive.t[1] - drive.t[0]))
    assert odometry / travelled == pytest.approx(1.01, abs=0.004)
    assert np.max(np.abs(drive.a_y)) < 4.0 * G0


def test_map_matching_and_beacons_localize_to_metres(track) -> None:  # type: ignore[no-untyped-def]
    spec = DriveSpec(laps=3)
    drive = simulate_drive(track, spec, np.random.default_rng(10), -0.01)
    fspec = replace(FilterSpec(), n_particles=500)
    mask = np.ones(drive.beacon_times.shape[0], dtype=bool)
    with_mm = localize(
        track, drive, fspec, use_map_matching=True, beacon_mask=mask, init_uniform=False, init_s=spec.start_s, seed=1
    )
    without_mm = localize(
        track, drive, fspec, use_map_matching=False, beacon_mask=mask, init_uniform=False, init_s=spec.start_s, seed=1
    )
    assert np.median(np.abs(with_mm.error)) < 3.0
    assert np.quantile(np.abs(without_mm.error), 0.95) > np.quantile(np.abs(with_mm.error), 0.95)
    assert with_mm.e_mean[-1] == pytest.approx(0.01, abs=0.005)  # filter scale state compensates the -1 % radius


def test_beacon_reset_recovers_from_a_wrong_start(track) -> None:  # type: ignore[no-untyped-def]
    spec = DriveSpec(laps=2)
    drive = simulate_drive(track, spec, np.random.default_rng(11), 0.0)
    fspec = replace(FilterSpec(), n_particles=300, init_s_sd=1.0, init_e_sd=0.001)
    mask = np.ones(drive.beacon_times.shape[0], dtype=bool)
    run = localize(
        track,
        drive,
        fspec,
        use_map_matching=False,
        beacon_mask=mask,
        init_uniform=False,
        init_s=spec.start_s + 300.0,
        seed=2,
    )
    assert run.beacon_resets >= 1
    after = run.t > drive.beacon_times[0] + 1.0
    assert np.median(np.abs(run.error[after])) < 5.0


def test_heldout_layout_is_a_different_valid_circuit(track) -> None:  # type: ignore[no-untyped-def]
    other = build_track("B")
    assert other.layout == "B"
    assert other.corners != track.corners or other.length != pytest.approx(track.length)
    assert abs(other.heading_closure_rad) < 1e-9
    assert other.closure_error_m < 1.0
    assert other.self_intersections == 0
    assert float(np.sum(other.kappa) * (other.s[1] - other.s[0])) == pytest.approx(2.0 * np.pi, abs=1e-9)
    assert np.std(other.crossfall) == pytest.approx(0.02, rel=1e-6)
    assert np.array_equal(build_track("A").crossfall, track.crossfall)  # crossfall belongs to the track


def test_map_from_noisy_laps_tracks_truth_without_using_it(track) -> None:  # type: ignore[no-untyped-def]
    drive = simulate_drive(track, DriveSpec(laps=3), np.random.default_rng(21), 0.01)
    cmap = curvature_map_from_laps(track, drive)
    assert cmap.laps_used == 2
    assert cmap.kappa.shape == track.kappa.shape
    assert cmap.diagnostics["correlation_with_truth"] > 0.98
    assert 0.0 < cmap.diagnostics["rms_ay_equivalent_error_mps2"] < 3.0
    assert np.isfinite(cmap.diagnostics["windowed_s_offset_p95_abs_m"])
    assert np.all(map_s_offsets(track.kappa, track) == 0.0)
    shifted = np.roll(track.kappa, 3)  # feature moved to larger s by 3 m
    assert np.median(map_s_offsets(shifted, track)) == pytest.approx(3.0)
    assert np.array_equal(exact_curvature_map(track).kappa, track.kappa)


def test_localize_uses_the_given_map(track) -> None:  # type: ignore[no-untyped-def]
    spec = DriveSpec(laps=2)
    drive = simulate_drive(track, spec, np.random.default_rng(22), 0.0)
    fspec = replace(FilterSpec(), n_particles=300)
    mask = np.ones(drive.beacon_times.shape[0], dtype=bool)
    kwargs: dict[str, Any] = {"use_map_matching": True, "beacon_mask": mask, "init_uniform": False, "seed": 3}
    default = localize(track, drive, fspec, init_s=spec.start_s, **kwargs)
    exact = localize(track, drive, fspec, init_s=spec.start_s, curvature_map=exact_curvature_map(track), **kwargs)
    assert np.array_equal(default.error, exact.error)
    wrong = replace(exact_curvature_map(track), kappa=np.roll(track.kappa, 40))
    shifted = localize(track, drive, fspec, init_s=spec.start_s, curvature_map=wrong, **kwargs)
    assert np.median(np.abs(shifted.error)) > np.median(np.abs(default.error))


def test_bracketed_root_search_extends_and_refines() -> None:
    root = 1.7e-3
    calls: list[list[float]] = []

    def evaluate(values: list[float]) -> dict[float, dict[str, Any]]:
        calls.append(values)
        return {v: {"q": v, "coverage_gap": 0.1 * np.log(v / root), "variants": {}} for v in values}

    result = bracketed_root_search(evaluate, (1e-2, 3e-2), increasing=True, limits=(1e-6, 1.0))
    assert result["bracketed"]
    assert result["grid_extensions"] >= 2
    lo, hi = result["final_bracket"]
    assert lo < root < hi
    assert hi / lo < 1.5
    assert result["gap_monotone_in_parameter"]
    assert abs(np.log(result["chosen"] / root)) < np.log(1.5)

    def evaluate_decreasing(values: list[float]) -> dict[float, dict[str, Any]]:
        return {v: {"g": v, "coverage_gap": -0.2 * np.log(v / 0.4), "variants": {}} for v in values}

    result = bracketed_root_search(evaluate_decreasing, (0.1, 0.2), increasing=False, limits=(0.005, 20.0))
    assert result["bracketed"]
    assert result["final_bracket"][0] < 0.4 < result["final_bracket"][1]


def test_convergence_summaries_and_corner_distance(track) -> None:  # type: ignore[no-untyped-def]
    dist = convergence_distribution(np.array([2.0, 4.0, np.nan, 12.0]))
    assert dist["not_converged"] == 1
    assert dist["p_converged_by_t"]["5s"] == pytest.approx(0.5)
    assert dist["p_converged_by_t"]["120s"] == pytest.approx(0.75)
    assert dist["quantiles_s"]["max"] == pytest.approx(12.0)
    assert distance_to_next_corner(track, 0.0) > 100.0  # the start line is on the main straight
    ci = mean_interval(np.array([0.8, 0.9, 1.0]))
    assert ci["mean"] == pytest.approx(0.9)
    assert ci["ci95_lo"] < 0.9 < ci["ci95_hi"]
