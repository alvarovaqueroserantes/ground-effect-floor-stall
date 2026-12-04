"""Tests for helper functions of the runner scripts (no GPU, no WSL, no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from cfd_smoke.artifacts import GENERATED_LICENCE, LEGACY_OPENFOAM_TUTORIAL_LICENCE, OPENFOAM_TUTORIAL_LICENCE

from adtfs.core.provenance import ProvenanceRecord, sidecar_path, write_sidecar

LANE = Path(__file__).resolve().parents[1]


def load(relative: str) -> ModuleType:
    path = LANE / relative
    spec = importlib.util.spec_from_file_location(f"cfd_smoke_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_xlb_plan_parsing_assigns_unique_keys() -> None:
    module = load("scripts/run_xlb_wsl.py")
    plan = module.parse_plan(["warp:default:echo", "jax:default", "jax:default", "jax:deterministic"])
    assert [p["key"] for p in plan] == [
        "warp_default_echo_run0",
        "jax_default_run0",
        "jax_default_run1",
        "jax_deterministic_run0",
    ]
    assert plan[0]["echo_run"]
    assert not plan[1]["echo_run"]
    with pytest.raises(ValueError, match="bad plan entry"):
        module.parse_plan(["cuda:default"])
    with pytest.raises(ValueError, match="options"):
        module.parse_plan(["jax:default:verbose"])
    cpu = module.parse_plan(["warp:cpu:n33:s100000", "jax:cpu:echo:n33"], 129, 200_000)
    assert [(p["key"], p["n"], p["echo_run"], p["max_steps"]) for p in cpu] == [
        ("warp_cpu_n33_run0", 33, False, 100_000),
        ("jax_cpu_n33_echo_run0", 33, True, 200_000),
    ]
    assert module.device_of(cpu[0]) == "cpu"
    extended = module.parse_plan(["jax:default", "jax:tf32off"], 129, 200_000, plan)
    assert [p["key"] for p in extended] == ["jax_default_run2", "jax_tf32off_run0"]
    assert module.is_echo_run({"group": "jax_default_echo", "echo": {"enabled": True}})
    assert not module.is_echo_run({"group": "jax_default", "echo": {"enabled": False}})
    assert not module.is_echo_run({"group": "jax_default_echo", "echo_run": False})


def test_comparison_basis() -> None:
    module = load("scripts/run_xlb_wsl.py")
    assert module.comparison_basis({"convergence": {"converged": True}}) == "criterion"
    floor = {"convergence": {"converged": False, "stop_reason": "max_steps", "final_residual": 3e-9}}
    assert module.comparison_basis(floor) == "float32_residual_floor"
    assert module.comparison_basis({**floor, "echo_run": True}) == "unusable"
    assert module.comparison_basis({**floor, "echo": {"enabled": False}, "group": "warp_default"}) == (
        "float32_residual_floor"
    )
    wall = {"convergence": {"converged": False, "stop_reason": "max_wall_s", "final_residual": 3e-9}}
    assert module.comparison_basis(wall) == "unusable"
    high = {"convergence": {"converged": False, "stop_reason": "max_steps", "final_residual": 5e-8}}
    assert module.comparison_basis(high) == "unusable"


def fields(scale: float) -> dict[str, Any]:
    ux = np.zeros((5, 5))
    ux[2, 1] = -0.01 * scale
    return {"rho": np.ones((5, 5)), "ux": ux, "uy": np.zeros((5, 5))}


def test_xlb_steady_comparison(tmp_path: Path) -> None:
    module = load("scripts/run_xlb_wsl.py")
    files = {}
    for key, scale in (("warp_default_run0", 1.0), ("jax_default_run0", 1.0), ("jax_default_run1", 1.1)):
        path = tmp_path / f"{key}.npz"
        np.savez(path, **fields(scale))
        files[key] = str(path)

    def run(key: str, backend: str, u_min: float) -> dict[str, Any]:
        return {
            "key": key,
            "backend": backend,
            "variant": "default",
            "n": 129,
            "group": key.rsplit("_", 1)[0],
            "fields_file": files[key],
            "convergence": {"converged": True},
            "fields": {"centreline_u_min_over_u_lid_nodes": u_min, "centreline_argmin_node": 1},
            "phases": {"total_steps": 1000},
        }

    runs = [
        run("warp_default_run0", "warp", -0.2),
        run("jax_default_run0", "jax", -0.2),
        run("jax_default_run1", "jax", -0.22),
    ]
    result = module.compare(runs, 0.05)
    assert result["reference_runs"] == {"gpu_n129": "warp_default_run0"}
    jax = result["repeatability"]["jax_default"]
    assert jax["pairs"][0]["max_abs_dux_over_u_lid"] == pytest.approx(0.001 / 0.05)
    assert not jax["pairs"][0]["bit_identical"]
    cross = {tuple(c["runs"]): c for c in result["jax_versus_warp"]}
    same = cross[("jax_default_run0", "warp_default_run0")]
    assert same["max_abs_dux_over_u_lid"] == 0.0
    assert same["centreline_u_min_relative_gap"] == 0.0
    assert cross[("jax_default_run1", "warp_default_run0")]["centreline_u_min_relative_gap"] == pytest.approx(0.1)


def test_licence_classification_in_the_wsl_inventory() -> None:
    module = load("wsl/licence_inventory.py")
    assert module.classify(["LicenseRef-NVIDIA-Proprietary"]) == "proprietary"
    assert module.classify(["", "NVIDIA Proprietary Software", "License :: Other/Proprietary License"]) == "proprietary"
    assert module.classify(["MPL-2.0"]) == "weak_copyleft"
    assert module.classify(["LGPL-2.1-or-later"]) == "weak_copyleft"
    assert module.classify(["GPL-3.0-only"]) == "copyleft"
    assert module.classify(["BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0"]) == "permissive"
    assert module.classify(["", ""]) == "unknown"
    mentions = {
        m.group(1) for m in module.BUNDLED_MENTION.finditer("GPL-3.0-or-later WITH GCC-exception-3.1; LGPL-2.1")
    }
    assert "GPL-3.0-or-later WITH GCC-exception-3.1" in mentions
    assert "LGPL-2.1" in mentions


def test_relabel_legacy_sidecars_rewrites_only_verified_legacy_records(tmp_path: Path) -> None:
    module = load("scripts/run_licence_inventory.py")
    commit = "813fc1b7ccb4e4f7b243b3053b0ae4ac24bb7fe6"
    legacy = tmp_path / "a.csv"
    legacy.write_text("x", encoding="utf-8")
    write_sidecar(legacy, source_url=f"generated:spikes/cfd_smoke/scripts/a.py@{commit}", licence=GENERATED_LICENCE)
    tutorial = tmp_path / "controlDict"
    tutorial.write_text("endTime 0.5;", encoding="utf-8")
    write_sidecar(tutorial, source_url="docker://image/tutorial", licence=LEGACY_OPENFOAM_TUTORIAL_LICENCE)
    tampered = tmp_path / "b.csv"
    tampered.write_text("y", encoding="utf-8")
    write_sidecar(tampered, source_url=f"generated:spikes/cfd_smoke/scripts/b.py@{commit}", licence=GENERATED_LICENCE)
    tampered.write_text("changed", encoding="utf-8")
    current = tmp_path / "c.csv"
    current.write_text("z", encoding="utf-8")
    write_sidecar(current, source_url="generated:x.py@sha256:ab", licence=GENERATED_LICENCE)

    summary = module.relabel_legacy_sidecars(tmp_path)
    assert summary["relabelled"] == 2
    assert summary["unchanged"] == 1
    assert summary["not_relabelled_hash_mismatch_or_missing"] == [str(tampered)]

    def load_record(path: Path) -> ProvenanceRecord:
        return ProvenanceRecord.model_validate(json.loads(sidecar_path(path).read_text(encoding="utf-8")))

    assert load_record(legacy).source_url.endswith("@unrecorded-version")
    assert load_record(tutorial).licence == OPENFOAM_TUTORIAL_LICENCE
    assert load_record(tampered).source_url.endswith(commit)


def ghia_run(n: int, value: float) -> dict[str, Any]:
    return {
        "case": {"n": n},
        "ghia_re100": {"u_at_tabulated_y": value, "diagnostic_spline_minimum": {"u": value - 1e-4}},
        "horizontal_centreline": {"v_max": 0.18 - 1.0 / n, "v_min": -0.25 + 1.0 / n},
    }


def test_series_analysis_extrapolates_with_the_observed_order() -> None:
    module = load("scripts/run_warp_cavity.py")
    limit, slope = -0.2139, 0.35
    runs = [ghia_run(n, limit + slope / n) for n in (513, 65, 257, 129)]
    analysis = module.series_analysis(runs, {})
    assert analysis["sizes"] == [65, 129, 257, 513]
    last = analysis["triplets"]["u_at_tabulated_y"][-1]
    assert last["behaviour"] == "monotone"
    assert last["order"] == pytest.approx(1.0, rel=1e-9)
    best = analysis["best_estimate_u_at_tabulated_y"]
    assert best["kind"] == "extrapolated_with_observed_order"
    assert best["value"] == pytest.approx(limit, abs=1e-12)
    assert best["rel_error_vs_cfd_11"] == pytest.approx((limit + 0.21090) / 0.21090)
    oscillating = [ghia_run(65, -0.2140), ghia_run(129, -0.2139), ghia_run(257, -0.2140)]
    fallback = module.series_analysis(oscillating, {})["best_estimate_u_at_tabulated_y"]
    assert fallback["kind"].startswith("finest_grid_value")
    assert fallback["value"] == -0.2140


def test_summarize_throughput_separates_clean_repeats() -> None:
    module = load("scripts/run_warp_cavity.py")

    def repeat(mlups: float, clean: bool) -> dict[str, Any]:
        flags = [] if clean else ["clock_event_reasons:SwPowerCap"]
        return {
            "n": 257,
            "cuda_graph": True,
            "mlups_stepping": mlups,
            "contamination": {
                "clean": clean,
                "flags": flags,
                "cpu_percent_process_mean": 90.0,
                "cpu_percent_total_mean": 12.0,
            },
        }

    summary = module.summarize_throughput([repeat(3000.0, True), repeat(2000.0, False), repeat(2800.0, True)])
    (entry,) = summary
    assert entry["repeats"] == 3
    assert entry["clean_repeats"] == 2
    assert entry["mlups_all"]["median"] == 2800.0
    assert entry["mlups_clean"]["median"] == 2900.0
    assert entry["million_population_updates_per_s_median_all"] == pytest.approx(2800.0 * 9)
    assert entry["d3q19_equivalent_mlups_median_all"] == pytest.approx(2800.0 * 9 / 19)
    assert entry["flags_seen"] == ["clock_event_reasons:SwPowerCap"]


def test_xlb_tail_statistics() -> None:
    module = load("scripts/analyze_xlb_runs.py")
    checks = [
        {
            "step": 2000 * (i + 1),
            "residual": None if i == 0 else 1e-6 * (i % 3 + 1),
            "centreline_u_min_over_u_lid_nodes": -0.2 - 0.001 * (i % 2),
            "centreline_argmin_node": 58 + i % 2,
        }
        for i in range(30)
    ]
    stats = module.tail_statistics(
        {"convergence": {"checks": checks}, "echo": {"lid_row_mean_ux_over_u_lid": 1.0}}, tail=25
    )
    assert stats["checks_in_tail"] == 25
    assert stats["first_step"] == 12000
    assert stats["residual_min"] == pytest.approx(1e-6)
    assert stats["residual_max"] == pytest.approx(3e-6)
    assert stats["u_min_range"] == pytest.approx(0.001)
    assert stats["argmin_nodes"] == [58, 59]
    assert stats["lid_row_mean_ux_over_u_lid"] == 1.0
    assert module.tail_statistics({})["checks_in_tail"] == 0
