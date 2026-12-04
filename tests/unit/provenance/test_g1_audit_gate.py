from __future__ import annotations

import hashlib
from typing import Any

import pytest
from benchmarks import cpu_sets
from validation.gates import g1_audit


def _acgym_report() -> dict[str, Any]:
    return {
        "recommendation": {
            "decision": "proceed",
            "criteria": dict.fromkeys(g1_audit.REQUIRED_ACGYM_CRITERIA, True),
        },
        "downloads": {
            "all_present_verified": True,
            "planned_files": 114,
            "present_files": 114,
            "sidecars_with_final_host_field": 114,
            "final_host_consistent_with_recorded_chain": 114,
            "hosts_outside_docs_allowlist": {},
            "request_urls_outside_docs_allowlist": [],
            "redirect_only_host_violations": 0,
            "pickle_files_on_disk": [],
        },
        "channels": {"concepts": {"suspension_travel": {"complete": True}}},
        "axis_conventions": {"native_ac": "Y-up", "acti_ld_export": "Z-up"},
        "ride_height_dependence": {"suspension_travel": {}, "loaded_radius": {}},
    }


def _packs_report() -> dict[str, Any]:
    def pack_row(pack_id: str, floor_state: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pack_id": pack_id,
            "g1_complete_fraction": 1.0,
            "g1_strict_source_fraction": 0.6,
            "g1": {
                "n_parameters": 10,
                "n_with_value_or_prior": 10,
                "n_with_status": 10,
                "n_with_provenance_class": 10,
                "n_with_ground_condition": 10,
                "n_strict_source": 6,
                "n_placeholder_rationale_only": 4,
                "strict_source_fraction": 0.6,
                "inclusive_fraction": 1.0,
            },
            "issues": [],
            "floor_state": floor_state,
        }

    return {
        "passed": True,
        "g1_pack_criterion": {
            "passed": True,
            "inclusive_fraction": dict.fromkeys(g1_audit.REQUIRED_PACKS, 1.0),
            "strict_source_fraction": dict.fromkeys(g1_audit.REQUIRED_PACKS, 0.6),
        },
        "packs": [
            pack_row(
                pack_id,
                [
                    {
                        "margin_parameter": margin,
                        "p_stalled_at_reference": {"value": 0.0, "n_samples": 1_000},
                    }
                    for margin in g1_audit.REQUIRED_STALL_MARGINS
                ],
            )
            for pack_id in g1_audit.REQUIRED_FLOOR_STATE_PACKS
        ]
        + [pack_row("gp2_f2_2018_ref", [])],
    }


def _fastf1_report(circuit_ids: list[str] | None = None) -> dict[str, Any]:
    names = circuit_ids or ["Catalunya", "Monza", "Spa-Francorchamps", "Spielberg"]
    return {
        "g1_fastf1": {
            "passed": True,
            "completeness_definition": "shared_feed_grid",
            "circuits_passing_completeness": 4,
            "circuits": [
                {
                    "circuit": name,
                    "n_clean_laps": 10,
                    "n_passing_clean_laps": 10,
                    "completeness_passed": True,
                    "unit_ratio_passed": True,
                    "offset_estimated": True,
                    "passed": True,
                }
                for name in names
            ],
        }
    }


def _valid_source_manifest(file_hash: str = "a" * 64) -> dict[str, Any]:
    files = [{"path": "benchmarks/spikes/imm_kernel.py", "sha256": file_hash}]
    combined = hashlib.sha256("\n".join(f"{row['path']} {row['sha256']}" for row in files).encode()).hexdigest()
    return {
        "generator": "test",
        "git_head": "abcdef0123456789",
        "files": files,
        "files_combined_sha256": combined,
    }


def _imm_latency_report(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "complete",
        "verdict": {"evidence_clean": True, "nominal_prototype_tick": {"meets_p99_le_250_us": True}},
        "source_manifest": manifest,
        "source_manifest_check_at_end": {
            "unchanged": True,
            "changed": [],
            "added": [],
            "removed": [],
            "files_combined_sha256_end": manifest["files_combined_sha256"],
        },
    }


def _licences_report() -> dict[str, Any]:
    return {
        "summary": {
            "g1_licence_register_complete": True,
            "questions_total": 23,
            "question_status_counts": {"closed": 12, "carried": 11, "action_pending": 0},
            "action_pending": {},
            "every_question_has_closure_or_carry_entry": True,
            "inventory_exists": True,
            "environments_failed": {},
        },
        "checks": {name: {"passed": True} for name in g1_audit.REQUIRED_LICENCE_CHECKS},
    }


def _cfd_smoke_report() -> dict[str, Any]:
    return {
        "summary": {"xlb_wsl2": "inconclusive", "openfoam_docker": "passed"},
        "sections": {
            "xlb_wsl2": {"status": "inconclusive", "started_utc": "2026-09-16T00:00:00Z"},
            "openfoam_docker": {"status": "passed", "started_utc": "2026-09-14T00:00:00Z"},
        },
    }


def _load_report(monkeypatch: pytest.MonkeyPatch, report: dict[str, Any]) -> None:
    monkeypatch.setattr(g1_audit, "_load", lambda _name: report)


def test_acgym_gate_rejects_a_missing_criterion(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _acgym_report()
    report["recommendation"]["criteria"].pop("effective_update_rate_at_least_25_hz_in_all_stints")
    _load_report(monkeypatch, report)

    assert not g1_audit.check_acgym().passed


def test_acgym_gate_rejects_unverified_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _acgym_report()
    report["downloads"]["all_present_verified"] = False
    _load_report(monkeypatch, report)

    assert not g1_audit.check_acgym().passed


def test_cfd_gate_requires_xlb_and_openfoam_smoke_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _cfd_smoke_report()
    report["sections"].pop("openfoam_docker")
    _load_report(monkeypatch, report)

    with pytest.raises(TypeError, match="openfoam_docker"):
        g1_audit.check_cfd_smokes()


def test_cfd_gate_rejects_mismatched_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _cfd_smoke_report()
    report["summary"]["xlb_wsl2"] = "passed"
    _load_report(monkeypatch, report)

    assert not g1_audit.check_cfd_smokes().passed


def test_cfd_gate_accepts_documented_xlb_inconclusive_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _load_report(monkeypatch, _cfd_smoke_report())

    assert g1_audit.check_cfd_smokes().passed


def test_cfd_gate_prefers_podman_evidence_without_rewriting_docker_history(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _cfd_smoke_report()
    report["summary"]["openfoam_podman"] = "passed"
    report["sections"]["openfoam_podman"] = {"status": "passed", "started_utc": "2026-10-03T00:00:00Z"}
    _load_report(monkeypatch, report)

    result = g1_audit.check_cfd_smokes()
    assert result.passed
    assert result.data["openfoam_section"] == "openfoam_podman"
    assert report["sections"]["openfoam_docker"]["status"] == "passed"

    report["sections"]["openfoam_podman"]["status"] = "failed"
    assert not g1_audit.check_cfd_smokes().passed


def test_report_file_gate_rejects_malformed_or_non_object_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    required = {
        "audit_fastf1.json",
        "audit_acgym.json",
        "audit_regs_results_dem.json",
        "audit_artifact.json",
        "audit_licences.json",
        "audit_packs.json",
        "spike_cpu_sets.json",
        "spike_imm_latency.json",
        "spike_cfd_toolchain.json",
        "spike_model_class_recovery.json",
        "spike_gps_free_localization.json",
    }
    for name in required:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "audit_fastf1.json").write_text("[]", encoding="utf-8")
    (tmp_path / "audit_acgym.json").write_text("{malformed", encoding="utf-8")
    monkeypatch.setattr(g1_audit, "REPORTS_DIR", tmp_path)

    result = g1_audit.check_report_files()

    assert not result.passed
    assert set(result.data["invalid"]) == {"audit_fastf1.json", "audit_acgym.json"}


def test_fastf1_gate_rejects_duplicate_circuit_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    _load_report(monkeypatch, _fastf1_report(["Catalunya", "Catalunya", "Spa-Francorchamps", "Spielberg"]))

    result = g1_audit.check_fastf1()

    assert not result.passed
    assert result.data["unique_circuits"] == 3
    assert result.data["duplicate_circuits"] == ["catalunya"]


def test_packs_gate_requires_every_expected_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _packs_report()
    report["g1_pack_criterion"]["inclusive_fraction"].pop("f3_2025")
    _load_report(monkeypatch, report)

    assert not g1_audit.check_packs().passed


def test_packs_gate_rejects_boolean_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _packs_report()
    report["g1_pack_criterion"]["inclusive_fraction"]["f3_2025"] = True
    _load_report(monkeypatch, report)

    assert not g1_audit.check_packs().passed


def test_packs_gate_rejects_missing_reference_stall_probability(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _packs_report()
    report["packs"][0]["floor_state"].pop()
    _load_report(monkeypatch, report)

    assert not g1_audit.check_packs().passed


def test_packs_gate_rejects_nonzero_reference_stall_probability(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _packs_report()
    report["packs"][0]["floor_state"][0]["p_stalled_at_reference"]["value"] = 0.01
    _load_report(monkeypatch, report)

    assert not g1_audit.check_packs().passed


def test_packs_gate_rejects_missing_completeness_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _packs_report()
    report["packs"][0]["g1"].pop("n_with_status")
    _load_report(monkeypatch, report)

    result = g1_audit.check_packs()

    assert not result.passed
    assert any("n_with_status" in issue for issue in result.data["pack_completeness_failures"])


def test_packs_gate_rejects_inconsistent_strict_source_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _packs_report()
    report["packs"][0]["g1_strict_source_fraction"] = 0.7
    _load_report(monkeypatch, report)

    assert not g1_audit.check_packs().passed


def test_packs_gate_accepts_zero_reference_stall_probability(monkeypatch: pytest.MonkeyPatch) -> None:
    _load_report(monkeypatch, _packs_report())

    assert g1_audit.check_packs().passed


def test_licence_gate_requires_the_complete_check_set(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _licences_report()
    report["checks"] = {}
    _load_report(monkeypatch, report)

    assert not g1_audit.check_licences().passed


def test_licence_gate_accepts_a_complete_report(monkeypatch: pytest.MonkeyPatch) -> None:
    _load_report(monkeypatch, _licences_report())

    assert g1_audit.check_licences().passed


def test_imm_latency_gate_accepts_only_a_fresh_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _valid_source_manifest()
    _load_report(monkeypatch, _imm_latency_report(manifest))
    monkeypatch.setattr(cpu_sets, "source_manifest", lambda _generator: manifest)

    assert g1_audit.check_imm_latency().passed


def test_imm_latency_gate_rejects_source_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    start = _valid_source_manifest()
    current = _valid_source_manifest("b" * 64)
    _load_report(monkeypatch, _imm_latency_report(start))
    monkeypatch.setattr(cpu_sets, "source_manifest", lambda _generator: current)

    result = g1_audit.check_imm_latency()

    assert not result.passed
    assert result.data["source_manifest_current_comparison"]["changed"] == ["benchmarks/spikes/imm_kernel.py"]


def test_imm_latency_gate_rejects_missing_end_of_run_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _imm_latency_report(_valid_source_manifest())
    report["source_manifest_check_at_end"] = None
    _load_report(monkeypatch, report)
    monkeypatch.setattr(cpu_sets, "source_manifest", lambda _generator: _valid_source_manifest())

    assert not g1_audit.check_imm_latency().passed
