"""Gate G1 (milestone M1): audit reports, provenance and de-risking spikes.

The gate deliberately consumes the committed JSON evidence rather than recomputing research results.  A report may only
pass when its own acceptance fields say so and when the report is complete enough for the M1 contract.  In particular,
provisional or contaminated latency runs are not accepted as G1 evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks import cpu_sets

from validation.gates.base import REPO_ROOT, CheckResult, GateReport, run_checks

GATE_FILE = Path(__file__)
REPORTS_DIR = REPO_ROOT / "validation" / "reports"

JsonObject = dict[str, Any]

REQUIRED_ACGYM_CRITERIA = frozenset(
    {
        "core_required_concepts_present_in_all_stints",
        "vertical_axis_car_coord_z_in_all_stints",
        "world_frame_z_up_and_right_handed_significant_without_contrary_stints",
        "g1_style_distance_ratio_median_within_1_00_pm_0_02",
        "effective_update_rate_at_least_25_hz_in_all_stints",
    }
)
REQUIRED_PACKS = frozenset({"f1_2022", "f1_2023plus", "f2_2024", "f3_2025", "gp2_f2_2018_ref"})
REQUIRED_FLOOR_STATE_PACKS = REQUIRED_PACKS - {"gp2_f2_2018_ref"}
REQUIRED_STALL_MARGINS = frozenset({"stall_threshold_gap_margin", "stall_threshold_area_ratio_margin"})
REQUIRED_LICENCE_CHECKS = frozenset(
    {
        "no_pickle_like_files_in_data_root",
        "fastf1_json_cache_present",
        "no_acgym_loader_or_ldparser_import_outside_converter",
        "acgym_raw_files_within_scope",
        "paths_yml_loaded_with_safe_load",
        "data_sources_has_no_sandbox_text",
        "validation_gates_g1_has_no_sandbox_load",
        "allowlist_names_redirect_only_hf_cdn",
        "sidecar_hosts_within_allowlist",
        "acgym_redirected_downloads_record_final_host",
        "racecar_not_downloaded",
        "tracinginsights_not_downloaded",
        "f3_results_pdfs_removed",
        "f2_results_sidecars_relabelled",
        "inventory_covers_all_existing_environments",
        "no_unresolved_inventory_flags",
        "class_e_components_itemized",
        "jsonschema_locked_in_main_dev_group",
        "audits_project_lock_pins_packages",
        "docker_subscription_agreement_recorded",
        "wsl_ubuntu_package_copyrights_inventoried",
    }
)


def _load(name: str) -> JsonObject:
    path = REPORTS_DIR / name
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _valid_fraction(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and 0.0 <= value <= 1.0
    except (OverflowError, ValueError):
        return False


def _manifest_problems(value: object, label: str) -> list[str]:
    if not isinstance(value, Mapping):
        return [f"{label} missing or not an object"]
    files_value = value.get("files")
    if not isinstance(files_value, list) or not files_value:
        return [f"{label}.files missing or empty"]
    paths: list[str] = []
    row_problems: list[str] = []
    for index, row in enumerate(files_value):
        if not isinstance(row, Mapping):
            row_problems.append(f"{label}.files[{index}] is not an object")
            continue
        path = row.get("path")
        digest = row.get("sha256")
        if not isinstance(path, str) or not path.strip():
            row_problems.append(f"{label}.files[{index}].path missing")
            continue
        paths.append(path)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            row_problems.append(f"{label}.files[{index}].sha256 invalid")
    if len(paths) != len(set(paths)):
        row_problems.append(f"{label}.files contains duplicate paths")
    combined = value.get("files_combined_sha256")
    if not isinstance(combined, str) or re.fullmatch(r"[0-9a-f]{64}", combined) is None:
        row_problems.append(f"{label}.files_combined_sha256 invalid")
    elif not row_problems:
        expected = hashlib.sha256(
            "\n".join(f"{row['path']} {row['sha256']}" for row in files_value).encode()
        ).hexdigest()
        if combined != expected:
            row_problems.append(f"{label}.files_combined_sha256 does not match its file rows")
    if not isinstance(value.get("git_head"), str) or not value.get("git_head"):
        row_problems.append(f"{label}.git_head missing")
    return row_problems


def check_report_files() -> CheckResult:
    required = (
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
    )
    missing = [name for name in required if not (REPORTS_DIR / name).is_file()]
    invalid: dict[str, str] = {}
    for name in required:
        if name in missing:
            continue
        try:
            _load(name)
        except (OSError, ValueError, TypeError) as exc:
            invalid[name] = f"{type(exc).__name__}: {exc}"
    return CheckResult(
        id="report_files",
        passed=not missing and not invalid,
        detail=(
            "all required M1 reports present and valid JSON objects"
            if not missing and not invalid
            else f"missing reports: {missing}; invalid reports: {invalid}"
        ),
        data={"required": list(required), "missing": missing, "invalid": invalid},
    )


def check_cfd_smokes() -> CheckResult:
    report = _load("spike_cfd_toolchain.json")
    sections = _mapping(report.get("sections"), "spike_cfd_toolchain.sections")
    summary = _mapping(report.get("summary"), "spike_cfd_toolchain.summary")
    xlb = _mapping(sections.get("xlb_wsl2"), "spike_cfd_toolchain.sections.xlb_wsl2")
    openfoam_section = "openfoam_podman" if "openfoam_podman" in sections else "openfoam_docker"
    openfoam = _mapping(sections.get(openfoam_section), f"spike_cfd_toolchain.sections.{openfoam_section}")
    xlb_status = xlb.get("status")
    openfoam_status = openfoam.get("status")
    xlb_started = isinstance(xlb.get("started_utc"), str) and bool(xlb.get("started_utc"))
    openfoam_started = isinstance(openfoam.get("started_utc"), str) and bool(openfoam.get("started_utc"))
    passed = (
        xlb_status in {"passed", "inconclusive"}
        and openfoam_status == "passed"
        and xlb_started
        and openfoam_started
        and summary.get("xlb_wsl2") == xlb_status
        and summary.get(openfoam_section) == openfoam_status
    )
    return CheckResult(
        id="cfd_smoke_evidence",
        passed=passed,
        detail=f"xlb={xlb_status}; openfoam={openfoam_status} ({openfoam_section}); summaries_match={passed}",
        data={"xlb_status": xlb_status, "openfoam_status": openfoam_status, "openfoam_section": openfoam_section},
    )


def check_fastf1() -> CheckResult:
    report = _load("audit_fastf1.json")
    g1 = _mapping(report.get("g1_fastf1"), "audit_fastf1.g1_fastf1")
    circuits = g1.get("circuits")
    if not isinstance(circuits, list):
        raise TypeError("audit_fastf1.g1_fastf1.circuits must be a list")
    circuit_ids = [
        item.get("circuit").strip().casefold()
        for item in circuits
        if isinstance(item, Mapping) and isinstance(item.get("circuit"), str) and item["circuit"].strip()
    ]
    invalid_circuit_rows = len(circuits) - len(circuit_ids)
    duplicate_circuits = sorted(name for name in set(circuit_ids) if circuit_ids.count(name) > 1)
    circuit_ok = all(
        isinstance(item, Mapping)
        and item.get("n_clean_laps", 0) >= 10
        and item.get("n_passing_clean_laps", 0) >= 10
        and item.get("completeness_passed") is True
        and item.get("unit_ratio_passed") is True
        and item.get("offset_estimated") is True
        and item.get("passed") is True
        for item in circuits
    )
    passed = (
        g1.get("passed") is True
        and g1.get("completeness_definition") == "shared_feed_grid"
        and g1.get("circuits_passing_completeness", 0) >= 4
        and len(circuits) >= 4
        and invalid_circuit_rows == 0
        and len(set(circuit_ids)) >= 4
        and not duplicate_circuits
        and circuit_ok
    )
    return CheckResult(
        id="fastf1_audit",
        passed=passed,
        detail=(
            f"{len(circuits)} rows/{len(set(circuit_ids))} unique circuits; shared_feed_grid; "
            f"circuits_passing={g1.get('circuits_passing_completeness')}; duplicates={duplicate_circuits}"
        ),
        data={
            "circuits": len(circuits),
            "unique_circuits": len(set(circuit_ids)),
            "invalid_circuit_rows": invalid_circuit_rows,
            "duplicate_circuits": duplicate_circuits,
            "passed_field": g1.get("passed"),
        },
    )


def check_acgym() -> CheckResult:
    report = _load("audit_acgym.json")
    recommendation = _mapping(report.get("recommendation"), "audit_acgym.recommendation")
    criteria = _mapping(recommendation.get("criteria"), "audit_acgym.recommendation.criteria")
    failed_criteria = sorted(name for name, value in criteria.items() if value is not True)
    missing_criteria = sorted(REQUIRED_ACGYM_CRITERIA - criteria.keys())
    downloads = _mapping(report.get("downloads"), "audit_acgym.downloads")
    channels = _mapping(report.get("channels"), "audit_acgym.channels")
    axes = _mapping(report.get("axis_conventions"), "audit_acgym.axis_conventions")
    ride_height = _mapping(report.get("ride_height_dependence"), "audit_acgym.ride_height_dependence")
    planned = downloads.get("planned_files")
    present = downloads.get("present_files")
    download_evidence_ok = (
        downloads.get("all_present_verified") is True
        and isinstance(planned, int)
        and not isinstance(planned, bool)
        and planned > 0
        and present == planned
        and downloads.get("sidecars_with_final_host_field", 0) >= 114
        and downloads.get("final_host_consistent_with_recorded_chain", 0) >= 114
        and not downloads.get("hosts_outside_docs_allowlist")
        and not downloads.get("request_urls_outside_docs_allowlist")
        and downloads.get("redirect_only_host_violations") == 0
        and not downloads.get("pickle_files_on_disk")
    )
    passed = (
        recommendation.get("decision") == "proceed"
        and criteria.keys() >= REQUIRED_ACGYM_CRITERIA
        and not failed_criteria
        and download_evidence_ok
        and bool(channels)
        and bool(axes)
        and bool(ride_height)
    )
    return CheckResult(
        id="acgym_audit",
        passed=passed,
        detail=(
            f"decision={recommendation.get('decision')}; "
            f"missing_criteria={missing_criteria or 'none'}; failed_criteria={failed_criteria or 'none'}; "
            f"download_evidence_ok={download_evidence_ok}"
        ),
        data={
            "decision": recommendation.get("decision"),
            "missing_criteria": missing_criteria,
            "failed_criteria": failed_criteria,
            "download_evidence_ok": download_evidence_ok,
        },
    )


def check_regulations_results_dem() -> CheckResult:
    report = _load("audit_regs_results_dem.json")
    summary = _mapping(report.get("summary"), "audit_regs_results_dem.summary")
    results = _mapping(
        summary.get("g1_f2_f3_results_archives"), "audit_regs_results_dem.summary.g1_f2_f3_results_archives"
    )
    passed = (
        summary.get("g1_f3_tr_data_setup_articles_verified") is True
        and results.get("status") in {"located", "unavailable"}
        and results.get("reserved_files_still_in_data_root") == 0
        and summary.get("sidecars_matching_register_terms") is True
    )
    return CheckResult(
        id="regulations_results_dem",
        passed=passed,
        detail=(
            f"F3 verified={summary.get('g1_f3_tr_data_setup_articles_verified')}; "
            f"results={results.get('status')}; reserved_files={results.get('reserved_files_still_in_data_root')}"
        ),
    )


def check_packs() -> CheckResult:
    report = _load("audit_packs.json")
    criterion = _mapping(report.get("g1_pack_criterion"), "audit_packs.g1_pack_criterion")
    fractions = _mapping(criterion.get("inclusive_fraction"), "audit_packs.g1_pack_criterion.inclusive_fraction")
    strict_fractions_value = criterion.get("strict_source_fraction")
    strict_fractions = strict_fractions_value if isinstance(strict_fractions_value, Mapping) else {}
    pack_values = report.get("packs")
    if not isinstance(pack_values, list):
        raise TypeError("audit_packs.packs must be a list")
    missing = sorted(REQUIRED_PACKS - fractions.keys())
    unexpected = sorted(fractions.keys() - REQUIRED_PACKS)
    strict_missing = sorted(REQUIRED_PACKS - strict_fractions.keys())
    strict_unexpected = sorted(strict_fractions.keys() - REQUIRED_PACKS)
    bad = [
        name
        for name, value in fractions.items()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != 1.0
    ]
    bad_strict = [name for name, value in strict_fractions.items() if not _valid_fraction(value)]
    pack_rows: dict[str, Mapping[str, Any]] = {}
    malformed_pack_rows = 0
    duplicate_pack_ids: list[str] = []
    for item in pack_values:
        if not isinstance(item, Mapping) or not isinstance(item.get("pack_id"), str):
            malformed_pack_rows += 1
            continue
        pack_id = item["pack_id"]
        if pack_id in pack_rows:
            duplicate_pack_ids.append(pack_id)
        pack_rows[pack_id] = item
    missing_pack_rows = sorted(REQUIRED_PACKS - pack_rows.keys())
    extra_pack_rows = sorted(pack_rows.keys() - REQUIRED_PACKS)
    pack_completeness_failures: list[str] = []
    required_complete_counts = (
        "n_with_value_or_prior",
        "n_with_status",
        "n_with_provenance_class",
        "n_with_ground_condition",
    )
    for pack_id in sorted(REQUIRED_PACKS & pack_rows.keys()):
        pack = pack_rows[pack_id]
        complete = pack.get("g1_complete_fraction")
        if not _valid_fraction(complete) or complete != 1.0:
            pack_completeness_failures.append(f"{pack_id}:g1_complete_fraction must be 1.0")
        pack_strict = pack.get("g1_strict_source_fraction")
        if not _valid_fraction(pack_strict):
            pack_completeness_failures.append(f"{pack_id}:g1_strict_source_fraction missing or invalid")
        elif not _valid_fraction(strict_fractions.get(pack_id)) or not math.isclose(
            pack_strict, strict_fractions[pack_id], rel_tol=1e-9, abs_tol=1e-12
        ):
            pack_completeness_failures.append(f"{pack_id}:strict-source fraction disagrees with criterion")
        g1_value = pack.get("g1")
        if not isinstance(g1_value, Mapping):
            pack_completeness_failures.append(f"{pack_id}:missing G1 count summary")
            continue
        n_parameters = g1_value.get("n_parameters")
        count_fields = (*required_complete_counts, "n_strict_source", "n_placeholder_rationale_only")
        counts = {name: g1_value.get(name) for name in count_fields}
        if isinstance(n_parameters, bool) or not isinstance(n_parameters, int) or n_parameters <= 0:
            pack_completeness_failures.append(f"{pack_id}:n_parameters missing or invalid")
            continue
        for field in required_complete_counts:
            count = counts[field]
            if isinstance(count, bool) or not isinstance(count, int) or count != n_parameters:
                pack_completeness_failures.append(f"{pack_id}:{field} must equal n_parameters")
        strict_count = counts["n_strict_source"]
        placeholder_count = counts["n_placeholder_rationale_only"]
        if (
            isinstance(strict_count, bool)
            or not isinstance(strict_count, int)
            or isinstance(placeholder_count, bool)
            or not isinstance(placeholder_count, int)
            or strict_count < 0
            or placeholder_count < 0
            or strict_count + placeholder_count != n_parameters
        ):
            pack_completeness_failures.append(f"{pack_id}:strict and placeholder counts must sum to n_parameters")
        summary_inclusive = g1_value.get("inclusive_fraction")
        summary_strict = g1_value.get("strict_source_fraction")
        if not _valid_fraction(summary_inclusive) or summary_inclusive != 1.0:
            pack_completeness_failures.append(f"{pack_id}:G1 inclusive fraction must be 1.0")
        if (
            not _valid_fraction(summary_strict)
            or isinstance(strict_count, bool)
            or not isinstance(strict_count, int)
            or not math.isclose(summary_strict, strict_count / n_parameters, rel_tol=1e-9, abs_tol=1e-12)
            or not math.isclose(summary_strict, pack_strict, rel_tol=1e-9, abs_tol=1e-12)
        ):
            pack_completeness_failures.append(f"{pack_id}:G1 strict fraction disagrees with counts")
        issues = pack.get("issues")
        if not isinstance(issues, list) or issues:
            pack_completeness_failures.append(f"{pack_id}:issues missing or non-empty")
    floor_state_failures: list[str] = []
    for pack_id in sorted(REQUIRED_FLOOR_STATE_PACKS):
        pack = pack_rows.get(pack_id)
        states_value = pack.get("floor_state") if pack is not None else None
        if not isinstance(states_value, list):
            floor_state_failures.append(f"{pack_id}:missing floor_state list")
            continue
        states: dict[str, Mapping[str, Any]] = {}
        malformed_states = 0
        for state in states_value:
            if not isinstance(state, Mapping) or not isinstance(state.get("margin_parameter"), str):
                malformed_states += 1
                continue
            states[state["margin_parameter"]] = state
        if (
            malformed_states
            or set(states) != REQUIRED_STALL_MARGINS
            or len(states_value) != len(REQUIRED_STALL_MARGINS)
        ):
            floor_state_failures.append(f"{pack_id}:expected both unique stall-margin results")
            continue
        for margin, state in states.items():
            probability_value = state.get("p_stalled_at_reference")
            probability = probability_value if isinstance(probability_value, Mapping) else {}
            value = probability.get("value")
            samples = probability.get("n_samples")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value != 0.0
                or isinstance(samples, bool)
                or not isinstance(samples, int)
                or samples <= 0
            ):
                floor_state_failures.append(f"{pack_id}:{margin}:reference stall probability must be 0 with samples")
    passed = (
        report.get("passed") is True
        and criterion.get("passed") is True
        and not missing
        and not unexpected
        and not strict_missing
        and not strict_unexpected
        and not bad_strict
        and not bad
        and not malformed_pack_rows
        and not duplicate_pack_ids
        and not missing_pack_rows
        and not extra_pack_rows
        and not pack_completeness_failures
        and not floor_state_failures
    )
    return CheckResult(
        id="packs_and_circularity",
        passed=passed,
        detail=(
            f"audit_passed={report.get('passed')}; missing={missing or 'none'}; "
            f"unexpected={unexpected or 'none'}; strict_missing={strict_missing or 'none'}; "
            f"strict_fraction_failures={bad_strict or 'none'}; "
            f"pack_completeness_failures={pack_completeness_failures or 'none'}; "
            f"inclusive_fraction_failures={bad or 'none'}; "
            f"reference_stall_failures={floor_state_failures or 'none'}"
        ),
        data={
            "inclusive_fraction": dict(fractions),
            "missing": missing,
            "unexpected": unexpected,
            "inclusive_fraction_failures": bad,
            "strict_source_fraction": dict(strict_fractions),
            "strict_source_fraction_missing": strict_missing,
            "strict_source_fraction_unexpected": strict_unexpected,
            "strict_source_fraction_failures": bad_strict,
            "pack_completeness_failures": pack_completeness_failures,
            "malformed_pack_rows": malformed_pack_rows,
            "duplicate_pack_ids": sorted(set(duplicate_pack_ids)),
            "missing_pack_rows": missing_pack_rows,
            "extra_pack_rows": extra_pack_rows,
            "reference_stall_failures": floor_state_failures,
        },
    )


def check_licences() -> CheckResult:
    report = _load("audit_licences.json")
    summary = _mapping(report.get("summary"), "audit_licences.summary")
    checks = _mapping(report.get("checks"), "audit_licences.checks")
    failed_checks = [
        name for name, value in checks.items() if not isinstance(value, Mapping) or value.get("passed") is not True
    ]
    missing_checks = sorted(REQUIRED_LICENCE_CHECKS - checks.keys())
    unexpected_checks = sorted(checks.keys() - REQUIRED_LICENCE_CHECKS)
    counts_value = summary.get("question_status_counts")
    counts = counts_value if isinstance(counts_value, Mapping) else {}
    question_count_ok = (
        summary.get("questions_total") == 23
        and counts.get("closed", 0) + counts.get("carried", 0) == 23
        and counts.get("action_pending", 0) == 0
    )
    inventory_ok = (
        summary.get("inventory_exists") is True
        and summary.get("every_question_has_closure_or_carry_entry") is True
        and not summary.get("action_pending")
        and not summary.get("environments_failed")
    )
    passed = (
        summary.get("g1_licence_register_complete") is True
        and not failed_checks
        and not missing_checks
        and not unexpected_checks
        and question_count_ok
        and inventory_ok
    )
    return CheckResult(
        id="licence_register",
        passed=passed,
        detail=(
            f"complete={summary.get('g1_licence_register_complete')}; question_count_ok={question_count_ok}; "
            f"missing_checks={missing_checks or 'none'}; failed_checks={failed_checks or 'none'}"
        ),
        data={
            "failed_checks": failed_checks,
            "missing_checks": missing_checks,
            "unexpected_checks": unexpected_checks,
            "question_count_ok": question_count_ok,
            "inventory_ok": inventory_ok,
            "action_pending": summary.get("action_pending", {}),
        },
    )


def check_artifact() -> CheckResult:
    report = _load("audit_artifact.json")
    passed = report.get("passed") is True
    return CheckResult(id="artifact_budget", passed=passed, detail=f"passed={report.get('passed')}")


def check_cpu_sets() -> CheckResult:
    report = _load("spike_cpu_sets.json")
    passed = report.get("status") == "complete" and bool(report.get("cpu_sets"))
    return CheckResult(id="cpu_set_map", passed=passed, detail=f"status={report.get('status')}")


def check_imm_latency() -> CheckResult:
    report = _load("spike_imm_latency.json")
    verdict_value = report.get("verdict")
    verdict = verdict_value if isinstance(verdict_value, Mapping) else {}
    nominal_value = verdict.get("nominal_prototype_tick")
    nominal = nominal_value if isinstance(nominal_value, Mapping) else {}
    clean = verdict.get("evidence_clean") is True
    p99_ok = nominal.get("meets_p99_le_250_us") is True
    start_manifest = report.get("source_manifest")
    start_problems = _manifest_problems(start_manifest, "source_manifest")
    end_value = report.get("source_manifest_check_at_end")
    end_check = end_value if isinstance(end_value, Mapping) else {}
    end_ok = (
        end_check.get("unchanged") is True
        and end_check.get("changed") == []
        and end_check.get("added") == []
        and end_check.get("removed") == []
        and isinstance(start_manifest, Mapping)
        and end_check.get("files_combined_sha256_end") == start_manifest.get("files_combined_sha256")
    )
    current_comparison: dict[str, Any] = {"unchanged": False, "error": "not checked"}
    current_ok = False
    if not start_problems:
        try:
            current_manifest = cpu_sets.source_manifest("G1 gate current-source freshness check")
            current_problems = _manifest_problems(current_manifest, "current_source_manifest")
            if current_problems:
                current_comparison = {"unchanged": False, "problems": current_problems}
            else:
                current_comparison = cpu_sets.compare_manifests(start_manifest, current_manifest)
                current_ok = (
                    current_comparison.get("unchanged") is True
                    and current_comparison.get("changed") == []
                    and current_comparison.get("added") == []
                    and current_comparison.get("removed") == []
                )
        except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
            current_comparison = {"unchanged": False, "error": f"{type(exc).__name__}: {exc}"}
    passed = report.get("status") == "complete" and clean and p99_ok and not start_problems and end_ok and current_ok
    return CheckResult(
        id="imm_latency",
        passed=passed,
        detail=(
            f"status={report.get('status')}; clean={clean}; nominal_p99_ok={p99_ok}; "
            f"manifest_valid={not start_problems}; end_manifest_unchanged={end_ok}; "
            f"matches_current_sources={current_ok}"
        ),
        data={
            "status": report.get("status"),
            "verdict": dict(verdict),
            "source_manifest_problems": start_problems,
            "source_manifest_check_at_end_valid": end_ok,
            "source_manifest_current_comparison": current_comparison,
        },
    )


def check_contract_manifest() -> CheckResult:
    proc = subprocess.run(
        [sys.executable, "-m", "adtfs.contracts.export", "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    detail = (proc.stdout + proc.stderr).strip()[-500:]
    return CheckResult(id="contracts_manifest", passed=proc.returncode == 0, detail=detail)


def check_main_tests() -> CheckResult:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "not gpu and not slow and not data and not cfd"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    output = (proc.stdout + proc.stderr).strip().splitlines()
    detail = output[-1] if output else f"pytest returncode={proc.returncode}"
    return CheckResult(id="main_fast_tests", passed=proc.returncode == 0, detail=detail)


def _run_quality_command(command: list[str], label: str) -> CheckResult:
    proc = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=900)
    output = (proc.stdout + proc.stderr).strip().splitlines()
    detail = output[-1] if output else f"{label} returncode={proc.returncode}"
    return CheckResult(id=label, passed=proc.returncode == 0, detail=detail)


def check_quality() -> CheckResult:
    ruff = _run_quality_command([sys.executable, "-m", "ruff", "check", "."], "ruff")
    mypy = _run_quality_command([sys.executable, "-m", "mypy"], "mypy")
    return CheckResult(
        id="quality",
        passed=ruff.passed and mypy.passed,
        detail=f"ruff={ruff.passed}; mypy={mypy.passed}",
        data={"ruff": ruff.model_dump(), "mypy": mypy.model_dump()},
    )


def check_subproject_tests() -> CheckResult:
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv.exe")
    marker_expression = "not gpu and not slow and not data and not cfd"
    commands = [
        (
            "benchmarks",
            [sys.executable, "-m", "pytest", "benchmarks/tests", "-m", marker_expression],
            REPO_ROOT,
        ),
        (
            "ingest_fastf1",
            [
                uv,
                "run",
                "--project",
                str(REPO_ROOT / "tools" / "ingest_fastf1"),
                "pytest",
                "tests",
                "-m",
                marker_expression,
            ],
            REPO_ROOT / "tools" / "ingest_fastf1",
        ),
        (
            "ld_convert",
            [
                uv,
                "run",
                "--project",
                str(REPO_ROOT / "tools" / "ld_convert"),
                "pytest",
                "tests",
                "-m",
                marker_expression,
            ],
            REPO_ROOT / "tools" / "ld_convert",
        ),
        (
            "spikes_audits",
            [uv, "run", "--project", str(REPO_ROOT / "spikes" / "audits"), "pytest", "tests", "-m", marker_expression],
            REPO_ROOT / "spikes" / "audits",
        ),
    ]
    results: dict[str, CheckResult] = {}
    for name, command, cwd in commands:
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False, timeout=900)
        output = (proc.stdout + proc.stderr).strip().splitlines()
        detail = output[-1] if output else f"{name} returncode={proc.returncode}"
        results[name] = CheckResult(id=name, passed=proc.returncode == 0, detail=detail)
    passed = all(result.passed for result in results.values())
    return CheckResult(
        id="subproject_tests",
        passed=passed,
        detail="; ".join(f"{name}={result.passed}" for name, result in results.items()),
        data={name: result.model_dump() for name, result in results.items()},
    )


CHECKS = [
    check_report_files,
    check_cfd_smokes,
    check_fastf1,
    check_acgym,
    check_regulations_results_dem,
    check_packs,
    check_licences,
    check_artifact,
    check_cpu_sets,
    check_imm_latency,
    check_contract_manifest,
    check_main_tests,
    check_quality,
    check_subproject_tests,
]


def run() -> GateReport:
    return run_checks("G1", 1, GATE_FILE, CHECKS)
