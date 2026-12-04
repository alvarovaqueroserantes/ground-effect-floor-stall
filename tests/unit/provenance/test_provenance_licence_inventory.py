"""Licence inventory tool (tools/licence_inventory): classification, probe, sidecar audit, question table, report."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = ROOT / "tools" / "licence_inventory"
REPORT = ROOT / "validation" / "reports" / "audit_licences.json"
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import licinv_classify as classify  # noqa: E402
import licinv_probe as probe  # noqa: E402
import licinv_questions as questions  # noqa: E402
import licinv_sidecars as sidecars  # noqa: E402

GPL3_HEADING = "                    GNU GENERAL PUBLIC LICENSE\r\n                       Version 3, 29 June 2007\r\n"
BSD3_HEAD = (
    "Copyright (c) 2020, Example\n\nRedistribution and use in source and binary forms, with or without modification, "
    "are permitted provided that the following conditions are met:\n1. ...\n2. ...\n3. Neither the name of the "
    "copyright holder nor the names of its contributors may be used to endorse or promote products.\n"
)


# --------------------------------------------------------------------------------------------------- classification
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("MIT", "P"),
        ("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "P"),
        ("MPL-2.0 AND MIT", "W"),
        ("LGPL-2.1-or-later", "L"),
        ("MIT OR Apache-2.0 OR LGPL-2.1-or-later", "P"),
        ("GPL-3.0-or-later WITH GCC-exception-3.1", "E"),
        ("FTL OR GPL-2.0-or-later", "E"),
        ("Apache-2.0 OR GPL-2.0-only", "E"),
        ("GPL-3.0-only", "G"),
        ("(MIT OR Apache-2.0) AND GPL-3.0-or-later", "G"),
        ("CC-BY-NC-SA-4.0", "NC"),
        ("LicenseRef-NVIDIA-Proprietary", "PROP"),
        ("LicenseRef-FIA-copyright", "R"),
        ("Some-Unknown-Licence", "UNKNOWN"),
        ("(MIT", "UNKNOWN"),
        ("", "UNKNOWN"),
    ],
)
def test_classify_expression(expression: str, expected: str) -> None:
    assert classify.classify_expression(expression) == expected


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("MIT License", "MIT"),
        ("BSD 3-Clause License", "BSD-3-Clause"),
        ("Apache 2.0", "Apache-2.0"),
        ("License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)", "MPL-2.0"),
        ("NVIDIA Proprietary Software", "LicenseRef-NVIDIA-Proprietary"),
        ("MIT with exception", "MIT WITH LicenseRef-unnamed-exception"),
        (
            "BSD-3-Clause, Apache-2.0, dependency licenses",
            "BSD-3-Clause AND Apache-2.0 AND LicenseRef-see-bundled-licence-files",
        ),
        ("MPL-2.0 AND MIT", "MPL-2.0 AND MIT"),
        ("Copyright (c) 2001 Enthought, Inc.", None),
    ],
)
def test_phrase_to_expression(phrase: str, expected: str | None) -> None:
    assert classify.phrase_to_expression(phrase) == expected


def _record(name: str = "demo", **metadata: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "license_expression": None,
        "license_field_first_line": None,
        "license_field_line_count": 0,
        "license_classifiers": [],
    }
    base.update(metadata)
    return {"name": name, "version": "1.0", "metadata": base, "licence_files": [], "sboms": []}


def test_declared_licence_precedence_and_bsd_clause_count() -> None:
    assert classify.declared_licence(_record(license_expression="MIT")).expression == "MIT"
    generic = _record(license_classifiers=["License :: OSI Approved :: BSD License"])
    assert classify.declared_licence(generic).expression == "LicenseRef-BSD-unspecified"
    generic["licence_files"] = [{"path": "LICENSE.txt", "text_kind": "BSD-3-Clause"}]
    declared = classify.declared_licence(generic)
    assert (declared.expression, declared.licence_class) == ("BSD-3-Clause", "P")
    field_text = _record(license_field_first_line="Copyright (c) 2001", license_field_line_count=30)
    field_text["metadata"]["license_field_text_kind"] = "BSD-2-Clause"
    field_text["metadata"]["license_classifiers"] = ["License :: OSI Approved :: BSD License"]
    assert classify.declared_licence(field_text).expression == "BSD-2-Clause"
    nvidia = classify.declared_licence(_record(license_field_first_line="LicenseRef-NVIDIA-Proprietary"))
    assert nvidia.licence_class == "PROP"
    assert classify.declared_licence(_record()).licence_class == "UNKNOWN"
    first_party = classify.declared_licence(_record(name="adtfs_ld_convert", license_expression="GPL-3.0-only"))
    assert (first_party.expression, first_party.licence_class) == ("GPL-3.0-only", "FIRST_PARTY")


# ------------------------------------------------------------------------------------------------------------ probe
def test_sniff_reads_the_leading_licence_not_appended_component_texts() -> None:
    assert probe.sniff_licence_text(BSD3_HEAD + "\n" * 50 + GPL3_HEADING) == "BSD-3-Clause"
    assert probe.sniff_licence_text(GPL3_HEADING.replace("\r\n", "\n")) == "GPL-unspecified"
    assert probe.sniff_licence_text("Permission is hereby granted, free of charge, to any person") == "MIT"


def test_markers_handle_crlf_and_avoid_false_non_commercial_hits(tmp_path: Path) -> None:
    licence = tmp_path / "LICENSE"
    licence.write_bytes(("third_party\\cpr\\test\\LICENSE\r\n------\r\n" + GPL3_HEADING).encode())
    text = probe.read_text(licence)
    assert text is not None
    markers = probe.scan_markers(text)
    assert markers["gpl_heading"]["hints"] == ["path: third_party\\cpr\\test\\LICENSE"]
    permissive = "This library is free for commercial and non-commercial use as long as notices are kept."
    assert "non_commercial" not in probe.scan_markers(permissive)
    assert "non_commercial" not in probe.scan_markers("you may convey the work noncommercially")
    restricted = probe.scan_markers("The data are licensed CC BY-NC 4.0 for research.")
    assert restricted["non_commercial"]["count"] == 1
    assert "CC BY-NC" in restricted["non_commercial"]["snippets"][0]


def test_parse_components_reads_name_files_licence_blocks() -> None:
    text = (
        "Name: GCC runtime library\nFiles: numpy.libs\\libscipy_openblas*.dll\n"
        "License: GPL-3.0-or-later WITH GCC-exception-3.1\n"
    )
    (component,) = probe.parse_components(text)
    assert component["name"] == "GCC runtime library"
    assert component["license"] == "GPL-3.0-or-later WITH GCC-exception-3.1"
    assert component["files"].startswith("numpy.libs")


def test_probe_site_packages_reads_metadata_licence_files_and_sboms(tmp_path: Path) -> None:
    dist_info = tmp_path / "demo-1.0.dist-info"
    (dist_info / "licenses").mkdir(parents=True)
    (dist_info / "sboms").mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.4\nName: demo\nVersion: 1.0\nLicense-Expression: MIT\nLicense-File: LICENSE\n",
        encoding="utf-8",
    )
    (dist_info / "RECORD").write_text("demo.libs/libx.dll,,\n", encoding="utf-8")
    (tmp_path / "demo.libs").mkdir()
    (tmp_path / "demo.libs" / "libx.dll").write_bytes(b"MZ")  # importlib.metadata lists only files that exist
    (dist_info / "licenses" / "LICENSE").write_text("Permission is hereby granted, free of charge", encoding="utf-8")
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "components": [
            {"name": "libq", "version": "4", "licenses": [{"license": {"id": "GPL-3.0-or-later"}}]},
            {"name": "libx", "version": "1"},
        ],
    }
    (dist_info / "sboms" / "demo.cdx.json").write_text(json.dumps(sbom), encoding="utf-8")
    result = probe.probe_site_packages([tmp_path])
    assert result["distribution_count"] == 1
    (record,) = result["distributions"]
    assert record["metadata"]["license_expression"] == "MIT"
    assert record["licence_files"][0]["text_kind"] == "MIT"
    assert record["bundled_library_files"] == ["demo.libs/libx.dll"]
    (summary,) = record["sboms"]
    assert summary["licence_counts"] == {"GPL-3.0-or-later": 1, "NOASSERTION": 1}
    assert summary["component_examples_by_licence"]["GPL-3.0-or-later"] == ["libq 4"]


# ----------------------------------------------------------------------------------------------------- sidecar audit
ALLOWLIST_MD = """# Sources

## Download allowlist
Prose with `ignored.example.org` outside the bullets.
- **Code:** `github.com`, `raw.githubusercontent.com`.
- **Hugging Face:** `huggingface.co/datasets/dasgringuen`, `cdn-lfs.huggingface.co`.
- **Redirect-only hosts:** `us.aws.cdn.hf.co` (reached only through redirects that start at huggingface.co).
- **Regulations:** `fia.com`, `api.fia.com`.

## Rules
- `not-a-host.example.com` is outside the section.
"""


def test_allowlist_parsing_and_host_semantics() -> None:
    allowlist = sidecars.parse_allowlist(ALLOWLIST_MD)
    assert allowlist.redirect_only == ("us.aws.cdn.hf.co",)
    assert "ignored.example.org" not in allowlist.entries
    assert "not-a-host.example.com" not in allowlist.entries
    assert allowlist.allows("www.fia.com", "/doc.pdf")
    assert allowlist.allows("api.fia.com")
    assert not allowlist.allows("static.fia.com")
    assert allowlist.allows("huggingface.co", "/datasets/dasgringuen/assettoCorsaGym/resolve/x.ld")
    assert not allowlist.allows("huggingface.co", "/models/other")
    assert not allowlist.allows("us.aws.cdn.hf.co")
    assert allowlist.allows_redirect_target("huggingface.co", "us.aws.cdn.hf.co")
    assert not allowlist.allows_redirect_target("github.com", "us.aws.cdn.hf.co")


def _write(path: Path, content: bytes = b"x", sidecar: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if sidecar is not None:
        (path.parent / (path.name + ".provenance.json")).write_text(json.dumps(sidecar), encoding="utf-8")


def _sidecar(url: str, licence: str, research_only: bool, notes: str = "", **extra: Any) -> dict[str, Any]:
    return {"source_url": url, "licence": licence, "research_only": research_only, "notes": notes, **extra}


def test_data_root_audit_detects_mismatches_forbidden_files_hosts_and_pickles(tmp_path: Path) -> None:
    hf = "https://huggingface.co/datasets/dasgringuen/assettoCorsaGym/resolve/rev/a.ld"
    chain = "Host chain: huggingface.co -> us.aws.cdn.hf.co. Verification: ok."
    _write(tmp_path / "raw/acgym/data_sets/s1/a.ld", sidecar=_sidecar(hf, "CC-BY-4.0", False, chain))
    _write(
        tmp_path / "raw/acgym/data_sets/s1/b.ld",
        sidecar=_sidecar(hf, "CC-BY-4.0", False, chain, final_host="us.aws.cdn.hf.co"),
    )
    live = "https://livetiming.formula1.com/static/2024/x.jsonStream"
    _write(tmp_path / "raw/fastf1/2024/car_01.parquet", sidecar=_sidecar(live, "F1 data rights unclear", True))
    _write(tmp_path / "raw/results/f3/2024/x.pdf", sidecar=_sidecar("https://www.fia.com/x.pdf", "LicenseRef-x", False))
    _write(tmp_path / "raw/tracks/osm/a.json", sidecar=_sidecar("https://overpass-api.de/api", "ODbL-1.0", False))
    _write(tmp_path / "raw/other/stray.pkl")
    _write(tmp_path / "cache/fastf1/cache_json.sqlite")
    allowlist = sidecars.parse_allowlist(ALLOWLIST_MD)
    audit = sidecars.audit_data_root(tmp_path, allowlist)
    assert audit["pickle_like_files"] == ["raw/other/stray.pkl"]
    assert audit["files_without_sidecar"] == {"raw/other": 1}
    assert audit["files_without_sidecar_exempt"] == {"cache/fastf1": 1}
    assert [row["file"] for row in audit["forbidden_files_present"]] == ["raw/results/f3/2024/x.pdf"]
    assert audit["acgym_redirected_downloads_without_final_host_field"] == {"raw/acgym/data_sets": 1}
    fastf1 = next(row for row in audit["groups"] if row["group"].startswith("raw/fastf1"))
    assert fastf1["expected_licence"] == "LicenseRef-F1-timing-data-rights-unclear"
    assert fastf1["mismatching_files"] == 1
    hosts = {violation["host"] for violation in audit["host_violations"]}
    assert hosts == {"livetiming.formula1.com", "overpass-api.de"}
    assert audit["acgym_raw_file_kinds"] == {".ld": 2}
    assert audit["criterion3_sidecar_values_match_register"] is False


# ------------------------------------------------------------------------------------------------------ questions
def test_question_table_covers_q1_to_q23_with_closure_or_carry() -> None:
    ids = [question.qid for question in questions.QUESTIONS]
    assert ids == [f"Q{number}" for number in range(1, 24)]
    for question in questions.QUESTIONS:
        assert question.resolution
        assert question.evidence
        if question.status == "carried":
            assert question.carry is not None
            assert question.carry.milestone.startswith("M")
            assert question.carry.owner
            assert question.carry.reason
            assert question.rule_until_then
        else:
            assert question.carry is None


def test_failing_or_missing_checks_make_a_closed_question_action_pending() -> None:
    all_pass = {name: {"passed": True} for question in questions.QUESTIONS for name in question.checks}
    rows = questions.evaluate_questions(all_pass)
    assert {row["status"] for row in rows} <= {"closed", "carried"}
    failing = dict(all_pass)
    failing["f3_results_pdfs_removed"] = {"passed": False, "detail": ["raw/results/f3/x.pdf"]}
    q13 = next(row for row in questions.evaluate_questions(failing) if row["id"] == "Q13")
    assert (q13["status"], q13["failing_checks"]) == ("action_pending", ["f3_results_pdfs_removed"])
    missing = next(row for row in questions.evaluate_questions({}) if row["id"] == "Q2")
    assert missing["status"] == "action_pending"
    carried = next(row for row in questions.evaluate_questions({}) if row["id"] == "Q7")
    assert carried["status"] == "carried"
    assert carried["carried_to"]["milestone"] == "M2"


# --------------------------------------------------------------------------------------------------------- report
def test_report_is_consistent_with_the_tool_sources() -> None:
    if not REPORT.is_file():
        pytest.skip("validation/reports/audit_licences.json has not been generated")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    manifest = report["source_manifest"]
    for relative, digest in manifest["scripts_sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, f"stale report for {relative}"
    assert set(manifest["scripts_sha256"]) == {p.relative_to(ROOT).as_posix() for p in TOOL_DIR.glob("*.py")}
    assert isinstance(manifest["git_dirty"], bool)
    assert [row["id"] for row in report["questions"]] == [f"Q{number}" for number in range(1, 24)]
    for row in report["questions"]:
        assert row["status"] in {"closed", "carried", "action_pending"}
        if row["status"] == "carried":
            assert {"milestone", "owner", "reason"} <= set(row["carried_to"])
    assert report["summary"]["inventory_exists"] is True
    expected = (
        report["summary"]["question_status_counts"].get("action_pending", 0) == 0
        and report["checks"]["no_unresolved_inventory_flags"]["passed"]
    )
    assert report["summary"]["g1_licence_register_complete"] is expected
