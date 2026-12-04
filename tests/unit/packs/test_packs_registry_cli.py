"""KB fact registry synchronisation, regulation audit pointers and the ``python -m adtfs.core.packs`` entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from packs_testkit import FAST_MC, ROOT, circularity, kb, packs, scenarios

from adtfs.contracts import ParameterSpec
from adtfs.contracts.registries import KBFactRegistry as ContractKBFactRegistry
from adtfs.core.packs import (
    KB_FACTS_RELATIVE_PATH,
    AuditPointer,
    KBFactRegistry,
    RegulationAuditStore,
    audit_repository,
    build_kb_fact_registry,
    check_kb_fact_registry,
    collect_repository_citations,
    load_kb_fact_registry,
    main,
    parse_audit_pointers,
    write_kb_fact_registry,
)


def _citations() -> dict[str, set[str]]:
    return collect_repository_citations(packs().values(), scenarios().values(), circularity())


def test_committed_kb_fact_registry_is_in_sync() -> None:
    registry = load_kb_fact_registry()
    assert KBFactRegistry is ContractKBFactRegistry  # adtfs.core.packs re-exports the frozen contract
    assert registry.contract_version == "1.1.0"
    assert check_kb_fact_registry(registry, kb(), _citations()) == []
    assert registry.knowledge_base_sha256 == kb().sha256


def test_every_referenced_fact_is_registered_with_its_parsed_verdict() -> None:
    registry = load_kb_fact_registry()
    referenced: set[str] = set()
    for pack in packs().values():
        for _, spec in pack.iter_parameters():
            referenced.update(spec.kb_fact_ids)
        for _, _, spec in pack.iter_catalogue_parameters():
            referenced.update(spec.kb_fact_ids)
        for lever in pack.setup_space.levers:
            referenced.update(lever.kb_fact_ids)
        for hole in pack.plank.holes:
            referenced.update(hole.kb_fact_ids)
    for scenario in scenarios().values():
        referenced.update(scenario.kb_fact_ids)
    assert referenced <= set(registry.facts)
    for fact_id, record in registry.facts.items():
        fact = kb().fact(fact_id)
        assert (record.verdict, record.confidence, record.critical) == (fact.verdict, fact.confidence, fact.critical)
    assert registry.facts["vehicle-04"].verdict == "unchecked"
    assert "pack:f2_2024" in registry.facts["vehicle-04"].cited_by


def test_stale_registries_are_detected(tmp_path: Path) -> None:
    citations = {"vehicle-03": {"pack:a"}, "aero-20": {"scenario:b"}}
    registry = build_kb_fact_registry(kb(), citations)
    target = tmp_path / "kb_facts.yaml"
    write_kb_fact_registry(registry, target)
    assert target.read_text(encoding="utf-8").startswith("# GENERATED FILE")
    assert b"\r\n" not in target.read_bytes()
    reloaded = load_kb_fact_registry(target)
    assert reloaded == registry
    assert check_kb_fact_registry(reloaded, kb(), citations) == []

    issues = check_kb_fact_registry(reloaded, kb(), {"vehicle-03": {"pack:a"}, "vehicle-05": {"pack:a"}})
    assert "kb_facts.yaml is missing cited fact vehicle-05" in issues
    assert "kb_facts.yaml lists aero-20, which nothing cites" in issues

    payload = registry.model_dump(mode="json")
    payload["knowledge_base_sha256"] = "0" * 64
    payload["facts"]["vehicle-03"]["verdict"] = "unchecked"
    payload["facts"]["vehicle-03"]["cited_by"] = ["pack:z"]
    tampered = KBFactRegistry.model_validate(payload)
    issues = check_kb_fact_registry(tampered, kb(), citations)
    assert any("SHA-256 mismatch" in issue for issue in issues)
    assert any("entry vehicle-03 does not match the knowledge base" in issue for issue in issues)
    assert any("entry vehicle-03 has stale cited_by" in issue for issue in issues)
    with pytest.raises(KeyError, match="vehicle-99"):
        build_kb_fact_registry(kb(), {"vehicle-99": {"pack:a"}})


def test_audit_pointer_parsing() -> None:
    text = (
        "Art. 4.1 [audit: validation/reports/r.json#minimum_mass/f2_2025_iss3/min_mass_kg] and "
        "[audit:validation/reports/r.json#car_mass_definition/f2_2025_iss3]"
    )
    assert parse_audit_pointers(text) == (
        AuditPointer("validation/reports/r.json", "minimum_mass", "f2_2025_iss3", "min_mass_kg"),
        AuditPointer("validation/reports/r.json", "car_mass_definition", "f2_2025_iss3", None),
    )
    assert parse_audit_pointers(None) == ()
    assert parse_audit_pointers("FIA F2 TR 2025 Iss.3 Art. 3.2.2") == ()


def _spec(unit: str, value: float) -> ParameterSpec:
    return ParameterSpec(
        name="probe",
        unit=unit,
        value=value,
        status="placeholder",
        provenance_class="placeholder",
        ground_condition="not_applicable",
        notes="t",
    )


def test_regulation_audit_store_rules(tmp_path: Path) -> None:
    reports = tmp_path / "validation" / "reports"
    reports.mkdir(parents=True)
    report = {
        "sections": {
            "regulations": {
                "checks": {
                    "plank_assembly": {
                        "per_document": {
                            "doc_ok": {"verified": True, "values": {"thickness_min_after_wear_mm": 4, "flag": True}},
                            "doc_bad": {"verified": False, "values": {"thickness_min_after_wear_mm": 4}},
                        }
                    }
                }
            }
        }
    }
    (reports / "audit.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "outside.json").write_text(json.dumps(report), encoding="utf-8")
    store = RegulationAuditStore(tmp_path)
    path = "validation/reports/audit.json"
    assert store.check_pointer(AuditPointer(path, "plank_assembly", "doc_ok")) is None
    ok = AuditPointer(path, "plank_assembly", "doc_ok", "thickness_min_after_wear_mm")
    assert store.check_pointer(ok, _spec("m", 0.004)) is None
    assert "differs from audited" in (store.check_pointer(ok, _spec("m", 0.0041)) or "")
    assert "is in 'm'" in (store.check_pointer(ok, _spec("kg", 0.004)) or "")
    assert "only meaningful on a parameter" in (store.check_pointer(ok) or "")
    assert "not numeric" in (
        store.check_pointer(AuditPointer(path, "plank_assembly", "doc_ok", "flag"), _spec("1", 1)) or ""
    )
    assert "is not verified" in (store.check_pointer(AuditPointer(path, "plank_assembly", "doc_bad")) or "")
    assert "does not exist" in (store.check_pointer(AuditPointer(path, "plank_assembly", "doc_missing")) or "")
    assert "outside" in (store.check_pointer(AuditPointer("outside.json", "plank_assembly", "doc_ok")) or "")


def test_repository_audit_reports_g1_completeness() -> None:
    report = audit_repository(settings=FAST_MC)
    assert report["g1_pack_criterion"]["passed"] is True
    assert {entry["pack_id"] for entry in report["packs"]} == set(packs())
    assert all(entry["g1_complete_fraction"] == 1.0 for entry in report["packs"])
    assert all(entry["issues"] == [] for entry in report["packs"])
    for entry in report["packs"]:
        assert report["g1_pack_criterion"]["inclusive_fraction"][entry["pack_id"]] == entry["g1"]["inclusive_fraction"]
        assert 0.0 < entry["g1"]["strict_source_fraction"] < 1.0
    table = report["scenarios"]["stall_16_22mm"]["datum_table"]["f2_2024"]
    assert table["plank_bottom_as_reference_plane"]["stall_onset_m"] == pytest.approx(0.021)
    assert report["kb_facts"]["cited_fact_count"] == len(load_kb_fact_registry().facts)
    assert (ROOT / KB_FACTS_RELATIVE_PATH).is_file()


def test_repository_audit_has_no_issues() -> None:
    # Real repository state; see test_repository_packs_pass_the_circularity_cross_check (pending registry renames).
    report = audit_repository(settings=FAST_MC)
    assert report["issues"] == []
    assert report["passed"] is True


def test_command_line_audit(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["audit", "--draws", "2000"])
    printed = json.loads(capsys.readouterr().out)
    assert code == (0 if printed["passed"] else 1)
    assert printed["monte_carlo"]["draws"] == 2000
    with pytest.raises(SystemExit):
        main(["no-such-command"])
