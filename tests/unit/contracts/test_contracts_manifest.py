"""The committed schemas and MANIFEST.json must match freshly generated ones, so any contract change is detected."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from adtfs.contracts import CONTRACT_VERSION
from adtfs.contracts.export import (
    EXPORTED_MODELS,
    JSON_SCHEMA_DIALECT,
    MANIFEST_NAME,
    RESERVED_MODELS,
    SCHEMA_DIR_NAME,
    SOURCE_PACKAGE_PATH,
    build_contract_files,
    check_contracts,
    contract_source_dir,
    default_contracts_dir,
    main,
    write_contracts,
)

CONTRACTS_DIR = default_contracts_dir()


def test_committed_contracts_match_fresh_generation() -> None:
    problems = check_contracts(CONTRACTS_DIR)
    assert not problems, "contracts changed; regenerate with 'uv run python -m adtfs.contracts.export': " + "; ".join(
        problems
    )


def test_manifest_hashes_every_schema_file() -> None:
    manifest = json.loads((CONTRACTS_DIR / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["contract_version"] == CONTRACT_VERSION
    assert manifest["json_schema_dialect"] == JSON_SCHEMA_DIALECT
    models = [entry["model"] for entry in manifest["schemas"]]
    assert models == sorted({model.__name__ for model in EXPORTED_MODELS} | {"Prior"})
    lines = []
    for entry in manifest["schemas"]:
        data = (CONTRACTS_DIR / entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert len(data) == entry["size_bytes"]
        assert b"\r\n" not in data
        schema = json.loads(data)
        assert schema["$schema"] == JSON_SCHEMA_DIALECT
        assert schema["x-contract-version"] == CONTRACT_VERSION
        assert schema["$id"].endswith(f":{CONTRACT_VERSION}:{entry['model']}")
        lines.append(f"{entry['sha256']}  {entry['path']}\n")
    bundle = hashlib.sha256("".join(sorted(lines, key=lambda line: line.split("  ", 1)[1])).encode("utf-8"))
    assert bundle.hexdigest() == manifest["bundle_sha256"]
    on_disk = sorted(path.name for path in (CONTRACTS_DIR / SCHEMA_DIR_NAME).glob("*.schema.json"))
    assert on_disk == sorted(Path(entry["path"]).name for entry in manifest["schemas"])


def test_architecture_layer_contracts_are_exported() -> None:
    # docs/architecture.md §2 names these contracts; registries and scenarios are frozen with them (review finding 10).
    exported = {model.__name__ for model in EXPORTED_MODELS}
    assert {
        "ProvenanceRecord",
        "LocalizationPosterior",
        "StreamState",
        "PosteriorStore",
        "SynthWorld",
        "ScenarioConfig",
        "CircularityRegistry",
        "KBFactRegistry",
    } <= exported
    assert {model.__name__ for model in RESERVED_MODELS} == {"StreamState", "PosteriorStore", "SynthWorld"}
    for model in RESERVED_MODELS:
        schema = json.loads((CONTRACTS_DIR / SCHEMA_DIR_NAME / f"{model.__name__}.schema.json").read_text("utf-8"))
        assert schema["properties"]["reserved"]["const"] is True


def test_manifest_hashes_every_contract_source_file_and_the_version() -> None:
    manifest = json.loads((CONTRACTS_DIR / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["contract_version"] == CONTRACT_VERSION == "1.1.0"
    assert manifest["frozen_milestone"] == "M1"
    assert manifest["source_hash_normalization"] == "CRLF->LF"
    source_dir = contract_source_dir()
    on_disk = sorted(path.name for path in source_dir.glob("*.py"))
    recorded = [entry["path"] for entry in manifest["sources"]]
    assert recorded == [f"{SOURCE_PACKAGE_PATH}/{name}" for name in on_disk]
    for entry in manifest["sources"]:
        data = (source_dir / Path(entry["path"]).name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert len(data) == entry["size_bytes"]
    lines = "".join(
        f"{entry['sha256']}  {entry['path']}\n" for entry in sorted(manifest["sources"], key=lambda e: e["path"])
    )
    assert hashlib.sha256(lines.encode("utf-8")).hexdigest() == manifest["sources_bundle_sha256"]
    assert {"export.py", "enums.py", "vehicle.py", "registries.py"} <= set(on_disk)


def test_check_detects_a_validator_change_that_leaves_schemas_untouched(tmp_path: Path) -> None:
    # Review finding 9: validator rules (e.g. grade caps) are code; a rule edit must fail --check.
    sources = tmp_path / "contracts_src"
    shutil.copytree(contract_source_dir(), sources, ignore=shutil.ignore_patterns("__pycache__"))
    root = tmp_path / "contracts"
    write_contracts(root)
    assert check_contracts(root, source_dir=sources) == []
    enums = sources / "enums.py"
    text = enums.read_text(encoding="utf-8")
    assert "SYNTHETIC_MAX_GRADE: Final[EvidenceGrade] = EvidenceGrade.B" in text
    enums.write_text(text.replace("= EvidenceGrade.B", "= EvidenceGrade.A", 1), encoding="utf-8")
    problems = check_contracts(root, source_dir=sources)
    assert f"source changed {SOURCE_PACKAGE_PATH}/enums.py" in problems
    assert any(problem.startswith(f"out of date {MANIFEST_NAME}") for problem in problems)
    assert not any(problem.startswith("out of date schemas/") for problem in problems)

    enums.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))  # line-ending conversion is not a change
    assert check_contracts(root, source_dir=sources) == []
    (sources / "extra_rules.py").write_text('"""Unregistered rule module."""\n', encoding="utf-8")
    assert f"source added {SOURCE_PACKAGE_PATH}/extra_rules.py" in check_contracts(root, source_dir=sources)
    (sources / "extra_rules.py").unlink()
    (sources / "track.py").unlink()
    assert f"source removed {SOURCE_PACKAGE_PATH}/track.py" in check_contracts(root, source_dir=sources)


def test_generation_is_deterministic() -> None:
    assert build_contract_files() == build_contract_files()


def test_check_detects_tampering_missing_and_stale_files(tmp_path: Path) -> None:
    root = tmp_path / "contracts"
    written = write_contracts(root)
    assert len(written) == len(build_contract_files())
    assert check_contracts(root) == []
    assert write_contracts(root) == []  # idempotent

    schema = root / SCHEMA_DIR_NAME / "VehiclePack.schema.json"
    schema.write_bytes(schema.read_bytes().replace(b"reference_plane", b"plank_bottom", 1))
    (root / SCHEMA_DIR_NAME / "Obsolete.schema.json").write_text("{}\n", encoding="utf-8")
    (root / MANIFEST_NAME).unlink()
    problems = check_contracts(root)
    assert any(problem.startswith("out of date schemas/VehiclePack.schema.json") for problem in problems)
    assert "stale schemas/Obsolete.schema.json" in problems
    assert f"missing {MANIFEST_NAME}" in problems
    assert main(["--check", "--out", str(root)]) == 1

    assert main(["--out", str(root)]) == 0
    assert check_contracts(root) == []
    assert not (root / SCHEMA_DIR_NAME / "Obsolete.schema.json").exists()


def test_module_entry_point_checks_a_copy(tmp_path: Path) -> None:
    copy = tmp_path / "contracts"
    shutil.copytree(CONTRACTS_DIR, copy)
    completed = subprocess.run(
        [sys.executable, "-m", "adtfs.contracts.export", "--check", "--out", str(copy)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "in sync" in completed.stdout
