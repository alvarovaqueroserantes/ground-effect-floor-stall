"""Export the JSON schemas of the frozen contracts and their SHA-256 manifest.

Usage, from the repository root::

    uv run python -m adtfs.contracts.export           # write contracts/schemas/*.schema.json + MANIFEST.json
    uv run python -m adtfs.contracts.export --check   # exit 1 when files on disk differ from fresh output

Output is deterministic: UTF-8, LF line endings, pydantic's field order, no timestamps. The manifest records the
contract version, the SHA-256 and size of every schema file with a bundle hash over them (``sha256sum`` line format,
sorted by path), and the SHA-256 of every contract source file ``src/adtfs/contracts/*.py`` with its own bundle hash.
Validator rules (grade caps, datum rules, registry rules) are Python code that JSON schemas do not express, so hashing
the sources makes any rule change visible to ``--check`` as well. Source bytes are hashed after CRLF -> LF
normalization, matching the repository's ``eol=lf`` checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from adtfs.contracts.base import CONTRACT_VERSION, ContractModel
from adtfs.contracts.channels import ChannelMap, ChannelSpec
from adtfs.contracts.decisions import FixCard, ParetoReport
from adtfs.contracts.events import AttributionRecord, EventRecord
from adtfs.contracts.kinematics import KinematicPosteriorSpec
from adtfs.contracts.localization import LocalizationPosterior
from adtfs.contracts.model import ModelSpec
from adtfs.contracts.parameters import ParameterSpec
from adtfs.contracts.priors import PRIOR_ADAPTER
from adtfs.contracts.provenance import ProvenanceRecord
from adtfs.contracts.registries import CircularityRegistry, KBFactRegistry
from adtfs.contracts.reserved import PosteriorStore, StreamState, SynthWorld
from adtfs.contracts.scenario import ScenarioConfig
from adtfs.contracts.stream import StreamFrameSpec
from adtfs.contracts.stream_output import StreamOutput
from adtfs.contracts.track import TrackLookupResult
from adtfs.contracts.vehicle import VehiclePack

__all__ = [
    "EXPORTED_MODELS",
    "FROZEN_MILESTONE",
    "JSON_SCHEMA_DIALECT",
    "MANIFEST_NAME",
    "RESERVED_MODELS",
    "SCHEMA_DIR_NAME",
    "SOURCE_PACKAGE_PATH",
    "build_contract_files",
    "check_contracts",
    "contract_source_dir",
    "default_contracts_dir",
    "generate_schemas",
    "main",
    "source_entries",
    "write_contracts",
]

JSON_SCHEMA_DIALECT: Final[str] = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_DIR_NAME: Final[str] = "schemas"
MANIFEST_NAME: Final[str] = "MANIFEST.json"
SCHEMA_SUFFIX: Final[str] = ".schema.json"
REGENERATE_COMMAND: Final[str] = "uv run python -m adtfs.contracts.export"
CHECK_COMMAND: Final[str] = "uv run python -m adtfs.contracts.export --check"
SOURCE_PACKAGE_PATH: Final[str] = "src/adtfs/contracts"
"""Repository-relative POSIX path of the contract sources recorded in the manifest."""
FROZEN_MILESTONE: Final[str] = "M1"
"""Milestone at which this contract version was frozen."""

RESERVED_MODELS: Final[tuple[type[ContractModel], ...]] = (StreamState, PosteriorStore, SynthWorld)
"""Reserved stubs exported so their names and identities are frozen (``adtfs.contracts.reserved``)."""

EXPORTED_MODELS: Final[tuple[type[ContractModel], ...]] = (
    VehiclePack,
    ParameterSpec,
    ChannelMap,
    ChannelSpec,
    StreamFrameSpec,
    ProvenanceRecord,
    TrackLookupResult,
    LocalizationPosterior,
    KinematicPosteriorSpec,
    ModelSpec,
    StreamOutput,
    EventRecord,
    AttributionRecord,
    FixCard,
    ParetoReport,
    ScenarioConfig,
    CircularityRegistry,
    KBFactRegistry,
    *RESERVED_MODELS,
)
"""Models exported as standalone schema files: all top-level documents plus the parameter and channel specs."""


def generate_schemas() -> dict[str, dict[str, Any]]:
    """Validation-mode JSON schemas of the exported models plus the ``Prior`` union, sorted by name."""
    schemas: dict[str, dict[str, Any]] = {
        model.__name__: model.model_json_schema(mode="validation") for model in EXPORTED_MODELS
    }
    schemas["Prior"] = {"title": "Prior", **PRIOR_ADAPTER.json_schema(mode="validation")}
    return dict(sorted(schemas.items()))


def _render_json(document: dict[str, Any]) -> bytes:
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _schema_document(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    header: dict[str, Any] = {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": f"urn:adtfs:contracts:{CONTRACT_VERSION}:{name}",
        "x-contract-version": CONTRACT_VERSION,
    }
    return {**header, **schema}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bundle_sha256(entries: Sequence[dict[str, Any]]) -> str:
    lines = "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in sorted(entries, key=lambda e: e["path"]))
    return _sha256(lines.encode("utf-8"))


def contract_source_dir() -> Path:
    """Directory holding the contract source files (this package)."""
    return Path(__file__).resolve().parent


def source_entries(source_dir: Path | None = None) -> list[dict[str, Any]]:
    """SHA-256 (CRLF -> LF normalized) and normalized size of every ``*.py`` file of the contract package, by path."""
    root = source_dir if source_dir is not None else contract_source_dir()
    entries: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.py"), key=lambda item: item.name):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        entries.append({"path": f"{SOURCE_PACKAGE_PATH}/{path.name}", "sha256": _sha256(data), "size_bytes": len(data)})
    return entries


def build_contract_files(source_dir: Path | None = None) -> dict[str, bytes]:
    """Generate every schema file and the manifest in memory, keyed by POSIX path relative to ``contracts/``.

    ``source_dir`` overrides the contract source directory whose files are hashed (tests use a modified copy).
    """
    files: dict[str, bytes] = {}
    entries: list[dict[str, Any]] = []
    for name, schema in generate_schemas().items():
        relative = f"{SCHEMA_DIR_NAME}/{name}{SCHEMA_SUFFIX}"
        payload = _render_json(_schema_document(name, schema))
        files[relative] = payload
        entries.append({"model": name, "path": relative, "sha256": _sha256(payload), "size_bytes": len(payload)})
    sources = source_entries(source_dir)
    manifest = {
        "contract_version": CONTRACT_VERSION,
        "frozen_milestone": FROZEN_MILESTONE,
        "json_schema_dialect": JSON_SCHEMA_DIALECT,
        "regenerate_command": REGENERATE_COMMAND,
        "check_command": CHECK_COMMAND,
        "schemas": entries,
        "bundle_sha256": _bundle_sha256(entries),
        "source_hash_normalization": "CRLF->LF",
        "sources": sources,
        "sources_bundle_sha256": _bundle_sha256(sources),
    }
    files[MANIFEST_NAME] = _render_json(manifest)
    return files


def default_contracts_dir() -> Path:
    """``contracts/`` at the repository root of this source checkout, else under the current directory."""
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "pyproject.toml").is_file():
        return repo_root / "contracts"
    return Path.cwd() / "contracts"


def _stale_schema_files(root: Path, expected: dict[str, bytes]) -> list[Path]:
    schema_dir = root / SCHEMA_DIR_NAME
    if not schema_dir.is_dir():
        return []
    return sorted(
        path for path in schema_dir.glob(f"*{SCHEMA_SUFFIX}") if f"{SCHEMA_DIR_NAME}/{path.name}" not in expected
    )


def write_contracts(root: Path, source_dir: Path | None = None) -> list[Path]:
    """Write schemas and manifest under ``root``; remove stale schema files. Return the paths that changed."""
    files = build_contract_files(source_dir)
    changed: list[Path] = []
    for relative, payload in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_bytes() != payload:
            path.write_bytes(payload)
            changed.append(path)
    for stale in _stale_schema_files(root, files):
        stale.unlink()
        changed.append(stale)
    return changed


def _manifest_source_problems(path: Path, expected: bytes) -> list[str]:
    """Name the contract source files whose recorded hashes differ (more useful than a whole-manifest mismatch)."""
    try:
        recorded = {entry["path"]: entry["sha256"] for entry in json.loads(path.read_bytes())["sources"]}
    except (ValueError, KeyError, TypeError):
        return []
    fresh = {entry["path"]: entry["sha256"] for entry in json.loads(expected)["sources"]}
    problems = [f"source changed {name}" for name in sorted(fresh) if recorded.get(name, fresh[name]) != fresh[name]]
    problems += [f"source added {name}" for name in sorted(set(fresh) - set(recorded))]
    problems += [f"source removed {name}" for name in sorted(set(recorded) - set(fresh))]
    return problems


def check_contracts(root: Path, source_dir: Path | None = None) -> list[str]:
    """Compare files under ``root`` with freshly generated ones; return human-readable problems (empty when in sync).

    The manifest comparison covers the contract version, every schema hash and every contract source hash.
    """
    files = build_contract_files(source_dir)
    problems: list[str] = []
    for relative, payload in files.items():
        path = root / relative
        if not path.is_file():
            problems.append(f"missing {relative}")
        elif path.read_bytes() != payload:
            problems.append(f"out of date {relative} (sha256 {_sha256(path.read_bytes())} != {_sha256(payload)})")
            if relative == MANIFEST_NAME:
                problems.extend(_manifest_source_problems(path, payload))
    problems.extend(f"stale {SCHEMA_DIR_NAME}/{path.name}" for path in _stale_schema_files(root, files))
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m adtfs.contracts.export",
        description="Export the JSON schemas of the frozen contracts and their SHA-256 manifest.",
    )
    parser.add_argument("--out", type=Path, default=None, help="contracts directory (default: <repo>/contracts)")
    parser.add_argument("--check", action="store_true", help="verify files instead of writing them")
    args = parser.parse_args(argv)
    root: Path = args.out if args.out is not None else default_contracts_dir()
    if args.check:
        problems = check_contracts(root)
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"contracts {CONTRACT_VERSION} at {root}: {'OUT OF SYNC' if problems else 'in sync'}")
        return 1 if problems else 0
    changed = write_contracts(root)
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    print(
        f"contracts {CONTRACT_VERSION}: {len(manifest['schemas'])} schemas, bundle sha256 {manifest['bundle_sha256']}, "
        f"{len(manifest['sources'])} sources, sources sha256 {manifest['sources_bundle_sha256']}, "
        f"{len(changed)} file(s) changed at {root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
