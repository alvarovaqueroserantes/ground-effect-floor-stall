"""Main-environment check of the file exchange with the GPL converter ``tools/ld_convert``.

Runs in the main ``adtfs`` environment and imports nothing from ``tools/ld_convert`` or ldparser. It reads what the
converter wrote under ``ADTFS_DATA_ROOT`` and merges the section ``main_env_file_exchange_check`` into
``validation/reports/audit_acgym.json`` (every other section of that report is left as the converter wrote it):

- every provenance sidecar under ``raw/acgym`` and ``processed/acgym`` validates against the frozen contract
  ``adtfs.contracts.ProvenanceRecord`` and still matches its file (SHA-256 and size);
- download sidecars carry the decision D1 field ``final_host``;
- every Parquet table and JSON manifest is readable with the main environment's pyarrow and json;
- every source channel of ``configs/channel_maps/acgym_ld.yaml`` exists in every manifest with the documented unit;
- neither ``ld_convert`` nor ``ldparser`` was imported or is importable.

Usage (repository root): ``uv run python tests/unit/boundary/acgym_exchange_check.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from adtfs.contracts import ChannelMap, ProvenanceRecord
from adtfs.contracts.provenance import PROVENANCE_SIDECAR_SUFFIX

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT = REPO_ROOT / "validation" / "reports" / "audit_acgym.json"
CHANNEL_MAP = REPO_ROOT / "configs" / "channel_maps" / "acgym_ld.yaml"
SECTION = "main_env_file_exchange_check"
GPL_MODULES = ("ld_convert", "ldparser")
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def check_sidecars(root: Path) -> dict[str, Any]:
    """Validate every sidecar below ``root`` against the contract and its data file."""
    sidecars = sorted(root.rglob(f"*{PROVENANCE_SIDECAR_SUFFIX}"))
    valid = verified = downloads = 0
    final_hosts: Counter[str] = Counter()
    host_chain_without_final_host = 0
    invalid: list[str] = []
    mismatched: list[str] = []
    for sidecar in sidecars:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        try:
            record = ProvenanceRecord.model_validate(payload)
        except ValueError as exc:
            invalid.append(f"{sidecar.relative_to(root).as_posix()}: {type(exc).__name__}")
            continue
        valid += 1
        data = sidecar.with_name(sidecar.name[: -len(PROVENANCE_SIDECAR_SUFFIX)])
        if data.exists() and data.stat().st_size == record.size_bytes and sha256_file(data) == record.sha256:
            verified += 1
        else:
            mismatched.append(sidecar.relative_to(root).as_posix())
        if "final_host" in payload:
            downloads += 1
            final_hosts[record.final_host or "none (no redirect)"] += 1
        elif "Host chain:" in record.notes:
            host_chain_without_final_host += 1
    return {
        "sidecars": len(sidecars),
        "schema_valid": valid,
        "sha256_and_size_verified": verified,
        "download_sidecars_with_final_host_field": downloads,
        "final_host": dict(sorted(final_hosts.items())),
        "download_sidecars_missing_final_host": host_chain_without_final_host,
        "invalid": invalid,
        "mismatched": mismatched,
    }


def check_channel_map(manifests: Sequence[Path], channel_map: ChannelMap) -> dict[str, Any]:
    """Every mapped source channel exists in every manifest with the unit written in the map."""
    missing: Counter[str] = Counter()
    unit_mismatch: Counter[str] = Counter()
    for manifest_path in manifests:
        units = {c["name"]: c["unit"] for c in json.loads(manifest_path.read_text(encoding="utf-8"))["channels"]}
        for spec in channel_map.channels:
            if spec.source_name not in units:
                missing[spec.source_name] += 1
            elif spec.source_unit is not None and units[spec.source_name] != spec.source_unit:
                unit_mismatch[f"{spec.source_name}: {units[spec.source_name]} != {spec.source_unit}"] += 1
    return {
        "map_id": channel_map.map_id,
        "channels": len(channel_map.channels),
        "manifests_checked": len(manifests),
        "missing_source_channels": dict(missing),
        "unit_mismatches": dict(unit_mismatch),
    }


def source_manifest(files: Sequence[Path]) -> dict[str, Any]:
    rel = [path.resolve().relative_to(REPO_ROOT).as_posix() for path in files]
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all", "--", *rel],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        git: dict[str, Any] = {"git_commit": head, "git_dirty": bool(status.strip())}
    except (OSError, subprocess.SubprocessError) as exc:
        git = {"git_commit": None, "git_dirty": None, "git_error": str(exc)}
    return {
        "generated_utc": utc_now(),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in ("pyarrow", "pydantic", "PyYAML")},
        "files_sha256": {name: sha256_file(path) for name, path in zip(rel, files, strict=True)},
        **git,
    }


def exchange_check(data_root: Path, channel_map_path: Path = CHANNEL_MAP) -> dict[str, Any]:
    raw = data_root / "raw" / "acgym"
    processed = data_root / "processed" / "acgym"
    parquet_files = sorted(processed.rglob("*.parquet"))
    rows = 0
    columns: Counter[str] = Counter()
    without_time = 0
    for path in parquet_files:
        metadata = pq.read_metadata(path)
        rows += metadata.num_rows
        columns[str(metadata.num_columns)] += 1
        without_time += int("time_s" not in pq.read_schema(path).names)
    manifests = sorted(processed.rglob("channels.json"))
    channel_counts = Counter(str(len(json.loads(m.read_text(encoding="utf-8"))["channels"])) for m in manifests)
    channel_map = ChannelMap.model_validate(yaml.safe_load(channel_map_path.read_text(encoding="utf-8")))
    return {
        "generated_utc": utc_now(),
        "environment": "main adtfs uv environment (repository root); imports nothing from tools/ld_convert",
        "script": "tests/unit/boundary/acgym_exchange_check.py",
        "contract": "adtfs.contracts.ProvenanceRecord and ChannelMap",
        "raw_sidecars": check_sidecars(raw),
        "processed_sidecars": check_sidecars(processed),
        "parquet_files_read": len(parquet_files),
        "parquet_total_rows": rows,
        "parquet_column_count_histogram": dict(columns),
        "parquet_files_without_time_s": without_time,
        "manifests_read": len(manifests),
        "manifest_channel_counts": dict(channel_counts),
        "channel_map": check_channel_map(manifests, channel_map),
        "ld_convert_or_ldparser_imported": any(name in sys.modules for name in GPL_MODULES),
        "ld_convert_or_ldparser_importable": any(importlib.util.find_spec(name) is not None for name in GPL_MODULES),
        "source_manifest": source_manifest([Path(__file__), channel_map_path]),
    }


def merge_into_report(section: dict[str, Any], report_path: Path) -> None:
    """Replace only the ``main_env_file_exchange_check`` section of an existing report."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report[SECTION] = section
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    from adtfs.core.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args(argv)
    data_root = args.data_root or get_settings().data_root
    section = exchange_check(data_root)
    merge_into_report(section, args.report)
    print(json.dumps({k: v for k, v in section.items() if k != "source_manifest"}, indent=2))
    failed = (
        section["raw_sidecars"]["invalid"]
        or section["raw_sidecars"]["mismatched"]
        or section["processed_sidecars"]["invalid"]
        or section["processed_sidecars"]["mismatched"]
        or section["channel_map"]["missing_source_channels"]
        or section["channel_map"]["unit_mismatches"]
        or section["ld_convert_or_ldparser_imported"]
        or section["ld_convert_or_ldparser_importable"]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
