"""The main-environment file-exchange check reads converter outputs with the frozen contracts only (finding 29)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from acgym_exchange_check import CHANNEL_MAP, DEFAULT_REPORT, SECTION, exchange_check, merge_into_report

SIDECAR = ".provenance.json"


def write_sidecar(path: Path, *, final_host: str | bool | None = False, sha256: str | None = None) -> None:
    payload: dict[str, Any] = {
        "file_name": path.name,
        "source_url": "https://huggingface.co/datasets/dasgringuen/assettoCorsaGym/resolve/r/" + path.name,
        "licence": "CC-BY-4.0",
        "retrieved_utc": "2026-09-14T08:19:37.575921Z",
        "sha256": sha256 or hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "research_only": False,
        "notes": "Host chain: huggingface.co -> us.aws.cdn.hf.co. Verification: test."
        if final_host is not False
        else "",
    }
    if final_host is not False:
        payload["final_host"] = final_host
    path.with_name(path.name + SIDECAR).write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    raw = tmp_path / "raw" / "acgym" / "data_sets" / "monza" / "dallara_f317" / "S" / "laps"
    raw.mkdir(parents=True)
    ld = raw / "m_stint_1.ld"
    ld.write_bytes(b"motec")
    write_sidecar(ld, final_host="us.aws.cdn.hf.co")
    csv = raw / "laps_info.csv"
    csv.write_bytes(b"lap,time\n")
    write_sidecar(csv, final_host="huggingface.co")
    stint = tmp_path / "processed" / "acgym" / "dallara_f317" / "MNZ" / "S" / "stint_1"
    stint.mkdir(parents=True)
    channel_map = yaml.safe_load(CHANNEL_MAP.read_text(encoding="utf-8"))
    channels = [{"name": c["source_name"], "unit": c.get("source_unit") or ""} for c in channel_map["channels"]]
    manifest = stint / "channels.json"
    manifest.write_text(json.dumps({"channels": channels}), encoding="utf-8")
    write_sidecar(manifest)
    table = pa.table({"sample_index": [0, 1, 2], "time_s": [0.0, 0.02, 0.04], "Ground Speed": [100.0, 101.0, 102.0]})
    parquet = stint / "rate_50hz.parquet"
    pq.write_table(table, parquet)
    write_sidecar(parquet)
    return tmp_path


def test_exchange_check_validates_sidecars_and_channel_map(data_root: Path) -> None:
    section = exchange_check(data_root)
    raw = section["raw_sidecars"]
    assert raw["sidecars"] == raw["schema_valid"] == raw["sha256_and_size_verified"] == 2
    assert raw["final_host"] == {"huggingface.co": 1, "us.aws.cdn.hf.co": 1}
    assert raw["download_sidecars_missing_final_host"] == 0
    processed = section["processed_sidecars"]
    assert processed["sidecars"] == processed["sha256_and_size_verified"] == 2
    assert processed["download_sidecars_with_final_host_field"] == 0
    assert section["parquet_files_read"] == 1
    assert section["parquet_total_rows"] == 3
    assert section["parquet_files_without_time_s"] == 0
    assert section["channel_map"]["missing_source_channels"] == {}
    assert section["channel_map"]["unit_mismatches"] == {}
    assert section["ld_convert_or_ldparser_imported"] is False
    assert section["ld_convert_or_ldparser_importable"] is False
    manifest = section["source_manifest"]
    assert set(manifest["files_sha256"]) == {
        "tests/unit/boundary/acgym_exchange_check.py",
        "configs/channel_maps/acgym_ld.yaml",
    }
    assert "git_dirty" in manifest


def test_exchange_check_flags_tampering_invalid_sidecars_and_missing_final_host(data_root: Path) -> None:
    ld = next((data_root / "raw").rglob("*.ld"))
    ld.write_bytes(b"tampered")
    csv = next((data_root / "raw").rglob("laps_info.csv"))
    write_sidecar(csv, sha256="NOT-A-DIGEST", final_host="huggingface.co")
    extra = ld.with_name("m_stint_2.ld")
    extra.write_bytes(b"older download")
    write_sidecar(extra)
    notes_payload = json.loads(extra.with_name(extra.name + SIDECAR).read_text(encoding="utf-8"))
    notes_payload["notes"] = "Host chain: huggingface.co -> us.aws.cdn.hf.co. Verification: test."
    extra.with_name(extra.name + SIDECAR).write_text(json.dumps(notes_payload), encoding="utf-8")
    raw = exchange_check(data_root)["raw_sidecars"]
    assert len(raw["mismatched"]) == 1
    assert len(raw["invalid"]) == 1
    assert raw["download_sidecars_missing_final_host"] == 1


def test_merge_replaces_only_the_exchange_section(tmp_path: Path) -> None:
    report = tmp_path / "audit.json"
    report.write_text(json.dumps({"report": "audit_acgym", SECTION: {"old": True}, "stints": [1]}), encoding="utf-8")
    merge_into_report({"new": True}, report)
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload == {"report": "audit_acgym", SECTION: {"new": True}, "stints": [1]}


def test_committed_report_carries_a_current_exchange_section() -> None:
    section = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))[SECTION]
    assert "carried_over_from_previous_report" not in section
    for key in ("raw_sidecars", "processed_sidecars"):
        assert section[key]["invalid"] == []
        assert section[key]["mismatched"] == []
        assert section[key]["schema_valid"] == section[key]["sidecars"]
    assert section["raw_sidecars"]["download_sidecars_missing_final_host"] == 0
    assert section["channel_map"]["missing_source_channels"] == {}
    assert section["ld_convert_or_ldparser_imported"] is False
    assert section["source_manifest"]["files_sha256"]


@pytest.mark.data
def test_exchange_check_on_the_local_store() -> None:
    from adtfs.core.config import get_settings

    root = get_settings().data_root
    if not (root / "processed" / "acgym").exists():
        pytest.skip("AC-gym data not converted on this machine")
    section = exchange_check(root)
    assert section["raw_sidecars"]["mismatched"] == []
    assert section["processed_sidecars"]["invalid"] == []
    assert section["channel_map"]["missing_source_channels"] == {}
