from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ld_convert.provenance import (
    FINAL_HOST_FIELD,
    SIDECAR_FIELDS,
    backfill_final_host,
    final_host_of,
    host_chain_from_notes,
    read_sidecar,
    sha256_file,
    sidecar_path,
    utc_timestamp,
    verify_sidecar,
    write_sidecar,
)

# Required field order of adtfs.contracts.ProvenanceRecord (the tool cannot import adtfs; this mirrors it).
ADTFS_PROVENANCE_FIELDS = (
    "file_name",
    "source_url",
    "licence",
    "retrieved_utc",
    "sha256",
    "size_bytes",
    "research_only",
    "notes",
)
PRE_D1_NOTES = (
    "AssettoCorsaGym dataset. Downloaded by tools/ld_convert (GPL-3.0 external tool). "
    "Host chain: huggingface.co -> us.aws.cdn.hf.co. Verification: SHA-256 equals the LFS oid in the repository tree."
)


def test_derived_sidecar_fields_match_contract(tmp_path: Path) -> None:
    data = tmp_path / "file.bin"
    data.write_bytes(b"abc")
    write_sidecar(data, source_url="https://example.invalid/file.bin", licence="CC-BY-4.0", notes="n")
    payload = json.loads(sidecar_path(data).read_text(encoding="utf-8"))
    assert tuple(payload) == ADTFS_PROVENANCE_FIELDS == SIDECAR_FIELDS
    assert payload["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert payload["size_bytes"] == 3
    assert payload["retrieved_utc"].endswith("Z")
    record = read_sidecar(data)
    assert record.licence == "CC-BY-4.0"
    assert not record.is_download
    assert record.final_host is None


@pytest.mark.parametrize(
    ("chain", "expected"),
    [(("huggingface.co", "us.aws.cdn.hf.co"), "us.aws.cdn.hf.co"), (("raw.githubusercontent.com",), None)],
)
def test_download_sidecar_records_final_host(tmp_path: Path, chain: tuple[str, ...], expected: str | None) -> None:
    data = tmp_path / "file.ld"
    data.write_bytes(b"payload")
    write_sidecar(data, source_url="https://huggingface.co/datasets/x", licence="CC-BY-4.0", host_chain=chain)
    payload = json.loads(sidecar_path(data).read_text(encoding="utf-8"))
    assert tuple(payload) == (*ADTFS_PROVENANCE_FIELDS, FINAL_HOST_FIELD)
    assert payload[FINAL_HOST_FIELD] == expected
    record = read_sidecar(data)
    assert record.is_download
    assert record.final_host == expected


def test_host_chain_parsing() -> None:
    assert host_chain_from_notes(PRE_D1_NOTES) == ("huggingface.co", "us.aws.cdn.hf.co")
    assert host_chain_from_notes("x. Host chain: raw.githubusercontent.com. Verification: none.") == (
        "raw.githubusercontent.com",
    )
    assert host_chain_from_notes("Host chain: huggingface.co -> huggingface.co.") == (
        "huggingface.co",
        "huggingface.co",
    )
    assert host_chain_from_notes("Channel manifest of x.ld") is None
    assert final_host_of(("huggingface.co",)) is None
    assert final_host_of(("huggingface.co", "huggingface.co")) == "huggingface.co"


def test_backfill_adds_final_host_and_keeps_other_fields(tmp_path: Path) -> None:
    data = tmp_path / "stint_1.ld"
    data.write_bytes(b"motec")
    write_sidecar(data, source_url="https://huggingface.co/datasets/x/s.ld", licence="CC-BY-4.0", notes=PRE_D1_NOTES)
    before = json.loads(sidecar_path(data).read_text(encoding="utf-8"))
    moment = datetime(2026, 9, 16, 12, 0, tzinfo=UTC)
    assert backfill_final_host(data, moment=moment) == "backfilled"
    after = json.loads(sidecar_path(data).read_text(encoding="utf-8"))
    assert after[FINAL_HOST_FIELD] == "us.aws.cdn.hf.co"
    assert {k: after[k] for k in SIDECAR_FIELDS if k != "notes"} == {
        k: before[k] for k in SIDECAR_FIELDS if k != "notes"
    }
    assert after["notes"].startswith(PRE_D1_NOTES)
    assert "2026-09-16T12:00:00Z" in after["notes"]
    assert host_chain_from_notes(after["notes"]) == ("huggingface.co", "us.aws.cdn.hf.co")
    assert backfill_final_host(data) == "already_present"
    assert verify_sidecar(data)


def test_backfill_refuses_changed_files_and_ignores_derived_sidecars(tmp_path: Path) -> None:
    changed = tmp_path / "changed.ld"
    changed.write_bytes(b"original")
    write_sidecar(changed, source_url="u", licence="l", notes=PRE_D1_NOTES)
    changed.write_bytes(b"tampered")
    assert backfill_final_host(changed) == "unverified"
    assert FINAL_HOST_FIELD not in json.loads(sidecar_path(changed).read_text(encoding="utf-8"))
    derived = tmp_path / "rate_50hz.parquet"
    derived.write_bytes(b"table")
    write_sidecar(derived, source_url="u", licence="l", notes="Derived from x.ld")
    assert backfill_final_host(derived) == "no_host_chain"
    assert FINAL_HOST_FIELD not in json.loads(sidecar_path(derived).read_text(encoding="utf-8"))


def test_verify_detects_modification(tmp_path: Path) -> None:
    data = tmp_path / "file.bin"
    data.write_bytes(b"payload")
    write_sidecar(data, source_url="u", licence="l")
    assert verify_sidecar(data)
    data.write_bytes(b"payload-modified")
    assert not verify_sidecar(data)
    assert not verify_sidecar(tmp_path / "missing.bin")


def test_known_digest_is_trusted_without_rehash(tmp_path: Path) -> None:
    data = tmp_path / "file.bin"
    data.write_bytes(b"abc")
    record = write_sidecar(data, source_url="u", licence="l", sha256=sha256_file(data))
    assert record.sha256 == sha256_file(data)


def test_utc_timestamp_format() -> None:
    assert utc_timestamp(datetime(2026, 9, 14, 8, 0, 0, tzinfo=UTC)) == "2026-09-14T08:00:00Z"
