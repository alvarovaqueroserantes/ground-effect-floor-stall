"""Smoke tests for the M0 core utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

import adtfs
from adtfs.core.config import Settings
from adtfs.core.provenance import sha256_file, sidecar_path, verify_sidecar, write_sidecar


def test_version_is_exposed() -> None:
    assert adtfs.__version__ == "0.0.1"


def test_data_root_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ADTFS_DATA_ROOT", str(tmp_path))
    settings = Settings()
    assert settings.data_root == tmp_path
    assert settings.gpu_lock_path == tmp_path / ".gpu.lock"


@given(payload=st.binary(max_size=4096))
def test_sha256_matches_hashlib(payload: bytes, tmp_path_factory: pytest.TempPathFactory) -> None:
    path = tmp_path_factory.mktemp("sha") / "blob.bin"
    path.write_bytes(payload)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_sidecar_roundtrip_detects_tampering(tmp_path: Path) -> None:
    data = tmp_path / "sample.csv"
    data.write_text("t,v\n0,1\n", encoding="utf-8")
    record = write_sidecar(data, source_url="https://example.org/sample.csv", licence="CC-BY-4.0")
    assert sidecar_path(data).exists()
    assert record.size_bytes == data.stat().st_size
    assert verify_sidecar(data)
    data.write_text("t,v\n0,2\n", encoding="utf-8")
    assert not verify_sidecar(data)
