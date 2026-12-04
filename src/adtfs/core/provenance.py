"""Provenance sidecars for every downloaded or generated data file.

Each data file ``X`` gets a JSON sidecar ``X.provenance.json`` with its source URL, licence, retrieval time and SHA-256,
so any number reported later can be traced back to its origin.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

SIDECAR_SUFFIX = ".provenance.json"
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


class ProvenanceRecord(BaseModel):
    """Origin and integrity metadata for one data file."""

    file_name: str
    source_url: str
    licence: str
    retrieved_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    sha256: str
    size_bytes: int
    research_only: bool = False
    notes: str = ""


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.name + SIDECAR_SUFFIX)


def write_sidecar(
    path: Path,
    *,
    source_url: str,
    licence: str,
    research_only: bool = False,
    notes: str = "",
) -> ProvenanceRecord:
    """Hash ``path`` and write its provenance sidecar next to it."""
    record = ProvenanceRecord(
        file_name=path.name,
        source_url=source_url,
        licence=licence,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        research_only=research_only,
        notes=notes,
    )
    sidecar_path(path).write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return record


def verify_sidecar(path: Path) -> bool:
    """Return True when the file still matches the SHA-256 stored in its sidecar."""
    sidecar = sidecar_path(path)
    if not sidecar.exists():
        return False
    record = ProvenanceRecord.model_validate(json.loads(sidecar.read_text(encoding="utf-8")))
    return record.sha256 == sha256_file(path)
