"""Provenance sidecars for files written by the ingest tool.

The isolated tool environment cannot import ``adtfs``, so this module writes JSON with the fields of the frozen
``adtfs.contracts.ProvenanceRecord`` (contracts 1.1.0): ``file_name``, ``source_url``, ``licence``, ``retrieved_utc``,
``sha256``, ``size_bytes``, ``research_only`` and ``notes``, plus the optional ``source``, ``generated_utc`` and
``tool``. ``adtfs.core.provenance.verify_sidecar`` works on them, and the main-environment tests validate every sidecar
against the contract. The licence is the register identifier ``LicenseRef-F1-timing-data-rights-unclear``; its prose
meaning goes into ``notes``.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from adtfs_ingest import __version__, schema

SIDECAR_SUFFIX = ".provenance.json"
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.name + SIDECAR_SUFFIX)


def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text to ``path`` through a temporary file and an atomic replace."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def with_licence_note(notes: str) -> str:
    """``notes`` followed by the prose licence note (added once)."""
    if schema.LICENCE_NOTE in notes:
        return notes
    return f"{notes}; licence note: {schema.LICENCE_NOTE}" if notes else f"licence note: {schema.LICENCE_NOTE}"


def build_record(
    path: Path, *, source_url: str, retrieved_utc: str, notes: str, licence: str = schema.LICENCE_LABEL
) -> dict[str, Any]:
    return {
        "file_name": path.name,
        "source_url": source_url,
        "licence": licence,
        "retrieved_utc": retrieved_utc,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "research_only": True,
        "notes": with_licence_note(notes),
        "source": schema.SOURCE_LABEL,
        "generated_utc": datetime.now(UTC).isoformat(),
        "tool": f"{schema.TOOL_NAME} {__version__}",
    }


def write_sidecar(
    path: Path, *, source_url: str, retrieved_utc: str, notes: str, licence: str = schema.LICENCE_LABEL
) -> dict[str, Any]:
    """Hash ``path`` and write ``<path>.provenance.json`` next to it; return the record."""
    record = build_record(path, source_url=source_url, retrieved_utc=retrieved_utc, notes=notes, licence=licence)
    write_text_atomic(sidecar_path(path), json.dumps(record, indent=2) + "\n")
    return record


def verify_sidecar(path: Path) -> bool:
    """True when ``path`` exists and matches the SHA-256 and size stored in its sidecar."""
    sidecar = sidecar_path(path)
    if not (path.exists() and sidecar.exists()):
        return False
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    return bool(record.get("sha256") == sha256_file(path) and record.get("size_bytes") == path.stat().st_size)
