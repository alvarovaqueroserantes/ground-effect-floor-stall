"""Provenance sidecars with the same JSON fields as the frozen contract ``adtfs.contracts.ProvenanceRecord``.

The tool cannot import ``adtfs`` (separate GPL environment), so the sidecar schema is mirrored here: every data file
``X`` gets ``X.provenance.json`` with ``file_name``, ``source_url``, ``licence``, ``retrieved_utc``, ``sha256``,
``size_bytes``, ``research_only`` and ``notes``, in that order. Sidecars of downloaded files add ``final_host``
(orchestrator decision D1, 2026-09-16): the host that finally served the bytes after HTTP redirects, or ``null`` when no
redirect was followed. Sidecars of derived files (Parquet exports, manifests, the listing) have no ``final_host`` key.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SIDECAR_SUFFIX = ".provenance.json"
SIDECAR_FIELDS: tuple[str, ...] = (
    "file_name",
    "source_url",
    "licence",
    "retrieved_utc",
    "sha256",
    "size_bytes",
    "research_only",
    "notes",
)
FINAL_HOST_FIELD = "final_host"
HOST_CHAIN_PATTERN = re.compile(r"Host chain: (?P<chain>[a-z0-9.\- >]+?)\.(?:\s|$)")
BACKFILL_DECISION = "orchestrator decision D1, 2026-09-16"
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def utc_timestamp(moment: datetime | None = None) -> str:
    """ISO-8601 UTC timestamp with a ``Z`` suffix (the pydantic serialization of an aware UTC datetime)."""
    value = (moment or datetime.now(UTC)).astimezone(UTC)
    return value.isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Origin and integrity metadata for one data file.

    ``is_download`` is not serialized: it marks sidecars that carry the ``final_host`` key.
    """

    file_name: str
    source_url: str
    licence: str
    retrieved_utc: str
    sha256: str
    size_bytes: int
    research_only: bool
    notes: str
    final_host: str | None = None
    is_download: bool = False

    def to_json(self) -> dict[str, Any]:
        """Sidecar payload in the contract field order; ``final_host`` only for downloads."""
        payload = asdict(self)
        payload.pop("is_download")
        if not self.is_download:
            payload.pop(FINAL_HOST_FIELD)
        return payload


def final_host_of(host_chain: Sequence[str]) -> str | None:
    """Last hop of a redirect chain, or ``None`` when the first request was served without a redirect."""
    return host_chain[-1] if len(host_chain) > 1 else None


def host_chain_from_notes(notes: str) -> tuple[str, ...] | None:
    """Parse ``Host chain: a -> b.`` from sidecar notes written by :func:`ld_convert.hf_dataset.fetch_url`."""
    match = HOST_CHAIN_PATTERN.search(notes)
    if match is None:
        return None
    return tuple(host.strip() for host in match.group("chain").split("->"))


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.name + SIDECAR_SUFFIX)


def write_record(path: Path, record: ProvenanceRecord) -> None:
    """Write ``record`` as the sidecar of ``path``."""
    sidecar_path(path).write_text(json.dumps(record.to_json(), indent=2) + "\n", encoding="utf-8")


def write_sidecar(
    path: Path,
    *,
    source_url: str,
    licence: str,
    research_only: bool = False,
    notes: str = "",
    retrieved: datetime | None = None,
    sha256: str | None = None,
    host_chain: Sequence[str] | None = None,
) -> ProvenanceRecord:
    """Hash ``path`` (unless ``sha256`` is already known) and write its provenance sidecar next to it.

    Pass ``host_chain`` (request host first) for downloaded files; the sidecar then records ``final_host``.
    """
    record = ProvenanceRecord(
        file_name=path.name,
        source_url=source_url,
        licence=licence,
        retrieved_utc=utc_timestamp(retrieved),
        sha256=sha256 if sha256 is not None else sha256_file(path),
        size_bytes=path.stat().st_size,
        research_only=research_only,
        notes=notes,
        final_host=None if host_chain is None else final_host_of(host_chain),
        is_download=host_chain is not None,
    )
    write_record(path, record)
    return record


def read_sidecar(path: Path) -> ProvenanceRecord:
    """Load the sidecar of ``path``."""
    payload = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    return ProvenanceRecord(
        **{name: payload[name] for name in SIDECAR_FIELDS},
        final_host=payload.get(FINAL_HOST_FIELD),
        is_download=FINAL_HOST_FIELD in payload,
    )


def verify_sidecar(path: Path) -> bool:
    """Return True when the file exists, has a sidecar and still matches the stored SHA-256 and size."""
    if not path.exists() or not sidecar_path(path).exists():
        return False
    record = read_sidecar(path)
    return record.size_bytes == path.stat().st_size and record.sha256 == sha256_file(path)


def backfill_final_host(path: Path, *, moment: datetime | None = None) -> str:
    """Add ``final_host`` to the sidecar of a file downloaded before decision D1, from the host chain in its notes.

    Returns ``"already_present"``, ``"no_host_chain"`` (not a download sidecar; left unchanged), ``"backfilled"`` or
    ``"unverified"`` (the file no longer matches its sidecar; left unchanged). Only the ``final_host`` key and one
    sentence appended to ``notes`` change; ``retrieved_utc``, ``sha256`` and every other field are kept.
    """
    record = read_sidecar(path)
    if record.is_download:
        return "already_present"
    chain = host_chain_from_notes(record.notes)
    if chain is None:
        return "no_host_chain"
    if not verify_sidecar(path):
        return "unverified"
    note = (
        f" final_host backfilled on {utc_timestamp(moment)} from the recorded host chain ({BACKFILL_DECISION}); "
        "the file was not downloaded again."
    )
    write_record(path, replace(record, final_host=final_host_of(chain), is_download=True, notes=record.notes + note))
    return "backfilled"
