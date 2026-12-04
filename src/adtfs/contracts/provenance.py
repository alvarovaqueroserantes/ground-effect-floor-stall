"""Provenance record: the JSON sidecar written next to every downloaded or generated data file (L0).

Every data file ``X`` under ``ADTFS_DATA_ROOT`` has a sidecar ``X.provenance.json`` with its source URL, licence,
retrieval time and SHA-256 (``CLAUDE.md`` "Environment"), so any reported number traces back to its origin. The fields
are written by ``adtfs.core.provenance`` and mirrored by the isolated tool environments (``tools/ingest_fastf1``,
``tools/ld_convert``), which cannot import ``adtfs``; their informational extras (``source``, ``generated_utc``,
``tool``) and the redirect ``final_host`` of Hugging Face LFS downloads (orchestrator decision D1, 2026-09-16) are
optional fields here, so every sidecar validates against one frozen schema. Sidecars never embed personal data or
secrets.
"""

from __future__ import annotations

from typing import Self

from pydantic import NonNegativeInt, model_validator

from adtfs.contracts.base import ContractDocument, Hostname, NonEmptyStr, Sha256Hex, UtcDatetime
from adtfs.contracts.enums import GroundCondition

__all__ = ["PROVENANCE_SIDECAR_SUFFIX", "ProvenanceRecord"]

PROVENANCE_SIDECAR_SUFFIX = ".provenance.json"
"""File-name suffix of a provenance sidecar: ``<data file name>.provenance.json``."""


class ProvenanceRecord(ContractDocument):
    """Origin and integrity metadata of one data file."""

    file_name: NonEmptyStr
    """Name of the data file the sidecar describes (no directory)."""
    source_url: NonEmptyStr
    """URL the file was retrieved from, or the generator reference for self-generated files."""
    licence: NonEmptyStr
    """Licence expression (SPDX id or ``LicenseRef-...`` with the owner's terms, see ``docs/license_register.md``)."""
    retrieved_utc: UtcDatetime
    """Retrieval (or generation) time, UTC."""
    sha256: Sha256Hex
    """SHA-256 of the file bytes."""
    size_bytes: NonNegativeInt
    """File size [bytes]."""
    research_only: bool = False
    """True when the licence restricts the data to research use."""
    notes: str = ""
    """Free-text notes (for example the redirect host chain of a download)."""
    source: NonEmptyStr | None = None
    """Informational label of the data source written by tool environments (e.g. the FastF1 live-timing feed)."""
    generated_utc: UtcDatetime | None = None
    """Time the derived file was generated, UTC, when it differs from the retrieval time."""
    tool: NonEmptyStr | None = None
    """Tool name and version that wrote the file."""
    final_host: Hostname | None = None
    """Host that finally served the bytes after HTTP redirects (e.g. the Hugging Face LFS CDN ``us.aws.cdn.hf.co``);
    ``None`` when no redirect was followed."""
    ground_condition: GroundCondition | None = None
    """Ground simulation of CFD or wind-tunnel data files; ``None`` for data that is not aero evidence."""

    @model_validator(mode="after")
    def _utc(self) -> Self:
        for label, stamp in (("retrieved_utc", self.retrieved_utc), ("generated_utc", self.generated_utc)):
            if stamp is None:
                continue
            offset = stamp.utcoffset()
            if offset is None or offset.total_seconds() != 0.0:
                raise ValueError(f"{label} must be expressed in UTC (zero offset)")
        if "/" in self.file_name or "\\" in self.file_name:
            raise ValueError("file_name is a bare file name without directories")
        return self
