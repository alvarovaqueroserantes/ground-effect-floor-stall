"""Reserved contract stubs for layers whose contracts are defined by later milestones (``docs/architecture.md`` §2).

The names and identities are frozen now so that no milestone invents a parallel document; the payloads are filled by a
contract minor bump when the owning milestone starts. Until then a stub accepts only its identity fields and the
``reserved`` marker, so it cannot carry results.

- :class:`StreamState` (L4, M4): per-tick internal state of the streaming shared-covariance IMM (ADR-0001).
- :class:`PosteriorStore` (L4, M4): offline posterior samples and calibration records (DE-MCz, bridge sampling, SBC).
- :class:`SynthWorld` (S1, M3, red team): hashed truth-simulator world configuration with its degraders.
"""

from __future__ import annotations

from typing import Literal

from adtfs.contracts.base import ContractDocument, Identifier, NonEmptyStr, Sha256Hex

__all__ = ["PosteriorStore", "StreamState", "SynthWorld"]


class StreamState(ContractDocument):
    """Reserved stub (L4, milestone M4): internal state of the streaming IMM at one tick."""

    reserved: Literal[True] = True
    """Marker: the payload is defined at milestone M4."""
    reserved_for: Literal["M4"] = "M4"
    """Milestone that defines the payload."""
    session_id: NonEmptyStr
    """Session identifier."""
    model_id: Identifier
    """Model spec used by the streaming kernel."""


class PosteriorStore(ContractDocument):
    """Reserved stub (L4, milestone M4): index of a stored offline posterior and its calibration records."""

    reserved: Literal[True] = True
    """Marker: the payload is defined at milestone M4."""
    reserved_for: Literal["M4"] = "M4"
    """Milestone that defines the payload."""
    store_id: Identifier
    """Posterior-store identifier (referenced by ``ParameterSpec.calibration_ref``)."""
    model_id: Identifier
    """Model spec whose parameters the store holds."""
    pack_id: Identifier
    """Vehicle pack the model is parameterized by."""


class SynthWorld(ContractDocument):
    """Reserved stub (S1, milestone M3, red team): a hashed truth-simulator world configuration."""

    reserved: Literal[True] = True
    """Marker: the payload is defined at milestone M3 by the red team."""
    reserved_for: Literal["M3"] = "M3"
    """Milestone that defines the payload."""
    world_id: Identifier
    """World identifier."""
    config_sha256: Sha256Hex
    """SHA-256 of the world configuration file (hashed worlds, ``docs/roadmap.md`` M3)."""
