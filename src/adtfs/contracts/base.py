"""Base classes, constrained types and the version constant shared by every AD-TFS data contract.

Conventions enforced here (``CLAUDE.md`` "Physics and modelling conventions"; ``docs/equations.md`` §0):

- **Immutability and strict shape.** Every contract is a frozen pydantic v2 model with ``extra='forbid'``; sequences are
  tuples, so a validated contract cannot change after construction.
- **SI units.** Unit strings follow :data:`SI_UNIT_PATTERN` (``m``, ``N*s/m``, ``m/s^2``, ``kg*m^2``, ``1`` for
  dimensionless). Millimetres, km/h, degrees or percent are rejected; conversion happens at ingest.
- **No silent non-finite values.** NaN and infinities are rejected; a missing value is ``None``.
- **Field documentation.** Attribute docstrings (with units) become JSON-schema descriptions.
- **Versioning.** :data:`CONTRACT_VERSION` is the semantic version of the whole contract set. Top-level documents
  (:class:`ContractDocument`) carry a ``contract_version`` field; a payload is accepted when it has the same major
  version and is not newer than the running contracts.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, ClassVar, Final

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, field_validator

__all__ = [
    "CONTRACT_VERSION",
    "KB_FACT_ID_PATTERN",
    "KB_TOPICS",
    "SI_UNIT_PATTERN",
    "AblationId",
    "AdrRef",
    "ContractDocument",
    "ContractModel",
    "Hostname",
    "Identifier",
    "KBFactId",
    "NonEmptyStr",
    "OpenProbability",
    "Probability",
    "SIUnit",
    "SemVer",
    "Sha256Hex",
    "UtcDatetime",
    "UtcNanoseconds",
    "is_compatible_contract_version",
    "parse_semver",
    "relative_close",
]

CONTRACT_VERSION: Final[str] = "1.1.0"
"""Semantic version of the frozen contract set. Any change to a schema or to a contract source file requires a bump and
a new MANIFEST (``contracts/MANIFEST.json`` hashes both)."""

_SEMVER_RE: Final = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")

SI_UNIT_SYMBOLS: Final[tuple[str, ...]] = (
    "kg",
    "mol",
    "cd",
    "rad",
    "sr",
    "Hz",
    "Pa",
    "Ohm",
    "m",
    "s",
    "A",
    "K",
    "N",
    "J",
    "W",
    "C",
    "V",
)
"""Coherent SI symbols accepted in unit strings (base units plus the derived units this project uses)."""

_UNIT_TERM: Final[str] = "(?:" + "|".join(SI_UNIT_SYMBOLS) + ")(?:\\^-?[1-9][0-9]?)?"
SI_UNIT_PATTERN: Final[str] = f"^(?:1|{_UNIT_TERM})(?:[*/]{_UNIT_TERM})*$"
"""Grammar of SI unit strings: ``1`` or terms joined by ``*`` or ``/``; a term is a symbol with optional ``^exp``."""

KB_TOPICS: Final[tuple[str, ...]] = (
    "aero",
    "cfd",
    "groundtruth",
    "hysteresis",
    "oss",
    "realtime",
    "src-aero",
    "src-operators",
    "src-pinns",
    "src-solvers",
    "telemetry",
    "track",
    "vehicle",
)
"""Topic prefixes of fact ids in ``docs/knowledge_base.md`` (fact ids look like ``vehicle-03``)."""

KB_FACT_ID_PATTERN: Final[str] = "^(?:" + "|".join(KB_TOPICS) + ")-[0-9]{2,3}$"

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
"""Lower-case snake_case identifier (names of parameters, channels, levers, packs, catalogue entries)."""

NonEmptyStr = Annotated[str, StringConstraints(pattern=r"\S", max_length=4096)]
"""Free text that contains at least one non-whitespace character."""

SIUnit = Annotated[str, StringConstraints(pattern=SI_UNIT_PATTERN, max_length=64)]
"""SI unit string, see :data:`SI_UNIT_PATTERN`."""

KBFactId = Annotated[str, StringConstraints(pattern=KB_FACT_ID_PATTERN)]
"""Knowledge-base fact id, for example ``vehicle-03`` or ``src-aero-07``."""

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
"""Lower-case hexadecimal SHA-256 digest."""

SemVer = Annotated[str, StringConstraints(pattern=_SEMVER_RE.pattern)]
"""Semantic version ``MAJOR.MINOR.PATCH``."""

AblationId = Annotated[str, StringConstraints(pattern=r"^B[0-9]{1,2}$")]
"""Ablation identifier from ``docs/validation_gates.md`` ("Ablations"), for example ``B16``."""

AdrRef = Annotated[str, StringConstraints(pattern=r"^ADR-[0-9]{4}$")]
"""Architecture decision record reference (``docs/adr/NNNN-*.md``), for example ``ADR-0015``."""

Hostname = Annotated[
    str, StringConstraints(pattern=r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$", max_length=253)
]
"""Lower-case DNS host name, for example ``huggingface.co``."""

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
"""Probability in [0, 1]."""

OpenProbability = Annotated[float, Field(gt=0.0, lt=1.0)]
"""Probability strictly inside (0, 1)."""

UtcNanoseconds = Annotated[int, Field(ge=0, le=2**63 - 1)]
"""Non-negative int64 nanoseconds since the Unix epoch, UTC."""

UtcDatetime = AwareDatetime
"""Timezone-aware datetime; contracts additionally require a zero UTC offset where they say so."""

_CONTRACT_MAJOR: Final[int] = int(CONTRACT_VERSION.split(".", maxsplit=1)[0])
_CONTRACT_VERSION_PATTERN: Final[str] = rf"^{_CONTRACT_MAJOR}\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` into integers; raise ``ValueError`` for anything else."""
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def is_compatible_contract_version(version: str) -> bool:
    """Return True when a payload written against ``version`` can be read by these contracts.

    Compatible means the same major version and not newer than :data:`CONTRACT_VERSION`.
    """
    try:
        payload = parse_semver(version)
    except ValueError:
        return False
    current = parse_semver(CONTRACT_VERSION)
    return payload[0] == current[0] and payload <= current


def relative_close(a: float, b: float, *, rel: float = 1e-9, scale: float = 1.0) -> bool:
    """Return True when ``|a - b| <= rel * max(scale, |a|, |b|)``; used by internal-consistency validators."""
    return math.isclose(a, b, rel_tol=0.0, abs_tol=rel * max(scale, abs(a), abs(b)))


class ContractModel(BaseModel):
    """Base of every AD-TFS contract: frozen, ``extra='forbid'``, finite floats, documented fields."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
        use_attribute_docstrings=True,
    )

    CONTRACT_VERSION: ClassVar[str] = CONTRACT_VERSION


class ContractDocument(ContractModel):
    """Top-level contract that is serialized on its own (file, sidecar, message) and therefore self-versioned."""

    contract_version: Annotated[str, StringConstraints(pattern=_CONTRACT_VERSION_PATTERN)] = CONTRACT_VERSION
    """Contract version (semver) of the payload; same major as, and not newer than, the running contracts."""

    @field_validator("contract_version")
    @classmethod
    def _check_contract_version(cls, value: str) -> str:
        if not is_compatible_contract_version(value):
            raise ValueError(f"contract_version {value!r} is not readable by contracts {CONTRACT_VERSION}")
        return value
