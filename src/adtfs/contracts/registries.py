"""Provenance registries: the KB fact registry and the evidence (circularity) registry.

- :class:`KBFactRegistry` (``configs/provenance/kb_facts.yaml``) lists every knowledge-base fact cited by vehicle packs,
  scenarios and the evidence registry, with the verdict and confidence parsed from ``docs/knowledge_base.md`` and the
  SHA-256 of that file, so stale citations are detected.
- :class:`CircularityRegistry` (``configs/provenance/circularity.yaml``) is the evidence registry: evidence used to
  shape priors can never count as validation or plausibility evidence (ADR-0008), and every item is tagged with its
  ground condition and dimensionality. Rules enforced by construction:

  - each dataset subset has one role family: never both prior and validation/plausibility;
  - validation and plausibility items are never consumed by pack parameters;
  - plausibility items name the packs they apply to; labelled-circular items name the prior items that make them
    circular, and only they do;
  - 2D evidence never updates a loop width Delta (ADR-0007 decision 2): its pack consumers are exact parameter names
    without wildcards and never contain :data:`LOOP_WIDTH_NAME_MARKER`.

The loaders and the repository-wide checks (KB parsing, citation collection, scope checks against packs) live in
``adtfs.core.packs``; the models here are the frozen schemas they validate against.
"""

from __future__ import annotations

import fnmatch
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Final, Literal, Protocol, Self

from pydantic import Field, model_validator

from adtfs.contracts.base import ContractDocument, ContractModel, Identifier, KBFactId, NonEmptyStr, SemVer, Sha256Hex
from adtfs.contracts.enums import EvidenceRole, GroundCondition, KBConfidence, KBVerdict
from adtfs.contracts.parameters import ensure_unique_values

__all__ = [
    "EVALUATION_ROLES",
    "EVIDENCE_CONSUMER_PATTERN",
    "LOOP_WIDTH_NAME_MARKER",
    "CircularityRegistry",
    "CitationLike",
    "EvidenceDimension",
    "EvidenceItem",
    "KBFactRecord",
    "KBFactRegistry",
    "ScopeRestriction",
]

EVALUATION_ROLES: Final[frozenset[EvidenceRole]] = frozenset({EvidenceRole.VALIDATION, EvidenceRole.PLAUSIBILITY})
"""Roles that evaluate models; evidence in these roles never shapes priors."""

EVIDENCE_CONSUMER_PATTERN: Final[str] = (
    r"^(?:pack:(?P<pack>\*|[a-z][a-z0-9_]*)\.(?P<name>\*|[a-z][a-z0-9_]*)"
    r"|gate:G(?:-inv|[0-9]{1,2})(?:\s.*)?|doc:\S.*|scenario:[a-z][a-z0-9_]*)$"
)
"""Grammar of evidence consumers: ``pack:<pack_id>.<name>`` (``*`` wildcards), ``gate:G<n> ...``, ``doc:...`` or
``scenario:<id>``."""

LOOP_WIDTH_NAME_MARKER: Final[str] = "loop_width"
"""Substring that marks loop-width parameters (Delta) in pack parameter names."""

_CONSUMER_RE: Final = re.compile(EVIDENCE_CONSUMER_PATTERN)

EvidenceDimension = Literal["2D", "3D", "full_scale", "not_applicable"]
"""Dimensionality tag of an evidence item (ADR-0007)."""


class CitationLike(Protocol):
    """Anything that cites KB facts from a pack element (``adtfs.core.packs.Citation`` satisfies it)."""

    @property
    def pack_id(self) -> str:
        """Pack id of the citing element."""
        ...

    @property
    def name(self) -> str:
        """Name of the citing element."""
        ...

    @property
    def kb_fact_ids(self) -> Sequence[str]:
        """Cited KB fact ids."""
        ...


class KBFactRecord(ContractModel):
    """Registry entry for one cited KB fact: its tags as parsed from the KB and who cites it."""

    verdict: KBVerdict
    """Verification verdict parsed from the KB."""
    confidence: KBConfidence
    """Confidence grade parsed from the KB."""
    critical: bool
    """Critical tag parsed from the KB."""
    topic: NonEmptyStr
    """KB topic."""
    section: NonEmptyStr
    """KB section title."""
    line: int = Field(ge=1)
    """Line of the fact in the KB file whose hash is recorded in the registry."""
    source_url: str | None = None
    """Last URL cited by the fact."""
    cited_by: tuple[NonEmptyStr, ...] = Field(min_length=1)
    """Citing configs: ``pack:<pack_id>``, ``scenario:<scenario_id>`` or ``circularity:<item_id>``."""


class KBFactRegistry(ContractDocument):
    """Every KB fact cited by vehicle packs, scenarios and the evidence registry, with parsed verdicts."""

    registry_id: Literal["kb_facts"] = "kb_facts"
    """Registry discriminator."""
    knowledge_base: NonEmptyStr
    """Repository-relative path of the knowledge base."""
    knowledge_base_sha256: Sha256Hex
    """SHA-256 of the knowledge base the registry was generated from (stale registries are detected)."""
    generated_by: NonEmptyStr
    """Command that regenerates the registry."""
    facts: dict[KBFactId, KBFactRecord]
    """Cited facts by id."""

    @model_validator(mode="after")
    def _topics(self) -> Self:
        for fact_id, record in self.facts.items():
            if fact_id.rsplit("-", 1)[0] != record.topic:
                raise ValueError(f"KB fact {fact_id!r} is recorded under topic {record.topic!r}")
        return self


class EvidenceItem(ContractModel):
    """One evidence subset with exactly one role, its KB facts, ground condition, dimensionality and consumers."""

    item_id: Identifier
    """Unique item id."""
    role: EvidenceRole
    """Single role of the item."""
    dataset_key: Identifier
    """Underlying dataset or publication (items sharing it must not mix prior and evaluation roles per subset)."""
    subset_key: Identifier
    """Subset of the dataset carried by this item."""
    description: NonEmptyStr
    """What the evidence is."""
    source: NonEmptyStr
    """Bibliographic or data source."""
    kb_fact_ids: tuple[KBFactId, ...] = ()
    """KB facts carrying the evidence."""
    ground_condition: GroundCondition
    """Ground simulation of aero evidence (moving vs fixed ground, unknown when not reported)."""
    dimension: EvidenceDimension
    """Dimensionality tag (ADR-0007)."""
    consumers: tuple[NonEmptyStr, ...] = Field(min_length=1)
    """``pack:<pack_id>.<name>`` (``*`` wildcards), ``gate:G<n> ...``, ``doc:...`` or ``scenario:<id>``."""
    applies_to_packs: tuple[Identifier, ...] = ()
    """Packs the item is restricted to; empty means all packs."""
    circular_with: tuple[Identifier, ...] = ()
    """Prior items that make a labelled-circular check circular."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        owner = f"evidence item {self.item_id!r}"
        ensure_unique_values(self.kb_fact_ids, f"KB fact ids in {owner}")
        ensure_unique_values(self.consumers, f"consumers in {owner}")
        for consumer in self.consumers:
            if _CONSUMER_RE.match(consumer) is None:
                raise ValueError(f"{owner}: malformed consumer {consumer!r}")
        if self.role in EVALUATION_ROLES and self.pack_consumers():
            raise ValueError(f"{owner}: {self.role} evidence cannot be consumed by pack parameters")
        if self.role is EvidenceRole.PLAUSIBILITY and not self.applies_to_packs:
            raise ValueError(f"{owner}: plausibility evidence must name the packs it applies to")
        if (self.role is EvidenceRole.LABELLED_CIRCULAR) != bool(self.circular_with):
            raise ValueError(f"{owner}: circular_with is required for, and only for, labelled_circular items")
        if self.dimension == "2D":
            for pack, name in self.pack_consumers():
                if "*" in name or LOOP_WIDTH_NAME_MARKER in name:
                    raise ValueError(
                        f"{owner}: 2D evidence never updates a loop width (ADR-0007 decision 2); consumer "
                        f"'pack:{pack}.{name}' must name a non-loop-width parameter exactly, without wildcards"
                    )
        return self

    def pack_consumers(self) -> list[tuple[str, str]]:
        """``(pack_id, name)`` pairs of pack consumers (``*`` allowed)."""
        pairs: list[tuple[str, str]] = []
        for consumer in self.consumers:
            match = _CONSUMER_RE.match(consumer)
            if match is not None and match.group("pack") is not None:
                pairs.append((match.group("pack"), match.group("name")))
        return pairs

    def consumes(self, pack_id: str, name: str) -> bool:
        """True when a pack consumer matches ``pack_id`` and element ``name``."""
        return any(
            fnmatch.fnmatchcase(pack_id, pack) and fnmatch.fnmatchcase(name, pattern)
            for pack, pattern in self.pack_consumers()
        )

    def applies_to(self, pack_id: str) -> bool:
        """True when the item constrains ``pack_id``."""
        return not self.applies_to_packs or pack_id in self.applies_to_packs


class ScopeRestriction(ContractModel):
    """KB facts that only some packs may cite (optionally only on parameters whose names contain a marker)."""

    restriction_id: Identifier
    """Unique restriction id."""
    kb_fact_ids: tuple[KBFactId, ...] = Field(min_length=1)
    """Restricted facts."""
    allowed_packs: tuple[Identifier, ...] = ()
    """Packs allowed to cite the facts; empty means none."""
    parameter_name_markers: tuple[NonEmptyStr, ...] = ()
    """If given, the restriction applies only to elements whose names contain one of the markers."""
    reason: NonEmptyStr
    """Why (ADR or gate reference)."""

    def violated_by(self, citation: CitationLike) -> bool:
        """True when ``citation`` cites a restricted fact from a pack or element outside the allowed scope."""
        if citation.pack_id in self.allowed_packs or not set(self.kb_fact_ids) & set(citation.kb_fact_ids):
            return False
        return not self.parameter_name_markers or any(marker in citation.name for marker in self.parameter_name_markers)


class CircularityRegistry(ContractDocument):
    """Evidence registry separating evidence used for priors from evidence used for validation (ADR-0008)."""

    registry_id: Literal["circularity"] = "circularity"
    """Registry discriminator."""
    version: SemVer
    """Registry content version."""
    description: NonEmptyStr
    """Purpose and rules."""
    items: tuple[EvidenceItem, ...] = Field(min_length=1)
    """Evidence items."""
    scope_restrictions: tuple[ScopeRestriction, ...] = ()
    """Pack scope restrictions on KB facts."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        ensure_unique_values((item.item_id for item in self.items), "evidence item ids")
        ensure_unique_values((item.restriction_id for item in self.scope_restrictions), "scope restriction ids")
        conflicts = self.role_conflicts()
        if conflicts:
            raise ValueError("; ".join(conflicts))
        by_id = {item.item_id: item for item in self.items}
        for item in self.items:
            for other in item.circular_with:
                if other not in by_id or by_id[other].role is not EvidenceRole.PRIOR:
                    raise ValueError(f"evidence item {item.item_id!r}: circular_with {other!r} is not a prior item")
        return self

    def role_conflicts(self) -> list[str]:
        """Dataset subsets used both to shape priors and as validation or plausibility evidence."""
        roles: dict[tuple[str, str], set[EvidenceRole]] = defaultdict(set)
        for item in self.items:
            roles[(item.dataset_key, item.subset_key)].add(item.role)
        return [
            f"dataset subset {dataset}/{subset} is used both as prior and as "
            f"{sorted(str(role) for role in found & EVALUATION_ROLES)}"
            for (dataset, subset), found in sorted(roles.items())
            if EvidenceRole.PRIOR in found and found & EVALUATION_ROLES
        ]

    def item(self, item_id: str) -> EvidenceItem:
        """Return item ``item_id``; ``KeyError`` when absent."""
        for entry in self.items:
            if entry.item_id == item_id:
                return entry
        raise KeyError(f"circularity registry has no item {item_id!r}")

    def items_consumed_by(self, pack_id: str, name: str) -> tuple[EvidenceItem, ...]:
        """Evidence items whose pack consumers match parameter ``name`` of pack ``pack_id``."""
        return tuple(item for item in self.items if item.consumes(pack_id, name))
