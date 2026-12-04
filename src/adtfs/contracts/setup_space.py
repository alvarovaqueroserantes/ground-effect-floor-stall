"""Legal setup space of a vehicle pack: levers with continuous, integer or catalogue domains.

F2/F3 teams may change only supplier-listed springs and torsion bars, damper clicks and valves, solid packers and bump
rubbers, camber spacers, anti-roll bars and user-manual wing configurations (KB ``vehicle-07``; adjustable ARBs,
KB ``vehicle-05``). Tyre pressure stays at or above the supplier minimum (``docs/architecture.md`` §2 L6). There is no
independent heave-spring lever (``docs/architecture.md`` lead-engineer override 7). Until the Dallara user manuals are
supplied the catalogues are placeholders (``docs/architecture.md`` "Honest limitations"), which
:attr:`SetupSpace.uses_placeholder_catalogue` exposes so decisions can be labelled.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, PositiveFloat, model_validator

from adtfs.contracts.base import ContractModel, Identifier, KBFactId, NonEmptyStr, SIUnit
from adtfs.contracts.enums import Axle, Legality, ParameterStatus, ProvenanceClass, SetupLeverKind
from adtfs.contracts.parameters import ParameterSpec, ensure_unique_names, ensure_unique_values

__all__ = [
    "CatalogueDomain",
    "CatalogueEntry",
    "ContinuousDomain",
    "DiscreteCatalogue",
    "IntegerDomain",
    "LeverDomain",
    "LeverSetting",
    "SetupLever",
    "SetupSpace",
]


def _check_status_provenance(owner: str, status: ParameterStatus, provenance: ProvenanceClass, notes: str) -> None:
    if (status is ParameterStatus.PLACEHOLDER) != (provenance is ProvenanceClass.PLACEHOLDER):
        raise ValueError(f"{owner}: placeholder status and placeholder provenance go together")
    if status is ParameterStatus.PLACEHOLDER and not notes.strip():
        raise ValueError(f"{owner}: a placeholder must explain what is missing in 'notes'")


class ContinuousDomain(ContractModel):
    """Continuous lever range [lower, upper] in the lever's SI unit, with an optional adjustment step."""

    kind: Literal["continuous"] = "continuous"
    """Discriminator."""
    lower: float
    """Lowest legal setting, in the lever unit (e.g. the minimum tyre pressure in Pa)."""
    upper: float
    """Highest legal setting (> lower), in the lever unit."""
    step: PositiveFloat | None = None
    """Adjustment resolution, in the lever unit; ``None`` for effectively continuous adjustment."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.lower < self.upper:
            raise ValueError(f"continuous domain needs lower < upper, got [{self.lower}, {self.upper}]")
        return self

    def contains(self, value: float) -> bool:
        """True when ``value`` lies inside [lower, upper] (steps are not enforced)."""
        return math.isfinite(value) and self.lower <= value <= self.upper


class IntegerDomain(ContractModel):
    """Integer lever positions lower..upper inclusive (e.g. damper clicks); dimensionless."""

    kind: Literal["integer"] = "integer"
    """Discriminator."""
    lower: int
    """Lowest legal position."""
    upper: int
    """Highest legal position (> lower)."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.lower < self.upper:
            raise ValueError(f"integer domain needs lower < upper, got [{self.lower}, {self.upper}]")
        return self

    def contains(self, value: float) -> bool:
        """True when ``value`` is an integer position inside the domain."""
        return math.isfinite(value) and float(value).is_integer() and self.lower <= value <= self.upper


class CatalogueDomain(ContractModel):
    """Lever restricted to the entries of a discrete supplier catalogue."""

    kind: Literal["catalogue"] = "catalogue"
    """Discriminator."""
    catalogue_id: Identifier
    """Id of the :class:`DiscreteCatalogue` in the same setup space."""


LeverDomain = Annotated[ContinuousDomain | IntegerDomain | CatalogueDomain, Field(discriminator="kind")]
"""Discriminated union of lever domains, keyed by ``kind``."""


class CatalogueEntry(ContractModel):
    """One supplier catalogue item: spring, torsion bar, bump rubber, damper valve, ARB blade or wing configuration."""

    entry_id: Identifier
    """Entry id, unique within its catalogue."""
    label: str = ""
    """Human-readable label, e.g. the supplier part name."""
    properties: tuple[ParameterSpec, ...] = Field(min_length=1)
    """Physical properties of the entry (e.g. rate in N/m, free gap in m), each with prior, source and status."""

    @model_validator(mode="after")
    def _unique(self) -> Self:
        ensure_unique_names(self.properties, f"property names in catalogue entry {self.entry_id!r}")
        return self


class DiscreteCatalogue(ContractModel):
    """A discrete catalogue of legal parts or configurations for one lever kind."""

    catalogue_id: Identifier
    """Catalogue id, unique within the setup space."""
    lever_kind: SetupLeverKind
    """Kind of lever this catalogue serves."""
    entries: tuple[CatalogueEntry, ...] = Field(min_length=1)
    """Legal entries."""
    status: ParameterStatus
    """Status of the catalogue as a whole (``placeholder`` until the supplier manual is available)."""
    provenance_class: ProvenanceClass
    """Provenance class of the catalogue."""
    kb_fact_ids: tuple[KBFactId, ...] = ()
    """Knowledge-base fact ids supporting the catalogue."""
    regulation_ref: NonEmptyStr | None = None
    """Regulation article that makes the catalogue binding (e.g. F2 TR Art. 10.3)."""
    notes: str = ""
    """Free-text notes; mandatory explanation for placeholders."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        owner = f"catalogue {self.catalogue_id!r}"
        ensure_unique_values((entry.entry_id for entry in self.entries), f"entry ids in {owner}")
        _check_status_provenance(owner, self.status, self.provenance_class, self.notes)
        if self.status is not ParameterStatus.PLACEHOLDER and not (self.kb_fact_ids or self.regulation_ref):
            raise ValueError(f"{owner}: cite a KB fact id or a regulation_ref")
        return self

    def entry(self, entry_id: str) -> CatalogueEntry:
        """Return the entry ``entry_id``; ``KeyError`` when absent."""
        for item in self.entries:
            if item.entry_id == entry_id:
                return item
        raise KeyError(f"catalogue {self.catalogue_id!r} has no entry {entry_id!r}")

    @property
    def is_placeholder(self) -> bool:
        """True when the catalogue or any entry property is a placeholder."""
        return self.status is ParameterStatus.PLACEHOLDER or any(
            prop.status is ParameterStatus.PLACEHOLDER for item in self.entries for prop in item.properties
        )


class SetupLever(ContractModel):
    """A legal setup lever with its domain and baseline setting.

    Continuous levers use their physical SI unit; integer and catalogue levers are selectors with unit ``1``. The
    baseline is a number for continuous and integer domains and an entry id for catalogue domains.
    """

    name: Identifier
    """Unique lever name, e.g. ``front_torsion_bar`` or ``rear_packer_gap``."""
    kind: SetupLeverKind
    """Kind of lever."""
    axle: Axle
    """Axle the lever acts on."""
    unit: SIUnit
    """SI unit of settings: physical unit for continuous levers, ``1`` for integer and catalogue levers."""
    domain: LeverDomain
    """Legal domain of the lever."""
    baseline: float | Identifier
    """Baseline setting: a number in ``unit`` (continuous/integer) or a catalogue entry id."""
    status: ParameterStatus
    """Status of the lever range (``placeholder`` until the supplier manual is available)."""
    provenance_class: ProvenanceClass
    """Provenance class of the lever range."""
    kb_fact_ids: tuple[KBFactId, ...] = ()
    """Knowledge-base fact ids supporting the lever and its range."""
    regulation_ref: NonEmptyStr | None = None
    """Regulation article that makes the lever legal."""
    notes: str = ""
    """Free-text notes; mandatory explanation for placeholders."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        owner = f"lever {self.name!r}"
        _check_status_provenance(owner, self.status, self.provenance_class, self.notes)
        if self.status is not ParameterStatus.PLACEHOLDER and not (self.kb_fact_ids or self.regulation_ref):
            raise ValueError(f"{owner}: cite a KB fact id or a regulation_ref")
        domain = self.domain
        if isinstance(domain, CatalogueDomain):
            if self.unit != "1" or not isinstance(self.baseline, str):
                raise ValueError(f"{owner}: catalogue levers use unit '1' and an entry id as baseline")
            return self
        if isinstance(self.baseline, str):
            raise ValueError(f"{owner}: numeric domains need a numeric baseline")
        if isinstance(domain, IntegerDomain) and self.unit != "1":
            raise ValueError(f"{owner}: integer levers are dimensionless selectors (unit '1')")
        if not domain.contains(self.baseline):
            raise ValueError(f"{owner}: baseline {self.baseline} is outside the legal domain")
        return self


class LeverSetting(ContractModel):
    """A setting of one lever: a number for continuous/integer levers or a catalogue entry id."""

    lever: Identifier
    """Name of the lever in the pack's setup space."""
    value: float | None = None
    """Numeric setting in the lever unit; mutually exclusive with ``entry_id``."""
    entry_id: Identifier | None = None
    """Catalogue entry id; mutually exclusive with ``value``."""

    @model_validator(mode="after")
    def _one_of(self) -> Self:
        if (self.value is None) == (self.entry_id is None):
            raise ValueError(f"setting of lever {self.lever!r}: give exactly one of 'value' and 'entry_id'")
        return self


class SetupSpace(ContractModel):
    """Legal setup levers and the discrete catalogues they draw from."""

    levers: tuple[SetupLever, ...] = Field(min_length=1)
    """Legal levers; names are unique."""
    catalogues: tuple[DiscreteCatalogue, ...] = ()
    """Discrete catalogues referenced by catalogue levers; ids are unique."""

    @model_validator(mode="after")
    def _references(self) -> Self:
        ensure_unique_values((lever.name for lever in self.levers), "lever names")
        ensure_unique_values((cat.catalogue_id for cat in self.catalogues), "catalogue ids")
        catalogues = {cat.catalogue_id: cat for cat in self.catalogues}
        for lever in self.levers:
            if not isinstance(lever.domain, CatalogueDomain):
                continue
            catalogue = catalogues.get(lever.domain.catalogue_id)
            if catalogue is None:
                raise ValueError(f"lever {lever.name!r} references unknown catalogue {lever.domain.catalogue_id!r}")
            if catalogue.lever_kind is not lever.kind:
                raise ValueError(f"lever {lever.name!r} ({lever.kind}) uses a {catalogue.lever_kind} catalogue")
            try:
                catalogue.entry(str(lever.baseline))
            except KeyError as exc:
                raise ValueError(f"lever {lever.name!r}: baseline is not an entry of its catalogue") from exc
        return self

    def lever(self, name: str) -> SetupLever:
        """Return lever ``name``; ``KeyError`` when absent."""
        for item in self.levers:
            if item.name == name:
                return item
        raise KeyError(f"setup space has no lever {name!r}")

    def catalogue(self, catalogue_id: str) -> DiscreteCatalogue:
        """Return catalogue ``catalogue_id``; ``KeyError`` when absent."""
        for item in self.catalogues:
            if item.catalogue_id == catalogue_id:
                return item
        raise KeyError(f"setup space has no catalogue {catalogue_id!r}")

    @property
    def uses_placeholder_catalogue(self) -> bool:
        """True when any lever range or catalogue is still a placeholder."""
        return any(lever.status is ParameterStatus.PLACEHOLDER for lever in self.levers) or any(
            cat.is_placeholder for cat in self.catalogues
        )

    def legality(self, setting: LeverSetting) -> Legality:
        """Classify ``setting`` as legal, legal only within the placeholder catalogue, or illegal."""
        try:
            lever = self.lever(setting.lever)
        except KeyError:
            return Legality.ILLEGAL
        domain = lever.domain
        placeholder = lever.status is ParameterStatus.PLACEHOLDER
        if isinstance(domain, CatalogueDomain):
            if setting.entry_id is None:
                return Legality.ILLEGAL
            catalogue = self.catalogue(domain.catalogue_id)
            try:
                catalogue.entry(setting.entry_id)
            except KeyError:
                return Legality.ILLEGAL
            placeholder = placeholder or catalogue.is_placeholder
        elif setting.value is None or not domain.contains(setting.value):
            return Legality.ILLEGAL
        return Legality.LEGAL_PLACEHOLDER_CATALOGUE if placeholder else Legality.LEGAL
