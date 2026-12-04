"""Parameter specification: one scalar pack parameter with its value or prior, source, status and provenance.

G1 requires 100 % of pack parameters to carry a prior, a source, a status and a provenance class with its ground
condition (``docs/validation_gates.md``). A parameter given as a plain ``value`` carries the degenerate prior
:class:`~adtfs.contracts.priors.Fixed`; see :attr:`ParameterSpec.effective_prior`. Sourced values and priors must cite
knowledge-base fact ids, a regulation article, an architecture decision record or a calibration record (``CLAUDE.md``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self

from pydantic import model_validator

from adtfs.contracts.base import AdrRef, ContractModel, Identifier, KBFactId, NonEmptyStr, SIUnit
from adtfs.contracts.enums import Datum, GroundCondition, ParameterStatus, ProvenanceClass
from adtfs.contracts.priors import Fixed, Prior

__all__ = ["ParameterSpec", "ensure_unique_names", "ensure_unique_values"]


def ensure_unique_values(values: Iterable[str], what: str) -> None:
    """Raise ``ValueError`` naming the duplicates when ``values`` contains repeated entries."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    if duplicates:
        raise ValueError(f"duplicate {what}: {', '.join(sorted(duplicates))}")


def ensure_unique_names(specs: Iterable[ParameterSpec], what: str = "parameter names") -> None:
    """Raise ``ValueError`` when two parameter specs share a name."""
    ensure_unique_values((spec.name for spec in specs), what)


class ParameterSpec(ContractModel):
    """A scalar model parameter in SI units with its prior, sources, status, provenance class and ground condition.

    Exactly one of ``value`` and ``prior`` is given. Consistency rules enforced at construction:

    - ``fixed_by_regulation`` needs provenance ``regulation`` and a ``regulation_ref``;
    - ``official`` needs provenance ``official_spec`` or ``regulation``;
    - ``placeholder`` status and ``placeholder`` provenance imply each other, and a placeholder explains itself in
      ``notes``;
    - ``calibrated`` needs a ``calibration_ref``;
    - every non-placeholder parameter cites at least one source (KB fact id, regulation article, ADR or calibration
      record);
    - the ground condition is allowed by the provenance class (CFD and wind-tunnel classes fix it, regulation values
      are ``not_applicable``);
    - a parameter with a ``datum`` is a height and must be in metres; a ``station`` names a longitudinal location and
      is only meaningful for lengths in metres.
    """

    name: Identifier
    """Unique snake_case parameter name within its pack or catalogue entry."""
    unit: SIUnit
    """SI unit of the value and of the prior (``1`` for dimensionless)."""
    value: float | None = None
    """Known value in ``unit``; mutually exclusive with ``prior``."""
    prior: Prior | None = None
    """Prior distribution in ``unit``; mutually exclusive with ``value``."""
    kb_fact_ids: tuple[KBFactId, ...] = ()
    """Knowledge-base fact ids supporting the value or prior (``docs/knowledge_base.md``)."""
    regulation_ref: NonEmptyStr | None = None
    """Regulation article supporting the value, e.g. ``F2 TR 2025 Iss.3 Art. 3.2.2``."""
    adr_refs: tuple[AdrRef, ...] = ()
    """Architecture decision records the value or prior depends on, e.g. ``ADR-0015`` for positions that rely on the
    assumed FIA X_F / X_R origins."""
    calibration_ref: NonEmptyStr | None = None
    """Calibration record (validation report path or posterior-store id) for calibrated parameters."""
    status: ParameterStatus
    """Epistemic status of the parameter."""
    provenance_class: ProvenanceClass
    """Provenance class of the value or prior."""
    ground_condition: GroundCondition
    """Ground simulation behind the value (moving, fixed, unknown for aero evidence that does not report it,
    not_applicable for non-aero values); must be allowed by ``provenance_class``."""
    datum: Datum | None = None
    """Datum of a height parameter (thresholds, static ride heights); ``None`` for non-height parameters."""
    station: Identifier | None = None
    """Named longitudinal station a length refers to (e.g. ``front_axle``, ``rear_axle`` or a plank hole id);
    ``None`` when the parameter is not tied to a station."""
    notes: str = ""
    """Free-text notes; mandatory explanation for placeholders."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if (self.value is None) == (self.prior is None):
            raise ValueError(f"parameter {self.name!r}: give exactly one of 'value' and 'prior'")
        ensure_unique_values(self.kb_fact_ids, f"KB fact ids in parameter {self.name!r}")
        ensure_unique_values(self.adr_refs, f"ADR references in parameter {self.name!r}")
        status, provenance = self.status, self.provenance_class
        if status is ParameterStatus.FIXED_BY_REGULATION and (
            provenance is not ProvenanceClass.REGULATION or self.regulation_ref is None
        ):
            raise ValueError(
                f"parameter {self.name!r}: fixed_by_regulation needs provenance 'regulation' and a regulation_ref"
            )
        if status is ParameterStatus.OFFICIAL and provenance not in (
            ProvenanceClass.OFFICIAL_SPEC,
            ProvenanceClass.REGULATION,
        ):
            raise ValueError(
                f"parameter {self.name!r}: official status needs provenance 'official_spec' or 'regulation'"
            )
        if (status is ParameterStatus.PLACEHOLDER) != (provenance is ProvenanceClass.PLACEHOLDER):
            raise ValueError(f"parameter {self.name!r}: placeholder status and placeholder provenance go together")
        if status is ParameterStatus.CALIBRATED and self.calibration_ref is None:
            raise ValueError(f"parameter {self.name!r}: calibrated status needs a calibration_ref")
        if status is ParameterStatus.PLACEHOLDER:
            if not self.notes.strip():
                raise ValueError(f"parameter {self.name!r}: a placeholder must explain what is missing in 'notes'")
        elif not self.has_source:
            raise ValueError(
                f"parameter {self.name!r}: cite a KB fact id, a regulation_ref, an ADR or a calibration_ref for its "
                "source"
            )
        if self.ground_condition not in provenance.allowed_ground_conditions:
            allowed = ", ".join(sorted(str(item) for item in provenance.allowed_ground_conditions))
            raise ValueError(
                f"parameter {self.name!r}: ground_condition {self.ground_condition} is inconsistent with provenance "
                f"{provenance} (allowed: {allowed})"
            )
        if self.datum is not None and self.unit != "m":
            raise ValueError(f"parameter {self.name!r}: a datum is only meaningful for heights in 'm'")
        if self.station is not None and self.unit != "m":
            raise ValueError(f"parameter {self.name!r}: a station is only meaningful for lengths in 'm'")
        return self

    @property
    def has_source(self) -> bool:
        """True when the parameter cites a KB fact id, a regulation article, an ADR or a calibration record."""
        return (
            bool(self.kb_fact_ids)
            or self.regulation_ref is not None
            or bool(self.adr_refs)
            or self.calibration_ref is not None
        )

    @property
    def effective_prior(self) -> Prior:
        """The prior, or a :class:`~adtfs.contracts.priors.Fixed` point mass for a value-only parameter."""
        if self.prior is not None:
            return self.prior
        if self.value is None:  # excluded by the exactly-one-of validator
            raise RuntimeError(f"parameter {self.name!r} has neither value nor prior")
        return Fixed(value=self.value)

    @property
    def nominal(self) -> float:
        """Nominal value in ``unit``: the value, or the prior mean."""
        return self.value if self.value is not None else self.effective_prior.mean()

    @property
    def sigma(self) -> float:
        """Prior standard deviation in ``unit`` (0 for a value or a point mass)."""
        return self.effective_prior.std()

    @property
    def is_point_mass(self) -> bool:
        """True when the parameter is a plain value or a :class:`~adtfs.contracts.priors.Fixed` prior."""
        return isinstance(self.effective_prior, Fixed)
