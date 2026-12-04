"""Scenario configs: explicit-datum what-if inputs that must never be used as pack constants or priors.

The problem-statement values (16 mm / 22 mm stall and reattachment heights, 30 % downforce loss) live only in scenario
configs (``configs/scenarios/*.yaml``; ``CLAUDE.md``). Every scenario height is a
:class:`~adtfs.contracts.quantities.DatumHeight`, so its datum is explicit, and a floor-stall what-if states both the
reference-plane and the plank-bottom variant. A null-floor scenario never stalls (null world for G7).
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from adtfs.contracts.base import (
    ContractDocument,
    ContractModel,
    Identifier,
    KBFactId,
    NonEmptyStr,
    Probability,
    SemVer,
)
from adtfs.contracts.enums import Datum, HysteresisClass, LoopWidthClass, ScenarioKind, StallCoordinate
from adtfs.contracts.parameters import ensure_unique_values
from adtfs.contracts.quantities import DatumHeight

__all__ = ["RideHeightLocation", "ScenarioConfig", "ScenarioThresholds", "ScenarioVariant"]

RideHeightLocation = Literal["front_axle", "rear_axle"]
"""Where scenario ride-height thresholds apply (the problem statement names front or rear ride height)."""


class ScenarioThresholds(ContractModel):
    """Stall-onset and reattachment heights of a relay loop, both in the same explicit datum."""

    stall_onset: DatumHeight
    """Height below which the attached floor stalls [m] (compression side of the loop)."""
    reattachment: DatumHeight
    """Height above which the stalled floor reattaches [m] (extension side of the loop)."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.stall_onset.datum is not self.reattachment.datum:
            raise ValueError("stall_onset and reattachment must use the same datum")
        if not self.reattachment.value_m > self.stall_onset.value_m:
            raise ValueError("reattachment height must exceed the stall-onset height")
        return self

    @property
    def loop_width_m(self) -> float:
        """Loop width reattachment - stall onset [m] (datum independent)."""
        return self.reattachment.value_m - self.stall_onset.value_m

    def to_datum(self, target: Datum, plank_thickness_m: float) -> ScenarioThresholds:
        """Both heights expressed in ``target`` datum for plank thickness t_pl [m]."""
        return ScenarioThresholds(
            stall_onset=self.stall_onset.to_datum(target, plank_thickness_m),
            reattachment=self.reattachment.to_datum(target, plank_thickness_m),
        )


class ScenarioVariant(ContractModel):
    """One datum variant of a scenario."""

    variant_id: Identifier
    """Variant id, unique within the scenario."""
    datum: Datum
    """Datum in which the variant's heights are stated."""
    floor_stall_enabled: bool
    """False for a null floor that never stalls."""
    thresholds: ScenarioThresholds | None = None
    """Imposed loop thresholds; required when the floor can stall, absent otherwise."""
    downforce_loss_fraction_max: Probability
    """Maximum fraction of total downforce lost in a full stall (dimensionless)."""
    loss_reference: Literal["total_downforce"] = "total_downforce"
    """Reference of the loss fraction."""
    hysteresis_class: HysteresisClass | None = None
    """Floor-state model class imposed by the scenario; ``None`` for a null floor."""
    loop_width_class: LoopWidthClass
    """Loop-width class imposed by the scenario."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        owner = f"scenario variant {self.variant_id!r}"
        if self.floor_stall_enabled:
            if self.thresholds is None or self.hysteresis_class is None:
                raise ValueError(f"{owner}: a stalling floor needs thresholds and a hysteresis class")
            if self.thresholds.stall_onset.datum is not self.datum:
                raise ValueError(f"{owner}: thresholds must be stated in the variant datum {self.datum}")
            if self.loop_width_class is not LoopWidthClass.POSITIVE:
                raise ValueError(f"{owner}: imposed thresholds with reattachment above onset define a positive loop")
        else:
            if self.thresholds is not None or self.hysteresis_class is not None:
                raise ValueError(f"{owner}: a null floor has no thresholds and no hysteresis class")
            if self.downforce_loss_fraction_max != 0.0 or self.loop_width_class is not LoopWidthClass.ZERO:
                raise ValueError(f"{owner}: a null floor loses no downforce and has zero loop width")
        return self


class ScenarioConfig(ContractDocument):
    """Scenario config: explicit-datum what-if values that must never be used as pack constants."""

    scenario_id: Identifier
    """Scenario id; equals the file stem."""
    kind: ScenarioKind
    """Scenario kind."""
    title: NonEmptyStr
    """Short title."""
    version: SemVer
    """Scenario content version."""
    scenario_only: Literal[True] = True
    """Marker: values are scenario inputs, never constants or priors (``CLAUDE.md``)."""
    source: NonEmptyStr
    """Origin of the values (for the what-if: the user problem statement ``instructions.md``)."""
    kb_fact_ids: tuple[KBFactId, ...] = ()
    """KB facts that document the evidence status of the values."""
    stall_coordinate: StallCoordinate | None = None
    """Stall coordinate the thresholds are expressed in (``h_hat``: gap/ride height, metres)."""
    ride_height_locations: tuple[RideHeightLocation, ...] = ()
    """Where the thresholds apply (the problem statement names front or rear ride height)."""
    applies_to_packs: tuple[Identifier, ...] = Field(min_length=1)
    """Vehicle packs the scenario may be run with (plank thickness sets the datum conversion)."""
    variants: tuple[ScenarioVariant, ...] = Field(min_length=1)
    """Datum variants."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        ensure_unique_values((variant.variant_id for variant in self.variants), "scenario variant ids")
        ensure_unique_values((str(variant.datum) for variant in self.variants), "scenario variant datums")
        ensure_unique_values(self.applies_to_packs, "scenario pack ids")
        ensure_unique_values(self.kb_fact_ids, "scenario KB fact ids")
        datums = {variant.datum for variant in self.variants}
        if self.kind is ScenarioKind.FLOOR_STALL_WHAT_IF:
            if not all(variant.floor_stall_enabled for variant in self.variants):
                raise ValueError("a floor-stall what-if scenario needs stalling variants only")
            if datums != {Datum.REFERENCE_PLANE, Datum.PLANK_BOTTOM}:
                raise ValueError("a floor-stall what-if must state both reference_plane and plank_bottom variants")
            if self.stall_coordinate is not StallCoordinate.H_HAT or not self.ride_height_locations:
                raise ValueError("height thresholds need stall_coordinate 'h_hat' and ride_height_locations")
        elif any(variant.floor_stall_enabled for variant in self.variants):
            raise ValueError("a null-floor scenario cannot contain stalling variants")
        return self

    def variant(self, variant_id: str) -> ScenarioVariant:
        """Return variant ``variant_id``; ``KeyError`` when absent."""
        for item in self.variants:
            if item.variant_id == variant_id:
                return item
        raise KeyError(f"scenario {self.scenario_id!r} has no variant {variant_id!r}")

    def variant_for_datum(self, datum: Datum) -> ScenarioVariant:
        """Return the variant stated in ``datum``; ``KeyError`` when absent."""
        for item in self.variants:
            if item.datum is Datum(datum):
                return item
        raise KeyError(f"scenario {self.scenario_id!r} has no {datum} variant")
