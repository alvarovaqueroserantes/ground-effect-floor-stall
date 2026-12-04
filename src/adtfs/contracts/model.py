"""Model specification: which reduced-order model variant an estimator, simulator run or ablation uses.

Choices and their decisions: RM4 pitch-plane (n = 8) or RM7 full car (n = 14) vehicle (``docs/equations.md`` §6); one
Gonzalez discrete-gradient integrator online and offline, Itoh-Abe only as ablation B16 (ADR-0002); incompressible or
isentropic quasi-1D floor closure (ADR-0005); floor-state class lag-only, relay with lag and hazards, or Preisach, where
a lag-only (Goman-Khrabrov-like) model cannot hold a quasi-static loop (KB ``hysteresis-03``; ADR-0004); stall
coordinate area ratio or signed gap chosen by evidence (ADR-0006); floor regions L, R, F (``docs/equations.md`` §5).
"""

from __future__ import annotations

from typing import Final, Self

from pydantic import Field, model_validator

from adtfs.contracts.base import AblationId, ContractDocument, Identifier
from adtfs.contracts.enums import (
    FloorRegion,
    FloorVariant,
    HysteresisClass,
    IntegratorKind,
    LoopWidthClass,
    StallCoordinate,
    VehicleModelOrder,
)
from adtfs.contracts.parameters import ensure_unique_values

__all__ = ["MECHANICAL_STATE_DIMENSION", "ModelSpec"]

MECHANICAL_STATE_DIMENSION: Final[dict[VehicleModelOrder, int]] = {VehicleModelOrder.RM4: 8, VehicleModelOrder.RM7: 14}
"""Mechanical state dimension n per vehicle model (``docs/equations.md`` §6)."""


class ModelSpec(ContractDocument):
    """Reduced-order model variant used by a run; production specs use the Gonzalez integrator and no ablation id."""

    model_id: Identifier
    """Model-spec id, unique within a study."""
    pack_id: Identifier
    """Vehicle pack the model is parameterized by."""
    vehicle_model: VehicleModelOrder
    """Port-Hamiltonian vehicle model order."""
    integrator: IntegratorKind = IntegratorKind.GONZALEZ
    """Time integrator; ``itoh_abe`` requires an ``ablation_id``."""
    floor_variant: FloorVariant
    """Lumped floor closure variant."""
    hysteresis_class: HysteresisClass
    """Floor-state model class."""
    loop_width: LoopWidthClass
    """Loop-width class; ``lag_only`` models have ``zero`` width."""
    stall_coordinate: StallCoordinate
    """Stall coordinate zeta (dimensionless area ratio or signed gap in m)."""
    regions: tuple[FloorRegion, ...] = Field(default=(FloorRegion.L, FloorRegion.R, FloorRegion.F), min_length=1)
    """Floor regions carrying a hybrid state."""
    ablation_id: AblationId | None = None
    """Ablation id when the spec is an ablation variant (``docs/validation_gates.md`` "Ablations")."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        ensure_unique_values((region.value for region in self.regions), "floor regions")
        if self.integrator is IntegratorKind.ITOH_ABE and self.ablation_id is None:
            raise ValueError("the Itoh-Abe integrator is only allowed in ablation specs (ADR-0002, ablation B16)")
        if self.hysteresis_class is HysteresisClass.LAG_ONLY and self.loop_width is not LoopWidthClass.ZERO:
            raise ValueError("a lag-only floor model has no quasi-static loop; loop_width must be 'zero'")
        return self

    @property
    def mechanical_state_dimension(self) -> int:
        """Mechanical state dimension n (8 for RM4, 14 for RM7)."""
        return MECHANICAL_STATE_DIMENSION[self.vehicle_model]
