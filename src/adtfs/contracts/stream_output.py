"""Per-tick streaming output of the replay kernel (``docs/architecture.md`` "Tick definition and scope").

Each tick emits FRH/RRH mean and sigma with an explicit datum, per-region stall probability P(S), expected downforce
loss, per-band information ratios iota_b served from offline lookup tables, the NIS flag, the event state and a
provisional Aumann-Shapley margin decomposition. Streaming output is always provisional: the shared-covariance filter is
an approximation and final causes come from offline smoothing (ADR-0001). The evidence grade can never exceed what the
data tier supports; public ~3.7 Hz data cannot claim grade A or B (KB ``telemetry-06``, ``telemetry-24``).

Expected loss is E[F_A - F] with F = F_S + X <F_A - F_S>_+ (ADR-0003); it is normally >= 0 but may be negative in the
logged clamp regime where F_A < F_S.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, model_validator

from adtfs.contracts.base import (
    ContractDocument,
    ContractModel,
    Identifier,
    NonEmptyStr,
    Probability,
    SIUnit,
    UtcNanoseconds,
    relative_close,
)
from adtfs.contracts.enums import (
    DataTier,
    EventState,
    EvidenceGrade,
    FloorRegion,
    InformationBand,
    InterventionChannel,
    StallCoordinate,
    check_grade_within_tier,
)
from adtfs.contracts.parameters import ensure_unique_values
from adtfs.contracts.quantities import HeightEstimate

__all__ = ["InformationRatio", "MarginDecomposition", "MarginTerm", "RegionStreamState", "StreamOutput"]


class RegionStreamState(ContractModel):
    """Streaming floor state of one region."""

    region: FloorRegion
    """Floor region."""
    p_stalled: Probability
    """Posterior probability that the region is stalled, P(m_r = S)."""
    expected_loss_n: float
    """Expected downforce loss E[F_A - F] of the region [N]."""
    event_state: EventState
    """Streaming event state machine of the region."""


class InformationRatio(ContractModel):
    """Information ratio of one frequency band, iota_b = 1 - Var_post,b / Var_prior,b (dimensionless, <= 1).

    Values near 0 mean the band is prior-driven (model-generated); negative values flag posterior variance above the
    prior variance.
    """

    band: InformationBand
    """Frequency band."""
    iota: float = Field(le=1.0)
    """Information ratio of the band (<= 1)."""


class MarginTerm(ContractModel):
    """Contribution of one intervention channel to the change of the stall margin, in the coordinate's unit."""

    channel: InterventionChannel
    """Intervention channel."""
    contribution: float
    """Contribution to margin - reference_margin, in the stall coordinate's unit (``1`` for AR, ``m`` for h_hat)."""


class MarginDecomposition(ContractModel):
    """Provisional online decomposition of the stall margin of one region (linearized Aumann-Shapley).

    Margin is zeta_s - zeta (positive on the attached side). Identity:
    margin - reference_margin = sum(terms) + residual, where the residual is the linearization error.
    """

    region: FloorRegion
    """Floor region."""
    coordinate: StallCoordinate
    """Stall coordinate of the margin."""
    unit: SIUnit
    """Unit of margin values: ``1`` for AR, ``m`` for h_hat."""
    margin: float
    """Current stall margin zeta_s - zeta, in ``unit``."""
    reference_margin: float
    """Stall margin at the reference inputs, in ``unit``."""
    terms: tuple[MarginTerm, ...]
    """Per-channel contributions; channels are unique."""
    residual: float
    """Linearization residual, in ``unit``."""

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if self.unit != self.coordinate.unit:
            raise ValueError(f"margin unit must be {self.coordinate.unit!r} for coordinate {self.coordinate}")
        ensure_unique_values((term.channel.value for term in self.terms), "margin decomposition channels")
        explained = sum(term.contribution for term in self.terms) + self.residual
        scale = max(abs(self.margin), abs(self.reference_margin), *(abs(t.contribution) for t in self.terms), 0.0)
        if not relative_close(self.margin - self.reference_margin, explained, rel=1e-9, scale=max(scale, 1e-12)):
            raise ValueError("margin decomposition violates margin - reference_margin = sum(terms) + residual")
        return self


class StreamOutput(ContractDocument):
    """Output of one streaming tick; always provisional."""

    session_id: NonEmptyStr
    """Session identifier."""
    model_id: Identifier
    """Model spec used by the kernel."""
    tick_index: NonNegativeInt
    """Zero-based tick counter."""
    t_ns: UtcNanoseconds
    """Tick time, int64 UTC nanoseconds."""
    data_tier: DataTier
    """Observation tier of the data feeding the tick."""
    synthetic: bool
    """True when the tick is fed by synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade of the tick outputs (capped by the tier; synthetic data never claims grade A)."""
    frh: HeightEstimate
    """Front ride height estimate [m] with datum."""
    rrh: HeightEstimate
    """Rear ride height estimate [m] with datum (same datum as ``frh``)."""
    regions: tuple[RegionStreamState, ...] = Field(min_length=1)
    """Per-region floor state; regions are unique."""
    iota_b: tuple[InformationRatio, ...]
    """Information ratios, exactly one per band."""
    input_nyquist_hz: PositiveFloat | None
    """Nyquist frequency of the measurement inputs [Hz]; content above is model-generated; ``None`` without inputs."""
    nis: NonNegativeFloat | None
    """Normalized innovation squared of the tick's update; ``None`` when no measurement arrived."""
    nis_flag: bool
    """True when the NIS monitor flags a model-data mismatch."""
    margin_decomposition: tuple[MarginDecomposition, ...] = ()
    """Provisional margin decompositions, at most one per region."""
    provisional: Literal[True] = True
    """Streaming outputs are always provisional."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        if self.frh.datum != self.rrh.datum:
            raise ValueError("frh and rrh must share one datum")
        ensure_unique_values((state.region.value for state in self.regions), "stream output regions")
        bands = [ratio.band.value for ratio in self.iota_b]
        ensure_unique_values(bands, "information bands")
        if set(bands) != {band.value for band in InformationBand}:
            raise ValueError("iota_b must contain exactly one ratio per information band")
        if self.nis is None and self.nis_flag:
            raise ValueError("nis_flag cannot be set on a tick without a measurement update")
        regions = {state.region for state in self.regions}
        decomposed = [item.region.value for item in self.margin_decomposition]
        ensure_unique_values(decomposed, "margin decomposition regions")
        if not {FloorRegion(value) for value in decomposed} <= regions:
            raise ValueError("margin decomposition refers to a region without stream state")
        return self
