"""Stall event records and their causal attribution (``docs/equations.md`` §7; ``docs/architecture.md`` Q4).

Events come from mode-path posteriors: onset when P(S) >= 0.5, offset below 0.3, severity I = integral of (F_A - F) dt,
localization sigma_s^2 = sigma_loc^2 + v^2 sigma_t^2. Public-data event positions carry at least +/-10-20 m uncertainty
(KB ``telemetry-12``). Grounding is a separate class from stall (KB ``vehicle-12``). The hysteresis cost is a Shapley
split over three mechanism replacements (memory, lag, intrinsic). At T0 and for prior-predictive F2/F3 output the
in-band branch is prior-driven and labelled so (``docs/architecture.md`` Q4; KB ``telemetry-24``).

Attribution: Shapley values over at most eight interventions on exogenous inputs or named mechanisms, with switching
clocks shared across interventions, at two baselines (operating point, trigger), plus the probability of necessity.
Efficiency sum(phi_c) = v(all channels active) - v(all channels at reference) holds exactly; values are Monte Carlo
posterior expectations with Monte Carlo standard errors.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, model_validator

from adtfs.contracts.base import (
    ContractDocument,
    ContractModel,
    Identifier,
    NonEmptyStr,
    OpenProbability,
    Probability,
    SIUnit,
    UtcNanoseconds,
    relative_close,
)
from adtfs.contracts.enums import (
    AttributionBaseline,
    AttributionOutcome,
    DataTier,
    Datum,
    EventClass,
    EvidenceGrade,
    FloorRegion,
    InterventionChannel,
    check_grade_within_tier,
)
from adtfs.contracts.parameters import ensure_unique_values
from adtfs.contracts.quantities import HeightEstimate, MonteCarloEstimate, ProbabilityEstimate

__all__ = [
    "ArcLengthInterval",
    "AttributionRecord",
    "ChannelAttribution",
    "EventClassProbability",
    "EventRecord",
    "HoleWear",
    "HysteresisCost",
    "TimePosterior",
]

_EFFICIENCY_CONSISTENCY_REL = 1e-9


class TimePosterior(ContractModel):
    """Posterior summary of an event time: mean, standard deviation and a credible interval."""

    mean_t_ns: UtcNanoseconds
    """Posterior mean time, int64 UTC nanoseconds."""
    sigma_s: NonNegativeFloat
    """Posterior standard deviation [s]."""
    lower_t_ns: UtcNanoseconds
    """Lower credible bound, int64 UTC nanoseconds."""
    upper_t_ns: UtcNanoseconds
    """Upper credible bound, int64 UTC nanoseconds."""
    credible_level: OpenProbability = 0.9
    """Credible level of the interval."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.lower_t_ns <= self.mean_t_ns <= self.upper_t_ns:
            raise ValueError("time posterior needs lower_t_ns <= mean_t_ns <= upper_t_ns")
        return self


class ArcLengthInterval(ContractModel):
    """Arc-length interval of an event with its localization sigma; ``s_start_m > s_end_m`` wraps across the line."""

    s_start_m: NonNegativeFloat
    """Arc length at onset [m]."""
    s_end_m: NonNegativeFloat
    """Arc length at offset [m]."""
    sigma_s_m: NonNegativeFloat
    """Localization standard deviation along s [m]."""
    lap_length_m: PositiveFloat | None = None
    """Lap length [m]; required when the interval wraps across the start line."""

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.lap_length_m is not None and max(self.s_start_m, self.s_end_m) > self.lap_length_m:
            raise ValueError("event s interval exceeds the lap length")
        if self.s_start_m > self.s_end_m and self.lap_length_m is None:
            raise ValueError("a wrapping s interval (start > end) needs lap_length_m")
        return self


class HysteresisCost(ContractModel):
    """Shapley split of the hysteresis cost over three mechanism replacements (``docs/equations.md`` §7).

    - memory: the S->A threshold zeta_r is replaced by zeta_s, keeping the A->S hazard including lambda_0;
    - lag: tau -> 0;
    - intrinsic: lambda_0 -> 0.

    Efficiency: memory + lag + intrinsic = total, with the recomputed residual stored in ``efficiency_residual``.
    """

    unit: Literal["N*s"] = "N*s"
    """Unit of all cost values (downforce-deficit impulse)."""
    total: MonteCarloEstimate
    """Total hysteresis cost: severity with all three mechanisms minus severity with all replaced [N*s]."""
    memory: MonteCarloEstimate
    """Shapley share of the memory mechanism [N*s]."""
    lag: MonteCarloEstimate
    """Shapley share of the convective lag [N*s]."""
    intrinsic: MonteCarloEstimate
    """Shapley share of the in-band intrinsic hazard [N*s]."""
    efficiency_residual: NonNegativeFloat
    """|memory + lag + intrinsic - total| [N*s] as computed by the producer."""

    @model_validator(mode="after")
    def _efficiency(self) -> Self:
        parts = (self.memory.value, self.lag.value, self.intrinsic.value)
        residual = abs(sum(parts) - self.total.value)
        scale = max(abs(self.total.value), *(abs(part) for part in parts), 1.0)
        if not relative_close(residual, self.efficiency_residual, rel=_EFFICIENCY_CONSISTENCY_REL, scale=scale):
            raise ValueError(
                f"hysteresis cost efficiency_residual {self.efficiency_residual} does not match recomputed {residual}"
            )
        return self


class HoleWear(ContractModel):
    """Plank wear accumulated at one designated hole during the event."""

    hole_id: Identifier
    """Designated plank hole id from the vehicle pack."""
    wear_depth_m: MonteCarloEstimate
    """Wear depth increment at the hole [m]."""


class EventClassProbability(ContractModel):
    """Posterior probability of one event class."""

    event_class: EventClass
    """Event class."""
    probability: Probability
    """Posterior probability of the class."""


class EventRecord(ContractDocument):
    """A floor-stall (or grounding-coupled) event with onset/offset posteriors, location, severity and costs."""

    event_id: NonEmptyStr
    """Event identifier, unique within the session."""
    session_id: NonEmptyStr
    """Session identifier."""
    model_id: Identifier
    """Model spec that produced the event."""
    lap: NonNegativeInt | None = None
    """Lap number, when known."""
    regions: tuple[FloorRegion, ...] = Field(min_length=1)
    """Floor regions involved; unique."""
    event_class: EventClass
    """Most probable event class."""
    class_probabilities: tuple[EventClassProbability, ...] = ()
    """Optional posterior over classes; must include ``event_class`` and sum to at most 1."""
    onset: TimePosterior
    """Onset time posterior."""
    offset: TimePosterior | None
    """Offset time posterior; ``None`` when the event is still open at the end of the data."""
    s_interval: ArcLengthInterval
    """Arc-length interval and localization sigma."""
    severity_impulse_ns: MonteCarloEstimate
    """Severity I = integral of (F_A - F) dt [N*s]."""
    hysteresis_cost: HysteresisCost
    """Memory / lag / intrinsic split of the hysteresis cost [N*s]."""
    min_plank_clearance: HeightEstimate
    """Minimum plank clearance during the event [m], always at the ``plank_bottom`` datum so that negative values mean
    contact compression; its sigma includes the plank-thickness uncertainty."""
    plank_contact_energy_j: MonteCarloEstimate
    """Plank contact (grounding) energy during the event [J], non-negative."""
    hole_wear: tuple[HoleWear, ...] = ()
    """Per-hole wear increments; hole ids are unique."""
    data_tier: DataTier
    """Observation tier of the data behind the event."""
    synthetic: bool
    """True when the event comes from synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade (capped by the tier; synthetic data never claims grade A)."""
    in_band_branch_prior_driven: bool
    """True when the in-band attached/stalled branch is driven by the hazard prior (always at T0 and grade D)."""
    provisional: bool
    """True for streaming-derived events; final events come from offline smoothing."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        if self.min_plank_clearance.datum is not Datum.PLANK_BOTTOM:
            raise ValueError(
                "min_plank_clearance must use the plank_bottom datum (negative values mean contact compression only "
                "there)"
            )
        ensure_unique_values((region.value for region in self.regions), "event regions")
        ensure_unique_values((wear.hole_id for wear in self.hole_wear), "hole wear ids")
        if self.offset is not None and self.offset.mean_t_ns < self.onset.mean_t_ns:
            raise ValueError("event offset precedes onset")
        if self.plank_contact_energy_j.value < 0.0:
            raise ValueError("plank contact energy is non-negative")
        if any(wear.wear_depth_m.value < 0.0 for wear in self.hole_wear):
            raise ValueError("plank wear depth increments are non-negative")
        if self.class_probabilities:
            classes = [item.event_class.value for item in self.class_probabilities]
            ensure_unique_values(classes, "event classes")
            if self.event_class.value not in classes:
                raise ValueError("class_probabilities must include event_class")
            if sum(item.probability for item in self.class_probabilities) > 1.0 + 1e-9:
                raise ValueError("class probabilities sum to more than 1")
        if (self.data_tier is DataTier.T0 or self.grade is EvidenceGrade.D) and not self.in_band_branch_prior_driven:
            raise ValueError("at T0 and grade D the in-band branch is prior-driven and must be labelled so")
        return self


class ChannelAttribution(ContractModel):
    """Shapley value and probability of necessity of one intervention channel."""

    channel: InterventionChannel
    """Intervention channel."""
    shapley_value: MonteCarloEstimate
    """Shapley value phi_c, in the outcome unit."""
    probability_of_necessity: ProbabilityEstimate | None = None
    """PN_c = P(no event under do(c = ref) | event, data), with shared switching clocks."""
    prior_driven: bool = False
    """True when the channel's input is generated by priors rather than observed."""
    sobol_total_index: Probability | None = None
    """Sobol total sensitivity index of the outcome to the channel's prior; required when ``prior_driven``."""

    @model_validator(mode="after")
    def _sobol(self) -> Self:
        if self.prior_driven and self.sobol_total_index is None:
            raise ValueError(f"prior-driven attribution of {self.channel} needs a Sobol total index")
        return self


class AttributionRecord(ContractDocument):
    """Shapley attribution of one event at one baseline."""

    event_id: NonEmptyStr
    """Event identifier."""
    baseline: AttributionBaseline
    """Reference state: operating point or trigger."""
    outcome: AttributionOutcome
    """Outcome Y being attributed."""
    outcome_unit: SIUnit
    """Unit of the outcome and of Shapley values."""
    outcome_factual: MonteCarloEstimate
    """v(C): expected outcome with every channel active."""
    outcome_all_reference: MonteCarloEstimate
    """v(empty set): expected outcome with every channel at its reference (the unexplained remainder)."""
    channels: tuple[ChannelAttribution, ...] = Field(min_length=1)
    """Per-channel attributions; channels are unique (at most eight)."""
    efficiency_residual: NonNegativeFloat
    """|sum(phi_c) - (v(C) - v(empty set))| as computed by the producer, in the outcome unit."""
    shared_switching_clocks: Literal[True] = True
    """Switching clocks are shared across all interventions (always true by construction)."""
    n_posterior_samples: PositiveInt
    """Posterior samples used for the Monte Carlo expectations."""
    ambiguous: bool = False
    """True when the top cause is not separated from the runner-up (provisional cause flips must be flagged)."""
    data_tier: DataTier
    """Observation tier of the data behind the attributed event."""
    synthetic: bool
    """True when the attribution comes from synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade of the attribution (capped by the tier; synthetic data never claims grade A)."""
    provisional: bool
    """True for online (streaming) attribution; final attribution comes from offline smoothing."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        expected_units = {
            AttributionOutcome.EVENT_PROBABILITY: {"1"},
            AttributionOutcome.INTEGRATED_STALL_HAZARD: {"1"},
            AttributionOutcome.SEVERITY_IMPULSE: {"N*s"},
            AttributionOutcome.STALL_MARGIN: {"1", "m"},
        }[self.outcome]
        if self.outcome_unit not in expected_units:
            raise ValueError(f"outcome {self.outcome} must use a unit in {sorted(expected_units)}")
        ensure_unique_values((item.channel.value for item in self.channels), "attribution channels")
        values = [item.shapley_value.value for item in self.channels]
        target = self.outcome_factual.value - self.outcome_all_reference.value
        residual = abs(sum(values) - target)
        scale = max(abs(self.outcome_factual.value), abs(self.outcome_all_reference.value), *map(abs, values), 1.0)
        if not relative_close(residual, self.efficiency_residual, rel=_EFFICIENCY_CONSISTENCY_REL, scale=scale):
            raise ValueError(f"efficiency_residual {self.efficiency_residual} does not match recomputed {residual}")
        return self
