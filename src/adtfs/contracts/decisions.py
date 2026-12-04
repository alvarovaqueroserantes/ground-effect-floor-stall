"""Decision products: per-event fix cards and risk-calibrated Pareto reports over the legal setup space.

Objectives are J_DF = E[mean F_z] and J_R = CVaR_alpha(I) with a per-hole wear constraint P(min_i t_pl,i < t_min) <=
epsilon (``docs/equations.md`` §7); the F2/F3 minimum plank thickness after wear is 4 mm (KB ``vehicle-03``) and
plank-wear disqualifications are enforced in practice (KB ``vehicle-21``). Only regulation-legal levers are used (KB
``vehicle-07``) and results are compared with a memoryless map. Kerb advice is withheld below grade B
(``docs/architecture.md`` Q4) because public and prior-predictive kerb use is a prior (KB ``track-05``, ``track-16``).
Every decision product states its data tier and whether it is synthetic, and its grade is validated against both, so the
kerb-advice gate cannot be passed by a declared grade the data cannot support.
Until the Dallara user manuals are supplied, settings are legal only within a placeholder catalogue
(``docs/architecture.md`` "Honest limitations").
"""

from __future__ import annotations

from typing import Self

from pydantic import Field, PositiveInt, model_validator

from adtfs.contracts.base import ContractDocument, ContractModel, Identifier, NonEmptyStr, OpenProbability, SIUnit
from adtfs.contracts.enums import (
    DataTier,
    EvidenceGrade,
    KerbRecommendation,
    Legality,
    ObjectiveKind,
    SetupLeverKind,
    check_grade_within_tier,
)
from adtfs.contracts.parameters import ensure_unique_values
from adtfs.contracts.quantities import MonteCarloEstimate, ProbabilityEstimate
from adtfs.contracts.setup_space import LeverSetting

__all__ = [
    "FixCard",
    "HoleWearConstraint",
    "KerbAdvice",
    "MemorylessCandidateResult",
    "MemorylessComparison",
    "ObjectiveValue",
    "ParetoCandidate",
    "ParetoObjective",
    "ParetoReport",
    "PredictedEffect",
]

_MANDATORY_OBJECTIVES = frozenset({ObjectiveKind.MEAN_DOWNFORCE, ObjectiveKind.CVAR_STALL_SEVERITY})


class PredictedEffect(ContractModel):
    """Counterfactual effect of a setup change on one event, estimated with common random numbers."""

    event_probability_before: ProbabilityEstimate
    """Probability of the event under the current setup."""
    event_probability_after: ProbabilityEstimate
    """Probability of the event under the changed setup."""
    severity_change_ns: MonteCarloEstimate
    """Change of severity I, after minus before [N*s]."""
    min_clearance_change_m: MonteCarloEstimate
    """Change of minimum plank clearance, after minus before [m] (datum-independent difference)."""
    mean_downforce_change_n: MonteCarloEstimate | None = None
    """Change of mean downforce over the analysed window, after minus before [N]."""


class FixCard(ContractDocument):
    """Minimal setup change removing or mitigating one event, found by counterfactual bisection."""

    fix_id: NonEmptyStr
    """Fix-card identifier."""
    event_id: NonEmptyStr
    """Event the fix addresses."""
    pack_id: Identifier
    """Vehicle pack whose setup space defines the lever."""
    lever: Identifier
    """Lever name in the pack's setup space."""
    lever_kind: SetupLeverKind
    """Kind of lever."""
    from_setting: LeverSetting
    """Current setting."""
    to_setting: LeverSetting
    """Proposed setting."""
    delta: float
    """Signed change of the lever's primary physical quantity, in ``delta_unit`` (non-zero)."""
    delta_unit: SIUnit
    """SI unit of ``delta`` (e.g. ``m`` for a packer gap, ``N/m`` for a spring rate)."""
    predicted_effect: PredictedEffect
    """Predicted counterfactual effect."""
    legality: Legality
    """Legality of the proposed setting; an illegal card must explain itself in ``notes``."""
    data_tier: DataTier
    """Observation tier of the data behind the prediction."""
    synthetic: bool
    """True when the prediction comes from synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade of the prediction (capped by the tier; synthetic data never claims grade A)."""
    provisional: bool
    """True when based on streaming (not smoothed) posteriors."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        if self.from_setting.lever != self.lever or self.to_setting.lever != self.lever:
            raise ValueError("from_setting and to_setting must refer to the card's lever")
        if self.from_setting == self.to_setting:
            raise ValueError("a fix card must change the setting")
        if (self.from_setting.value is None) != (self.to_setting.value is None):
            raise ValueError("from_setting and to_setting must both be numeric or both be catalogue entries")
        if self.delta == 0.0:
            raise ValueError("delta must be non-zero")
        if self.legality is Legality.ILLEGAL and not self.notes.strip():
            raise ValueError("an illegal fix card must explain in 'notes' why it is reported")
        return self


class ParetoObjective(ContractModel):
    """An objective of the Pareto analysis; sense and unit follow the objective kind."""

    kind: ObjectiveKind
    """Objective kind."""
    unit: SIUnit
    """Unit of objective values (``N`` mean downforce, ``N*s`` CVaR severity, ``1`` stall count, ``s`` lap time)."""

    @model_validator(mode="after")
    def _unit(self) -> Self:
        if self.unit != self.kind.unit:
            raise ValueError(f"objective {self.kind} must use unit {self.kind.unit!r}")
        return self

    @property
    def sense(self) -> str:
        """``'maximize'`` or ``'minimize'``."""
        return self.kind.sense


class ObjectiveValue(ContractModel):
    """Monte Carlo estimate of one objective for one candidate."""

    kind: ObjectiveKind
    """Objective kind."""
    estimate: MonteCarloEstimate
    """Posterior expectation (or CVaR) with Monte Carlo standard error, in the objective's unit."""


class HoleWearConstraint(ContractModel):
    """Per-hole plank-wear constraint estimate for one candidate."""

    hole_id: Identifier
    """Designated plank hole id from the vehicle pack."""
    probability_below_minimum: ProbabilityEstimate
    """P(plank thickness at the hole < minimum legal thickness) over the analysed stint."""

    def is_satisfied(self, epsilon: float, z_score: float = 0.0) -> bool:
        """True when ``value + z_score * mc_standard_error <= epsilon``."""
        estimate = self.probability_below_minimum
        return estimate.value + z_score * estimate.mc_standard_error <= epsilon


class ParetoCandidate(ContractModel):
    """A legal setup candidate with its objectives, Pareto-membership probability and wear constraints."""

    candidate_id: Identifier
    """Candidate identifier, unique within the report."""
    settings: tuple[LeverSetting, ...] = Field(min_length=1)
    """Lever settings defining the candidate; levers are unique."""
    objective_values: tuple[ObjectiveValue, ...]
    """One value per report objective."""
    p_pareto: ProbabilityEstimate
    """Probability of Pareto membership under posterior resampling with common random numbers."""
    wear: tuple[HoleWearConstraint, ...] = Field(min_length=1)
    """Per-hole wear constraint estimates; holes are unique."""
    legality: Legality
    """Legality of the candidate; illegal candidates are not allowed in a report."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        ensure_unique_values((setting.lever for setting in self.settings), f"levers of candidate {self.candidate_id!r}")
        ensure_unique_values((item.kind.value for item in self.objective_values), "candidate objectives")
        ensure_unique_values((item.hole_id for item in self.wear), "candidate wear holes")
        if self.legality is Legality.ILLEGAL:
            raise ValueError(f"candidate {self.candidate_id!r} is illegal; reports contain legal candidates only")
        return self

    def objective(self, kind: ObjectiveKind) -> MonteCarloEstimate:
        """Return the estimate of objective ``kind``; ``KeyError`` when absent."""
        for item in self.objective_values:
            if item.kind is kind:
                return item.estimate
        raise KeyError(f"candidate {self.candidate_id!r} has no objective {kind}")


class MemorylessCandidateResult(ContractModel):
    """Result of one candidate when the floor model is replaced by a memoryless (static) map."""

    candidate_id: Identifier
    """Candidate identifier from the report."""
    p_pareto: ProbabilityEstimate
    """Pareto-membership probability under the memoryless map."""
    cvar_stall_severity_ns: MonteCarloEstimate
    """CVaR of stall severity under the memoryless map [N*s]."""


class MemorylessComparison(ContractModel):
    """Same Pareto analysis with a memoryless floor map, for every candidate of the report."""

    baseline_model_id: Identifier
    """Model spec of the memoryless map."""
    candidates: tuple[MemorylessCandidateResult, ...] = Field(min_length=1)
    """Per-candidate results; ids are unique."""
    notes: str = ""
    """Free-text summary of the differences."""


class KerbAdvice(ContractModel):
    """Per-kerb driving advice, allowed only at grade B or better."""

    kerb_segment_id: Identifier
    """Kerb segment id from the track twin."""
    recommendation: KerbRecommendation
    """Advice."""
    stall_risk_change_ns: MonteCarloEstimate
    """Change of CVaR stall severity when following the advice [N*s]."""


class ParetoReport(ContractDocument):
    """Risk-calibrated Pareto analysis of legal setup candidates for one pack, model and circuit."""

    report_id: NonEmptyStr
    """Report identifier."""
    pack_id: Identifier
    """Vehicle pack."""
    model_id: Identifier
    """Model spec used for the analysis."""
    circuit_id: Identifier
    """Circuit identifier."""
    objectives: tuple[ParetoObjective, ...] = Field(min_length=2)
    """Objectives; must include ``mean_downforce`` and ``cvar_stall_severity``."""
    cvar_alpha: OpenProbability
    """CVaR level alpha of the stall-severity objective (e.g. 0.9)."""
    wear_violation_epsilon: OpenProbability
    """Allowed probability epsilon of violating the minimum plank thickness at any hole."""
    candidates: tuple[ParetoCandidate, ...] = Field(min_length=1)
    """Legal candidates; ids are unique."""
    memoryless_comparison: MemorylessComparison
    """Comparison with a memoryless floor map over the same candidates."""
    data_tier: DataTier
    """Observation tier of the data behind the analysis."""
    synthetic: bool
    """True when the analysis comes from synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade of the analysis (capped by the tier; synthetic data never claims grade A)."""
    kerb_advice_suppressed: bool
    """True when kerb advice is withheld; mandatory below grade B (judged on the tier-capped grade)."""
    kerb_advice: tuple[KerbAdvice, ...] = ()
    """Kerb advice; empty when suppressed."""
    catalogue_placeholder: bool
    """True when the setup space still uses placeholder catalogues."""
    n_posterior_samples: PositiveInt
    """Posterior samples used for the Monte Carlo estimates."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        kinds = [objective.kind for objective in self.objectives]
        ensure_unique_values((kind.value for kind in kinds), "report objectives")
        if not set(kinds) >= _MANDATORY_OBJECTIVES:
            raise ValueError("objectives must include mean_downforce and cvar_stall_severity")
        ensure_unique_values((candidate.candidate_id for candidate in self.candidates), "candidate ids")
        for candidate in self.candidates:
            if {item.kind for item in candidate.objective_values} != set(kinds):
                raise ValueError(f"candidate {candidate.candidate_id!r} must report exactly the report objectives")
            if self.catalogue_placeholder is False and candidate.legality is Legality.LEGAL_PLACEHOLDER_CATALOGUE:
                raise ValueError("placeholder-catalogue candidates require catalogue_placeholder: true")
        compared = [item.candidate_id for item in self.memoryless_comparison.candidates]
        ensure_unique_values(compared, "memoryless comparison candidates")
        if set(compared) != {candidate.candidate_id for candidate in self.candidates}:
            raise ValueError("the memoryless comparison must cover exactly the report candidates")
        if not self.grade.is_at_least(EvidenceGrade.B) and not self.kerb_advice_suppressed:
            raise ValueError("kerb advice must be suppressed below grade B")
        if self.kerb_advice_suppressed and self.kerb_advice:
            raise ValueError("suppressed kerb advice must be empty")
        ensure_unique_values((advice.kerb_segment_id for advice in self.kerb_advice), "kerb advice segments")
        return self
