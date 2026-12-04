"""Enumerations shared by the AD-TFS contracts.

Every enum is a :class:`enum.StrEnum`: members serialize as their string values and compare equal to them. Sources are
cited as knowledge-base fact ids (``docs/knowledge_base.md``) or repository document sections.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

__all__ = [
    "STRONG_PARAMETER_STATUSES",
    "SYNTHETIC_MAX_GRADE",
    "ArcLengthInitialization",
    "AttributionBaseline",
    "AttributionOutcome",
    "Axle",
    "ChannelProfile",
    "Corner",
    "DataTier",
    "Datum",
    "EventClass",
    "EventState",
    "EvidenceGrade",
    "EvidenceRole",
    "FiaLongitudinalDatum",
    "FloorMode",
    "FloorRegion",
    "FloorVariant",
    "GroundCondition",
    "HysteresisClass",
    "InformationBand",
    "IntegratorKind",
    "InterventionChannel",
    "IsoAxis",
    "KBConfidence",
    "KBVerdict",
    "KerbProfile",
    "KerbRecommendation",
    "Legality",
    "LocalizationRepresentation",
    "LocalizationSource",
    "LoopWidthClass",
    "ObjectiveKind",
    "PackRole",
    "ParameterStatus",
    "PosteriorKind",
    "ProvenanceClass",
    "ScenarioKind",
    "SensorType",
    "Series",
    "SetupLeverKind",
    "StallCoordinate",
    "TimeGrid",
    "TimeReference",
    "TimeUnit",
    "TrackSide",
    "VehicleModelOrder",
    "check_grade_within_tier",
    "max_grade",
]


class EvidenceGrade(StrEnum):
    """Evidence grade carried by every output (``CLAUDE.md``; ``docs/architecture.md`` "Executive summary").

    - ``A``: laser ride-height channels are present (team laser sensors sample at ~770 Hz, KB ``groundtruth-23``).
    - ``B``: team logger channels such as damper pots, pushrod strain gauges and brake pressure; in F2 extra sensors
      are logged only to the spec logger after approval (KB ``vehicle-08``).
    - ``C``: public ~3.7 Hz kinematics plus priors (KB ``telemetry-06``, ``telemetry-24``).
    - ``D``: F2/F3 prior-predictive only; no public F2/F3 telemetry exists (KB ``telemetry-22``, ``telemetry-23``).
    """

    A = "A"
    B = "B"
    C = "C"
    D = "D"

    @property
    def quality_rank(self) -> int:
        """Ordinal evidence quality: 3 for ``A`` (best) down to 0 for ``D``."""
        return _GRADE_RANK[self]

    def is_at_least(self, other: EvidenceGrade) -> bool:
        """Return True when this grade is as good as or better than ``other``."""
        return self.quality_rank >= other.quality_rank


_GRADE_RANK: Final[dict[EvidenceGrade, int]] = {
    EvidenceGrade.A: 3,
    EvidenceGrade.B: 2,
    EvidenceGrade.C: 1,
    EvidenceGrade.D: 0,
}


class DataTier(StrEnum):
    """Observation tier of the data feeding an output (``docs/architecture.md`` §1).

    - ``T0``: public F1 streams at ~3.7 Hz (KB ``telemetry-06``); at best grade ``C``.
    - ``T1``: team logger or simulator channels; at best grade ``B``.
    - ``T2``: laser ride-height channels; at best grade ``A``. Synthetic laser-grade data from the truth simulator is
      also observed at ``T2`` but is capped at :data:`SYNTHETIC_MAX_GRADE` (grade ``A`` means real lasers).
    """

    T0 = "T0"
    T1 = "T1"
    T2 = "T2"

    @property
    def max_grade(self) -> EvidenceGrade:
        """Best evidence grade an output derived from this tier may claim."""
        return _TIER_MAX_GRADE[self]


_TIER_MAX_GRADE: Final[dict[DataTier, EvidenceGrade]] = {
    DataTier.T0: EvidenceGrade.C,
    DataTier.T1: EvidenceGrade.B,
    DataTier.T2: EvidenceGrade.A,
}


SYNTHETIC_MAX_GRADE: Final[EvidenceGrade] = EvidenceGrade.B
"""Best grade any output derived from synthetic (truth-simulator or otherwise generated) data may claim: grade ``A``
is reserved for real laser ride-height channels (``CLAUDE.md``: "A (lasers)")."""


def max_grade(tier: DataTier, synthetic: bool = False) -> EvidenceGrade:
    """Best evidence grade supported by ``tier``, further capped at :data:`SYNTHETIC_MAX_GRADE` for synthetic data."""
    best = tier.max_grade
    if synthetic and best.quality_rank > SYNTHETIC_MAX_GRADE.quality_rank:
        return SYNTHETIC_MAX_GRADE
    return best


def check_grade_within_tier(grade: EvidenceGrade, tier: DataTier, synthetic: bool = False) -> None:
    """Raise ``ValueError`` when ``grade`` is better than the best grade ``tier`` (and ``synthetic``) can support.

    Grade ``D`` (prior-predictive) is always allowed; public ``T0`` data can never claim ``A`` or ``B``; synthetic data
    can never claim ``A``.
    """
    best = max_grade(tier, synthetic)
    if grade.quality_rank > best.quality_rank:
        source = f"synthetic {tier} data" if synthetic and best is not tier.max_grade else f"tier {tier}"
        raise ValueError(f"grade {grade} exceeds the best grade {best} supported by {source}")


class Datum(StrEnum):
    """Vertical datum of a height or clearance.

    ``reference_plane`` is the plank top (FIA Z = 0) and is the internal datum. ``plank_bottom`` lies one plank
    thickness lower, so clearance to the plank bottom is ``RH_ref - t_pl`` with ``t_pl`` 5 mm new / 4 mm minimum in
    F2/F3 and 10 mm / 9 mm in F1 (KB ``vehicle-02``, ``vehicle-03``).
    """

    REFERENCE_PLANE = "reference_plane"
    PLANK_BOTTOM = "plank_bottom"


class GroundCondition(StrEnum):
    """Ground simulation behind a value derived from CFD, wind-tunnel or literature aero evidence.

    Stationary-ground tests can shift or reverse attitude sensitivities (KB ``aero-13``, unverifiable; ``src-aero-18``,
    unchecked). Every parameter states it, so CFD- or wind-tunnel-derived literature values whose ground simulation is
    not reported are classified ``unknown`` instead of silently unclassified (G1, ``docs/validation_gates.md``).

    - ``moving``: moving ground (or a real road); ``fixed``: stationary ground;
    - ``unknown``: aero evidence whose ground simulation is not reported;
    - ``not_applicable``: the value is not aero evidence (regulation dimensions, masses, placeholders without data).
    """

    MOVING = "moving"
    FIXED = "fixed"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class ProvenanceClass(StrEnum):
    """Where a parameter value or prior comes from; aero evidence records moving vs fixed ground.

    Stationary-ground tests can shift or reverse attitude sensitivities (KB ``aero-13``, unverifiable; ``src-aero-18``,
    unchecked), so the ground condition is part of the CFD and wind-tunnel classes (``docs/architecture.md`` "Revision
    notes" item 8; ADR-0006) and a separate :class:`GroundCondition` field on every parameter.
    """

    REGULATION = "regulation"
    OFFICIAL_SPEC = "official_spec"
    MEASURED = "measured"
    SIMULATOR = "simulator"
    CFD_MOVING_GROUND = "cfd_moving_ground"
    CFD_FIXED_GROUND = "cfd_fixed_ground"
    WIND_TUNNEL_MOVING_GROUND = "wind_tunnel_moving_ground"
    WIND_TUNNEL_FIXED_GROUND = "wind_tunnel_fixed_ground"
    LITERATURE_ESTIMATE = "literature_estimate"
    PLACEHOLDER = "placeholder"

    @property
    def ground_condition(self) -> GroundCondition | None:
        """Ground condition implied by the class: moving or fixed for CFD and wind-tunnel classes, else ``None``."""
        if self in (ProvenanceClass.CFD_MOVING_GROUND, ProvenanceClass.WIND_TUNNEL_MOVING_GROUND):
            return GroundCondition.MOVING
        if self in (ProvenanceClass.CFD_FIXED_GROUND, ProvenanceClass.WIND_TUNNEL_FIXED_GROUND):
            return GroundCondition.FIXED
        return None

    @property
    def allowed_ground_conditions(self) -> frozenset[GroundCondition]:
        """Ground conditions a parameter of this class may declare.

        CFD and wind-tunnel classes allow only their implied condition; regulation values are never aero measurements
        (``not_applicable``); every other class may declare any condition.
        """
        implied = self.ground_condition
        if implied is not None:
            return frozenset({implied})
        if self is ProvenanceClass.REGULATION:
            return frozenset({GroundCondition.NOT_APPLICABLE})
        return frozenset(GroundCondition)


class ParameterStatus(StrEnum):
    """Epistemic status of a pack parameter (G1 requires status on 100 % of pack parameters)."""

    FIXED_BY_REGULATION = "fixed_by_regulation"
    OFFICIAL = "official"
    ESTIMATED = "estimated"
    CALIBRATED = "calibrated"
    PLACEHOLDER = "placeholder"


STRONG_PARAMETER_STATUSES: Final[frozenset[ParameterStatus]] = frozenset(
    {ParameterStatus.FIXED_BY_REGULATION, ParameterStatus.OFFICIAL}
)
"""Statuses that claim a value is exact by regulation or official specification."""


class FloorRegion(StrEnum):
    """Floor regions with a hybrid attachment state: left tunnel, right tunnel, front (``docs/equations.md`` §5)."""

    L = "L"
    R = "R"
    F = "F"


class FloorMode(StrEnum):
    """Attachment mode of a floor region: ``A`` attached, ``S`` stalled (``docs/equations.md`` §5)."""

    A = "A"
    S = "S"


class ChannelProfile(StrEnum):
    """Importer profile of a channel map (``docs/architecture.md`` §2 L0).

    ``marelli_wintax`` is the F2/F3 post-session logger export profile (named ``marelli_wintax_export`` in the
    architecture's config layout). F2 data is recorded only on the spec logger in the F2 system format (KB
    ``vehicle-08``); team logs carry no GPS and there is no telemetry (F2 TR Art. 8.4.1, 8.4.2 and 8.6.2 as verified in
    ``docs/architecture.md`` "Revision notes" item 5).
    """

    FASTF1_NATIVE = "fastf1_native"
    OPENF1 = "openf1"
    MARELLI_WINTAX = "marelli_wintax"
    MOTEC_CSV = "motec_csv"
    ACGYM_LD = "acgym_ld"


class EventClass(StrEnum):
    """Stall-event taxonomy (``docs/architecture.md`` Q4; ``docs/equations.md`` §7).

    Grounding is a separate class from floor stall: the FIA oscillation metric "primarily addresses the issue of
    grounding" (KB ``vehicle-12``). ``porpoising_p1`` is smooth negative aero damping; ``porpoising_p2`` is the
    hysteresis-pumped relay limit cycle.
    """

    KERB = "kerb"
    BUMP = "bump"
    VERTICAL_COMPRESSION = "vertical_compression"
    BRAKING_DIVE = "braking_dive"
    ROLL = "roll"
    AERO_SQUAT = "aero_squat"
    GROUNDING_COUPLED = "grounding_coupled"
    PORPOISING_P1 = "porpoising_p1"
    PORPOISING_P2 = "porpoising_p2"
    UNEXPLAINED = "unexplained"


class LocalizationSource(StrEnum):
    """Arc-length localization operators (``docs/architecture.md`` §2 L1b; ``docs/equations.md`` §1)."""

    GPS = "gps"
    WHEEL_SPEED = "wheel_speed"
    BEACON = "beacon"
    MAP_MATCHING = "map_matching"


class Series(StrEnum):
    """Racing series of a vehicle pack."""

    F1 = "F1"
    F2 = "F2"
    F3 = "F3"
    GP2 = "GP2"


class PackRole(StrEnum):
    """Role of a vehicle pack (``CLAUDE.md`` "Mission"; ADR-0006).

    F2 2024 and F3 2025 are primary; F1 packs are a validation bench only; the GP2/F2-2018 pack is a
    literature-trend diagnostic reference.
    """

    PRIMARY = "primary"
    VALIDATION_BENCH = "validation_bench"
    REFERENCE_DIAGNOSTIC = "reference_diagnostic"


class FiaLongitudinalDatum(StrEnum):
    """Transverse datum planes from which FIA X coordinates are measured (``docs/architecture.md`` §5 item 12).

    Regulations quote positions such as plank extents "XF=480 to XR=-434" (KB ``vehicle-03``).
    """

    XA = "XA"
    XF = "XF"
    XR = "XR"


class SetupLeverKind(StrEnum):
    """Legal F2/F3 setup levers (F2 TR Art. 10.3 and 3.3.2 as summarized in KB ``vehicle-07``; ARBs KB ``vehicle-05``).

    There is deliberately no independent heave-spring lever: "heave spring" maps to spring/torsion-bar rate plus
    packer/bump-rubber gap (``docs/architecture.md`` lead-engineer override 7). Tyre pressure is at or above the
    supplier minimum and camber within limits (``docs/architecture.md`` §2 L6).
    """

    SPRING = "spring"
    TORSION_BAR = "torsion_bar"
    PACKER_GAP = "packer_gap"
    BUMP_RUBBER = "bump_rubber"
    DAMPER_CLICKS = "damper_clicks"
    DAMPER_VALVE = "damper_valve"
    ANTI_ROLL_BAR = "anti_roll_bar"
    WING_CONFIGURATION = "wing_configuration"
    TYRE_PRESSURE = "tyre_pressure"
    CAMBER_SPACER = "camber_spacer"
    RIDE_HEIGHT = "ride_height"


class Axle(StrEnum):
    """Axle a setup lever acts on."""

    FRONT = "front"
    REAR = "rear"


class Corner(StrEnum):
    """Wheel corner: front-left, front-right, rear-left, rear-right."""

    FL = "fl"
    FR = "fr"
    RL = "rl"
    RR = "rr"


class IsoAxis(StrEnum):
    """ISO 8855 vehicle axis: x forward, y left, z up."""

    X = "x"
    Y = "y"
    Z = "z"


class SensorType(StrEnum):
    """Physical sensor behind a logged channel (F2 TR Art. 8.4.7-8.4.15 allow approved extra sensors, pushrod-end
    strain gauges and a pitot tube, KB ``vehicle-08`` and its verifier-added note)."""

    DAMPER_POTENTIOMETER = "damper_potentiometer"
    PUSHROD_STRAIN_GAUGE = "pushrod_strain_gauge"
    BRAKE_PRESSURE = "brake_pressure"
    LASER_RIDE_HEIGHT = "laser_ride_height"
    ACCELEROMETER = "accelerometer"
    GYROSCOPE = "gyroscope"
    WHEEL_SPEED = "wheel_speed"
    GPS = "gps"
    PITOT = "pitot"
    STEERING_ANGLE = "steering_angle"
    THROTTLE_POSITION = "throttle_position"
    ENGINE_SPEED = "engine_speed"
    GEAR = "gear"
    LAP_BEACON = "lap_beacon"
    ECU_COMPUTED = "ecu_computed"
    SIMULATOR_OUTPUT = "simulator_output"
    OTHER = "other"


class TimeUnit(StrEnum):
    """Unit of a source time column."""

    NS = "ns"
    US = "us"
    MS = "ms"
    S = "s"

    @property
    def nanoseconds(self) -> int:
        """Number of nanoseconds in one unit."""
        return _TIME_UNIT_NS[self]


_TIME_UNIT_NS: Final[dict[TimeUnit, int]] = {
    TimeUnit.NS: 1,
    TimeUnit.US: 1_000,
    TimeUnit.MS: 1_000_000,
    TimeUnit.S: 1_000_000_000,
}


class TimeReference(StrEnum):
    """Origin of a source time column: absolute UTC epoch or relative to the session start."""

    UTC_EPOCH = "utc_epoch"
    SESSION_RELATIVE = "session_relative"


class TrackSide(StrEnum):
    """Side of the track relative to the direction of travel."""

    LEFT = "left"
    RIGHT = "right"


class KerbProfile(StrEnum):
    """Kerb profile family (``docs/equations.md`` §2).

    FIM baselines: positive kerb 0 to +25 mm sawtooth on 0.8 m blocks, negative kerb 0/-25 mm blocks, 1 m wide with
    12 m ramps (KB ``track-15``). FIA car-kerb bevel/ripple figures and sausage kerbs are unverified priors
    (KB ``track-16``).
    """

    POSITIVE_SAWTOOTH = "positive_sawtooth"
    NEGATIVE_BLOCKS = "negative_blocks"
    BEVEL = "bevel"
    SAUSAGE = "sausage"
    OTHER = "other"


class VehicleModelOrder(StrEnum):
    """Port-Hamiltonian vehicle model: ``RM4`` pitch plane (n = 8) or ``RM7`` full car (n = 14) (``docs/equations.md``
    §6)."""

    RM4 = "RM4"
    RM7 = "RM7"


class IntegratorKind(StrEnum):
    """Time integrator (ADR-0002): Gonzalez discrete gradient everywhere; Itoh-Abe only for ablation B16 and nonsmooth
    stress tests."""

    GONZALEZ = "gonzalez"
    ITOH_ABE = "itoh_abe"


class FloorVariant(StrEnum):
    """Lumped floor closure: incompressible quadratic or isentropic quasi-1D (``docs/equations.md`` §4; ADR-0005)."""

    INCOMPRESSIBLE = "incompressible"
    ISENTROPIC = "isentropic"


class HysteresisClass(StrEnum):
    """Floor-state model class (``docs/equations.md`` §5): convective lag only (GK-like), relay thresholds with lag and
    hazards, or a Preisach bank (ablation H2). A lag-only model has no quasi-static loop (KB ``hysteresis-03``)."""

    LAG_ONLY = "lag_only"
    RELAY_LAG_HAZARD = "relay_lag_hazard"
    PREISACH = "preisach"


class LoopWidthClass(StrEnum):
    """Loop-width model class: ``zero`` (Delta = 0), ``positive`` (Delta > 0, nested classes compared by bridge-sampled
    evidence) or ``shrinkage`` (continuous shrinkage prior used as sensitivity) (``docs/equations.md`` §5)."""

    ZERO = "zero"
    POSITIVE = "positive"
    SHRINKAGE = "shrinkage"


class StallCoordinate(StrEnum):
    """Stall coordinate zeta (ADR-0006): ``AR`` area ratio A_e/A_t (dimensionless) or ``h_hat`` with zeta = -h_hat_t
    (metres), signed so that stall is always zeta > zeta_s."""

    AR = "AR"
    H_HAT = "h_hat"

    @property
    def unit(self) -> str:
        """SI unit of zeta for this coordinate."""
        return "1" if self is StallCoordinate.AR else "m"


class EventState(StrEnum):
    """Streaming event state machine per region: onset when P(S) >= 0.5, offset below 0.3, minimum duration
    2 tau_sep (``docs/equations.md`` §7)."""

    QUIET = "quiet"
    ONSET_PENDING = "onset_pending"
    ACTIVE = "active"
    OFFSET_PENDING = "offset_pending"


class InformationBand(StrEnum):
    """Frequency bands of the information ratio iota_b = 1 - Var_post,b / Var_prior,b (``docs/equations.md`` §6)."""

    BELOW_1_HZ = "below_1_hz"
    FROM_1_TO_3_HZ = "from_1_to_3_hz"
    ABOVE_3_HZ = "above_3_hz"

    @property
    def edges_hz(self) -> tuple[float, float]:
        """Lower and upper band edge in Hz (upper edge of the top band is infinite)."""
        return _BAND_EDGES_HZ[self]


_BAND_EDGES_HZ: Final[dict[InformationBand, tuple[float, float]]] = {
    InformationBand.BELOW_1_HZ: (0.0, 1.0),
    InformationBand.FROM_1_TO_3_HZ: (1.0, 3.0),
    InformationBand.ABOVE_3_HZ: (3.0, float("inf")),
}


class InterventionChannel(StrEnum):
    """Shapley intervention channels on exogenous inputs or named mechanisms (``docs/equations.md`` §7, at most 8).

    - ``aero_load_reference``: q_ref in the vertical aero port, stall feedback intact.
    - ``longitudinal_acceleration_reference``: do(a_x = ref) in the pitch port.
    - ``lateral_acceleration_reference``: do(a_y = ref).
    - ``vertical_curvature_load_reference``: do(v^2 kappa_v = ref).
    - ``kerb_input_off``: do(u_k = 0).
    - ``bump_input_off``: do(b_k = 0).
    - ``roughness_input_off``: do(z_rough = 0).
    - ``static_ride_height_nominal``: do(RH0 = nominal).
    """

    AERO_LOAD_REFERENCE = "aero_load_reference"
    LONGITUDINAL_ACCELERATION_REFERENCE = "longitudinal_acceleration_reference"
    LATERAL_ACCELERATION_REFERENCE = "lateral_acceleration_reference"
    VERTICAL_CURVATURE_LOAD_REFERENCE = "vertical_curvature_load_reference"
    KERB_INPUT_OFF = "kerb_input_off"
    BUMP_INPUT_OFF = "bump_input_off"
    ROUGHNESS_INPUT_OFF = "roughness_input_off"
    STATIC_RIDE_HEIGHT_NOMINAL = "static_ride_height_nominal"


class AttributionBaseline(StrEnum):
    """Reference state of an attribution: garage operating point or pre-event trigger window (``docs/equations.md``
    §7)."""

    OPERATING_POINT = "operating_point"
    TRIGGER = "trigger"


class AttributionOutcome(StrEnum):
    """Outcome Y attributed by Shapley values.

    ``event_probability`` and ``integrated_stall_hazard`` are dimensionless, ``severity_impulse`` is in N*s and
    ``stall_margin`` is in the unit of the stall coordinate.
    """

    EVENT_PROBABILITY = "event_probability"
    INTEGRATED_STALL_HAZARD = "integrated_stall_hazard"
    SEVERITY_IMPULSE = "severity_impulse"
    STALL_MARGIN = "stall_margin"


class Legality(StrEnum):
    """Legality of a setup setting: within a verified legal catalogue, within the placeholder catalogue used until the
    Dallara user manuals arrive (``docs/architecture.md`` "Honest limitations"), or illegal."""

    LEGAL = "legal"
    LEGAL_PLACEHOLDER_CATALOGUE = "legal_placeholder_catalogue"
    ILLEGAL = "illegal"


class ObjectiveKind(StrEnum):
    """Decision objectives (``docs/equations.md`` §7): J_DF = E[mean F_z] and J_R = CVaR_alpha(I) are mandatory."""

    MEAN_DOWNFORCE = "mean_downforce"
    CVAR_STALL_SEVERITY = "cvar_stall_severity"
    EXPECTED_STALL_COUNT = "expected_stall_count"
    LAP_TIME_PROXY = "lap_time_proxy"

    @property
    def sense(self) -> str:
        """``'maximize'`` or ``'minimize'``."""
        return "maximize" if self is ObjectiveKind.MEAN_DOWNFORCE else "minimize"

    @property
    def unit(self) -> str:
        """SI unit of the objective value."""
        return _OBJECTIVE_UNITS[self]


_OBJECTIVE_UNITS: Final[dict[ObjectiveKind, str]] = {
    ObjectiveKind.MEAN_DOWNFORCE: "N",
    ObjectiveKind.CVAR_STALL_SEVERITY: "N*s",
    ObjectiveKind.EXPECTED_STALL_COUNT: "1",
    ObjectiveKind.LAP_TIME_PROXY: "s",
}


class KerbRecommendation(StrEnum):
    """Per-kerb driving advice; only emitted at grade B or better (``docs/architecture.md`` Q4)."""

    AVOID = "avoid"
    ALLOWED = "allowed"


class PosteriorKind(StrEnum):
    """Causal filtered posterior or smoothed posterior."""

    FILTERED = "filtered"
    SMOOTHED = "smoothed"


class TimeGrid(StrEnum):
    """Time grid of a stored posterior: native asynchronous sample times or a uniform grid."""

    NATIVE_ASYNCHRONOUS = "native_asynchronous"
    UNIFORM = "uniform"


class LocalizationRepresentation(StrEnum):
    """Stored representation of an arc-length localization posterior (``docs/architecture.md`` §2 L1b).

    - ``gaussian``: one Gaussian in s per epoch (unimodal only);
    - ``gaussian_mixture``: up to ``max_modes`` weighted Gaussian modes per epoch (e.g. map-matching ambiguity on
      symmetric circuits);
    - ``particles``: a weighted particle cloud summarized by modes, optionally stored in full.
    """

    GAUSSIAN = "gaussian"
    GAUSSIAN_MIXTURE = "gaussian_mixture"
    PARTICLES = "particles"


class ArcLengthInitialization(StrEnum):
    """Initial arc-length knowledge of a localization run: a known start (e.g. pit exit) or an unknown start (prior
    uniform over the lap, which a single Gaussian cannot represent)."""

    KNOWN_START = "known_start"
    UNKNOWN_START = "unknown_start"


class KBVerdict(StrEnum):
    """Verdict tag of a knowledge-base fact: confirmed / corrected / unverifiable / unchecked / REFUTED (do not use)."""

    CONFIRMED = "confirmed"
    CORRECTED = "corrected"
    UNVERIFIABLE = "unverifiable"
    UNCHECKED = "unchecked"
    REFUTED = "refuted"


class KBConfidence(StrEnum):
    """Confidence tag of a knowledge-base fact."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EvidenceRole(StrEnum):
    """Role of an evidence item. Evidence shaping priors can never count as validation or plausibility evidence
    (ADR-0008)."""

    PRIOR = "prior"
    VALIDATION = "validation"
    PLAUSIBILITY = "plausibility"
    LABELLED_CIRCULAR = "labelled_circular"
    SCENARIO_ONLY = "scenario_only"


class ScenarioKind(StrEnum):
    """Kind of scenario config.

    - ``floor_stall_what_if``: imposed stall/reattachment thresholds and loss depth (problem-statement what-if); never a
      pack constant (``CLAUDE.md``).
    - ``null_floor``: floor that never stalls, for false-event gates (null world, G7).
    """

    FLOOR_STALL_WHAT_IF = "floor_stall_what_if"
    NULL_FLOOR = "null_floor"
