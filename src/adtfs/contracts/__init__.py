"""Frozen AD-TFS data contracts (pydantic v2), shared by every milestone.

The contracts are owned by the orchestrator and frozen per milestone: their JSON schemas live in
``contracts/schemas`` and ``contracts/MANIFEST.json`` records the contract version, the SHA-256 of every schema and the
SHA-256 of every contract source file in this package (validator rules are code, not schema). Regenerate with
``uv run python -m adtfs.contracts.export`` and verify with ``--check``; any change is caught by
``tests/unit/contracts``.

Modules:

- :mod:`~adtfs.contracts.base`: base classes, constrained types, :data:`CONTRACT_VERSION`.
- :mod:`~adtfs.contracts.enums`: grades, tiers, datums, provenance, ground condition, taxonomy and other enumerations.
- :mod:`~adtfs.contracts.priors`: prior distributions (discriminated union) with mean, variance and support.
- :mod:`~adtfs.contracts.quantities`, :mod:`~adtfs.contracts.frames`: estimates, datum-tagged heights, ISO/FIA points
  and datum placements with status and prior (ADR-0015).
- :mod:`~adtfs.contracts.parameters`, :mod:`~adtfs.contracts.setup_space`, :mod:`~adtfs.contracts.vehicle`: packs.
- :mod:`~adtfs.contracts.channels`, :mod:`~adtfs.contracts.stream`, :mod:`~adtfs.contracts.provenance`: L0 channel
  maps, Parquet stream frames and provenance sidecars.
- :mod:`~adtfs.contracts.track`, :mod:`~adtfs.contracts.localization`, :mod:`~adtfs.contracts.kinematics`,
  :mod:`~adtfs.contracts.model`: L1-L3 interfaces.
- :mod:`~adtfs.contracts.stream_output`, :mod:`~adtfs.contracts.events`, :mod:`~adtfs.contracts.decisions`: products.
- :mod:`~adtfs.contracts.scenario`, :mod:`~adtfs.contracts.registries`: scenario configs, KB fact and evidence
  registries.
- :mod:`~adtfs.contracts.reserved`: reserved stubs ``StreamState``, ``PosteriorStore`` (M4) and ``SynthWorld`` (M3).
"""

from __future__ import annotations

from adtfs.contracts.base import (
    CONTRACT_VERSION,
    ContractDocument,
    ContractModel,
    is_compatible_contract_version,
)
from adtfs.contracts.channels import ChannelMap, ChannelSpec, LocalizationSourceSpec, SensorInstallation, TimeColumnSpec
from adtfs.contracts.decisions import (
    FixCard,
    HoleWearConstraint,
    KerbAdvice,
    MemorylessCandidateResult,
    MemorylessComparison,
    ObjectiveValue,
    ParetoCandidate,
    ParetoObjective,
    ParetoReport,
    PredictedEffect,
)
from adtfs.contracts.enums import (
    SYNTHETIC_MAX_GRADE,
    ArcLengthInitialization,
    AttributionBaseline,
    AttributionOutcome,
    Axle,
    ChannelProfile,
    Corner,
    DataTier,
    Datum,
    EventClass,
    EventState,
    EvidenceGrade,
    EvidenceRole,
    FiaLongitudinalDatum,
    FloorMode,
    FloorRegion,
    FloorVariant,
    GroundCondition,
    HysteresisClass,
    InformationBand,
    IntegratorKind,
    InterventionChannel,
    IsoAxis,
    KBConfidence,
    KBVerdict,
    KerbProfile,
    KerbRecommendation,
    Legality,
    LocalizationRepresentation,
    LocalizationSource,
    LoopWidthClass,
    ObjectiveKind,
    PackRole,
    ParameterStatus,
    PosteriorKind,
    ProvenanceClass,
    ScenarioKind,
    SensorType,
    Series,
    SetupLeverKind,
    StallCoordinate,
    TimeGrid,
    TimeReference,
    TimeUnit,
    TrackSide,
    VehicleModelOrder,
    check_grade_within_tier,
    max_grade,
)
from adtfs.contracts.events import (
    ArcLengthInterval,
    AttributionRecord,
    ChannelAttribution,
    EventClassProbability,
    EventRecord,
    HoleWear,
    HysteresisCost,
    TimePosterior,
)
from adtfs.contracts.frames import FiaFrameConversion, FiaPoint, IsoPoint
from adtfs.contracts.kinematics import KinematicPosteriorSpec, StateComponent
from adtfs.contracts.localization import LocalizationPosterior
from adtfs.contracts.model import ModelSpec
from adtfs.contracts.parameters import ParameterSpec
from adtfs.contracts.priors import (
    PRIOR_ADAPTER,
    Fixed,
    LogNormal,
    LogUniform,
    Normal,
    Prior,
    SpikeAndSlab,
    TruncatedNormal,
    Uniform,
)
from adtfs.contracts.provenance import ProvenanceRecord
from adtfs.contracts.quantities import (
    DatumHeight,
    GaussianSummary,
    HeightEstimate,
    Interval,
    MonteCarloEstimate,
    ProbabilityEstimate,
    convert_height_datum,
)
from adtfs.contracts.registries import (
    CircularityRegistry,
    EvidenceItem,
    KBFactRecord,
    KBFactRegistry,
    ScopeRestriction,
)
from adtfs.contracts.reserved import PosteriorStore, StreamState, SynthWorld
from adtfs.contracts.scenario import ScenarioConfig, ScenarioThresholds, ScenarioVariant
from adtfs.contracts.setup_space import (
    CatalogueDomain,
    CatalogueEntry,
    ContinuousDomain,
    DiscreteCatalogue,
    IntegerDomain,
    LeverSetting,
    SetupLever,
    SetupSpace,
)
from adtfs.contracts.stream import (
    SessionMetadata,
    SourceCadence,
    SourceFileRef,
    StreamChannelColumn,
    StreamFrameSpec,
)
from adtfs.contracts.stream_output import (
    InformationRatio,
    MarginDecomposition,
    MarginTerm,
    RegionStreamState,
    StreamOutput,
)
from adtfs.contracts.track import BumpFeature, KerbSegment, RoughnessParameters, TrackLookupResult
from adtfs.contracts.vehicle import AssumptionCheck, PlankGroup, PlankHole, VehiclePack

__all__ = [
    "CONTRACT_VERSION",
    "PRIOR_ADAPTER",
    "SYNTHETIC_MAX_GRADE",
    "ArcLengthInitialization",
    "ArcLengthInterval",
    "AssumptionCheck",
    "AttributionBaseline",
    "AttributionOutcome",
    "AttributionRecord",
    "Axle",
    "BumpFeature",
    "CatalogueDomain",
    "CatalogueEntry",
    "ChannelAttribution",
    "ChannelMap",
    "ChannelProfile",
    "ChannelSpec",
    "CircularityRegistry",
    "ContinuousDomain",
    "ContractDocument",
    "ContractModel",
    "Corner",
    "DataTier",
    "Datum",
    "DatumHeight",
    "DiscreteCatalogue",
    "EventClass",
    "EventClassProbability",
    "EventRecord",
    "EventState",
    "EvidenceGrade",
    "EvidenceItem",
    "EvidenceRole",
    "FiaFrameConversion",
    "FiaLongitudinalDatum",
    "FiaPoint",
    "FixCard",
    "Fixed",
    "FloorMode",
    "FloorRegion",
    "FloorVariant",
    "GaussianSummary",
    "GroundCondition",
    "HeightEstimate",
    "HoleWear",
    "HoleWearConstraint",
    "HysteresisClass",
    "HysteresisCost",
    "InformationBand",
    "InformationRatio",
    "IntegerDomain",
    "IntegratorKind",
    "Interval",
    "InterventionChannel",
    "IsoAxis",
    "IsoPoint",
    "KBConfidence",
    "KBFactRecord",
    "KBFactRegistry",
    "KBVerdict",
    "KerbAdvice",
    "KerbProfile",
    "KerbRecommendation",
    "KerbSegment",
    "KinematicPosteriorSpec",
    "Legality",
    "LeverSetting",
    "LocalizationPosterior",
    "LocalizationRepresentation",
    "LocalizationSource",
    "LocalizationSourceSpec",
    "LogNormal",
    "LogUniform",
    "LoopWidthClass",
    "MarginDecomposition",
    "MarginTerm",
    "MemorylessCandidateResult",
    "MemorylessComparison",
    "ModelSpec",
    "MonteCarloEstimate",
    "Normal",
    "ObjectiveKind",
    "ObjectiveValue",
    "PackRole",
    "ParameterSpec",
    "ParameterStatus",
    "ParetoCandidate",
    "ParetoObjective",
    "ParetoReport",
    "PlankGroup",
    "PlankHole",
    "PosteriorKind",
    "PosteriorStore",
    "PredictedEffect",
    "Prior",
    "ProbabilityEstimate",
    "ProvenanceClass",
    "ProvenanceRecord",
    "RegionStreamState",
    "RoughnessParameters",
    "ScenarioConfig",
    "ScenarioKind",
    "ScenarioThresholds",
    "ScenarioVariant",
    "ScopeRestriction",
    "SensorInstallation",
    "SensorType",
    "Series",
    "SessionMetadata",
    "SetupLever",
    "SetupLeverKind",
    "SetupSpace",
    "SourceCadence",
    "SourceFileRef",
    "SpikeAndSlab",
    "StallCoordinate",
    "StateComponent",
    "StreamChannelColumn",
    "StreamFrameSpec",
    "StreamOutput",
    "StreamState",
    "SynthWorld",
    "TimeColumnSpec",
    "TimeGrid",
    "TimePosterior",
    "TimeReference",
    "TimeUnit",
    "TrackLookupResult",
    "TrackSide",
    "TruncatedNormal",
    "Uniform",
    "VehicleModelOrder",
    "VehiclePack",
    "check_grade_within_tier",
    "convert_height_datum",
    "is_compatible_contract_version",
    "max_grade",
]
