"""Channel maps: format-agnostic description of how a source export maps onto canonical SI channels.

One model serves every importer profile (``docs/architecture.md`` §2 L0). Public F1 streams arrive at ~3.7-4 Hz with
uneven sampling (KB ``telemetry-06``, ``telemetry-07``) in non-SI units such as km/h and 1/10 m (KB ``telemetry-03``);
FastF1 ``Date`` (UTC) is the only reliable time axis (KB ``telemetry-04``). F2/F3 team data is a post-session logger
export: extra sensors are logged only to the spec logger after approval and no team GPS exists (KB ``vehicle-08``;
F2 TR Art. 8.4.2 and 8.4.7 as verified in ``docs/architecture.md`` "Revision notes" item 5). Sensor installation
details are the metadata an Art. 8.4.7 approval documents.

Conversion convention for every channel: ``si = sign * (scale * raw + offset)``.
"""

from __future__ import annotations

from typing import Final, Literal, Self

from pydantic import Field, PositiveFloat, model_validator

from adtfs.contracts.base import ContractDocument, ContractModel, Identifier, NonEmptyStr, SIUnit
from adtfs.contracts.enums import (
    ChannelProfile,
    Corner,
    IsoAxis,
    LocalizationSource,
    SensorType,
    TimeReference,
    TimeUnit,
)
from adtfs.contracts.frames import IsoPoint
from adtfs.contracts.parameters import ensure_unique_values

__all__ = [
    "RESEARCH_ONLY_PROFILES",
    "ChannelMap",
    "ChannelSpec",
    "LocalizationSourceSpec",
    "SensorInstallation",
    "TimeColumnSpec",
]

RESEARCH_ONLY_PROFILES: Final[frozenset[ChannelProfile]] = frozenset(
    {ChannelProfile.FASTF1_NATIVE, ChannelProfile.OPENF1}
)
"""Profiles whose data is research-only: OpenF1 is CC BY-NC-SA 4.0 (KB ``telemetry-16``) and FastF1 data rights are
unclear (KB ``telemetry-17``)."""


class SensorInstallation(ContractModel):
    """Installation metadata of the sensor behind a channel (location, motion ratio, calibration, approval)."""

    sensor_type: SensorType
    """Physical sensor type."""
    location_iso_m: IsoPoint | None = None
    """Sensor position in the ISO 8855 vehicle frame [m]; ``None`` when unknown or not applicable."""
    corner: Corner | None = None
    """Wheel corner the sensor belongs to, for corner sensors such as damper pots and wheel speeds."""
    measurement_axis: IsoAxis | None = None
    """ISO axis measured after sign mapping, for directional sensors such as accelerometers."""
    motion_ratio: PositiveFloat | None = None
    """Sensor travel per unit wheel vertical travel at static ride height (dimensionless); convert manual values to
    this convention at load time."""
    calibration_ref: NonEmptyStr | None = None
    """Reference to the calibration record behind ``scale`` and ``offset``."""
    approval_ref: NonEmptyStr | None = None
    """Approval reference for an additional sensor (F2 TR Art. 8.4.7)."""
    notes: str = ""
    """Installation notes as documented for the Art. 8.4.7 approval (mounting, orientation, filtering)."""


class ChannelSpec(ContractModel):
    """Mapping of one source channel onto a canonical SI channel: ``si = sign * (scale * raw + offset)``."""

    canonical_name: Identifier
    """Canonical channel name used downstream (e.g. ``speed``, ``damper_fl``, ``brake_pressure_front``)."""
    source_name: NonEmptyStr
    """Channel or column name in the source export."""
    source_label: Identifier = "main"
    """Native stream (time base) of the channel, e.g. ``car`` or ``pos`` for FastF1; streams are asynchronous."""
    unit: SIUnit
    """SI unit after conversion."""
    source_unit: NonEmptyStr | None = None
    """Unit as written in the source (informational, e.g. ``km/h`` or ``1/10 m``)."""
    scale: float = 1.0
    """Multiplier from source units to SI (non-zero)."""
    offset: float = 0.0
    """Offset added after scaling, in SI units before the sign is applied."""
    sign: Literal[1, -1] = 1
    """Sign mapping onto the ISO 8855 convention (e.g. -1 for FIA Y to ISO y)."""
    nominal_rate_hz: PositiveFloat
    """Nominal (documented, not measured) sample rate [Hz]; estimators must use the actual time stamps, and the
    model-generated boundary comes from the measured per-session cadence, never from this value (ADR-0012)."""
    discrete: bool = False
    """True for discrete-valued channels (gear, DRS, on/off brake) that must not be interpolated."""
    anti_alias_cutoff_hz: PositiveFloat | None = None
    """Cut-off of the logger's anti-alias filter [Hz]; ``None`` when unknown or absent."""
    sensor: SensorInstallation | None = None
    """Sensor installation metadata; ``None`` for derived or feed-provided channels."""
    notes: str = ""
    """Free-text notes (e.g. error codes to mask)."""

    @model_validator(mode="after")
    def _scale(self) -> Self:
        if self.scale == 0.0:
            raise ValueError(f"channel {self.canonical_name!r}: scale must be non-zero")
        return self

    @property
    def nominal_nyquist_hz(self) -> float:
        """Half the nominal rate [Hz]; informational only.

        Public FastF1 streams are slower than nominal (measured car/position intervals differ from the nominal
        240/220 ms, ADR-0012), so the boundary above which content is model-generated is taken from the measured
        per-session median interval (:meth:`~adtfs.contracts.stream.StreamFrameSpec.measured_nyquist_hz`, and
        ``input_nyquist_hz`` of the posterior and streaming outputs), never from this property.
        """
        return 0.5 * self.nominal_rate_hz

    def to_si(self, raw: float) -> float:
        """Convert a raw source value to SI: ``sign * (scale * raw + offset)``."""
        return self.sign * (self.scale * raw + self.offset)


class TimeColumnSpec(ContractModel):
    """Source time column and its unit and origin."""

    source_name: NonEmptyStr
    """Time column name in the source export (e.g. FastF1 ``Date``)."""
    unit: TimeUnit
    """Unit of the raw time values."""
    reference: TimeReference
    """Origin of the time values: UTC epoch or session start."""


class LocalizationSourceSpec(ContractModel):
    """A localization operator available with this channel map and the canonical channels it consumes."""

    source: LocalizationSource
    """Localization operator."""
    channels: tuple[Identifier, ...] = ()
    """Canonical channels consumed by the operator (must exist in the map; empty for track-model-only operators)."""
    notes: str = ""
    """Free-text notes."""


class ChannelMap(ContractDocument):
    """Channel map of one importer profile: time column, channels and localization operators."""

    map_id: Identifier
    """Channel-map id, e.g. ``fastf1_native_2023``."""
    profile: ChannelProfile
    """Importer profile."""
    time: TimeColumnSpec
    """Source time column."""
    channels: tuple[ChannelSpec, ...] = Field(min_length=1)
    """Channel mappings; canonical names are unique and source channels are mapped once per stream."""
    localization_sources: tuple[LocalizationSourceSpec, ...] = Field(min_length=1)
    """Localization operators usable with this data, each listed once."""
    research_only: bool
    """True when the data may be used for research only (mandatory for FastF1 and OpenF1 profiles)."""
    verified_against_sample: bool = False
    """True once the profile has been checked against a real export sample."""
    sample_ref: NonEmptyStr | None = None
    """Reference to the verification sample (required when ``verified_against_sample``)."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        ensure_unique_values((ch.canonical_name for ch in self.channels), "canonical channel names")
        ensure_unique_values((f"{ch.source_label}/{ch.source_name}" for ch in self.channels), "source channels")
        ensure_unique_values((loc.source.value for loc in self.localization_sources), "localization sources")
        names = {ch.canonical_name for ch in self.channels}
        for loc in self.localization_sources:
            missing = sorted(set(loc.channels) - names)
            if missing:
                raise ValueError(f"localization source {loc.source} uses unknown channels: {', '.join(missing)}")
        sources = {loc.source for loc in self.localization_sources}
        if self.profile is ChannelProfile.MARELLI_WINTAX and LocalizationSource.GPS in sources:
            raise ValueError("marelli_wintax team exports carry no GPS (F2 TR Art. 8.4.2); remove the gps source")
        if self.profile in RESEARCH_ONLY_PROFILES and not self.research_only:
            raise ValueError(f"{self.profile} data is research-only; set research_only: true")
        if self.profile is ChannelProfile.FASTF1_NATIVE and self.time.reference is not TimeReference.UTC_EPOCH:
            raise ValueError("fastf1_native maps must use the UTC 'Date' time axis (reference utc_epoch)")
        if self.verified_against_sample and self.sample_ref is None:
            raise ValueError("verified_against_sample needs a sample_ref")
        return self

    def channel(self, canonical_name: str) -> ChannelSpec:
        """Return the channel ``canonical_name``; ``KeyError`` when absent."""
        for item in self.channels:
            if item.canonical_name == canonical_name:
                return item
        raise KeyError(f"channel map {self.map_id!r} has no channel {canonical_name!r}")
