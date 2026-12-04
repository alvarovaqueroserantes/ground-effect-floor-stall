"""Stream frames: Parquet column conventions for native (never interpolated) measurement streams plus session metadata.

Column conventions of a stream-frame Parquet file:

- ``t_ns``: int64 nanoseconds since the Unix epoch, UTC. Public F1 streams use the FastF1 ``Date`` field, the only
  reliable time axis (KB ``telemetry-04``).
- ``source``: string label of the native stream each row came from (e.g. ``car`` and ``pos``). FastF1 merged samples,
  labelled ``interpolation`` in code or ``interpolated`` in the docs, are forbidden (KB ``telemetry-11``): physics never
  consumes interpolated samples (``CLAUDE.md``).
- One float64 column per canonical channel, in SI units.
- One bool column ``<channel>__measured`` per channel: True where the row holds a native measurement of that channel.
  Where it is False the value column is null or NaN. Native streams are asynchronous, so rows of one stream leave the
  other streams' channels unmeasured (KB ``telemetry-04``).

Rows are ordered by ``t_ns``; within one ``source`` label time stamps are strictly increasing after duplicate removal.

The measured cadence of each native stream (median sample interval of the session) is recorded in the sidecar, because
public streams run slower than their nominal 240/220 ms (ADR-0012): content above half the measured rate is
model-generated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from adtfs.contracts.base import (
    ContractDocument,
    ContractModel,
    Identifier,
    NonEmptyStr,
    Sha256Hex,
    SIUnit,
    UtcDatetime,
)
from adtfs.contracts.channels import RESEARCH_ONLY_PROFILES
from adtfs.contracts.enums import ChannelProfile, DataTier, Series
from adtfs.contracts.parameters import ensure_unique_values

__all__ = [
    "FORBIDDEN_SOURCE_LABELS",
    "MEASURED_MASK_SUFFIX",
    "SOURCE_COLUMN",
    "TIME_COLUMN",
    "SessionMetadata",
    "SourceCadence",
    "SourceFileRef",
    "StreamChannelColumn",
    "StreamFrameSpec",
    "normalize_dtype",
]

TIME_COLUMN: Final[str] = "t_ns"
"""Name of the int64 UTC nanosecond time column."""
SOURCE_COLUMN: Final[str] = "source"
"""Name of the string column labelling the native stream of each row."""
MEASURED_MASK_SUFFIX: Final[str] = "__measured"
"""Suffix of the per-channel bool mask column."""
FORBIDDEN_SOURCE_LABELS: Final[frozenset[str]] = frozenset({"interpolation", "interpolated", "merged", "resampled"})
"""Row labels that denote synthetic samples and may never appear in a stream frame."""

_DTYPE_ALIASES: Final[dict[str, str]] = {
    "double": "float64",
    "float64": "float64",
    "int64": "int64",
    "bool": "bool",
    "boolean": "bool",
    "string": "string",
    "large_string": "string",
    "utf8": "string",
    "large_utf8": "string",
}


def normalize_dtype(dtype: str) -> str:
    """Map Arrow/pandas dtype spellings (``double``, ``large_string``) onto float64, int64, bool and string."""
    return _DTYPE_ALIASES.get(dtype, dtype)


class StreamChannelColumn(ContractModel):
    """A canonical channel stored as a float64 SI column with its ``__measured`` mask column."""

    name: Identifier
    """Canonical channel name and value column name; must not contain a double underscore."""
    unit: SIUnit
    """SI unit of the column values."""
    source_label: Identifier
    """Native stream label whose rows measure this channel."""
    discrete: bool = False
    """True for discrete-valued channels (gear, DRS, on/off brake) stored as float64 codes."""

    @model_validator(mode="after")
    def _name(self) -> Self:
        if "__" in self.name:
            raise ValueError(f"channel column {self.name!r} must not contain '__' (reserved for mask columns)")
        if self.name in (TIME_COLUMN, SOURCE_COLUMN):
            raise ValueError(f"channel column name {self.name!r} is reserved")
        return self

    @property
    def mask_column(self) -> str:
        """Name of the bool mask column."""
        return f"{self.name}{MEASURED_MASK_SUFFIX}"


class SourceFileRef(ContractModel):
    """A raw source file behind a stream frame, identified by name and SHA-256 (see ``adtfs.core.provenance``)."""

    file_name: NonEmptyStr
    """File name under ``ADTFS_DATA_ROOT``."""
    sha256: Sha256Hex
    """SHA-256 of the file bytes."""
    provenance_sidecar: NonEmptyStr | None = None
    """File name of the provenance sidecar (URL, licence, retrieval time, SHA-256)."""


class SourceCadence(ContractModel):
    """Measured cadence of one native stream over the session (ADR-0012: never the nominal rate)."""

    source_label: Identifier
    """Native stream label, e.g. ``car`` or ``pos``."""
    median_interval_s: PositiveFloat
    """Median interval between consecutive native samples of the stream in the session [s]."""
    n_intervals: PositiveInt
    """Number of intervals behind the median."""

    @property
    def measured_nyquist_hz(self) -> float:
        """Half the measured median rate, 0.5 / median_interval_s [Hz]; content above it is model-generated."""
        return 0.5 / self.median_interval_s


class SessionMetadata(ContractModel):
    """Metadata of the session, car and driver a stream frame belongs to."""

    session_id: NonEmptyStr
    """Session identifier, unique across the data store."""
    series: Series
    """Racing series."""
    season: int = Field(ge=1950, le=2100)
    """Season."""
    event_name: NonEmptyStr
    """Event name."""
    session_name: NonEmptyStr
    """Session name (e.g. practice, qualifying, race)."""
    circuit_id: Identifier
    """Circuit identifier used by the track twin."""
    driver_ref: NonEmptyStr
    """Driver or car reference (e.g. car number); no personal data beyond what the source publishes."""
    pack_id: Identifier | None = None
    """Vehicle pack used to interpret the data, when known."""
    data_tier: DataTier
    """Observation tier of the data."""
    channel_profile: ChannelProfile
    """Importer profile that produced the frame."""
    channel_map_id: Identifier | None = None
    """Channel map used by the importer."""
    start_utc: UtcDatetime
    """Session (or recording) start, UTC."""
    end_utc: UtcDatetime
    """Session (or recording) end, UTC, not before ``start_utc``."""
    source_files: tuple[SourceFileRef, ...] = ()
    """Raw files the frame was built from."""
    research_only: bool
    """True when licence terms restrict the data to research use."""
    notes: str = ""
    """Free-text notes (e.g. completeness remarks)."""

    @model_validator(mode="after")
    def _times(self) -> Self:
        for label, stamp in (("start_utc", self.start_utc), ("end_utc", self.end_utc)):
            offset = stamp.utcoffset()
            if offset is None or offset.total_seconds() != 0.0:
                raise ValueError(f"{label} must be expressed in UTC (zero offset)")
        if self.end_utc < self.start_utc:
            raise ValueError("end_utc precedes start_utc")
        return self


class StreamFrameSpec(ContractDocument):
    """Sidecar describing one stream-frame Parquet file: fixed column conventions, channels and session metadata."""

    time_column: Literal["t_ns"] = "t_ns"
    """Time column name (int64 UTC nanoseconds)."""
    time_dtype: Literal["int64"] = "int64"
    """Time column dtype."""
    time_zone: Literal["UTC"] = "UTC"
    """Time zone of the time column."""
    source_column: Literal["source"] = "source"
    """Row source-label column name (string)."""
    source_labels: tuple[Identifier, ...] = Field(min_length=1)
    """Allowed native stream labels (e.g. ``car``, ``pos``); synthetic labels are forbidden."""
    channels: tuple[StreamChannelColumn, ...] = Field(min_length=1)
    """Channel columns; names are unique."""
    session: SessionMetadata
    """Session metadata."""
    source_cadence: tuple[SourceCadence, ...] = ()
    """Measured cadence per native stream, at most one entry per declared source label."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        ensure_unique_values(self.source_labels, "source labels")
        forbidden = sorted(set(self.source_labels) & FORBIDDEN_SOURCE_LABELS)
        if forbidden:
            raise ValueError(f"synthetic source labels are not allowed in a stream frame: {', '.join(forbidden)}")
        ensure_unique_values((ch.name for ch in self.channels), "channel column names")
        unknown = sorted({ch.source_label for ch in self.channels} - set(self.source_labels))
        if unknown:
            raise ValueError(f"channels reference undeclared source labels: {', '.join(unknown)}")
        ensure_unique_values((item.source_label for item in self.source_cadence), "source cadence labels")
        undeclared = sorted({item.source_label for item in self.source_cadence} - set(self.source_labels))
        if undeclared:
            raise ValueError(f"source cadence references undeclared source labels: {', '.join(undeclared)}")
        if self.session.channel_profile in RESEARCH_ONLY_PROFILES and not self.session.research_only:
            raise ValueError("FastF1 and OpenF1 frames are research-only (KB telemetry-16, telemetry-17)")
        return self

    def measured_nyquist_hz(self, source_label: str) -> float:
        """Half the measured median rate of stream ``source_label`` [Hz]; ``KeyError`` when no cadence is recorded."""
        for item in self.source_cadence:
            if item.source_label == source_label:
                return item.measured_nyquist_hz
        raise KeyError(f"no measured cadence recorded for source label {source_label!r}")

    def expected_columns(self) -> tuple[tuple[str, str], ...]:
        """Ordered ``(column, dtype)`` pairs: time, source, then each channel followed by its mask."""
        columns: list[tuple[str, str]] = [(TIME_COLUMN, "int64"), (SOURCE_COLUMN, "string")]
        for channel in self.channels:
            columns.append((channel.name, "float64"))
            columns.append((channel.mask_column, "bool"))
        return tuple(columns)

    def check_columns(self, columns: Mapping[str, str]) -> list[str]:
        """Compare actual ``{column: dtype}`` (Arrow or pandas spellings) with the spec; return a list of problems."""
        problems: list[str] = []
        expected = dict(self.expected_columns())
        actual = {name: normalize_dtype(dtype) for name, dtype in columns.items()}
        for name, dtype in expected.items():
            if name not in actual:
                problems.append(f"missing column {name!r}")
            elif actual[name] != dtype:
                problems.append(f"column {name!r} has dtype {actual[name]!r}, expected {dtype!r}")
        problems.extend(f"unexpected column {name!r}" for name in actual if name not in expected)
        return problems
