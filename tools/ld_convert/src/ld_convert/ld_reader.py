"""Thin typed wrapper around gotzl/ldparser (GPL-3.0) for reading MoTeC ``.ld`` files.

This is the only module that imports ``ldparser``. It exposes header fields, channel metadata and decoded channel values
(``value = (raw / scale * 10**-dec + shift) * mul``, as implemented upstream) with explicit sample-count checks.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ldparser
import numpy as np
import numpy.typing as npt

LDPARSER_REPO = "gotzl/ldparser"
LDPARSER_COMMIT = "57935b7d7b15cce2532a593afba66728dc0927fe"
LDPARSER_SHA256 = "df453e0b74309bc425f92e659f7d9bedc99a74496bbe961b2c279817961f56d5"
LDPARSER_LICENCE = "GPL-3.0"


class LdReadError(RuntimeError):
    """Raised when a channel cannot be decoded completely."""


def ldparser_fingerprint() -> dict[str, str | bool]:
    """Identify the installed ldparser module and check it against the pinned upstream digest."""
    module_path = Path(str(ldparser.__file__))
    digest = hashlib.sha256(module_path.read_bytes()).hexdigest()
    return {
        "repo": LDPARSER_REPO,
        "commit": LDPARSER_COMMIT,
        "licence": LDPARSER_LICENCE,
        "module_sha256": digest,
        "matches_pinned_sha256": digest == LDPARSER_SHA256,
    }


@dataclass(frozen=True, slots=True)
class ChannelMeta:
    """Metadata of one logged channel; ``name`` is the long (32 character) name, ``short_name`` the 8 character one."""

    index: int
    name: str
    short_name: str
    unit: str
    frequency_hz: int
    sample_count: int
    dtype: str | None
    shift: int
    mul: int
    scale: int
    dec: int

    @property
    def duration_s(self) -> float | None:
        return self.sample_count / self.frequency_hz if self.frequency_hz > 0 else None


@dataclass(frozen=True, slots=True)
class LdHeader:
    """File-level header fields. The driver field is deliberately not exposed (only whether it is filled)."""

    vehicle_id: str
    venue: str
    recorded_local: str
    short_comment: str
    event_name: str | None
    event_session: str | None
    event_comment: str | None
    driver_field_filled: bool
    channel_count: int


def _dtype_name(dtype: Any) -> str | None:
    return None if dtype is None else np.dtype(dtype).name


class LdFile:
    """An opened ``.ld`` file; channel values are read lazily from disk."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._ld = ldparser.ldData.fromfile(str(path))

    @property
    def header(self) -> LdHeader:
        head = self._ld.head
        event = head.event
        return LdHeader(
            vehicle_id=str(head.vehicleid),
            venue=str(head.venue),
            recorded_local=head.datetime.isoformat(),
            short_comment=str(head.short_comment),
            event_name=None if event is None else str(event.name),
            event_session=None if event is None else str(event.session),
            event_comment=None if event is None else str(event.comment),
            driver_field_filled=bool(str(head.driver).strip()),
            channel_count=len(self._ld.channs),
        )

    @property
    def channels(self) -> list[ChannelMeta]:
        return [
            ChannelMeta(
                index=index,
                name=str(chan.name),
                short_name=str(chan.short_name),
                unit=str(chan.unit),
                frequency_hz=int(chan.freq),
                sample_count=int(chan.data_len),
                dtype=_dtype_name(chan.dtype),
                shift=int(chan.shift),
                mul=int(chan.mul),
                scale=int(chan.scale),
                dec=int(chan.dec),
            )
            for index, chan in enumerate(self._ld.channs)
        ]

    def values(self, index: int) -> npt.NDArray[np.float64]:
        """Decoded values of channel ``index`` as float64; raises if the dtype is unknown or samples are missing."""
        chan = self._ld.channs[index]
        if chan.dtype is None:
            msg = f"channel {chan.name!r} has an unknown data type"
            raise LdReadError(msg)
        data = chan.data
        if data is None or len(data) != chan.data_len:
            got = 0 if data is None else len(data)
            msg = f"channel {chan.name!r}: read {got} of {chan.data_len} samples"
            raise LdReadError(msg)
        return np.asarray(data, dtype=np.float64)
