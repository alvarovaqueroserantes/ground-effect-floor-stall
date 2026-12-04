"""Decoder for the raw live-timing car and position streams (``CarData.z.jsonStream`` / ``Position.z.jsonStream``).

FastF1 3.8.3 parses these streams into ``Session.car_data`` / ``Session.pos_data`` but casts the brake channel to
``bool`` (so the raw code 104 becomes ``True``), zero-fills rows of drivers missing from an entry, and rounds ``Date``
to milliseconds. The ingest keeps FastF1's per-driver frames as the value source and uses this decoder only for the
raw integer brake code and for cross-checking FastF1's parse. The records passed in are the cached HTTP bodies
returned by ``fastf1._api.fetch_page``; nothing here touches the network.

Record format (one line per record): a 12-character session timestamp ``HH:MM:SS.mmm`` followed by a JSON string
holding base64-encoded raw-deflate JSON.
"""

from __future__ import annotations

import base64
import json
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

TIMESTAMP_LENGTH = 12
NS_PER_MS = 1_000_000
NS_PER_US = 1_000

I64 = npt.NDArray[np.int64]


def decode_payload(payload: str) -> Any:
    """Decode one ``.z`` payload (optionally quoted base64 of raw-deflate UTF-8 JSON)."""
    text = payload.strip().strip('"')
    raw = zlib.decompress(base64.b64decode(text), -zlib.MAX_WBITS)
    return json.loads(raw.decode("utf-8-sig"))


def parse_utc_ns(stamps: Sequence[str]) -> I64:
    """Parse ISO-8601 UTC stamps such as ``2024-06-22T13:48:04.4385994Z`` to int64 nanoseconds since the epoch."""
    cleaned = [s[:-1] if s.endswith(("Z", "z")) else s for s in stamps]
    return np.asarray(np.array(cleaned, dtype="datetime64[ns]").astype(np.int64), dtype=np.int64)


def round_ns_to_ms_half_even(t_ns: I64) -> I64:
    """Round nanosecond timestamps to milliseconds with ties to even (pandas ``Series.dt.round('ms')`` semantics)."""
    quotient, remainder = np.divmod(t_ns, NS_PER_MS)
    half = NS_PER_MS // 2
    round_up = (remainder > half) | ((remainder == half) & (quotient % 2 == 1))
    return np.asarray((quotient + round_up.astype(np.int64)) * NS_PER_MS, dtype=np.int64)


def fastf1_date_ns(t_utc_ns: I64) -> I64:
    """Reproduce ``Session.car_data/pos_data['Date']``: FastF1 truncates stamps to microseconds, then rounds to ms."""
    truncated_us = np.floor_divide(t_utc_ns, NS_PER_US) * NS_PER_US
    return round_ns_to_ms_half_even(np.asarray(truncated_us, dtype=np.int64))


@dataclass(frozen=True)
class RawCarSamples:
    """Raw car-stream samples of one driver in stream order (not deduplicated)."""

    t_utc_ns: I64
    t_ms_ns: I64
    rpm: I64
    speed_kph: I64
    gear: I64
    throttle: I64
    brake: I64
    drs: I64

    def __len__(self) -> int:
        return int(self.t_utc_ns.size)


@dataclass(frozen=True)
class RawPosSamples:
    """Raw position-stream samples of one driver in stream order (not deduplicated)."""

    t_utc_ns: I64
    t_ms_ns: I64
    x: I64
    y: I64
    z: I64
    status: tuple[str | None, ...]

    def __len__(self) -> int:
        return int(self.t_utc_ns.size)


@dataclass
class DecodeStats:
    """Counters of the raw decode."""

    n_records: int = 0
    n_records_failed: int = 0
    n_entries: int = 0
    n_samples_skipped_missing_channels: int = 0
    first_error: str = ""
    drivers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_records": self.n_records,
            "n_records_failed": self.n_records_failed,
            "n_entries": self.n_entries,
            "n_samples_skipped_missing_channels": self.n_samples_skipped_missing_channels,
            "first_error": self.first_error,
            "drivers": list(self.drivers),
        }


_CAR_CHANNELS = ("0", "2", "3", "4", "5")  # rpm, speed, gear, throttle, brake; DRS ("45") defaults to 0 as in FastF1


def decode_car_records(records: Iterable[str]) -> tuple[dict[str, RawCarSamples], DecodeStats]:
    """Decode raw ``CarData.z`` records into per-driver integer arrays."""
    stats = DecodeStats()
    stamps: dict[str, list[str]] = {}
    values: dict[str, list[tuple[int, int, int, int, int, int]]] = {}
    for record in records:
        stats.n_records += 1
        try:
            message = decode_payload(record[TIMESTAMP_LENGTH:])
            for entry in message["Entries"]:
                stats.n_entries += 1
                utc = str(entry["Utc"])
                for drv, car in entry["Cars"].items():
                    channels = car["Channels"]
                    if any(key not in channels for key in _CAR_CHANNELS):
                        stats.n_samples_skipped_missing_channels += 1
                        continue
                    stamps.setdefault(drv, []).append(utc)
                    values.setdefault(drv, []).append(
                        (
                            int(channels["0"]),
                            int(channels["2"]),
                            int(channels["3"]),
                            int(channels["4"]),
                            int(channels["5"]),
                            int(channels.get("45", 0)),
                        )
                    )
        except (ValueError, KeyError, TypeError, AttributeError, zlib.error) as exc:
            stats.n_records_failed += 1
            if not stats.first_error:
                stats.first_error = repr(exc)
    out: dict[str, RawCarSamples] = {}
    for drv, drv_stamps in stamps.items():
        t_utc = parse_utc_ns(drv_stamps)
        arr = np.asarray(values[drv], dtype=np.int64).reshape(-1, 6)
        out[drv] = RawCarSamples(
            t_utc_ns=t_utc,
            t_ms_ns=fastf1_date_ns(t_utc),
            rpm=arr[:, 0].copy(),
            speed_kph=arr[:, 1].copy(),
            gear=arr[:, 2].copy(),
            throttle=arr[:, 3].copy(),
            brake=arr[:, 4].copy(),
            drs=arr[:, 5].copy(),
        )
    stats.drivers = sorted(out, key=_driver_sort_key)
    return out, stats


def decode_pos_records(records: Iterable[str]) -> tuple[dict[str, RawPosSamples], DecodeStats]:
    """Decode raw ``Position.z`` records into per-driver integer arrays."""
    stats = DecodeStats()
    stamps: dict[str, list[str]] = {}
    coords: dict[str, list[tuple[int, int, int]]] = {}
    statuses: dict[str, list[str | None]] = {}
    for record in records:
        stats.n_records += 1
        try:
            message = decode_payload(record[TIMESTAMP_LENGTH:])
            for sample in message["Position"]:
                stats.n_entries += 1
                stamp = str(sample["Timestamp"])
                for drv, pos in sample["Entries"].items():
                    if any(key not in pos for key in ("X", "Y", "Z")):
                        stats.n_samples_skipped_missing_channels += 1
                        continue
                    status = pos.get("Status")
                    if status is not None and str(status).isdigit():
                        status = "OffTrack" if int(status) else "OnTrack"  # legacy numeric mapping, as in FastF1
                    stamps.setdefault(drv, []).append(stamp)
                    coords.setdefault(drv, []).append((int(pos["X"]), int(pos["Y"]), int(pos["Z"])))
                    statuses.setdefault(drv, []).append(None if status is None else str(status))
        except (ValueError, KeyError, TypeError, AttributeError, zlib.error) as exc:
            stats.n_records_failed += 1
            if not stats.first_error:
                stats.first_error = repr(exc)
    out: dict[str, RawPosSamples] = {}
    for drv, drv_stamps in stamps.items():
        t_utc = parse_utc_ns(drv_stamps)
        arr = np.asarray(coords[drv], dtype=np.int64).reshape(-1, 3)
        out[drv] = RawPosSamples(
            t_utc_ns=t_utc,
            t_ms_ns=fastf1_date_ns(t_utc),
            x=arr[:, 0].copy(),
            y=arr[:, 1].copy(),
            z=arr[:, 2].copy(),
            status=tuple(statuses[drv]),
        )
    stats.drivers = sorted(out, key=_driver_sort_key)
    return out, stats


def _driver_sort_key(drv: str) -> tuple[int, str]:
    return (int(drv), drv) if drv.isdigit() else (10_000, drv)


def first_occurrence_index(t_ns: I64) -> tuple[I64, I64]:
    """Return ``(sorted_unique_t, index_of_first_occurrence)`` using a stable sort (keeps stream order among ties)."""
    order = np.argsort(t_ns, kind="stable")
    t_sorted = t_ns[order]
    if t_sorted.size == 0:
        return t_sorted, order
    keep = np.empty(t_sorted.size, dtype=bool)
    keep[0] = True
    keep[1:] = t_sorted[1:] != t_sorted[:-1]
    return np.asarray(t_sorted[keep], dtype=np.int64), np.asarray(order[keep], dtype=np.int64)
