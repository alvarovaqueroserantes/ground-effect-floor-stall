"""Record builders shared by the ingest-tool tests (offline: no network, no FastF1 cache on disk)."""

from __future__ import annotations

import base64
import json
import zlib
from typing import Any


def encode_record(session_time: str, message: dict[str, Any]) -> str:
    """Encode a live-timing ``.z`` record: 12-char timestamp + quoted base64 of raw-deflate JSON."""
    assert len(session_time) == 12
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw = compressor.compress(json.dumps(message).encode("utf-8")) + compressor.flush()
    return f'{session_time}"{base64.b64encode(raw).decode("ascii")}"'


def car_entry(utc: str, cars: dict[str, dict[str, int]]) -> dict[str, Any]:
    return {"Utc": utc, "Cars": {drv: {"Channels": channels} for drv, channels in cars.items()}}


def channels(values: tuple[int, int, int, int, int], drs: int | None = 8) -> dict[str, int]:
    """Car-data channels from ``(rpm, speed_kph, gear, throttle, brake)`` plus an optional DRS code."""
    rpm, speed, gear, throttle, brake = values
    out = {"0": rpm, "2": speed, "3": gear, "4": throttle, "5": brake}
    if drs is not None:
        out["45"] = drs
    return out
