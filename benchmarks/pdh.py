"""Windows performance counters (PDH) for CPU frequency, performance limits and thermal-zone throttling state.

Counter paths are added with ``PdhAddEnglishCounterW``, so the localized Windows installation of this machine does not
change their names. Everything here is read-only.

Counters of the "Processor Information" set, per logical processor:

- ``% Processor Performance``: performance relative to the nominal frequency, averaged over the sample interval. The
  effective frequency is ``Processor Frequency`` x ``% Processor Performance`` / 100.
- ``Processor Frequency``: the nominal frequency from the processor power manager (MHz). On this machine it reads the
  same value on every logical processor, so on its own it cannot show capping or boost.
- ``% Processor Time`` (utilization) and ``% Processor Utility`` (utilization scaled by performance).
- ``% Performance Limit`` and ``Performance Limit Flags``: firmware or OS performance caps; 100 % and 0 when uncapped.

Counters of the "Thermal Zone Information" set, per ACPI thermal zone: ``High Precision Temperature`` (tenths of a
kelvin), ``% Passive Limit`` (below 100 % while passive cooling throttles the processors) and ``Throttle Reasons``.
"""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Mapping, Sequence
from ctypes import wintypes
from typing import Any, ClassVar

IS_WINDOWS = sys.platform == "win32"

PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_NOCAP100 = 0x00008000
PDH_MORE_DATA = 0x800007D2
PDH_VALID_STATUSES = frozenset({0x0, 0x1})  # PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA
KELVIN_OFFSET = 273.15

PROCESSOR_COUNTERS: dict[str, str] = {
    "perf_pct": r"\Processor Information(*)\% Processor Performance",
    "freq_mhz": r"\Processor Information(*)\Processor Frequency",
    "time_pct": r"\Processor Information(*)\% Processor Time",
    "utility_pct": r"\Processor Information(*)\% Processor Utility",
    "perf_limit_pct": r"\Processor Information(*)\% Performance Limit",
    "perf_limit_flags": r"\Processor Information(*)\Performance Limit Flags",
}
THERMAL_COUNTERS: dict[str, str] = {
    "temperature_dk": r"\Thermal Zone Information(*)\High Precision Temperature",
    "passive_limit_pct": r"\Thermal Zone Information(*)\% Passive Limit",
    "throttle_reasons": r"\Thermal Zone Information(*)\Throttle Reasons",
}


class _FmtValue(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _FmtItem(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [("szName", wintypes.LPWSTR), ("FmtValue", _FmtValue)]


def parse_lp_instance(name: str) -> int | None:
    """Logical-processor index of a ``Processor Information`` instance name ``"<group>,<index>"`` in group 0."""
    group, sep, index = name.partition(",")
    if not sep or not group.isdigit() or not index.isdigit() or int(group) != 0:
        return None
    return int(index)


class PdhQuery:
    """One PDH query with named wildcard counters; ``read()`` returns ``{name: {instance: value}}``."""

    def __init__(self, paths: Mapping[str, str]) -> None:
        if not IS_WINDOWS:
            raise OSError("PDH is Windows-only")
        self._pdh = ctypes.WinDLL("pdh")
        self._query = wintypes.HANDLE()
        status = int(self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)))
        if status != 0:
            raise OSError(f"PdhOpenQueryW status 0x{status & 0xFFFFFFFF:08x}")
        self._counters: dict[str, wintypes.HANDLE] = {}
        self.add_errors: dict[str, str] = {}
        for name, path in paths.items():
            handle = wintypes.HANDLE()
            status = int(self._pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(handle)))
            if status == 0:
                self._counters[name] = handle
            else:
                self.add_errors[name] = f"0x{status & 0xFFFFFFFF:08x}"
        self.collect()

    def collect(self) -> None:
        self._pdh.PdhCollectQueryData(self._query)

    def read(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        flags = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        for name, handle in self._counters.items():
            size = wintypes.DWORD(0)
            count = wintypes.DWORD(0)
            status = int(
                self._pdh.PdhGetFormattedCounterArrayW(handle, flags, ctypes.byref(size), ctypes.byref(count), None)
            )
            if status & 0xFFFFFFFF != PDH_MORE_DATA or size.value == 0:
                continue
            buffer = (ctypes.c_byte * size.value)()
            status = int(
                self._pdh.PdhGetFormattedCounterArrayW(handle, flags, ctypes.byref(size), ctypes.byref(count), buffer)
            )
            if status != 0:
                continue
            items = ctypes.cast(buffer, ctypes.POINTER(_FmtItem))
            values: dict[str, float] = {}
            for i in range(count.value):
                item = items[i]
                if item.FmtValue.CStatus in PDH_VALID_STATUSES:
                    # Instances sharing a name (several processes of one executable) are summed.
                    key = str(item.szName)
                    values[key] = values.get(key, 0.0) + float(item.FmtValue.doubleValue)
            out[name] = values
        return out

    def close(self) -> None:
        self._pdh.PdhCloseQuery(self._query)

    def __enter__(self) -> PdhQuery:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def shape_sample(raw: Mapping[str, Mapping[str, float]], n_lp: int) -> dict[str, Any]:
    """Arrange raw counter values into per-LP lists (index = logical processor) and a thermal-zone list."""
    out: dict[str, Any] = {}
    for key in PROCESSOR_COUNTERS:
        values: list[float | None] = [None] * n_lp
        for instance, value in raw.get(key, {}).items():
            lp = parse_lp_instance(instance)
            if lp is not None and lp < n_lp:
                values[lp] = round(value, 3)
        out[key] = values
    out["effective_mhz"] = [
        None if f is None or p is None else round(f * p / 100.0, 1)
        for f, p in zip(out["freq_mhz"], out["perf_pct"], strict=True)
    ]
    zones: dict[str, dict[str, float]] = {}
    for key in THERMAL_COUNTERS:
        for instance, value in raw.get(key, {}).items():
            zones.setdefault(instance, {})[key] = value
    out["thermal_zones"] = [
        {
            "zone": zone,
            "temperature_c": None
            if "temperature_dk" not in values
            else round(values["temperature_dk"] / 10.0 - KELVIN_OFFSET, 2),
            "passive_limit_pct": values.get("passive_limit_pct"),
            "throttle_reasons": None if "throttle_reasons" not in values else int(values["throttle_reasons"]),
        }
        for zone, values in sorted(zones.items())
    ]
    return out


class CpuStateSampler:
    """Per-LP performance, frequency, utilization, performance limits and thermal zones since the previous sample."""

    def __init__(self, n_lp: int) -> None:
        self.n_lp = n_lp
        self.query = PdhQuery({**PROCESSOR_COUNTERS, **THERMAL_COUNTERS})

    def sample(self) -> dict[str, Any]:
        self.query.collect()
        return shape_sample(self.query.read(), self.n_lp)

    def close(self) -> None:
        self.query.close()


class ProcessCpuSampler:
    """Top processes by CPU since the previous sample from one ``\\Process(*)\\% Processor Time`` query.

    One PDH query covers every process in tens of milliseconds, where a per-process psutil sweep took seconds on this
    machine and starved the monitor. Values are percent of one logical processor, summed over processes that share an
    executable name.
    """

    EXCLUDED = frozenset({"_Total", "Idle"})

    def __init__(self) -> None:
        self.query = PdhQuery({"cpu": r"\Process(*)\% Processor Time"})

    def sample(self, top: int = 8) -> list[dict[str, Any]]:
        self.query.collect()
        values = self.query.read().get("cpu", {})
        rows = sorted(((v, n) for n, v in values.items() if n not in self.EXCLUDED and v > 0.0), reverse=True)
        return [{"name": name, "cpu_pct": round(value, 1)} for value, name in rows[:top]]

    def close(self) -> None:
        self.query.close()


def snapshot(n_lp: int, interval_s: float = 1.0) -> dict[str, Any]:
    """One sample averaged over ``interval_s`` (best effort; returns ``{"error": ...}`` when PDH is unavailable)."""
    try:
        sampler = CpuStateSampler(n_lp)
    except OSError as exc:
        return {"error": repr(exc)}
    try:
        time.sleep(interval_s)
        data = sampler.sample()
        data["interval_s"] = interval_s
        data["counter_add_errors"] = sampler.query.add_errors
        return data
    finally:
        sampler.close()


def _values(samples: Sequence[Mapping[str, Any]], key: str, lp: int) -> list[float]:
    return [float(s[key][lp]) for s in samples if key in s and lp < len(s[key]) and s[key][lp] is not None]


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize_cpu_state(samples: Sequence[Mapping[str, Any]], benchmark_lp: int) -> dict[str, Any]:
    """Window summary: benchmark-LP effective frequency, performance limits and thermal-zone throttling indicators."""
    usable = [s for s in samples if "error" not in s and "perf_pct" in s]
    if not usable:
        return {"n_samples": 0}
    eff = _values(usable, "effective_mhz", benchmark_lp)
    perf = _values(usable, "perf_pct", benchmark_lp)
    n_lp = len(usable[0]["perf_pct"])
    limits = [float(v) for s in usable for v in s.get("perf_limit_pct", []) if v is not None]
    limited_lps = sorted(
        {lp for s in usable for lp, v in enumerate(s.get("perf_limit_pct", [])) if v is not None and v < 100.0}
    )
    flag_samples = sum(1 for s in usable if any(v not in (None, 0.0) for v in s.get("perf_limit_flags", [])))
    zones = [z for s in usable for z in s.get("thermal_zones", [])]
    temps = [float(z["temperature_c"]) for z in zones if z.get("temperature_c") is not None]
    passive = [float(z["passive_limit_pct"]) for z in zones if z.get("passive_limit_pct") is not None]
    throttle_samples = sum(1 for s in usable if any(z.get("throttle_reasons") for z in s.get("thermal_zones", [])))
    per_lp_eff = []
    for lp in range(n_lp):
        values = _values(usable, "effective_mhz", lp)
        per_lp_eff.append(round(sum(values) / len(values), 1) if values else None)
    return {
        "n_samples": len(usable),
        "benchmark_lp_effective_mhz": None
        if not eff
        else {"mean": sum(eff) / len(eff), "min": min(eff), "p05": _quantile(eff, 0.05), "max": max(eff)},
        "benchmark_lp_perf_pct_mean": None if not perf else sum(perf) / len(perf),
        "per_lp_effective_mhz_mean": per_lp_eff,
        "perf_limit_pct_min_all_lps": min(limits) if limits else None,
        "lps_with_perf_limit_below_100": limited_lps,
        "samples_with_perf_limit_flags": flag_samples,
        "thermal_zone_temperature_c_max": max(temps) if temps else None,
        "thermal_zone_passive_limit_pct_min": min(passive) if passive else None,
        "samples_with_thermal_throttle_reasons": throttle_samples,
    }
