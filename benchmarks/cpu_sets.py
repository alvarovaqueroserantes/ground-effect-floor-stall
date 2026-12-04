"""CPU-set map and benchmark-relevant machine state (G1 "CPU-set map recorded"; lane ``latency``, M1).

Queries, read-only:

- Windows CPU sets via ``GetSystemCpuSetInformation`` (efficiency class, logical processor, core and last-level-cache
  indices, parked/allocated flags) and a Zen 5 / Zen 5c classification of the logical processors;
- system timer resolution (``NtQueryTimerResolution``, ``timeGetDevCaps``) and the ``perf_counter`` clock;
- the active power plan (``powercfg /getactivescheme``) and the Windows power-mode overlay;
- the HAGS registry value ``HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\HwSchMode`` and, as a
  cross-check, the effective per-adapter scheduler state reported by ``D3DKMTQueryAdapterInfo`` (WDDM 2.7 caps);
- AC line / battery state (``GetSystemPowerStatus``), NVML GPU state and a background-load snapshot;
- per-LP effective frequency, performance limits and ACPI thermal-zone throttling state (PDH, ``benchmarks.pdh``);
- an inventory of heavy processes (Ollama/llama, WSL VM, Docker, Python, uv) and of GPU processes, recorded before any
  timing (nothing is stopped);
- a source manifest (SHA-256 of the lane sources, package versions, git state) written at run start and re-checked at
  the end.

Labels "Zen 5" (higher efficiency class) and "Zen 5c" follow ``docs/architecture.md`` ("Core pinning (machine
verified)"); the knowledge base has no fact id for the core composition of the Ryzen AI 9 365, so the report also stores
the raw API records and, with ``--speed-probe``, a measured per-LP speed comparison with the load and frequency state of
each LP during its probe. The command holds ``ADTFS_DATA_ROOT/.gpu.lock`` for its whole run so that GPU jobs that honor
the lock stay out of the probe.

Usage: ``uv run python -m benchmarks.cpu_sets --speed-probe``
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "validation" / "reports" / "spike_cpu_sets.json"
IS_WINDOWS = sys.platform == "win32"

CPU_SET_INFORMATION_TYPE = 0
ERROR_INSUFFICIENT_BUFFER = 122
HAGS_KEY = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
HAGS_VALUE = "HwSchMode"
KMTQAITYPE_ADAPTERREGISTRYINFO = 8
KMTQAITYPE_WDDM_2_7_CAPS = 70
MAX_PATH = 260

# Well-known Windows power scheme GUIDs (powercfg documentation); the localized name printed by powercfg is kept too.
POWER_SCHEMES: dict[str, str] = {
    "381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
    "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
    "a1841308-3541-4fab-bc81-f71556f20b4a": "Power saver",
    "e9a42b02-d5df-448d-aa00-03f14749eb61": "Ultimate Performance",
}
# Power-mode overlay GUIDs published in Microsoft's power-slider customization guide (informational label only).
POWER_OVERLAYS: dict[str, str] = {
    "00000000-0000-0000-0000-000000000000": "no overlay (default slider position)",
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "better battery / best power efficiency",
    "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "better performance",
    "ded574b5-45a0-4f42-8737-46345c09c238": "best performance",
}
GUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


# ------------------------------------------------------------------------------------------------------------ CPU sets


@dataclass(frozen=True)
class CpuSetRecord:
    """One ``SYSTEM_CPU_SET_INFORMATION`` record of type ``CpuSetInformation``."""

    id: int
    group: int
    logical_processor_index: int
    core_index: int
    last_level_cache_index: int
    numa_node_index: int
    efficiency_class: int
    parked: bool
    allocated: bool
    allocated_to_target_process: bool
    realtime: bool
    scheduling_class: int
    allocation_tag: int


_RECORD_HEADER = struct.Struct("<II")
_CPU_SET_BODY = struct.Struct("<IHBBBBBBIQ")


def parse_cpu_set_buffer(data: bytes) -> list[CpuSetRecord]:
    """Parse the buffer filled by ``GetSystemCpuSetInformation``.

    Layout (winnt.h): ``DWORD Size; CPU_SET_INFORMATION_TYPE Type;`` then for ``CpuSetInformation``: ``DWORD Id;
    WORD Group; BYTE LogicalProcessorIndex, CoreIndex, LastLevelCacheIndex, NumaNodeIndex, EfficiencyClass, AllFlags;
    DWORD Reserved`` (low byte ``SchedulingClass``) ``; DWORD64 AllocationTag``. Records are walked by their ``Size``.
    """
    records: list[CpuSetRecord] = []
    offset = 0
    while offset + _RECORD_HEADER.size <= len(data):
        size, info_type = _RECORD_HEADER.unpack_from(data, offset)
        if size < _RECORD_HEADER.size:
            raise ValueError(f"corrupt CPU set record size {size} at offset {offset}")
        if offset + size > len(data):
            raise ValueError(f"truncated CPU set record at offset {offset}")
        if info_type == CPU_SET_INFORMATION_TYPE:
            if size < _RECORD_HEADER.size + _CPU_SET_BODY.size:
                raise ValueError(f"CPU set record too short ({size} bytes)")
            (cpu_set_id, group, lp, core, llc, numa, efficiency, flags, reserved, tag) = _CPU_SET_BODY.unpack_from(
                data, offset + _RECORD_HEADER.size
            )
            records.append(
                CpuSetRecord(
                    id=cpu_set_id,
                    group=group,
                    logical_processor_index=lp,
                    core_index=core,
                    last_level_cache_index=llc,
                    numa_node_index=numa,
                    efficiency_class=efficiency,
                    parked=bool(flags & 0x1),
                    allocated=bool(flags & 0x2),
                    allocated_to_target_process=bool(flags & 0x4),
                    realtime=bool(flags & 0x8),
                    scheduling_class=reserved & 0xFF,
                    allocation_tag=tag,
                )
            )
        offset += size
    return records


def query_cpu_sets() -> list[CpuSetRecord]:
    """Call ``GetSystemCpuSetInformation`` (two-pass buffer sizing) and parse the result."""
    if not IS_WINDOWS:
        raise OSError("GetSystemCpuSetInformation is Windows-only")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = k32.GetSystemCpuSetInformation
    fn.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
    fn.restype = wintypes.BOOL
    needed = wintypes.ULONG(0)
    if not fn(None, 0, ctypes.byref(needed), None, 0):
        error = ctypes.get_last_error()
        if error != ERROR_INSUFFICIENT_BUFFER:
            raise ctypes.WinError(error)
    buffer = (ctypes.c_ubyte * needed.value)()
    if not fn(buffer, needed, ctypes.byref(needed), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return parse_cpu_set_buffer(bytes(buffer)[: needed.value])


def classify_logical_processors(records: Sequence[CpuSetRecord], benchmark_lp: int = 2) -> dict[str, Any]:
    """Group logical processors by efficiency class, core and last-level cache.

    Windows defines a higher ``EfficiencyClass`` as a less power-efficient, higher-performance processor. With exactly
    two classes present, the higher one is labelled ``zen5`` and the lower one ``zen5c`` (``docs/architecture.md``).
    """
    if not records:
        raise ValueError("no CPU set records")
    classes = sorted({r.efficiency_class for r in records})
    top = classes[-1]
    labels: dict[int, str]
    if len(classes) == 2:
        labels = {classes[1]: "zen5", classes[0]: "zen5c"}
    elif len(classes) == 1:
        labels = {classes[0]: "homogeneous"}
    else:
        labels = {c: f"class{c}" for c in classes}
    by_class: dict[str, list[int]] = {}
    cores: dict[int, list[int]] = {}
    llc: dict[int, list[int]] = {}
    for record in sorted(records, key=lambda r: (r.group, r.logical_processor_index)):
        by_class.setdefault(labels[record.efficiency_class], []).append(record.logical_processor_index)
        cores.setdefault(record.core_index, []).append(record.logical_processor_index)
        llc.setdefault(record.last_level_cache_index, []).append(record.logical_processor_index)
    lp_to_record = {r.logical_processor_index: r for r in records}
    bench = lp_to_record.get(benchmark_lp)
    siblings = [] if bench is None else [lp for lp in cores[bench.core_index] if lp != benchmark_lp]
    llc_by_label = {
        label: sorted({lp_to_record[lp].last_level_cache_index for lp in lps}) for label, lps in by_class.items()
    }
    separate_llc = len(by_class) == 2 and not set(llc_by_label.get("zen5", [])) & set(llc_by_label.get("zen5c", []))
    return {
        "efficiency_classes_present": classes,
        "labels": {str(k): v for k, v in labels.items()},
        "logical_processors_by_label": by_class,
        "physical_cores": {str(k): v for k, v in sorted(cores.items())},
        "physical_core_count_by_label": {
            label: len({lp_to_record[lp].core_index for lp in lps}) for label, lps in by_class.items()
        },
        "last_level_cache_groups": {str(k): v for k, v in sorted(llc.items())},
        "last_level_cache_index_by_label": llc_by_label,
        "zen5_and_zen5c_on_separate_llc": separate_llc,
        "benchmark_lp": benchmark_lp,
        "benchmark_lp_found": bench is not None,
        "benchmark_lp_label": None if bench is None else labels[bench.efficiency_class],
        "benchmark_lp_is_zen5": bench is not None and bench.efficiency_class == top and len(classes) == 2,
        "benchmark_lp_core_index": None if bench is None else bench.core_index,
        "benchmark_lp_smt_siblings": siblings,
        "benchmark_lp_parked": None if bench is None else bench.parked,
        "benchmark_lp_allocated": None if bench is None else bench.allocated,
    }


# --------------------------------------------------------------------------------------------------- timer and power


def timer_resolution() -> dict[str, Any]:
    """System timer resolution (100 ns units from ``NtQueryTimerResolution``) and the perf_counter clock."""
    result: dict[str, Any] = {}
    info = time.get_clock_info("perf_counter")
    result["perf_counter"] = {
        "implementation": info.implementation,
        "resolution_s": info.resolution,
        "monotonic": info.monotonic,
    }
    if not IS_WINDOWS:
        return result
    ntdll = ctypes.WinDLL("ntdll")
    a, b, c = wintypes.ULONG(0), wintypes.ULONG(0), wintypes.ULONG(0)
    ntdll.NtQueryTimerResolution.argtypes = [ctypes.POINTER(wintypes.ULONG)] * 3
    ntdll.NtQueryTimerResolution.restype = ctypes.c_long
    status = int(ntdll.NtQueryTimerResolution(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)))
    if status == 0:
        coarsest, finest = max(a.value, b.value), min(a.value, b.value)
        result["nt_timer_resolution"] = {
            "coarsest_100ns": coarsest,
            "finest_100ns": finest,
            "current_100ns": c.value,
            "coarsest_ms": coarsest / 1e4,
            "finest_ms": finest / 1e4,
            "current_ms": c.value / 1e4,
            "note": "current is the system-wide timer resolution at query time; since Windows 10 2004 per-process "
            "timeBeginPeriod requests only affect the requesting process (realtime-20)",
        }
    else:
        result["nt_timer_resolution"] = {"error": f"NTSTATUS 0x{status & 0xFFFFFFFF:08x}"}

    class _TimeCaps(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [("wPeriodMin", wintypes.UINT), ("wPeriodMax", wintypes.UINT)]

    caps = _TimeCaps()
    winmm = ctypes.WinDLL("winmm")
    if winmm.timeGetDevCaps(ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
        result["timeGetDevCaps_ms"] = {"period_min": caps.wPeriodMin, "period_max": caps.wPeriodMax}
    k32 = ctypes.WinDLL("kernel32")
    frequency = ctypes.c_int64(0)
    if k32.QueryPerformanceFrequency(ctypes.byref(frequency)):
        result["query_performance_frequency_hz"] = frequency.value
    return result


def power_status() -> dict[str, Any]:
    """AC line and battery state from ``GetSystemPowerStatus``."""
    if not IS_WINDOWS:
        return {"error": "Windows-only"}

    class _SystemPowerStatus(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("ACLineStatus", wintypes.BYTE),
            ("BatteryFlag", wintypes.BYTE),
            ("BatteryLifePercent", wintypes.BYTE),
            ("SystemStatusFlag", wintypes.BYTE),
            ("BatteryLifeTime", wintypes.DWORD),
            ("BatteryFullLifeTime", wintypes.DWORD),
        ]

    status = _SystemPowerStatus()
    if not ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(status)):
        return {"error": "GetSystemPowerStatus failed"}
    ac = {0: "offline", 1: "online"}.get(status.ACLineStatus, "unknown")
    return {
        "ac_line_status": ac,
        "on_ac_power": ac == "online",
        "battery_flag": status.BatteryFlag,
        "battery_life_percent": None if status.BatteryLifePercent == 255 else status.BatteryLifePercent,
        "battery_saver_on": bool(status.SystemStatusFlag & 0x1),
    }


def parse_powercfg_active_scheme(text: str) -> dict[str, Any]:
    """Extract the GUID and the (possibly localized) name from ``powercfg /getactivescheme`` output."""
    match = GUID_RE.search(text)
    if match is None:
        return {"guid": None, "name_localized": None, "name": None, "raw": text.strip()}
    guid = match.group(0).lower()
    name_match = re.search(r"\(([^)]*)\)", text[match.end() :])
    return {
        "guid": guid,
        "name_localized": name_match.group(1).strip() if name_match else None,
        "name": POWER_SCHEMES.get(guid, "custom or unknown scheme"),
    }


def active_power_scheme() -> dict[str, Any]:
    """Active power plan via ``powercfg /getactivescheme`` (read-only) plus the power-mode overlay."""
    if not IS_WINDOWS:
        return {"error": "Windows-only"}
    try:
        proc = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": repr(exc)}
    result = parse_powercfg_active_scheme(proc.stdout)
    result["command"] = "powercfg /getactivescheme"
    result["returncode"] = proc.returncode
    result["overlay"] = power_overlay()
    return result


def _guid_to_str(raw: bytes) -> str:
    data1, data2, data3 = struct.unpack_from("<IHH", raw, 0)
    tail = raw[8:16]
    return f"{data1:08x}-{data2:04x}-{data3:04x}-{tail[:2].hex()}-{tail[2:].hex()}"


def power_overlay() -> dict[str, Any]:
    """Effective and actual Windows power-mode overlay (``PowerGetEffectiveOverlayScheme``), best effort."""
    result: dict[str, Any] = {}
    try:
        powrprof = ctypes.WinDLL("powrprof")
    except OSError as exc:
        return {"error": repr(exc)}
    for key, fn_name in (("effective", "PowerGetEffectiveOverlayScheme"), ("actual", "PowerGetActualOverlayScheme")):
        fn = getattr(powrprof, fn_name, None)
        if fn is None:
            result[key] = {"error": f"{fn_name} not exported"}
            continue
        buffer = (ctypes.c_ubyte * 16)()
        code = int(fn(ctypes.byref(buffer)))
        if code != 0:
            result[key] = {"error": f"{fn_name} returned {code}"}
            continue
        guid = _guid_to_str(bytes(buffer))
        result[key] = {"guid": guid, "label": POWER_OVERLAYS.get(guid, "unmapped")}
    return result


def interpret_hwschmode(value: int | None) -> str:
    """Meaning of the ``HwSchMode`` registry value."""
    if value is None:
        return "absent: no explicit user choice, the OS/driver default applies"
    return {
        1: "1: hardware-accelerated GPU scheduling requested off",
        2: "2: hardware-accelerated GPU scheduling requested on",
    }.get(value, f"{value}: unrecognised value")


def hags_registry() -> dict[str, Any]:
    """Read ``HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\HwSchMode`` (read-only)."""
    result: dict[str, Any] = {"key": "HKLM\\" + HAGS_KEY, "value_name": HAGS_VALUE}
    if not IS_WINDOWS:
        result["error"] = "Windows-only"
        return result
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, HAGS_KEY, 0, winreg.KEY_READ) as key:
            value, value_type = winreg.QueryValueEx(key, HAGS_VALUE)
    except FileNotFoundError:
        result.update({"present": False, "value": None, "interpretation": interpret_hwschmode(None)})
        return result
    except OSError as exc:
        result["error"] = repr(exc)
        return result
    numeric = int(value) if isinstance(value, int) else None
    result.update(
        {"present": True, "value": numeric, "registry_type": value_type, "interpretation": interpret_hwschmode(numeric)}
    )
    return result


def decode_wddm27_caps(value: int) -> dict[str, Any]:
    """Bit fields of ``D3DKMT_WDDM_2_7_CAPS``."""
    return {
        "raw": value,
        "hw_sch_supported": bool(value & 0x1),
        "hw_sch_enabled": bool(value & 0x2),
        "hw_sch_enabled_by_default": bool(value & 0x4),
        "independent_vidpn_vsync_control": bool(value & 0x8),
        "reserved_bits_zero": value >> 4 == 0,
    }


def hags_adapters() -> list[dict[str, Any]]:
    """Effective hardware-scheduling state per WDDM adapter (``D3DKMTQueryAdapterInfo``), best effort."""
    if not IS_WINDOWS:
        return []

    class _Luid(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class _AdapterInfo(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("hAdapter", wintypes.UINT),
            ("AdapterLuid", _Luid),
            ("NumOfSources", wintypes.ULONG),
            ("bPrecisePresentRegionsPreferred", wintypes.BOOL),
        ]

    class _EnumAdapters2(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("NumAdapters", wintypes.ULONG),
            ("pAdapters", ctypes.POINTER(_AdapterInfo)),
        ]

    class _QueryAdapterInfo(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("hAdapter", wintypes.UINT),
            ("Type", ctypes.c_int),
            ("pPrivateDriverData", ctypes.c_void_p),
            ("PrivateDriverDataSize", wintypes.UINT),
        ]

    class _AdapterRegistryInfo(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("AdapterString", ctypes.c_wchar * MAX_PATH),
            ("BiosString", ctypes.c_wchar * MAX_PATH),
            ("DacType", ctypes.c_wchar * MAX_PATH),
            ("ChipType", ctypes.c_wchar * MAX_PATH),
        ]

    gdi32 = ctypes.WinDLL("gdi32")
    enum = _EnumAdapters2(0, None)
    status = int(gdi32.D3DKMTEnumAdapters2(ctypes.byref(enum)))
    if status != 0:
        return [{"error": f"D3DKMTEnumAdapters2 NTSTATUS 0x{status & 0xFFFFFFFF:08x}"}]
    adapters = (_AdapterInfo * enum.NumAdapters)()
    enum.pAdapters = adapters
    status = int(gdi32.D3DKMTEnumAdapters2(ctypes.byref(enum)))
    if status != 0:
        return [{"error": f"D3DKMTEnumAdapters2 NTSTATUS 0x{status & 0xFFFFFFFF:08x}"}]
    results: list[dict[str, Any]] = []
    for index in range(enum.NumAdapters):
        adapter = adapters[index]
        entry: dict[str, Any] = {
            "index": index,
            "luid": f"{adapter.AdapterLuid.HighPart:08x}-{adapter.AdapterLuid.LowPart:08x}",
            "num_sources": int(adapter.NumOfSources),
        }
        registry_info = _AdapterRegistryInfo()
        query = _QueryAdapterInfo(
            adapter.hAdapter,
            KMTQAITYPE_ADAPTERREGISTRYINFO,
            ctypes.cast(ctypes.byref(registry_info), ctypes.c_void_p),
            ctypes.sizeof(registry_info),
        )
        if int(gdi32.D3DKMTQueryAdapterInfo(ctypes.byref(query))) == 0:
            entry["adapter_string"] = registry_info.AdapterString
            entry["chip_type"] = registry_info.ChipType
        caps = wintypes.UINT(0)
        query = _QueryAdapterInfo(
            adapter.hAdapter, KMTQAITYPE_WDDM_2_7_CAPS, ctypes.cast(ctypes.byref(caps), ctypes.c_void_p), 4
        )
        status = int(gdi32.D3DKMTQueryAdapterInfo(ctypes.byref(query)))
        if status == 0:
            entry["wddm_2_7_caps"] = decode_wddm27_caps(int(caps.value))
        else:
            entry["wddm_2_7_caps"] = {"error": f"NTSTATUS 0x{status & 0xFFFFFFFF:08x}"}
        close = wintypes.UINT(adapter.hAdapter)
        gdi32.D3DKMTCloseAdapter(ctypes.byref(close))
        results.append(entry)
    return results


# ----------------------------------------------------------------------------------------------------- GPU and load


def gpu_snapshot() -> dict[str, Any]:
    """NVML device state (temperature, power, utilization, clock-event reasons, display) for GPU 0, best effort."""
    try:
        import pynvml
    except ImportError as exc:
        return {"error": repr(exc)}
    try:
        pynvml.nvmlInit()
    except Exception as exc:  # NVML missing or driver not loaded
        return {"error": repr(exc)}
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        out: dict[str, Any] = {}
        getters: dict[str, Any] = {
            "name": lambda: pynvml.nvmlDeviceGetName(handle),
            "driver_version": pynvml.nvmlSystemGetDriverVersion,
            "temperature_c": lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
            "power_w": lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
            "enforced_power_limit_w": lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0,
            "utilization_gpu_pct": lambda: pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
            "memory_used_mib": lambda: pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
            "memory_total_mib": lambda: pynvml.nvmlDeviceGetMemoryInfo(handle).total / 2**20,
            "clock_event_reasons_mask": lambda: int(pynvml.nvmlDeviceGetCurrentClocksEventReasons(handle)),
            "display_active": lambda: bool(pynvml.nvmlDeviceGetDisplayActive(handle)),
            "display_mode": lambda: bool(pynvml.nvmlDeviceGetDisplayMode(handle)),
            "driver_model_current": lambda: pynvml.nvmlDeviceGetDriverModel(handle)[0],
        }
        for key, getter in getters.items():
            try:
                value = getter()
                out[key] = value.decode() if isinstance(value, bytes) else value
            except Exception as exc:  # unsupported fields raise NVMLError subclasses
                out[key] = f"unavailable: {type(exc).__name__}"
        mask = out.get("clock_event_reasons_mask")
        if isinstance(mask, int):
            out["clock_event_reasons"] = decode_clock_event_reasons(mask)
        return out
    finally:
        pynvml.nvmlShutdown()


CLOCK_EVENT_REASON_BITS: dict[int, str] = {
    0x1: "GpuIdle",
    0x2: "ApplicationsClocksSetting",
    0x4: "SwPowerCap",
    0x8: "HwSlowdown",
    0x10: "SyncBoost",
    0x20: "SwThermalSlowdown",
    0x40: "HwThermalSlowdown",
    0x80: "HwPowerBrakeSlowdown",
    0x100: "DisplayClockSetting",
}


def decode_clock_event_reasons(mask: int) -> list[str]:
    """Names of the NVML clock-event (throttle) reason bits set in ``mask`` (``realtime-24``)."""
    names = [name for bit, name in CLOCK_EVENT_REASON_BITS.items() if mask & bit]
    unknown = mask & ~sum(CLOCK_EVENT_REASON_BITS)
    if unknown:
        names.append(f"unknown_bits_0x{unknown:x}")
    return names


def background_load(seconds: float = 3.0, top: int = 8) -> dict[str, Any]:
    """Per-LP utilization and the top processes by CPU over ``seconds`` (process names only, no command lines)."""
    processes = list(psutil.process_iter(["name"]))
    for proc in processes:
        try:
            proc.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    psutil.cpu_percent(None, percpu=True)
    time.sleep(seconds)
    per_lp = psutil.cpu_percent(None, percpu=True)
    rows: list[tuple[float, str]] = []
    for proc in processes:
        try:
            value = proc.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        name = str(proc.info.get("name") or "?")
        if proc.pid != 0 and value > 0.0:
            rows.append((value, name))
    rows.sort(reverse=True)
    return {
        "window_s": seconds,
        "per_lp_utilization_pct": per_lp,
        "mean_utilization_pct": sum(per_lp) / len(per_lp),
        "top_processes_cpu_pct_of_one_lp": [{"name": name, "cpu_pct": round(value, 1)} for value, name in rows[:top]],
    }


# ------------------------------------------------------------------------------------------------------------ report


MANIFEST_EXTRA_FILES = ("pyproject.toml", "uv.lock")
MANIFEST_PACKAGES = ("numba", "llvmlite", "numpy", "psutil", "nvidia-ml-py", "torch")


def lane_source_manifest(root: Path | None = None) -> list[dict[str, Any]]:
    """SHA-256, size and modification time of every lane Python file (the lane is not committed during M1)."""
    base = root if root is not None else REPO_ROOT / "benchmarks"
    rows: list[dict[str, Any]] = []
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rows.append(_file_row(path))
    return rows


def _file_row(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
    }


def git_head() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def parse_git_porcelain(text: str) -> dict[str, str]:
    """``git status --porcelain`` lines into {path: two-letter status} (``??`` untracked, `` M`` modified, ...)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if len(line) > 3:
            out[line[3:].strip().strip('"')] = line[:2]
    return out


def git_status_of(paths: Sequence[str]) -> dict[str, Any]:
    """Read-only ``git status --porcelain --untracked-files=all`` restricted to ``paths``."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *paths],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": repr(exc)}
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-500:]}
    return {"entries": parse_git_porcelain(proc.stdout)}


def package_versions(names: Sequence[str] = MANIFEST_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def uv_version() -> str | None:
    exe = shutil.which("uv")
    if exe is None:
        return None
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None


def source_manifest(generator: str) -> dict[str, Any]:
    """Source manifest of a report: SHA-256 of every lane source and lock file, package and tool versions, git state."""
    files = lane_source_manifest()
    files += [_file_row(REPO_ROOT / name) for name in MANIFEST_EXTRA_FILES if (REPO_ROOT / name).exists()]
    status = git_status_of(["benchmarks", *MANIFEST_EXTRA_FILES])
    entries = status.get("entries", {})
    combined = hashlib.sha256("\n".join(f"{row['path']} {row['sha256']}" for row in files).encode()).hexdigest()
    return {
        "generator": generator,
        "captured_utc": datetime.now(UTC).isoformat(),
        "git_head": git_head(),
        "git_dirty": bool(entries) if "entries" in status else True,
        "git_status_entries": entries if "entries" in status else status,
        "files": files,
        "files_combined_sha256": combined,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "uv": uv_version(),
        "packages": package_versions(),
    }


def compare_manifests(start: dict[str, Any], end: dict[str, Any]) -> dict[str, Any]:
    """Files whose SHA-256 changed, appeared or disappeared between two manifests."""
    before = {row["path"]: row["sha256"] for row in start.get("files", [])}
    after = {row["path"]: row["sha256"] for row in end.get("files", [])}
    changed = sorted(p for p in before.keys() & after.keys() if before[p] != after[p])
    return {
        "checked_utc": end.get("captured_utc"),
        "unchanged": not changed and before.keys() == after.keys(),
        "changed": changed,
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "files_combined_sha256_end": end.get("files_combined_sha256"),
    }


def wait_for_quiet(
    *, max_wait_s: float, threshold_pct: float = 10.0, window_s: float = 10.0, poll_s: float = 20.0
) -> dict[str, Any]:
    """Wait (bounded) until the mean utilization of all LPs over ``window_s`` is at most ``threshold_pct``.

    Nothing is stopped: the run starts when the machine is quiet or when ``max_wait_s`` expires, and the log is kept.
    """
    started = time.monotonic()
    log: list[dict[str, Any]] = []
    quiet = False
    while True:
        psutil.cpu_percent(None, percpu=True)
        time.sleep(window_s)
        per_lp = psutil.cpu_percent(None, percpu=True)
        mean = sum(per_lp) / len(per_lp)
        log.append({"utc": datetime.now(UTC).isoformat(), "mean_utilization_pct": round(mean, 1)})
        if mean <= threshold_pct:
            quiet = True
            break
        if time.monotonic() - started + poll_s + window_s > max_wait_s:
            break
        time.sleep(poll_s)
    return {
        "max_wait_s": max_wait_s,
        "threshold_mean_utilization_pct": threshold_pct,
        "window_s": window_s,
        "waited_s": time.monotonic() - started,
        "quiet_reached": quiet,
        "polls": log,
        "note": "bounded wait before timing; no process is stopped",
    }


HEAVY_PROCESS_PATTERNS = ("ollama", "llama", "vmmem", "wsl", "docker", "python", "uv")


def heavy_process_inventory(seconds: float = 3.0, top: int = 12) -> dict[str, Any]:
    """Heavy processes by name pattern and the top processes by CPU over ``seconds`` (names and pids only)."""
    processes = list(psutil.process_iter(["name"]))
    for proc in processes:
        try:
            proc.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    time.sleep(seconds)
    matched: list[dict[str, Any]] = []
    rows: list[tuple[float, str, int]] = []
    for proc in processes:
        name = str(proc.info.get("name") or "?")
        try:
            cpu: float | None = proc.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            cpu = None
        if cpu is not None and proc.pid != 0 and cpu > 0.0:
            rows.append((cpu, name, proc.pid))
        lowered = name.lower()
        if any(lowered.startswith(p) or p in lowered for p in HEAVY_PROCESS_PATTERNS):
            try:
                rss: float | None = proc.memory_info().rss / 2**20
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                rss = None
            matched.append(
                {
                    "name": name,
                    "pid": proc.pid,
                    "cpu_pct_of_one_lp": None if cpu is None else round(cpu, 1),
                    "rss_mib": None if rss is None else round(rss, 1),
                }
            )
    rows.sort(reverse=True)
    return {
        "window_s": seconds,
        "patterns": list(HEAVY_PROCESS_PATTERNS),
        "matched_processes": sorted(matched, key=lambda r: (r["name"].lower(), r["pid"])),
        "top_processes_cpu_pct_of_one_lp": [
            {"name": name, "pid": pid, "cpu_pct": round(value, 1)} for value, name, pid in rows[:top]
        ],
        "note": "recorded before timing; no process was stopped",
    }


def gpu_process_inventory(seconds: float = 2.0) -> dict[str, Any]:
    """NVML compute and graphics processes plus per-process utilization over ``seconds`` (best effort)."""
    try:
        import pynvml
    except ImportError as exc:
        return {"error": repr(exc)}
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return {"error": repr(exc)}
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        def _name(pid: int) -> str:
            try:
                return psutil.Process(pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return "?"

        out: dict[str, Any] = {}
        for key, fn in (
            ("compute_processes", pynvml.nvmlDeviceGetComputeRunningProcesses),
            ("graphics_processes", pynvml.nvmlDeviceGetGraphicsRunningProcesses),
        ):
            try:
                out[key] = [
                    {
                        "pid": int(p.pid),
                        "name": _name(int(p.pid)),
                        "used_gpu_memory_mib": None if p.usedGpuMemory is None else p.usedGpuMemory / 2**20,
                    }
                    for p in fn(handle)
                ]
            except Exception as exc:
                out[key] = {"error": type(exc).__name__}
        timestamp = int(time.time() * 1e6)
        time.sleep(seconds)
        try:
            util: dict[str, dict[str, Any]] = {}
            for item in pynvml.nvmlDeviceGetProcessUtilization(handle, timestamp):
                entry = util.setdefault(str(item.pid), {"name": _name(int(item.pid)), "sm_util_pct_max": 0.0})
                entry["sm_util_pct_max"] = max(entry["sm_util_pct_max"], float(item.smUtil))
            out["process_utilization_window"] = util
        except Exception as exc:
            out["process_utilization_window"] = {} if type(exc).__name__ == "NVMLError_NotFound" else repr(exc)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        out["memory_used_mib"] = memory.used / 2**20
        out["memory_free_mib"] = memory.free / 2**20
        out["memory_total_mib"] = memory.total / 2**20
        out["utilization_gpu_pct"] = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        out["window_s"] = seconds
        return out
    finally:
        pynvml.nvmlShutdown()


def host_info() -> dict[str, Any]:
    brand = platform.processor()
    if IS_WINDOWS:
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                brand = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return {
        "platform": platform.platform(),
        "windows_version": platform.version(),
        "processor": brand,
        "logical_processors": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "memory_total_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
    }


def processor_power_snapshot() -> dict[str, Any]:
    """Per-LP MaxMhz / CurrentMhz / MhzLimit from the power manager (nominal values; see the note in the result)."""
    try:
        from benchmarks.winproc import processor_power_information

        rows = processor_power_information()
    except OSError as exc:
        return {"error": repr(exc)}
    distinct = sorted({(row.max_mhz, row.current_mhz, row.mhz_limit) for row in rows})
    return {
        "api": "CallNtPowerInformation(ProcessorInformation)",
        "per_lp": [asdict(row) for row in rows],
        "distinct_max_current_limit_mhz": [list(item) for item in distinct],
        "note": "static power-manager values; when max, current and limit are the same nominal number on every LP, "
        "this API cannot show capping, boost or core type. Effective frequency and performance limits come from the "
        "PDH counters in cpu_state_pdh.",
    }


def snapshot_machine_state(
    *, benchmark_lp: int = 2, load_seconds: float = 3.0, inventory: bool = True
) -> dict[str, Any]:
    """Everything the benchmark protocol requires to be recorded, in one dictionary."""
    from benchmarks import pdh

    records = query_cpu_sets()
    extra: dict[str, Any] = {}
    if inventory:
        extra["heavy_processes"] = heavy_process_inventory(load_seconds)
        extra["gpu_processes"] = gpu_process_inventory()
    return {
        **extra,
        "captured_utc": datetime.now(UTC).isoformat(),
        "host": host_info(),
        "cpu_sets": {
            "api": "GetSystemCpuSetInformation (kernel32)",
            "records": [asdict(r) for r in records],
        },
        "classification": classify_logical_processors(records, benchmark_lp),
        "timer": timer_resolution(),
        "power_plan": active_power_scheme(),
        "power_status": power_status(),
        "hags": {"registry": hags_registry(), "adapters_d3dkmt": hags_adapters()},
        "gpu": gpu_snapshot(),
        "processor_power": processor_power_snapshot(),
        "cpu_state_pdh": pdh.snapshot(psutil.cpu_count(logical=True) or 1, 1.0),
        "background_load": background_load(load_seconds),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument("--benchmark-lp", type=int, default=2)
    parser.add_argument("--load-seconds", type=float, default=3.0)
    parser.add_argument("--speed-probe", action="store_true", help="time a fixed numba workload pinned to every LP")
    parser.add_argument("--no-gpu-lock", action="store_true", help="do not hold ADTFS_DATA_ROOT/.gpu.lock (tests)")
    parser.add_argument("--wait-quiet-s", type=float, default=0.0, help="bounded wait for a quiet machine (seconds)")
    args = parser.parse_args(argv)
    from benchmarks import pdh

    started = datetime.now(UTC)
    manifest = source_manifest("uv run python -m benchmarks.cpu_sets" + (" --speed-probe" if args.speed_probe else ""))
    n_lp = psutil.cpu_count(logical=True) or 1
    lock: Any = None
    released = False
    if not args.no_gpu_lock:
        from benchmarks.spikes.gpu_guard import GpuLock, default_lock_path

        lock = GpuLock(default_lock_path(), owner="latency-lane", purpose="M1 CPU-set map and LP speed probe")
        lock.acquire()
    try:
        quiet_wait = wait_for_quiet(max_wait_s=args.wait_quiet_s) if args.wait_quiet_s > 0 else None
        state = snapshot_machine_state(benchmark_lp=args.benchmark_lp, load_seconds=args.load_seconds)
        report: dict[str, Any] = {
            "report": "spike_cpu_sets",
            "schema_version": 2,
            "milestone": "M1",
            "lane": "latency",
            "status": "complete",
            "evidence": "read-only Windows API queries on this machine; no data downloaded",
            "started_utc": started.isoformat(),
            "source_manifest": manifest,
            "gpu_lock": None if lock is None else lock.describe(),
            "quiet_wait": quiet_wait,
            "gate_context": {
                "G1": "CPU-set map recorded (docs/validation_gates.md)",
                "protocol": "docs/architecture.md 'Core pinning (machine verified)' and 'Benchmark protocol'; "
                "CLAUDE.md 'GPU and benchmarks'",
            },
            **state,
        }
        if args.speed_probe:
            from benchmarks.lp_speed_probe import run_speed_probe

            report["speed_probe"] = run_speed_probe(report["classification"])
        report["machine_state_after"] = {
            "captured_utc": datetime.now(UTC).isoformat(),
            "cpu_state_pdh": pdh.snapshot(n_lp, 1.0),
            "gpu": gpu_snapshot(),
        }
    finally:
        if lock is not None:
            released = lock.release()
    if lock is not None:
        report["gpu_lock"]["released"] = released
    report["source_manifest_check_at_end"] = compare_manifests(manifest, source_manifest("end-of-run check"))
    report["finished_utc"] = datetime.now(UTC).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    classification = report["classification"]
    print(f"wrote {args.out}")
    print(f"labels by LP: {classification['logical_processors_by_label']}")
    print(
        f"benchmark LP {args.benchmark_lp}: label={classification['benchmark_lp_label']} "
        f"siblings={classification['benchmark_lp_smt_siblings']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
