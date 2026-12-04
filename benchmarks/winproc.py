"""Windows process and thread control for pinned latency benchmarks (ctypes, no third-party code).

Everything here acts on the *current* process or thread only: affinity, priority class, power-throttling (EcoQoS)
opt-out, and read-only probes (current logical processor, thread cycle time, per-LP processor power information).
Nothing modifies system-wide settings or other processes.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, ClassVar

import psutil

IS_WINDOWS = sys.platform == "win32"

# SetProcessInformation / SetThreadInformation classes and flags (processthreadsapi.h).
PROCESS_POWER_THROTTLING = 4
THREAD_POWER_THROTTLING = 3
POWER_THROTTLING_CURRENT_VERSION = 1
POWER_THROTTLING_EXECUTION_SPEED = 0x1
# CallNtPowerInformation information level (powerbase.h).
PROCESSOR_INFORMATION = 11

PRIORITY_CLASSES: dict[str, int] = {
    "idle": 0x40,
    "below_normal": 0x4000,
    "normal": 0x20,
    "above_normal": 0x8000,
    "high": 0x80,
    "realtime": 0x100,
}


class _PowerThrottlingState(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),
        ("StateMask", wintypes.ULONG),
    ]


class _ProcessorPowerInformation(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("Number", wintypes.ULONG),
        ("MaxMhz", wintypes.ULONG),
        ("CurrentMhz", wintypes.ULONG),
        ("MhzLimit", wintypes.ULONG),
        ("MaxIdleState", wintypes.ULONG),
        ("CurrentIdleState", wintypes.ULONG),
    ]


def _kernel32() -> Any:
    if not IS_WINDOWS:
        raise OSError("Windows-only API")
    return ctypes.WinDLL("kernel32", use_last_error=True)


def lp_mask(lps: Sequence[int]) -> int:
    """Bit mask for logical processor indices in processor group 0."""
    mask = 0
    for lp in lps:
        if lp < 0 or lp >= 64:
            raise ValueError(f"logical processor index out of group-0 range: {lp}")
        mask |= 1 << lp
    return mask


def mask_to_lps(mask: int) -> list[int]:
    """Inverse of :func:`lp_mask`."""
    return [bit for bit in range(64) if mask >> bit & 1]


def priority_class_name(value: int) -> str:
    """Name of a Windows priority class value (``unknown(0x..)`` when not recognised)."""
    for name, code in PRIORITY_CLASSES.items():
        if code == value:
            return name
    return f"unknown(0x{value:x})"


def set_process_affinity(lps: Sequence[int]) -> list[int]:
    """Restrict the current process to ``lps``; return the affinity read back."""
    proc = psutil.Process()
    proc.cpu_affinity(list(lps))
    return sorted(proc.cpu_affinity())


def set_thread_affinity(lps: Sequence[int]) -> int:
    """Restrict the calling thread to ``lps``; return the previous thread mask."""
    k32 = _kernel32()
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.SetThreadAffinityMask.restype = ctypes.c_size_t
    previous = int(k32.SetThreadAffinityMask(k32.GetCurrentThread(), lp_mask(lps)))
    if previous == 0:
        raise ctypes.WinError(ctypes.get_last_error())
    return previous


def set_priority_class(name: str) -> str:
    """Set the priority class of the current process and return the class read back."""
    proc = psutil.Process()
    proc.nice(PRIORITY_CLASSES[name])
    return priority_class_name(int(proc.nice()))


def get_priority_class() -> str:
    return priority_class_name(int(psutil.Process().nice()))


def opt_out_power_throttling() -> dict[str, bool]:
    """Ask Windows not to apply EcoQoS execution-speed throttling to this process and thread (HighQoS).

    Returns whether each call succeeded. This is a per-process scheduling hint, not a system setting.
    """
    k32 = _kernel32()
    state = _PowerThrottlingState(POWER_THROTTLING_CURRENT_VERSION, POWER_THROTTLING_EXECUTION_SPEED, 0)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    k32.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetThreadInformation.restype = wintypes.BOOL
    size = ctypes.sizeof(state)
    process_ok = bool(
        k32.SetProcessInformation(k32.GetCurrentProcess(), PROCESS_POWER_THROTTLING, ctypes.byref(state), size)
    )
    thread_ok = bool(
        k32.SetThreadInformation(k32.GetCurrentThread(), THREAD_POWER_THROTTLING, ctypes.byref(state), size)
    )
    return {"process_high_qos": process_ok, "thread_high_qos": thread_ok}


def current_processor_number() -> int:
    """Logical processor (group 0) the calling thread is running on right now."""
    k32 = _kernel32()
    k32.GetCurrentProcessorNumber.restype = wintypes.DWORD
    return int(k32.GetCurrentProcessorNumber())


def thread_cycle_time() -> int:
    """CPU cycles charged to the calling thread (QueryThreadCycleTime; same units as the TSC on x64)."""
    k32 = _kernel32()
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.QueryThreadCycleTime.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_uint64)]
    k32.QueryThreadCycleTime.restype = wintypes.BOOL
    value = ctypes.c_uint64(0)
    if not k32.QueryThreadCycleTime(k32.GetCurrentThread(), ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(value.value)


@dataclass(frozen=True)
class ProcessorPower:
    """One PROCESSOR_POWER_INFORMATION record (MHz values as reported by the power manager)."""

    number: int
    max_mhz: int
    current_mhz: int
    mhz_limit: int
    max_idle_state: int
    current_idle_state: int


def processor_power_information() -> list[ProcessorPower]:
    """Per-logical-processor power information via CallNtPowerInformation(ProcessorInformation)."""
    if not IS_WINDOWS:
        raise OSError("Windows-only API")
    count = psutil.cpu_count(logical=True) or 1
    array_type = _ProcessorPowerInformation * count
    buffer = array_type()
    powrprof = ctypes.WinDLL("powrprof", use_last_error=True)
    powrprof.CallNtPowerInformation.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]
    powrprof.CallNtPowerInformation.restype = ctypes.c_long
    status = int(powrprof.CallNtPowerInformation(PROCESSOR_INFORMATION, None, 0, buffer, ctypes.sizeof(buffer)))
    if status != 0:
        raise OSError(f"CallNtPowerInformation(ProcessorInformation) NTSTATUS 0x{status & 0xFFFFFFFF:08x}")
    return [
        ProcessorPower(
            number=int(item.Number),
            max_mhz=int(item.MaxMhz),
            current_mhz=int(item.CurrentMhz),
            mhz_limit=int(item.MhzLimit),
            max_idle_state=int(item.MaxIdleState),
            current_idle_state=int(item.CurrentIdleState),
        )
        for item in buffer
    ]
