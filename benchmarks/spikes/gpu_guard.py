"""GPU lock file, NVML sampling and the pre-registered GPU contamination rules of the latency spike.

- Lock (``CLAUDE.md`` "GPU and benchmarks": one GPU job at a time via ``ADTFS_DATA_ROOT/.gpu.lock``). The protocol is
  the one already used by other lanes: the lock is held while the file exists; the holder writes a JSON record
  (owner, purpose, pid, pid_create_time, host, token, acquired_utc); a file naming a dead local process is stale and may
  be removed; unparseable files are never removed. A benchmark orchestrator holds the lock for its whole run and passes
  the token to its child processes, which verify it (:func:`verify_lock_held`) instead of acquiring it again.
- NVML samples between timed chunks (never inside them): clock-event reasons, temperature, power, device utilization,
  used and free memory, and per-process utilization (``nvmlDeviceGetProcessUtilization``, samples since the previous
  call). Under WDDM with the display on this GPU, NVML lists desktop graphics processes (explorer, dwm, Electron GPU
  processes) as compute processes, so the process list alone is never a rejection rule.
- Pre-registered rejection rules for one GPU latency window (:func:`assess_gpu_run`): a thermal or power-cap clock-event
  reason in a timed sample; GPU temperature >= 87 degC; device utilization above 5 % in the idle baseline taken
  immediately before that window (this process idle, after capture and warm-up); any other process with per-process
  utilization above 5 % in the baseline or timed samples; free memory below 20 % of the total in any sample
  (``realtime-24``; ``docs/architecture.md`` "Thermal policy" and "GPU paths", memory fraction 0.8;
  ``docs/validation_gates.md`` G10).
- Pre-registered GPU rule for a CPU latency window (:func:`gpu_issues_for_cpu_window`): no process other than the
  desktop compositor (``dwm.exe``, the display runs on this GPU) with a window-mean per-process utilization above 5 %,
  and per-process accounting available in the window.
"""

from __future__ import annotations

import json
import os
import socket
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from benchmarks.cpu_sets import decode_clock_event_reasons

SLOWDOWN_REASONS = frozenset(
    {"SwPowerCap", "HwSlowdown", "SwThermalSlowdown", "HwThermalSlowdown", "HwPowerBrakeSlowdown"}
)
MAX_TEMPERATURE_C = 87.0
FOREIGN_UTILIZATION_PCT = 5.0
MIN_FREE_MEMORY_FRACTION = 0.20
DISPLAY_COMPOSITOR_NAMES = frozenset({"dwm.exe"})
_CREATE_TIME_TOLERANCE_S = 0.05


def default_lock_path() -> Path:
    root = os.environ.get("ADTFS_DATA_ROOT")
    base = Path(root) if root else Path.home() / "adtfs-data"
    return base / ".gpu.lock"


@dataclass(frozen=True)
class LockRecord:
    owner: str
    purpose: str
    pid: int
    pid_create_time: float
    host: str
    token: str
    acquired_utc: str

    @classmethod
    def parse(cls, text: str) -> LockRecord | None:
        try:
            data = json.loads(text)
            return cls(
                owner=str(data["owner"]),
                purpose=str(data["purpose"]),
                pid=int(data["pid"]),
                pid_create_time=float(data["pid_create_time"]),
                host=str(data["host"]),
                token=str(data["token"]),
                acquired_utc=str(data["acquired_utc"]),
            )
        except (ValueError, KeyError, TypeError):
            return None


def _alive(pid: int, create_time: float) -> bool:
    try:
        started = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True
    return abs(started - create_time) <= _CREATE_TIME_TOLERANCE_S


def read_lock(path: Path) -> LockRecord | None:
    try:
        return LockRecord.parse(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, PermissionError, UnicodeDecodeError):
        return None


def verify_lock_held(path: Path, token: str) -> dict[str, Any]:
    """Check that the lock file exists and carries ``token`` (the parent process holds the lock for this child)."""
    record = read_lock(path)
    held = record is not None and record.token == token and _alive(record.pid, record.pid_create_time)
    return {
        "path": str(path),
        "held_by_parent": held,
        "holder_pid": None if record is None else record.pid,
        "holder_owner": None if record is None else record.owner,
        "holder_acquired_utc": None if record is None else record.acquired_utc,
        "verified_utc": datetime.now(UTC).isoformat(),
    }


class GpuLock:
    """Exclusive ``O_CREAT | O_EXCL`` lock file; blocks (polling) until acquired or ``timeout_s`` elapses."""

    def __init__(self, path: Path, owner: str, purpose: str, *, poll_s: float = 10.0, timeout_s: float = 1800.0):
        self.path = path
        self.owner = owner
        self.purpose = purpose
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.record: LockRecord | None = None
        self.waited_s = 0.0
        self.stale_removed: list[dict[str, Any]] = []

    def _read(self) -> LockRecord | None:
        return read_lock(self.path)

    def acquire(self) -> LockRecord:
        start = time.monotonic()
        me = psutil.Process(os.getpid())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                other = self._read()
                if (
                    other is not None
                    and other.host == socket.gethostname()
                    and not _alive(other.pid, other.pid_create_time)
                ):
                    current = self._read()
                    if current is not None and current.token == other.token:
                        try:
                            self.path.unlink()
                            self.stale_removed.append(asdict(other))
                        except (FileNotFoundError, PermissionError):
                            pass
                    continue
                if time.monotonic() - start >= self.timeout_s:
                    holder = f"{other.owner} (pid {other.pid})" if other else "unparseable lock file"
                    raise TimeoutError(f"GPU lock {self.path} held by {holder}") from None
                time.sleep(self.poll_s)
                continue
            record = LockRecord(
                owner=self.owner,
                purpose=self.purpose,
                pid=me.pid,
                pid_create_time=me.create_time(),
                host=socket.gethostname(),
                token=uuid.uuid4().hex,
                acquired_utc=datetime.now(UTC).isoformat(),
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(record), indent=2))
            self.record = record
            self.waited_s = time.monotonic() - start
            return record

    @property
    def token(self) -> str | None:
        return None if self.record is None else self.record.token

    def release(self) -> bool:
        if self.record is None:
            return False
        current = self._read()
        released = False
        if current is not None and current.token == self.record.token:
            try:
                self.path.unlink()
                released = True
            except (FileNotFoundError, PermissionError):
                released = False
        self.record = None
        return released

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "owner": self.owner,
            "purpose": self.purpose,
            "acquired_utc": None if self.record is None else self.record.acquired_utc,
            "waited_s": self.waited_s,
            "stale_removed": self.stale_removed,
        }

    def __enter__(self) -> GpuLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class NvmlSampler:
    """Explicit NVML samples (reasons, temperature, power, utilization, memory, per-process utilization)."""

    def __init__(self, index: int = 0) -> None:
        import pynvml

        self._nvml: Any = pynvml
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.samples: list[dict[str, Any]] = []
        self._t0 = time.monotonic()
        self._last_process_ts = 0
        self._names: dict[int, str] = {}

    def _name(self, pid: int) -> str:
        if pid not in self._names:
            try:
                self._names[pid] = psutil.Process(pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self._names[pid] = "?"
        return self._names[pid]

    def sample(self, label: str, *, keep: bool = True) -> dict[str, Any]:
        nvml = self._nvml
        handle = self._handle
        entry: dict[str, Any] = {"label": label, "t_s": round(time.monotonic() - self._t0, 3), "t_epoch": time.time()}
        try:
            mask = int(nvml.nvmlDeviceGetCurrentClocksEventReasons(handle))
            entry["reasons_mask"] = mask
            entry["reasons"] = decode_clock_event_reasons(mask)
            entry["temperature_c"] = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))
            entry["power_w"] = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            entry["enforced_power_limit_w"] = nvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            entry["utilization_gpu_pct"] = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            entry["memory_used_mib"] = memory.used / 2**20
            entry["memory_free_mib"] = memory.free / 2**20
            entry["memory_total_mib"] = memory.total / 2**20
        except Exception as exc:  # NVMLError subclasses for unsupported fields
            entry["error"] = type(exc).__name__
        try:
            procs = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
            entry["compute_pids"] = sorted(int(p.pid) for p in procs)
            entry["compute_process_names"] = {str(pid): self._name(pid) for pid in entry["compute_pids"]}
        except Exception as exc:
            entry["compute_pids_error"] = type(exc).__name__
        utilization: dict[str, float] = {}
        try:
            for item in nvml.nvmlDeviceGetProcessUtilization(handle, self._last_process_ts):
                pid = int(item.pid)
                utilization[str(pid)] = max(utilization.get(str(pid), 0.0), float(item.smUtil))
                self._last_process_ts = max(self._last_process_ts, int(item.timeStamp))
            entry["process_utilization_available"] = True
        except Exception as exc:
            # NVML_ERROR_NOT_FOUND means no process used the GPU since the previous call.
            entry["process_utilization_available"] = type(exc).__name__ == "NVMLError_NotFound"
            if not entry["process_utilization_available"]:
                entry["process_utilization_error"] = type(exc).__name__
        entry["process_sm_util_pct"] = utilization
        entry["process_names"] = {pid: self._name(int(pid)) for pid in utilization}
        if keep:
            self.samples.append(entry)
        return entry

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            return


def _foreign_process_peaks(samples: Sequence[dict[str, Any]], own_pid: int) -> dict[str, dict[str, Any]]:
    peaks: dict[str, dict[str, Any]] = {}
    for s in samples:
        for pid, value in s.get("process_sm_util_pct", {}).items():
            if int(pid) == own_pid:
                continue
            name = s.get("process_names", {}).get(pid, "?")
            best = peaks.setdefault(pid, {"name": name, "max_sm_util_pct": 0.0})
            best["max_sm_util_pct"] = max(best["max_sm_util_pct"], float(value))
    return peaks


def assess_gpu_run(
    samples: list[dict[str, Any]], own_pid: int, *, idle_label: str = "idle_before", timed_prefix: str = "timed"
) -> dict[str, Any]:
    """Apply the pre-registered rejection rules to the idle baseline and timed NVML samples of one GPU window."""
    reasons_seen: dict[str, int] = {}
    timed = [s for s in samples if s.get("label", "").startswith(timed_prefix)]
    idle = [s for s in samples if s.get("label") == idle_label]
    for s in timed:
        for reason in s.get("reasons", []):
            reasons_seen[reason] = reasons_seen.get(reason, 0) + 1
    slowdown = {r: n for r, n in reasons_seen.items() if r in SLOWDOWN_REASONS}
    window = [*idle, *timed]
    temps = [s["temperature_c"] for s in window if "temperature_c" in s]
    foreign_pids = sorted({pid for s in window for pid in s.get("compute_pids", []) if pid != own_pid})
    listed_names = sorted(
        {s.get("compute_process_names", {}).get(str(pid), "?") for s in window for pid in s.get("compute_pids", [])}
        - {"?"}
    )
    idle_util = max((s["utilization_gpu_pct"] for s in idle if "utilization_gpu_pct" in s), default=None)
    peaks = _foreign_process_peaks(window, own_pid)
    busy_foreign = {pid: p for pid, p in peaks.items() if p["max_sm_util_pct"] > FOREIGN_UTILIZATION_PCT}
    free_fractions = [
        s["memory_free_mib"] / s["memory_total_mib"]
        for s in window
        if s.get("memory_total_mib") and "memory_free_mib" in s
    ]
    min_free = min(free_fractions) if free_fractions else None
    rejections: list[str] = []
    if not idle:
        rejections.append(f"no idle baseline samples labelled {idle_label!r}")
    if slowdown:
        rejections.append(f"slowdown clock-event reasons active during timed window: {slowdown}")
    if temps and max(temps) >= MAX_TEMPERATURE_C:
        rejections.append(f"GPU temperature reached {max(temps)} degC (limit {MAX_TEMPERATURE_C})")
    if idle_util is not None and idle_util > FOREIGN_UTILIZATION_PCT:
        rejections.append(f"GPU device utilization {idle_util} % in the idle baseline immediately before this window")
    if busy_foreign:
        described = {f"{p['name']} ({pid})": p["max_sm_util_pct"] for pid, p in busy_foreign.items()}
        rejections.append(f"other processes above {FOREIGN_UTILIZATION_PCT} % GPU utilization: {described}")
    if min_free is not None and min_free < MIN_FREE_MEMORY_FRACTION:
        rejections.append(f"free GPU memory fraction {min_free:.3f} < {MIN_FREE_MEMORY_FRACTION}")
    idle_epochs = [s["t_epoch"] for s in idle if "t_epoch" in s]
    timed_epochs = [s["t_epoch"] for s in timed if "t_epoch" in s]
    return {
        "accepted": not rejections,
        "rejection_reasons": rejections,
        "idle_baseline_samples": len(idle),
        "timed_samples": len(timed),
        "baseline_to_first_timed_sample_s": None
        if not idle_epochs or not timed_epochs
        else min(timed_epochs) - max(idle_epochs),
        "reasons_seen_in_timed_samples": reasons_seen,
        "temperature_c_max": max(temps) if temps else None,
        "idle_utilization_pct_max": idle_util,
        "other_process_sm_util_peaks": peaks,
        "min_free_memory_fraction": min_free,
        "foreign_compute_pids_listed": foreign_pids,
        "compute_process_names_listed": listed_names,
        "rules": {
            "slowdown_reasons": sorted(SLOWDOWN_REASONS),
            "max_temperature_c": MAX_TEMPERATURE_C,
            "idle_baseline_device_utilization_pct_max": FOREIGN_UTILIZATION_PCT,
            "other_process_sm_util_pct_max": FOREIGN_UTILIZATION_PCT,
            "min_free_memory_fraction": MIN_FREE_MEMORY_FRACTION,
        },
    }


def summarize_gpu_window(samples: Sequence[dict[str, Any]], own_pids: Sequence[int] = ()) -> dict[str, Any]:
    """Window summary of monitor NVML samples: device state and window-mean per-process utilization."""
    usable = [s for s in samples if "utilization_gpu_pct" in s]
    if not usable:
        return {"n_samples": 0}
    n = len(usable)
    means: dict[str, float] = {}
    names: dict[str, str] = {}
    for s in usable:
        for pid, value in s.get("process_sm_util_pct", {}).items():
            means[pid] = means.get(pid, 0.0) + float(value) / n
            names[pid] = s.get("process_names", {}).get(pid, "?")
    own = {str(pid) for pid in own_pids}
    display = {pid: v for pid, v in means.items() if names.get(pid) in DISPLAY_COMPOSITOR_NAMES}
    other = {pid: v for pid, v in means.items() if pid not in display and pid not in own}
    reasons: dict[str, int] = {}
    for s in usable:
        for reason in s.get("reasons", []):
            reasons[reason] = reasons.get(reason, 0) + 1
    util = [float(s["utilization_gpu_pct"]) for s in usable]
    power = [float(s["power_w"]) for s in usable if "power_w" in s]
    free = [float(s["memory_free_mib"]) for s in usable if "memory_free_mib" in s]
    available = sum(1 for s in usable if s.get("process_utilization_available"))
    worst_other = max(other.items(), key=lambda item: item[1], default=None)
    return {
        "n_samples": n,
        "device_utilization_pct_mean": sum(util) / n,
        "device_utilization_pct_max": max(util),
        "power_w_mean": sum(power) / len(power) if power else None,
        "temperature_c_max": max((float(s["temperature_c"]) for s in usable if "temperature_c" in s), default=None),
        "memory_free_mib_min": min(free) if free else None,
        "reasons_seen": reasons,
        "process_utilization_available_samples": available,
        "display_compositor_mean_sm_util_pct": sum(display.values()),
        "other_process_mean_sm_util_pct": {f"{names.get(pid, '?')} ({pid})": round(v, 2) for pid, v in other.items()},
        "max_other_process_mean_sm_util_pct": None if worst_other is None else worst_other[1],
    }


def gpu_issues_for_cpu_window(name: str, summary: dict[str, Any]) -> list[str]:
    """Pre-registered GPU-idleness rule for a timed CPU window (see the module docstring)."""
    if not summary or summary.get("n_samples", 0) == 0:
        return [f"{name}: no NVML samples from the load monitor"]
    issues: list[str] = []
    if summary.get("process_utilization_available_samples", 0) == 0:
        issues.append(f"{name}: NVML per-process utilization unavailable")
    worst = summary.get("max_other_process_mean_sm_util_pct")
    if worst is not None and worst > FOREIGN_UTILIZATION_PCT:
        issues.append(
            f"{name}: GPU process other than the display compositor at {worst:.1f} % mean utilization "
            f"(> {FOREIGN_UTILIZATION_PCT} %): {summary.get('other_process_mean_sm_util_pct')}"
        )
    return issues
