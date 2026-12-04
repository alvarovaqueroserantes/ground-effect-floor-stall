"""Exclusive GPU lock file and NVML temperature/throttle monitoring for GPU smoke jobs.

Policy sources:

- ``CLAUDE.md`` ("GPU and benchmarks"): one GPU job at a time via the lock file ``ADTFS_DATA_ROOT/.gpu.lock``; NVML is
  polled every 30 s; persistent throttle reasons or a temperature of at least 87 degC trigger checkpoint, a 10 min
  cool-down and resume.
- ``docs/architecture.md`` ("Thermal policy"): the persistent reasons are HwThermalSlowdown, SwThermalSlowdown
  and SwPowerCap, persisting for more than 60 s.

The lock protocol is deliberately simple so that other lanes can interoperate without shared code: the lock is held
while the file exists. The holder writes a JSON record (owner, purpose, pid, process start time, host, token). A lock
file is only ever removed by its holder, or when it names a process on this host that no longer exists (stale lock).
Unparseable lock files are never removed; the waiter keeps polling until its timeout.

Throughput contamination (:func:`assess_window`) follows the rule of the latency lane
(``benchmarks/spikes/gpu_guard.py``, KB ``realtime-24``): a timed window is flagged when a power-cap, slowdown or
thermal clock-event reason appears in any sample inside it, when the temperature reaches 87 degC, when no sample falls
inside it, or when the GPU utilization in the idle samples taken just before it exceeds 5 % (foreign load).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol

import psutil

DEFAULT_POLL_S = 30.0
DEFAULT_PERSISTENCE_S = 60.0
DEFAULT_MAX_TEMPERATURE_C = 87.0
DEFAULT_COOLDOWN_S = 600.0
COOLDOWN_REASONS: tuple[str, ...] = ("HwThermalSlowdown", "SwThermalSlowdown", "SwPowerCap")
CONTAMINATION_REASONS: frozenset[str] = frozenset(
    {"SwPowerCap", "HwSlowdown", "SwThermalSlowdown", "HwThermalSlowdown", "HwPowerBrakeSlowdown"}
)
FOREIGN_UTILIZATION_PCT = 5.0
_CREATE_TIME_TOLERANCE_S = 0.05


def utc_now() -> str:
    """Current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


# --------------------------------------------------------------------------------------------------------------- lock


@dataclass(frozen=True)
class LockHolder:
    """Content of the GPU lock file."""

    owner: str
    purpose: str
    pid: int
    pid_create_time: float
    host: str
    token: str
    acquired_utc: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> LockHolder | None:
        """Parse a lock record; return ``None`` for foreign or partially written files."""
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


def process_alive(pid: int, create_time: float) -> bool:
    """True when ``pid`` exists and was started at ``create_time`` (guards against PID reuse)."""
    try:
        started = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True
    return abs(started - create_time) <= _CREATE_TIME_TOLERANCE_S


@dataclass
class LockAcquisition:
    """How the lock was obtained."""

    path: str
    holder: LockHolder
    waited_s: float
    stale_locks_removed: list[dict[str, Any]] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "holder": asdict(self.holder),
            "waited_s": self.waited_s,
            "stale_locks_removed": self.stale_locks_removed,
            "blocked_by": self.blocked_by,
        }


class GpuLockTimeoutError(TimeoutError):
    """Raised when the GPU lock stays held by another job for longer than the timeout."""


class GpuLock:
    """Exclusive, file-based GPU lock (``O_CREAT | O_EXCL``)."""

    def __init__(
        self,
        path: Path,
        *,
        owner: str,
        purpose: str,
        poll_s: float = DEFAULT_POLL_S,
        timeout_s: float = 3600.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._owner = owner
        self._purpose = purpose
        self._poll_s = poll_s
        self._timeout_s = timeout_s
        self._sleep = sleep
        self._clock = clock
        self._holder: LockHolder | None = None
        self.acquisition: LockAcquisition | None = None

    @property
    def path(self) -> Path:
        return self._path

    def _read_holder(self) -> LockHolder | None:
        try:
            return LockHolder.from_json(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, PermissionError, UnicodeDecodeError):
            return None

    def _remove_if_token(self, token: str) -> bool:
        current = self._read_holder()
        if current is None or current.token != token:
            return False
        try:
            self._path.unlink()
        except (FileNotFoundError, PermissionError):
            return False
        return True

    def acquire(self) -> LockAcquisition:
        """Block until the lock is ours, removing stale locks of dead local processes."""
        start = self._clock()
        me = psutil.Process(os.getpid())
        holder = LockHolder(
            owner=self._owner,
            purpose=self._purpose,
            pid=me.pid,
            pid_create_time=me.create_time(),
            host=socket.gethostname(),
            token=uuid.uuid4().hex,
            acquired_utc="",
        )
        removed: list[dict[str, Any]] = []
        blocked: list[str] = []
        self._path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                foreign = self._read_holder()
                if (
                    foreign is not None
                    and foreign.host == holder.host
                    and not process_alive(foreign.pid, foreign.pid_create_time)
                ):
                    if self._remove_if_token(foreign.token):
                        removed.append(asdict(foreign))
                    continue
                description = (
                    f"{foreign.owner} (pid {foreign.pid}, {foreign.purpose})" if foreign else "unparseable lock file"
                )
                if description not in blocked:
                    blocked.append(description)
                if self._clock() - start >= self._timeout_s:
                    raise GpuLockTimeoutError(f"GPU lock {self._path} held by {description}") from None
                self._sleep(self._poll_s)
                continue
            holder = LockHolder(**{**asdict(holder), "acquired_utc": utc_now()})
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(holder.to_json())
                handle.flush()
                os.fsync(handle.fileno())
            self._holder = holder
            self.acquisition = LockAcquisition(
                path=str(self._path),
                holder=holder,
                waited_s=self._clock() - start,
                stale_locks_removed=removed,
                blocked_by=blocked,
            )
            return self.acquisition

    def release(self) -> bool:
        """Remove the lock file if it is still ours; return whether it was removed."""
        if self._holder is None:
            return False
        released = self._remove_if_token(self._holder.token)
        self._holder = None
        return released

    def __enter__(self) -> LockAcquisition:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


# --------------------------------------------------------------------------------------------------------------- NVML


def reason_names(module: Any) -> dict[int, str]:
    """Map single-bit NVML clocks-event (throttle) reason masks to names, read from the pynvml module itself."""
    names: dict[int, str] = {}
    prefix = "nvmlClocksEventReason"
    for attr in sorted(dir(module)):
        if not attr.startswith(prefix) or attr in {f"{prefix}All", f"{prefix}None"}:
            continue
        value = getattr(module, attr)
        if isinstance(value, int) and value > 0 and value & (value - 1) == 0:
            names.setdefault(value, attr.removeprefix(prefix))
    return dict(sorted(names.items()))


def decode_reasons(mask: int, names: dict[int, str]) -> tuple[str, ...]:
    """Names of the bits set in ``mask``; unknown bits are reported as hex."""
    decoded: list[str] = []
    bit = 1
    remaining = mask
    while remaining:
        if remaining & bit:
            decoded.append(names.get(bit, f"0x{bit:x}"))
            remaining &= ~bit
        bit <<= 1
    return tuple(decoded)


@dataclass(frozen=True)
class RawReading:
    """One NVML reading before timestamping."""

    temperature_c: float
    reasons_mask: int
    reasons: tuple[str, ...]
    power_w: float | None = None
    enforced_power_limit_w: float | None = None
    utilization_gpu_pct: float | None = None
    memory_used_mib: float | None = None
    memory_total_mib: float | None = None


@dataclass(frozen=True)
class NvmlSample:
    """A timestamped NVML reading, optionally with host CPU load since the previous sample."""

    utc: str
    t_s: float
    label: str
    reading: RawReading
    cpu_percent_total: float | None = None
    cpu_percent_process: float | None = None

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self.reading)
        data["reasons"] = list(self.reading.reasons)
        extra: dict[str, Any] = {}
        if self.cpu_percent_total is not None:
            extra["cpu_percent_total"] = self.cpu_percent_total
        if self.cpu_percent_process is not None:
            extra["cpu_percent_process"] = self.cpu_percent_process
        return {"utc": self.utc, "t_s": round(self.t_s, 3), "label": self.label, **data, **extra}


class NvmlReader(Protocol):
    """Source of NVML readings (real device or test double)."""

    def read(self) -> RawReading: ...

    def device_info(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _optional(getter: Callable[[], float]) -> float | None:
    try:
        return float(getter())
    except Exception:  # NVML raises NVMLError_NotSupported and friends on some fields
        return None


class PynvmlReader:
    """NVML reader backed by nvidia-ml-py (``pynvml``)."""

    def __init__(self, index: int = 0) -> None:
        import pynvml

        self._nvml: Any = pynvml
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self._names = reason_names(pynvml)
        self._index = index

    def read(self) -> RawReading:
        nvml = self._nvml
        handle = self._handle
        mask = int(nvml.nvmlDeviceGetCurrentClocksEventReasons(handle))
        memory = None
        try:
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        except Exception:
            memory = None
        return RawReading(
            temperature_c=float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)),
            reasons_mask=mask,
            reasons=decode_reasons(mask, self._names),
            power_w=_optional(lambda: nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0),
            enforced_power_limit_w=_optional(lambda: nvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0),
            utilization_gpu_pct=_optional(lambda: nvml.nvmlDeviceGetUtilizationRates(handle).gpu),
            memory_used_mib=None if memory is None else memory.used / 2**20,
            memory_total_mib=None if memory is None else memory.total / 2**20,
        )

    def device_info(self) -> dict[str, Any]:
        nvml = self._nvml
        handle = self._handle
        info: dict[str, Any] = {"index": self._index}
        for key, getter in (
            ("name", lambda: nvml.nvmlDeviceGetName(handle)),
            ("driver_version", nvml.nvmlSystemGetDriverVersion),
            ("nvml_version", nvml.nvmlSystemGetNVMLVersion),
            ("cuda_driver_version", nvml.nvmlSystemGetCudaDriverVersion_v2),
            ("uuid", lambda: nvml.nvmlDeviceGetUUID(handle)),
        ):
            try:
                value = getter()
                info[key] = value.decode() if isinstance(value, bytes) else value
            except Exception as exc:
                info[key] = f"unavailable: {exc!r}"
        info["reason_bits"] = {f"0x{bit:x}": name for bit, name in self._names.items()}
        return info

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            return


@dataclass(frozen=True)
class CooldownTrigger:
    """Why a cool-down is required."""

    utc: str
    t_s: float
    temperature_c: float
    persistent_reasons: tuple[str, ...]
    over_temperature: bool

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["persistent_reasons"] = list(self.persistent_reasons)
        return data


class ThrottleTracker:
    """Detects watched throttle reasons that persist across consecutive samples, and over-temperature."""

    def __init__(
        self,
        *,
        persistence_s: float = DEFAULT_PERSISTENCE_S,
        max_temperature_c: float = DEFAULT_MAX_TEMPERATURE_C,
        watched: tuple[str, ...] = COOLDOWN_REASONS,
    ) -> None:
        self._persistence_s = persistence_s
        self._max_temperature_c = max_temperature_c
        self._watched = frozenset(watched)
        self._first_seen: dict[str, float] = {}

    def update(self, sample: NvmlSample) -> CooldownTrigger | None:
        present = self._watched.intersection(sample.reading.reasons)
        for reason in list(self._first_seen):
            if reason not in present:
                del self._first_seen[reason]
        for reason in present:
            self._first_seen.setdefault(reason, sample.t_s)
        persistent = tuple(
            sorted(r for r, first in self._first_seen.items() if sample.t_s - first >= self._persistence_s)
        )
        hot = sample.reading.temperature_c >= self._max_temperature_c
        if not persistent and not hot:
            return None
        return CooldownTrigger(
            utc=sample.utc,
            t_s=sample.t_s,
            temperature_c=sample.reading.temperature_c,
            persistent_reasons=persistent,
            over_temperature=hot,
        )

    def reset(self) -> None:
        self._first_seen.clear()


class NvmlMonitor:
    """Background NVML poller that records samples and pending cool-down triggers."""

    def __init__(
        self,
        reader: NvmlReader,
        *,
        poll_s: float = DEFAULT_POLL_S,
        tracker: ThrottleTracker | None = None,
        clock: Callable[[], float] = time.monotonic,
        cpu_sampler: Callable[[], tuple[float, float]] | None = None,
    ) -> None:
        self._reader = reader
        self._cpu_sampler = cpu_sampler
        self._poll_s = poll_s
        self._tracker = tracker or ThrottleTracker()
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[NvmlSample] = []
        self._triggers: list[CooldownTrigger] = []
        self._pending: CooldownTrigger | None = None
        self._errors: list[str] = []
        self._cooldowns: list[dict[str, Any]] = []

    def sample(self, label: str = "poll") -> NvmlSample | None:
        try:
            reading = self._reader.read()
        except Exception as exc:
            with self._lock:
                self._errors.append(f"{utc_now()} {label}: {exc!r}")
            return None
        cpu_total: float | None = None
        cpu_process: float | None = None
        if self._cpu_sampler is not None:
            try:
                cpu_total, cpu_process = self._cpu_sampler()
            except Exception as exc:
                with self._lock:
                    self._errors.append(f"{utc_now()} {label} cpu: {exc!r}")
        sample = NvmlSample(
            utc=utc_now(),
            t_s=self.elapsed(),
            label=label,
            reading=reading,
            cpu_percent_total=cpu_total,
            cpu_percent_process=cpu_process,
        )
        with self._lock:
            self._samples.append(sample)
            trigger = self._tracker.update(sample)
            if trigger is not None:
                self._triggers.append(trigger)
                self._pending = trigger
        return sample

    def elapsed(self) -> float:
        """Seconds on the monitor clock since construction (the ``t_s`` of the samples)."""
        return self._clock() - self._t0

    def elapsed_at(self, clock_value: float) -> float:
        """Convert a reading of the monitor clock (``time.monotonic`` by default) to sample time ``t_s``."""
        return clock_value - self._t0

    def _run(self) -> None:
        while not self._stop.wait(self._poll_s):
            self.sample("poll")

    def start(self) -> None:
        self.sample("start")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nvml-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._poll_s + 5.0)
            self._thread = None
        self.sample("stop")

    def take_pending_trigger(self) -> CooldownTrigger | None:
        with self._lock:
            trigger, self._pending = self._pending, None
        return trigger

    def cooldown(
        self,
        trigger: CooldownTrigger,
        *,
        seconds: float = DEFAULT_COOLDOWN_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Pause for ``seconds`` with the GPU idle from this job's side, then reset the persistence tracker."""
        before = self.sample("cooldown_start")
        sleep(seconds)
        after = self.sample("cooldown_end")
        with self._lock:
            self._tracker.reset()
            self._pending = None
        event = {
            "trigger": trigger.as_dict(),
            "seconds": seconds,
            "temperature_before_c": None if before is None else before.reading.temperature_c,
            "temperature_after_c": None if after is None else after.reading.temperature_c,
        }
        with self._lock:
            self._cooldowns.append(event)
        return event

    @property
    def samples(self) -> list[NvmlSample]:
        with self._lock:
            return list(self._samples)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            triggers = list(self._triggers)
            errors = list(self._errors)
            cooldowns = list(self._cooldowns)
        reason_counts: dict[str, int] = {}
        for sample in samples:
            for reason in sample.reading.reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

        def _values(name: str) -> list[float]:
            return [v for s in samples if (v := getattr(s.reading, name)) is not None]

        def _max(name: str) -> float | None:
            values = _values(name)
            return max(values) if values else None

        def _min(name: str) -> float | None:
            values = _values(name)
            return min(values) if values else None

        return {
            "poll_s": self._poll_s,
            "n_samples": len(samples),
            "temperature_c_max": _max("temperature_c"),
            "temperature_c_min": _min("temperature_c"),
            "power_w_max": _max("power_w"),
            "enforced_power_limit_w_min": _min("enforced_power_limit_w"),
            "enforced_power_limit_w_max": _max("enforced_power_limit_w"),
            "utilization_gpu_pct_max": _max("utilization_gpu_pct"),
            "memory_used_mib_min": _min("memory_used_mib"),
            "memory_used_mib_max": _max("memory_used_mib"),
            "samples_with_reason": reason_counts,
            "cooldown_triggers": [t.as_dict() for t in triggers],
            "cooldowns": cooldowns,
            "errors": errors,
            "samples": [s.as_dict() for s in samples],
        }

    def __enter__(self) -> NvmlMonitor:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()


def psutil_cpu_sampler() -> Callable[[], tuple[float, float]]:
    """CPU load since the previous call: total over all logical processors and this process (percent of one LP)."""
    process = psutil.Process(os.getpid())
    psutil.cpu_percent(None)
    process.cpu_percent(None)

    def sample() -> tuple[float, float]:
        return float(psutil.cpu_percent(None)), float(process.cpu_percent(None))

    return sample


def samples_between(samples: list[NvmlSample], start_s: float, end_s: float) -> list[NvmlSample]:
    """Samples with ``start_s <= t_s <= end_s`` (monitor clock)."""
    return [s for s in samples if start_s <= s.t_s <= end_s]


def assess_window(
    timed: list[NvmlSample],
    idle_before: list[NvmlSample],
    *,
    max_temperature_c: float = DEFAULT_MAX_TEMPERATURE_C,
    foreign_utilization_pct: float = FOREIGN_UTILIZATION_PCT,
) -> dict[str, Any]:
    """Contamination flags for one timed window (see the module docstring)."""
    reasons = sorted({r for s in timed for r in s.reading.reasons if r in CONTAMINATION_REASONS})
    temperatures = [s.reading.temperature_c for s in timed]
    idle_util = [u for s in idle_before if (u := s.reading.utilization_gpu_pct) is not None]
    idle_memory = [m for s in idle_before if (m := s.reading.memory_used_mib) is not None]
    timed_util = [u for s in timed if (u := s.reading.utilization_gpu_pct) is not None]
    cpu_total = [c for s in timed if (c := s.cpu_percent_total) is not None]
    cpu_process = [c for s in timed if (c := s.cpu_percent_process) is not None]
    power = [p for s in timed if (p := s.reading.power_w) is not None]
    flags: list[str] = []
    if not timed:
        flags.append("no_sample_in_window")
    if reasons:
        flags.append("clock_event_reasons:" + ",".join(reasons))
    if temperatures and max(temperatures) >= max_temperature_c:
        flags.append(f"temperature>={max_temperature_c:g}C")
    if not idle_util:
        flags.append("no_idle_sample_before")
    elif max(idle_util) > foreign_utilization_pct:
        flags.append(f"foreign_gpu_utilization>{foreign_utilization_pct:g}%")
    return {
        "samples_in_window": len(timed),
        "idle_samples_before": len(idle_before),
        "clock_event_reasons": reasons,
        "temperature_c_max": max(temperatures) if temperatures else None,
        "power_w_max": max(power) if power else None,
        "utilization_gpu_pct_mean": sum(timed_util) / len(timed_util) if timed_util else None,
        "idle_utilization_gpu_pct_max": max(idle_util) if idle_util else None,
        "idle_memory_used_mib_max": max(idle_memory) if idle_memory else None,
        "cpu_percent_total_mean": sum(cpu_total) / len(cpu_total) if cpu_total else None,
        "cpu_percent_process_mean": sum(cpu_process) / len(cpu_process) if cpu_process else None,
        "flags": flags,
        "clean": not flags,
    }
