"""Tests for the GPU lock file and the NVML throttle tracking."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from cfd_smoke.gpu_guard import (
    CooldownTrigger,
    GpuLock,
    GpuLockTimeoutError,
    LockHolder,
    NvmlMonitor,
    NvmlSample,
    PynvmlReader,
    RawReading,
    ThrottleTracker,
    assess_window,
    decode_reasons,
    process_alive,
    psutil_cpu_sampler,
    reason_names,
    samples_between,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def holder_json(**overrides: object) -> str:
    me = psutil.Process(os.getpid())
    data: dict[str, object] = {
        "owner": "other-lane",
        "purpose": "test",
        "pid": me.pid,
        "pid_create_time": me.create_time(),
        "host": socket.gethostname(),
        "token": "abc",
        "acquired_utc": "2026-01-01T00:00:00+00:00",
    }
    data.update(overrides)
    return json.dumps(data)


def test_lock_holder_roundtrip_and_garbage() -> None:
    holder = LockHolder.from_json(holder_json())
    assert holder is not None
    assert LockHolder.from_json(holder.to_json()) == holder
    assert LockHolder.from_json("") is None
    assert LockHolder.from_json("{not json") is None
    assert LockHolder.from_json(json.dumps({"owner": "x"})) is None


def test_process_alive_checks_create_time() -> None:
    me = psutil.Process(os.getpid())
    assert process_alive(me.pid, me.create_time())
    assert not process_alive(me.pid, me.create_time() - 1000.0)


def test_acquire_writes_record_and_release_removes(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    with GpuLock(path, owner="cfd_smoke", purpose="unit test") as acquisition:
        record = LockHolder.from_json(path.read_text(encoding="utf-8"))
        assert record is not None
        assert record.pid == os.getpid()
        assert record.token == acquisition.holder.token
        assert acquisition.stale_locks_removed == []
    assert not path.exists()


def test_live_foreign_lock_times_out_without_removal(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    path.write_text(holder_json(), encoding="utf-8")
    clock = FakeClock()
    lock = GpuLock(path, owner="cfd_smoke", purpose="t", poll_s=30.0, timeout_s=90.0, sleep=clock.sleep, clock=clock)
    with pytest.raises(GpuLockTimeoutError):
        lock.acquire()
    assert path.exists()
    assert clock.now >= 90.0


def test_unparseable_lock_is_never_removed(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    path.write_text("held by a tool with its own format", encoding="utf-8")
    clock = FakeClock()
    lock = GpuLock(path, owner="cfd_smoke", purpose="t", poll_s=10.0, timeout_s=20.0, sleep=clock.sleep, clock=clock)
    with pytest.raises(GpuLockTimeoutError):
        lock.acquire()
    assert path.read_text(encoding="utf-8") == "held by a tool with its own format"


def test_stale_lock_of_dead_process_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    path.write_text(holder_json(pid_create_time=1.0, token="stale"), encoding="utf-8")
    lock = GpuLock(path, owner="cfd_smoke", purpose="t", poll_s=1.0, timeout_s=5.0)
    acquisition = lock.acquire()
    try:
        assert [r["token"] for r in acquisition.stale_locks_removed] == ["stale"]
        record = LockHolder.from_json(path.read_text(encoding="utf-8"))
        assert record is not None
        assert record.token == acquisition.holder.token
    finally:
        assert lock.release()


def test_stale_lock_on_other_host_is_respected(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    path.write_text(holder_json(pid_create_time=1.0, host="another-machine"), encoding="utf-8")
    clock = FakeClock()
    lock = GpuLock(path, owner="cfd_smoke", purpose="t", poll_s=10.0, timeout_s=10.0, sleep=clock.sleep, clock=clock)
    with pytest.raises(GpuLockTimeoutError):
        lock.acquire()
    assert path.exists()


def test_release_does_not_remove_a_lock_taken_over_by_someone_else(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    lock = GpuLock(path, owner="cfd_smoke", purpose="t")
    lock.acquire()
    path.write_text(holder_json(token="someone-else"), encoding="utf-8")
    assert not lock.release()
    assert path.exists()


def test_reason_names_and_decoding() -> None:
    fake = SimpleNamespace(
        nvmlClocksEventReasonAll=0x1FF,
        nvmlClocksEventReasonNone=0,
        nvmlClocksEventReasonGpuIdle=0x1,
        nvmlClocksEventReasonApplicationsClocksSetting=0x2,
        nvmlClocksEventReasonUserDefinedClocks=0x2,
        nvmlClocksEventReasonSwPowerCap=0x4,
        nvmlClocksEventReasonHwThermalSlowdown=0x40,
        unrelated=7,
    )
    names = reason_names(fake)
    assert names == {0x1: "GpuIdle", 0x2: "ApplicationsClocksSetting", 0x4: "SwPowerCap", 0x40: "HwThermalSlowdown"}
    assert decode_reasons(0x45, names) == ("GpuIdle", "SwPowerCap", "HwThermalSlowdown")
    assert decode_reasons(0x400, names) == ("0x400",)
    assert decode_reasons(0, names) == ()


def sample(t: float, reasons: tuple[str, ...] = (), temperature: float = 60.0) -> NvmlSample:
    return NvmlSample(
        utc="t", t_s=t, label="poll", reading=RawReading(temperature_c=temperature, reasons_mask=0, reasons=reasons)
    )


def test_throttle_tracker_requires_persistence() -> None:
    tracker = ThrottleTracker(persistence_s=60.0, max_temperature_c=87.0)
    assert tracker.update(sample(0.0, ("SwPowerCap",))) is None
    assert tracker.update(sample(30.0, ("SwPowerCap", "GpuIdle"))) is None
    trigger = tracker.update(sample(60.0, ("SwPowerCap",)))
    assert trigger is not None
    assert trigger.persistent_reasons == ("SwPowerCap",)
    assert not trigger.over_temperature


def test_throttle_tracker_resets_when_reason_disappears_and_ignores_unwatched() -> None:
    tracker = ThrottleTracker(persistence_s=60.0)
    tracker.update(sample(0.0, ("HwThermalSlowdown",)))
    tracker.update(sample(30.0, ()))
    assert tracker.update(sample(60.0, ("HwThermalSlowdown",))) is None
    assert tracker.update(sample(200.0, ("GpuIdle",))) is None


def test_throttle_tracker_over_temperature_triggers_immediately() -> None:
    tracker = ThrottleTracker(max_temperature_c=87.0)
    assert tracker.update(sample(0.0, temperature=86.9)) is None
    trigger = tracker.update(sample(1.0, temperature=87.0))
    assert trigger is not None
    assert trigger.over_temperature


class FakeReader:
    def __init__(self, readings: list[RawReading]) -> None:
        self._readings = readings
        self.calls = 0

    def read(self) -> RawReading:
        reading = self._readings[min(self.calls, len(self._readings) - 1)]
        self.calls += 1
        return reading

    def device_info(self) -> dict[str, object]:
        return {"name": "fake"}

    def close(self) -> None:
        return None


def test_monitor_records_triggers_and_cooldown_resets() -> None:
    clock = FakeClock()
    hot = RawReading(temperature_c=90.0, reasons_mask=0x40, reasons=("HwThermalSlowdown",), power_w=70.0)
    cool = RawReading(temperature_c=60.0, reasons_mask=0, reasons=(), power_w=20.0)
    monitor = NvmlMonitor(FakeReader([hot, hot, cool]), poll_s=30.0, clock=clock)
    first = monitor.sample("a")
    assert first is not None
    trigger = monitor.take_pending_trigger()
    assert isinstance(trigger, CooldownTrigger)
    assert trigger.over_temperature
    assert monitor.take_pending_trigger() is None
    slept: list[float] = []
    event = monitor.cooldown(trigger, seconds=600.0, sleep=slept.append)
    assert slept == [600.0]
    assert event["temperature_before_c"] == 90.0
    assert event["temperature_after_c"] == 60.0
    summary = monitor.summary()
    assert summary["n_samples"] == 3
    assert summary["temperature_c_max"] == 90.0
    assert summary["samples_with_reason"] == {"HwThermalSlowdown": 2}
    assert len(summary["cooldowns"]) == 1


def test_monitor_survives_reader_errors() -> None:
    class Broken(FakeReader):
        def read(self) -> RawReading:
            raise RuntimeError("NVML gone")

    monitor = NvmlMonitor(Broken([]), poll_s=30.0)
    assert monitor.sample("x") is None
    assert monitor.summary()["errors"]


def reading(util: float, reasons: tuple[str, ...] = (), temperature: float = 60.0) -> RawReading:
    return RawReading(
        temperature_c=temperature,
        reasons_mask=0,
        reasons=reasons,
        power_w=50.0,
        utilization_gpu_pct=util,
        memory_used_mib=700.0,
    )


def timed_sample(t: float, util: float, reasons: tuple[str, ...] = (), temperature: float = 60.0) -> NvmlSample:
    return NvmlSample(
        utc="t",
        t_s=t,
        label="poll",
        reading=reading(util, reasons, temperature),
        cpu_percent_total=10.0,
        cpu_percent_process=100.0,
    )


def test_assess_window_clean_and_each_flag() -> None:
    idle = [timed_sample(0.0, 1.0), timed_sample(1.0, 3.0)]
    timed = [timed_sample(3.0, 99.0, ("GpuIdle",)), timed_sample(4.0, 98.0)]
    clean = assess_window(timed, idle)
    assert clean["clean"]
    assert clean["flags"] == []
    assert clean["idle_utilization_gpu_pct_max"] == 3.0
    assert clean["cpu_percent_process_mean"] == 100.0
    assert clean["utilization_gpu_pct_mean"] == pytest.approx(98.5)
    capped = assess_window([timed_sample(3.0, 99.0, ("SwPowerCap",))], idle)
    assert capped["flags"] == ["clock_event_reasons:SwPowerCap"]
    assert not capped["clean"]
    foreign = assess_window(timed, [timed_sample(0.0, 30.0)])
    assert foreign["flags"] == ["foreign_gpu_utilization>5%"]
    hot = assess_window([timed_sample(3.0, 99.0, temperature=87.0)], idle)
    assert hot["flags"] == ["temperature>=87C"]
    empty = assess_window([], [])
    assert empty["flags"] == ["no_sample_in_window", "no_idle_sample_before"]


def test_samples_between_and_elapsed_at() -> None:
    samples = [timed_sample(t, 0.0) for t in (0.0, 1.0, 2.0, 3.0)]
    assert [s.t_s for s in samples_between(samples, 0.5, 2.0)] == [1.0, 2.0]
    clock = FakeClock()
    clock.now = 100.0
    monitor = NvmlMonitor(FakeReader([reading(0.0)]), clock=clock, cpu_sampler=lambda: (12.5, 50.0))
    clock.now = 21.07366
    assert monitor.elapsed() == 3.0
    assert monitor.elapsed_at(101.5) == 1.5
    sample = monitor.sample("x")
    assert sample is not None
    assert sample.cpu_percent_total == 12.5
    assert sample.as_dict()["cpu_percent_process"] == 50.0


def test_monitor_records_cpu_sampler_errors() -> None:
    def broken() -> tuple[float, float]:
        raise RuntimeError("no psutil")

    monitor = NvmlMonitor(FakeReader([reading(0.0)]), cpu_sampler=broken)
    sample = monitor.sample("x")
    assert sample is not None
    assert sample.cpu_percent_total is None
    assert "cpu" in monitor.summary()["errors"][0]


def test_psutil_cpu_sampler_returns_percentages() -> None:
    total, process = psutil_cpu_sampler()()
    assert 0.0 <= total <= 100.0
    assert process >= 0.0


@pytest.mark.gpu
def test_pynvml_reader_reads_the_device() -> None:
    reader = PynvmlReader(0)
    try:
        reading = reader.read()
        info = reader.device_info()
    finally:
        reader.close()
    assert 0.0 < reading.temperature_c < 110.0
    assert isinstance(reading.reasons, tuple)
    assert "SwPowerCap" in info["reason_bits"].values()
