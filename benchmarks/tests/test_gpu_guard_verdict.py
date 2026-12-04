"""Tests for the GPU lock protocol, NVML rejection rules and the CPU contamination/verdict logic."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest

from benchmarks.spikes import gpu_guard, imm_latency


def test_lock_record_parse() -> None:
    record = {
        "owner": "a",
        "purpose": "b",
        "pid": 1,
        "pid_create_time": 2.0,
        "host": "h",
        "token": "t",
        "acquired_utc": "now",
    }
    parsed = gpu_guard.LockRecord.parse(json.dumps(record))
    assert parsed is not None
    assert parsed.pid == 1
    assert gpu_guard.LockRecord.parse("{not json") is None
    assert gpu_guard.LockRecord.parse(json.dumps({"owner": "a"})) is None


def test_lock_is_exclusive_and_released(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    first = gpu_guard.GpuLock(path, "test", "first", poll_s=0.01, timeout_s=5.0)
    first.acquire()
    assert path.exists()
    second = gpu_guard.GpuLock(path, "test", "second", poll_s=0.01, timeout_s=0.05)
    with pytest.raises(TimeoutError, match="held by test"):
        second.acquire()
    assert first.release()
    assert not path.exists()
    with gpu_guard.GpuLock(path, "test", "third", poll_s=0.01, timeout_s=1.0) as third:
        assert third.record is not None
    assert not path.exists()


def test_children_verify_the_parent_token(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    lock = gpu_guard.GpuLock(path, "test", "parent", poll_s=0.01, timeout_s=1.0)
    lock.acquire()
    assert lock.token is not None
    held = gpu_guard.verify_lock_held(path, lock.token)
    assert held["held_by_parent"]
    assert held["holder_pid"] == os.getpid()
    assert not gpu_guard.verify_lock_held(path, "wrong-token")["held_by_parent"]
    description = lock.describe()
    assert description["owner"] == "test"
    assert lock.release()
    assert not gpu_guard.verify_lock_held(path, "anything")["held_by_parent"]


def test_stale_lock_of_dead_local_process_is_removed(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    stale = {
        "owner": "ghost",
        "purpose": "crashed job",
        "pid": 999_999_999,
        "pid_create_time": 1.0,
        "host": socket.gethostname(),
        "token": "dead",
        "acquired_utc": "earlier",
    }
    path.write_text(json.dumps(stale), encoding="utf-8")
    lock = gpu_guard.GpuLock(path, "test", "after crash", poll_s=0.01, timeout_s=1.0)
    lock.acquire()
    assert lock.stale_removed[0]["owner"] == "ghost"
    lock.release()


def test_unparseable_lock_is_never_removed(tmp_path: Path) -> None:
    path = tmp_path / ".gpu.lock"
    path.write_text("garbage", encoding="utf-8")
    lock = gpu_guard.GpuLock(path, "test", "blocked", poll_s=0.01, timeout_s=0.05)
    with pytest.raises(TimeoutError, match="unparseable"):
        lock.acquire()
    assert path.read_text(encoding="utf-8") == "garbage"


def _sample(label: str, reasons: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "label": label,
        "reasons": reasons or [],
        "temperature_c": 60.0,
        "compute_pids": [],
        "utilization_gpu_pct": 0.0,
        "memory_free_mib": 6000.0,
        "memory_total_mib": 8000.0,
        "process_sm_util_pct": {},
        "process_names": {},
        "process_utilization_available": True,
    }
    base.update(extra)
    return base


IDLE = "idle_before_timed_float64"


def test_assess_gpu_run_rules() -> None:
    clean = [_sample(IDLE), _sample("timed_float64_0", ["GpuIdle"])]
    assert gpu_guard.assess_gpu_run(clean, own_pid=42, idle_label=IDLE)["accepted"]
    power_cap = [*clean, _sample("timed_float64_500", ["SwPowerCap"])]
    result = gpu_guard.assess_gpu_run(power_cap, own_pid=42, idle_label=IDLE)
    assert not result["accepted"]
    assert "SwPowerCap" in result["rejection_reasons"][0]
    desktop = [_sample(IDLE, utilization_gpu_pct=1.0), _sample("timed_float64_0", compute_pids=[42, 7])]
    listed = gpu_guard.assess_gpu_run(desktop, own_pid=42, idle_label=IDLE)
    assert listed["accepted"]  # WDDM lists desktop graphics processes; the list alone is not a rejection
    assert listed["foreign_compute_pids_listed"] == [7]
    busy_device = [_sample(IDLE, utilization_gpu_pct=40.0), _sample("timed_float64_0")]
    reasons = gpu_guard.assess_gpu_run(busy_device, own_pid=42, idle_label=IDLE)["rejection_reasons"]
    assert any("idle baseline immediately before" in r for r in reasons)
    hot = [_sample(IDLE), _sample("timed_float64_0", temperature_c=90.0)]
    assert not gpu_guard.assess_gpu_run(hot, own_pid=1, idle_label=IDLE)["accepted"]


def test_assess_gpu_run_uses_only_the_named_baseline_and_per_process_load() -> None:
    stale = _sample("idle_before_context", utilization_gpu_pct=35.0)
    fresh = _sample(IDLE, utilization_gpu_pct=4.0)
    timed = _sample("timed_float64_0")
    assert gpu_guard.assess_gpu_run([stale, fresh, timed], own_pid=42, idle_label=IDLE)["accepted"]
    assert not gpu_guard.assess_gpu_run([stale, timed], own_pid=42, idle_label=IDLE)["accepted"]  # no baseline
    foreign = _sample(
        "timed_float64_500", process_sm_util_pct={"42": 90.0, "77": 30.0}, process_names={"42": "me", "77": "x.exe"}
    )
    result = gpu_guard.assess_gpu_run([fresh, timed, foreign], own_pid=42, idle_label=IDLE)
    assert not result["accepted"]
    assert any("x.exe (77)" in r for r in result["rejection_reasons"])
    own_only = _sample("timed_float64_500", process_sm_util_pct={"42": 90.0})
    assert gpu_guard.assess_gpu_run([fresh, timed, own_only], own_pid=42, idle_label=IDLE)["accepted"]
    tight = _sample("timed_float64_500", memory_free_mib=500.0)
    reasons = gpu_guard.assess_gpu_run([fresh, tight], own_pid=42, idle_label=IDLE)["rejection_reasons"]
    assert any("free GPU memory" in r for r in reasons)


def test_gpu_window_summary_and_cpu_window_rule() -> None:
    samples = [
        _sample("monitor", utilization_gpu_pct=15.0, process_sm_util_pct={"10": 14.0}, process_names={"10": "dwm.exe"}),
        _sample(
            "monitor",
            utilization_gpu_pct=20.0,
            process_sm_util_pct={"10": 12.0, "20": 4.0},
            process_names={"10": "dwm.exe", "20": "python.exe"},
        ),
    ]
    summary = gpu_guard.summarize_gpu_window(samples)
    assert summary["display_compositor_mean_sm_util_pct"] == pytest.approx(13.0)
    assert summary["max_other_process_mean_sm_util_pct"] == pytest.approx(2.0)
    assert gpu_guard.gpu_issues_for_cpu_window("w", summary) == []
    busy = [*samples, _sample("monitor", process_sm_util_pct={"20": 40.0}, process_names={"20": "python.exe"})]
    issues = gpu_guard.gpu_issues_for_cpu_window("w", gpu_guard.summarize_gpu_window(busy))
    assert issues
    assert "python.exe" in issues[0]
    assert gpu_guard.gpu_issues_for_cpu_window("w", {"n_samples": 0})[0].endswith(
        "no NVML samples from the load monitor"
    )
    unavailable = [_sample("monitor", process_utilization_available=False)]
    assert "unavailable" in gpu_guard.gpu_issues_for_cpu_window("w", gpu_guard.summarize_gpu_window(unavailable))[0]


def _state(eff_mhz: float, *, limit: float = 100.0, passive: float = 100.0, flags: int = 0) -> dict[str, Any]:
    return {
        "n_samples": 3,
        "benchmark_lp_effective_mhz": {"mean": eff_mhz, "min": eff_mhz, "p05": eff_mhz, "max": eff_mhz},
        "perf_limit_pct_min_all_lps": limit,
        "lps_with_perf_limit_below_100": [] if limit >= 100.0 else [2],
        "samples_with_perf_limit_flags": flags,
        "thermal_zone_passive_limit_pct_min": passive,
        "samples_with_thermal_throttle_reasons": 0,
    }


def _quiet_gpu() -> dict[str, Any]:
    return {"n_samples": 3, "process_utilization_available_samples": 3, "max_other_process_mean_sm_util_pct": 0.0}


def _cpu_result(p99: float, fraction: float, other_load: float, sibling_load: float) -> dict[str, Any]:
    stats = {
        "p50": p99 / 2,
        "p99": p99,
        "p99_9": 2 * p99,
        "max": 3 * p99,
        "n": 1000,
        "exceedances": {"gt_250_us": {"count": 0}, "gt_1000_us": {"count": 0}},
    }
    variant = {
        "tick_compute_us": stats,
        "process": {"scheduled_fraction_cycles_over_tsc": fraction, "page_faults": 0, "context_switches": 3},
        "processor_checks": {"checks": 10, "not_on_benchmark_lp": 0},
        "sibling_guard": None,
    }
    window = {
        "other_lps_mean_pct": other_load,
        "sibling_lps_mean_pct": sibling_load,
        "cpu_state": _state(4000.0),
        "gpu": _quiet_gpu(),
    }
    paced = {
        "process": variant["process"],
        "processor_checks": {"checks": 10, "not_on_benchmark_lp": 0},
        "miss_fraction": 0.0,
        "misses_emit_late_gt_1ms": 0,
        "duration_s_perf_counter": 120.0,
        "sibling_guard": None,
    }
    return {
        "variants": {"adaptive": variant},
        "paced_runs": {"paced": paced},
        "allocations": {"zero_steady_state_allocations": True},
        "load_monitor": {"adaptive": window, "paced": dict(window)},
    }


def test_cpu_assessment_and_verdict_clean_pass() -> None:
    cpu = _cpu_result(p99=30.0, fraction=0.999, other_load=2.0, sibling_load=1.0)
    quality = imm_latency.assess_cpu(cpu, {"power_status": {"on_ac_power": True}})
    assert quality["clean"], quality["issues"]
    verdict = imm_latency.verdict(cpu, None, quality)
    assert verdict["nominal_prototype_tick"]["meets_p99_le_250_us"]
    assert not verdict["g1_spike_rule_rm4_fallback_adr_indicated"]
    assert "no RM4" in verdict["statement"]
    assert verdict["adr_0010_input"] == "no accepted GPU streaming measurement yet"
    assert "prototype only" in verdict["nominal_prototype_tick"]["scope"]


def test_timer_read_cost_diagnostic_never_adjusts_gate_latency() -> None:
    cpu = _cpu_result(p99=30.0, fraction=0.999, other_load=2.0, sibling_load=1.0)
    cpu["timer_read_cost_diagnostic"] = {"adjusted_timer_read_ns": {"median": 50_000.0}}

    quality = imm_latency.assess_cpu(cpu, {"power_status": {"on_ac_power": True}})
    verdict = imm_latency.verdict(cpu, None, quality)

    assert quality["clean"]
    assert verdict["nominal_prototype_tick"]["p99_us"] == pytest.approx(30.0)


def test_timer_read_cost_diagnostic_pairs_and_alternates(monkeypatch: pytest.MonkeyPatch) -> None:
    class KernelStub:
        TICK_TIMER_NAME = "test timer"

        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def timer_read_loop(self, count: int) -> int:
            self.calls.append(("timer", count))
            return count

        def timer_read_control_loop(self, count: int) -> int:
            self.calls.append(("control", count))
            return count

    clock_values = iter((0, 1_000, 1_000, 1_400, 1_400, 1_800, 1_800, 2_800))
    monkeypatch.setattr(imm_latency.time, "perf_counter_ns", lambda: next(clock_values))
    kernel = KernelStub()

    report = imm_latency.timer_read_cost_diagnostic(kernel, reads_per_sample=100, repeats=2)

    assert kernel.calls == [
        ("timer", 1),
        ("control", 1),
        ("timer", 100),
        ("control", 100),
        ("control", 100),
        ("timer", 100),
    ]
    assert report["adjusted_timer_read_ns"]["median"] == pytest.approx(6.0)
    assert report["paired_samples"][0]["timer_loop_ns_per_iteration"] == pytest.approx(10.0)
    assert report["paired_samples"][1]["control_loop_ns_per_iteration"] == pytest.approx(4.0)
    assert "Never subtract" in report["interpretation"]


@pytest.mark.parametrize("kwargs", [{"reads_per_sample": 0}, {"repeats": 0}, {"repeats": True}])
def test_timer_read_cost_diagnostic_rejects_invalid_sizes(kwargs: dict[str, Any]) -> None:
    class KernelStub:
        TICK_TIMER_NAME = "test timer"
        timer_read_loop = staticmethod(lambda count: count)
        timer_read_control_loop = staticmethod(lambda count: count)

    with pytest.raises(ValueError, match="positive integer"):
        imm_latency.timer_read_cost_diagnostic(KernelStub(), **kwargs)


def test_cpu_assessment_rejects_missing_timed_windows() -> None:
    quality = imm_latency.assess_cpu({"variants": None, "paced_runs": [], "load_monitor": {}}, {})

    assert not quality["clean"]
    assert "no timed CPU windows" in quality["issues"]


@pytest.mark.parametrize(
    ("missing", "expected_issue"),
    [
        ("scheduled_fraction", "scheduled-fraction telemetry"),
        ("other_lps", "other-LP utilization telemetry"),
        ("sibling_lps", "SMT-sibling utilization telemetry"),
        ("processor_checks", "processor placement checks"),
        ("perf_limit", "performance-limit telemetry"),
        ("perf_flags", "performance-limit flag telemetry"),
        ("passive_limit", "passive-limit telemetry"),
        ("thermal_flags", "thermal-zone throttle telemetry"),
        ("effective_frequency", "effective-frequency telemetry"),
        ("cpu_state_samples", "no valid PDH CPU-state samples"),
    ],
)
def test_cpu_assessment_fails_closed_on_missing_required_telemetry(missing: str, expected_issue: str) -> None:
    cpu = _cpu_result(p99=30.0, fraction=0.999, other_load=2.0, sibling_load=1.0)
    if missing == "scheduled_fraction":
        cpu["variants"]["adaptive"]["process"].pop("scheduled_fraction_cycles_over_tsc")
    elif missing == "other_lps":
        cpu["load_monitor"]["adaptive"].pop("other_lps_mean_pct")
    elif missing == "sibling_lps":
        cpu["load_monitor"]["adaptive"].pop("sibling_lps_mean_pct")
    elif missing == "processor_checks":
        cpu["variants"]["adaptive"].pop("processor_checks")
    elif missing == "perf_limit":
        cpu["load_monitor"]["adaptive"]["cpu_state"].pop("perf_limit_pct_min_all_lps")
    elif missing == "perf_flags":
        cpu["load_monitor"]["adaptive"]["cpu_state"].pop("samples_with_perf_limit_flags")
    elif missing == "passive_limit":
        cpu["load_monitor"]["adaptive"]["cpu_state"].pop("thermal_zone_passive_limit_pct_min")
    elif missing == "thermal_flags":
        cpu["load_monitor"]["adaptive"]["cpu_state"].pop("samples_with_thermal_throttle_reasons")
    elif missing == "effective_frequency":
        cpu["load_monitor"]["adaptive"]["cpu_state"].pop("benchmark_lp_effective_mhz")
    else:
        cpu["load_monitor"]["adaptive"]["cpu_state"].pop("n_samples")

    quality = imm_latency.assess_cpu(cpu, {"power_status": {"on_ac_power": True}})

    assert not quality["clean"]
    assert any(expected_issue in issue for issue in quality["issues"])


def test_cpu_assessment_flags_contamination_but_keeps_pass() -> None:
    cpu = _cpu_result(p99=30.0, fraction=0.95, other_load=80.0, sibling_load=90.0)
    quality = imm_latency.assess_cpu(cpu, {"power_status": {"on_ac_power": False}})
    assert not quality["clean"]
    joined = " ".join(quality["issues"])
    assert "scheduled fraction" in joined
    assert "other LPs" in joined
    assert "sibling" in joined
    assert "AC power" in joined
    verdict = imm_latency.verdict(cpu, None, quality)
    assert verdict["nominal_prototype_tick"]["meets_p99_le_250_us"]
    assert "provisional" in verdict["statement"]


def test_cpu_assessment_thermal_frequency_and_gpu_rules() -> None:
    cpu = _cpu_result(p99=30.0, fraction=0.999, other_load=2.0, sibling_load=1.0)
    cpu["variants"]["fixed6"] = dict(cpu["variants"]["adaptive"])
    cpu["variants"]["kerb2"] = dict(cpu["variants"]["adaptive"])
    cpu["load_monitor"]["fixed6"] = dict(cpu["load_monitor"]["adaptive"], cpu_state=_state(4000.0, limit=80.0))
    cpu["load_monitor"]["kerb2"] = dict(cpu["load_monitor"]["adaptive"], cpu_state=_state(3000.0, passive=90.0))
    busy_gpu = {"n_samples": 3, "process_utilization_available_samples": 3, "max_other_process_mean_sm_util_pct": 30.0}
    cpu["load_monitor"]["paced"] = dict(cpu["load_monitor"]["paced"], gpu=busy_gpu, cpu_state=_state(4000.0, flags=2))
    quality = imm_latency.assess_cpu(cpu, {"power_status": {"on_ac_power": True}})
    joined = " ".join(quality["issues"])
    assert "fixed6: processor performance limit" in joined
    assert "kerb2: thermal-zone passive limit" in joined
    assert "kerb2: benchmark LP effective frequency" in joined
    assert "paced: GPU process other than the display compositor" in joined
    assert "paced: performance limit flags" in joined
    assert not any(issue.startswith("adaptive") for issue in quality["issues"])
    assert quality["run_median_benchmark_lp_effective_mhz"] == pytest.approx(4000.0)


def test_verdict_reports_composite_and_rm4_rule() -> None:
    cpu = _cpu_result(p99=400.0, fraction=1.0, other_load=0.0, sibling_load=0.0)
    quality = imm_latency.assess_cpu(cpu, {"power_status": {"on_ac_power": True}})
    verdict = imm_latency.verdict(cpu, None, quality)
    assert not verdict["nominal_prototype_tick"]["meets_p99_le_250_us"]
    assert verdict["g1_spike_rule_rm4_fallback_adr_indicated"]
    assert "RM4" in verdict["statement"]
    cpu_ok = _cpu_result(p99=20.0, fraction=1.0, other_load=0.0, sibling_load=0.0)
    composite = json.loads(json.dumps(cpu_ok["variants"]["adaptive"]))
    composite["tick_compute_us"]["p99"] = 420.0
    cpu_ok["variants"]["composite_worst_case"] = composite
    cpu_ok["load_monitor"]["composite_worst_case"] = cpu_ok["load_monitor"]["adaptive"]
    quality_ok = imm_latency.assess_cpu(cpu_ok, {"power_status": {"on_ac_power": True}})
    verdict_ok = imm_latency.verdict(cpu_ok, None, quality_ok)
    assert verdict_ok["nominal_prototype_tick"]["meets_p99_le_250_us"]
    assert verdict_ok["composite_worst_case_tick"]["meets_p99_le_250_us"] is False
    assert "does not meet" in verdict_ok["statement"]


def test_sibling_ab_summary_limits_claims() -> None:
    def tick(p99: float, gt_1ms: int) -> dict[str, Any]:
        return {
            "tick_compute_us": {
                "p50": 10.0,
                "p99": p99,
                "p99_9": 2 * p99,
                "max": 5000.0,
                "exceedances": {"gt_1000_us": {"count": gt_1ms}},
            }
        }

    variants = {
        "ab1_unguarded": tick(20.0, 2),
        "ab1_guarded": tick(16.0, 6),
        "ab2_guarded": tick(15.0, 1),
        "ab2_unguarded": tick(19.0, 1),
    }

    def paced(misses: int) -> dict[str, Any]:
        return {"misses_emit_late_gt_1ms": misses, "arrival_to_emit_lateness_us": {"p99_9": 50.0}, "ticks": 30000}

    runs = {"paced_ab1_unguarded": paced(3), "paced_ab1_guarded": paced(4)}
    summary = imm_latency.sibling_ab_summary(variants, runs)
    assert summary["guard_lowers_us_scale_p99_and_p99_9_in_every_pair"]
    assert not summary["guard_lowers_gt_1ms_tick_count_in_every_pair"]
    assert not summary["guard_lowers_paced_gt_1ms_misses_in_every_pair"]
    assert summary["paced_misses_gt_1ms_total"] == {"unguarded": 3, "guarded": 4}
    assert len(summary["tick_pairs"]) == 2


def test_snapshot_delta_and_quick_arguments() -> None:
    pre = {"tsc": 0, "thread_cycles": 0, "perf_ns": 0, "page_faults": 5, "ctx_switches": 1, "cpu_user_s": 1.0}
    pre.update({"cpu_system_s": 0.0, "nrt_alloc": 1, "nrt_free": 1, "nrt_mi_alloc": 2, "nrt_mi_free": 2})
    post = {"tsc": 1000, "thread_cycles": 990, "perf_ns": 2_000_000_000, "page_faults": 7, "ctx_switches": 4}
    post.update(
        {"cpu_user_s": 2.5, "cpu_system_s": 0.5, "nrt_alloc": 4, "nrt_free": 4, "nrt_mi_alloc": 5, "nrt_mi_free": 5}
    )
    delta = imm_latency.snapshot_delta(pre, post)
    assert delta["scheduled_fraction_cycles_over_tsc"] == pytest.approx(0.99)
    assert delta["wall_s"] == pytest.approx(2.0)
    assert delta["page_faults"] == 2
    assert delta["nrt_mi_alloc"] == 3
    args = imm_latency.parse_args(["--quick"])
    assert args.ticks < 1_000_000
    assert args.paced_seconds < 120.0
    assert args.composite_ticks < 1_000_000
    child = imm_latency.child_arguments(imm_latency.parse_args(["--gpu-lock-token", "abc"]))
    assert child[child.index("--gpu-lock-token") + 1] == "abc"
    assert "--composite-ticks" in child


def test_quiet_wait_must_reach_the_precondition() -> None:
    assert imm_latency.quiet_wait_passed(None)
    assert imm_latency.quiet_wait_passed({"quiet_reached": True})
    assert not imm_latency.quiet_wait_passed({"quiet_reached": False})


def test_blocked_quiet_report_keeps_final_source_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    initial = {"files": [{"path": "a.py", "sha256": "a" * 64}]}
    current = {"files": [{"path": "a.py", "sha256": "b" * 64}]}
    monkeypatch.setattr(imm_latency.cpu_sets, "source_manifest", lambda _reason: current)
    monkeypatch.setattr(imm_latency.cpu_sets, "compare_manifests", lambda before, after: {"changed": ["a.py"]})

    report = imm_latency.mark_blocked_nonquiet({"quiet_wait": {"quiet_reached": False}}, initial)

    assert report["status"] == "blocked_nonquiet"
    assert report["failed_phases"] == ["quiet_wait"]
    assert not report["cpu_quality"]["clean"]
    assert report["source_manifest_check_at_end"] == {"changed": ["a.py"]}
    assert "cpu" not in report
    assert report["finished_utc"]


def test_children_without_token_report_standalone() -> None:
    args = imm_latency.parse_args([])
    assert imm_latency.verify_parent_lock(args)["held_by_parent"] is False
