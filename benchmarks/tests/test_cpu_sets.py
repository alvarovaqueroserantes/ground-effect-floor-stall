"""Tests for the CPU-set parser, classification and machine-state helpers."""

from __future__ import annotations

import struct
import sys

import pytest

from benchmarks import cpu_sets

WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="Windows API")


def _record(lp: int, core: int, llc: int, efficiency: int, *, flags: int = 0, scheduling_class: int = 0) -> bytes:
    body = struct.pack("<IHBBBBBBIQ", 256 + lp, 0, lp, core, llc, 0, efficiency, flags, scheduling_class, 0)
    return struct.pack("<II", 8 + len(body), cpu_sets.CPU_SET_INFORMATION_TYPE) + body


def test_parse_cpu_set_buffer_walks_records_and_decodes_flags() -> None:
    data = _record(0, 0, 0, 1, flags=0b1010, scheduling_class=3) + _record(1, 0, 0, 1) + _record(2, 2, 8, 0, flags=1)
    records = cpu_sets.parse_cpu_set_buffer(data)
    assert [r.logical_processor_index for r in records] == [0, 1, 2]
    assert records[0].allocated
    assert records[0].realtime
    assert not records[0].parked
    assert records[0].scheduling_class == 3
    assert records[2].parked
    assert records[2].last_level_cache_index == 8
    assert records[2].efficiency_class == 0


def test_parse_cpu_set_buffer_skips_other_types_and_rejects_truncation() -> None:
    other = struct.pack("<II", 16, 7) + b"\x00" * 8
    records = cpu_sets.parse_cpu_set_buffer(other + _record(5, 4, 0, 1))
    assert [r.logical_processor_index for r in records] == [5]
    with pytest.raises(ValueError, match="truncated"):
        cpu_sets.parse_cpu_set_buffer(_record(0, 0, 0, 1)[:-4])


def test_classify_hybrid_machine() -> None:
    data = b"".join(
        [
            _record(0, 0, 0, 1),
            _record(1, 0, 0, 1),
            _record(2, 2, 0, 1),
            _record(3, 2, 0, 1),
            _record(4, 4, 8, 0),
            _record(5, 4, 8, 0),
        ]
    )
    result = cpu_sets.classify_logical_processors(cpu_sets.parse_cpu_set_buffer(data), benchmark_lp=2)
    assert result["logical_processors_by_label"] == {"zen5": [0, 1, 2, 3], "zen5c": [4, 5]}
    assert result["benchmark_lp_is_zen5"]
    assert result["benchmark_lp_smt_siblings"] == [3]
    assert result["zen5_and_zen5c_on_separate_llc"]
    assert result["physical_core_count_by_label"] == {"zen5": 2, "zen5c": 1}


def test_classify_flags_non_performance_benchmark_lp() -> None:
    data = _record(0, 0, 0, 1) + _record(1, 1, 8, 0)
    result = cpu_sets.classify_logical_processors(cpu_sets.parse_cpu_set_buffer(data), benchmark_lp=1)
    assert result["benchmark_lp_label"] == "zen5c"
    assert not result["benchmark_lp_is_zen5"]


def test_classify_homogeneous_machine_is_not_zen5() -> None:
    data = _record(0, 0, 0, 0) + _record(1, 0, 0, 0)
    result = cpu_sets.classify_logical_processors(cpu_sets.parse_cpu_set_buffer(data), benchmark_lp=0)
    assert result["labels"] == {"0": "homogeneous"}
    assert not result["benchmark_lp_is_zen5"]


def test_parse_powercfg_output_localized() -> None:
    text = "GUID de plan de energía: 381b4222-f694-41f0-9685-ff5bb260df2e  (Equilibrado)\n"
    parsed = cpu_sets.parse_powercfg_active_scheme(text)
    assert parsed["guid"] == "381b4222-f694-41f0-9685-ff5bb260df2e"
    assert parsed["name"] == "Balanced"
    assert parsed["name_localized"] == "Equilibrado"
    assert cpu_sets.parse_powercfg_active_scheme("no guid here")["guid"] is None


def test_interpret_hwschmode_and_wddm_caps() -> None:
    assert cpu_sets.interpret_hwschmode(None).startswith("absent")
    assert "on" in cpu_sets.interpret_hwschmode(2)
    assert "off" in cpu_sets.interpret_hwschmode(1)
    assert "unrecognised" in cpu_sets.interpret_hwschmode(7)
    caps = cpu_sets.decode_wddm27_caps(0b1011)
    assert caps["hw_sch_supported"]
    assert caps["hw_sch_enabled"]
    assert not caps["hw_sch_enabled_by_default"]
    assert caps["reserved_bits_zero"]
    assert not cpu_sets.decode_wddm27_caps(1 << 8)["reserved_bits_zero"]


def test_decode_clock_event_reasons() -> None:
    assert cpu_sets.decode_clock_event_reasons(0) == []
    assert cpu_sets.decode_clock_event_reasons(0x4 | 0x40) == ["SwPowerCap", "HwThermalSlowdown"]
    assert cpu_sets.decode_clock_event_reasons(0x1000)[-1] == "unknown_bits_0x1000"


@WINDOWS_ONLY
def test_live_queries_are_consistent() -> None:
    records = cpu_sets.query_cpu_sets()
    lps = [r.logical_processor_index for r in records]
    assert len(lps) == len(set(lps)) > 0
    timer = cpu_sets.timer_resolution()
    assert timer["nt_timer_resolution"]["finest_100ns"] <= timer["nt_timer_resolution"]["coarsest_100ns"]
    assert cpu_sets.power_status()["ac_line_status"] in {"online", "offline", "unknown"}
    assert cpu_sets.hags_registry()["value_name"] == "HwSchMode"
