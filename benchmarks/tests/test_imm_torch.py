"""Equivalence of the PyTorch tick with the numba worst-case tick (CPU float64 always; CUDA graph with ``gpu``)."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.spikes import imm_kernel as k
from benchmarks.spikes import imm_scenario as sc

torch = pytest.importorskip("torch")

TICKS = 150


@pytest.fixture(scope="module")
def reference() -> dict[str, object]:
    scenario = sc.build_scenario(n_rows=8192, laps=2)
    ks = sc.KernelState.allocate()
    ks.initialize(scenario.truth_x[-1], scenario.par)
    buf = np.zeros(4096, dtype=np.uint64)
    common = (scenario.par, scenario.geo, ks.vec, ks.mat, ks.piv, ks.cnt, ks.emit)
    row = k.run_timed(scenario.rows, 0, 3000, *ks.args(), *common, False, False, buf, 0)
    start = (ks.st.copy(), ks.p.copy(), ks.off.copy(), int(row))
    k.run_timed(scenario.rows, row, TICKS, *ks.args(), *common, True, False, buf, 0)
    return {
        "scenario": scenario,
        "start": start,
        "x": ks.st[: k.NX].copy(),
        "P": ks.p.copy(),
        "emit": ks.emit.copy(),
    }


def _assert_close(got: dict[str, np.ndarray], ref: dict[str, object], rtol: float) -> None:
    for key in ("x", "P", "emit"):
        expected = np.asarray(ref[key])
        scale = np.maximum(np.abs(expected), 1e-9)
        assert float(np.max(np.abs(got[key] - expected) / scale)) <= rtol, key


@pytest.mark.slow
def test_torch_cpu_float64_matches_numba(reference: dict[str, object]) -> None:
    from benchmarks.spikes.imm_torch import TorchTick

    scenario = reference["scenario"]
    assert isinstance(scenario, sc.Scenario)
    st0, p0, off0, row0 = reference["start"]  # type: ignore[misc]
    tick = TorchTick(scenario.par, scenario.geo, scenario.rows, "cpu", torch.float64)
    tick.load_state(st0, p0, off0, row0)
    with torch.no_grad():
        for _ in range(TICKS):
            tick.step()
    _assert_close(tick.state_numpy(), reference, rtol=1e-9)
    assert int(tick.row_idx.item()) == (row0 + TICKS) % scenario.rows.shape[0]


@pytest.mark.gpu
@pytest.mark.slow
def test_cuda_graph_float64_matches_numba(reference: dict[str, object]) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from benchmarks.spikes.gpu_guard import GpuLock, default_lock_path
    from benchmarks.spikes.imm_torch import TorchTick

    scenario = reference["scenario"]
    assert isinstance(scenario, sc.Scenario)
    st0, p0, off0, row0 = reference["start"]  # type: ignore[misc]
    with GpuLock(default_lock_path(), "latency-lane-tests", "pytest CUDA graph equivalence", poll_s=5.0):
        tick = TorchTick(scenario.par, scenario.geo, scenario.rows, "cuda:0", torch.float64)
        tick.load_state(st0, p0, off0, row0)
        side = torch.cuda.Stream()
        with torch.no_grad():
            with torch.cuda.stream(side):
                for _ in range(3):
                    tick.step()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                tick.step()
        tick.load_state(st0, p0, off0, row0)
        for _ in range(TICKS):
            graph.replay()
        torch.cuda.synchronize()
        _assert_close(tick.state_numpy(), reference, rtol=1e-9)


@pytest.mark.gpu
@pytest.mark.slow
def test_cuda_kernel_count_is_positive_and_stable(reference: dict[str, object]) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from benchmarks.spikes.gpu_guard import GpuLock, default_lock_path
    from benchmarks.spikes.imm_torch import TorchTick, count_cuda_kernels

    scenario = reference["scenario"]
    assert isinstance(scenario, sc.Scenario)
    st0, p0, off0, row0 = reference["start"]  # type: ignore[misc]
    with GpuLock(default_lock_path(), "latency-lane-tests", "pytest CUDA kernel count", poll_s=5.0):
        tick = TorchTick(scenario.par, scenario.geo, scenario.rows, "cuda:0", torch.float64)
        tick.load_state(st0, p0, off0, row0)
        first = count_cuda_kernels(tick, warmup_steps=1)
        second = count_cuda_kernels(tick, warmup_steps=0)
    assert first["cuda_kernel_launches"] > 100
    assert first["cuda_kernel_launches"] == second["cuda_kernel_launches"]  # branch-free: data independent
