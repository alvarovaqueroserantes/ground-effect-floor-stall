"""Pytest configuration for the CFD smoke-test lane: import path and the exclusive GPU lock for GPU tests."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

LANE_DIR = Path(__file__).resolve().parent
if str(LANE_DIR) not in sys.path:
    sys.path.insert(0, str(LANE_DIR))


@pytest.fixture
def gpu_lock() -> Iterator[None]:
    """Hold ``ADTFS_DATA_ROOT/.gpu.lock`` for the duration of a GPU test (CLAUDE.md: one GPU job at a time)."""
    from cfd_smoke.gpu_guard import GpuLock

    from adtfs.core.config import get_settings

    lock = GpuLock(get_settings().gpu_lock_path, owner="cfd_smoke-tests", purpose="pytest GPU test", poll_s=5.0)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
