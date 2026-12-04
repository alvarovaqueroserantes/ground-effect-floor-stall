"""Test configuration for the lane ``regs`` audit spikes.

The audits are their own uv project with a lock file (``spikes/audits/pyproject.toml``, ``uv.lock``). Full run::

    uv run --project spikes/audits pytest spikes/audits/tests

In the main environment (``uv run pytest spikes/audits/tests``) the pure parsers and report helpers run as well; only
the tests that need ``httpx`` (the allowlist-enforcing client) skip with a visible reason, because ``httpx`` and
``pdfplumber`` are pinned in the audits lock, not in the main one.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

AUDITS_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = AUDITS_DIR.parents[1] / "src"
if str(AUDITS_DIR) not in sys.path:
    sys.path.insert(0, str(AUDITS_DIR))
if importlib.util.find_spec("adtfs") is None and SRC_DIR.is_dir():
    sys.path.insert(0, str(SRC_DIR))

MISSING = [name for name in ("pdfplumber", "httpx") if importlib.util.find_spec(name) is None]


def pytest_report_header(config: pytest.Config) -> str | None:
    if MISSING:
        return (
            f"spikes/audits: {', '.join(MISSING)} not installed in this environment; client tests skip "
            "(full run: uv run --project spikes/audits pytest spikes/audits/tests)"
        )
    return None


@pytest.fixture
def data_root_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ADTFS_DATA_ROOT at a temporary directory for tests that touch stored files."""
    root = tmp_path / "adtfs-data"
    root.mkdir()
    monkeypatch.setenv("ADTFS_DATA_ROOT", str(root))
    return root
