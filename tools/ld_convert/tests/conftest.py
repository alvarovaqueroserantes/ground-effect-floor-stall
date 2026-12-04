from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

SAMPLE_STINT = ("BRN", "20240229_HC", "stint_1")
SAMPLE_LD_REPO_PATH = (
    "data_sets/ks_barcelona-layout_gp/dallara_f317/20240229_HC/laps/"
    "ks_barcelona_&_dallara_f317_&_adrianremonda_&_stint_1.ld"
)


@pytest.fixture(scope="session")
def data_root() -> Path:
    env = os.environ.get("ADTFS_DATA_ROOT")
    return Path(env) if env else Path.home() / "adtfs-data"
