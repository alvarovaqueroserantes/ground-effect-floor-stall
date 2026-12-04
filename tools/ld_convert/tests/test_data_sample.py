"""Checks against the downloaded AssettoCorsaGym sample stint (skipped when the data are absent)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import SAMPLE_LD_REPO_PATH, SAMPLE_STINT
from ld_convert.audit import analyze_stint
from ld_convert.hf_dataset import local_path
from ld_convert.ld_reader import LdFile
from ld_convert.provenance import read_sidecar, verify_sidecar

pytestmark = pytest.mark.data


def sample_ld(data_root: Path) -> Path:
    path = local_path(data_root / "raw" / "acgym", SAMPLE_LD_REPO_PATH)
    if not path.exists():
        pytest.skip(f"sample stint not downloaded: {path}")
    return path


def sample_manifest(data_root: Path) -> Path:
    path = data_root / "processed" / "acgym" / "dallara_f317" / Path(*SAMPLE_STINT) / "channels.json"
    if not path.exists():
        pytest.skip(f"sample stint not converted: {path}")
    return path


def test_sample_download_is_verified_and_licensed(data_root: Path) -> None:
    path = sample_ld(data_root)
    assert verify_sidecar(path)
    record = read_sidecar(path)
    assert record.licence == "CC-BY-4.0"
    assert "LFS oid" in record.notes
    assert record.is_download
    assert record.final_host in {"us.aws.cdn.hf.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co"}
    assert not list((data_root / "raw" / "acgym").rglob("*.pkl"))


def test_sample_channels_are_consistent(data_root: Path) -> None:
    ld = LdFile(sample_ld(data_root))
    channels = ld.channels
    names = {c.name for c in channels}
    for required in (
        "Suspension Travel FL",
        "Suspension Travel RR",
        "CG Height",
        "Chassis Pitch Angle",
        "Chassis Roll Angle",
        "Tire Load FL",
        "Ground Speed",
        "CG Accel Vertical",
        "Car Coord Z",
    ):
        assert required in names
    durations = {round(c.sample_count / c.frequency_hz, 3) for c in channels}
    assert len(durations) == 1
    assert ld.header.vehicle_id == "dallara_f317"


def test_sample_manifest_matches_raw_file(data_root: Path) -> None:
    manifest = json.loads(sample_manifest(data_root).read_text(encoding="utf-8"))
    raw = read_sidecar(sample_ld(data_root))
    assert manifest["source"]["sha256"] == raw.sha256
    assert all(c["exported"] for c in manifest["channels"])


@pytest.mark.slow
def test_sample_axis_audit(data_root: Path) -> None:
    record = analyze_stint(sample_manifest(data_root))
    assert record["axes"]["vertical_axis"]["detected"] == "Car Coord Z"
    assert record["rates"]["effective_update_rate_hz"] == pytest.approx(50.0)
    assert record["axes"]["sign_tests"]["xy_heading_change_vs_right_minus_left_load_corr_1s"]["estimate"] > 0.9
    left_right = record["ride_height_dependence"]["left_equals_right"]
    assert left_right["front_equal_fraction_all_log_rows"] == 1.0
    assert left_right["rear_equal_fraction_all_log_rows"] == 1.0
