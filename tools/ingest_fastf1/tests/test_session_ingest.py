"""Session ingest helpers, provenance sidecars and CLI parsing (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from adtfs_ingest import cli, session_ingest
from adtfs_ingest.provenance import sidecar_path, verify_sidecar, write_sidecar
from fastf1.exceptions import RateLimitExceededError

PROVENANCE_RECORD_FIELDS = {
    "file_name",
    "source_url",
    "licence",
    "retrieved_utc",
    "sha256",
    "size_bytes",
    "research_only",
    "notes",
}  # adtfs.core.provenance.ProvenanceRecord


def test_sidecar_has_provenance_record_fields_and_detects_tampering(tmp_path: Path) -> None:
    data = tmp_path / "car_01.parquet"
    data.write_bytes(b"PAR1-fake")
    record = write_sidecar(
        data, source_url="https://livetiming.formula1.com/x", retrieved_utc="2026-09-14T08:00:00+00:00", notes="n"
    )
    stored = json.loads(sidecar_path(data).read_text(encoding="utf-8"))
    assert set(stored) >= PROVENANCE_RECORD_FIELDS
    assert stored == record
    assert stored["research_only"] is True
    assert stored["licence"] == "LicenseRef-F1-timing-data-rights-unclear"
    assert stored["notes"] == "n; licence note: F1 timing data rights unclear; research only (KB telemetry-17)"
    assert stored["source"] == "FastF1 3.8.3 / Formula 1 live timing"
    assert verify_sidecar(data)
    data.write_bytes(b"PAR1-changed")
    assert not verify_sidecar(data)


def test_slug_and_file_stems() -> None:
    assert session_ingest.slugify("Spa-Francorchamps Grand Prix") == "spa_francorchamps_grand_prix"
    assert session_ingest.driver_file_stem("car", "1") == "car_01"
    assert session_ingest.driver_file_stem("pos", "81") == "pos_81"


def test_refuses_to_write_inside_git_tree(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(session_ingest.IngestError, match="git working tree"):
        session_ingest.ensure_outside_git(tmp_path / "data" / "raw")


def test_invalid_session_code_fails_without_network(tmp_path: Path) -> None:
    record = session_ingest.ingest_session(2024, "Spanish Grand Prix", "FP1", tmp_path / "out", tmp_path / "cache")
    assert record.status == "failed"
    assert "unsupported session code" in record.error
    assert record.http["network_requests"] == 0
    session_ingest.append_attempt(tmp_path / "out", record)
    lines = (tmp_path / "out" / session_ingest.ATTEMPTS_FILE).read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["session_code"] == "FP1"


def test_rate_limit_is_recorded_and_stops_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise RateLimitExceededError("any API: 500 calls/h")

    monkeypatch.setattr(session_ingest, "ensure_cache", lambda _cache_dir: None)
    monkeypatch.setattr(session_ingest.fastf1, "get_session", refuse)
    attempts = session_ingest.ingest_with_fallback(
        2024, "Spanish Grand Prix", "Q", tmp_path / "out", tmp_path / "cache", fallback_season=2023, pause_s=0.0
    )
    assert [a.status for a in attempts] == ["rate_limited"]
    assert "500 calls/h" in attempts[0].error


def test_earliest_fetch_uses_session_pages() -> None:
    base = "https://livetiming.formula1.com/static/2024/x/"
    fetched = {
        base + "TimingData.jsonStream": "2026-09-14T08:11:10+00:00",
        base + "SessionInfo.jsonStream": "2026-09-14T08:11:02+00:00",
        "https://api.jolpi.ca/ergast/f1/2024.json": "2026-09-14T08:10:00+00:00",
    }
    assert session_ingest._earliest_fetch(fetched, base) == "2026-09-14T08:11:02+00:00"


def test_session_is_complete_checks_every_sidecar(tmp_path: Path) -> None:
    data = tmp_path / "laps.parquet"
    data.write_bytes(b"laps")
    record = write_sidecar(data, source_url="u", retrieved_utc="t", notes="")
    manifest = tmp_path / session_ingest.MANIFEST_FILE
    manifest.write_text(json.dumps({"status": "ok", "files": [{"file": data.name, "sha256": record["sha256"]}]}))
    assert not session_ingest.session_is_complete(tmp_path)  # manifest without sidecar
    write_sidecar(manifest, source_url="u", retrieved_utc="t", notes="")
    assert session_ingest.session_is_complete(tmp_path)
    data.write_bytes(b"tampered")
    assert not session_ingest.session_is_complete(tmp_path)


def test_g1_plan_covers_four_circuits() -> None:
    assert [entry.expected_location for entry in session_ingest.G1_PLAN] == [
        "Barcelona",
        "Spielberg",
        "Spa-Francorchamps",
        "Monza",
    ]


def test_cli_versions(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--versions"]) == 0
    versions = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert versions["fastf1"] == "3.8.3"
    assert int(versions["pandas"].split(".")[0]) < 3


def test_cli_parser_normalizes_session_code() -> None:
    args = cli.build_parser().parse_args(
        ["ingest", "--season", "2024", "--event", "Spanish Grand Prix", "--session", "q", "--out", "x"]
    )
    assert args.session == "Q"
    assert args.fallback_season is None
    plan = cli.build_parser().parse_args(["g1-plan"])
    assert plan.season == 2024
    assert plan.fallback_season == 2023
    assert plan.sessions == ["Q", "R"]
    maintain = cli.build_parser().parse_args(["maintain-store", "--relabel-sidecars", "--out", "x", "--cache", "y"])
    assert maintain.relabel_sidecars
    assert not maintain.backfill_ledger


def test_attempt_records_are_typed() -> None:
    record = session_ingest.AttemptRecord(requested_season=2024, season=2024, event="e", session_code="Q")
    assert record.record_type == "attempt"
    assert record.notes == ""
