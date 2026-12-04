"""Store maintenance: licence relabelling, ledger and cache sidecars, ledger backfill (offline, synthetic files)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from adtfs_ingest import cli, schema, store_maintenance
from adtfs_ingest.cache_policy import HTTP_CACHE_NAME
from adtfs_ingest.provenance import sidecar_path, verify_sidecar, write_sidecar

BASE = "https://livetiming.formula1.com/static/2024/2024-06-23_Spanish_Grand_Prix/2024-06-22_Qualifying/"
SCHEDULE = "https://raw.githubusercontent.com/theOehrly/f1schedule/master/schedule_2024.json"
RACE = "https://livetiming.formula1.com/static/2024/x/2024-06-23_Race/SessionInfo.jsonStream"


def _cache(path: Path) -> Path:
    db = path / store_maintenance.HTTP_CACHE_FILE
    connection = sqlite3.connect(db)
    connection.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, value BLOB, expires INTEGER)")
    rows = [
        (SCHEDULE, "2026-09-14T08:11:04+00:00"),
        (BASE + "SessionInfo.jsonStream", "2026-09-14T08:11:05+00:00"),
        ("https://api.jolpi.ca/ergast/f1/2024/10/qualifying.json", "2026-09-14T08:11:06+00:00"),
        (BASE + "CarData.z.jsonStream", "2026-09-14T08:11:10+00:00"),
        (RACE, "2026-09-14T08:21:20+00:00"),
    ]
    for k, (url, created) in enumerate(rows):
        value = json.dumps({"url": url, "created_at": created, "status_code": 200, "_content": "e30="})
        connection.execute("INSERT INTO responses VALUES (?, ?, ?)", (f"k{k}", value.encode(), 0))
    connection.execute("INSERT INTO responses VALUES (?, ?, ?)", ("pickled", b"\x80\x04\x95not-json", 0))
    connection.commit()
    connection.close()
    return db


def _ledger(out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    record = {"record_type": "attempt", "status": "ok", "started_utc": "2026-09-14T08:19:41+00:00"}
    legacy = {"status": "ok", "started_utc": "2026-09-14T08:21:19+00:00"}  # written before record_type existed
    text = json.dumps(record) + "\n" + json.dumps(legacy) + "\n"
    (out_root / store_maintenance.ATTEMPTS_FILE).write_text(text, encoding="utf-8")


def test_cache_file_name_matches_the_cache_policy() -> None:
    assert f"{HTTP_CACHE_NAME}.sqlite" == store_maintenance.HTTP_CACHE_FILE


def test_scan_reads_json_values_only(tmp_path: Path) -> None:
    scan = store_maintenance.scan_http_cache(_cache(tmp_path))
    assert scan.n_rows == 6
    assert scan.n_not_json == 1
    hosts = [e.host for e in scan.entries][:3]
    assert hosts == ["raw.githubusercontent.com", "livetiming.formula1.com", "api.jolpi.ca"]
    assert all(e.status_code == 200 for e in scan.entries)


def test_backfill_records_prelegder_fetches_once(tmp_path: Path) -> None:
    db = _cache(tmp_path)
    out = tmp_path / "raw"
    _ledger(out)
    record = store_maintenance.backfill_unledgered_downloads(out, db)
    assert record is not None
    assert record["record_type"] == store_maintenance.BACKFILL_RECORD_TYPE
    assert record["event"] == "Spanish Grand Prix"
    assert record["session_code"] == "Q"
    assert record["http"]["network_requests"] == 4
    assert record["http"]["host_counts"] == {
        "api.jolpi.ca": 1,
        "livetiming.formula1.com": 2,
        "raw.githubusercontent.com": 1,
    }
    assert record["started_utc"] == "2026-09-14T08:11:04+00:00"
    assert record["finished_utc"] == "2026-09-14T08:11:10+00:00"
    assert "before the attempt ledger existed" in record["notes"]
    assert store_maintenance.backfill_unledgered_downloads(out, db) is None
    lines = (out / store_maintenance.ATTEMPTS_FILE).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3


def test_ledger_and_cache_sidecars(tmp_path: Path) -> None:
    db = _cache(tmp_path)
    out = tmp_path / "raw"
    _ledger(out)
    assert store_maintenance.refresh_store_sidecars(out, tmp_path) == {"ledger": True, "http_cache": True}
    ledger = json.loads(sidecar_path(out / store_maintenance.ATTEMPTS_FILE).read_text(encoding="utf-8"))
    cache = json.loads(sidecar_path(db).read_text(encoding="utf-8"))
    assert ledger["licence"] == schema.LICENCE_LABEL
    assert ledger["retrieved_utc"] == "2026-09-14T08:19:41+00:00"
    assert cache["licence"] == f"{schema.LICENCE_LABEL} AND {schema.JOLPICA_LICENCE_LABEL}"
    assert cache["retrieved_utc"] == "2026-09-14T08:11:04+00:00"
    assert "mutable" in cache["notes"]
    assert "telemetry-17" in cache["notes"]
    assert cache["research_only"] is True
    assert verify_sidecar(db)
    assert verify_sidecar(out / store_maintenance.ATTEMPTS_FILE)
    assert store_maintenance.refresh_store_sidecars(tmp_path / "none", tmp_path / "none") == {
        "ledger": False,
        "http_cache": False,
    }


def test_relabel_sidecars(tmp_path: Path) -> None:
    legacy = tmp_path / "car_01.parquet"
    legacy.write_bytes(b"PAR1")
    record = write_sidecar(legacy, source_url="u", retrieved_utc="2026-09-14T08:00:00+00:00", notes="native car")
    record["licence"] = "F1 data rights unclear - research only"
    record["notes"] = "native car"
    sidecar_path(legacy).write_text(json.dumps(record), encoding="utf-8")
    current = tmp_path / "pos_01.parquet"
    current.write_bytes(b"PAR1-pos")
    write_sidecar(current, source_url="u", retrieved_utc="2026-09-14T08:00:00+00:00", notes="native pos")
    counts = store_maintenance.relabel_sidecars(tmp_path)
    assert counts == {"sidecars": 2, "relabelled": 1, "already_current": 1}
    updated = json.loads(sidecar_path(legacy).read_text(encoding="utf-8"))
    assert updated["licence"] == schema.LICENCE_LABEL
    assert updated["notes"] == f"native car; licence note: {schema.LICENCE_NOTE}"
    assert updated["sha256"] == record["sha256"]
    assert verify_sidecar(legacy)

    updated["licence"] = "F1 data rights unclear - research only"
    sidecar_path(legacy).write_text(json.dumps(updated), encoding="utf-8")
    legacy.write_bytes(b"PAR1-changed")
    with pytest.raises(ValueError, match="changed"):
        store_maintenance.relabel_sidecars(tmp_path)


def test_cli_maintain_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _cache(tmp_path)
    out = tmp_path / "raw"
    _ledger(out)
    code = cli.main(["maintain-store", "--backfill-ledger", "--out", str(out), "--cache", str(tmp_path)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["backfill"]["started_utc"] == "2026-09-14T08:11:04+00:00"
    assert summary["sidecars"] == {"ledger": True, "http_cache": True}
