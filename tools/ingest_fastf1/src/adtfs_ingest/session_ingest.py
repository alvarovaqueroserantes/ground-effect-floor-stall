"""Ingest FastF1 sessions into the AD-TFS raw store using native streams only.

Per session the tool writes, under ``<out>/<season>/<event_slug>/<session_slug>/``:

* ``car_<NN>.parquet`` and ``pos_<NN>.parquet`` per driver (``Session.car_data`` / ``Session.pos_data``);
* ``laps.parquet`` (``Session.laps``);
* ``session_manifest.json`` with the ingest statistics;
* a ``*.provenance.json`` sidecar next to every file.

Each attempt (success, skip or failure) is appended to ``<out>/ingest_attempts.jsonl``. ``get_telemetry``,
``merge_channels`` and ``resample_channels`` are never called (CLAUDE.md, telemetry-05, telemetry-11).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fastf1
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastf1 import _api as ff1_api
from fastf1.exceptions import RateLimitExceededError

from adtfs_ingest import __version__, schema
from adtfs_ingest.cache_policy import LEDGER, configure_cache, count_pickle_files
from adtfs_ingest.provenance import verify_sidecar, write_sidecar, write_text_atomic
from adtfs_ingest.raw_streams import decode_car_records, decode_pos_records
from adtfs_ingest.transform import build_car_table, build_laps_table, build_pos_table

SESSION_CODES: dict[str, str] = {"Q": "Qualifying", "R": "Race"}
LOAD_KWARGS: dict[str, bool] = {"laps": True, "telemetry": True, "weather": False, "messages": True}
ATTEMPTS_FILE = "ingest_attempts.jsonl"
MANIFEST_FILE = "session_manifest.json"
MAX_WARNINGS_KEPT = 200

_logger = logging.getLogger("adtfs_ingest")
_configured_cache: dict[str, Path] = {}


class IngestError(RuntimeError):
    """A session could not be ingested (missing data, unexpected event resolution, ...)."""


@dataclass(frozen=True)
class PlanEntry:
    """One event of an ingest plan with the location FastF1 must resolve it to."""

    event: str
    expected_location: str
    circuit_label: str


G1_PLAN: tuple[PlanEntry, ...] = (
    PlanEntry("Spanish Grand Prix", "Barcelona", "Circuit de Barcelona-Catalunya"),
    PlanEntry("Austrian Grand Prix", "Spielberg", "Red Bull Ring"),
    PlanEntry("Belgian Grand Prix", "Spa-Francorchamps", "Circuit de Spa-Francorchamps"),
    PlanEntry("Italian Grand Prix", "Monza", "Autodromo Nazionale Monza"),
)
"""Milestone M1 / gate G1 plan: 2024 Qualifying and Race at four circuits, 2023 as fallback."""


@dataclass
class AttemptRecord:
    """Outcome of one ingest attempt, appended to ``ingest_attempts.jsonl``."""

    requested_season: int
    season: int
    event: str
    session_code: str
    status: str = "failed"
    error: str = ""
    fallback_for_season: int | None = None
    expected_location: str | None = None
    event_name: str = ""
    location: str = ""
    circuit_short_name: str = ""
    session_name: str = ""
    session_dir: str = ""
    n_drivers: int = 0
    n_files: int = 0
    started_utc: str = ""
    finished_utc: str = ""
    duration_s: float = 0.0
    http: dict[str, Any] = field(default_factory=dict)
    n_fastf1_warnings: int = 0
    tool_version: str = __version__
    fastf1_version: str = str(fastf1.__version__)
    record_type: str = "attempt"
    notes: str = ""


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(f"{record.levelname} {record.name}: {record.getMessage()}")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def driver_file_stem(kind: str, driver_number: str) -> str:
    return f"{kind}_{driver_number:0>2}"


def default_data_root() -> Path:
    env = os.environ.get("ADTFS_DATA_ROOT")
    return Path(env) if env else Path.home() / "adtfs-data"


def ensure_outside_git(path: Path) -> None:
    """Refuse to write data inside a git working tree (data never goes into git)."""
    resolved = path.resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            raise IngestError(f"refusing to write data inside the git working tree {parent}")


def ensure_cache(cache_dir: Path) -> None:
    """Configure the pickle-free cache once per process."""
    current = _configured_cache.get("dir")
    if current is None:
        configure_cache(cache_dir)
        _configured_cache["dir"] = cache_dir
    elif current != cache_dir:
        raise IngestError(f"cache already configured at {current}; one cache per process")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _session_base_url(api_path: str) -> str:
    return schema.LIVETIMING_BASE_URL + api_path


def _write_parquet(table: pa.Table, path: Path, schema_id: str, meta: dict[str, Any]) -> None:
    table = table.replace_schema_metadata(
        {schema.META_SCHEMA_KEY: schema_id.encode(), schema.META_INGEST_KEY: json.dumps(meta).encode()}
    )
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def session_is_complete(session_dir: Path) -> bool:
    """True when a previous run left an ``ok`` manifest whose files all match their sidecars."""
    manifest_path = session_dir / MANIFEST_FILE
    if not manifest_path.exists() or not verify_sidecar(manifest_path):
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "ok":
        return False
    return all(verify_sidecar(session_dir / entry["file"]) for entry in manifest.get("files", []))


def _driver_info(session: Any) -> dict[str, dict[str, str]]:
    info: dict[str, dict[str, str]] = {}
    try:
        results = session.results
        for _, row in results.iterrows():
            number = str(row.get("DriverNumber", ""))
            info[number] = {
                "abbreviation": str(row.get("Abbreviation", "")),
                "team": str(row.get("TeamName", "")),
            }
    except Exception as exc:
        _logger.warning("driver results unavailable: %r", exc)
    return info


def _earliest_fetch(fetched: dict[str, str], base_url: str) -> str:
    """Earliest HTTP fetch time among the pages of one session (ISO strings sort chronologically in UTC)."""
    stamps = sorted(stamp for url, stamp in fetched.items() if url.startswith(base_url))
    return stamps[0] if stamps else _now()


def _export_session(session: Any, season: int, session_code: str, tmp_dir: Path) -> dict[str, Any]:
    """Write all Parquet files, sidecars and the manifest for a loaded session into ``tmp_dir``."""
    api_path = str(session.api_path)
    base_url = _session_base_url(api_path)
    car_url = base_url + ff1_api.pages["car_data"]
    pos_url = base_url + ff1_api.pages["position"]
    laps = session.laps
    car_data = session.car_data
    pos_data = session.pos_data
    if len(laps) == 0:
        raise IngestError("session has no laps")
    if not car_data or not pos_data:
        raise IngestError("session has no car or position data")

    car_records = ff1_api.fetch_page(api_path, "car_data")
    pos_records = ff1_api.fetch_page(api_path, "position")
    if car_records is None or pos_records is None:
        raise IngestError("raw car/position stream could not be fetched from the HTTP cache")
    raw_car, car_decode = decode_car_records(car_records)
    raw_pos, pos_decode = decode_pos_records(pos_records)

    event = session.event
    circuit = dict(session.session_info.get("Meeting", {}).get("Circuit", {}))
    drivers = _driver_info(session)
    common = {
        "season": season,
        "event_name": str(event["EventName"]),
        "location": str(event["Location"]),
        "country": str(event["Country"]),
        "circuit_short_name": str(circuit.get("ShortName", "")),
        "circuit_key": circuit.get("Key"),
        "session_name": str(session.name),
        "session_code": session_code,
        "api_path": api_path,
        "fastf1_version": str(fastf1.__version__),
        "tool_version": __version__,
    }
    fetched = LEDGER.fetched_utc
    files: list[dict[str, Any]] = []
    per_driver: dict[str, dict[str, Any]] = {}

    def finish(path: Path, kind: str, driver: str | None, source_url: str, notes: str) -> None:
        retrieved = fetched.get(source_url) or _earliest_fetch(fetched, base_url)
        record = write_sidecar(path, source_url=source_url, retrieved_utc=retrieved, notes=notes)
        files.append(
            {
                "file": path.name,
                "kind": kind,
                "driver_number": driver,
                "sha256": record["sha256"],
                "size_bytes": record["size_bytes"],
            }
        )

    for drv in session.drivers:
        abbreviation = drivers.get(drv, {}).get("abbreviation", "")
        entry: dict[str, Any] = {"abbreviation": abbreviation, "team": drivers.get(drv, {}).get("team", "")}
        if drv in car_data:
            table, stats = build_car_table(car_data[drv], raw_car.get(drv))
            path = tmp_dir / f"{driver_file_stem('car', drv)}.parquet"
            meta = {**common, "schema": schema.CAR_SCHEMA_ID, "driver_number": drv, "driver": abbreviation}
            _write_parquet(table, path, schema.CAR_SCHEMA_ID, {**meta, "source_url": car_url, "stats": stats})
            finish(path, "car", drv, car_url, f"native car stream of driver {drv}; FastF1 Session.car_data")
            entry["car"] = stats
        if drv in pos_data:
            table, stats = build_pos_table(pos_data[drv], raw_pos.get(drv))
            path = tmp_dir / f"{driver_file_stem('pos', drv)}.parquet"
            meta = {**common, "schema": schema.POS_SCHEMA_ID, "driver_number": drv, "driver": abbreviation}
            _write_parquet(table, path, schema.POS_SCHEMA_ID, {**meta, "source_url": pos_url, "stats": stats})
            finish(path, "pos", drv, pos_url, f"native position stream of driver {drv}; FastF1 Session.pos_data")
            entry["pos"] = stats
        per_driver[drv] = entry

    laps_table, laps_stats = build_laps_table(pd.DataFrame(laps))
    laps_path = tmp_dir / "laps.parquet"
    laps_url = base_url
    _write_parquet(
        laps_table,
        laps_path,
        schema.LAPS_SCHEMA_ID,
        {**common, "schema": schema.LAPS_SCHEMA_ID, "source_url": laps_url, "stats": laps_stats},
    )
    finish(
        laps_path,
        "laps",
        None,
        laps_url,
        "FastF1 Session.laps (TimingData, TimingAppData, TrackStatus, SessionStatus, RaceControlMessages, "
        "LapCount, DriverList pages)",
    )

    manifest: dict[str, Any] = {
        "schema": schema.MANIFEST_SCHEMA_ID,
        "status": "ok",
        **common,
        "official_event_name": str(event.get("OfficialEventName", "")),
        "round_number": int(event["RoundNumber"]),
        "t0_date_utc": pd.Timestamp(session.t0_date).tz_localize("UTC").isoformat(),
        "session_start_local": str(session.session_info.get("StartDate", "")),
        "gmt_offset": str(session.session_info.get("GmtOffset", "")),
        "load_kwargs": LOAD_KWARGS,
        "drivers": session.drivers,
        "per_driver": per_driver,
        "laps": laps_stats,
        "raw_decode": {"car": car_decode.as_dict(), "pos": pos_decode.as_dict()},
        "files": files,
        "generated_utc": _now(),
    }
    return manifest


def ingest_session(
    season: int,
    event: str,
    session_code: str,
    out_root: Path,
    cache_dir: Path,
    *,
    expected_location: str | None = None,
    fallback_for_season: int | None = None,
    force: bool = False,
) -> AttemptRecord:
    """Load one session with FastF1 and export it; failures are returned as records, never raised."""
    code = session_code.upper()
    record = AttemptRecord(
        requested_season=fallback_for_season if fallback_for_season is not None else season,
        season=season,
        event=event,
        session_code=code,
        fallback_for_season=fallback_for_season,
        expected_location=expected_location,
        started_utc=_now(),
    )
    t_start = time.perf_counter()
    capture = _LogCapture()
    ff1_logger = logging.getLogger("fastf1")
    ff1_logger.addHandler(capture)
    LEDGER.reset()
    tmp_dir: Path | None = None
    try:
        if code not in SESSION_CODES:
            raise IngestError(f"unsupported session code {session_code!r}; expected one of {sorted(SESSION_CODES)}")
        ensure_outside_git(out_root)
        ensure_cache(cache_dir)
        session = fastf1.get_session(season, event, code)
        record.event_name = str(session.event["EventName"])
        record.location = str(session.event["Location"])
        record.session_name = str(session.name)
        if expected_location is not None and record.location != expected_location:
            raise IngestError(
                f"event {event!r} resolved to location {record.location!r}, expected {expected_location!r}"
            )
        session_dir = out_root / str(season) / slugify(record.event_name) / slugify(record.session_name)
        record.session_dir = str(session_dir)
        if not force and session_is_complete(session_dir):
            manifest = json.loads((session_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
            record.status = "skipped_existing"
            record.circuit_short_name = str(manifest.get("circuit_short_name", ""))
            record.n_drivers = len(manifest.get("drivers", []))
            record.n_files = len(manifest.get("files", [])) + 1  # data files plus the manifest itself
            return record
        session.load(**LOAD_KWARGS)
        tmp_dir = session_dir.with_name(session_dir.name + ".partial")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        manifest = _export_session(session, season, code, tmp_dir)
        manifest["http"] = LEDGER.snapshot()
        manifest["cache_pickle_files"] = count_pickle_files(cache_dir)
        manifest["fastf1_warnings"] = capture.messages[:MAX_WARNINGS_KEPT]
        manifest["n_fastf1_warnings"] = len(capture.messages)
        manifest["requested_season"] = record.requested_season
        manifest["fallback_for_season"] = fallback_for_season
        manifest_path = tmp_dir / MANIFEST_FILE
        write_text_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
        write_sidecar(
            manifest_path,
            source_url=_session_base_url(str(session.api_path)),
            retrieved_utc=_now(),
            notes="ingest manifest generated by adtfs-ingest-fastf1 (derived metadata, no third-party content)",
        )
        if session_dir.exists():
            shutil.rmtree(session_dir)
        os.replace(tmp_dir, session_dir)
        tmp_dir = None
        record.status = "ok"
        record.circuit_short_name = str(manifest["circuit_short_name"])
        record.n_drivers = len(manifest["drivers"])
        record.n_files = len(manifest["files"]) + 1
    except RateLimitExceededError as exc:  # respect FastF1's hard limits: record and stop, never retry
        record.status = "rate_limited"
        record.error = f"{type(exc).__name__}: {exc}"
    except (Exception, SystemExit) as exc:  # FastF1 calls exit() on some cache failures
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        _logger.debug("ingest failure traceback:\n%s", traceback.format_exc())
    finally:
        ff1_logger.removeHandler(capture)
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        record.http = LEDGER.snapshot()
        record.n_fastf1_warnings = len(capture.messages)
        record.finished_utc = _now()
        record.duration_s = round(time.perf_counter() - t_start, 3)
    return record


def append_attempt(out_root: Path, record: AttemptRecord) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / ATTEMPTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record)) + "\n")


def ingest_with_fallback(
    season: int,
    event: str,
    session_code: str,
    out_root: Path,
    cache_dir: Path,
    *,
    fallback_season: int | None,
    expected_location: str | None = None,
    force: bool = False,
    pause_s: float = 5.0,
) -> list[AttemptRecord]:
    """Ingest ``season``; if it fails and ``fallback_season`` is given, try that season and record both attempts."""
    first = ingest_session(
        season, event, session_code, out_root, cache_dir, expected_location=expected_location, force=force
    )
    append_attempt(out_root, first)
    attempts = [first]
    if first.status == "failed" and fallback_season is not None and fallback_season != season:
        time.sleep(pause_s)
        second = ingest_session(
            fallback_season,
            event,
            session_code,
            out_root,
            cache_dir,
            expected_location=expected_location,
            fallback_for_season=season,
            force=force,
        )
        append_attempt(out_root, second)
        attempts.append(second)
    return attempts


def run_plan(
    plan: tuple[PlanEntry, ...],
    season: int,
    session_codes: list[str],
    out_root: Path,
    cache_dir: Path,
    *,
    fallback_season: int | None,
    force: bool = False,
    pause_s: float = 5.0,
) -> list[AttemptRecord]:
    """Run an ingest plan sequentially (one process, so FastF1's rate limiter state is shared)."""
    attempts: list[AttemptRecord] = []
    for entry in plan:
        for code in session_codes:
            batch = ingest_with_fallback(
                season,
                entry.event,
                code,
                out_root,
                cache_dir,
                fallback_season=fallback_season,
                expected_location=entry.expected_location,
                force=force,
                pause_s=pause_s,
            )
            attempts.extend(batch)
            for attempt in batch:
                print(json.dumps(_summary(attempt)), file=sys.stdout, flush=True)
            if any(a.status == "rate_limited" for a in batch):
                return attempts  # stop the whole plan; rerun later (completed sessions are skipped)
            if any(a.status == "ok" for a in batch):
                time.sleep(pause_s)
    return attempts


def _summary(record: AttemptRecord) -> dict[str, Any]:
    return {
        "season": record.season,
        "event": record.event_name or record.event,
        "session": record.session_name or record.session_code,
        "status": record.status,
        "error": record.error,
        "drivers": record.n_drivers,
        "files": record.n_files,
        "network_requests": record.http.get("network_requests"),
        "cache_hits": record.http.get("cache_hits"),
        "blocked": len(record.http.get("blocked_urls", [])),
        "duration_s": record.duration_s,
    }
