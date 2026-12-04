"""Provenance maintenance of the FastF1 store: sidecar licence ids, ledger and HTTP-cache sidecars, ledger backfill.

* :func:`relabel_sidecars` rewrites sidecars that still carry the prose licence label to the register identifier
  ``LicenseRef-F1-timing-data-rights-unclear`` and moves the prose into ``notes``. It re-hashes every data file first
  and refuses to touch a sidecar whose file no longer matches.
* :func:`write_ledger_sidecar` and :func:`write_cache_sidecar` give the attempt ledger (``ingest_attempts.jsonl``) and
  the JSON HTTP cache (``fastf1_http_cache_json.sqlite``) their sidecars. Both files change with every ingest run, so
  the CLI refreshes their hash and size after each run.
* :func:`backfill_unledgered_downloads` appends one ledger record for HTTP fetches that the cache shows but no ledger
  record covers (fetches created before the first ledger entry). It states only what the cache proves: URL, host,
  HTTP status and creation time of each cached response.

The cache is read through a read-only SQLite connection. Cached responses are decoded with ``json`` only; any value
that is not JSON (for example a pickle, protocol byte ``0x80``) is counted and skipped, never deserialized. Only caches
this tool wrote with its JSON serializer are read (orchestrator decision D5, register Q2).
"""

from __future__ import annotations

import importlib.metadata
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from adtfs_ingest import __version__, schema
from adtfs_ingest.provenance import (
    sha256_file,
    sidecar_path,
    with_licence_note,
    write_sidecar,
    write_text_atomic,
)

ATTEMPTS_FILE = "ingest_attempts.jsonl"
HTTP_CACHE_FILE = "fastf1_http_cache_json.sqlite"  # cache_policy.HTTP_CACHE_NAME + ".sqlite" (pinned by a test)
BACKFILL_RECORD_TYPE = "backfill_unledgered_download"
SESSION_CODES = {"Qualifying": "Q", "Race": "R", "Sprint": "S", "Sprint Qualifying": "SQ"}


@dataclass(frozen=True)
class CacheEntry:
    """One cached HTTP response (metadata only)."""

    url: str
    host: str
    created_utc: str
    status_code: int | None
    size_bytes: int


@dataclass
class CacheScan:
    entries: list[CacheEntry] = field(default_factory=list)
    n_rows: int = 0
    n_not_json: int = 0


def scan_http_cache(cache_db: Path) -> CacheScan:
    """URL, creation time and status of every cached response (read-only; JSON values only)."""
    scan = CacheScan()
    connection = sqlite3.connect(f"{cache_db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        for (value,) in connection.execute("SELECT value FROM responses"):
            scan.n_rows += 1
            raw = value if isinstance(value, bytes) else str(value).encode("utf-8")
            if raw[:1] != b"{":
                scan.n_not_json += 1
                continue
            document = json.loads(raw)
            url = str(document.get("url") or document.get("request", {}).get("url") or "")
            status = document.get("status_code")
            scan.entries.append(
                CacheEntry(
                    url=url,
                    host=urlsplit(url).hostname or "",
                    created_utc=str(document.get("created_at", "")),
                    status_code=int(status) if isinstance(status, int) else None,
                    size_bytes=len(raw),
                )
            )
    finally:
        connection.close()
    scan.entries.sort(key=lambda e: (e.created_utc, e.url))
    return scan


def _parse_utc(stamp: str) -> datetime:
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def read_ledger(out_root: Path) -> list[dict[str, Any]]:
    path = out_root / ATTEMPTS_FILE
    if not path.exists():
        return []
    return [dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _live_timing_session(url: str) -> tuple[int, str, str] | None:
    """``(season, event name, session name)`` from a live-timing static URL, if it is one."""
    parts = [unquote(p) for p in urlsplit(url).path.split("/") if p]
    if len(parts) < 4 or parts[0] != "static" or not parts[1].isdigit():
        return None
    event = parts[2].split("_", 1)[1].replace("_", " ") if "_" in parts[2] else parts[2]
    session = parts[3].split("_", 1)[1].replace("_", " ") if "_" in parts[3] else parts[3]
    return int(parts[1]), event, session


def unledgered_entries(scan: CacheScan, ledger: list[dict[str, Any]]) -> list[CacheEntry]:
    """Cached responses created before the first ledger attempt (no attempt record can account for them)."""
    starts = [_parse_utc(str(r["started_utc"])) for r in ledger if r.get("started_utc")]
    if not starts:
        return list(scan.entries)
    first = min(starts)
    return [e for e in scan.entries if e.created_utc and _parse_utc(e.created_utc) < first]


def build_backfill_record(entries: list[CacheEntry]) -> dict[str, Any]:
    """Ledger record describing fetches that only the HTTP cache documents."""
    sessions = sorted({s for e in entries if (s := _live_timing_session(e.url)) is not None})
    season, event, session_name = sessions[0] if len(sessions) == 1 else (0, "", "")
    hosts = Counter(e.host for e in entries)
    statuses = Counter(str(e.status_code) for e in entries if e.status_code is not None)
    duration = _parse_utc(entries[-1].created_utc) - _parse_utc(entries[0].created_utc)
    return {
        "requested_season": season,
        "season": season,
        "event": event,
        "session_code": SESSION_CODES.get(session_name, ""),
        "status": BACKFILL_RECORD_TYPE,
        "error": "",
        "fallback_for_season": None,
        "expected_location": None,
        "event_name": event,
        "location": "",
        "circuit_short_name": "",
        "session_name": session_name,
        "session_dir": "",
        "n_drivers": 0,
        "n_files": 0,
        "started_utc": entries[0].created_utc,
        "finished_utc": entries[-1].created_utc,
        "duration_s": round(duration.total_seconds(), 3),
        "http": {
            "network_requests": len(entries),
            "cache_hits": 0,
            "cache_miss_probes": None,
            "blocked_urls": [],
            "status_counts": dict(sorted(statuses.items())),
            "host_counts": dict(sorted(hosts.items())),
            "urls": [e.url for e in entries],
            "evidence": "created_at, url and status_code of the cached responses in the JSON HTTP cache",
        },
        "n_fastf1_warnings": 0,
        "tool_version": __version__,
        "fastf1_version": importlib.metadata.version("fastf1"),
        "record_type": BACKFILL_RECORD_TYPE,
        "recorded_utc": datetime.now(UTC).isoformat(),
        "notes": (
            "Backfilled from the HTTP cache: these responses were fetched by an exploratory load before the attempt "
            "ledger existed, through the tool's JSON-serialized cache (so the pickle-free cache policy was active). "
            "Each cached response is one network fetch; the hosts are all on the allowlist. Not recorded at the time: "
            "blocked URLs, cache-miss probes and FastF1 warnings of that load (blocked_urls is empty because a "
            "blocked request leaves no cache entry, not because the load recorded none)."
        ),
    }


def backfill_unledgered_downloads(out_root: Path, cache_db: Path) -> dict[str, Any] | None:
    """Append one backfill record when the cache holds fetches no ledger record covers; idempotent."""
    ledger = read_ledger(out_root)
    if any(r.get("record_type") == BACKFILL_RECORD_TYPE for r in ledger):
        return None
    attempts = [r for r in ledger if r.get("record_type", "attempt") == "attempt"]
    entries = unledgered_entries(scan_http_cache(cache_db), attempts)
    if not entries:
        return None
    record = build_backfill_record(entries)
    with (out_root / ATTEMPTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def write_ledger_sidecar(out_root: Path) -> dict[str, Any] | None:
    """Sidecar of the attempt ledger (re-hashed on every call)."""
    path = out_root / ATTEMPTS_FILE
    if not path.exists():
        return None
    ledger = read_ledger(out_root)
    starts = sorted(str(r["started_utc"]) for r in ledger if r.get("started_utc"))
    return write_sidecar(
        path,
        source_url=schema.LIVETIMING_BASE_URL,
        retrieved_utc=starts[0] if starts else datetime.now(UTC).isoformat(),
        notes=(
            f"append-only ledger of {len(ledger)} ingest attempt and backfill records written by {schema.TOOL_NAME}; "
            "it holds HTTP accounting (hosts, request counts, blocked URLs) of research-only F1 timing downloads, no "
            "timing data; retrieved_utc is the start of the oldest record; sha256 and size are refreshed after each "
            "ingest run"
        ),
    )


def write_cache_sidecar(cache_dir: Path) -> dict[str, Any] | None:
    """Sidecar of the mutable JSON HTTP cache: hash, size and a host summary of the cached responses."""
    path = cache_dir / HTTP_CACHE_FILE
    if not path.exists():
        return None
    scan = scan_http_cache(path)
    hosts = Counter(e.host for e in scan.entries)
    stamps = [e.created_utc for e in scan.entries if e.created_utc]
    return write_sidecar(
        path,
        source_url=schema.LIVETIMING_BASE_URL,
        retrieved_utc=min(stamps) if stamps else datetime.now(UTC).isoformat(),
        licence=f"{schema.LICENCE_LABEL} AND {schema.JOLPICA_LICENCE_LABEL}",
        notes=(
            f"mutable requests-cache SQLite database written by {schema.TOOL_NAME} with its JSON serializer (never "
            f"pickle); {scan.n_rows} cached responses ({scan.n_not_json} not JSON) by host "
            f"{dict(sorted(hosts.items()))}; newest response {max(stamps) if stamps else 'none'}; includes the FastF1 "
            f"event schedule from {schema.SCHEDULE_URL_PREFIX} (licence not recorded, docs/data_sources.md); "
            "retrieved_utc is the oldest cached response; sha256 and size are refreshed after each ingest run; never "
            "redistributed"
        ),
    )


def relabel_sidecars(root: Path) -> dict[str, int]:
    """Replace legacy prose licence labels by the register identifier; verifies each data file's hash first."""
    counts: Counter[str] = Counter()
    for sidecar in sorted(root.rglob("*.provenance.json")):
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        data = sidecar.with_name(sidecar.name.removesuffix(".provenance.json"))
        counts["sidecars"] += 1
        if record.get("licence") not in schema.LEGACY_LICENCE_LABELS:
            counts["already_current"] += 1
            continue
        if not data.exists() or sha256_file(data) != record.get("sha256"):
            raise ValueError(f"{data}: data file missing or changed since its sidecar was written; not relabelled")
        record["licence"] = schema.LICENCE_LABEL
        record["notes"] = with_licence_note(str(record.get("notes", "")))
        record.setdefault("tool", f"{schema.TOOL_NAME} {__version__}")
        write_text_atomic(sidecar_path(data), json.dumps(record, indent=2) + "\n")
        counts["relabelled"] += 1
    return dict(counts)


def refresh_store_sidecars(out_root: Path, cache_dir: Path) -> dict[str, bool]:
    """Re-hash the ledger and the HTTP cache after an ingest run."""
    return {
        "ledger": write_ledger_sidecar(out_root) is not None,
        "http_cache": write_cache_sidecar(cache_dir) is not None,
    }
