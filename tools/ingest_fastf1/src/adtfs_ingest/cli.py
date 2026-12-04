"""Command-line entry point of the isolated FastF1 ingestion tool.

Examples::

    adtfs-ingest-fastf1 --versions
    adtfs-ingest-fastf1 ingest --season 2024 --event "Spanish Grand Prix" --session Q \
        --out ~/adtfs-data/raw/fastf1
    adtfs-ingest-fastf1 g1-plan --season 2024 --fallback-season 2023
    adtfs-ingest-fastf1 maintain-store --relabel-sidecars --backfill-ledger

After every ingest command the ledger and HTTP-cache sidecars are re-hashed (both files change with each run).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _default_root() -> Path:
    from adtfs_ingest.session_ingest import default_data_root

    return default_data_root()


def _print_versions() -> int:
    import fastf1
    import numpy
    import pandas
    import pyarrow

    from adtfs_ingest import __version__

    print(
        json.dumps(
            {
                "adtfs_ingest": __version__,
                "fastf1": fastf1.__version__,
                "pandas": pandas.__version__,
                "numpy": numpy.__version__,
                "pyarrow": pyarrow.__version__,
                "python": sys.version.split()[0],
            }
        )
    )
    return 0


def _add_io_arguments(parser: argparse.ArgumentParser) -> None:
    root = _default_root()
    parser.add_argument("--out", type=Path, default=root / "raw" / "fastf1", help="raw store root (outside git)")
    parser.add_argument("--cache", type=Path, default=root / "cache" / "fastf1", help="FastF1 HTTP cache directory")
    parser.add_argument("--force", action="store_true", help="re-export sessions that are already complete")
    parser.add_argument("--verbose", action="store_true", help="show FastF1 INFO logging")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adtfs-ingest-fastf1", description="FastF1 native-stream ingestion.")
    parser.add_argument("--versions", action="store_true", help="print tool and dependency versions as JSON")
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help="ingest one session (native car/position streams and laps)")
    ingest.add_argument("--season", type=int, required=True)
    ingest.add_argument("--event", required=True, help="event name, e.g. 'Spanish Grand Prix'")
    ingest.add_argument("--session", required=True, type=str.upper, choices=["Q", "R"])
    ingest.add_argument("--fallback-season", type=int, default=None, help="season to try if the first attempt fails")
    ingest.add_argument("--expected-location", default=None, help="fail unless FastF1 resolves this location")
    _add_io_arguments(ingest)

    plan = sub.add_parser("g1-plan", help="ingest Q and R at Barcelona, Red Bull Ring, Spa and Monza")
    plan.add_argument("--season", type=int, default=2024)
    plan.add_argument("--fallback-season", type=int, default=2023)
    plan.add_argument("--sessions", nargs="+", type=str.upper, default=["Q", "R"], choices=["Q", "R"])
    plan.add_argument("--pause-s", type=float, default=5.0, help="pause between sessions (on top of rate limits)")
    _add_io_arguments(plan)

    maintain = sub.add_parser(
        "maintain-store", help="relabel sidecar licences, backfill the ledger and re-hash ledger and cache (offline)"
    )
    maintain.add_argument("--relabel-sidecars", action="store_true", help="legacy prose licence -> LicenseRef id")
    maintain.add_argument("--backfill-ledger", action="store_true", help="record cache-only fetches in the ledger")
    _add_io_arguments(maintain)
    return parser


def _maintain(args: argparse.Namespace) -> int:
    from adtfs_ingest import store_maintenance

    summary: dict[str, object] = {}
    if args.relabel_sidecars:
        summary["relabel"] = store_maintenance.relabel_sidecars(args.out)
    if args.backfill_ledger:
        cache_db = args.cache / store_maintenance.HTTP_CACHE_FILE
        record = store_maintenance.backfill_unledgered_downloads(args.out, cache_db) if cache_db.exists() else None
        summary["backfill"] = None if record is None else {k: record[k] for k in ("started_utc", "finished_utc")}
    summary["sidecars"] = store_maintenance.refresh_store_sidecars(args.out, args.cache)
    print(json.dumps(summary), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.versions:
        return _print_versions()
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "maintain-store":
        return _maintain(args)

    import fastf1

    from adtfs_ingest import session_ingest, store_maintenance

    fastf1.set_log_level("INFO" if args.verbose else "WARNING")
    if args.command == "ingest":
        attempts = session_ingest.ingest_with_fallback(
            args.season,
            args.event,
            args.session,
            args.out,
            args.cache,
            fallback_season=args.fallback_season,
            expected_location=args.expected_location,
            force=args.force,
        )
        for attempt in attempts:
            print(json.dumps(session_ingest._summary(attempt)), flush=True)
        store_maintenance.refresh_store_sidecars(args.out, args.cache)
        return 0 if attempts[-1].status in ("ok", "skipped_existing") else 1
    if args.command == "g1-plan":
        attempts = session_ingest.run_plan(
            session_ingest.G1_PLAN,
            args.season,
            list(args.sessions),
            args.out,
            args.cache,
            fallback_season=args.fallback_season,
            force=args.force,
            pause_s=args.pause_s,
        )
        store_maintenance.refresh_store_sidecars(args.out, args.cache)
        succeeded: dict[tuple[str, str], bool] = {}
        for attempt in attempts:
            key = (attempt.event, attempt.session_code)
            succeeded[key] = succeeded.get(key, False) or attempt.status in ("ok", "skipped_existing")
        return 0 if all(succeeded.values()) else 1
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
