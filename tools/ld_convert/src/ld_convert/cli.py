"""Command line entry point: ``ld-convert {list,download,convert,convert-sessions,audit}``."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from ld_convert.hf_dataset import (
    CAR_FOLDER,
    DATASET_ATTRIBUTION,
    DATASET_LICENCE,
    RepoEntry,
    download_repo_file,
    is_downloadable,
    local_path,
)

_STINT_RE = re.compile(r"stint_(\d+)\.ld$", re.IGNORECASE)


def data_root(value: str | None) -> Path:
    """``--data-root``, else ``ADTFS_DATA_ROOT``, else ``~/adtfs-data``."""
    if value:
        return Path(value)
    env = os.environ.get("ADTFS_DATA_ROOT")
    return Path(env) if env else Path.home() / "adtfs-data"


def raw_root(root: Path) -> Path:
    return root / "raw" / "acgym"


def processed_root(root: Path) -> Path:
    return root / "processed" / "acgym"


def listing_path(root: Path) -> Path:
    return raw_root(root) / "listing.json"


def load_listing(root: Path) -> dict[str, Any]:
    path = listing_path(root)
    if not path.exists():
        msg = f"{path} not found; run 'ld-convert list' first"
        raise SystemExit(msg)
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def select_sessions(listing: dict[str, Any], keys: Sequence[str], all_human: bool) -> list[dict[str, Any]]:
    """Pick sessions by ``TRACK/SESSION_ID`` keys, or every human session."""
    sessions: list[dict[str, Any]] = listing["f317_selection"]["sessions"]
    if all_human:
        return [s for s in sessions if s["is_human"]]
    wanted = set(keys)
    chosen = [s for s in sessions if f"{s['track_code']}/{s['session_id']}" in wanted]
    missing = wanted - {f"{s['track_code']}/{s['session_id']}" for s in chosen}
    if missing:
        msg = f"unknown sessions: {sorted(missing)}"
        raise SystemExit(msg)
    return chosen


def session_entries(session: dict[str, Any]) -> list[RepoEntry]:
    return [RepoEntry(**f) for f in session["files"] if is_downloadable(f["path"])]


def cmd_list(args: argparse.Namespace) -> int:
    from ld_convert.listing import build_listing, write_listing

    root = data_root(args.data_root)
    document = build_listing(raw_root(root), revision=args.revision)
    write_listing(document, listing_path(root))
    selection = document["f317_selection"]
    print(json.dumps({k: selection[k] for k in ("sessions_total", "human_sessions", "human_stints_ld")}, indent=2))
    print(json.dumps(selection["human_download_plan"], indent=2))
    print(f"wrote {listing_path(root)}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    root = data_root(args.data_root)
    listing = load_listing(root)
    revision = listing["dataset"]["revision"]
    sessions = select_sessions(listing, args.session, args.all_human)
    not_human = [f"{s['track_code']}/{s['session_id']}" for s in sessions if not s["is_human"]]
    if not_human:
        print(f"refusing non-human sessions (decision D1 scope is human stints): {not_human}", file=sys.stderr)
        return 2
    entries = [entry for session in sessions for entry in session_entries(session)]
    total = sum(entry.size or 0 for entry in entries)
    budget = int(listing["f317_selection"]["human_download_plan"]["budget_bytes"])
    print(f"{len(sessions)} sessions, {len(entries)} files, {total} bytes (budget {budget})")
    if total > budget:
        print("selection exceeds the AssettoCorsaGym budget; nothing downloaded", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0
    for entry in entries:
        result = download_repo_file(entry, revision, raw_root(root))
        print(f"{result.record.size_bytes:>10} {' -> '.join(result.host_chain) or 'cached'} {entry.path}")
    return 0


def cmd_backfill_final_host(args: argparse.Namespace) -> int:
    """Add ``final_host`` to download sidecars written before decision D1 (no network access, no re-download)."""
    from collections import Counter

    from ld_convert.provenance import SIDECAR_SUFFIX, backfill_final_host, read_sidecar

    root = raw_root(data_root(args.data_root))
    outcomes: Counter[str] = Counter()
    final_hosts: Counter[str] = Counter()
    for sidecar in sorted(root.rglob(f"*{SIDECAR_SUFFIX}")):
        data_file = sidecar.with_name(sidecar.name[: -len(SIDECAR_SUFFIX)])
        outcome = backfill_final_host(data_file) if data_file.exists() else "data_file_missing"
        outcomes[outcome] += 1
        if outcome in ("backfilled", "already_present"):
            final_hosts[str(read_sidecar(data_file).final_host)] += 1
    print(json.dumps({"root": str(root), "outcomes": dict(outcomes), "final_host": dict(final_hosts)}, indent=2))
    return 0 if outcomes["unverified"] == 0 and outcomes["data_file_missing"] == 0 else 1


def stint_output_dir(root: Path, track_code: str, session_id: str, ld_name: str) -> tuple[Path, str]:
    match = _STINT_RE.search(ld_name)
    stint = f"stint_{match.group(1)}" if match else PurePosixPath(ld_name).stem
    label = f"{track_code}/{session_id}/{stint}"
    return processed_root(root) / CAR_FOLDER / track_code / session_id / stint, label


def cmd_convert_sessions(args: argparse.Namespace) -> int:
    from ld_convert.convert import convert_ld

    root = data_root(args.data_root)
    listing = load_listing(root)
    for session in select_sessions(listing, args.session, args.all_human):
        entries = session_entries(session)
        laps_info = next((e for e in entries if e.name == "laps_info.csv"), None)
        for entry in (e for e in entries if e.suffix == ".ld"):
            ld_path = local_path(raw_root(root), entry.path)
            if not ld_path.exists():
                print(f"missing {ld_path}; download it first", file=sys.stderr)
                return 2
            out_dir, label = stint_output_dir(root, session["track_code"], session["session_id"], entry.name)
            ldx = ld_path.with_suffix(".ldx")
            result = convert_ld(
                ld_path,
                out_dir,
                attribution=DATASET_ATTRIBUTION,
                stint_label=label,
                ldx_path=ldx if ldx.exists() else None,
                laps_info_path=local_path(raw_root(root), laps_info.path) if laps_info else None,
            )
            print(f"{label}: {len(result.manifest['channels'])} channels -> {result.manifest_path}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from ld_convert.convert import convert_ld

    ld_path = Path(args.ld_file)
    ldx = ld_path.with_suffix(".ldx")
    result = convert_ld(
        ld_path,
        Path(args.out),
        source_url=args.source_url,
        licence=args.licence,
        attribution=DATASET_ATTRIBUTION if args.licence in (None, DATASET_LICENCE) else "",
        stint_label=args.label,
        ldx_path=ldx if ldx.exists() else None,
    )
    print(f"{len(result.manifest['channels'])} channels -> {result.manifest_path}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    from ld_convert.audit import run_audit

    root = data_root(args.data_root)
    report = run_audit(root, Path(args.report))
    print(json.dumps(report["recommendation"], indent=2))
    print(f"wrote {args.report}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ld-convert", description=__doc__)
    parser.add_argument("--data-root", help="defaults to ADTFS_DATA_ROOT or ~/adtfs-data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list the Hugging Face dataset and classify F317 BRN/RBR/MNZ sessions")
    p_list.add_argument("--revision", help="dataset commit (default: current main, recorded in the listing)")
    p_list.set_defaults(func=cmd_list)

    for name, func, help_text in (
        ("download", cmd_download, "download .ld/.ldx/laps_info.csv of sessions listed in listing.json"),
        ("convert-sessions", cmd_convert_sessions, "convert downloaded sessions to manifests and Parquet"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--session", action="append", default=[], help="TRACK/SESSION_ID, e.g. BRN/20240229_HC")
        p.add_argument("--all-human", action="store_true", help="every human F317 session on BRN/RBR/MNZ")
        if name == "download":
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(func=func)

    p_convert = sub.add_parser("convert", help="convert a single .ld file")
    p_convert.add_argument("ld_file")
    p_convert.add_argument("--out", required=True)
    p_convert.add_argument("--source-url")
    p_convert.add_argument("--licence")
    p_convert.add_argument("--label")
    p_convert.set_defaults(func=cmd_convert)

    p_audit = sub.add_parser("audit", help="channel, rate and axis audit of the converted stints")
    p_audit.add_argument("--report", required=True, help="output JSON path (validation/reports/audit_acgym.json)")
    p_audit.set_defaults(func=cmd_audit)

    p_backfill = sub.add_parser(
        "backfill-final-host",
        help="add the D1 sidecar field final_host to existing download sidecars from their recorded host chain",
    )
    p_backfill.set_defaults(func=cmd_backfill_final_host)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
