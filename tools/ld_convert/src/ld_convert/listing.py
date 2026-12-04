"""Build the AssettoCorsaGym listing (files, card licence, F317 BRN/RBR/MNZ sessions) from the Hugging Face API."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import huggingface_hub
from huggingface_hub import HfApi

from ld_convert import __version__
from ld_convert.hf_dataset import (
    ALLOWLIST,
    CAR_FOLDER,
    CODE_COMMIT,
    CODE_LICENCE,
    CODE_REPO,
    DATASET_LICENCE,
    DATASET_PAGE_URL,
    PATHS_YML_REPO_PATH,
    PATHS_YML_URL,
    REDIRECT_ONLY_HOSTS,
    REPO_ID,
    REPO_TYPE,
    TRACK_FOLDERS,
    RepoEntry,
    Session,
    entry_from_hf,
    extension_summary,
    fetch_bytes,
    fetch_url,
    group_f317_sessions,
    label_discrepancies,
    load_paths_labels,
    resolve_url,
    session_record,
)
from ld_convert.provenance import utc_timestamp, write_sidecar

LISTING_SCHEMA = "adtfs-acgym-listing/1"
BUDGET_BYTES = 10_000_000_000  # docs/data_sources.md: <= 10 GB for AssettoCorsaGym


def fetch_repository(revision: str | None) -> tuple[dict[str, Any], list[RepoEntry]]:
    """Return dataset metadata and the full recursive file tree at ``revision`` (default: current main)."""
    api = HfApi()
    info = api.dataset_info(REPO_ID, revision=revision)
    sha = str(info.sha)
    entries = [
        entry_from_hf(item) for item in api.list_repo_tree(REPO_ID, repo_type=REPO_TYPE, recursive=True, revision=sha)
    ]
    card_data: dict[str, Any] = {}
    if info.card_data is not None:
        card_data = dict(info.card_data.to_dict())  # type: ignore[no-untyped-call]
    meta = {
        "repo_id": REPO_ID,
        "repo_type": REPO_TYPE,
        "page_url": DATASET_PAGE_URL,
        "revision": sha,
        "last_modified_utc": info.last_modified.isoformat() if info.last_modified else None,
        "card_data": card_data,
        "tags": list(info.tags or []),
    }
    return meta, entries


def card_summary(revision: str) -> dict[str, Any]:
    """Hash the dataset card and extract the licence and sample-rate statements (the card text itself is not stored)."""
    url = resolve_url("README.md", revision)
    payload, chain = fetch_bytes(url)
    text = payload.decode("utf-8", errors="replace")
    rates = sorted({match.group(0) for match in re.finditer(r"\b\d+(?:\.\d+)?\s?Hz\b", text)})
    licence_section = re.search(r"### Licensing Information\s+(.+)", text)
    return {
        "url": url,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
        "host_chain": list(chain),
        "licensing_information": licence_section.group(1).strip() if licence_section else None,
        "sample_rate_mentions": rates,
        "documents_channels": "structures.py" in text,
        "note": "Card text not stored (it contains a personal contact address); only hashes and statements are kept.",
    }


def build_listing(raw_root: Path, revision: str | None = None) -> dict[str, Any]:
    """Query the Hub, download ``paths.yml`` with provenance, classify F317 sessions and return the listing document."""
    meta, entries = fetch_repository(revision)
    sha = meta["revision"]
    paths_yml_local = raw_root / "reference" / f"assetto_corsa_gym@{CODE_COMMIT[:12]}" / PATHS_YML_REPO_PATH
    paths_result = fetch_url(
        PATHS_YML_URL,
        paths_yml_local,
        licence=CODE_LICENCE,
        notes=(
            f"Data index data/paths.yml of {CODE_REPO} at commit {CODE_COMMIT} (MIT code repository, reference only). "
            "Used to label sessions human or ai."
        ),
    )
    labels = load_paths_labels(paths_yml_local.read_text(encoding="utf-8"))
    sessions = group_f317_sessions(entries, labels)
    human = [s for s in sessions if s.is_human]
    return {
        "schema": LISTING_SCHEMA,
        "generated_utc": utc_timestamp(),
        "tool": {"name": "adtfs-ld-convert", "version": __version__, "huggingface_hub": huggingface_hub.__version__},
        "dataset": {
            **meta,
            "licence_expected": DATASET_LICENCE,
            "licence_on_card": meta["card_data"].get("license"),
            "kb_facts": ["groundtruth-12", "groundtruth-13"],
            "card": card_summary(sha),
        },
        "allowed_download_locations": [entry.spelling for entry in ALLOWLIST],
        "redirect_only_hosts": sorted(REDIRECT_ONLY_HOSTS),
        "summary": {
            "entries": len(entries),
            "files": sum(1 for e in entries if e.kind == "file"),
            "folders": sum(1 for e in entries if e.kind == "folder"),
            "total_file_bytes": sum(e.size or 0 for e in entries if e.kind == "file"),
            "by_extension": extension_summary(entries),
        },
        "session_labels": {
            "source": PATHS_YML_URL,
            "sha256": paths_result.record.sha256,
            "local_path": str(paths_yml_local),
            "rule": "human = paths.yml type 'human' and no controller token (SAC, MPC, ACAI, ensemble) in the id",
        },
        "f317_selection": {
            "car_folder": CAR_FOLDER,
            "tracks": TRACK_FOLDERS,
            "sessions_total": len(sessions),
            "human_sessions": len(human),
            "human_stints_ld": sum(len(s.stints) for s in human),
            "per_track": per_track_summary(sessions),
            "human_download_plan": download_plan(human),
            "label_discrepancies": label_discrepancies(sessions, labels),
            "sessions": [session_record(s) for s in sessions],
        },
        "files": [asdict(e) for e in entries],
    }


def per_track_summary(sessions: list[Session]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for code in TRACK_FOLDERS:
        track_sessions = [s for s in sessions if s.track_code == code]
        human = [s for s in track_sessions if s.is_human]
        summary[code] = {
            "sessions": len(track_sessions),
            "human_sessions": [s.session_id for s in human],
            "non_human_sessions": [s.session_id for s in track_sessions if not s.is_human],
            "human_stints_ld": sum(len(s.stints) for s in human),
            "human_ld_bytes": sum(f.size or 0 for s in human for f in s.stints),
        }
    return summary


def download_plan(human: list[Session]) -> dict[str, Any]:
    files = [f for s in human for f in s.downloadable()]
    total = sum(f.size or 0 for f in files)
    return {
        "file_types": [".ld", ".ldx", "laps_info.csv"],
        "excluded": ".pkl (never downloaded or deserialized)",
        "files": len(files),
        "bytes": total,
        "budget_bytes": BUDGET_BYTES,
        "within_budget": total <= BUDGET_BYTES,
    }


def write_listing(document: dict[str, Any], destination: Path) -> None:
    """Write the listing JSON and its provenance sidecar."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    write_sidecar(
        destination,
        source_url=f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{document['dataset']['revision']}?recursive=true",
        licence=DATASET_LICENCE,
        notes=(
            "File listing generated with huggingface_hub HfApi.dataset_info and list_repo_tree (recursive) at the "
            "pinned revision, plus data/paths.yml session labels. Generated by tools/ld_convert."
        ),
    )
