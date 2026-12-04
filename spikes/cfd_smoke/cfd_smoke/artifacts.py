"""Output locations under ``ADTFS_DATA_ROOT`` and provenance sidecars for generated smoke-test files.

A generated file names its generator by the SHA-256 of the generating script (``generated:<script>@sha256:<hex>``), not
by a git commit: the lane sources are untracked during M1, so a commit would not contain them. The sidecar notes add the
git HEAD and the dirty-worktree flag of the lane.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

from adtfs.core.config import get_settings
from adtfs.core.provenance import SIDECAR_SUFFIX, ProvenanceRecord, write_sidecar
from cfd_smoke.report import REPO_ROOT, file_sha256, git_state

GENERATED_LICENCE = "Proprietary - all rights reserved (self-generated AD-TFS output)"
OPENFOAM_TUTORIAL_LICENCE = "GPL-3.0-or-later (OpenFOAM tutorial case file; Debian copyright files state GPL-3+)"
LEGACY_OPENFOAM_TUTORIAL_LICENCE = "GPL-3.0 (OpenFOAM tutorial case file)"
_LEGACY_SOURCE = re.compile(r"^generated:(?P<script>[^@]+)@(?P<commit>[0-9a-f]{40})$")


def smoke_root() -> Path:
    """``ADTFS_DATA_ROOT/cfd/smoke``."""
    return get_settings().data_root / "cfd" / "smoke"


def generated_source(script: str, script_sha256: str | None = None) -> str:
    """Pseudo-URL recorded as ``source_url`` for files produced by a lane script (script path plus its SHA-256)."""
    digest = script_sha256 if script_sha256 is not None else file_sha256(REPO_ROOT / script)
    return f"generated:{script}@sha256:{digest}"


def generated_notes(notes: str = "") -> str:
    state = git_state()
    suffix = f"git_head={state['git_head']}; git_dirty={str(state['git_dirty']).lower()}"
    return f"{notes}; {suffix}" if notes else suffix


def write_generated_sidecar(path: Path, *, script: str, notes: str = "") -> ProvenanceRecord:
    return write_sidecar(
        path, source_url=generated_source(script), licence=GENERATED_LICENCE, notes=generated_notes(notes)
    )


def iter_data_files(root: Path) -> Iterable[Path]:
    """Files below ``root`` that are not sidecars, in sorted order."""
    return sorted(p for p in root.rglob("*") if p.is_file() and not p.name.endswith(SIDECAR_SUFFIX))


def sidecar_tree(
    root: Path,
    *,
    source_for: Callable[[Path], str],
    licence_for: Callable[[Path], str],
    notes_for: Callable[[Path], str] | None = None,
) -> list[ProvenanceRecord]:
    """Write a sidecar for every data file below ``root``."""
    records: list[ProvenanceRecord] = []
    for path in iter_data_files(root):
        records.append(
            write_sidecar(
                path,
                source_url=source_for(path),
                licence=licence_for(path),
                notes="" if notes_for is None else notes_for(path),
            )
        )
    return records


def relabel_legacy_record(record: ProvenanceRecord) -> ProvenanceRecord | None:
    """Corrected copy of a sidecar written before 2026-09-16, or ``None`` when nothing needs to change.

    Legacy sidecars named the generator as ``script@commit`` although the script was untracked and absent from that
    commit, and labelled OpenFOAM tutorial files ``GPL-3.0``. The data file and its SHA-256 are unchanged.
    """
    source_url = record.source_url
    notes = record.notes
    licence = record.licence
    changed = False
    match = _LEGACY_SOURCE.match(source_url)
    if match is not None:
        source_url = f"generated:{match.group('script')}@unrecorded-version"
        notes = (
            f"{notes}; relabelled 2026-09-16: the generating script was untracked when this file was written and is "
            f"absent from the recorded git HEAD {match.group('commit')}, so its version cannot be recovered"
        ).lstrip("; ")
        changed = True
    if licence == LEGACY_OPENFOAM_TUTORIAL_LICENCE:
        licence = OPENFOAM_TUTORIAL_LICENCE
        notes = f"{notes}; licence relabelled 2026-09-16 from GPL-3.0 to GPL-3.0-or-later".lstrip("; ")
        changed = True
    if not changed:
        return None
    return record.model_copy(update={"source_url": source_url, "licence": licence, "notes": notes})
