"""AssettoCorsaGym on Hugging Face: file listing, F317 stint selection and verified, host-allowlisted downloads.

Dataset licence CC BY 4.0 (KB ``groundtruth-12``, ``groundtruth-13``). File scope (orchestrator decision D1,
2026-09-16): ``.ld``, ``.ldx`` and ``laps_info.csv`` files of Dallara F317 human sessions on Barcelona, Red Bull
Ring and Monza; pickle files are listed for completeness but refused by :func:`download_repo_file`. The session-label
index ``data/paths.yml`` of the code repository is read with ``yaml.safe_load`` only.

Hosts mirror the download allowlist of ``docs/data_sources.md``: exact hosts, path-prefixed entries for
``huggingface.co``, and the redirect-only host ``us.aws.cdn.hf.co`` (the Hugging Face LFS CDN), which is never requested
directly and is followed only in a redirect chain that starts at ``huggingface.co``. Every hop is checked; the last hop
is written to the sidecar field ``final_host`` and the host chain to its notes.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from http.client import HTTPMessage
from pathlib import Path, PurePosixPath
from typing import IO, Any

import yaml

from ld_convert import __version__
from ld_convert.provenance import ProvenanceRecord, read_sidecar, verify_sidecar, write_sidecar

REPO_ID = "dasgringuen/assettoCorsaGym"
REPO_TYPE = "dataset"
DATASET_PAGE_URL = f"https://huggingface.co/datasets/{REPO_ID}"
DATASET_LICENCE = "CC-BY-4.0"
DATASET_ATTRIBUTION = "AssettoCorsaGym dataset (Hugging Face dasgringuen/assettoCorsaGym; arXiv 2407.16680), CC BY 4.0"
CAR_FOLDER = "dallara_f317"
TRACK_FOLDERS: dict[str, str] = {
    "BRN": "ks_barcelona-layout_gp",
    "RBR": "ks_red_bull_ring-layout_gp",
    "MNZ": "monza",
}
CODE_REPO = "dasGringuen/assetto_corsa_gym"
CODE_COMMIT = "ef0fa502bdd257fc2affad9361c02b3dbdfe1632"  # main, 2025-08-02
CODE_LICENCE = "MIT"
PATHS_YML_REPO_PATH = "data/paths.yml"
PATHS_YML_URL = f"https://raw.githubusercontent.com/{CODE_REPO}/{CODE_COMMIT}/{PATHS_YML_REPO_PATH}"


@dataclass(frozen=True, slots=True)
class AllowEntry:
    """One allowlist entry of ``docs/data_sources.md``: an exact host, optionally restricted to a path prefix."""

    host: str
    path_prefix: str | None = None

    @property
    def spelling(self) -> str:
        """The entry as written in ``docs/data_sources.md`` (``host`` or ``host/path``)."""
        return self.host if self.path_prefix is None else f"{self.host}{self.path_prefix}"

    def matches(self, host: str, path: str) -> bool:
        """Exact host match (a bare host also covers its ``www.`` host); a path prefix matches whole segments."""
        if self.path_prefix is None:
            return host in (self.host, f"www.{self.host}")
        if host != self.host:
            return False
        return path == self.path_prefix or path.startswith(self.path_prefix + "/")


# Entries of the docs/data_sources.md "Download allowlist" this tool needs; tests/test_hf_dataset.py keeps them in sync.
ALLOWLIST: tuple[AllowEntry, ...] = (
    AllowEntry("huggingface.co", "/datasets/dasgringuen"),
    AllowEntry("huggingface.co", "/api/datasets/dasgringuen"),
    AllowEntry("cdn-lfs.huggingface.co"),
    AllowEntry("cas-bridge.xethub.hf.co"),
    AllowEntry("raw.githubusercontent.com"),
)
# Redirect-only hosts (decision D1): never requested directly; followed only when the chain starts at this host.
REDIRECT_ONLY_HOSTS: frozenset[str] = frozenset({"us.aws.cdn.hf.co"})
REDIRECT_CHAIN_START_HOST = "huggingface.co"
ALLOWED_HOSTS: frozenset[str] = frozenset(entry.host for entry in ALLOWLIST)
REFUSED_SUFFIXES: tuple[str, ...] = (".pkl", ".pickle")
DOWNLOADABLE_SUFFIXES: tuple[str, ...] = (".ld", ".ldx")
DOWNLOADABLE_NAMES: tuple[str, ...] = ("laps_info.csv",)
CONTROLLER_TOKENS: tuple[str, ...] = ("SAC", "MPC", "ACAI", "ensemble")
USER_AGENT = f"adtfs-ld-convert/{__version__} (research download; provenance-tracked)"
_CHUNK = 1 << 20
_TIMEOUT_S = 120.0


class DisallowedDownloadError(RuntimeError):
    """Raised for files or hosts that the data policy forbids."""


class IntegrityError(RuntimeError):
    """Raised when a downloaded file does not match the digest published in the repository tree."""


@dataclass(frozen=True, slots=True)
class RepoEntry:
    """One file or folder of the dataset repository tree."""

    path: str
    kind: str
    size: int | None = None
    blob_id: str | None = None
    lfs_sha256: str | None = None
    xet_hash: str | None = None

    @property
    def name(self) -> str:
        return PurePosixPath(self.path).name

    @property
    def suffix(self) -> str:
        return PurePosixPath(self.path).suffix.lower()


@dataclass(slots=True)
class Session:
    """A dated recording folder ``data_sets/<track>/<car>/<id>`` holding one or more ``.ld`` stints."""

    track_code: str
    track_folder: str
    session_id: str
    label_paths_yml: str | None
    controller_token: str | None
    files: list[RepoEntry] = field(default_factory=list)

    @property
    def is_human(self) -> bool:
        return self.label_paths_yml == "human" and self.controller_token is None

    @property
    def stints(self) -> list[RepoEntry]:
        return sorted((f for f in self.files if f.suffix == ".ld"), key=lambda f: f.path)

    def bytes_by_suffix(self) -> dict[str, int]:
        totals: Counter[str] = Counter()
        for entry in self.files:
            totals[entry.suffix or entry.name] += entry.size or 0
        return dict(sorted(totals.items()))

    def downloadable(self) -> list[RepoEntry]:
        return [f for f in self.files if is_downloadable(f.path)]


def entry_from_hf(item: Any) -> RepoEntry:
    """Convert a ``huggingface_hub`` ``RepoFile``/``RepoFolder`` into a plain :class:`RepoEntry`."""
    lfs = getattr(item, "lfs", None)
    lfs_sha = None
    if lfs is not None:
        lfs_sha = lfs.get("sha256") if isinstance(lfs, Mapping) else getattr(lfs, "sha256", None)
    kind = "folder" if type(item).__name__ == "RepoFolder" else "file"
    return RepoEntry(
        path=str(item.path),
        kind=kind,
        size=getattr(item, "size", None),
        blob_id=getattr(item, "blob_id", None),
        lfs_sha256=lfs_sha,
        xet_hash=getattr(item, "xet_hash", None),
    )


def is_downloadable(repo_path: str) -> bool:
    """Only MoTeC ``.ld``/``.ldx`` stints and ``laps_info.csv`` may be downloaded; pickles never."""
    name = PurePosixPath(repo_path).name
    suffix = PurePosixPath(repo_path).suffix.lower()
    if suffix in REFUSED_SUFFIXES:
        return False
    return suffix in DOWNLOADABLE_SUFFIXES or name in DOWNLOADABLE_NAMES


def in_download_scope(repo_path: str, tracks: Mapping[str, str] = TRACK_FOLDERS, car: str = CAR_FOLDER) -> bool:
    """Decision D1 file scope: a downloadable file type inside ``data_sets/<BRN|RBR|MNZ folder>/dallara_f317/``."""
    parts = PurePosixPath(repo_path).parts
    in_tree = len(parts) >= 4 and parts[0] == "data_sets" and parts[1] in tracks.values() and parts[2] == car
    return in_tree and is_downloadable(repo_path)


def controller_token(session_id: str) -> str | None:
    """Return the first automated-controller token (SAC, MPC, ...) found in a session id, if any."""
    parts = re.split(r"[_\-]", session_id)
    for token in CONTROLLER_TOKENS:
        if any(part.upper() == token.upper() for part in parts):
            return token
    return None


def load_paths_labels(paths_yml_text: str) -> dict[tuple[str, str, str], str]:
    """Map ``(track, car, session_id)`` to the ``type`` label (``human``/``ai``) in the code repository paths.yml."""
    document = yaml.safe_load(paths_yml_text) or {}
    labels: dict[tuple[str, str, str], str] = {}
    for track, cars in document.items():
        for car, sessions in (cars or {}).items():
            for record in sessions or []:
                labels[(str(track), str(car), str(record["id"]))] = str(record["type"])
    return labels


def group_f317_sessions(
    entries: Iterable[RepoEntry],
    labels: Mapping[tuple[str, str, str], str],
    tracks: Mapping[str, str] = TRACK_FOLDERS,
    car: str = CAR_FOLDER,
) -> list[Session]:
    """Group repository files into sessions for the selected tracks and car."""
    folder_to_code = {folder: code for code, folder in tracks.items()}
    sessions: dict[tuple[str, str], Session] = {}
    for entry in entries:
        parts = PurePosixPath(entry.path).parts
        if len(parts) < 4 or parts[0] != "data_sets" or parts[2] != car or parts[1] not in folder_to_code:
            continue
        track_folder, session_id = parts[1], parts[3]
        key = (track_folder, session_id)
        if key not in sessions:
            sessions[key] = Session(
                track_code=folder_to_code[track_folder],
                track_folder=track_folder,
                session_id=session_id,
                label_paths_yml=labels.get((track_folder, car, session_id)),
                controller_token=controller_token(session_id),
            )
        if entry.kind == "file":
            sessions[key].files.append(entry)
    return sorted(sessions.values(), key=lambda s: (list(tracks).index(s.track_code), s.session_id))


def label_discrepancies(
    sessions: Iterable[Session],
    labels: Mapping[tuple[str, str, str], str],
    tracks: Mapping[str, str] = TRACK_FOLDERS,
    car: str = CAR_FOLDER,
) -> list[dict[str, str]]:
    """Report sessions whose label is missing or contradicts the folder name, and labels without a folder."""
    found = {(s.track_folder, s.session_id) for s in sessions}
    issues: list[dict[str, str]] = []
    for session in sessions:
        if session.label_paths_yml is None:
            issues.append(
                {
                    "track": session.track_folder,
                    "session_id": session.session_id,
                    "issue": "folder on Hugging Face has no entry in paths.yml",
                }
            )
        elif session.label_paths_yml == "human" and session.controller_token is not None:
            issues.append(
                {
                    "track": session.track_folder,
                    "session_id": session.session_id,
                    "issue": (
                        "paths.yml labels it human but the id carries controller token "
                        f"{session.controller_token}; excluded from human stints"
                    ),
                }
            )
    for track_folder, label_car, session_id in sorted(labels):
        if label_car == car and track_folder in tracks.values() and (track_folder, session_id) not in found:
            issues.append(
                {
                    "track": track_folder,
                    "session_id": session_id,
                    "issue": "listed in paths.yml but absent on Hugging Face",
                }
            )
    return issues


def extension_summary(entries: Iterable[RepoEntry]) -> dict[str, dict[str, int]]:
    """Count files and bytes per file extension."""
    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    for entry in entries:
        if entry.kind != "file":
            continue
        key = entry.suffix or "(none)"
        counts[key] += 1
        sizes[key] += entry.size or 0
    return {key: {"files": counts[key], "bytes": sizes[key]} for key in sorted(counts)}


def session_record(session: Session) -> dict[str, Any]:
    """JSON-ready description of a session."""
    return {
        "track_code": session.track_code,
        "track_folder": session.track_folder,
        "session_id": session.session_id,
        "label_paths_yml": session.label_paths_yml,
        "controller_token": session.controller_token,
        "is_human": session.is_human,
        "n_stints_ld": len(session.stints),
        "bytes_by_suffix": session.bytes_by_suffix(),
        "files": [asdict(f) for f in sorted(session.files, key=lambda f: f.path)],
    }


def resolve_url(repo_path: str, revision: str) -> str:
    """Immutable ``resolve`` URL of a dataset file at a given commit."""
    return f"{DATASET_PAGE_URL}/resolve/{revision}/{urllib.parse.quote(repo_path, safe='/')}"


def git_blob_sha1(payload_size: int, chunks: Iterable[bytes]) -> str:
    """Git blob id of a file given its size and content chunks (used to verify non-LFS files)."""
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {payload_size}\0".encode())
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def _split(url: str) -> tuple[str, str, str]:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme, (parts.hostname or "").lower(), parts.path


def check_host(url: str, allowlist: tuple[AllowEntry, ...] = ALLOWLIST) -> str:
    """Return the host of a directly requested ``url``, or raise unless it is HTTPS and matches an allowlist entry.

    Redirect-only hosts are refused here: they may only be reached through :func:`check_redirect`.
    """
    scheme, host, path = _split(url)
    if scheme != "https" or not any(entry.matches(host, path) for entry in allowlist):
        msg = f"refusing non-allowlisted download location {scheme}://{host}{path}"
        raise DisallowedDownloadError(msg)
    return host


def check_redirect(
    url: str,
    chain: tuple[str, ...] | list[str],
    allowlist: tuple[AllowEntry, ...] = ALLOWLIST,
    redirect_only: frozenset[str] = REDIRECT_ONLY_HOSTS,
) -> str:
    """Return the host of a redirect target, or raise.

    A hop must match an allowlist entry (host and path prefix), or be a redirect-only host in a chain whose first
    request went to ``huggingface.co`` (decision D1).
    """
    scheme, host, path = _split(url)
    if scheme != "https":
        msg = f"refusing non-HTTPS redirect to {scheme}://{host}"
        raise DisallowedDownloadError(msg)
    if any(entry.matches(host, path) for entry in allowlist):
        return host
    if host in redirect_only and chain and chain[0] == REDIRECT_CHAIN_START_HOST:
        return host
    start = chain[0] if chain else "(none)"
    msg = f"refusing redirect to {host}{path} (chain starts at {start}; not on the download allowlist)"
    raise DisallowedDownloadError(msg)


class _AllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to allowlisted HTTPS locations and remember the host chain."""

    def __init__(self, chain: list[str]) -> None:
        super().__init__()
        self.chain = chain

    def redirect_request(  # noqa: PLR0917 - signature fixed by urllib.request.HTTPRedirectHandler
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        self.chain.append(check_redirect(newurl, self.chain))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass(frozen=True, slots=True)
class DownloadResult:
    path: Path
    record: ProvenanceRecord
    host_chain: tuple[str, ...]
    verification: str

    @property
    def final_host(self) -> str | None:
        return self.record.final_host


def fetch_bytes(url: str, *, max_bytes: int = 1 << 20) -> tuple[bytes, tuple[str, ...]]:
    """Fetch a small document through allowlisted hosts into memory (used for the dataset card)."""
    chain = [check_host(url)]
    opener = urllib.request.build_opener(_AllowlistRedirectHandler(chain))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(request, timeout=_TIMEOUT_S) as response:
        payload: bytes = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        msg = f"{url}: document larger than {max_bytes} bytes"
        raise DisallowedDownloadError(msg)
    return payload, tuple(chain)


def fetch_url(
    url: str,
    destination: Path,
    *,
    licence: str,
    notes: str,
    expected_sha256: str | None = None,
    expected_blob_id: str | None = None,
    expected_size: int | None = None,
) -> DownloadResult:
    """Stream ``url`` to ``destination`` through allowlisted hosts, verify digests and write the provenance sidecar."""
    chain = [check_host(url)]
    opener = urllib.request.build_opener(_AllowlistRedirectHandler(chain))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    sha256 = hashlib.sha256()
    size = 0
    content: list[bytes] = []
    keep_for_blob = expected_blob_id is not None and expected_sha256 is None
    with opener.open(request, timeout=_TIMEOUT_S) as response, partial.open("wb") as handle:
        while chunk := response.read(_CHUNK):
            handle.write(chunk)
            sha256.update(chunk)
            size += len(chunk)
            if keep_for_blob:
                content.append(chunk)
    digest = sha256.hexdigest()
    checks: list[str] = []
    try:
        if expected_size is not None and size != expected_size:
            raise IntegrityError(f"{url}: size {size} != expected {expected_size}")
        if expected_sha256 is not None:
            if digest != expected_sha256:
                raise IntegrityError(f"{url}: SHA-256 {digest} != LFS oid {expected_sha256}")
            checks.append("SHA-256 equals the LFS oid in the repository tree")
        elif expected_blob_id is not None:
            blob = git_blob_sha1(size, content)
            if blob != expected_blob_id:
                raise IntegrityError(f"{url}: git blob id {blob} != tree blob id {expected_blob_id}")
            checks.append("git blob SHA-1 equals the blob id in the repository tree")
    except IntegrityError:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, destination)
    verification = "; ".join(checks) if checks else "no published digest to compare"
    record = write_sidecar(
        destination,
        source_url=url,
        licence=licence,
        notes=f"{notes} Host chain: {' -> '.join(chain)}. Verification: {verification}.",
        sha256=digest,
        host_chain=chain,
    )
    return DownloadResult(path=destination, record=record, host_chain=tuple(chain), verification=verification)


def local_path(raw_root: Path, repo_path: str) -> Path:
    """Mirror the repository layout below ``raw_root``."""
    return raw_root.joinpath(*PurePosixPath(repo_path).parts)


def download_repo_file(
    entry: RepoEntry, revision: str, raw_root: Path, *, skip_verified: bool = True
) -> DownloadResult:
    """Download one allowed dataset file at a pinned revision with digest verification and a provenance sidecar."""
    if not in_download_scope(entry.path):
        msg = (
            f"refusing to download {entry.path}: only .ld, .ldx and laps_info.csv files of Dallara F317 sessions on "
            "BRN/RBR/MNZ are allowed (decision D1; pickles never)"
        )
        raise DisallowedDownloadError(msg)
    destination = local_path(raw_root, entry.path)
    url = resolve_url(entry.path, revision)
    if skip_verified and destination.exists() and verify_sidecar(destination):
        record = read_sidecar(destination)
        if (entry.lfs_sha256 is None or record.sha256 == entry.lfs_sha256) and record.source_url == url:
            return DownloadResult(destination, record, (), "already present and verified against its sidecar")
    return fetch_url(
        url,
        destination,
        licence=DATASET_LICENCE,
        notes=(
            f"{DATASET_ATTRIBUTION}. Repository path {entry.path} at dataset revision {revision}. "
            "Downloaded by tools/ld_convert (GPL-3.0 external tool)."
        ),
        expected_sha256=entry.lfs_sha256,
        expected_blob_id=None if entry.lfs_sha256 else entry.blob_id,
        expected_size=entry.size,
    )
