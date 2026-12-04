"""Shared helpers for the M1 regulation, results and Copernicus DEM audits (lane ``regs``).

Every network access goes through :class:`PoliteClient`, which

* refuses any URL whose host is not on the download allowlist of ``docs/data_sources.md``,
* follows redirects manually and re-checks the allowlist on every hop,
* identifies itself honestly (no browser user-agent spoofing, no bot-check bypass),
* waits between requests to the same host.

Downloaded files are stored under ``ADTFS_DATA_ROOT`` with a provenance sidecar written by
:mod:`adtfs.core.provenance`. The sidecar ``licence`` and ``research_only`` values are the bare identifiers and flags of
``docs/license_register.md`` §3 (:class:`SourceTerms`); explanatory prose goes to ``notes``. Machine-readable results
are merged into the single lane report ``validation/reports/audit_regs_results_dem.json`` together with a
``source_manifest`` (script SHA-256, package versions, git state).

Environment: the audits are their own uv project (``spikes/audits/pyproject.toml`` and ``uv.lock``, licence register
Q23). ``adtfs`` is not installed there, so this module puts ``../../src`` on ``sys.path`` when ``adtfs`` cannot be
imported; only ``adtfs.core.config`` and ``adtfs.core.provenance`` are used (pydantic and pydantic-settings, pinned to
the main-lock versions). ``httpx`` is imported lazily so that the pure helpers also import in the main environment.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if importlib.util.find_spec("adtfs") is None and _SRC_DIR.is_dir():
    sys.path.insert(0, str(_SRC_DIR))

from adtfs.core.config import get_settings  # noqa: E402
from adtfs.core.provenance import (  # noqa: E402
    ProvenanceRecord,
    sha256_file,
    sidecar_path,
    verify_sidecar,
    write_sidecar,
)

if TYPE_CHECKING:
    import httpx

JsonDict = dict[str, Any]

USER_AGENT = "adtfs-audit/0.1 (AD-TFS PRISM-ROM M1 research audit; python-httpx; low request rate)"
REPORT_NAME = "audit_regs_results_dem.json"

# Exact hosts from the download allowlist in docs/data_sources.md plus the lane brief.
ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "pypi.org",
        "files.pythonhosted.org",
        "download.pytorch.org",
        "github.com",
        "objects.githubusercontent.com",
        "raw.githubusercontent.com",
        "codeload.github.com",
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cas-bridge.xethub.hf.co",
        "livetiming.formula1.com",
        "api.jolpi.ca",
        "api.openf1.org",
        "overpass-api.de",
        "copernicus-dem-30m.s3.amazonaws.com",
        "copernicus-dem-90m.s3.amazonaws.com",
        "fim-moto.com",
        "arxiv.org",
        "mdpi-res.com",
        "ora.ox.ac.uk",
        "eprints.soton.ac.uk",
        "registry-1.docker.io",
        "auth.docker.io",
        "production.cloudflare.docker.com",
        "archive.ubuntu.com",
        "security.ubuntu.com",
    }
)
# Regulation and series sites: the registrable domain and any of its subdomains (www., api., ...).
ALLOWED_DOMAIN_SUFFIXES: tuple[str, ...] = ("fia.com", "fiaformula2.com", "fiaformula3.com")


# --------------------------------------------------------------------------------------------------------------------
# Licence terms per source (docs/license_register.md §3; bare identifiers, prose in notes)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceTerms:
    """Sidecar ``licence`` / ``research_only`` values of one source row of the licence register, plus a terms note."""

    source: str
    licence: str
    research_only: bool
    note: str
    register_ref: str


TERMS_FIA_REGULATIONS = SourceTerms(
    source="FIA F2/F3 Technical Regulations",
    licence="LicenseRef-FIA-copyright",
    research_only=False,
    note="(c) FIA; publicly downloadable, not openly licensed; kept under ADTFS_DATA_ROOT and never redistributed",
    register_ref="docs/license_register.md §3.2 (FIA F2/F3 Technical Regulations row)",
)
TERMS_FIA_DOCUMENT = SourceTerms(
    source="FIA stewards / Technical Delegate document",
    licence="LicenseRef-FIA-copyright",
    research_only=False,
    note="(c) FIA; FIA decision document, not openly licensed; values cited per document, never redistributed",
    register_ref="docs/license_register.md §3.2 (FIA document rows)",
)
TERMS_PROMOTER_RESULTS = SourceTerms(
    source="Archived official F2/F3 results and classifications",
    licence="LicenseRef-promoter-copyright",
    research_only=False,
    note=(
        "(c) series promoter; classification published as an FIA decision document; values cited per document, "
        "never redistributed; no further scripted results retrieval (orchestrator decision D4, register Q13)"
    ),
    register_ref="docs/license_register.md §3.2 (Archived official F2/F3 results row)",
)
TERMS_PROMOTER_RESULTS_RESERVED = SourceTerms(
    source="Archived official F3 results carrying a reproduction/storage reservation",
    licence="LicenseRef-promoter-copyright",
    research_only=False,
    note=(
        "(c) Formula Motorsport Limited; the timing table reserves reproduction, storage in a retrieval system and "
        "transmission to the copyright holder's prior permission; file to be removed from ADTFS_DATA_ROOT under "
        "orchestrator decision D4 (register Q13); only per-value citations with URL and SHA-256 are kept"
    ),
    register_ref="docs/license_register.md §3.2 (Archived official F2/F3 results row), Q13, decision D4",
)
TERMS_COPERNICUS_DEM = SourceTerms(
    source="Copernicus DEM GLO-30/GLO-90 on AWS",
    licence="LicenseRef-Copernicus-DEM",
    research_only=False,
    note=(
        "Copernicus DEM licence: GLO-30 Public and GLO-90 free for the general public (terms linked from the bucket "
        "readme; exact wording pending register Q7); tiles never redistributed"
    ),
    register_ref="docs/license_register.md §3.1 (Copernicus DEM row)",
)
TERMS_TUMFTM = SourceTerms(
    source="TUMFTM racetrack-database",
    licence="LGPL-3.0",
    research_only=False,
    note="TUMFTM racetrack-database (github.com/TUMFTM/racetrack-database), LGPL-3.0, KB track-01; kept unmodified",
    register_ref="docs/license_register.md §3.1 (TUMFTM racetrack-database row)",
)
TERMS_OSM = SourceTerms(
    source="OpenStreetMap highway=raceway ways via Overpass",
    licence="ODbL-1.0",
    research_only=False,
    note="(c) OpenStreetMap contributors, via overpass-api.de; OSM-derived geometry stays internal (register Q8)",
    register_ref="docs/license_register.md §3.1 (OpenStreetMap row)",
)
TERMS_JOLPICA = SourceTerms(
    source="Jolpica-F1",
    licence="LicenseRef-Jolpica-F1-data-unverified",
    research_only=True,
    note="Jolpica-F1 (Ergast successor) circuit metadata; data licence unverified (register Q10), research only",
    register_ref="docs/license_register.md §3.1 (Jolpica-F1 row)",
)

_TERMS_MARKER = "Terms: "


def strip_terms_note(notes: str) -> str:
    """File-specific part of a sidecar note (everything before an appended terms note)."""
    return notes.split(_TERMS_MARKER, 1)[0].strip()


def merge_notes(specific: str, terms: SourceTerms) -> str:
    """Sidecar notes = file-specific note + one terms note (idempotent: an earlier terms note is replaced)."""
    base = strip_terms_note(specific)
    return f"{base} {_TERMS_MARKER}{terms.note}" if base else f"{_TERMS_MARKER}{terms.note}"


def repo_root() -> Path:
    """Repository root (``spikes/audits/audit_common.py`` -> two levels up)."""
    return Path(__file__).resolve().parents[2]


def audits_dir() -> Path:
    return Path(__file__).resolve().parent


def report_path() -> Path:
    return repo_root() / "validation" / "reports" / REPORT_NAME


def data_root() -> Path:
    """``ADTFS_DATA_ROOT`` (default ``%USERPROFILE%/adtfs-data``), resolved by the main package settings."""
    return get_settings().data_root


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel_to_data_root(path: Path) -> str:
    try:
        return path.relative_to(data_root()).as_posix()
    except ValueError:
        return path.as_posix()


def host_is_allowed(host: str) -> bool:
    """Return True when ``host`` is on the allowlist (exact host or subdomain of a series/regulation domain)."""
    host = host.lower().rstrip(".")
    if host in ALLOWED_HOSTS:
        return True
    return any(host == suffix or host.endswith("." + suffix) for suffix in ALLOWED_DOMAIN_SUFFIXES)


def url_is_allowed(url: str) -> bool:
    """Only HTTPS URLs on allowlisted hosts may be requested."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        return False
    return host_is_allowed(parts.hostname)


@dataclass
class FetchResult:
    """Outcome of one logical request (after manual redirect handling)."""

    requested_url: str
    method: str
    final_url: str
    status: int | None
    headers: dict[str, str] = field(default_factory=dict)
    content: bytes = b""
    redirect_chain: list[str] = field(default_factory=list)
    blocked_reason: str | None = None
    error: str | None = None
    elapsed_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300 and self.blocked_reason is None

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "")

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def summary(self) -> JsonDict:
        """JSON-serializable summary without the body."""
        keep = ("content-type", "content-length", "last-modified", "etag", "server", "cache-control", "content-range")
        return {
            "requested_url": self.requested_url,
            "method": self.method,
            "final_url": self.final_url,
            "status": self.status,
            "redirect_chain": self.redirect_chain,
            "blocked_reason": self.blocked_reason,
            "error": self.error,
            "headers": {k: v for k, v in self.headers.items() if k in keep},
            "body_bytes": len(self.content),
            "elapsed_s": round(self.elapsed_s, 3),
        }


class PoliteClient:
    """Allowlist-enforcing HTTP client with manual redirects and a per-host minimum interval."""

    def __init__(
        self,
        *,
        min_interval_s: float = 1.0,
        timeout_s: float = 60.0,
        max_redirects: int = 5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        import httpx

        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
            follow_redirects=False,
            timeout=timeout_s,
            transport=transport,
        )
        self._min_interval_s = min_interval_s
        self._max_redirects = max_redirects
        self._last_request: dict[str, float] = {}
        self.request_log: list[JsonDict] = []

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _wait_for_host(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            delay = self._min_interval_s - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last_request[host] = time.monotonic()

    def request(self, url: str, *, method: str = "GET", headers: dict[str, str] | None = None) -> FetchResult:
        """Perform ``method`` on ``url``; never leaves the allowlist, even through redirects."""
        import httpx

        result = FetchResult(requested_url=url, method=method, final_url=url, status=None)
        current = url
        start = time.monotonic()
        for _ in range(self._max_redirects + 1):
            if not url_is_allowed(current):
                result.blocked_reason = f"host not on download allowlist: {urlsplit(current).hostname}"
                result.final_url = current
                break
            host = urlsplit(current).hostname or ""
            self._wait_for_host(host)
            try:
                response = self._client.request(method, current, headers=headers)
            except httpx.HTTPError as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                result.final_url = current
                break
            result.status = response.status_code
            result.headers = {k.lower(): v for k, v in response.headers.items()}
            result.final_url = current
            if response.is_redirect and "location" in response.headers:
                result.redirect_chain.append(current)
                current = urljoin(current, response.headers["location"])
                continue
            result.content = response.content if method != "HEAD" else b""
            break
        else:
            result.error = f"more than {self._max_redirects} redirects"
        result.elapsed_s = time.monotonic() - start
        self.request_log.append(
            {"utc": utc_now_iso(), "method": method, "url": url, "status": result.status, "final_url": result.final_url}
        )
        return result


# --------------------------------------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------------------------------------


def ensure_sidecar_terms(path: Path, terms: SourceTerms, notes: str) -> bool:
    """Rewrite the sidecar of ``path`` so that licence, research_only and notes follow ``terms``.

    Source URL, retrieval time, SHA-256 and size are preserved; the file must still match its recorded SHA-256.
    Returns True when the sidecar changed.
    """
    if not verify_sidecar(path):
        raise ValueError(f"sidecar missing or SHA-256 mismatch: {path}")
    sidecar = sidecar_path(path)
    record = read_sidecar(path)
    wanted_notes = merge_notes(notes, terms)
    if (record.licence, record.research_only, record.notes) == (terms.licence, terms.research_only, wanted_notes):
        return False
    updated = record.model_copy(
        update={"licence": terms.licence, "research_only": terms.research_only, "notes": wanted_notes}
    )
    sidecar.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return True


def read_sidecar(path: Path) -> ProvenanceRecord:
    return ProvenanceRecord.model_validate(json.loads(sidecar_path(path).read_text(encoding="utf-8")))


@dataclass
class DownloadRecord:
    """Result of a provenance-tracked download."""

    url: str
    path: Path
    status: str  # "downloaded", "cached", "copied", "failed", "blocked"
    sha256: str | None = None
    size_bytes: int | None = None
    http_status: int | None = None
    content_type: str | None = None
    detail: str = ""
    attempt_statuses: list[int | None] = field(default_factory=list)
    sidecar_terms_updated: bool = False

    def to_json(self, root: Path | None = None) -> JsonDict:
        shown = self.path
        if root is not None:
            try:
                shown = self.path.relative_to(root)
            except ValueError:
                shown = self.path
        return {
            "url": self.url,
            "path": shown.as_posix(),
            "status": self.status,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "http_status": self.http_status,
            "content_type": self.content_type,
            "detail": self.detail,
            "attempt_statuses": self.attempt_statuses,
            "sidecar_terms_updated": self.sidecar_terms_updated,
        }


RETRY_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def download_with_provenance(
    client: PoliteClient,
    url: str,
    dest: Path,
    *,
    terms: SourceTerms,
    notes: str = "",
    expect_pdf: bool = False,
    max_bytes: int = 25 * 1024 * 1024,
    attempts: int = 1,
    backoff_s: float = 0.0,
) -> DownloadRecord:
    """Download ``url`` to ``dest`` (skipping when a verified copy exists) and write its provenance sidecar.

    A cached copy keeps its source URL, retrieval time and SHA-256, but its licence, research_only flag and notes are
    brought in line with ``terms`` (the register values). Transient server responses (429/5xx) are retried up to
    ``attempts`` times with a fixed polite ``backoff_s``.
    """
    if dest.exists() and verify_sidecar(dest):
        changed = ensure_sidecar_terms(dest, terms, notes)
        return DownloadRecord(
            url=url,
            path=dest,
            status="cached",
            sha256=sha256_file(dest),
            size_bytes=dest.stat().st_size,
            sidecar_terms_updated=changed,
        )
    statuses: list[int | None] = []
    result = client.request(url)
    statuses.append(result.status)
    for _ in range(attempts - 1):
        if result.ok or result.status not in RETRY_STATUSES:
            break
        time.sleep(backoff_s)
        result = client.request(url)
        statuses.append(result.status)
    if result.blocked_reason is not None:
        return DownloadRecord(url=url, path=dest, status="blocked", detail=result.blocked_reason)
    if not result.ok:
        return DownloadRecord(
            url=url,
            path=dest,
            status="failed",
            http_status=result.status,
            content_type=result.content_type,
            detail=result.error or f"HTTP {result.status}",
            attempt_statuses=statuses,
        )
    body = result.content
    if len(body) > max_bytes:
        return DownloadRecord(
            url=url, path=dest, status="failed", detail=f"body {len(body)} B exceeds cap {max_bytes} B"
        )
    if expect_pdf and not body.startswith(b"%PDF-"):
        return DownloadRecord(
            url=url,
            path=dest,
            status="failed",
            http_status=result.status,
            content_type=result.content_type,
            detail="response is not a PDF (missing %PDF- magic)",
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    record = write_sidecar(
        dest,
        source_url=result.final_url,
        licence=terms.licence,
        research_only=terms.research_only,
        notes=merge_notes(notes, terms),
    )
    return DownloadRecord(
        url=url,
        path=dest,
        status="downloaded",
        sha256=record.sha256,
        size_bytes=record.size_bytes,
        http_status=result.status,
        content_type=result.content_type,
        attempt_statuses=statuses,
    )


def copy_with_provenance(source: Path, dest: Path, *, terms: SourceTerms, notes: str) -> DownloadRecord:
    """Copy a verified local file with its provenance (source URL and retrieval time kept) and register terms."""
    if dest.exists() and verify_sidecar(dest):
        changed = ensure_sidecar_terms(dest, terms, notes)
        return DownloadRecord(
            url="",
            path=dest,
            status="cached",
            sha256=sha256_file(dest),
            size_bytes=dest.stat().st_size,
            sidecar_terms_updated=changed,
        )
    if not verify_sidecar(source):
        return DownloadRecord(url="", path=dest, status="failed", detail=f"source not verified: {source}")
    original = read_sidecar(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    if sha256_file(dest) != original.sha256:
        dest.unlink()
        return DownloadRecord(url=original.source_url, path=dest, status="failed", detail="copy SHA-256 mismatch")
    record = original.model_copy(
        update={
            "file_name": dest.name,
            "licence": terms.licence,
            "research_only": terms.research_only,
            "notes": merge_notes(notes, terms),
        }
    )
    sidecar_path(dest).write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return DownloadRecord(
        url=original.source_url, path=dest, status="copied", sha256=record.sha256, size_bytes=record.size_bytes
    )


def write_derived_json(path: Path, payload: JsonDict, *, source_url: str, terms: SourceTerms, notes: str) -> None:
    """Write a derived JSON file (e.g. extracted text) under ``ADTFS_DATA_ROOT`` with a provenance sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    write_sidecar(
        path,
        source_url=source_url,
        licence=terms.licence,
        research_only=terms.research_only,
        notes=merge_notes(notes, terms),
    )


# --------------------------------------------------------------------------------------------------------------------
# Source manifest
# --------------------------------------------------------------------------------------------------------------------

MANIFEST_PACKAGES: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "h11",
    "anyio",
    "idna",
    "certifi",
    "pdfplumber",
    "pdfminer.six",
    "pypdfium2",
    "pillow",
    "charset-normalizer",
    "cryptography",
    "pydantic",
    "pydantic-core",
    "pydantic-settings",
)


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_source_files() -> list[Path]:
    """Scripts, reused adtfs modules and the lock that generate this lane's report."""
    audits = audits_dir()
    files = sorted(p for p in audits.glob("*.py"))
    files += [audits / "pyproject.toml", audits / "uv.lock"]
    files += [_SRC_DIR / "adtfs" / "core" / "config.py", _SRC_DIR / "adtfs" / "core" / "provenance.py"]
    return [p for p in files if p.exists()]


def _git(args: list[str]) -> tuple[int, str]:
    git = shutil.which("git")
    if git is None:
        return 127, "git not found on PATH"
    completed = subprocess.run(  # read-only git queries only
        [git, *args], cwd=repo_root(), capture_output=True, text=True, check=False, timeout=60
    )
    return completed.returncode, completed.stdout.strip() or completed.stderr.strip()


def _uv_version() -> str | None:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        return None
    try:
        completed = subprocess.run([uv, "--version"], capture_output=True, text=True, check=False, timeout=30)
    except OSError:
        return None
    return completed.stdout.strip() or None


def build_source_manifest(scripts: list[str] | None = None) -> JsonDict:
    """SHA-256 of the generating sources, tool and package versions, UTC time and git state."""
    root = repo_root()
    files = manifest_source_files()
    rels = [p.relative_to(root).as_posix() for p in files]
    code, head = _git(["rev-parse", "HEAD"])
    status_code, porcelain = _git(["status", "--porcelain", "--untracked-files=all", "--", *rels])
    if status_code == 0:
        dirty_entries = [ln for ln in porcelain.splitlines() if ln.strip()]
        git_dirty: bool = bool(dirty_entries)
        git_note = None
    else:
        dirty_entries = []
        git_dirty = True  # conservative when the state cannot be read
        git_note = f"git status failed: {porcelain}"
    packages: dict[str, str | None] = {}
    for name in MANIFEST_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    prefix = Path(sys.prefix).resolve()
    audits_venv = (audits_dir() / ".venv").resolve()
    return {
        "generated_utc": utc_now_iso(),
        "scripts_run": scripts or [],
        "sources_sha256": {rel: _sha256_bytes(p) for rel, p in zip(rels, files, strict=True)},
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "uv": _uv_version(),
        "packages": packages,
        "environment": {
            "locked_audits_env": prefix == audits_venv,
            "lock_file": "spikes/audits/uv.lock",
            "adtfs_from_source_tree": str(_SRC_DIR) in sys.path,
        },
        "git_head": head if code == 0 else None,
        "git_dirty": git_dirty,
        "git_dirty_entries": dirty_entries,
        "git_note": git_note,
    }


# --------------------------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------------------------

F3_DATA_SETUP_CHECKS: tuple[str, ...] = (
    "suspension_setup_freedoms",
    "tyre_pressure_and_camber",
    "wing_configurations",
    "telemetry_wireless_radio",
    "gps",
    "logger_data_handover",
    "additional_sensors",
    "positioning_and_timing_systems",
    "brake_pressure_sensor",
    "plank_assembly",
    "minimum_mass",
    "car_mass_definition",
    "coordinate_system",
)
LAP_LENGTH_SAMPLES: dict[str, tuple[str, int, str]] = {
    "barcelona": ("F2", 2025, "qualifying_final"),
    "monza": ("F2", 2024, "qualifying_final"),
    "spa": ("F3", 2025, "qualifying_final"),
    "red_bull_ring": ("F3", 2024, "qualifying_final"),
}


def build_top_summary(sections: JsonDict) -> JsonDict:
    """G1-facing verdicts and cross-section checks, computed only from the sections present in the report."""
    summary: JsonDict = {}
    regs = sections.get("regulations")
    if regs:
        per_doc = {cid: c["per_document"] for cid, c in regs.get("checks", {}).items()}
        f3_docs = ("f3_2025_iss4b", "f3_2025_iss5")
        summary["g1_f3_tr_data_setup_articles_verified"] = all(
            per_doc.get(cid, {}).get(doc, {}).get("verified", False) for cid in F3_DATA_SETUP_CHECKS for doc in f3_docs
        )
        summary["regulation_checks_verified"] = regs.get("summary", {}).get("verified_per_document")
    results = sections.get("results")
    if results:
        res = results.get("summary", {})
        expected, found = res.get("series_season_venues_expected"), res.get("series_season_venues_found_on_fia_com")
        summary["g1_f2_f3_results_archives"] = {
            "status": "located" if expected and expected == found else "partially located",
            "venue_seasons_found": found,
            "venue_seasons_expected": expected,
            "best_sector_times": "recorded as unavailable",
            "speed_traps": "recorded as unavailable",
            "reserved_files_still_in_data_root": res.get("reserved_files_still_in_data_root"),
        }
    dem = sections.get("dem")
    if dem:
        dsum = dem.get("summary", {})
        summary["copernicus_dem_audited_venues"] = dsum.get("audited_venues")
        summary["copernicus_glo30_available_all_audited_venues"] = dsum.get("glo30_all_checked_tiles_available")
        summary["copernicus_glo90_available_all_audited_venues"] = dsum.get("glo90_all_checked_tiles_available")
        summary["copernicus_glo30_unavailable_venues"] = dsum.get("glo30_unavailable_venues")
        summary["copernicus_dataset_per_venue"] = dsum.get("dataset_per_venue")
    sidecars = sections.get("sidecars")
    if sidecars:
        summary["sidecars_matching_register_terms"] = sidecars.get("summary", {}).get("all_match_register_terms")
    if results and dem:
        checks: JsonDict = {}
        for venue, (series, season, kind) in LAP_LENGTH_SAMPLES.items():
            sample = next(
                (
                    s
                    for s in results.get("samples", [])
                    if (s.get("series"), s.get("season"), s.get("venue"), s.get("kind"))
                    == (series, season, venue, kind)
                ),
                None,
            )
            derived = (sample or {}).get("parsed", {}).get("derived_lap_length_from_speed_m")
            centerline = dem.get("circuits", {}).get(venue, {}).get("tumftm", {}).get("centerline_length_closed_m")
            if derived and centerline:
                checks[venue] = {
                    "results_sample": f"{series} {season} {kind}",
                    "lap_length_derived_from_official_best_lap_m": derived,
                    "tumftm_centerline_length_m": centerline,
                    "relative_difference": round((centerline - derived) / derived, 5),
                }
        summary["cross_check_lap_length_vs_tumftm_centerline"] = checks
    return summary


def stale_sections(sections: JsonDict, current: JsonDict) -> dict[str, list[str]]:
    """Per section, the generating sources whose SHA-256 differs from the current sources (empty when up to date)."""
    now = current.get("sources_sha256", {})
    stale: dict[str, list[str]] = {}
    for name, section in sections.items():
        recorded = section.get("source_manifest", {}).get("sources_sha256") if isinstance(section, dict) else None
        if recorded is None:
            stale[name] = ["<no source_manifest recorded>"]
            continue
        stale[name] = sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))
    return stale


def load_report_sections() -> JsonDict:
    path = report_path()
    if not path.exists():
        return {}
    sections: JsonDict = json.loads(path.read_text(encoding="utf-8")).get("sections", {})
    return sections


def update_report(section: str, payload: JsonDict) -> Path:
    """Merge ``payload`` as ``sections[section]`` into the lane report and refresh its header and manifest."""
    path = report_path()
    sections = load_report_sections()
    sections[section] = payload
    sections = dict(sorted(sections.items()))
    manifest = build_source_manifest([f"update_report({section})"])
    report: JsonDict = {
        "report": REPORT_NAME.removesuffix(".json"),
        "milestone": 1,
        "lane": "regs",
        "generated_utc": utc_now_iso(),
        "scripts": {
            "regulations": "spikes/audits/audit_regs.py",
            "results": "spikes/audits/audit_results.py",
            "dem": "spikes/audits/audit_dem.py",
            "sidecars": "spikes/audits/audit_sidecars.py",
        },
        "run_command": "uv run --project spikes/audits python spikes/audits/<script>.py (from the repository root)",
        "gate_refs": [
            "G1: F3 TR data/setup articles verified",
            "G1: F2/F3 results archives located or recorded as unavailable",
            "G1: licence register complete (sidecar licence and research_only match docs/license_register.md §3)",
            "M1 audit: Copernicus DEM tile availability per venue used by G1, G2, G9 and the plausibility checks",
        ],
        "source_manifest": manifest,
        "sections_with_sources_changed_since_generation": stale_sections(sections, manifest),
        "summary": build_top_summary(sections),
        "sections": sections,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


__all__ = [
    "ALLOWED_DOMAIN_SUFFIXES",
    "ALLOWED_HOSTS",
    "TERMS_COPERNICUS_DEM",
    "TERMS_FIA_DOCUMENT",
    "TERMS_FIA_REGULATIONS",
    "TERMS_JOLPICA",
    "TERMS_OSM",
    "TERMS_PROMOTER_RESULTS",
    "TERMS_PROMOTER_RESULTS_RESERVED",
    "TERMS_TUMFTM",
    "DownloadRecord",
    "FetchResult",
    "JsonDict",
    "PoliteClient",
    "SourceTerms",
    "build_source_manifest",
    "copy_with_provenance",
    "data_root",
    "download_with_provenance",
    "ensure_sidecar_terms",
    "host_is_allowed",
    "load_report_sections",
    "merge_notes",
    "read_sidecar",
    "rel_to_data_root",
    "repo_root",
    "report_path",
    "sha256_file",
    "sidecar_path",
    "strip_terms_note",
    "update_report",
    "url_is_allowed",
    "utc_now_iso",
    "verify_sidecar",
    "write_derived_json",
]
