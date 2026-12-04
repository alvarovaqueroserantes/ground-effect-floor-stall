"""Provenance-sidecar audit of ``ADTFS_DATA_ROOT`` against the licence register and the download allowlist.

Read-only. Checks the proposed G1 licence criterion 3 ("every file under ``ADTFS_DATA_ROOT`` has a provenance sidecar
whose ``licence`` and ``research_only`` values match register section 3") and the host rules of
``docs/data_sources.md``.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

SIDECAR_SUFFIX: Final = ".provenance.json"
PICKLE_SUFFIXES: Final = (".pkl", ".pickle", ".ff1pkl")
_HOST_TOKEN_RE: Final = re.compile(r"`([a-z0-9][a-z0-9.-]*\.[a-z]{2,}(?:/[A-Za-z0-9._/-]*)?)`")
_HOST_CHAIN_RE: Final = re.compile(r"Host chain:\s*(.+?)\.(?:\s|$)")
WATCHED_SOURCE_NEEDLES: Final = ("tracinginsights", "racecar", "gist.github.com", "f1schedule", "openf1")
MAX_EXAMPLES: Final = 5
BARE_IDENTIFIER: Final = "<bare SPDX or LicenseRef expression>"
_BARE_EXPRESSION_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+-]*(?: (?:AND|OR|WITH) [A-Za-z0-9][A-Za-z0-9.+-]*)*$")


@dataclass(frozen=True, slots=True)
class Allowlist:
    """Hosts (optionally with a path prefix) of ``docs/data_sources.md`` and the redirect-only hosts."""

    entries: tuple[str, ...]
    redirect_only: tuple[str, ...]
    redirect_origins: tuple[str, ...] = ("huggingface.co",)

    def allows(self, host: str, path: str = "/") -> bool:
        """True when ``host`` (with URL ``path``) is covered by a direct allowlist entry.

        A bare domain entry also covers its ``www.`` host; any other subdomain must be listed on its own.
        """
        host = host.lower()
        for entry in self.entries:
            entry_host, _, entry_path = entry.partition("/")
            if host not in {entry_host, f"www.{entry_host}"}:
                continue
            if not entry_path or path.lstrip("/").startswith(entry_path):
                return True
        return False

    def allows_redirect_target(self, origin_host: str, final_host: str) -> bool:
        """True when ``final_host`` is redirect-only and the redirect chain started at an allowed origin."""
        return final_host.lower() in self.redirect_only and origin_host.lower() in self.redirect_origins


def parse_allowlist(markdown: str) -> Allowlist:
    """Parse the ``## Download allowlist`` bullets: backticked hosts; the "Redirect-only" bullet lists those hosts."""
    section = markdown.split("## Download allowlist", 1)[-1].split("\n## ", 1)[0]
    entries: list[str] = []
    redirect_only: list[str] = []
    for line in section.splitlines():
        if not line.startswith("- **"):
            continue
        tokens = _HOST_TOKEN_RE.findall(line)
        if "redirect-only" in line.lower():
            redirect_only.extend(token for token in tokens if "/" not in token)
        else:
            entries.extend(tokens)
    return Allowlist(tuple(dict.fromkeys(entries)), tuple(dict.fromkeys(redirect_only)))


@dataclass(frozen=True, slots=True)
class SidecarRule:
    """Expected sidecar values for data files under a path pattern (register section 3)."""

    patterns: tuple[str, ...]
    licence: str | None
    research_only: bool | None
    owner_lane: str
    register_ref: str
    forbidden: bool = False
    source_prefix: str | None = None


# First matching rule wins. ``licence`` is the bare SPDX or LicenseRef identifier that register rule 6 makes binding.
SIDECAR_RULES: Final[tuple[SidecarRule, ...]] = (
    SidecarRule(("raw/results/f3/*",), None, None, "regs", "D4; register section 3.2 and Q13", forbidden=True),
    SidecarRule(
        ("raw/results/*technical_delegates_report*",),
        "LicenseRef-FIA-copyright",
        False,
        "regs",
        "register section 3.2 (FIA stewards and Technical Delegate documents)",
    ),
    SidecarRule(("raw/results/f2/*",), "LicenseRef-promoter-copyright", False, "regs", "D4; register section 3.2"),
    SidecarRule(
        ("raw/regulations/*", "processed/audits/regulations/*"),
        "LicenseRef-FIA-copyright",
        False,
        "regs",
        "register section 3.2 (FIA technical regulations)",
    ),
    SidecarRule(
        ("raw/fastf1/*", "processed/audits/fastf1/*", "processed/fastf1/*"),
        "LicenseRef-F1-timing-data-rights-unclear",
        True,
        "ingest/fastf1",
        "register section 3.1 (FastF1 row)",
    ),
    SidecarRule(("raw/acgym/reference/*",), "MIT", False, "acgym", "register section 3.1 (data/paths.yml row)"),
    SidecarRule(("raw/acgym/*", "processed/acgym/*"), "CC-BY-4.0", False, "acgym", "register section 3.1 (AC-gym)"),
    SidecarRule(("raw/*/tumftm/*",), "LGPL-3.0", False, "regs", "register section 3.1 (TUMFTM; Q9)"),
    SidecarRule(("raw/*/osm/*",), "ODbL-1.0", False, "regs", "register section 3.1 (OSM)"),
    SidecarRule(
        ("raw/*/jolpica/*",), "LicenseRef-Jolpica-F1-data-unverified", True, "regs", "register section 3.1 (Jolpica)"
    ),
    SidecarRule(("raw/dem/*",), "LicenseRef-Copernicus-DEM", False, "regs", "register section 3.1 (Copernicus; Q7)"),
    SidecarRule(
        ("cfd/*/licences/*",),
        BARE_IDENTIFIER,
        False,
        "cfd",
        "register section 3.5 (third-party licence texts kept as evidence)",
        source_prefix="https://",
    ),
    SidecarRule(
        ("cfd/*",),
        "GPL-3.0-or-later",
        False,
        "cfd",
        "register section 3.5 (OpenFOAM tutorial)",
        source_prefix="docker:",
    ),
    SidecarRule(
        ("cfd/*",), "LicenseRef-ADTFS-proprietary", False, "cfd", "register section 3.5 (self-generated outputs)"
    ),
    SidecarRule(("processed/*",), "LicenseRef-ADTFS-proprietary", False, "owning lane", "register section 3.5"),
)
# Files that need no sidecar: caches and self-generated request ledgers are not downloads (CLAUDE.md; D5 Q2).
SIDECAR_EXEMPTIONS: Final[dict[str, str]] = {
    "cache/*": "first-party cache written by the ingest tool with its JSON serializer (D5, Q2)",
    "numba_cache/*": "compiled-code cache, not data",
    ".gpu.lock": "GPU lock file",
    "*/ingest_attempts.jsonl": "self-generated request ledger, not a download",
}


def _rule_for(relative: str, source_url: str) -> SidecarRule | None:
    for rule in SIDECAR_RULES:
        if any(fnmatch.fnmatchcase(relative, pattern) for pattern in rule.patterns) and (
            rule.source_prefix is None or source_url.startswith(rule.source_prefix)
        ):
            return rule
    return None


def _licence_matches(rule: SidecarRule, licence: str) -> bool:
    if rule.licence == BARE_IDENTIFIER:
        return bool(_BARE_EXPRESSION_RE.match(licence))
    return licence == rule.licence


def _hosts_of(record: Mapping[str, Any]) -> tuple[str | None, str, list[str]]:
    """Origin host, URL path and every host the sidecar names (source URL, ``final_host``, host chain in notes)."""
    source_url = str(record.get("source_url", ""))
    hosts: list[str] = []
    origin: str | None = None
    path = "/"
    if source_url.startswith(("http://", "https://")):
        parts = urlsplit(source_url)
        origin = (parts.hostname or "").lower()
        path = parts.path or "/"
        hosts.append(origin)
    elif source_url.startswith("docker://"):
        origin = "registry-1.docker.io"
        hosts.append(origin)
    final_host = record.get("final_host")
    if isinstance(final_host, str) and final_host:
        hosts.append(final_host.lower())
    match = _HOST_CHAIN_RE.search(str(record.get("notes", "")))
    if match is not None:
        hosts.extend(host.strip().lower() for host in match.group(1).split("->") if host.strip())
    return origin, path, list(dict.fromkeys(hosts))


@dataclass
class _Group:
    files: int = 0
    licences: Counter[str] = field(default_factory=Counter)
    research_only: Counter[str] = field(default_factory=Counter)
    mismatches: int = 0
    examples: list[str] = field(default_factory=list)
    rule: SidecarRule | None = None


def _prefix(relative: str) -> str:
    parts = relative.split("/")
    depth = 3 if parts[0] in {"raw", "processed"} and len(parts) > 3 else 2
    return "/".join(parts[:depth]) if len(parts) > depth else "/".join(parts[:-1]) or parts[0]


def audit_data_root(data_root: Path, allowlist: Allowlist) -> dict[str, Any]:
    """Sidecar presence, licence and research-only values, hosts and forbidden files under ``data_root``."""
    if not data_root.is_dir():
        return {"data_root_exists": False}
    groups: dict[str, _Group] = defaultdict(_Group)
    without_sidecar: Counter[str] = Counter()
    exempt: Counter[str] = Counter()
    pickles: list[str] = []
    forbidden: list[dict[str, Any]] = []
    host_counts: Counter[str] = Counter()
    host_violations: list[dict[str, str]] = []
    final_host_missing: Counter[str] = Counter()
    suffixes_acgym: Counter[str] = Counter()
    unreadable: list[str] = []
    watched: Counter[str] = Counter()
    for path in sorted(p for p in data_root.rglob("*") if p.is_file()):
        relative = path.relative_to(data_root).as_posix()
        if relative.endswith(SIDECAR_SUFFIX):
            continue
        if path.suffix.lower() in PICKLE_SUFFIXES:
            pickles.append(relative)
        if relative.startswith("raw/acgym/"):
            suffixes_acgym[path.name if path.suffix in {".csv", ".yml", ".json"} else path.suffix] += 1
        sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
        if not sidecar.is_file():
            reason = next(
                (why for pattern, why in SIDECAR_EXEMPTIONS.items() if fnmatch.fnmatchcase(relative, pattern)), None
            )
            (exempt if reason else without_sidecar)[_prefix(relative)] += 1
            continue
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            unreadable.append(relative)
            continue
        source_url = str(record.get("source_url", ""))
        for needle in WATCHED_SOURCE_NEEDLES:
            if needle in source_url.lower():
                watched[needle] += 1
        rule = _rule_for(relative, source_url)
        key = f"{_prefix(relative)} [{rule.register_ref if rule else 'no rule'}]"
        group = groups[key]
        group.rule = rule
        group.files += 1
        licence = str(record.get("licence"))
        group.licences[licence] += 1
        group.research_only[str(record.get("research_only"))] += 1
        if rule is not None and rule.forbidden:
            forbidden.append({"file": relative, "rule": rule.register_ref, "owner_lane": rule.owner_lane})
        elif (
            rule is None or not _licence_matches(rule, licence) or record.get("research_only") is not rule.research_only
        ):
            group.mismatches += 1
            if len(group.examples) < MAX_EXAMPLES:
                group.examples.append(relative)
        origin, url_path, hosts = _hosts_of(record)
        for host in hosts:
            host_counts[host] += 1
            allowed = allowlist.allows(host, url_path if host == origin else "/") or (
                origin is not None and host != origin and allowlist.allows_redirect_target(origin, host)
            )
            if not allowed and len(host_violations) < 50:
                host_violations.append({"file": relative, "host": host})
        if origin == "huggingface.co" and relative.startswith("raw/acgym/data_sets/"):
            chain_hosts = [host for host in hosts if host != origin]
            if chain_hosts and not record.get("final_host"):
                final_host_missing[_prefix(relative)] += 1
    rows: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        rule = group.rule
        rows.append(
            {
                "group": key,
                "files_with_sidecar": group.files,
                "expected_licence": None if rule is None else rule.licence,
                "expected_research_only": None if rule is None else rule.research_only,
                "forbidden": bool(rule and rule.forbidden),
                "owner_lane": None if rule is None else rule.owner_lane,
                "observed_licences": dict(group.licences),
                "observed_research_only": dict(group.research_only),
                "mismatching_files": group.mismatches,
                "mismatch_examples": group.examples,
            }
        )
    mismatching = sum(row["mismatching_files"] for row in rows)
    return {
        "data_root_exists": True,
        "files_with_sidecar": sum(row["files_with_sidecar"] for row in rows),
        "groups": rows,
        "sidecar_value_mismatches": mismatching,
        "files_without_sidecar": dict(without_sidecar),
        "files_without_sidecar_exempt": dict(exempt),
        "sidecar_exemptions": SIDECAR_EXEMPTIONS,
        "unreadable_sidecars": unreadable,
        "forbidden_files_present": forbidden,
        "pickle_like_files": pickles,
        "observed_hosts": dict(sorted(host_counts.items())),
        "host_violations": host_violations,
        "acgym_redirected_downloads_without_final_host_field": dict(final_host_missing),
        "acgym_raw_file_kinds": dict(sorted(suffixes_acgym.items())),
        "watched_source_url_counts": {needle: watched.get(needle, 0) for needle in WATCHED_SOURCE_NEEDLES},
        "criterion3_sidecar_values_match_register": mismatching == 0 and not without_sidecar and not unreadable,
    }
