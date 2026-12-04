"""Read-only licence probe over installed Python distributions (standard library only).

The probe runs inside the interpreter of the environment it inspects (for example the WSL XLB venv through
``wsl -d Ubuntu -- <venv>/bin/python licinv_probe.py --self``) or in-process from ``licence_inventory.py`` with explicit
``site-packages`` paths. It never imports the inspected packages, never downloads anything and never writes files: it
reads
``*.dist-info`` metadata, licence files and SBOM files, and prints one JSON document on stdout.

Compatible with CPython 3.11 or newer, because the WSL environment runs a different Python than the main environment.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import platform
import re
import site
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

PROBE_SCHEMA = "adtfs-licence-probe/1"
MAX_TEXT_BYTES = 8_000_000
MAX_HITS_REPORTED = 8
MAX_LIBS_REPORTED = 80
MAX_SBOM_NAMES = 12
SNIFF_HEAD_CHARS = 4000
SNIPPET_MARKERS = frozenset({"non_commercial"})
SNIPPET_RADIUS = 90
NON_LICENCE_DIST_INFO_FILES = frozenset(
    {"METADATA", "RECORD", "WHEEL", "INSTALLER", "REQUESTED", "entry_points.txt", "top_level.txt", "direct_url.json"}
    | {"zip-safe", "namespace_packages.txt", "dependency_links.txt", "uv_cache.json", "uv_build.json", "not-zip-safe"}
)

# Markers of licence families inside licence files. Headings are matched case-sensitively on their own line so that the
# GPL references inside the MPL-2.0 or PSF texts do not count as GPL licence texts.
MARKERS: dict[str, re.Pattern[str]] = {
    "gpl_heading": re.compile(r"^[ \t]*GNU GENERAL PUBLIC LICENSE[ \t]*$", re.M),
    "lgpl_heading": re.compile(r"^[ \t]*GNU (?:LESSER|LIBRARY) GENERAL PUBLIC LICENSE[ \t]*$", re.M),
    "agpl_heading": re.compile(r"^[ \t]*GNU AFFERO GENERAL PUBLIC LICENSE[ \t]*$", re.M),
    "gpl_family_spdx": re.compile(r"\b(?:AGPL|LGPL|GPL)-[123]\.[01](?:-only|-or-later|\+)?(?![\w.])"),
    "gcc_runtime_exception": re.compile(r"GCC[ -]exception-3\.1|GCC RUNTIME LIBRARY EXCEPTION", re.I),
    "freetype_licence": re.compile(r"FreeType Project License|\bFTL\.TXT\b|\bFTL OR GPL", re.I),
    "mpl_heading": re.compile(r"^[ \t]*Mozilla Public License,? [Vv]ersion 2\.0", re.M),
    "nvidia_proprietary": re.compile(
        r"LicenseRef-NVIDIA-Proprietary|NVIDIA Proprietary|NVIDIA SOFTWARE LICENSE AGREEMENT"
        r"|License For Customer Use of NVIDIA Software",
        re.I,
    ),
    "intel_licence": re.compile(
        r"Intel Simplified Software License|INTEL END USER LICENSE AGREEMENT|Intel Software License", re.I
    ),
    # Restrictive wording only: "free for commercial and non-commercial use" and the GPL's "noncommercially" do not
    # match.
    "non_commercial": re.compile(
        r"CC[- ]BY[- ]NC|Attribution-NonCommercial|non-?commercial (?:use|purposes?) only|solely for non-?commercial"
        r"|not (?:be used )?for commercial (?:use|purposes)",
        re.I,
    ),
    "unicode_licence": re.compile(
        r"UNICODE LICENSE V3|Unicode-3\.0|UNICODE, INC\. LICENSE AGREEMENT|Unicode-DFS-2016", re.I
    ),
    "microsoft_terms": re.compile(r"MICROSOFT SOFTWARE LICENSE TERMS|Microsoft Visual C\+\+", re.I),
}
_NAME_RE = re.compile(r"^[ \t]*Name:[ \t]*(\S.*?)[ \t]*$")
_FIELD_RE = re.compile(r"^[ \t]*(Files|License):[ \t]*(\S.*?)[ \t]*$")
_SECTION_RE = re.compile(r"^[ \t]*={3,}[ \t]*([^=\s][^=]*?)[ \t]*={3,}[ \t]*$")
_PATH_HINT_RE = re.compile(r"^[ \t]*((?!\S*://)\S*[\\/]\S*(?:LICEN[CS]E|COPYING|NOTICE)\S*)[ \t]*$", re.I)
_SEPARATOR_RE = re.compile(r"^[ \t]*([=]{20,}|[-]{40,})[ \t]*$")


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def parse_components(text: str) -> list[dict[str, str]]:
    """Bundled-component entries: ``Name:`` followed by ``Files:``/``License:`` lines (numpy, scipy, torch)."""
    lines = text.splitlines()
    components: list[dict[str, str]] = []
    for index, line in enumerate(lines):
        match = _NAME_RE.match(line)
        if match is None:
            continue
        entry: dict[str, str] = {"name": match.group(1), "line": str(index + 1)}
        for follower in lines[index + 1 : index + 9]:
            if _NAME_RE.match(follower):
                break
            field = _FIELD_RE.match(follower)
            if field is not None and field.group(1).lower() not in entry:
                entry[field.group(1).lower()] = field.group(2)
        if "license" in entry:
            components.append(entry)
    return components


def sniff_licence_text(text: str) -> str | None:
    """Kind of the leading licence text: MIT, BSD-2/3-Clause, Apache-2.0, MPL-2.0, or an unspecified GPL/LGPL text.

    Only the head of the file is read, because wheels append the licences of bundled components after their own.
    """
    head = text[:SNIFF_HEAD_CHARS]
    redistribution = head.find("Redistribution and use in source and binary forms")
    if redistribution >= 0:
        clauses = head[redistribution : redistribution + 1500]
        third_clause = re.search(r"Neither the name|names of (?:its|the) contributors", clauses)
        return "BSD-3-Clause" if third_clause else "BSD-2-Clause"
    if "Permission is hereby granted, free of charge" in head:
        return "MIT"
    if "Apache License" in head and "Version 2.0" in head:
        return "Apache-2.0"
    if MARKERS["mpl_heading"].search(head):
        return "MPL-2.0"
    if MARKERS["lgpl_heading"].search(head):
        return "LGPL-unspecified"
    if MARKERS["gpl_heading"].search(head):
        return "GPL-unspecified"
    return None


def _anchors(lines: list[str]) -> tuple[list[int], list[str]]:
    positions: list[int] = []
    labels: list[str] = []
    for index, line in enumerate(lines):
        for regex, prefix in ((_NAME_RE, "Name: "), (_SECTION_RE, "section: "), (_PATH_HINT_RE, "path: ")):
            match = regex.match(line)
            if match is not None:
                positions.append(index)
                labels.append(prefix + match.group(1)[:160])
                break
        else:
            # A long separator starts a new block: hits after it are unattributed unless a later label names them.
            if _SEPARATOR_RE.match(line) and not (positions and positions[-1] == index - 1):
                positions.append(index)
                labels.append(f"unattributed block after separator at line {index + 1}")
    return positions, labels


def _snippets(text: str, regex: re.Pattern[str]) -> list[str]:
    """Up to three whitespace-normalized contexts around matches, for review of restrictive wording."""
    snippets: list[str] = []
    for match in list(regex.finditer(text))[:3]:
        start, end = max(0, match.start() - SNIPPET_RADIUS), match.end() + SNIPPET_RADIUS
        snippets.append(" ".join(text[start:end].split()))
    return snippets


def scan_markers(text: str) -> dict[str, dict[str, Any]]:
    """Count licence-family markers and attach the nearest preceding component, section or path hint."""
    lines = text.splitlines()
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    positions, labels = _anchors(lines)
    found: dict[str, dict[str, Any]] = {}
    for marker, regex in MARKERS.items():
        hits = [bisect.bisect_right(starts, match.start()) - 1 for match in regex.finditer(text)]
        if not hits:
            continue
        hints: list[str] = []
        for line_index in hits:
            anchor = bisect.bisect_right(positions, line_index) - 1
            hint = labels[anchor] if anchor >= 0 else "file start"
            if hint not in hints:
                hints.append(hint)
        found[marker] = {
            "count": len(hits),
            **({"snippets": _snippets(text, regex)} if marker in SNIPPET_MARKERS else {}),
            "lines": [index + 1 for index in hits[:MAX_HITS_REPORTED]],
            "hints": hints[:MAX_HITS_REPORTED],
            "hint_count": len(hints),
        }
    return found


def read_text(path: Path) -> str | None:
    """Text of a licence file, or ``None`` when it is too large or binary."""
    try:
        if path.stat().st_size > MAX_TEXT_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def summarize_sbom(path: Path) -> dict[str, Any]:
    """Component and licence counts of a CycloneDX or SPDX JSON SBOM."""
    record: dict[str, Any] = {"path": path.name, "sha256": sha256_bytes(path.read_bytes())}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        return record
    licences: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    if isinstance(document, dict) and document.get("bomFormat") == "CycloneDX":
        record["format"] = f"CycloneDX {document.get('specVersion')}"
        components = document.get("components") or []
        for component in components:
            names = []
            for entry in component.get("licenses") or []:
                if "expression" in entry:
                    names.append(str(entry["expression"]))
                elif isinstance(entry.get("license"), dict):
                    lic = entry["license"]
                    names.append(str(lic.get("id") or lic.get("name") or "unnamed"))
            expression = " AND ".join(names) if names else "NOASSERTION"
            licences[expression] += 1
            examples.setdefault(expression, [])
            if len(examples[expression]) < MAX_SBOM_NAMES:
                examples[expression].append(f"{component.get('name')} {component.get('version', '')}".strip())
    elif isinstance(document, dict) and "spdxVersion" in document:
        record["format"] = str(document.get("spdxVersion"))
        components = document.get("packages") or []
        for component in components:
            expression = str(component.get("licenseConcluded") or component.get("licenseDeclared") or "NOASSERTION")
            licences[expression] += 1
            examples.setdefault(expression, [])
            if len(examples[expression]) < MAX_SBOM_NAMES:
                examples[expression].append(f"{component.get('name')} {component.get('versionInfo', '')}".strip())
    else:
        record["format"] = "unknown"
        components = []
    record["component_count"] = len(components)
    record["licence_counts"] = dict(sorted(licences.items()))
    record["component_examples_by_licence"] = dict(sorted(examples.items()))
    return record


def probe_distribution(dist: metadata.Distribution) -> dict[str, Any]:
    """Licence evidence of one installed distribution."""
    meta = dist.metadata
    licence_field = (meta.get("License") or "").strip()
    record: dict[str, Any] = {
        "name": meta.get("Name"),
        "version": meta.get("Version"),
        "metadata": {
            "license_expression": meta.get("License-Expression"),
            "license_field_first_line": licence_field.splitlines()[0][:200] if licence_field else None,
            "license_field_line_count": len(licence_field.splitlines()),
            "license_field_sha256": sha256_bytes(licence_field.encode("utf-8")) if licence_field else None,
            "license_classifiers": [c for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")],
            "license_files_declared": meta.get_all("License-File") or [],
        },
    }
    if licence_field:
        record["metadata"]["license_field_components"] = parse_components(licence_field)
        record["metadata"]["license_field_markers"] = scan_markers(licence_field)
        record["metadata"]["license_field_text_kind"] = sniff_licence_text(licence_field)
    dist_path = Path(str(getattr(dist, "_path", "")))
    record["dist_info"] = dist_path.name
    installer = dist.read_text("INSTALLER")
    record["installer"] = installer.strip() if installer else None
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        try:
            info = json.loads(direct_url)
            record["direct_url"] = {
                "scheme": str(info.get("url", "")).split(":", 1)[0],
                "editable": bool((info.get("dir_info") or {}).get("editable", False)),
            }
        except ValueError:
            record["direct_url"] = {"scheme": "unparsable", "editable": False}
    licence_files: list[dict[str, Any]] = []
    sboms: list[dict[str, Any]] = []
    if dist_path.is_dir():
        for path in sorted(p for p in dist_path.rglob("*") if p.is_file()):
            relative = path.relative_to(dist_path).as_posix()
            if relative.startswith("sboms/") and path.suffix == ".json":
                sboms.append(summarize_sbom(path))
                continue
            if relative in NON_LICENCE_DIST_INFO_FILES:
                continue
            entry: dict[str, Any] = {"path": relative, "size_bytes": path.stat().st_size}
            text = read_text(path)
            if text is None:
                entry["skipped"] = "binary or larger than the probe limit"
            else:
                entry["sha256"] = sha256_bytes(path.read_bytes())
                entry["components"] = parse_components(text)
                entry["markers"] = scan_markers(text)
                entry["text_kind"] = sniff_licence_text(text)
            licence_files.append(entry)
    record["licence_files"] = licence_files
    record["sboms"] = sboms
    libs: list[str] = []
    for file in dist.files or []:
        head = str(file).replace("\\", "/").split("/", 1)[0]
        if head.endswith(".libs") and "/" in str(file).replace("\\", "/"):
            libs.append(str(file).replace("\\", "/"))
    record["bundled_library_files"] = sorted(libs)[:MAX_LIBS_REPORTED]
    record["bundled_library_file_count"] = len(libs)
    return record


def probe_site_packages(paths: list[Path]) -> dict[str, Any]:
    """Probe every distribution found on ``paths`` (sorted by name)."""
    distributions = sorted(
        metadata.distributions(path=[str(p) for p in paths]),
        key=lambda d: (str(d.metadata.get("Name") or "").lower(), str(d.metadata.get("Version"))),
    )
    return {
        "site_packages": [str(p) for p in paths],
        "distribution_count": len(distributions),
        "distributions": [probe_distribution(dist) for dist in distributions],
    }


_RESTRICTIVE_DEP5_RE = re.compile(r"non-?commercial|proprietary|no-?deriv|nvidia", re.I)
_FAMILY_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AGPL", re.compile(r"\bAGPL", re.I)),
    ("LGPL", re.compile(r"\bLGPL", re.I)),
    ("GPL", re.compile(r"(?<![AL])\bGPL", re.I)),
    ("MPL", re.compile(r"\bMPL", re.I)),
    ("Apache", re.compile(r"Apache", re.I)),
    ("BSD", re.compile(r"\bBSD", re.I)),
    ("MIT/Expat/X11", re.compile(r"\bMIT\b|Expat|\bX11\b", re.I)),
    ("Artistic", re.compile(r"Artistic", re.I)),
    ("public-domain", re.compile(r"public[- ]domain", re.I)),
)


def licence_families(value: str) -> set[str]:
    """Licence families named in one DEP-5 ``License:`` value (``other`` when none matches)."""
    families = {family for family, regex in _FAMILY_RES if regex.search(value)}
    return families or {"other"}


def _dep5_licences(text: str) -> set[str]:
    licences: set[str] = set()
    for line in text.splitlines():
        if line.startswith("License:"):
            value = line[len("License:") :].strip()
            if value:
                licences.add(value)
    return licences


def probe_dpkg(
    status_path: Path = Path("/var/lib/dpkg/status"), doc_root: Path = Path("/usr/share/doc")
) -> dict[str, Any]:
    """Licence summary of installed Debian/Ubuntu packages from their ``copyright`` files (DEP-5 ``License:`` lines)."""
    if not status_path.is_file():
        return {"available": False}
    packages: list[tuple[str, str]] = []
    block: dict[str, str] = {}
    for line in [*status_path.read_text(encoding="utf-8", errors="replace").splitlines(), ""]:
        if not line.strip():
            if block.get("Status", "").endswith("install ok installed") and "Package" in block:
                packages.append((block["Package"], block.get("Version", "")))
            block = {}
        elif not line.startswith((" ", "\t")) and ":" in line:
            key, value = line.split(":", 1)
            block[key] = value.strip()
    family_counts: Counter[str] = Counter()
    distinct_values: set[str] = set()
    restrictive: dict[str, list[str]] = {}
    without_copyright: list[str] = []
    without_licence_lines: list[str] = []
    for name, _version in packages:
        copyright_file = doc_root / name.split(":", 1)[0] / "copyright"
        if not copyright_file.is_file():
            without_copyright.append(name)
            continue
        licences = _dep5_licences(copyright_file.read_text(encoding="utf-8", errors="replace"))
        if not licences:
            without_licence_lines.append(name)
        distinct_values.update(licences)
        family_counts.update({family for value in licences for family in licence_families(value)})
        for value in licences:
            if _RESTRICTIVE_DEP5_RE.search(value):
                restrictive.setdefault(value, []).append(name)
    os_release: dict[str, str] = {}
    release_file = Path("/etc/os-release")
    if release_file.is_file():
        for line in release_file.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                os_release[key] = value.strip().strip('"')
    return {
        "available": True,
        "os_release_pretty_name": os_release.get("PRETTY_NAME"),
        "installed_package_count": len(packages),
        "packages_without_copyright_file": sorted(without_copyright),
        "packages_without_dep5_license_lines": len(without_licence_lines),
        "dep5_distinct_license_values": len(distinct_values),
        "dep5_license_family_package_counts": dict(sorted(family_counts.items())),
        "dep5_restrictive_license_values": {value: sorted(names) for value, names in sorted(restrictive.items())},
        "common_licenses_dir": sorted(p.name for p in Path("/usr/share/common-licenses").glob("*")),
    }


def interpreter_record() -> dict[str, Any]:
    """Interpreter and platform of the running probe."""
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "prefix": sys.prefix,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: print the probe JSON on stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site_packages", nargs="*", type=Path, help="site-packages directories to probe")
    parser.add_argument("--self", dest="probe_self", action="store_true", help="probe the running interpreter's env")
    parser.add_argument("--dpkg", action="store_true", help="also summarize Debian package copyright files")
    args = parser.parse_args(argv)
    paths: list[Path] = list(args.site_packages)
    if args.probe_self:
        paths.extend(Path(p) for p in site.getsitepackages() if Path(p).is_dir())
    document: dict[str, Any] = {
        "schema": PROBE_SCHEMA,
        "probe_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "started_utc": datetime.now(UTC).isoformat(),
        "interpreter": interpreter_record(),
    }
    document.update(probe_site_packages(paths))
    if args.dpkg:
        document["dpkg"] = probe_dpkg()
    document["finished_utc"] = datetime.now(UTC).isoformat()
    sys.stdout.write(json.dumps(document, sort_keys=True))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
