"""Licence inventory of the WSL2 XLB venv and of the Ubuntu packages, from installed metadata only (no network).

Runs inside WSL2 with the venv interpreter. For every distribution in the venv it records the version, the
core-metadata ``License-Expression`` and ``License`` fields, the licence classifiers, the licence files shipped in the
wheel (path, size, SHA-256), GPL-family identifiers mentioned inside those files (bundled components, register Q22) and
a coarse class of the declared licence: ``permissive``, ``weak_copyleft``, ``copyleft``, ``proprietary`` or
``unknown``. For the
distro it records ``/etc/os-release``, the kernel release, the number of installed dpkg packages and a tally of the
``License:`` short names in their machine-readable ``/usr/share/doc/<package>/copyright`` files.

Usage: python licence_inventory.py OUT.json
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

LICENCE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT)[^/]*$", re.IGNORECASE)
PROPRIETARY = re.compile(r"proprietary|NVIDIA Software License|LicenseRef-NVIDIA", re.IGNORECASE)
COPYLEFT = re.compile(r"(?<!L)GPL|AGPL|GNU General Public", re.IGNORECASE)
WEAK = re.compile(r"LGPL|MPL|Mozilla Public|EPL|Lesser General", re.IGNORECASE)
PERMISSIVE = re.compile(
    r"MIT|BSD|Apache|ISC|PSF|Python Software Foundation|Unlicense|CC0|Zlib|HPND|Public Domain|MIT-CMU", re.IGNORECASE
)
DEP5_LICENSE = re.compile(r"^License:\s*(\S.*)$", re.MULTILINE)
BUNDLED_MENTION = re.compile(
    r"\b((?:A|L)?GPL-\d(?:\.\d)?(?:-or-later|-only|\+)?(?:\s+WITH\s+[A-Za-z0-9.-]+)?|GCC-exception-\d\.\d)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(texts: list[str]) -> str:
    joined = " | ".join(t for t in texts if t)
    if not joined:
        return "unknown"
    if PROPRIETARY.search(joined):
        return "proprietary"
    if WEAK.search(joined):
        return "weak_copyleft"
    if COPYLEFT.search(joined):
        return "copyleft"
    if PERMISSIVE.search(joined):
        return "permissive"
    return "unknown"


def distribution_record(dist: metadata.Distribution) -> dict[str, Any]:
    meta = dist.metadata
    expression = meta.get("License-Expression")
    licence = meta.get("License")
    classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License")]
    declared_files = meta.get_all("License-File") or []
    files: list[dict[str, Any]] = []
    for entry in dist.files or []:
        name = str(entry)
        if not LICENCE_FILE.search(name) or name.endswith((".py", ".pyc")):
            continue
        path = Path(str(dist.locate_file(entry)))
        if path.is_file():
            files.append({"path": name, "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    licence_head = None if licence is None else licence.strip().splitlines()[0][:200] if licence.strip() else ""
    first_licence_line = None
    if files:
        first = Path(str(dist.locate_file(files[0]["path"])))
        lines = [
            line.strip() for line in first.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
        ]
        first_licence_line = lines[0][:200] if lines else None
    mentions: set[str] = set()
    for item in files:
        text = Path(str(dist.locate_file(item["path"]))).read_text(encoding="utf-8", errors="replace")
        mentions.update(m.group(1) for m in BUNDLED_MENTION.finditer(text))
    evidence = [expression or "", licence_head or "", " ".join(classifiers)]
    if not any(evidence) and first_licence_line:
        evidence.append(first_licence_line)
    return {
        "name": meta["Name"],
        "version": meta["Version"],
        "license_expression": expression,
        "license_field_first_line": licence_head,
        "license_classifiers": classifiers,
        "license_files_declared": declared_files,
        "license_files": files,
        "first_line_of_first_licence_file": first_licence_line,
        "bundled_licence_mentions": sorted(mentions),
        "class": classify(evidence),
        "has_licence_evidence": bool(expression or licence_head or classifiers or files),
    }


def dpkg_tally() -> dict[str, Any]:
    listing = subprocess.run(
        ["dpkg-query", "-W", "-f=${Package}\n"], capture_output=True, text=True, check=False, timeout=120
    )
    packages = sorted({line.strip() for line in listing.stdout.splitlines() if line.strip()})
    tally: dict[str, int] = {}
    machine_readable = 0
    missing = 0
    for package in packages:
        copyright_file = Path("/usr/share/doc") / package / "copyright"
        if not copyright_file.is_file():
            missing += 1
            continue
        text = copyright_file.read_text(encoding="utf-8", errors="replace")
        names = {m.group(1).strip() for m in DEP5_LICENSE.finditer(text)}
        if not names:
            continue
        machine_readable += 1
        for name in names:
            tally[name] = tally.get(name, 0) + 1
    top = dict(sorted(tally.items(), key=lambda item: (-item[1], item[0]))[:40])
    return {
        "installed_packages": len(packages),
        "packages_with_machine_readable_copyright": machine_readable,
        "packages_without_copyright_file": missing,
        "license_short_name_tally_top40": top,
        "distinct_license_short_names": len(tally),
    }


def main() -> int:
    out = Path(sys.argv[1])
    records = sorted((distribution_record(d) for d in metadata.distributions()), key=lambda r: r["name"].lower())
    classes: dict[str, list[str]] = {}
    for record in records:
        classes.setdefault(record["class"], []).append(f"{record['name']}=={record['version']}")
    os_release = dict(
        line.split("=", 1)
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines()
        if "=" in line and line[0].isalpha()
    )
    base_files = Path("/usr/share/doc/base-files/copyright")
    result = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "kernel_release": platform.release(),
        "os_release": {k: v.strip('"') for k, v in os_release.items() if k in {"PRETTY_NAME", "VERSION_ID", "ID"}},
        "distributions": records,
        "distribution_count": len(records),
        "by_class": classes,
        "without_licence_evidence": [r["name"] for r in records if not r["has_licence_evidence"]],
        "ubuntu": {
            **dpkg_tally(),
            "base_files_copyright_sha256": sha256(base_files) if base_files.is_file() else None,
            "base_files_licenses": sorted(
                {m.group(1).strip() for m in DEP5_LICENSE.finditer(base_files.read_text(encoding="utf-8"))}
            )
            if base_files.is_file()
            else None,
        },
        "method": "importlib.metadata of the venv interpreter and dpkg-query/copyright files of the distro; no network",
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"distribution_count": len(records), "by_class": {k: len(v) for k, v in classes.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
