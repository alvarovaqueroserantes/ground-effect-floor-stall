"""M1 licence inventory (licence register section 2.6) and licence-question status report for gate G1.

Run from the repository root with the main environment (standard library only, no network access)::

    uv run --no-sync python tools/licence_inventory/licence_inventory.py

It reads installed metadata of every existing Python environment (the WSL XLB venv through ``wsl -d Ubuntu`` with that
venv's own Python), classifies each distribution and each bundled component against register section 1.2, records the
licence evidence of the external tools, audits the provenance sidecars under ``ADTFS_DATA_ROOT``, evaluates the closure
checks of questions Q1-Q23 and writes ``validation/reports/audit_licences.json``. Nothing is downloaded, installed,
modified or deleted. The only code executed inside inspected environments is ``PIL.features.version`` (to learn whether
optional GPL/LGPL components listed in the pillow SBOM are built in).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))

import licinv_probe
from licinv_classify import (
    classify_expression,
    declared_licence,
    phrase_to_expression,
    worst_class,
)
from licinv_questions import QUESTIONS, evaluate_questions
from licinv_sidecars import audit_data_root, parse_allowlist

REPO: Final = Path(__file__).resolve().parents[2]
TOOL_DIR: Final = Path(__file__).resolve().parent
REPORT_PATH: Final = REPO / "validation" / "reports" / "audit_licences.json"
RUN_DATE: Final = "2026-09-16"
W_APPROVED_PACKAGES: Final = frozenset({"hypothesis", "pathspec", "certifi", "tqdm"})
GPL_CONVERTER_PACKAGES: Final = frozenset({"gotzl-ldparser", "adtfs-ld-convert"})
PILLOW_OPTIONAL_FEATURES: Final = ("libimagequant", "fribidi", "raqm")
GCC_EXPRESSION: Final = "GPL-3.0-or-later WITH GCC-exception-3.1"
SUBPROCESS_TIMEOUT_S: Final = 900
DOCKER_SECTION_4_2: Final = "Specific License Limitations for Standalone use of Docker Desktop"

# Licences the register states for named packages (sections 2.1-2.5, 4). Compared with the normalized declared licence.
REGISTER_CLAIMS: Final[dict[str, dict[str, str]]] = {
    "main": {
        "numpy": "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "scipy": "BSD-3-Clause",
        "numba": "BSD-2-Clause", "pandas": "BSD-3-Clause", "pyarrow": "Apache-2.0", "pydantic": "MIT",
        "pydantic-settings": "MIT", "pyyaml": "MIT", "torch": "BSD-3-Clause", "warp-lang": "Apache-2.0",
        "nvidia-ml-py": "BSD-3-Clause", "psutil": "BSD-3-Clause", "matplotlib": "LicenseRef-Matplotlib",
        "plotly": "MIT", "typer": "MIT", "rich": "MIT", "llvmlite": "BSD-2-Clause AND Apache-2.0 WITH LLVM-exception",
        "pydantic-core": "MIT", "python-dotenv": "BSD-3-Clause", "pytest": "MIT", "pytest-cov": "MIT",
        "coverage": "Apache-2.0", "hypothesis": "MPL-2.0", "ruff": "MIT", "mypy": "MIT", "pathspec": "MPL-2.0",
        "librt": "MIT", "ast-serialize": "MIT", "types-pyyaml": "Apache-2.0", "types-psutil": "Apache-2.0",
        "pillow": "MIT-CMU", "jsonschema": "MIT", "attrs": "MIT", "jsonschema-specifications": "MIT",
        "referencing": "MIT", "rpds-py": "MIT",
    },
    "ingest": {
        "fastf1": "MIT", "pandas": "BSD-3-Clause", "numpy": "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
        "pyarrow": "Apache-2.0", "pytest": "MIT", "hypothesis": "MPL-2.0", "certifi": "MPL-2.0",
        "signalrcore": "MIT", "colorama": "BSD-3-Clause", "iniconfig": "MIT", "pluggy": "MIT",
        "pygments": "BSD-2-Clause", "sortedcontainers": "Apache-2.0",
    },
    "ld_convert": {
        "gotzl-ldparser": "GPL-3.0-only", "huggingface-hub": "Apache-2.0", "hf-xet": "Apache-2.0",
        "defusedxml": "PSF-2.0", "tqdm": "MPL-2.0 AND MIT",
        "numpy": "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
        "pyarrow": "Apache-2.0", "pyyaml": "MIT", "anyio": "MIT", "certifi": "MPL-2.0", "click": "BSD-3-Clause",
        "colorama": "BSD-3-Clause", "filelock": "MIT", "fsspec": "BSD-3-Clause", "h11": "MIT",
        "httpcore": "BSD-3-Clause", "httpx": "BSD-3-Clause", "idna": "BSD-3-Clause",
        "packaging": "Apache-2.0 OR BSD-2-Clause", "typing-extensions": "PSF-2.0", "pytest": "MIT", "mypy": "MIT",
        "types-pyyaml": "Apache-2.0", "types-defusedxml": "Apache-2.0", "iniconfig": "MIT", "pluggy": "MIT",
        "pygments": "BSD-2-Clause", "librt": "MIT", "ast-serialize": "MIT", "mypy-extensions": "MIT",
        "pathspec": "MPL-2.0",
    },
    "uv_with": {
        "pdfplumber": "MIT", "pdfminer-six": "MIT", "pillow": "MIT-CMU", "charset-normalizer": "MIT",
        "cryptography": "Apache-2.0 OR BSD-3-Clause", "cffi": "MIT-0", "pycparser": "BSD-3-Clause",
        "httpx": "BSD-3-Clause", "httpcore": "BSD-3-Clause", "h11": "MIT", "anyio": "MIT", "idna": "BSD-3-Clause",
        "certifi": "MPL-2.0", "typing-extensions": "PSF-2.0", "jsonschema": "MIT", "attrs": "MIT",
        "jsonschema-specifications": "MIT", "referencing": "MIT", "rpds-py": "MIT",
    },
    "uv_cache_wheels": {"hatchling": "MIT"},
    "wsl_xlb": {"xlb": "Apache-2.0", "jax": "Apache-2.0", "jaxlib": "Apache-2.0", "warp-lang": "Apache-2.0"},
}  # fmt: skip


def canonical(name: str) -> str:
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    """Current UTC time, ISO 8601."""
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Environment:
    """One Python environment (or wheel store) to inventory."""

    name: str
    kind: str
    location: str
    site_packages: list[Path] = field(default_factory=list)
    python: Path | None = None
    wsl_distro: str | None = None
    wsl_python: str | None = None
    notes: str = ""


def _pyvenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    cfg = path / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def _local_env(name: str, kind: str, venv: Path, notes: str = "") -> Environment:
    python = venv / "Scripts" / "python.exe"
    return Environment(
        name=name,
        kind=kind,
        location=str(venv),
        site_packages=[venv / "Lib" / "site-packages"],
        python=python if python.is_file() else None,
        notes=notes,
    )


def uv_cache_dir() -> Path:
    """uv cache directory (``UV_CACHE_DIR`` or the Windows default)."""
    override = os.environ.get("UV_CACHE_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "uv" / "cache"


def discover_environments() -> tuple[list[Environment], list[dict[str, str]]]:
    """Every existing environment, plus planned environments that do not exist yet."""
    envs: list[Environment] = []
    if (REPO / ".venv" / "pyvenv.cfg").is_file():
        envs.append(_local_env("main", "main", REPO / ".venv"))
    for parent in (REPO / "tools", REPO / "spikes"):
        for project in sorted(p for p in parent.iterdir() if p.is_dir()):
            if (project / ".venv" / "pyvenv.cfg").is_file():
                label = project.name if parent.name == "tools" else f"spikes_{project.name}"
                kind = {"ingest_fastf1": "ingest", "ld_convert": "ld_convert"}.get(project.name, "project")
                envs.append(_local_env(label if kind == "project" else kind, kind, project / ".venv"))
    for extra in (REPO / "benchmarks" / ".venv", REPO / "video" / ".venv"):
        if (extra / "pyvenv.cfg").is_file():
            envs.append(_local_env(extra.parent.name, "project", extra))
    archive = uv_cache_dir() / "archive-v0"
    wheel_dirs: list[Path] = []
    if archive.is_dir():
        for entry in sorted(p for p in archive.iterdir() if p.is_dir()):
            if (entry / "pyvenv.cfg").is_file():
                envs.append(_local_env(f"uv_with:{entry.name}", "uv_with", entry, "cached `uv run --with` environment"))
            elif any(entry.glob("*.dist-info")):
                wheel_dirs.append(entry)
    if wheel_dirs:
        envs.append(
            Environment(
                name="uv_cache_wheels",
                kind="uv_cache_wheels",
                location=str(archive),
                site_packages=wheel_dirs,
                notes="every unpacked wheel in the uv cache, including the hatchling build backend",
            )
        )
    wsl = _wsl_target()
    if wsl is not None:
        envs.append(wsl)
    planned = [
        {"name": "comparator", "status": "absent", "note": "onnxruntime-gpu comparator venv is created at M10"},
        {"name": "video", "status": "absent" if not (REPO / "video" / ".venv").is_dir() else "present"},
    ]
    return envs, planned


def _wsl_target() -> Environment | None:
    report = REPO / "validation" / "reports" / "spike_cfd_toolchain.json"
    distro, venv = "Ubuntu", os.environ.get("ADTFS_XLB_ROOT", "/tmp/adtfs-xlb") + "/venv"
    if report.is_file():
        section = json.loads(report.read_text(encoding="utf-8")).get("sections", {}).get("xlb_wsl2", {})
        distro = str(section.get("distro") or distro)
        venv = str((section.get("setup") or {}).get("venv") or venv)
    return Environment(
        name="wsl_xlb",
        kind="wsl_xlb",
        location=f"wsl -d {distro}: {venv}",
        wsl_distro=distro,
        wsl_python=f"{venv}/bin/python",
        notes="CFD XLB venv in WSL2, probed with its own Python and importlib.metadata",
    )


def to_wsl_path(path: Path) -> str:
    """``C:\\x\\y`` -> ``/mnt/c/x/y``."""
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    return f"/mnt/{drive}/" + "/".join(resolved.parts[1:])


def run_subprocess(args: list[str], timeout: float = SUBPROCESS_TIMEOUT_S) -> tuple[int, str, str]:
    """Run a read-only command; returns (exit code, stdout, stderr)."""
    completed = subprocess.run(args, capture_output=True, timeout=timeout, check=False)
    return (
        completed.returncode,
        completed.stdout.decode("utf-8", errors="replace"),
        completed.stderr.decode("utf-8", errors="replace"),
    )


def probe_environment(env: Environment) -> dict[str, Any]:
    """Probe an environment in-process (local) or through WSL."""
    if env.wsl_distro is not None and env.wsl_python is not None:
        probe_path = to_wsl_path(TOOL_DIR / "licinv_probe.py")
        code, out, err = run_subprocess(
            ["wsl.exe", "-d", env.wsl_distro, "--", env.wsl_python, probe_path, "--self", "--dpkg"]
        )
        if code != 0:
            raise RuntimeError(f"WSL probe failed with exit code {code}: {err.strip()[:500]}")
        document: dict[str, Any] = json.loads(out)
        return document
    document = {
        "schema": licinv_probe.PROBE_SCHEMA,
        "probe_sha256": sha256_file(TOOL_DIR / "licinv_probe.py"),
        "interpreter": {"pyvenv_cfg": _pyvenv(Path(env.location))} if env.kind != "uv_cache_wheels" else {},
    }
    document.update(licinv_probe.probe_site_packages(env.site_packages))
    return document


def pillow_features(env: Environment) -> dict[str, Any]:
    """``PIL.features.version`` of the optional copyleft components, run inside ``env``."""
    code = (
        "import json\nfrom PIL import features\n"
        f"print(json.dumps({{f: features.version(f) for f in {list(PILLOW_OPTIONAL_FEATURES)!r}}}))"
    )
    if env.wsl_distro is not None and env.wsl_python is not None:
        args = ["wsl.exe", "-d", env.wsl_distro, "--", env.wsl_python, "-c", code]
    elif env.python is not None:
        args = [str(env.python), "-c", code]
    else:
        return {"checked": False, "reason": "no interpreter in this wheel store"}
    exit_code, out, err = run_subprocess(args, timeout=300)
    if exit_code != 0:
        return {"checked": False, "reason": err.strip()[-300:]}
    versions = json.loads(out.strip().splitlines()[-1])
    return {"checked": True, "versions": versions, "command": "PIL.features.version"}


# ---------------------------------------------------------------------------------------------------------------------
# Classification of distributions and bundled components
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Flag:
    """A distribution or bundled component outside class P, with its recorded decision."""

    kind: str
    subject: str
    licence: str
    licence_class: str
    evidence: str
    decision: str = ""
    decision_status: str = "unresolved"

    def as_dict(self) -> dict[str, str]:
        """JSON form."""
        return {
            "kind": self.kind,
            "subject": self.subject,
            "licence": self.licence,
            "class": self.licence_class,
            "evidence": self.evidence,
            "decision": self.decision,
            "decision_status": self.decision_status,
        }


def _component_expression(text: str) -> str:
    expression = phrase_to_expression(text)
    return expression if expression is not None else f"LicenseRef-unrecognized({text.strip()[:80]})"


def _add(flags: dict[tuple[str, str, str], Flag], flag: Flag) -> None:
    key = (flag.kind, flag.subject, flag.licence)
    if key in flags:
        if flag.evidence not in flags[key].evidence:
            flags[key].evidence += f"; {flag.evidence}"
    else:
        flags[key] = flag


def _component_flags(record: Mapping[str, Any]) -> list[Flag]:
    """Flags for bundled components, licence texts, proprietary or restrictive wording and SBOM entries."""
    flags: dict[tuple[str, str, str], Flag] = {}
    sources: list[tuple[str, Mapping[str, Any]]] = [
        (f"licence file {entry['path']}", entry) for entry in record.get("licence_files", []) if "markers" in entry
    ]
    meta = record["metadata"]
    if "license_field_components" in meta:
        field_entry = {"components": meta["license_field_components"], "markers": meta["license_field_markers"]}
        sources.append(("METADATA License field", field_entry))
    for where, entry in sources:
        named: set[str] = set()
        for component in entry.get("components", []):
            expression = _component_expression(str(component["license"]))
            named.add(f"Name: {component['name']}")
            licence_class = classify_expression(expression)
            if licence_class == "P":
                continue
            files = f", files {component['files']}" if "files" in component else ""
            evidence = f"{where}, line {component['line']}{files}"
            _add(flags, Flag("bundled_component", str(component["name"]), expression, licence_class, evidence))
        markers = entry.get("markers", {})
        for marker, marker_class in (("gpl_heading", "G"), ("agpl_heading", "G"), ("lgpl_heading", "L")):
            for hint in markers.get(marker, {}).get("hints", []):
                if hint in named or "freetype" in hint.lower():
                    continue  # explained by a component entry, or the FreeType dual licence flagged below
                licence = marker.replace("_heading", "").upper()
                _add(flags, Flag("licence_text", hint, licence, marker_class, where))
        subjects = " ".join(flag.subject.lower() for flag in flags.values())
        if "freetype_licence" in markers and "freetype" not in subjects:
            freetype = Flag("bundled_component", "FreeType", "FTL OR GPL-2.0-or-later", "E", f"{where} (FreeType text)")
            _add(flags, freetype)
        if "gcc_runtime_exception" in markers and "gcc runtime" not in subjects:
            gcc = Flag("bundled_component", "GCC runtime library", GCC_EXPRESSION, "E", f"{where} (exception text)")
            _add(flags, gcc)
        for marker, label in (("nvidia_proprietary", "NVIDIA"), ("intel_licence", "Intel"), ("microsoft_terms", "MS")):
            if marker in markers:
                hints = "; ".join(markers[marker]["hints"][:3])
                terms = Flag(
                    "proprietary_terms", f"{label} terms", f"LicenseRef-{label}-terms", "PROP", f"{where} ({hints})"
                )
                _add(flags, terms)
        if "non_commercial" in markers:
            snippets = " | ".join(markers["non_commercial"].get("snippets", []))
            _add(flags, Flag("restrictive_wording", snippets or "non-commercial wording", "LicenseRef-NC", "NC", where))
    for sbom in record.get("sboms", []):
        examples = sbom.get("component_examples_by_licence", {})
        for expression, count in sbom.get("licence_counts", {}).items():
            where = f"SBOM {sbom['path']}"
            if expression == "NOASSERTION":
                for name in examples.get(expression, []):
                    _add(flags, Flag("sbom_component", name, "NOASSERTION", "UNKNOWN", where))
                continue
            licence_class = classify_expression(_component_expression(expression))
            if licence_class == "P":
                continue
            names = ", ".join(examples.get(expression, [])[:6]) or expression
            _add(flags, Flag("sbom_component", names, expression, licence_class, f"{where} ({count} components)"))
    return list(flags.values())


def _base_name(subject: str) -> str:
    return subject.split(" ", 1)[0].lower()


def decide(env: Environment, dist_name: str, flag: Flag, features: Mapping[str, Any], others: list[Flag]) -> None:
    """Attach the register decision that covers ``flag``, or leave it unresolved."""
    name = canonical(dist_name)
    base = _base_name(flag.subject)
    versions: Mapping[str, Any] = features.get("versions") or {}

    def settle(decision: str, status: str) -> None:
        flag.decision, flag.decision_status = decision, status

    if flag.kind == "declared":
        if flag.licence_class == "W" and name in W_APPROVED_PACKAGES:
            settle("register section 1.2 class W: unmodified dependency", "approved")
        elif (
            flag.licence_class == "G"
            and name in GPL_CONVERTER_PACKAGES
            and env.kind in {"ld_convert", "uv_cache_wheels"}
        ):
            settle(
                "register section 1.2 class G: GPL-3.0-only converter shim, installed only in tools/ld_convert "
                "(its locally built wheel is also in the uv cache) (Q4)",
                "approved",
            )
        elif flag.licence_class == "PROP" and name.startswith("nvidia-") and env.kind == "wsl_xlb":
            settle(
                "Q14: unmodified NVIDIA CUDA wheel in the WSL CFD research venv, never redistributed",
                "carried (Q14, M10)",
            )
        return
    if flag.licence == "NOASSERTION":
        component_names = {other.subject.lower() for other in others if other.kind == "bundled_component"}
        if base == name or base == name.replace("-", "_"):
            settle("the distribution itself; its licence is declared in its metadata", "approved")
        elif base in {"libgfortran", "libgcc_s", "libgcc"} and "gcc runtime library" in component_names:
            settle("stated in the wheel licence file as GCC runtime library (class E, D5/Q22)", "approved")
        elif base in component_names:
            settle(f"stated in the wheel licence file component entry '{base}'", "approved")
        elif base == "openssl" and name == "cryptography":
            settle(
                "no licence assertion in the SBOM; OpenSSL 3.0 and later is published under Apache-2.0 upstream, which "
                "is not verified from a local licence file; statically linked in the unmodified wheel and never "
                "redistributed; carried to M12 release audit",
                "carried (M12)",
            )
        elif base == "libxau" and name == "pillow" and env.kind == "wsl_xlb":
            settle(
                "system library grafted by auditwheel into the Linux wheel without a licence assertion; used "
                "unmodified "
                "in the WSL CFD research venv and never redistributed; carried to M5 (owner of that venv)",
                "carried (M5)",
            )
        return
    if flag.licence_class == "E":
        settle("D5/Q22: class E confirmed for components inside unmodified wheels", "approved")
    elif flag.licence_class == "L":
        settle(
            "register section 1.2 class L: component of an unmodified dependency, never modified or extracted",
            "approved",
        )
    elif flag.licence_class == "W":
        settle(
            "register section 1.2 class W (M1 amendment): MPL-2.0 component compiled into an unmodified wheel",
            "approved",
        )
    elif flag.licence_class == "PROP":
        settle("Q14: NVIDIA/Intel terms inside an unmodified wheel, never redistributed", "carried (Q14, M10)")
    elif flag.kind == "restrictive_wording" and name == "pypdfium2" and "article" in flag.subject.lower():
        settle("reviewed: the wording restricts a journal article cited in the IJG README, not the library", "approved")
    elif flag.licence_class == "G" and name == "pillow" and base == "libimagequant":
        if features.get("checked") and versions.get("libimagequant") is None:
            settle("optional SBOM component not built in: PIL.features.version('libimagequant') is None", "not present")
        elif not features.get("checked") and env.kind == "uv_cache_wheels":
            settle(
                "same pillow wheel as the environments where libimagequant is not built in", "not present (same wheel)"
            )
    elif flag.licence_class == "G" and name == "torch" and flag.kind == "licence_text":
        settle(
            "GPL text attributed to a third-party source-tree test directory in the torch licence file; no GPL binary "
            "is identified in the unmodified wheel, which is never redistributed; carried to M12 release audit",
            "carried (M12)",
        )


def analyse(env: Environment, probe: Mapping[str, Any], features: Mapping[str, Any]) -> dict[str, Any]:
    """Per-distribution declared licence, class, flags and decisions."""
    rows: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for record in probe.get("distributions", []):
        key = (canonical(str(record["name"])), str(record["version"]))
        if key in seen:
            continue
        seen.add(key)
        declared = declared_licence(record)
        class_counts[declared.licence_class] += 1
        flags = []
        if declared.licence_class not in {"P", "FIRST_PARTY"}:
            flags.append(
                Flag("declared", str(record["name"]), declared.expression, declared.licence_class, declared.source)
            )
        is_gpl_project = canonical(str(record["name"])) in GPL_CONVERTER_PACKAGES
        for flag in _component_flags(record):
            if is_gpl_project and flag.kind == "licence_text" and flag.licence_class == "G":
                continue  # the project's own GPL-3.0 licence text
            flags.append(flag)
        for flag in flags:
            decide(env, str(record["name"]), flag, features, flags)
        licence_files = [
            {"path": entry["path"], "sha256": entry.get("sha256")} for entry in record.get("licence_files", [])
        ]
        rows.append(
            {
                "name": record["name"],
                "version": record["version"],
                "declared_licence": declared.expression,
                "declared_source": declared.source,
                "class": declared.licence_class,
                "worst_component_class": worst_class(f.licence_class for f in flags)
                if flags
                else declared.licence_class,
                "licence_file_count": len(licence_files),
                "licence_files": licence_files[:40],
                "sbom_files": [s.get("path") for s in record.get("sboms", [])],
                "bundled_library_file_count": record.get("bundled_library_file_count", 0),
                "flags": [flag.as_dict() for flag in flags],
            }
        )
    return {
        "distribution_count": len(rows),
        "declared_class_counts": dict(sorted(class_counts.items())),
        "distributions": rows,
    }


def check_register_claims(
    analyses: Mapping[str, Mapping[str, Any]], envs: Iterable[Environment]
) -> list[dict[str, Any]]:
    """Compare register licence statements with the normalized declared licences."""
    kinds: dict[str, list[str]] = {}
    for env in envs:
        kinds.setdefault(env.kind, []).append(env.name)
    results: list[dict[str, Any]] = []
    for kind, claims in REGISTER_CLAIMS.items():
        declared_by_name: dict[str, set[str]] = {}
        for env_name in kinds.get(kind, []):
            for row in analyses[env_name]["distributions"]:
                declared_by_name.setdefault(canonical(str(row["name"])), set()).add(str(row["declared_licence"]))
        for package, expected in sorted(claims.items()):
            found = declared_by_name.get(canonical(package))
            if not found:
                status = "not installed"
            elif found == {expected}:
                status = "matched"
            elif all(classify_expression(value) == classify_expression(expected) for value in found):
                status = "same class, different identifier"
            else:
                status = "mismatch"
            results.append(
                {
                    "environment_kind": kind,
                    "package": package,
                    "register": expected,
                    "declared": sorted(found or []),
                    "status": status,
                }
            )
    return results


# ---------------------------------------------------------------------------------------------------------------------
# External tools and repository checks
# ---------------------------------------------------------------------------------------------------------------------


def _rtf_text(raw: str) -> str:
    text = re.sub(r"\\'([0-9a-f]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("cp1252"), raw)
    text = re.sub(r"\\u(-?\d+) ?\??", lambda m: chr(int(m.group(1)) % 65536), text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", text)
    text = re.sub(r"[{}\\]", "", text)
    return re.sub(r"\s+", " ", text)


def _wsl_licence_evidence(wsl_version: Mapping[str, Any]) -> dict[str, Any]:
    """Upstream WSL licence text stored with a sidecar under ADTFS_DATA_ROOT (read only; stored by the CFD lane)."""
    version = str(wsl_version.get("WSL") or "")
    tag = ".".join(version.split(".")[:3])
    data_root = Path(os.environ.get("ADTFS_DATA_ROOT", str(Path.home() / "adtfs-data")))
    path = data_root / "cfd" / "smoke" / "licences" / f"microsoft_WSL_{tag}_LICENSE.txt"
    evidence: dict[str, Any] = {"path": str(path), "present": path.is_file(), "tag": tag}
    if path.is_file():
        head = path.read_text(encoding="utf-8", errors="replace").strip()
        evidence["sha256"] = sha256_file(path)
        evidence["mit_licence_text"] = head.startswith("MIT License") and "Permission is hereby granted" in head
        evidence["sidecar_present"] = path.with_name(path.name + ".provenance.json").is_file()
    return evidence


def system_tools(wsl_probe: Mapping[str, Any] | None) -> dict[str, Any]:
    """Licence evidence of external tools read from local files (no network)."""
    tools: dict[str, Any] = {}
    spike = json.loads((REPO / "validation" / "reports" / "spike_cfd_toolchain.json").read_text(encoding="utf-8"))
    sections = spike.get("sections", {})
    docker_version = (((sections.get("openfoam_docker") or {}).get("docker") or {}).get("version") or {}).get(
        "Server", {}
    )
    docker_file = Path(r"C:\Program Files\Docker\Docker\frontend\resources\LICENSE.rtf")
    docker: dict[str, Any] = {
        "installed_version": (docker_version.get("Platform") or {}).get("Name"),
        "version_source": "validation/reports/spike_cfd_toolchain.json (docker version)",
        "licence_file": str(docker_file),
        "licence_file_present": docker_file.is_file(),
    }
    if docker_file.is_file():
        text = _rtf_text(docker_file.read_text(encoding="latin-1"))
        updated = re.search(r"Last updated ([A-Z][a-z]+ \d{1,2}, \d{4})", text)
        docker.update(
            {
                "licence_file_sha256": sha256_file(docker_file),
                "agreement_title_found": "Docker Subscription Service Agreement" in text,
                "last_updated": updated.group(1) if updated else None,
                "section_4_2_standalone_desktop_limitations_found": DOCKER_SECTION_4_2 in text,
                "threshold_250_employees_found": "fewer than 250 employees" in text,
                "threshold_usd_10m_revenue_found": "10,000,000" in text,
            }
        )
    tools["docker_desktop"] = docker
    wsl_dir = Path(r"C:\Program Files\WSL")
    wsl_files = (
        sorted(
            str(p) for p in wsl_dir.rglob("*") if p.is_file() and re.search(r"licen[cs]e|notice|copying", p.name, re.I)
        )
        if wsl_dir.is_dir()
        else []
    )
    xlb = sections.get("xlb_wsl2") or {}
    dpkg = (wsl_probe or {}).get("dpkg") or {}
    tools["wsl"] = {
        "installed_version": (xlb.get("wsl_version") or {}).get("WSL"),
        "version_source": "validation/reports/spike_cfd_toolchain.json (wsl --version)",
        "install_dir": str(wsl_dir),
        "licence_or_notice_files_in_install_dir": wsl_files,
        "upstream_licence_evidence": _wsl_licence_evidence(xlb.get("wsl_version") or {}),
        "ubuntu_release": dpkg.get("os_release_pretty_name"),
        "ubuntu_installed_packages": dpkg.get("installed_package_count"),
        "ubuntu_packages_without_copyright_file": dpkg.get("packages_without_copyright_file"),
        "ubuntu_packages_without_dep5_license_lines": dpkg.get("packages_without_dep5_license_lines"),
        "ubuntu_dep5_distinct_license_values": dpkg.get("dep5_distinct_license_values"),
        "ubuntu_dep5_license_family_package_counts": dpkg.get("dep5_license_family_package_counts"),
        "ubuntu_dep5_restrictive_license_values": dpkg.get("dep5_restrictive_license_values"),
    }
    driver_dirs = sorted(Path(r"C:\Windows\System32\DriverStore\FileRepository").glob("nvhm.inf_amd64_*"))
    driver: dict[str, Any] = {"driver_store_packages": [str(p) for p in driver_dirs]}
    for directory in driver_dirs:
        inf = directory / "nvhm.inf"
        licence = directory / "license.txt"
        if inf.is_file():
            match = re.search(r"DriverVer\s*=\s*([^\r\n]+)", inf.read_text(encoding="utf-8", errors="replace"))
            driver["driver_ver"] = match.group(1).strip() if match else None
        if licence.is_file():
            text = licence.read_text(encoding="utf-8", errors="replace")
            driver["license_txt_sha256"] = sha256_file(licence)
            driver["license_txt_contains_nvidia_eula"] = bool(licinv_probe.MARKERS["nvidia_proprietary"].search(text))
            driver["license_txt_kind"] = "third-party notices" if "Redistribution and use" in text else "unknown"
    tools["nvidia_driver"] = driver
    for label, path in (
        ("git_for_windows", Path(r"C:\Program Files\Git\LICENSE.txt")),
        (
            "cpython_3_13",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python313" / "LICENSE.txt",
        ),
    ):
        entry: dict[str, Any] = {"licence_file": str(path), "present": path.is_file()}
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            entry["sha256"] = sha256_file(path)
            entry["gpl_v2_text"] = "GNU GENERAL PUBLIC LICENSE" in text and "Version 2, June 1991" in text
            entry["psf_licence_text"] = "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2" in text
        tools[label] = entry
    openfoam = sections.get("openfoam_docker") or {}
    tools["openfoam_container"] = {
        "image": openfoam.get("image"),
        "licence_evidence": openfoam.get("licence_evidence"),
        "source": "validation/reports/spike_cfd_toolchain.json (Debian copyright files inside the image)",
    }
    uv = Path.home() / ".local" / "bin" / "uv.exe"
    if uv.is_file():
        code, out, _ = run_subprocess([str(uv), "--version"], timeout=60)
        tools["uv"] = {"version": out.strip() if code == 0 else None, "licence_file_installed": False}
    return tools


def _python_files(root: Path) -> Iterable[Path]:
    skip = {".venv", "__pycache__", ".git", "node_modules", ".mypy_cache", ".ruff_cache", ".pytest_cache"}
    for path in root.rglob("*.py"):
        if not skip.intersection(path.relative_to(root).parts):
            yield path


def repository_checks(
    sidecar_audit: Mapping[str, Any], analyses: Mapping[str, Any], envs: list[Environment], failures: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """Named closure checks used by the question table."""
    checks: dict[str, dict[str, Any]] = {}

    def put(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}

    put(
        "no_pickle_like_files_in_data_root",
        not sidecar_audit.get("pickle_like_files"),
        sidecar_audit.get("pickle_like_files"),
    )
    data_root = Path(os.environ.get("ADTFS_DATA_ROOT", str(Path.home() / "adtfs-data")))
    caches = sorted(p.name for p in (data_root / "cache" / "fastf1").glob("*.sqlite"))
    put("fastf1_json_cache_present", any("json" in name for name in caches), caches)
    import_re = re.compile(r"^\s*(?:from|import)\s+(ldparser|motec_ldparser|assetto_corsa_gym)\b", re.M)
    offenders: list[str] = []
    for path in _python_files(REPO):
        relative = path.relative_to(REPO).as_posix()
        for match in import_re.finditer(path.read_text(encoding="utf-8", errors="replace")):
            module = match.group(1)
            if module == "ldparser" and relative.startswith("tools/ld_convert/"):
                continue
            offenders.append(f"{relative}: {module}")
    put("no_acgym_loader_or_ldparser_import_outside_converter", not offenders, offenders)
    allowed_kinds = {".ld", ".ldx", "laps_info.csv", "paths.yml", "listing.json"}
    kinds = sidecar_audit.get("acgym_raw_file_kinds", {})
    put("acgym_raw_files_within_scope", set(kinds) <= allowed_kinds, kinds)
    loader_src = (
        "\n".join(p.read_text(encoding="utf-8") for p in (REPO / "tools" / "ld_convert" / "src").rglob("*.py"))
        if (REPO / "tools" / "ld_convert" / "src").is_dir()
        else ""
    )
    unsafe = re.findall(r"yaml\.(?:load|unsafe_load|full_load)\(|FullLoader|UnsafeLoader", loader_src)
    put("paths_yml_loaded_with_safe_load", "yaml.safe_load" in loader_src and not unsafe, {"unsafe_calls": unsafe})
    data_sources = (REPO / "docs" / "data_sources.md").read_text(encoding="utf-8")
    stale = ("pickletools", "--network none", "outside the sandbox", "inside `docker run")
    sandbox_terms = [term for term in stale if term in data_sources.lower()]
    put("data_sources_has_no_sandbox_text", not sandbox_terms, sandbox_terms)
    gates = (REPO / "docs" / "validation_gates.md").read_text(encoding="utf-8")
    g1_row = next((line for line in gates.splitlines() if line.startswith("| G1 ")), "")
    put("validation_gates_g1_has_no_sandbox_load", bool(g1_row) and "sandboxed load" not in g1_row, "G1 row checked")
    allowlist = parse_allowlist(data_sources)
    put(
        "allowlist_names_redirect_only_hf_cdn",
        "us.aws.cdn.hf.co" in allowlist.redirect_only and "us.aws.cdn.hf.co" not in allowlist.entries,
        {"redirect_only": list(allowlist.redirect_only)},
    )
    put(
        "sidecar_hosts_within_allowlist", not sidecar_audit.get("host_violations"), sidecar_audit.get("host_violations")
    )
    missing_final = sidecar_audit.get("acgym_redirected_downloads_without_final_host_field", {})
    put("acgym_redirected_downloads_record_final_host", not missing_final, missing_final)
    watched = sidecar_audit.get("watched_source_url_counts", {})
    put("racecar_not_downloaded", watched.get("racecar", 0) == 0, watched)
    put("tracinginsights_not_downloaded", watched.get("tracinginsights", 0) == 0, watched)
    forbidden = sidecar_audit.get("forbidden_files_present", [])
    put("f3_results_pdfs_removed", not forbidden, forbidden)
    f2_rows = [row for row in sidecar_audit.get("groups", []) if row["group"].startswith("raw/results/f2")]
    # Classification PDFs carry the promoter identifier; FIA Technical Delegate reports stay LicenseRef-FIA-copyright.
    put(
        "f2_results_sidecars_relabelled",
        bool(f2_rows) and all(row["mismatching_files"] == 0 for row in f2_rows),
        [
            {k: row[k] for k in ("group", "observed_licences", "observed_research_only", "mismatching_files")}
            for row in f2_rows
        ],
    )
    put(
        "inventory_covers_all_existing_environments",
        not failures,
        {"probed": [e.name for e in envs], "failed": failures},
    )
    unresolved = [
        f"{env_name}:{row['name']}:{flag['subject']}"
        for env_name, analysis in analyses.items()
        for row in analysis["distributions"]
        for flag in row["flags"]
        if flag["decision_status"] == "unresolved"
    ]
    put("no_unresolved_inventory_flags", not unresolved, unresolved[:50])
    class_e = {
        canonical(row["name"])
        for row in analyses.get("main", {}).get("distributions", [])
        for flag in row["flags"]
        if flag["class"] == "E"
    }
    put("class_e_components_itemized", {"numpy", "scipy", "matplotlib"} <= class_e, sorted(class_e))
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    dev_group = pyproject.split("[dependency-groups]", 1)[-1].split("\n[", 1)[0]
    lock = (REPO / "uv.lock").read_text(encoding="utf-8") if (REPO / "uv.lock").is_file() else ""
    put(
        "jsonschema_locked_in_main_dev_group",
        "jsonschema" in dev_group and 'name = "jsonschema"' in lock,
        {
            "dev_group_mentions_jsonschema": "jsonschema" in dev_group,
            "uv_lock_has_jsonschema": 'name = "jsonschema"' in lock,
        },
    )
    audits = REPO / "spikes" / "audits"
    audits_lock = (audits / "uv.lock").read_text(encoding="utf-8") if (audits / "uv.lock").is_file() else ""
    put(
        "audits_project_lock_pins_packages",
        (audits / "pyproject.toml").is_file() and all(f'name = "{p}"' in audits_lock for p in ("pdfplumber", "httpx")),
        {"pyproject": (audits / "pyproject.toml").is_file(), "uv_lock": (audits / "uv.lock").is_file()},
    )
    return checks


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------


def git_state(paths: Iterable[str]) -> dict[str, Any]:
    """HEAD and porcelain status of ``paths`` (read-only git)."""
    code, head, _ = run_subprocess(["git", "-C", str(REPO), "rev-parse", "HEAD"], timeout=60)
    statuses: dict[str, str] = {}
    for path in paths:
        _, out, _ = run_subprocess(["git", "-C", str(REPO), "status", "--porcelain", "--", path], timeout=60)
        statuses[path] = out.strip().split(" ", 1)[0] if out.strip() else "clean"
    return {
        "git_head": head.strip() if code == 0 else None,
        "path_status": statuses,
        "git_dirty": any(v != "clean" for v in statuses.values()),
    }


def source_manifest(wsl_probe: Mapping[str, Any] | None) -> dict[str, Any]:
    """Hashes of generating scripts and inputs, versions and git state."""
    scripts = {p.relative_to(REPO).as_posix(): sha256_file(p) for p in sorted(TOOL_DIR.glob("*.py"))}
    inputs = [
        "docs/license_register.md",
        "docs/data_sources.md",
        "docs/validation_gates.md",
        "configs/provenance/circularity.yaml",
        "pyproject.toml",
        "uv.lock",
        "validation/reports/spike_cfd_toolchain.json",
        "validation/reports/audit_acgym.json",
        "validation/reports/audit_regs_results_dem.json",
    ]
    manifest: dict[str, Any] = {
        "generated_utc": utc_now(),
        "generator": "tools/licence_inventory/licence_inventory.py",
        "command": "uv run --no-sync python tools/licence_inventory/licence_inventory.py",
        "scripts_sha256": scripts,
        "inputs_sha256": {p: sha256_file(REPO / p) for p in inputs if (REPO / p).is_file()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": "standard library only",
        "wsl_probe_interpreter": (wsl_probe or {}).get("interpreter"),
        "network_access": "none",
    }
    manifest.update(git_state([*scripts, *inputs[:4]]))
    return manifest


def build_report() -> dict[str, Any]:
    """Run the inventory and assemble the report."""
    started = utc_now()
    envs, planned = discover_environments()
    probes: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    for env in envs:
        try:
            probes[env.name] = probe_environment(env)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            failures[env.name] = f"{type(error).__name__}: {error}"
    features: dict[str, dict[str, Any]] = {}
    analyses: dict[str, dict[str, Any]] = {}
    for env in envs:
        if env.name not in probes:
            continue
        has_pillow = any(canonical(str(d["name"])) == "pillow" for d in probes[env.name]["distributions"])
        features[env.name] = (
            pillow_features(env) if has_pillow else {"checked": False, "reason": "pillow not installed"}
        )
        analyses[env.name] = analyse(env, probes[env.name], features[env.name])
    wsl_probe = probes.get("wsl_xlb")
    data_root = Path(os.environ.get("ADTFS_DATA_ROOT", str(Path.home() / "adtfs-data")))
    allowlist = parse_allowlist((REPO / "docs" / "data_sources.md").read_text(encoding="utf-8"))
    sidecars = audit_data_root(data_root, allowlist)
    checks = repository_checks(sidecars, analyses, envs, failures)
    tools = system_tools(wsl_probe)
    checks["docker_subscription_agreement_recorded"] = {
        "passed": bool(tools["docker_desktop"].get("agreement_title_found")),
        "detail": {k: tools["docker_desktop"].get(k) for k in ("licence_file", "last_updated", "licence_file_sha256")},
    }
    checks["wsl_ubuntu_package_copyrights_inventoried"] = {
        "passed": bool(tools["wsl"].get("ubuntu_installed_packages")),
        "detail": {k: tools["wsl"].get(k) for k in ("ubuntu_release", "ubuntu_installed_packages")},
    }
    questions = evaluate_questions(checks)
    status_counts = Counter(row["status"] for row in questions)
    claims = check_register_claims(analyses, [e for e in envs if e.name in analyses])
    flags = [
        {"environment": env_name, "distribution": row["name"], "version": row["version"], **flag}
        for env_name, analysis in analyses.items()
        for row in analysis["distributions"]
        for flag in row["flags"]
    ]
    flag_status = Counter(flag["decision_status"] for flag in flags)
    environments = []
    for env in envs:
        entry: dict[str, Any] = {
            "name": env.name,
            "kind": env.kind,
            "location": env.location,
            "notes": env.notes,
            "probe_status": "failed" if env.name in failures else "probed",
        }
        if env.name in failures:
            entry["error"] = failures[env.name]
        if env.name in probes:
            probe = probes[env.name]
            entry["interpreter"] = probe.get("interpreter")
            entry["site_packages"] = (
                probe.get("site_packages")
                if env.kind != "uv_cache_wheels"
                else f"{len(env.site_packages)} wheel directories"
            )
            entry["pillow_optional_features"] = features.get(env.name)
            entry.update(analyses[env.name])
        environments.append(entry)
    inventory_exists = bool(analyses) and not failures
    g1_complete = (
        inventory_exists
        and len(questions) == len(QUESTIONS) == 23
        and status_counts.get("action_pending", 0) == 0
        and checks["no_unresolved_inventory_flags"]["passed"]
    )
    return {
        "report": "audit_licences",
        "milestone": "M1",
        "gate": "G1",
        "gate_item": "Licence register complete",
        "lane": "steward",
        "run_date": RUN_DATE,
        "started_utc": started,
        "definition": (
            "D5: G1 'licence register complete' = no question without a closure or a carry-forward entry, and the "
            "section 2.6 inventory exists. This report additionally requires every closure check to pass "
            "(otherwise the "
            "question is action_pending) and every inventory flag to carry a decision."
        ),
        "summary": {
            "g1_licence_register_complete": g1_complete,
            "questions_total": len(questions),
            "question_status_counts": dict(sorted(status_counts.items())),
            "action_pending": {
                row["id"]: row["failing_checks"] for row in questions if row["status"] == "action_pending"
            },
            "every_question_has_closure_or_carry_entry": all(row["resolution"] for row in questions),
            "inventory_exists": inventory_exists,
            "environments_probed": sorted(analyses),
            "environments_failed": failures,
            "planned_environments": planned,
            "distributions_per_environment": {name: a["distribution_count"] for name, a in analyses.items()},
            "flags_total": len(flags),
            "flags_by_decision_status": dict(sorted(flag_status.items())),
            "register_claim_status_counts": dict(sorted(Counter(c["status"] for c in claims).items())),
            "criterion3_sidecar_values_match_register": sidecars.get("criterion3_sidecar_values_match_register"),
            "sidecar_value_mismatches": sidecars.get("sidecar_value_mismatches"),
            "forbidden_files_present": len(sidecars.get("forbidden_files_present", [])),
        },
        "questions": questions,
        "checks": checks,
        "flags": flags,
        "register_claims": claims,
        "system_tools": tools,
        "data_root_sidecar_audit": sidecars,
        "environments": environments,
        "finished_utc": utc_now(),
        "source_manifest": source_manifest(wsl_probe),
    }


def main(argv: list[str] | None = None) -> int:
    """Write the report (or print it with ``--stdout``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    parser.add_argument("--stdout", action="store_true", help="print instead of writing the report file")
    args = parser.parse_args(argv)
    report = build_report()
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    if args.stdout:
        sys.stdout.write(text)
    else:
        args.output.write_text(text, encoding="utf-8", newline="\n")
        summary = report["summary"]
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in (
                        "g1_licence_register_complete",
                        "question_status_counts",
                        "action_pending",
                        "flags_by_decision_status",
                    )
                },
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
