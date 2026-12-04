"""Licence evidence for the CFD toolchain environments (lane ``cfd``; licence register section 4, Q11, Q16, Q17).

CPU only, no GPU lock. Parts:

1. WSL2 XLB venv and Ubuntu packages: ``wsl/licence_inventory.py`` runs inside WSL with the venv interpreter and reads
   installed metadata only (no network); the JSON goes to ``ADTFS_DATA_ROOT/cfd/smoke/licences`` with a sidecar;
2. Docker Desktop: the installed version (``docker version``) and the agreement shipped with the installation
   (``LICENSE.rtf`` in the Docker Desktop resources): SHA-256, title, date and the clauses that bound use without a paid
   subscription, located by section and paraphrased with short quotes. The agreement text is not copied;
3. WSL: the installed version (``wsl --version``), whether the installation directory contains a licence file, and the
   ``LICENSE`` file of the ``microsoft/WSL`` repository at the matching release tag from raw.githubusercontent.com
   (allowlisted in ``docs/data_sources.md``), saved with a provenance sidecar;
4. legacy sidecars under ``ADTFS_DATA_ROOT/cfd/smoke`` written before 2026-09-16 are relabelled
   (``artifacts.relabel_legacy_record``): generator version marked unrecorded, OpenFOAM tutorial files GPL-3.0-or-later;
5. the one-off access to gist.github.com during the 2026-09-14 lane run is recorded as an allowlist deviation.

Usage: ``uv run python spikes/cfd_smoke/scripts/run_licence_inventory.py``
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import traceback
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd_smoke.artifacts import relabel_legacy_record, smoke_root, write_generated_sidecar
from cfd_smoke.report import REPO_ROOT, check, file_sha256, load_report, update_section, utc_now
from cfd_smoke.toolinfo import rtf_to_text, wsl_version

from adtfs.core.provenance import SIDECAR_SUFFIX, ProvenanceRecord, verify_sidecar, write_sidecar

SCRIPT = "spikes/cfd_smoke/scripts/run_licence_inventory.py"
DISTRO = "Ubuntu"
VENV_PYTHON = PurePosixPath(os.environ.get("ADTFS_XLB_ROOT", "/tmp/adtfs-xlb")) / "venv/bin/python"
FREEZE_AFTER_PIN = PurePosixPath(os.environ.get("ADTFS_XLB_ROOT", "/tmp/adtfs-xlb")) / "logs/pip_freeze_after_pin.log"
DOCKER_AGREEMENT = Path(r"C:\Program Files\Docker\Docker\frontend\resources\LICENSE.rtf")
DOCKER_DESKTOP_EXE = Path(r"C:\Program Files\Docker\Docker\Docker Desktop.exe")
WSL_INSTALL_DIR = Path(r"C:\Program Files\WSL")
WSL_LICENSE_URL = "https://raw.githubusercontent.com/microsoft/WSL/{tag}/LICENSE"
DOCKER_CLAUSES: dict[str, str] = {
    "desktop_without_subscription": r"use of Docker Desktop without a paid Subscription",
    "non_commercial_open_source": r"non-commercial open source project",
    "small_commercial_threshold": r"fewer than 250 employees and less than US \$10,000,000",
    "government_entities": r"Government Entities shall not use Docker Desktop",
    "personal_offerings": r"Personal Offerings are limited to",
}
GIST_DEVIATION: dict[str, Any] = {
    "id": "cfd-gist-2026-09-14",
    "type": "download host outside the docs/data_sources.md allowlist",
    "date": "2026-09-14 (exact UTC time not recorded)",
    "host": "gist.github.com",
    "url": "https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219 (the KB cfd-11 resource)",
    "what": "one page access by the cfd lane to inspect the format of the Ghia et al. (1982) table before the licence "
    "register entry 'gist file not copied' was found",
    "retention": "the scratch copy was deleted in the same session; no file from it exists under the repository or "
    "ADTFS_DATA_ROOT and no value from it is used",
    "values_used": "only the KB cfd-11 values (spikes/cfd_smoke/cfd_smoke/ghia.py)",
    "register": "docs/license_register.md section 1.5 and Q11 list gist.github.com as an allowlist gap; logging this "
    "access under Q11 is for the data steward (orchestrator decision D5)",
}


def wsl_exec(args: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["wsl.exe", "-d", DISTRO, "--exec", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def windows_to_wsl(path: Path) -> str:
    resolved = path.resolve()
    return f"/mnt/{resolved.drive.rstrip(':').lower()}/" + "/".join(resolved.parts[1:])


def venv_inventory(out_dir: Path) -> dict[str, Any]:
    target = out_dir / "wsl_xlb_venv_licences.json"
    script = REPO_ROOT / "spikes" / "cfd_smoke" / "wsl" / "licence_inventory.py"
    proc = wsl_exec([str(VENV_PYTHON), windows_to_wsl(script), windows_to_wsl(target)])
    if proc.returncode != 0 or not target.exists():
        return {"error": f"exit {proc.returncode}", "stderr_tail": proc.stderr[-2000:]}
    write_generated_sidecar(
        target, script="spikes/cfd_smoke/wsl/licence_inventory.py", notes="licence inventory of the WSL2 XLB venv"
    )
    data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    freeze = wsl_exec(["cat", str(FREEZE_AFTER_PIN)]).stdout
    frozen = sorted(line.split("==")[0].lower().replace("_", "-") for line in freeze.splitlines() if "==" in line)
    inventoried = {d["name"].lower().replace("_", "-") for d in data["distributions"]}
    return {
        "file": str(target),
        "sha256": file_sha256(target),
        "distribution_count": data["distribution_count"],
        "pip_freeze_after_pin_count": len(frozen),
        "frozen_not_inventoried": [name for name in frozen if name not in inventoried],
        "inventoried_not_in_freeze": sorted(inventoried - set(frozen)),
        "by_class_counts": {k: len(v) for k, v in data["by_class"].items()},
        "by_class": data["by_class"],
        "without_licence_evidence": data["without_licence_evidence"],
        "proprietary": [
            {
                "name": d["name"],
                "version": d["version"],
                "evidence": d["license_expression"] or d["license_field_first_line"] or d["license_classifiers"],
                "license_files": [f["path"] for f in d["license_files"]],
            }
            for d in data["distributions"]
            if d["class"] == "proprietary"
        ],
        "bundled_licence_mentions": {
            d["name"]: d["bundled_licence_mentions"] for d in data["distributions"] if d.get("bundled_licence_mentions")
        },
        "python": data["python"],
        "kernel_release": data["kernel_release"],
        "os_release": data["os_release"],
        "ubuntu": data["ubuntu"],
    }


def docker_terms() -> dict[str, Any]:
    version = subprocess.run(
        ["docker", "version", "--format", "{{json .}}"], capture_output=True, text=True, check=False, timeout=120
    )
    platform_name = None
    engine = None
    if version.returncode == 0:
        info = json.loads(version.stdout)
        platform_name = (info.get("Server") or {}).get("Platform", {}).get("Name")
        engine = (info.get("Server") or {}).get("Version")
    installed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            f"(Get-Item '{DOCKER_DESKTOP_EXE}').VersionInfo.ProductVersion",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    result: dict[str, Any] = {
        "docker_desktop": platform_name,
        "engine": engine,
        "engine_running": version.returncode == 0 and engine is not None,
        "installed_product_version": installed.stdout.strip() or None,
        "agreement_path": str(DOCKER_AGREEMENT),
    }
    if not DOCKER_AGREEMENT.exists():
        return {**result, "error": "agreement file not found in the installation"}
    text = rtf_to_text(DOCKER_AGREEMENT.read_bytes().decode("latin-1"))
    title = text.splitlines()[0].strip() if text else None
    updated = re.search(r"Last updated ([A-Z][a-z]+ \d{1,2}, \d{4})", text)
    clauses: dict[str, Any] = {}
    for key, pattern in DOCKER_CLAUSES.items():
        match = re.search(pattern, text)
        section = None
        if match is not None:
            headings = list(re.finditer(r"(?m)(?:^|\s)(\d{1,2}\.\d{1,2})\W", text[: match.start()]))
            section = headings[-1].group(1) if headings else None
        clauses[key] = {"found": match is not None, "nearest_preceding_section_number": section}
    return {
        **result,
        "agreement_sha256": file_sha256(DOCKER_AGREEMENT),
        "agreement_size_bytes": DOCKER_AGREEMENT.stat().st_size,
        "title": title,
        "last_updated": updated.group(1) if updated else None,
        "clauses": clauses,
        "summary": "The Docker Subscription Service Agreement shipped with Docker Desktop restricts use of Docker "
        "Desktop without a paid subscription to a non-commercial open source project and/or a commercial undertaking "
        "with fewer than 250 employees and less than US $10,000,000 annual revenue; government entities need a "
        "subscription. Personal offerings cover an individual developing open source or free applications and "
        "academic or research use in not-for-profit projects. Whether AD-TFS research on this workstation falls "
        "inside these limits is an owner decision; the lane records the terms only.",
        "text_copied": False,
    }


def wsl_terms(out_dir: Path) -> dict[str, Any]:
    versions = wsl_version()
    install_files = (
        sorted(
            str(p.relative_to(WSL_INSTALL_DIR))
            for p in WSL_INSTALL_DIR.rglob("*")
            if p.is_file() and re.search(r"licen[cs]e|notice|eula|copying|terms", p.name, re.IGNORECASE)
        )
        if WSL_INSTALL_DIR.exists()
        else None
    )
    result: dict[str, Any] = {
        "wsl_version": versions,
        "install_dir": str(WSL_INSTALL_DIR),
        "licence_like_files_in_install_dir": install_files,
    }
    wsl = versions.get("WSL", "")
    tag = re.sub(r"\.0$", "", wsl)
    url = WSL_LICENSE_URL.format(tag=tag)
    target = out_dir / f"microsoft_WSL_{tag}_LICENSE.txt"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
            final_url = response.geturl()
    except (urllib.error.URLError, OSError) as exc:
        return {**result, "repository_licence": {"url": url, "error": repr(exc)}}
    target.write_bytes(payload)
    text = payload.decode("utf-8", errors="replace")
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    spdx = (
        "MIT"
        if first.upper().startswith("MIT LICENSE") or "Permission is hereby granted, free of charge" in text
        else "unknown"
    )
    write_sidecar(
        target,
        source_url=final_url,
        licence=spdx,
        notes=f"LICENSE of github.com/microsoft/WSL at tag {tag}, fetched by {SCRIPT} as licence evidence for the "
        f"installed WSL {wsl}; host raw.githubusercontent.com (allowlisted)",
    )
    return {
        **result,
        "repository_licence": {
            "url": url,
            "final_url": final_url,
            "tag": tag,
            "file": str(target),
            "sha256": file_sha256(target),
            "first_line": first,
            "spdx_detected": spdx,
        },
        "scope_note": "The repository licence covers the open-source WSL code at that tag. The installed package "
        "directory was searched for licence files; components of the installed package that are not built from that "
        "repository may carry other terms, which this lane did not verify. The WSL2 Linux kernel and the Ubuntu "
        "packages carry their own licences (see the Ubuntu tally of the venv inventory).",
    }


def relabel_legacy_sidecars(root: Path) -> dict[str, Any]:
    relabelled = 0
    unchanged = 0
    mismatched: list[str] = []
    for sidecar in sorted(root.rglob(f"*{SIDECAR_SUFFIX}")):
        data_file = sidecar.with_name(sidecar.name.removesuffix(SIDECAR_SUFFIX))
        record = ProvenanceRecord.model_validate_json(sidecar.read_text(encoding="utf-8"))
        updated = relabel_legacy_record(record)
        if updated is None:
            unchanged += 1
            continue
        if not data_file.exists() or not verify_sidecar(data_file):
            mismatched.append(str(data_file))
            continue
        sidecar.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        relabelled += 1
    return {
        "root": str(root),
        "relabelled": relabelled,
        "unchanged": unchanged,
        "not_relabelled_hash_mismatch_or_missing": mismatched,
    }


def main() -> int:
    out_dir = smoke_root() / "licences"
    out_dir.mkdir(parents=True, exist_ok=True)
    section: dict[str, Any] = {
        "status": "failed",
        "started_utc": utc_now(),
        "register_questions": ["Q11", "Q16", "Q17"],
    }
    checks: list[dict[str, Any]] = []
    try:
        venv = venv_inventory(out_dir)
        section["wsl_xlb_venv"] = venv
        if "error" not in venv:
            checks.append(
                check(
                    "wsl_venv_inventory_covers_every_distribution",
                    not venv["frozen_not_inventoried"],
                    f"{venv['distribution_count']} distributions inventoried from installed metadata; pip freeze after "
                    f"the pin lists {venv['pip_freeze_after_pin_count']} (pip itself is not in the freeze); missing "
                    f"{venv['frozen_not_inventoried']}",
                )
            )
            checks.append(
                check(
                    "wsl_venv_every_distribution_has_licence_evidence",
                    not venv["without_licence_evidence"],
                    f"classes {venv['by_class_counts']}; without evidence {venv['without_licence_evidence']}; "
                    f"proprietary {[p['name'] for p in venv['proprietary']]}",
                )
            )
        else:
            checks.append(check("wsl_venv_inventory_covers_every_distribution", False, str(venv)))
        docker = docker_terms()
        section["docker_desktop"] = docker
        clauses = docker.get("clauses", {})
        checks.append(
            check(
                "docker_desktop_terms_recorded",
                bool(clauses) and all(c["found"] for c in clauses.values()),
                f"Docker Desktop {docker.get('installed_product_version')} installed (engine running: "
                f"{docker.get('engine_running')}); agreement '{docker.get('title')}', "
                f"last updated {docker.get('last_updated')}, sha256 {docker.get('agreement_sha256')}; clauses "
                f"{ {k: v['nearest_preceding_section_number'] for k, v in clauses.items()} }",
            )
        )
        wsl = wsl_terms(out_dir)
        section["wsl"] = wsl
        licence = wsl.get("repository_licence", {})
        checks.append(
            check(
                "wsl_terms_recorded",
                "sha256" in licence,
                f"WSL {wsl['wsl_version'].get('WSL')}: repository licence {licence.get('spdx_detected')} from "
                f"{licence.get('final_url') or licence.get('url')} {licence.get('error', '')}; licence-like files in "
                f"the install directory: {wsl['licence_like_files_in_install_dir']}",
            )
        )
        previous = load_report().get("sections", {}).get("licence_inventory", {})
        history = list(previous.get("sidecar_relabel_history", []))
        if previous.get("sidecar_relabel"):
            history.append({**previous["sidecar_relabel"], "run_finished_utc": previous.get("finished_utc")})
        section["sidecar_relabel_history"] = history
        section["sidecar_relabel"] = relabel_legacy_sidecars(smoke_root())
        section["sidecar_relabel_total"] = section["sidecar_relabel"]["relabelled"] + sum(
            int(item.get("relabelled", 0)) for item in history
        )
        section["deviations"] = [GIST_DEVIATION]
    except Exception as exc:
        checks.append(check("run_completed", False, f"exception: {exc!r}", {"traceback": traceback.format_exc()}))
    section["checks"] = checks
    section["finished_utc"] = utc_now()
    section["status"] = "passed" if checks and all(c["passed"] for c in checks) else "partial"
    update_section("licence_inventory", section, script=SCRIPT, top_level={"deviations": section.get("deviations", [])})
    print(json.dumps({"status": section["status"], "checks": [(c["id"], c["passed"]) for c in checks]}, indent=2))
    return 0 if section["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
