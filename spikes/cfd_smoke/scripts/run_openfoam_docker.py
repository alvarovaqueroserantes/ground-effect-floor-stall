"""Sub-task 3: OpenFOAM ESI v2512 smoke test (incompressible cavity tutorial, blockMesh + icoFoam).

Steps:

1. verify the image tag through the allowlisted registry API (auth.docker.io token, registry-1.docker.io tags and
   manifests); record the index and amd64 digests and the compressed layer size;
2. pull ``opencfd/openfoam-default:2512`` if it is not present (timed) and record the local image size;
3. copy ``$FOAM_TUTORIALS/incompressible/icoFoam/cavity/cavity`` into a bind mount under
   ``ADTFS_DATA_ROOT/cfd/smoke/openfoam`` and run blockMesh and icoFoam in a named container without network access;
4. confirm completion from the exit code, the solver logs and the final time directory; record runtimes;
5. remove the container and verify the removal; write provenance sidecars for every file of the case.

OpenFOAM is GPL-3.0-or-later (the Debian copyright files in the image state GPL-3+) and runs only as an external
process that exchanges files (ADR-0009, licence register section 4).
CPU only: no GPU lock is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd_smoke.artifacts import (
    GENERATED_LICENCE,
    OPENFOAM_TUTORIAL_LICENCE,
    generated_notes,
    generated_source,
    sidecar_tree,
    smoke_root,
)
from cfd_smoke.report import check, load_report, update_section, utc_now

SCRIPT = "spikes/cfd_smoke/scripts/run_openfoam_docker.py"
REPOSITORY = "opencfd/openfoam-default"
TUTORIAL = "incompressible/icoFoam/cavity/cavity"
ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
    ]
)
CONTAINER_SCRIPT = r"""
for rc in /usr/lib/openfoam/openfoam*/etc/bashrc; do . "$rc"; done
set -eu
echo "WM_PROJECT_VERSION=${WM_PROJECT_VERSION:-unknown}"
echo "FOAM_TUTORIALS=${FOAM_TUTORIALS:-unknown}"
for f in /usr/share/doc/openfoam2512/copyright /usr/share/doc/openfoam2512-tutorials/copyright; do
    if [ -f "$f" ]; then echo "== $f"; grep -i -m 5 "^License:" "$f" || true; fi
done > /work/openfoam_licence_evidence.txt
cp -r "$FOAM_TUTORIALS/__TUTORIAL__" /work/cavity
cd /work/cavity
find . -type f | sort > /work/input_files.txt
t0=$(date +%s.%N)
blockMesh > log.blockMesh 2>&1
t1=$(date +%s.%N)
icoFoam > log.icoFoam 2>&1
t2=$(date +%s.%N)
printf 'blockMesh_s %s\nicoFoam_s %s\n' "$(echo "$t1 $t0" | awk '{print $1-$2}')" \
    "$(echo "$t2 $t1" | awk '{print $1-$2}')" > /work/container_timings.txt
ls -1 > /work/case_listing.txt
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="2512")
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument(
        "--record-blocked-attempt",
        metavar="REASON",
        default=None,
        help="do not run; append a blocked re-run attempt with REASON to the existing section and exit",
    )
    return parser.parse_args()


def runtime_executable(runtime: str) -> str:
    """Find the CLI, including Podman's standard Windows install in an older shell session."""
    found = shutil.which(runtime)
    if found:
        return found
    if runtime == "podman" and (program_files := os.environ.get("PROGRAMFILES")):
        candidate = Path(program_files) / "RedHat" / "Podman" / "podman.exe"
        if candidate.is_file():
            return str(candidate)
    return runtime


def engine_state(runtime: str = "docker") -> dict[str, Any]:
    """Whether the selected container engine answers without starting it."""
    try:
        probe = run([runtime_executable(runtime), "info", "--format", "{{json .}}"], timeout=120.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"engine_running": False, "error": repr(exc)}
    return {"engine_running": probe.returncode == 0, "stderr_tail": probe.stderr.strip()[-400:]}


def record_blocked_attempt(reason: str, runtime: str = "docker") -> int:
    """Keep the previous section (its numbers stay as generated) and append the blocked attempt."""
    section_name = f"openfoam_{runtime}"
    section = load_report().get("sections", {}).get(section_name)
    if not section:
        print(f"no {section_name} section to annotate")
        return 1
    attempts = list(section.get("rerun_attempts", []))
    attempts.append({"utc": utc_now(), "reason": reason, **engine_state(runtime)})
    section["rerun_attempts"] = attempts
    section.setdefault(
        "source_manifest",
        {
            "generated_utc": section.get("finished_utc"),
            "git_dirty": True,
            "generating_scripts": [{"path": SCRIPT, "sha256": None}],
            "note": "section generated on 2026-09-14 by an untracked version of the script whose hash was not "
            "recorded; the numbers are unchanged; the re-run with the current script is recorded in rerun_attempts",
        },
    )
    update_section(section_name, section)
    print(json.dumps(attempts[-1], indent=2))
    return 0


def run(cmd: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout, encoding="utf-8")


def registry_json(url: str, token: str, accept: str = ACCEPT) -> tuple[dict[str, Any], dict[str, str]]:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": accept})
    with urllib.request.urlopen(request, timeout=60) as response:
        headers = {k.lower(): v for k, v in response.headers.items()}
        return json.loads(response.read().decode("utf-8")), headers


def verify_tag(tag: str) -> dict[str, Any]:
    """Tag list, index digest and amd64 manifest size from registry-1.docker.io (anonymous pull token)."""
    token_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPOSITORY}:pull"
    with urllib.request.urlopen(token_url, timeout=60) as response:
        token = json.loads(response.read().decode("utf-8"))["token"]
    tags, _ = registry_json(f"https://registry-1.docker.io/v2/{REPOSITORY}/tags/list", token, "application/json")
    index, headers = registry_json(f"https://registry-1.docker.io/v2/{REPOSITORY}/manifests/{tag}", token)
    _, latest_headers = registry_json(f"https://registry-1.docker.io/v2/{REPOSITORY}/manifests/latest", token)
    platforms = [
        {"digest": m["digest"], "platform": m.get("platform", {})}
        for m in index.get("manifests", [])
        if m.get("platform", {}).get("os") == "linux"
    ]
    amd64 = next(p["digest"] for p in platforms if p["platform"].get("architecture") == "amd64")
    manifest, _ = registry_json(f"https://registry-1.docker.io/v2/{REPOSITORY}/manifests/{amd64}", token)
    layers = manifest.get("layers", [])
    return {
        "repository": REPOSITORY,
        "tags": sorted(tags.get("tags", [])),
        "tag": tag,
        "tag_exists": tag in tags.get("tags", []),
        "index_digest": headers.get("docker-content-digest"),
        "latest_index_digest": latest_headers.get("docker-content-digest"),
        "linux_platforms": platforms,
        "amd64_manifest_digest": amd64,
        "amd64_layers": len(layers),
        "amd64_compressed_bytes": sum(int(layer["size"]) for layer in layers),
        "source": "https://registry-1.docker.io/v2/ (token from https://auth.docker.io/token, anonymous)",
    }


def last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text)
    return float(matches[-1]) if matches else None


def parse_logs(case_dir: Path) -> dict[str, Any]:
    block = (case_dir / "log.blockMesh").read_text(encoding="utf-8", errors="replace")
    ico = (case_dir / "log.icoFoam").read_text(encoding="utf-8", errors="replace")
    control = (case_dir / "system" / "controlDict").read_text(encoding="utf-8", errors="replace")
    end_time_match = re.search(r"^\s*endTime\s+([0-9.eE+-]+)\s*;", control, flags=re.MULTILINE)
    end_time = end_time_match.group(1) if end_time_match else None
    time_dirs = sorted(
        (p.name for p in case_dir.iterdir() if p.is_dir() and re.fullmatch(r"[0-9.eE+-]+", p.name)), key=float
    )
    courant = [float(v) for v in re.findall(r"Courant Number mean: \S+ max: ([0-9.eE+-]+)", ico)]
    version = re.search(r"Version:\s*(\S+)", ico)
    build = re.search(r"Build\s*:\s*(.+)", ico)
    n_cells = re.search(r"nCells:\s*(\d+)", block)
    return {
        "openfoam_version_from_log": version.group(1) if version else None,
        "openfoam_build_from_log": build.group(1).strip() if build else None,
        "blockMesh_ended": bool(re.search(r"^End\s*$", block, flags=re.MULTILINE)),
        "icoFoam_ended": bool(re.search(r"^End\s*$", ico, flags=re.MULTILINE)),
        "n_cells": int(n_cells.group(1)) if n_cells else None,
        "control_end_time": end_time,
        "time_directories": time_dirs,
        "final_time_directory_matches_end_time": end_time is not None
        and any(abs(float(d) - float(end_time)) < 1e-12 for d in time_dirs),
        "time_steps": len(re.findall(r"^Time = ", ico, flags=re.MULTILINE)),
        "courant_max_last": courant[-1] if courant else None,
        "courant_max_overall": max(courant) if courant else None,
        "icoFoam_execution_time_s": last_float(r"ExecutionTime = ([0-9.eE+-]+) s", ico),
        "icoFoam_clock_time_s": last_float(r"ClockTime = ([0-9.eE+-]+) s", ico),
        "blockMesh_execution_time_s": last_float(r"ExecutionTime = ([0-9.eE+-]+) s", block),
    }


def main(runtime: str = "docker") -> int:
    if runtime not in {"docker", "podman"}:
        raise ValueError(f"unsupported container runtime: {runtime}")
    args = parse_args()
    if args.record_blocked_attempt is not None:
        return record_blocked_attempt(args.record_blocked_attempt, runtime)
    section_name = f"openfoam_{runtime}"
    script_path = SCRIPT if runtime == "docker" else "spikes/cfd_smoke/scripts/run_openfoam_podman.py"
    executable = runtime_executable(runtime)
    image = f"{REPOSITORY}:{args.tag}"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = smoke_root() / "openfoam" / f"run_{stamp}"
    container = f"adtfs-m1-openfoam-smoke-{stamp.lower()}"
    section: dict[str, Any] = {"status": "failed", "started_utc": utc_now(), "kb_ids": ["cfd-15"], "image": image}
    checks: list[dict[str, Any]] = []
    removed = False
    try:
        version = run([executable, "version", "--format", "{{json .}}"])
        info = run([executable, "info", "--format", "{{json .}}"])
        if info.returncode != 0:
            raise RuntimeError(f"{runtime} engine unavailable: {info.stderr.strip()[-400:]}")
        info_json = json.loads(info.stdout) if info.returncode == 0 else {}
        host_info = info_json.get("host", {}) if runtime == "podman" else info_json
        section[runtime] = {
            "executable": executable,
            "version": json.loads(version.stdout) if version.returncode == 0 else version.stderr,
            "ncpu": host_info.get("NCPU", host_info.get("cpus")),
            "mem_total_bytes": host_info.get("MemTotal", host_info.get("memTotal")),
            "operating_system": host_info.get("OperatingSystem", host_info.get("os")),
        }

        registry = verify_tag(args.tag)
        section["registry"] = registry
        checks.append(
            check(
                "image_tag_verified",
                bool(registry["tag_exists"]) and registry["index_digest"] is not None,
                f"{image} listed on registry-1.docker.io; index {registry['index_digest']}; latest == {args.tag}: "
                f"{registry['latest_index_digest'] == registry['index_digest']}",
            )
        )

        present = run([executable, "image", "inspect", image])
        pull: dict[str, Any] = {"already_present": present.returncode == 0}
        previous = load_report().get("sections", {}).get(section_name, {})
        previous_pull = previous.get("pull", {})
        if present.returncode == 0 and "seconds" in previous_pull:
            pull["timed_pull_from_previous_invocation"] = {
                **previous_pull,
                "invocation_started_utc": previous.get("started_utc"),
                "image_id": previous.get("local_image", {}).get("id"),
            }
        if present.returncode != 0:
            t0 = time.perf_counter()
            pulled = run([executable, "pull", image], timeout=args.timeout_s)
            pull.update(
                {
                    "seconds": time.perf_counter() - t0,
                    "exit_code": pulled.returncode,
                    "output_tail": pulled.stdout.strip().splitlines()[-3:],
                    "stderr_tail": pulled.stderr.strip().splitlines()[-3:],
                }
            )
        section["pull"] = pull
        inspect = run([executable, "image", "inspect", image])
        image_info = json.loads(inspect.stdout)[0]
        listed = run([executable, "image", "ls", image, "--format", "{{json .}}"])
        listing = json.loads(listed.stdout.splitlines()[0]) if listed.returncode == 0 and listed.stdout.strip() else {}
        section["local_image"] = {
            "id": image_info.get("Id"),
            "repo_digests": image_info.get("RepoDigests"),
            "inspect_size_bytes": image_info.get("Size"),
            "inspect_size_note": (
                "Docker Desktop containerd image store: equals the compressed content size"
                if runtime == "docker"
                else "Podman image-store size; not directly comparable with the registry compressed layer sum"
            ),
            "image_ls_size": listing.get("Size"),
            "image_ls_virtual_size": listing.get("VirtualSize"),
            "architecture": image_info.get("Architecture"),
            "os": image_info.get("Os"),
            "created": image_info.get("Created"),
            "entrypoint": image_info.get("Config", {}).get("Entrypoint"),
            "cmd": image_info.get("Config", {}).get("Cmd"),
        }
        accepted_digests = {registry["index_digest"], registry["amd64_manifest_digest"]}
        digest_ok = any(
            any(str(digest) in repo_digest for digest in accepted_digests if digest)
            for repo_digest in image_info.get("RepoDigests") or []
        )
        checks.append(
            check(
                "image_pulled",
                inspect.returncode == 0 and digest_ok,
                f"local image {image_info.get('Id')}: {runtime} image ls size {listing.get('Size')}, store size "
                f"{image_info.get('Size')} bytes; repo digest matches registry index or amd64 manifest: {digest_ok}",
            )
        )

        run_dir.mkdir(parents=True, exist_ok=False)
        script = CONTAINER_SCRIPT.replace("__TUTORIAL__", TUTORIAL)
        command = [
            executable,
            "run",
            "--name",
            container,
            "--network",
            "none",
            "--entrypoint",
            "/bin/bash",
            "--mount",
            f"type=bind,source={run_dir},target=/work",
            "-w",
            "/work",
            image,
            "-c",
            script,
        ]
        section["container"] = {"name": container, "command": [*command[:-1], "<container script>"]}
        section["container_script"] = script
        t0 = time.perf_counter()
        result = run(command, timeout=args.timeout_s)
        wall = time.perf_counter() - t0
        exit_code = run([executable, "inspect", container, "--format", "{{.State.ExitCode}}"])
        logs = run([executable, "logs", container])
        (run_dir / f"{runtime}_run_stdout.txt").write_text(result.stdout + logs.stdout, encoding="utf-8")
        (run_dir / f"{runtime}_run_stderr.txt").write_text(result.stderr + logs.stderr, encoding="utf-8")
        section["run"] = {
            f"{runtime}_run_wall_s": wall,
            "exit_code": result.returncode,
            "container_exit_code": exit_code.stdout.strip(),
            "stdout_tail": result.stdout.strip().splitlines()[-5:],
            "stderr_tail": result.stderr.strip().splitlines()[-5:],
            "bind_mount": str(run_dir),
        }
        timings_path = run_dir / "container_timings.txt"
        if timings_path.exists():
            section["run"]["container_timings_s"] = {
                k: float(v) for k, v in (line.split() for line in timings_path.read_text().splitlines() if line.strip())
            }
        licence = run_dir / "openfoam_licence_evidence.txt"
        section["licence_evidence"] = (
            licence.read_text(encoding="utf-8").strip().splitlines() if licence.exists() else None
        )

        case_dir = run_dir / "cavity"
        parsed = parse_logs(case_dir) if (case_dir / "log.icoFoam").exists() else {}
        section["case"] = {"tutorial": f"$FOAM_TUTORIALS/{TUTORIAL}", **parsed}
        checks.append(
            check(
                "blockMesh_icoFoam_completed",
                result.returncode == 0
                and bool(parsed.get("blockMesh_ended"))
                and bool(parsed.get("icoFoam_ended"))
                and bool(parsed.get("final_time_directory_matches_end_time")),
                f"exit {result.returncode}; blockMesh End={parsed.get('blockMesh_ended')}; icoFoam "
                f"End={parsed.get('icoFoam_ended')}; endTime {parsed.get('control_end_time')} written: "
                f"{parsed.get('final_time_directory_matches_end_time')}; {parsed.get('time_steps')} steps on "
                f"{parsed.get('n_cells')} cells; wall {wall:.1f} s",
            )
        )
    except Exception as exc:
        checks.append(check("run_completed", False, f"exception: {exc!r}", {"traceback": traceback.format_exc()}))
    finally:
        listed = run([executable, "ps", "-a", "--filter", f"name=^{container}$", "--format", "{{.Names}}"])
        if listed.stdout.strip():
            rm = run([executable, "rm", container])
            after = run([executable, "ps", "-a", "--filter", f"name=^{container}$", "--format", "{{.Names}}"])
            removed = rm.returncode == 0 and not after.stdout.strip()
            section["container_removed"] = {"rm_exit_code": rm.returncode, "verified_absent": not after.stdout.strip()}
        checks.append(check("container_removed", removed, f"container {container} removed: {removed}"))

    if run_dir.exists():
        inputs: set[str] = set()
        listing = run_dir / "input_files.txt"
        if listing.exists():
            inputs = {line.strip().removeprefix("./") for line in listing.read_text().splitlines() if line.strip()}
        digest = section.get("registry", {}).get("index_digest", "unknown")

        def is_input(path: Path) -> bool:
            try:
                rel = path.relative_to(run_dir / "cavity").as_posix()
            except ValueError:
                return False
            return rel in inputs

        def source_for(path: Path) -> str:
            if is_input(path):
                return f"docker://{image}@{digest}/$FOAM_TUTORIALS/{TUTORIAL}"
            return generated_source(script_path)

        def licence_for(path: Path) -> str:
            return OPENFOAM_TUTORIAL_LICENCE if is_input(path) else GENERATED_LICENCE

        def notes_for(path: Path) -> str:
            return generated_notes(f"OpenFOAM v2512 cavity smoke test in {image}@{digest}; container {container}")

        records = sidecar_tree(run_dir, source_for=source_for, licence_for=licence_for, notes_for=notes_for)
        section["artifacts"] = {"run_dir": str(run_dir), "files_with_sidecars": len(records)}

    section["checks"] = checks
    section["finished_utc"] = utc_now()
    section["status"] = "passed" if checks and all(c["passed"] for c in checks) else "failed"
    update_section(section_name, section, script=script_path)
    print(json.dumps({k: section.get(k) for k in ("status", "pull", "local_image", "run", "case")}, indent=2))
    return 0 if section["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
