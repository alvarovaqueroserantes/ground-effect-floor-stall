"""Gate G0 (milestone M0): reproducible environment and local git governance.

Acceptance (docs/validation_gates.md, G0): Python 3.13 environment; torch CUDA on sm_120 with bf16 autocast; numba JIT;
native Warp CUDA; FastF1 importable only in its isolated environment; origin/main is an ancestor of HEAD; hooksPath is
.githooks; push URL configured to the repository (push enabled, ADR-0019); the pre-push hook exits 0 and no deny rule
blocks git push (ADR-0019: push is allowed, but only when the owner explicitly asks and after an account check);
repo-local autocrlf=false with .gitattributes; user inputs unchanged; data root outside the repository.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

from validation.gates.base import REPO_ROOT, CheckResult, GateReport, git, run_checks

GATE_FILE = Path(__file__)
EXPECTED_EMAIL = "227114990+alvarovaqueroserantes@users.noreply.github.com"
# SHA-256 of the user inputs as received on 2026-09-13 (they must never be modified).
INPUT_SHA256 = {
    "instructions.md": "1b3061045baead581e068a8d6ba97faab7485d25545079b9eefef8fb0bc8ea94",
    "sources.md": "c64da18eca01db823d27b1a7299e6d6a5ba4977d5274c51c10ac8356b57ea44a",
}
FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".ld", ".ldx", ".ibt", ".parquet", ".npz", ".h5", ".mp4", ".webm")


def check_python_313() -> CheckResult:
    ok = sys.version_info[:2] == (3, 13)
    return CheckResult(id="python_313", passed=ok, detail=sys.version.split()[0])


def check_torch_cuda_sm120() -> CheckResult:
    import torch

    if not torch.cuda.is_available():
        return CheckResult(id="torch_cuda_sm120", passed=False, detail="CUDA not available")
    capability = torch.cuda.get_device_capability(0)
    a = torch.arange(1024, device="cuda", dtype=torch.float32)
    total = float((a * 2.0).sum().item())
    ok = capability == (12, 0) and total == float(1024 * 1023)
    return CheckResult(
        id="torch_cuda_sm120",
        passed=ok,
        detail=(
            f"{torch.__version__} cuda {torch.version.cuda} on {torch.cuda.get_device_name(0)} capability {capability}"
        ),
        data={"capability": list(capability), "bf16_supported": torch.cuda.is_bf16_supported()},
    )


def check_amp_bf16_autocast() -> CheckResult:
    import torch

    layer = torch.nn.Linear(8, 4).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = layer(torch.randn(2, 8, device="cuda"))
    ok = out.dtype == torch.bfloat16
    return CheckResult(id="amp_bf16_autocast", passed=ok, detail=f"autocast output dtype {out.dtype}")


def check_numba_jit() -> CheckResult:
    import numba
    import numpy as np

    @numba.njit(cache=False)
    def _sum_sq(x: np.ndarray) -> float:  # type: ignore[type-arg]
        acc = 0.0
        for v in x:
            acc += v * v
        return acc

    value = _sum_sq(np.arange(10.0))
    return CheckResult(id="numba_jit", passed=value == 285.0, detail=f"numba {numba.__version__} result {value}")


def check_warp_cuda() -> CheckResult:
    import numpy as np
    import warp as wp

    wp.config.quiet = True
    wp.init()

    @wp.kernel
    def _axpy(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32), a: wp.float32) -> None:  # type: ignore[valid-type]
        i = wp.tid()
        y[i] = a * x[i] + y[i]

    n = 4096
    x = wp.array(np.ones(n, dtype=np.float32), device="cuda:0")
    y = wp.array(np.full(n, 2.0, dtype=np.float32), device="cuda:0")
    wp.launch(_axpy, dim=n, inputs=[x, y, 3.0], device="cuda:0")
    wp.synchronize_device("cuda:0")
    ok = bool(np.allclose(y.numpy(), 5.0))
    return CheckResult(id="warp_cuda", passed=ok, detail=f"warp {wp.config.version} axpy on cuda:0 ok={ok}")


def check_fastf1_isolated() -> CheckResult:
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv.exe")
    proc = subprocess.run(
        [uv, "run", "--project", str(REPO_ROOT / "tools" / "ingest_fastf1"), "adtfs-ingest-fastf1", "--versions"],
        cwd=REPO_ROOT / "tools" / "ingest_fastf1",
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if proc.returncode != 0:
        return CheckResult(id="fastf1_isolated", passed=False, detail=proc.stderr[-500:])
    versions = json.loads(proc.stdout.strip().splitlines()[-1])
    pandas_major = int(versions["pandas"].split(".")[0])
    main_env_has_fastf1 = importlib.util.find_spec("fastf1") is not None
    ok = versions["fastf1"] == "3.8.3" and pandas_major < 3 and not main_env_has_fastf1
    return CheckResult(
        id="fastf1_isolated",
        passed=ok,
        detail=f"ingest env {versions}; fastf1 importable in main env: {main_env_has_fastf1}",
        data=versions,
    )


def check_origin_main_ancestor() -> CheckResult:
    proc = git("merge-base", "--is-ancestor", "origin/main", "HEAD")
    return CheckResult(id="origin_main_ancestor", passed=proc.returncode == 0, detail=f"returncode {proc.returncode}")


def check_hooks_path() -> CheckResult:
    value = git("config", "--local", "--get", "core.hooksPath").stdout.strip()
    return CheckResult(id="hooks_path", passed=value == ".githooks", detail=value or "<unset>")


def check_push_url_configured() -> CheckResult:
    """Push enabled (ADR-0019): the push URL is the real fetch URL, not the ADR-0011 sentinel."""
    push = git("remote", "get-url", "--push", "origin").stdout.strip()
    fetch = git("remote", "get-url", "origin").stdout.strip()
    ok = push == fetch and push != "DISABLED_NO_PUSH" and push.startswith("https://github.com/")
    return CheckResult(id="push_url_configured", passed=ok, detail=f"push={push!r} fetch={fetch!r}")


def check_pre_push_hook_passes() -> CheckResult:
    """Push enabled (ADR-0019): the pre-push hook is a no-op placeholder, not an abort."""
    sh = shutil.which("sh") or r"C:\Program Files\Git\usr\bin\sh.exe"
    proc = subprocess.run(
        [sh, str(REPO_ROOT / ".githooks" / "pre-push")], capture_output=True, text=True, check=False, timeout=30
    )
    return CheckResult(
        id="pre_push_hook_passes",
        passed=proc.returncode == 0,
        detail=f"hook exit {proc.returncode}: {proc.stderr.strip()[:200]}",
    )


def check_line_endings() -> CheckResult:
    autocrlf = git("config", "--local", "--get", "core.autocrlf").stdout.strip()
    attributes = REPO_ROOT / ".gitattributes"
    has_rule = attributes.exists() and "eol=lf" in attributes.read_text(encoding="utf-8")
    return CheckResult(
        id="line_endings", passed=autocrlf == "false" and has_rule, detail=f"autocrlf={autocrlf} eol_rule={has_rule}"
    )


def check_local_identity() -> CheckResult:
    email = git("config", "--local", "--get", "user.email").stdout.strip()
    return CheckResult(id="local_identity", passed=email == EXPECTED_EMAIL, detail=email or "<unset>")


def check_claude_push_not_denied() -> CheckResult:
    """Push enabled (ADR-0019): no `.claude/settings.json` deny rule blocks `git push`."""
    settings = REPO_ROOT / ".claude" / "settings.json"
    deny = json.loads(settings.read_text(encoding="utf-8")).get("permissions", {}).get("deny", [])
    ok = not any("git push" in rule for rule in deny)
    return CheckResult(id="claude_push_not_denied", passed=ok, detail=f"deny rules: {deny}")


def check_no_forbidden_tracked() -> CheckResult:
    tracked = git("ls-files").stdout.splitlines()
    staged = git("diff", "--cached", "--name-only").stdout.splitlines()
    bad = sorted({p for p in tracked + staged if p.lower().endswith(FORBIDDEN_SUFFIXES)})
    return CheckResult(id="no_forbidden_tracked", passed=not bad, detail=f"forbidden files: {bad}")


def check_inputs_unchanged() -> CheckResult:
    import hashlib

    mismatches = {
        name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
        for name, expected in INPUT_SHA256.items()
        if hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest() != expected
    }
    return CheckResult(id="inputs_unchanged", passed=not mismatches, detail=f"mismatches: {mismatches}")


ROOT_ALLOWLIST = frozenset(
    {
        # files
        ".gitattributes",
        ".gitignore",
        ".python-version",
        "CLAUDE.md",
        "README.md",
        "instructions.md",
        "pyproject.toml",
        "sources.md",
        "uv.lock",
        # directories
        ".claude",
        ".git",
        ".githooks",
        ".github",
        "benchmarks",
        "configs",
        "contracts",
        "docs",
        "spikes",
        "src",
        "tests",
        "tools",
        "validation",
        "video",
        # local caches and environments (git-ignored)
        ".hypothesis",
        ".mypy_cache",
        ".numba_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
    }
)


def check_root_hygiene() -> CheckResult:
    """No stray entries at the repository root (unquoted shell redirections create zero-byte files there)."""
    unexpected = sorted(p.name for p in REPO_ROOT.iterdir() if p.name not in ROOT_ALLOWLIST)
    return CheckResult(id="root_hygiene", passed=not unexpected, detail=f"unexpected root entries: {unexpected}")


def check_input_attributes() -> CheckResult:
    """User inputs are committed with -text so their bytes (CRLF in instructions.md) never change."""
    out = git("check-attr", "text", "--", "instructions.md", "sources.md").stdout
    ok = out.count("text: unset") == 2
    return CheckResult(id="input_attributes", passed=ok, detail=out.strip().replace("\n", "; "))


def check_data_root_outside_repo() -> CheckResult:
    from adtfs.core.config import get_settings

    root = get_settings().data_root.resolve()
    inside = root == REPO_ROOT or REPO_ROOT in root.parents
    return CheckResult(id="data_root_outside_repo", passed=not inside, detail=str(root))


CHECKS = [
    check_python_313,
    check_torch_cuda_sm120,
    check_amp_bf16_autocast,
    check_numba_jit,
    check_warp_cuda,
    check_fastf1_isolated,
    check_origin_main_ancestor,
    check_hooks_path,
    check_push_url_configured,
    check_pre_push_hook_passes,
    check_line_endings,
    check_local_identity,
    check_claude_push_not_denied,
    check_no_forbidden_tracked,
    check_inputs_unchanged,
    check_input_attributes,
    check_root_hygiene,
    check_data_root_outside_repo,
]


def run() -> GateReport:
    return run_checks("G0", 0, GATE_FILE, CHECKS)
