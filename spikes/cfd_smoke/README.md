# CFD toolchain smoke tests (M1, lane `cfd`)

Spike code for the M1 CFD smoke tests. The write-up is `docs/audits/cfd_toolchain_smoke.md`; every quoted number comes
from `validation/reports/spike_cfd_toolchain.json`. Outputs live under `ADTFS_DATA_ROOT/cfd/smoke/` with provenance
sidecars that name the generating script by its SHA-256.

| Path | Purpose |
|---|---|
| `cfd_smoke/lbm_warp.py` | Native Warp D2Q9 BGK lid-driven cavity (halfway bounce-back, moving lid, three top-corner treatments, shifted populations, CUDA graph replay, iterative-error stopping rule, true per-step mass drift) |
| `cfd_smoke/ghia.py` | Comparison with KB `cfd-11` at the tabulated position y = 0.4531; observed order and extrapolation from grid triplets |
| `cfd_smoke/gpu_guard.py` | Exclusive `ADTFS_DATA_ROOT/.gpu.lock`, NVML and CPU sampling, cool-down policy, contamination flags for timed windows |
| `cfd_smoke/report.py`, `artifacts.py`, `toolinfo.py` | Report sections with source manifests, provenance sidecars (and relabelling of legacy ones), version parsing, RTF text extraction |
| `scripts/run_warp_cavity.py`, `scripts/analyze_corner_fields.py` | Sub-task 1: grid study, float32 production runs, mass drift, repeated throughput (GPU, takes the lock); corner-field diagnostics from the saved fields (CPU) |
| `scripts/run_xlb_wsl.py`, `scripts/analyze_xlb_runs.py`, `scripts/collect_xlb_history.py` | Sub-task 2: XLB runs to the steady residual criterion in WSL2 under the lock; convergence-tail statistics of those runs; transient history of the 2026-09-14 runs |
| `wsl/setup_xlb_venv.sh`, `wsl/pin_warp.sh`, `wsl/xlb_cavity_smoke.py`, `wsl/licence_inventory.py` | Run inside WSL2 Ubuntu (venv, compatibility pin, XLB cavity with echoes, installed-metadata licence inventory) |
| `scripts/run_openfoam_podman.py` | Sub-task 3 (CPU only, Podman); the Docker runner remains for historical reproducibility |
| `scripts/run_licence_inventory.py` | WSL venv and Ubuntu licence inventory, Docker Desktop and WSL terms, legacy sidecar relabelling, gist deviation |
| `tests/` | Unit tests (Warp kernels also on the Warp CPU device); GPU tests are marked `gpu` (and `slow`) and hold the GPU lock |

## Reproduce (repository root, Git Bash with `export PATH="<home>/.local/bin:$PATH"`)

```bash
uv run python spikes/cfd_smoke/scripts/run_warp_cavity.py
uv run python spikes/cfd_smoke/scripts/analyze_corner_fields.py
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu --exec bash "$PWD_WSL/spikes/cfd_smoke/wsl/setup_xlb_venv.sh" /path/to/adtfs-xlb
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu --exec bash "$PWD_WSL/spikes/cfd_smoke/wsl/pin_warp.sh" /path/to/adtfs-xlb 1.12.1
uv run python spikes/cfd_smoke/scripts/run_xlb_wsl.py
uv run python spikes/cfd_smoke/scripts/analyze_xlb_runs.py
uv run python spikes/cfd_smoke/scripts/run_openfoam_podman.py
uv run python spikes/cfd_smoke/scripts/run_licence_inventory.py
uv run ruff check spikes/cfd_smoke && uv run ruff format --check spikes/cfd_smoke
uv run pytest spikes/cfd_smoke/tests -m "not gpu and not slow"
```

`$PWD_WSL` is the repository root in `/mnt/c/...` form. The Warp run honours the thermal policy: a watched clock-event
reason that persists for more than 60 s inside one run triggers a 10 min cool-down, so the wall time is much longer than
the GPU time.

The OpenFOAM command requires a running Podman machine on Windows. It writes a new `openfoam_podman` report section;
the previously measured `openfoam_docker` section is retained unchanged. Do not run this smoke test during an
exclusive latency benchmark window.
