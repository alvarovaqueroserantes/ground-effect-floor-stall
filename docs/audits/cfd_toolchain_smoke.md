# Audit: CFD toolchain smoke tests (M1, lane `cfd`)

- **Revision:** 2026-09-16 (M1 close-out). Replaces the 2026-09-14 write-up, whose Warp numbers came from a kernel with
  a first-order top-corner treatment, a second-order extrapolation that was assumed rather than observed, single-shot
  throughput timing and XLB comparisons taken before steady state.
- **Gate context:** G1 lists "XLB-WSL2 and OpenFOAM smoke tests" among the M1 spikes (`docs/validation_gates.md`). The
  Ghia check borrows the G5 tolerance only as a reference: G5 is the non-blocking M5 gate (ADR-0007) and is not claimed.
  The in-house Warp kernel is **smoke-tested, not validated** (orchestrator decision D11).
- **Evidence:** every number below is taken from `validation/reports/spike_cfd_toolchain.json`. Each report section
  carries a `source_manifest` with the SHA-256 of its generating script and of every lane source file, the package
  versions, the git HEAD and `git_dirty: true` (the lane sources are untracked). Outputs live under
  `ADTFS_DATA_ROOT/cfd/smoke/`, each with a provenance sidecar; every file generated in this revision names its
  generating script by SHA-256 (older sidecars were relabelled, §3).

## Summary

| Section | Report status | Result |
|---|---|---|
| 1. Native Warp D2Q9 BGK cavity, Re = 100, `cuda:0` | `partial` | Review 8 confirmed: the 2026-09-14 top-corner treatment converges at first order (observed order 0.98). The kernel now offers three treatments; the new default (`stationary_link`) converges at second order in whole-profile norms. All treatments converge to u(y = 0.4531) between −0.213919 and −0.214025, 1.43 % to 1.48 % from `cfd-11`, a margin of about 0.5 percentage points to the ±2 % G5 check. True per-step float64 mass drift 3.2e-19. Throughput medians 1,764–3,013 MLUPS with graph replay, but no repeat was free of contamination flags, so the throughput check fails |
| 2. XLB 0.3.1 in WSL2 | `inconclusive` | No run met the 2e-9 residual criterion: XLB's FP32 runs stall at a round-off floor (2.4e-9 to 6.8e-9). At that floor the XLB Warp backend is repeatable, and the JAX backend with deterministic XLA GPU ops and TF32 disabled agrees with it to 1.0e-4 u_lid. With default settings the JAX backend never becomes steady on this GPU (residual about 5e-6, lid-row velocity 1.00229 u_lid) and differs by up to 0.096 u_lid; on the CPU it agrees. The echoed ω, Re and lid velocity are identical. The 26 % figure came from transient fields |
| 3. OpenFOAM ESI v2512 in Docker | `passed` (2026-09-14) | Re-run blocked: Docker Desktop 4.48.0 fails to start its engine. The 2026-09-14 run (blockMesh + icoFoam, 400 cells, `endTime` 0.5, exit 0) stands, with an unrecorded script version; 157 legacy sidecars relabelled |
| 4. Licence evidence | `passed` | WSL XLB venv: 62 distributions inventoried (48 permissive, 1 MPL-2.0, 13 NVIDIA proprietary); Ubuntu 544 packages tallied; Docker Subscription Service Agreement (July 2, 2025) §4.2 limits recorded; WSL repository licence at 2.6.1 is MIT |

## Rules applied

- **Knowledge base:** `cfd-11` (Ghia et al. 1982, Re = 100: tabulated u = −0.21090 at y = 0.4531), `cfd-02` (FluidX3D
  D3Q19 planning figures; about 3,000 MLUPS for XLB-Warp, inferred, low confidence), `cfd-05` and `oss-24` (XLB is
  Apache-2.0), `cfd-07` and `oss-23` (Warp 1.17 wheels on CUDA 12.9), `cfd-15` (opencfd image tags), `oss-15` (JAX pip
  CUDA wheels are Linux-only and experimental on WSL2), `realtime-24` (NVML clock-event reasons).
- **Ghia data:** only the `cfd-11` value is used, and it is compared at its tabulated position y = 0.4531. The spline
  minimum of the solution is reported as a diagnostic only.
- **Wording:** the in-house Warp kernel is *smoke-tested*, not validated. G5 is the non-blocking M5 gate (ADR-0007); its
  ±2 % tolerance is borrowed here as a reference and not claimed (orchestrator decision D11).
- **Lattice Mach cap:** `docs/equations.md` §8 requires Ma_lat ≤ 0.1; the acoustic series uses u_lid = 0.05 (Ma 0.0866).
- **GPU policy (`CLAUDE.md`, `docs/architecture.md` "Thermal policy"):** every GPU job held `ADTFS_DATA_ROOT/.gpu.lock`.
  NVML temperature, power, utilization, memory and clock-event reasons were sampled every second together with host CPU
  load. A cool-down of 10 min followed every HwThermalSlowdown, SwThermalSlowdown or SwPowerCap that persisted for 60 s
  inside one run; separate runs were separated by 3 s idle pauses.
- **Download hosts:** in this revision only raw.githubusercontent.com (the `LICENSE` of `microsoft/WSL` at tag 2.6.1,
  with a provenance sidecar). On 2026-09-14: pypi.org and files.pythonhosted.org (pip in WSL), raw.githubusercontent.com
  (Warp source evidence), auth.docker.io and registry-1.docker.io (OpenFOAM tag check and pull), and the one
  **gist.github.com** page access recorded as Deviation 1. No package was installed in this revision, no account was
  created and no root access was used in WSL.

## Environment and GPU contention

- **Host:** Windows 11 (10.0.26200), AMD64 Family 26 Model 36, main-environment Python 3.13.
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU, `sm_120`, 8150.56 MiB; Warp 1.17.0 (release mode) on the CUDA 12.9
  toolkit with CUDA driver 13.1.
- **Contention:** the GPU also drives the display. Processes holding GPU contexts when the Warp invocation started:
  ClickToDo, Notepad, OmenCommandCenterBackground, dwm, explorer. Other processes loaded the CPU during the runs (18 %
  to 54 % mean total load inside the Warp throughput windows). No exclusive window was available, so every throughput
  window carries contamination flags (§1.5).
- **GPU time in this revision:** the recorded invocations held the GPU lock for 2,017 s (Warp; 726 s of GPU work), 695 s
  and 325 s (XLB). The two stopped invocations (Deviations 3 and 4) and the GPU unit tests add a few minutes. The total
  stays well inside the 90 min budget.

## 1. Native Warp D2Q9 BGK lid-driven cavity

**Kernel** (`spikes/cfd_smoke/cfd_smoke/lbm_warp.py`): one fused pull-stream and BGK collide pass per step, two
population copies, shifted populations (g = f − w) by default, halfway bounce-back on all walls with Ladd's moving-wall
term on the lid (ρ₀ = 1), Re = u_lid·n/ν with cavity side L = n cells, CUDA graph replay.

### 1.1 Top-corner lid treatment

**Finding (review 8).** In the 2026-09-14 kernel both diagonal links of each top-corner node carried the lid term,
including the link that leaves through the corner point itself, where the lid velocity jumps to the side-wall velocity.
That treatment converges at first order, so the −0.056 % agreement at 129² was two errors cancelling, and the
second-order Richardson estimate of the earlier report was unjustified.

**Treatments now available** (`lbm_warp.CORNER_TREATMENTS`, selected per run and recorded in every case record):

| Treatment | Corner-point link | Other diagonal of a corner node | Mass |
|---|---|---|---|
| `lid` (2026-09-14 kernel) | lid term | lid term | conserved at every node |
| `stationary_link` (new default) | stationary bounce-back | lid term | total mass conserved; the two corner nodes exchange u_lid/6 per step with the flow (a sink at the top-left, a source at the top-right node) |
| `stationary_node` | stationary bounce-back | stationary bounce-back | conserved at every node (corner nodes belong to the side walls, as in XLB's cavity example) |

### 1.2 Grid study (float64)

**Set-up.** Re = 100 on n = 65, 129, 257, 513 (acoustic scaling: u_lid = 0.05, Ma 0.0866, τ = 0.5975, 0.6935, 0.8855,
1.2695) and n = 65, 129, 257 (diffusive scaling: τ = 0.5975 fixed, u_lid = 0.05, 0.025194, 0.012646, Ma 0.0866, 0.0436,
0.0219), for all three treatments. Every run stopped only when the residual was below 2e-9 **and** the estimated
remaining change of the field (residual × K × ρ/(1 − ρ), ρ the per-check decay ratio over five checks) was at most 1e-8
in u/u_lid, for three consecutive checks. The final estimates were 1.4e-9 to 8.7e-9, at least 120 times smaller than the
smallest grid-to-grid difference used for an order below (1.1e-6). Total relative mass drift stayed below 1.2e-17 in
every run. u is compared at the tabulated position y = 0.4531 (`cfd-11`: −0.21090).

**Acoustic scaling, u(y = 0.4531)/u_lid** (error relative to `cfd-11`):

| n | `lid` | `stationary_link` | `stationary_node` |
|---|---|---|---|
| 65 | −0.208063 (+1.345 %) | −0.213999 (−1.469 %) | −0.207881 (+1.431 %) |
| 129 | −0.210939 (−0.019 %) | −0.213950 (−1.446 %) | −0.210922 (−0.010 %) |
| 257 | −0.212411 (−0.717 %) | −0.213928 (−1.436 %) | −0.212408 (−0.715 %) |
| 513 | −0.213160 (−1.072 %) | −0.213922 (−1.433 %) | −0.213160 (−1.071 %) |

**Observed orders and grid-converged estimates** (triplets of successive grids; extrapolation with the observed order of
the finest triplet; profile orders from the RMS and max differences of whole centreline profiles between successive
grids):

| Scaling, treatment | Order of u(0.4531): 65-129-257 / 129-257-513 | Order of the vertical u profile (RMS) | Order of the horizontal v profile (RMS) | Grid-converged u(0.4531) | vs `cfd-11` | Margin to ±2 % |
|---|---|---|---|---|---|---|
| acoustic, `lid` | 0.98 / 0.98 | 0.98 / 0.98 | 1.04 / 1.01 | −0.213930 | −1.437 % | 0.56 pp |
| acoustic, `stationary_link` | 1.22 / 1.75 | 1.91 / 1.91 | 2.05 / 1.94 | −0.213919 | −1.432 % | 0.57 pp |
| acoustic, `stationary_node` | 1.05 / 0.99 | 1.05 / 1.00 | 1.04 / 1.02 | −0.213924 | −1.434 % | 0.57 pp |
| diffusive, `lid` | 0.97 | 0.98 | 1.04 | −0.214025 | −1.482 % | 0.52 pp |
| diffusive, `stationary_link` | 4.23 (differences 2.0e-5, 1.1e-6) | 2.07 | 2.00 | −0.213978 | −1.459 % | 0.54 pp |
| diffusive, `stationary_node` | 1.03 | 1.03 | 1.04 | −0.213919 | −1.431 % | 0.57 pp |

**What this shows.**
- **Review 8 is confirmed.** With the 2026-09-14 treatment (`lid`) the solution converges at first order (observed
  orders 0.97 to 1.04 under both scalings, for the Ghia point and for whole profiles). The earlier −0.056 % at 129² was
  the crossing of a first-order error through zero, and the earlier second-order Richardson estimate had no basis.
- **The corner treatment is the cause.** `stationary_node`, which removes the lid term from both corner links, is also
  first order. `stationary_link`, which treats only the link through the corner point as stationary, converges at second
  order in the profile norms under both scalings; at the Ghia point its differences are already below 5e-5 from n = 65.
  The first-order behaviour follows the diffusive refinement too, so it is not an artefact of the growing τ or of the
  fixed Mach number of acoustic scaling.
- **All treatments converge to the same answer.** The six grid-converged estimates lie between −0.213919 and −0.214025,
  i.e. 1.43 % to 1.48 % more negative than the `cfd-11` value. A grid-converged solver therefore sits about 1.4 % from
  the tabulated Ghia point, which leaves the ±2 % G5 check a margin of only about 0.5 percentage points. For
  `stationary_link` the two scalings differ by 6e-5 (−0.213919 at fixed Ma 0.0866, −0.213978 with Ma falling to 0.0219).
- **Spline minimum (diagnostic only):** −0.21399 at y = 0.4583 for `stationary_link` at 513²; it is not compared with
  the tabulated value.

**Decision for the smoke kernel.** `stationary_link` is the default treatment of `CavityCase` from this revision,
because it is the only one of the three whose whole-profile convergence is second order. Its cost is local: the two
top-corner nodes exchange u_lid/6 of mass per step with the flow, a sink at the top-left and a source at the top-right
node, while total mass stays conserved to round-off (below 1.2e-17 relative in the float64 runs). The corner-field
diagnostics below quantify that local effect. This is a smoke-test choice, not a validated boundary condition: the G5
ladder at M5 must re-examine the corner treatment, and the Couette-order test of G5 would not detect a corner-only
error.

**Corner-field diagnostics** (`corner_field_diagnostics`, `scripts/analyze_corner_fields.py`, acoustic float64 fields
with verified sidecars):
- **Density at the corners.** The largest density deviation sits at the top-right corner node for every treatment and
  grows with resolution, as expected at the velocity discontinuity. At 513²: ρ = 0.9316 / 1.0785 (top-left / top-right)
  for `lid`, 0.9259 / 1.0843 for `stationary_link` and 0.9500 / 1.0602 for `stationary_node`. Outside 5 × 5-node boxes
  at the two top corners the largest deviation is 0.0208, 0.0210 and 0.0205. The local mass exchange of
  `stationary_link` therefore changes the corner density by less than 0.006 relative to `lid`.
- **Where the treatments differ.** Over the whole field the treatments differ by up to 0.11 to 0.25 u_lid, inside the 10
  % band next to the walls. In the interior (that band excluded), `lid` and `stationary_link` differ by 0.0168, 0.0073,
  0.0037 and 0.0019 u_lid on 65², 129², 257² and 513², halving with each refinement; `lid` and `stationary_node` differ
  by 5.1e-6 u_lid at 513².

### 1.3 Production precision (float32, shifted populations, M1 residual criterion)

Residual below 2e-9 for three consecutive checks (no iterative-error criterion, because float32 round-off limits it):

| Treatment | n | Steps | u(0.4531) | vs `cfd-11` | float32 − float64 (same grid) | Stepping MLUPS |
|---|---|---|---|---|---|---|
| `lid` | 129 | 56,000 | −0.210951 | −0.024 % | −1.23e-5 | 1,673 |
| `lid` | 257 | 98,000 | −0.212407 | −0.714 % | +4.6e-6 | 2,858 |
| `stationary_link` | 129 | 56,000 | −0.213962 | −1.452 % | −1.24e-5 | 1,586 |
| `stationary_link` | 257 | 98,000 | −0.213923 | −1.434 % | +5.0e-6 | 2,944 |
| `stationary_node` | 129 | 56,000 | −0.210933 | −0.015 % | −1.08e-5 | 1,653 |
| `stationary_node` | 257 | 98,000 | −0.212403 | −0.712 % | +4.9e-6 | 2,776 |

The production precision and stopping rule reproduce the float64 grid-study values to about 1e-5 u_lid, well below the
treatment and grid effects above.

### 1.4 Mass drift (review 37)

The field formerly named `max_abs_rel_drift_change_per_step` was a mean rate over each check interval. It is now
`max_interval_mean_abs_rel_drift_rate_per_step` with its `interval_steps`, and the float64 closed box is also measured
one step at a time.

| Variant (n = 129, `stationary_link`) | Steps | Measure | Value |
|---|---|---|---|
| float64, shifted, closed box, population sum read after **every single step** | 2,000 | max \|relative drift change\| in one step | 3.20e-19 (G5 reference ≤ 1e-12 per step) |
| float64, shifted | 20,000 | total relative drift; max interval-mean rate per step (K = 1,000) | 2.64e-18; 6.47e-22 |
| float32, shifted (production run) | 56,000 | total; per 1e4 steps (fitted); max interval-mean rate per step (K = 2,000) | −9.84e-9; −1.91e-9; 1.94e-12 |
| float32, unshifted | 200,000 | total; per 1e4 steps (fitted); max interval-mean rate per step (K = 1,000) | 3.00e-3; 1.50e-4; 1.52e-8 |

Unshifted float32 storage accumulates a secular mass gain about five orders of magnitude larger than shifted storage.
These rows inform G5 at M5 and are not a G5 claim.

### 1.5 Throughput (review 36)

**Protocol.** Each case repeated three times with CUDA graph replay (n = 129 to 2049, about 2e10 cell updates each) and
without it (n = 129 and 257, about 5e9). NVML and host CPU load were sampled every second. Before each timed window the
process idled 3 s; the idle samples measure foreign GPU load. A window is flagged when a power-cap, slowdown or thermal
reason appears inside it, when the temperature reaches 87 °C, or when the idle utilization before it exceeds 5 %
(`gpu_guard.assess_window`, the rule of the latency lane, KB `realtime-24`). Stepping time is synchronized GPU time
without host checks.

| n | CUDA graph | Median MLUPS (min–max) | Spread | Million population updates/s (median) | D3Q19-equivalent MLUPS (context) | Process CPU (mean %) | Clean repeats |
|---|---|---|---|---|---|---|---|
| 129 | yes | 1,764 (1,700–1,856) | 8.8 % | 15,877 | 836 | 86 | 0/3 |
| 257 | yes | 2,789 (2,693–2,790) | 3.5 % | 25,103 | 1,321 | 17 | 0/3 |
| 513 | yes | 2,897 (2,877–3,113) | 8.1 % | 26,071 | 1,372 | 4 | 0/3 |
| 1025 | yes | 2,872 (2,815–3,187) | 13.0 % | 25,846 | 1,360 | 4 | 0/3 |
| 2049 | yes | 3,013 (2,964–3,119) | 5.1 % | 27,121 | 1,427 | 40 | 0/3 |
| 129 | no | 624 (585–654) | 11.1 % | 5,617 | 296 | 92 | 0/3 |
| 257 | no | 2,270 (1,816–2,347) | 23.4 % | 20,432 | 1,075 | 81 | 0/3 |

- **No clean window.** Every repeat is flagged for foreign GPU utilization above 5 % in its idle samples (6 % to 59 %;
  the GPU also drives the display and other processes held GPU contexts: ClickToDo, Notepad,
  OmenCommandCenterBackground, dwm, explorer), and every graph-replay repeat also shows SwPowerCap. Host CPU load over
  all logical processors averaged 18 % to 54 % inside the windows because other work ran on the machine. The medians are
  therefore contaminated smoke measurements, not benchmarks; the check `throughput_clean_repeat_per_case` fails and the
  section status is `partial`.
- **Host dispatch** limits small grids: the process uses most of one logical processor at n = 129 with and without graph
  replay, and graph replay raises throughput there by a factor of 2.8.
- **Planning context (KB `cfd-02`).** The KB planning figure of about 3,000 MLUPS for XLB-Warp is for D3Q19 (inferred,
  low confidence). D2Q9 moves 9 populations per node, so the in-house kernel's 25,800–27,100 million population updates
  per second on large grids correspond to about 1,360–1,430 D3Q19-equivalent MLUPS if throughput is bandwidth limited,
  roughly half the planning figure. This is context only: a D3Q19 kernel has not been measured, and the roadmap rule
  "re-plan if measured throughput diverges by more than 30 %" must be applied to a D3Q19 measurement at M5.

**NVML and lock (Warp invocation):** lock acquired 16:37:58 UTC with 0.013 s wait; 2,006 samples; 41–73 °C (the lowest
after a cool-down); power up to 100.7 W with the enforced limit varying between 65 and 95 W; utilization up to 100 %;
SwPowerCap in 644 samples. Two cool-downs of 600 s were triggered by SwPowerCap persisting for 60 s inside the n = 513
`lid` and `stationary_link` runs (73 °C and 70 °C before, 60 °C and 41 °C after). Lock held 2,017 s, of which 726 s were
GPU work including host-side checks. Lock released.

## 2. XLB 0.3.1 in WSL2

**Environment** (unchanged since 2026-09-14): WSL 2.6.1.0, kernel 6.6.87.2, Ubuntu 26.04 LTS, venv Python 3.14.4 at
`/path/to/adtfs-xlb/venv`; xlb 0.3.1, jax/jaxlib/jax-cuda12-plugin/jax-cuda12-pjrt 0.11.1, numpy 2.5.3. XLB 0.3.1 does
not import with the `warp-lang` that pip resolves by default (1.17.0: `ImportError: cannot import name 'ScopedTimer'
from 'warp.utils'`), so the venv pins `warp-lang==1.12.1` (check `xlb_031_works_with_pip_default_resolution` fails by
design). `wsl -d Ubuntu -- nvidia-smi` sees the RTX 5070 Laptop GPU. Case: 129 × 129 nodes (and 33 × 33), D2Q9 BGK,
FP32/FP32, u_lid = 0.05, Re = 100 with L = n − 1, halfway bounce-back walls and an equilibrium lid on the top row
without its edges, as in XLB's cavity example; this set-up differs from the in-house kernel, so XLB and in-house values
are not compared.

**Method changes (review 38).** The 2026-09-14 comparison stopped every run after 20,010 steps, before steady state, and
the 26 % JAX-versus-Warp gap quoted in ADR-0014 came from those transient fields. The runs now iterate to the residual
criterion of the native solver: max |u^n − u^(n−K)| / (u_lid K) over all nodes and both components, K = 2,000 steps,
below 2e-9 for three consecutive checks after at least 10,000 steps, capped at 200,000 steps on 129² and 100,000 on 33²,
600 s per run and 30 min for the whole XLB GPU phase. XLB stores unshifted FP32 populations, so a run that stops at its
step cap with a final residual of at most 1e-8 is compared "at the float32 residual floor"; any run that misses the
criterion makes the section inconclusive. On the 129² case the plan runs the XLB Warp backend twice, the JAX backend
three times with default settings and once with deterministic XLA GPU ops and TF32 disabled
(`XLA_FLAGS=--xla_gpu_deterministic_ops=true`, `NVIDIA_TF32_OVERRIDE=0`); an appended invocation added a second
deterministic run and one run with each setting alone. Both backends also run a 33² case on the GPU and with the GPU
hidden (`CUDA_VISIBLE_DEVICES=`), which separates the backend code paths from the GPU kernels. Two short echo-only runs
(4,000 steps, one per backend) echo, from inside the stepper, the `omega` and `timestep` that the compiled step receives
(JAX: `jax.debug.callback` in the wrapped pull implementation and collision operator; Warp: the inputs passed to the
stepper kernel launch), the lid velocity stored in the boundary-condition object and the Reynolds number implied by the
echoed `omega`. Steady fields are saved as float64 `.npz` files and compared node by node. The JAX echo run carries a
host callback per step, so echo runs are not used for throughput or comparisons.

**Runs** (section `xlb_wsl2`; two invocations under the lock, the second appended three JAX runs with `--append`; the
comparisons were recomputed over all runs with `--recompute-only`; convergence tails from `scripts/analyze_xlb_runs.py`
over the last 25 checks = 50,000 steps):

| Run | Device, n | Steps | Final residual | Residual over the last 25 checks | u_min/u_lid (node) | u_min range, last 25 checks | Lid-row mean ux/u_lid | Stepping MLUPS |
|---|---|---|---|---|---|---|---|---|
| `warp_default_run0` | GPU, 129 | 200,000 | 3.45e-9 | 2.35e-9 – 3.60e-9 | −0.21535 (58) | 2.4e-6 | 1.0000004 | 337.9 |
| `warp_default_run1` | GPU, 129 | 200,000 | 3.45e-9 | identical to run0 | −0.21535 (58) | 2.4e-6 | 1.0000004 | 368.4 |
| `jax_default_run0` | GPU, 129 | 200,000 | 5.34e-6 | 4.60e-6 – 6.16e-6 | −0.22995 (72) | 5.8e-3 (nodes 66–74) | 1.00229 | 23.2 |
| `jax_default_run1` | GPU, 129 | 200,000 | 5.49e-6 | 4.57e-6 – 6.21e-6 | −0.22328 (73) | 3.8e-3 (nodes 68–73) | 1.00229 | 27.0 |
| `jax_default_run2` | GPU, 129 | 200,000 | 5.49e-6 | identical to run1 | −0.22328 (73) | 3.8e-3 | 1.00229 | 30.7 |
| `jax_deterministic_run0` | GPU, 129 | 200,000 | 2.63e-9 | 2.40e-9 – 3.26e-9 | −0.21536 (58) | 2.2e-6 | 1.0000010 | 35.9 |
| `jax_deterministic_run1` | GPU, 129 | 200,000 | 2.63e-9 | identical to run0 | −0.21536 (58) | 2.2e-6 | 1.0000010 | 35.0 |
| `jax_tf32off_run0` | GPU, 129 | 200,000 | 5.34e-6 | identical to `jax_default_run0` | −0.22995 (72) | 5.8e-3 | 1.00229 | 35.0 |
| `jax_detops_run0` | GPU, 129 | 200,000 | 5.16e-6 | 4.15e-6 – 6.27e-6 | −0.22007 (74) | 5.2e-3 (nodes 69–74) | 1.00229 | 34.1 |
| `warp_default_n33_run0` | GPU, 33 | 100,000 | 4.17e-9 | 3.53e-9 – 6.79e-9 | −0.23808 (14) | 6.3e-6 | 1.0000002 | 30.3 |
| `jax_default_n33_run0` | GPU, 33 | 100,000 | 9.44e-6 | 7.53e-6 – 1.18e-5 | −0.22466 (15) | 1.3e-2 (nodes 12–15) | 1.00290 | 2.2 |
| `warp_cpu_n33_run0` | CPU, 33 | 100,000 | 3.81e-9 | 3.36e-9 – 5.70e-9 | −0.23807 (14) | 7.1e-6 | 1.0000004 | 13.6 |
| `jax_cpu_n33_run0` | CPU, 33 | 100,000 | 3.79e-9 | 2.98e-9 – 5.28e-9 | −0.23808 (14) | 4.7e-6 | 1.0000002 | 18.1 |

`deterministic` sets both `XLA_FLAGS=--xla_gpu_deterministic_ops=true` and `NVIDIA_TF32_OVERRIDE=0`; `tf32off` and
`detops` set one each. The two 4,000-step echo runs are not listed.

**Findings.**
- **Residual criterion not reached (status `inconclusive`).** No XLB run met the 2e-9 criterion within its cap. XLB
  stores unshifted FP32 populations, and its converging runs stall at a round-off floor of 2.4e-9 to 6.8e-9 with the
  centreline minimum steady to within 7.1e-6; these runs are compared "at the float32 residual floor" (final residual ≤
  1e-8 at the step cap). Runs whose residual stays near 5e-6 are not steady and are not usable for comparison.
- **Echoes.** Inside the steppers the Warp backend received ω = 1.4450867052 and the JAX backend ω = 1.4450867176 (its
  float32 cast) at every echoed step, i.e. Re = 100.0000 and 100.0000031; both boundary-condition objects hold the lid
  velocity (0.05, 0). The case parameters are therefore identical.
- **XLB Warp backend:** repeatable (two runs bit-identical) and steady to the float32 floor.
- **XLB JAX backend with default settings is not steady and not repeatable on this GPU stack.** Its residual stays about
  1,000 times above the float32 floor, the centreline minimum keeps moving by 3.8e-3 to 5.8e-3 u_lid over the last
  50,000 steps, runs 1 and 2 end in the same state (identical centreline minimum and convergence tail) while run 0 ends
  elsewhere (u_min −0.22995 versus −0.22328), and the lid-row velocity is 1.00229 u_lid instead of 1.0000004. Against
  the Warp backend the default runs differ by up to 0.096 u_lid in the velocity field and by 3.7 % to 6.8 % in
  centreline u_min.
- **With deterministic XLA GPU ops and TF32 disabled together, the JAX backend agrees with the Warp backend.** Both
  deterministic runs are bit-identical, steady to the float32 floor, and differ from the Warp backend by at most 1.0e-4
  u_lid in velocity and 8.2e-7 in density, with a centreline u_min gap of 3.9e-5 relative and the same node. Neither
  setting alone is enough: TF32 disabled alone reproduces the centreline minimum and convergence tail of
  `jax_default_run0`, and deterministic ops alone give another non-steady state (u_min −0.22007).
- **The JAX code path itself is consistent.** With the GPU hidden, JAX and Warp agree on the 33² case (max 2.6e-5 u_lid,
  u_min gap 2.3e-5 relative), and the Warp backend on GPU and CPU agrees to 2.2e-5 u_lid. The JAX backend on the GPU
  with default settings differs from its own CPU result by 0.016 u_lid and is again not steady.
- **Correction of the 26 % figure (review 38).** The 26 % gap came from fields after 20,010 steps, far from steady
  state. At the float32 floor with deterministic settings the backends agree to about 1e-4 u_lid; with default settings
  the JAX backend never reaches a steady state, which rules out attributing the earlier gap to a slower transient alone.
  What inside XLA or cuBLAS causes it was not isolated; the evidence points to the GPU execution settings, not to XLB's
  JAX operators.
- **Throughput (smoke only).** Per-step Python dispatch dominates at these grid sizes (XLB Warp 338–368 MLUPS, XLB JAX
  23–36 MLUPS at 129²). Every run is flagged for foreign GPU utilization above 5 % in its idle samples (16 % to 27 %),
  and several also for SwPowerCap. The per-process CPU field describes the Windows driver process, not the solver inside
  WSL, so it is not used.
- **NVML and lock:** first invocation 690 samples, 58–65 °C, up to 47.9 W and 31 % utilization, SwPowerCap in 10
  samples, no cool-down, lock held 695 s; appended invocation 323 samples, 53–63 °C, up to 41.5 W, SwPowerCap in 4
  samples, lock held 325 s.
- **Transient history.** The 2026-09-14 fixed-step results stay in `transient_history_superseded`, labelled as not
  converged; they carry no check.

## 3. OpenFOAM ESI v2512 in Docker

**Re-run blocked (2026-09-16).** The current script (`run_openfoam_docker.py`, which now writes GPL-3.0-or-later labels
and script hashes into the sidecars) could not be re-run. `docker desktop start` did not bring up the engine within 8.5
min; the Docker Desktop backend log reports that starting services failed while initializing the inference manager,
because the socket file `…\AppData\Local\Docker\run\dockerInference` could not be removed, and it records an error
dialog offering "Quit" or "Reset to factory defaults". No reset and no change to Docker Desktop settings were made; the
processes started for the attempt were stopped. The attempt is recorded in `sections.openfoam_docker.rerun_attempts`
(engine not running). Fixing Docker Desktop is for the owner.

**Results of 2026-09-14** (unchanged; generated by an untracked script version whose hash was not recorded, as the
section's `source_manifest` states):
- **Image:** `opencfd/openfoam-default:2512`, index digest
  `sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319` (`latest` identical), amd64 manifest
  `sha256:1cf4efd92bfc8d5429bb924e7992e6fe481cdd7ee5974dd49ec36313cdb6cfc1`, 7 layers, 477,919,718 compressed bytes (tag
  list and manifests from registry-1.docker.io with an anonymous auth.docker.io token). Pulled in 58.5 s; `docker image
  ls` 2.22 GB.
- **Run:** container `adtfs-m1-openfoam-smoke-20260914t085843z` with `--network none`; `WM_PROJECT_VERSION=v2512`, build
  `_87ed40d2-20251219`; exit 0; `log.blockMesh` and `log.icoFoam` end with `End`; 400 cells, 100 time steps, `endTime`
  0.5 written; maximum Courant number 0.852134; blockMesh 0.2105 s and icoFoam 1.96081 s inside the container; `docker
  run` wall time 3.25 s; container removed and verified absent.
- **Licence evidence:** `/usr/share/doc/openfoam2512/copyright` and `/usr/share/doc/openfoam2512-tutorials/copyright`
  state `License: GPL-3+`. OpenFOAM runs only as an external process exchanging files (ADR-0009).

**Sidecars (review 34).** 157 sidecars written before 2026-09-16 were relabelled without touching the data files, each
after its SHA-256 was verified: generated files whose `source_url` named `script@813fc1b…` (the script was untracked and
absent from that commit) now read `generated:<script>@unrecorded-version` with the reason in `notes`, and the OpenFOAM
tutorial input files are labelled `GPL-3.0-or-later (OpenFOAM tutorial case file; Debian copyright files state GPL-3+)`.
Every file generated in this revision names its generator as `generated:<script>@sha256:<hex>` and records the git HEAD
and `git_dirty=true` in `notes`.

## 4. Licence evidence for the CFD environments (register §4, Q11, Q16, Q17)

Section `licence_inventory` of the report (`spikes/cfd_smoke/scripts/run_licence_inventory.py`). No package was
downloaded; the WSL venv and the Ubuntu packages were read from installed metadata only.

**WSL2 XLB venv** (`/path/to/adtfs-xlb/venv`, Python 3.14.4;
`ADTFS_DATA_ROOT/cfd/smoke/licences/wsl_xlb_venv_licences.json` with sidecar):
- 62 distributions: the 61 of `pip freeze` after the `warp-lang` pin plus pip itself; none missing, none without licence
  evidence.
- Classes from `License-Expression`, `License` and classifiers: 48 permissive, 1 weak copyleft (`certifi` 2026.7.22,
  MPL-2.0), 13 proprietary (all `nvidia-*-cu12` wheels: cublas, cuda-cccl, cuda-cupti, cuda-nvcc, cuda-nvrtc,
  cuda-runtime, cudnn, cufft, cusolver, cusparse, nccl, nvjitlink, nvshmem; `LicenseRef-NVIDIA-Proprietary` or "NVIDIA
  Proprietary Software"). Each ships its `License.txt`, recorded with SHA-256.
- GPL-family identifiers inside the shipped licence files (bundled components, register Q22): `numpy` and `scipy`
  (`GPL-3.0-or-later WITH GCC-exception-3.1`, `LGPL-2.1-or-later`), `matplotlib` (`GPL-2.0-or-later`). The wheels stay
  unmodified in an isolated venv and are never redistributed.
- `warp-lang` 1.12.1 declares Apache-2.0 and ships `LICENSE.md` only in this Linux wheel.

**Ubuntu 26.04 LTS in WSL2** (kernel 6.6.87.2-microsoft-standard-WSL2): 544 installed dpkg packages; 472 carry
machine-readable copyright files, none lacks a copyright file; 525 distinct `License:` short names, led by GPL-2+ (209
packages), Expat (137), LGPL-2.1+ (130), BSD-3-clause (103) and GPL-3+ (95). `base-files` states GPL-2+. The distro is
used as an unmodified runtime for XLB and JAX.

**WSL 2.6.1.0** (WSLg 1.0.66, MSRDC 1.2.6353): the installation directory `C:\Program Files\WSL` holds no licence-like
file. The `LICENSE` of `github.com/microsoft/WSL` at tag 2.6.1 (raw.githubusercontent.com, allowlisted; sidecar next to
the file) is the MIT License. It covers the open-source WSL code; components of the installed package that are not built
from that repository may carry other terms, which were not verified.

**Docker Desktop 4.48.0.207573** (engine 28.5.1 recorded on 2026-09-14): the agreement shipped with the installation
(`C:\Program Files\Docker\Docker\frontend\resources\LICENSE.rtf`, SHA-256 `8a9b643b…829202`) is the Docker Subscription
Service Agreement, last updated July 2, 2025. Section 4.2 limits use of Docker Desktop without a paid subscription to a
non-commercial open source project and/or a commercial undertaking with "fewer than 250 employees and less than US
$10,000,000" in annual revenue, and excludes government entities. An earlier clause (nearest numbered heading 4.1)
limits Personal Offerings to an individual developing open source or free applications and to members of an educational
organization doing academic or research work in not-for-profit projects. The agreement text is not copied. Whether
AD-TFS research on this workstation falls inside these limits is an owner decision (orchestrator decision D5 asks for
the terms "as documented for personal research use on this workstation").

## Deviations

1. **gist.github.com access (2026-09-14, allowlist deviation, review 33).** During the first lane run the cfd lane
   opened the Ghia gist page (`https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219`, the KB `cfd-11`
   resource) once to inspect the table format, before it found the register entry "gist file not copied". The host is
   not on the `docs/data_sources.md` allowlist (`docs/license_register.md` §1.5, Q11). The scratch copy was deleted in
   the same session; no file from it exists under the repository or `ADTFS_DATA_ROOT`, and no value from it is used
   (`ghia.py` holds only the `cfd-11` values). The exact UTC time was not recorded. The record is in the report
   (top-level `deviations` and `sections.licence_inventory.deviations`); logging it under Q11 is for the data steward.
2. **Ghia comparison:** limited to the single `cfd-11` value at its tabulated position. Whole-profile differences
   between grids and the horizontal-centreline extremes add convergence evidence without further reference data.
3. **Stopped first Warp invocation (2026-09-16).** It ran without idle pauses between runs; SwPowerCap persisted for 60
   s in its n = 513 `lid` run and triggered a cool-down. With the then-default limit of three cool-downs the plan could
   not have finished, so it was stopped during that cool-down and restarted with 3 s idle pauses between runs (the
   roadmap's "duty-cycle on NVML persistent slowdown reasons") and a limit of twelve cool-downs. It wrote no report
   section; its output files were overwritten by the complete invocation, and its lock file, which named a dead process,
   was replaced under the stale-lock rule.
4. **Stopped first XLB invocation (2026-09-16).** Its XLB Warp run reached its step cap without meeting the 2e-9
   criterion because of the float32 residual floor (§2), so the JAX runs of that plan would have hit their wall caps. It
   was stopped during its first JAX run and restarted with step caps, short echo-only runs and the "float32 residual
   floor" comparison basis. It wrote no report section; the files of its Warp run were overwritten by the restarted run
   with the same key.
5. **XLB driver fix after the second invocation.** The run records of that invocation stored the echo block under the
   same key as the echo-run flag, so the first write classified every run as an echo run and reported `partial`. The
   driver was fixed (`echo_run`), three JAX variant runs were appended, and all comparisons, checks and the status were
   recomputed from the recorded runs; the source manifests of both GPU invocations are kept under `invocations`.
6. **OpenFOAM not re-run.** Docker Desktop did not start (§3), so the OpenFOAM section keeps its 2026-09-14 numbers; its
   generating-script version is unrecorded and stated as such in its `source_manifest`.
7. **Throughput conditions:** the GPU drives the display, other processes held GPU contexts and other work loaded the
   CPU, so no exclusive benchmark window existed. Every timed window carries contamination flags instead.
8. **Wall time:** thermal-policy cool-downs made the Warp invocation hold the lock for 2,017 s for 726 s of GPU work.

## Open items and hand-offs

- **Docs lane (ADR-0014, orchestrator decision D11):** replace "validated smoke solver" with "smoke-tested solver";
  replace the 26 % JAX-versus-Warp figure, which came from transient 20,010-step fields, with the result of §2; and
  record that the in-house kernel's corner treatment was changed and that a grid-converged solution sits about 1.4 %
  from the `cfd-11` point (margin about 0.5 percentage points to the ±2 % G5 check).
- **Data steward (licence register):** log the gist.github.com access under Q11 (Deviation 1); use section 4 of this
  audit to close or carry forward the register's rows "WSL2 with Ubuntu" and "Docker Desktop", Q16 for the WSL XLB venv
  and Q17 (the Docker Desktop terms need an owner decision on whether this use falls inside §4.2 of the agreement).
- **XLB-JAX (ADR-0014 decision 3):** with default settings the JAX backend is not usable on this GPU stack; if it is
  ever reconsidered, run it only with deterministic XLA GPU ops and TF32 disabled and repeat the differential test.
- **Owner:** Docker Desktop 4.48.0 does not start on this workstation (§3); the OpenFOAM smoke test should be re-run
  with the current script once it does.
- **M5 (G5 ladder):** re-examine the top-corner treatment with float64 grid studies, compare more than one Ghia point
  when a licence-clean table is available, and measure a D3Q19 kernel's throughput in an exclusive window before sizing
  campaigns (roadmap: re-plan if throughput diverges by more than 30 % from the plan).
- **XLB pin:** XLB 0.3.1 still needs `warp-lang<=1.12.1`.

## Reproduction

Commands are in `spikes/cfd_smoke/README.md`: `run_warp_cavity.py`, `analyze_corner_fields.py`, `run_xlb_wsl.py`,
`run_openfoam_docker.py` (blocked until Docker Desktop starts) and `run_licence_inventory.py`. Tests: `uv run pytest
spikes/cfd_smoke/tests -m "not gpu and not slow"` (the Warp kernels also run on the Warp CPU device; GPU tests are
marked `gpu` and hold the GPU lock); lint: `uv run ruff check spikes/cfd_smoke` and `uv run ruff format --check
spikes/cfd_smoke`.
