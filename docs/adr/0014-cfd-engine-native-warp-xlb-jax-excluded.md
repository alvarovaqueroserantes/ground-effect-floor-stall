# ADR-0014: Native Warp LBM kernels are the primary CFD engine; XLB-JAX is excluded until repeatable

- **Status:** Accepted (M1); amends ADR-0009 decision 3; amended 2026-09-16 (Amendment 1: smoke-tested, not validated;
  corner treatment; steady XLB comparison; orchestrator decision D11)
- **Date:** 2026-09-14 (amended 2026-09-16)
- **Owner:** Orchestrator; GPU campaign runner
- **Related:** ADR-0007, ADR-0009, ADR-0016; gates G1 (smoke tests), G5; `validation/reports/spike_cfd_toolchain.json`;
  `docs/audits/cfd_toolchain_smoke.md`; review findings 8 and 38

Statements marked *[superseded by Amendment 1]* are kept for history and no longer apply.

## Context

- M1 smoke results on this laptop:
  - *[superseded by Amendment 1: the two grids converge at first order and the 129² agreement is a cancellation of
    errors; the throughput range came from repeats that were never checked for contamination]* Native Warp D2Q9 BGK
    cavity, Re = 100, float32: u_min −0.21102 at 129² (−0.056 % vs Ghia) and −0.21247 at 257² (−0.747 %); float64
    closed-box mass drift ~1e-19; ~1,700–3,000 MLUPS with CUDA-graph replay.
  - XLB 0.3.1 in WSL2 imports only with `warp-lang<=1.12.1`. *[superseded by Amendment 1: measured on transient fields]*
    Its JAX backend (JAX 0.11.1, CUDA 12) produced **non-repeatable** results across identical runs and disagreed with its
    own Warp backend by up to 26 %.
  - OpenFOAM ESI v2512 (`opencfd/openfoam-default:2512`) ran the cavity tutorial in Docker without network access.
- The GPU was shared with external processes during the smoke tests (VRAM in use varied between ~0.8 and ~7.5 GiB).

## Decision

1. The **primary LBM engine is an in-house NVIDIA Warp kernel set on native Windows** (D2Q9 and D3Q19/D3Q27), grown from the
   *[superseded by Amendment 1: "smoke-tested"]* validated smoke solver, with the G5 validation ladder as its acceptance.
2. **XLB with its Warp backend** (WSL2, `warp-lang==1.12.1` pinned in that venv) is an optional cross-check only.
3. **XLB-JAX is excluded** until a repeatability test (bit-identical or within 1e-6 relative over 3 identical runs) and a
   differential test against the native Warp solver pass.
4. OpenFOAM ESI in Docker remains the independent attached-flow cross-check (file exchange only, `--network none`).
5. Before any GPU campaign the runner records free VRAM and GPU processes (NVML) and refuses to start below the job's
   memory budget instead of failing mid-run.

## Consequences

- No dependency on JAX or on WSL2 for the critical GPU numerics; fewer moving parts on the critical CFD lane.
- The team owns more LBM code; the G5 ladder and differential tests carry the verification burden.

## Alternatives considered

- XLB-JAX as primary: rejected for non-repeatability.
- FluidX3D: excluded by licence (ADR-0009).

## Evidence

- `validation/reports/spike_cfd_toolchain.json`.

## Revisit trigger

- An XLB release that imports with current Warp and passes the repeatability and differential tests.

## Amendment 1 (2026-09-16): smoke-tested solver, corner treatment and steady-state comparisons

### Context

- The 2026-09-14 kernel gave diagonal links that leave through the top corners the moving-lid term. With that treatment
  the kernel converges at first order, and the close Ghia match at 129² came from two errors cancelling (review finding 8).
  "Validated smoke solver" overstated the evidence.
- The 26 % JAX-versus-Warp gap compared fields at 20,010 steps, far from steady state (review finding 38).
- Docker Desktop 4.48.0 did not start its engine on 2026-09-16, so OpenFOAM could not be re-run with the current script.

### Decision

1. **Wording.** The native Warp D2Q9 kernel is a *smoke-tested* solver. It is not called validated before the G5 ladder
   passes (orchestrator decision D11). Decision 1 reads "grown from the smoke-tested solver".
2. **Corner treatment.** The corner-point link is stationary (`stationary_link`, the `CavityCase` default). The lid and
   stationary-node treatments stay as diagnostics.
3. **Ghia comparison.** Values are compared at the tabulated position y = 0.4531 (KB `cfd-11`) on at least 3 grids, and
   extrapolated only with the observed order, never with an assumed p = 2. Spline extrema are diagnostics.
4. **Throughput** is quoted as a campaign-sizing figure only from repeats without contamination flags.
5. **XLB comparisons** use steady fields (the residual criterion or a documented float32 residual floor) with omega, Re and
   lid velocity echoed from inside the stepper. Decision 3 stands. If XLB-JAX is reconsidered, it runs only with
   deterministic XLA GPU ops and TF32 disabled together, and decision 3's tests are repeated.
6. **OpenFOAM.** The 2026-09-14 smoke result stands with an unrecorded script version until Docker Desktop starts and the
   current script is re-run (owner action).

### Consequences

- Every grid-converged u(0.4531) is 1.43 % to 1.48 % more negative than the `cfd-11` value, which leaves about 0.5
  percentage points to the ±2 % G5 check. G5 is unchanged. Its Couette-order test cannot detect a corner-only error, so the M5 ladder repeats
  the float64 corner study before any campaign.
- No clean throughput figure exists; M5 measures a D3Q19 kernel in an exclusive window before sizing campaigns.
- The G1 "XLB-WSL2 smoke test" ran and is inconclusive: float32 runs stop at a residual floor above the 2e-9 criterion.

### Alternatives considered

- Keep the lid term on the corner links and extrapolate with p = 2: rejected; the observed order is about 1, so p = 2
  misstates the grid-converged value.
- Attribute the JAX gap to kernel nondeterminism without steady fields: rejected; the default JAX runs never became steady.

### Evidence / KB ids

`validation/reports/spike_cfd_toolchain.json` (generated 2026-09-16T17:35:42Z, `git_dirty` true). Section status:
`warp_d2q9_cavity` partial, `xlb_wsl2` inconclusive, `openfoam_docker` passed (2026-09-14 run), `licence_inventory` passed.

- Grid study, float64, u_lid 0.05, Re 100, 21 of 21 runs converged. Lid treatment (acoustic scaling), u(0.4531) for
  n = 65/129/257/513: −0.208063, −0.210939, −0.212411, −0.213160; observed order 0.98 on both triplets.
  `stationary_link`: −0.213999, −0.213950, −0.213928, −0.213922; observed order 1.75 on 129/257/513; extrapolated
  −0.21392, i.e. −1.432 % against −0.21090, margin 0.57 percentage points. Extrapolated values over the three treatments
  and both scalings: −0.213919 to −0.214025.
- Mass: float64 closed box (n = 129), largest relative drift change over one step 3.202e-19 across 2,000 single steps.
- Throughput: CUDA-graph replay medians 1,764 MLUPS (n = 129) to 3,013 MLUPS (n = 2049); 0 clean repeats in all
  7 cases (SwPowerCap, foreign GPU utilization > 5 %).
- XLB 0.3.1 (WSL2, `warp-lang` 1.12.1): no run met the 2e-9 criterion. XLB-Warp: final residual 3.447e-9 at 200,000 steps,
  two runs bit-identical. XLB-JAX default: 0 of 3 runs usable (final residual 5.3e-6 to 5.5e-6), max |Δu|/u_lid against
  XLB-Warp 0.0958 to 0.0964. XLB-JAX with deterministic ops and TF32 off: two runs bit-identical, max |Δu|/u_lid against
  XLB-Warp 1.02e-4, centreline u_min gap 3.87e-5; either setting alone: not usable. Warp CPU device at 33²: JAX and Warp
  agree to 2.63e-5 u_lid. Echoed omega 1.4450867 (Re 100.0000031 in JAX float32) and lid (0.05, 0) in both steppers.
- OpenFOAM: `sections.openfoam_docker.rerun_attempts` (2026-09-16, engine not running; no reset or settings change made).
- KB `cfd-11` (Ghia et al. 1982, Re = 100 centreline value; unchecked).

### Revisit trigger

- The M5 G5 ladder result; a corner treatment that changes the grid-converged value.
- Docker Desktop repaired (OpenFOAM re-run); an XLB release that reaches the residual criterion in float32 or float64.
