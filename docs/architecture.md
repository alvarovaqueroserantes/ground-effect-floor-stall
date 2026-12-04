# AD-TFS PRISM-ROM: probabilistic ride-height inference and stall mechanics on an energy-consistent reduced-order twin (revision 2)



## Lead-engineer overrides applied at plan approval (2026-09-14)

The design panel output below is reproduced verbatim except for e-mail redaction. Where it conflicts with the
approved plan, the following decisions take precedence:

1. **Commit identity** is the repo-local personal-profile identity
   `Alvaro Vaquero Serantes <227114990+alvarovaqueroserantes@users.noreply.github.com>`; never change the global Git
   identity. Select the GitHub CLI profile matching the remote with `ghuse` before remote operations.
2. **`Dimensionless`** (an empty file accidentally created by a planning subagent) was **deleted**, not excluded.
3. **`instructions.md` and `sources.md` are committed unchanged** as the user's problem inputs. The English bibliography lives in
   `docs/references.md`; no translated copy replaces the original, and the inputs are exempt from the English-only lint.
4. **Third-party `.pkl` files are never deserialized, not even inside a sandbox** (deserialization executes untrusted code). If the
   AssettoCorsaGym `.ld` files lack the required channels, a synthetic-fallback ADR is written instead.
5. The original no-push controls were superseded by ADR-0019. ADR-0020 records the owner's standing authorization to
   publish scoped task checkpoints after validation and an account check.
6. **CUDA/AMP (instructions.md requirement)**: learned components train and batch-infer on CUDA with
   `torch.amp.autocast('cuda', dtype=torch.bfloat16)`; physics stays float32/float64; the streaming kernel device (numba CPU vs CUDA
   graphs / ORT-CUDA) is decided by measurement (ADR-0010).
7. **"Heave spring"** in the setup optimizer maps to spring/torsion-bar rate plus packer/bump-rubber gap (no independent third
   element on the Dallara F2 2024 per the verified regulations and official car page).
8. **Concurrency**: up to ~12 simultaneous agents, of which at most 6 run heavy local builds/tests, plus one GPU job; benchmark
   windows are exclusive.

## Status notes at M1 close-out (2026-09-16)

These notes record where the verbatim design-panel text below is superseded by accepted ADRs. The text itself is kept
unchanged; where it conflicts with a note, the note and its ADR take precedence.

- **AssettoCorsaGym** (executive summary, §5 item 9, Risks, Honest limitations): the ACTI `.ld` export does contain
  `Ride Height` channels. They are datum-free simulator data that closely follow a geometric map of suspension travel and
  tyre loaded radius, and their skill is correlated with suspension-travel skill. No separate damper-potentiometer channel
  exists; damper position is suspension travel. No `.pkl` file is downloaded or deserialized, and no sandbox exists
  (override 4; ADR-0009; ADR-0013 Amendment 1; ADR-0016).
- **CFD engine** (§5 item 9): native Warp kernels are primary, XLB-Warp is an optional cross-check and XLB-JAX is excluded.
  The Warp D2Q9 kernel is smoke-tested, not validated, until G5 (ADR-0014 Amendment 1).
- **CUDA/AMP streaming device** (§5 item 10): no accepted GPU streaming measurement exists yet; the device is chosen at
  M10 (ADR-0010 Amendment 1).
- **Coordinates** (§5 item 12): the X_F/X_R origins are provisional, with estimated positions and ±50 mm priors (ADR-0015),
  expressed in contracts 1.1.0 (ADR-0017).
- **Stall thresholds** (§5 items 5–6, Q2): each threshold has an explicit datum and station and leaves the floor attached
  at the reference attitude by construction. Model-class recovery at T1 needs joint gap estimation and filtering
  likelihoods for every class (ADR-0018).
- **FastF1 completeness** (G1): measured against the shared feed-timestamp grid (ADR-0012 Amendment 1).
- **Evidence registry** (§3 Flow, Repository layout, Novelty): `configs/provenance/circularity.yaml` is also the evidence
  registry, and no separate `evidence_registry.yaml` exists (ADR-0016).


## Executive summary

PRISM-ROM is a single Bayesian state-space model. It reconstructs virtual ride heights and a stochastic hybrid floor-attachment state from kinematic data, and every output is a posterior with an evidence grade: A = lasers, B = logger channels, C = public ~3.7 Hz kinematics, D = F2/F3 prior-predictive.

**Model**
- Multi-lap track twin.
- Asynchronous kinematic smoother. Its input errors are carried as Ornstein–Uhlenbeck bias states.
- Port-Hamiltonian vehicle (RM4 pitch-plane or RM7 full car). It is integrated with a second-order Gonzalez discrete gradient, with implicit quasi-steady aero coupling and an explicit port for time-varying energy.
- Lumped Venturi floor per side, a closure rather than a conservation law. It carries station mass flux, squeeze and edge sources, and a torsion-analogy squeeze added mass. An isentropic quasi-1D variant is switchable.
- Mode-conditioned hybrid floor state for three regions (left, right, front). Each has a convective lag, a bounded in-band intrinsic hazard, a Rice hazard for residual roughness only, and explicit kerb, bump and packer inputs.

**What changed in this revision**
- **Streaming filter.** Numba, shared-covariance IMM. It keeps mode-conditioned mean offsets so in-band branch evidence accumulates across ticks. Offline IMM covers all 8 joint L×R×F modes.
- **Porpoising.** Split into two classes: smooth negative aero damping, and hysteresis-pumped relay limit cycles detected by per-cycle energy balance.
- **Counterfactuals.** Defined as interventions on exogenous inputs or named mechanism replacements, with shared exponential switching clocks. Hysteresis cost is split into memory, lag and intrinsic parts.
- **F2/F3 regulations.** Team data arrives after the session as Marelli-logger exports with no GPS and no telemetry (F2 TR Art. 8.4.1/8.4.2/8.4.6/8.4.7/8.4.13/8.6.2 verified; F3 page "no telemetry"). Hence a format-agnostic channel-map importer and GPS-free localization. The team path is post-session replay, and the sub-millisecond budget is a per-tick throughput and determinism guarantee, not live inference.
- **AssettoCorsaGym.** Scoped as independent suspension-travel, damper and CG-height truth (no ride-height channel exists).
- **CUDA/AMP.** The mandated `torch.cuda.amp` usage is honoured through `torch.amp` bf16 for learned components. The deviation (CPU streaming, float64 physics) is a documented, measured ADR awaiting user approval.
- **Git.** ADR-0020 authorizes automatic publication of scoped task checkpoints after validation; blocked work is labelled
  WIP. Account checks remain mandatory and no gate ever runs `git push`.

**Honest scope**
- F2/F3 stall outputs remain grade D until team logs exist.
- Public data cannot identify the in-band branch (grade C is prior-driven).
- The 16/22 mm and 30% values are scenario configs with an explicit datum.
- CFD is background and canonical-body only.

**Validation** uses a red-team-owned structurally different truth simulator with hashed configs, out-of-candidate-set truth classes, a null world, independent simulator physics, a CI-enforced circularity registry, and pre-registered hashed gates.

## Architecture

## 1. Stance
- **Outputs are posteriors, not flags.** Each carries a mean, a credible band, an evidence grade A–D and a per-band information ratio ι_b. Online, ι_b comes from offline-computed lookup tables indexed by tier and speed.
- **One model, swappable observation operators**, defined per tier:

| Tier | Source | Rate / content |
|---|---|---|
| T0 | Public F1 | ~3.7 Hz |
| T1 | Team logger or simulator | Damper pots, pushrod strain gauges, brake pressure (mandatory in F2 per Art. 11.2.1), IMU where approved |
| T2 | Lasers or synthetic | Laser installs may be constrained by F2 Art. 8.4.11 |

- **Moving to team data** changes importer profiles, sensor-installation metadata and localization operators, and requires recalibrating observation-operator parameters. The model architecture and priors stay the same.
- **Vehicle packs:** F2-2024 and F3-2025 are primary. F1-2022 and F1-2023+ are a validation bench only. An optional GP2/F2-2018 reference pack exists only for literature-trend diagnostics.
- **Two speeds:**
  - CPU streaming kernel: post-session replay at team-log rates.
  - Offline GPU/CPU: smoothing, calibration, attribution, decisions.
  - CFD runs in the background and never gates.

## 2. Layers
| Layer | Responsibility | Contract |
|---|---|---|
| L0 ingest | FastF1 native car/pos streams (isolated pandas<3 venv) to Parquet with int64 UTC ns and a measured mask. OpenF1 cross-check. **Format-agnostic team importer:** YAML channel map (name, unit, sign, rate, filter, sensor install: location, motion ratio, calibration) with profiles `marelli_wintax_export` (verified against a team sample when supplied), `motec_csv`, `acgym_ld`. Completeness ledger | `StreamFrame`, `ChannelMap`, `ProvenanceRecord` |
| L1 track twin | Multi-lap registration; periodic splines x,y,z(s); κ_h, κ_v, grade; kerb/bump/ISO 8608 layers per surface epoch | `TrackTwin.lookup(s)` returns value ± σ |
| L1b localization | **T0:** projection of position onto the twin. **Team logs without GPS:** wheel-speed odometry, lap beacon/transponder resets, and map-matching of a_y/v² curvature and elevation signature (HMM over s) | `LocalizationPosterior` σ_s |
| L2 kinematics | Asynchronous jerk-state KF + RTS/FFBS; hierarchical lap model; physical hard bounds, promotional envelopes as soft priors | `KinematicPosterior` |
| L3 physics | RM4/RM7 port-Hamiltonian vehicle; tyre, packers/bump rubbers, dampers, plank contact and wear per designated hole; Venturi floor per side; front wing and body maps; hybrid floor state; QSS lap simulation for F2/F3 | `VehicleParams`, `ModelSpec` |
| L4 estimation | Streaming shared-covariance IMM with mode offsets plus a CUSUM/GLR monitor; offline IMM-RTS (M=8) and event-window RBPF-FFBSi; DE-MCz with bridge-sampling evidence; tiered SBC; Sobol/Fisher identifiability; ι_b tables | `StreamState`, `PosteriorStore` |
| L5 events | Onset/offset posteriors; taxonomy incl. P1 smooth and P2 relay porpoising; Shapley over exogenous/mechanism interventions; probability of necessity (PN); decomposed hysteresis cost; fix cards | `EventRecord`, `AttributionRecord` |
| L6 decisions | Legal F2/F3 setup space (springs/torsion bars, packers/bump rubbers, damper clicks/valves, ARB, wing configuration, tyre pressure at or above minimum, camber within limits); CVaR stall risk; per-hole wear constraint; P(Pareto); memoryless baseline; EVSI (stretch); kerb advice gated by grade | `ParetoReport` |
| L7 runtime/products | numba kernel, replay/pacing, benchmark (incl. CUDA comparator); dashboard, Typst report, Manim video | `StreamOutput` |
| S1 truth simulator (red team) | Structurally different generator; T0/T1/T2 and GPS-free degraders; hashed world configs | `SynthWorld` |
| S2 CFD (background) | Validation ladder; 2D rate-effect lane (dimension-tagged); 3D canonical-body probe with budget and stop rule; attached-flow URANS | dimensionless summaries |

## 3. Flow
```
L0 → L1/L1b → L2 ─┐
packs/priors ─────┼→ L3 ⇄ L4 → L5 → L6 → L7
S1 truth-sim ─────┤  (gates L1b..L6; owned by red team)
S2 CFD ───────────┘→ canonical-body evidence registry (dimension-tagged) → L4 model selection
```

## 4. Execution modes
| Mode | Purpose |
|---|---|
| S-replay | Kernel at 200–1000 Hz on team logs after download. F2/F3 have no telemetry: Art. 8.4.1, 8.6.2 and the F3 page |
| S-public | T0 replay faster than real time |
| S-live | Only where regulations allow (simulators, test benches, other series); not claimed for F2/F3 |
| O1–O5 | Smoothing/events, GPU ensembles, attribution, calibration/SBC, optimizer |
| B1 | CFD campaign |

## 5. ADRs
1. **Streaming filter: shared-covariance IMM.**
   - One mechanical covariance P, plus mode-conditioned mean offsets δx_r for each region r in {L, R, F} (region-factorized). Mode likelihoods therefore integrate load evidence over time.
   - A windowed CUSUM/GLR on the load residual acts as a monitor and fallback.
   - Kerb zones use branch-and-merge.
   - Full IMM with M=8 joint modes runs offline only, because a measured dense n=21, M=4 IMM core took p99 473 µs.
2. **Integrator.** Gonzalez (mean-value midpoint) discrete gradient with a scaled metric: second order, symmetric, and an exact energy identity for any H. Itoh–Abe is the fallback for nonsmooth stress tests. The same integrator is used online and offline.
3. **Aero coupling.**
   - Quasi-steady Venturi and wing forces are evaluated at the midpoint inside the Newton loop, making heave/pitch/roll coupling implicit.
   - Floor mode probabilities and X are updated explicitly once per tick (first-order operator split).
   - The front/rear pitching moment comes only from station integration. Aero balance (AB) is a calibration prior.
4. **Downforce within each mode path.** F = F_S + X·⟨F_A−F_S⟩₊, which is monotone in X. Severity, limit cycles and porpoising are computed on sampled mode paths, never mean-field.
5. **Hazards.** A bounded band-uniform intrinsic A→S hazard. A Rice hazard for residual stationary roughness only. Kerbs, bumps and packers enter as explicit inputs.
6. **Stall coordinate by model selection.** Candidates are area ratio (ζ = AR) or ζ = −ĥ (sign stated). Rake enters as a soft-prior shift with posterior sign probability reported. The held-out angle test can reject a coordinate but cannot confirm that a loop exists.
7. **CFD role.** Never on the critical path.
   - 2D evidence is tagged dimension-conditioned and never updates loop width or pack rate constants without a 3D or analytic correction.
   - The 3D probe updates only a canonical-body Δ. Transfer to F2/F3 is none by default; any transfer needs an ADR.
8. **Inverse-crime risk reduction.** Truth simulator owned by the red team; hashed truth configs; out-of-set truth classes; circularity registry; null world. Residual shared assumptions (track and excitation priors) are declared.
9. **Environments.**
   - FastF1 in an isolated venv. XLB 0.3.1 in WSL2, with a native Warp D2Q9 fallback. OpenFOAM ESI in Docker, exchanging files only.
   - Pickled AssettoCorsaGym files are converted only inside a network-less, read-only Docker sandbox.
   - FluidX3D and Taichi are excluded.
10. **CUDA/AMP deviation (needs user approval).**
    - GPU paths use explicit CUDA with `torch.amp.autocast('cuda', dtype=torch.bfloat16)` for all learned components (baselines, physics guards, learned residuals).
    - Physics dynamics stay float32/float64, and streaming runs on CPU numba.
    - G10 benchmarks CUDA streaming comparators (CUDA graphs via torch.compile reduce-overhead; ORT CUDA EP with IOBinding) so the choice is backed by measurement.
11. **Git.** Commit and push coherent scoped checkpoints under ADR-0020; label incomplete checkpoints WIP and preserve
    published history. Add a milestone-closeout commit after its gate passes. Check the account before every remote
    operation; no gate invokes `git push`.
12. **Coordinates.** FIA regulation frame: X rearward, Y to the car's right, Z up (F2 TR Art. 2.13.1). Internal ISO 8855 frame: x forward, y left, z up. The conversion is x = x₀ − X, y = −Y, z = Z. Every pack coordinate stores its datum (X_A, X_F, X_R).

## Answers to the mandate (Q1–Q4 and latency)

## Q1. Sensorless ride heights from macro telemetry
This is Bayesian state estimation with an explicit information budget.
- **Track twin.** Arc-length-keyed curvature, elevation and kerb/bump/roughness priors. Unobservable excitation always comes from priors.
- **Kinematics.** An asynchronous Kalman/RTS filter runs on native ~3.7 Hz car and position streams (not the claimed 100–200 Hz, and with no accelerations). It adds Ornstein–Uhlenbeck (OU) input-bias states.
- **F2/F3 kinematics.** Taken from a QSS lap simulation calibrated to archived official timing scalars, if the M1 audit confirms access.
- **Vehicle and outputs.** A port-Hamiltonian RM4/RM7 model with implicit aero coupling gives FRH, RRH, per-side gaps and per-hole plank clearance as posteriors. Content above ~1.85 Hz is tagged model-generated via ι_b, and error-vs-rate curves are published.
- **Team logs.** F2/F3 logs are Marelli-logger data downloaded after the session, with no GPS (Art. 8.4.2) and no telemetry. They enter through a channel-map importer and GPS-free localization, and raise the grade to B/A.
  - Likely measured channels: damper pots, pushrod strain gauges (Art. 8.4.11), brake pressure (Art. 11.2.1).
  - Laser installs may be constrained by Art. 8.4.11.

## Q2. Memory of separation and reattachment
- **Hybrid floor state.** Each of three regions (L, R, F) has attached/stalled modes with:
  - separate stall and reattach thresholds, shifted by rake (soft sign prior), roll and Re;
  - a bounded in-band intrinsic collapse hazard (prior bounded by quiet-tunnel branch survival, times an environmental multiplier);
  - a Rice hazard for residual roughness only;
  - explicit kerb, bump and packer inputs;
  - mode-conditioned convective lags.
- **Nesting.** It contains the relay (static loop) and GK (rate-only) models as limits.
- **Whether a static loop exists** is a model-selection question (Δ=0 vs Δ>0 via bridge-sampled evidence). Only data able to support it can answer:
  - T2/T1 team logs, or canonical-body CFD and literature for the canonical body.
  - Public data cannot answer it for F2/F3, where the posterior equals the prior.
  - The held-out diffuser-angle test is a weak falsification check on the stall coordinate, not proof that a loop exists.
- **Terminology and scenarios.** "Choke" is modelled as vortex breakdown plus viscous blockage. Compressibility is a separate isentropic quasi-1D option. The 16/22 mm and 30% values live only in scenario configs with an explicit datum.

## Q3. Conservation and physical bounds
Guarantees come by construction for the reduced model, not for Navier–Stokes.
- **Exact:**
  - X ∈ [0,1]; mode probabilities on the simplex; positive-definite covariance.
  - Downforce non-decreasing in attachment (stall cannot raise downforce).
  - Front/rear partition from station integration.
  - Flux telescoping inside the lumped floor network (ρuA in the compressible variant).
  - One-sided tyre and plank forces; dissipative dampers.
  - Discrete energy identity with an explicit port and logged Newton error.
- **Closures, clearly labelled:** base-pressure balance, losses, edge and squeeze injection, added mass.
- **Online Navier–Stokes conservation is not claimed.** It exists only in offline CFD, with measured residuals.

## Q4. Isolating, locating and explaining stall events
- **Events.** From smoothed mode-path posteriors: onset-time and s-interval with localization σ. About ±10–25 m at T0; ±20–50 ms plus odometry/map-matching σ_s at T1.
- **Taxonomy:** kerb, bump, vertical compression, braking dive, roll, aero squat, grounding, P1 smooth porpoising (negative aero damping), P2 hysteresis-pumped porpoising (relay limit cycle), unexplained.
- **Why:**
  1. Shapley values over interventions on exogenous inputs or named mechanism replacements, at two baselines, with probability of necessity. Switching clocks are shared across interventions. Efficiency is exact; values carry MC error.
  2. Hysteresis cost decomposed into memory, lag and intrinsic-collapse parts.
  3. Fix cards (minimal legal setup change found by counterfactual bisection).
- **Online vs offline.** Online gives only a provisional margin decomposition; final causes come from offline smoothing. Attributions driven by prior-generated inputs are flagged with Sobol sensitivity. Kerb advice is withheld below grade B.
- **In-band branch identification** relies on accumulated load evidence at T1/T2 and is gated. At T0 it is prior-driven and labelled so.

## Sub-millisecond latency
- **Definition.** Compute time per model tick (ingest, predict, update, emit) and arrival-to-emit lateness under busy-wait pacing.
- **Kernel.** numba float64, allocation-free shared-covariance IMM (RM7, n=14, three region offsets). Pinned to a verified Zen 5 core.
- **Gates.**
  - p99 ≤ 250 µs, p99.9 ≤ 600 µs over ≥1e6 ticks (including kerb branching and contact).
  - Paced 10 min at 1 kHz with lateness misses >1 ms ≤ 1e-5.
  - Zero steady-state allocations.
- **What it means.** For F2/F3 this is a throughput and determinism guarantee for post-session replay (e.g. a full race log at ≥500× real time), not live pit-wall inference, which the regulations prohibit.
- **Offline by design:** smoothing, attribution, SBC, optimization.
- **CUDA comparators** are measured so the CPU choice rests on evidence.

## Real-time inference

## Tick definition and scope
One model tick consists of four steps:
1. Ingest the measurements timestamped inside the tick.
2. Predict.
3. Update.
4. Emit RH ± σ, per-region P(S), E[loss], ι_b (from lookup table), NIS, event state and provisional margin decomposition.

**Two metrics are reported separately:**
- **Compute time:** kernel entry to exit.
- **Arrival-to-emit lateness:** under busy-wait pacing, where the replay feeder releases each tick's samples at its scheduled `perf_counter_ns` deadline.

**Use cases:**
- **F2/F3:** post-session replay of downloaded logger data. The F2 cockpit flash recorder is removable after sessions (Art. 8.4.13). Live transmission is prohibited (Art. 8.4.1, 8.6.2), and the F3 page states "no telemetry". The latency budget therefore guarantees deterministic throughput, not live inference.
- **T0 public data:** replayed faster than real time.
- **Live use:** only for simulators or test benches.

## CPU kernel
- **Compilation:** numba `@njit(cache=True, nogil=True, fastmath=False)`, float64, `NUMBA_NUM_THREADS=1`; the chunk loop runs inside numba.
- **State:** a flat preallocated vector of ~140 doubles.
  - Kinematics with OU input biases: 7 + 28 covariance terms.
  - Mechanics: 14 states plus packed P.
  - Three regions, each with a 14-state offset δx_r, μ_r, X per mode and a CUSUM statistic.
  - Road filters, per-hole wear accumulators, event state.
- **Parameters:** ~300. Track lookup tables on a 0.5–1 m s-grid.

**Per-tick steps:**
1. Exact kinematic predict.
2. ζ moments and Gauss–Hermite transitions (5 points × 3 regions).
3. Offset propagation and mixing (3 × 14 matrix-vector products).
4. Gonzalez discrete-gradient Newton step with midpoint Venturi, wing and contact forces and analytic Jacobian. Allocation-free LU, ≤8 iterations, bisection depth ≤3.
5. Covariance propagation; Cholesky check with jitter on failure. No eigendecomposition, since `np.linalg` allocates.
6. Sequential scalar Joseph updates with per-mode innovation differences H_i·δx_r.
7. Log-likelihood-ratio and CUSUM accumulation.
8. Outputs.

Kerb zones run two mechanical copies, merged at zone exit, and up to two substeps if G3 requires it.

**Budget:**
- Estimate p50 40–80 µs, p99 ≤180 µs, kerb zones ×2.
- Building-block probes taken during planning were unpinned and are not evidence: 14×14 LU p50 2 µs; hysteresis + Venturi p50 0.4 µs.
- A dense n=21, M=4 IMM measured p99 473 µs. That result motivates the shared-covariance design and keeps the RM4 fallback.

## Core pinning (machine verified)
- **CPU sets:** logical processors 0–7 (cores 0/2/4/6) report EfficiencyClass 1 on a separate L3 group, i.e. Zen 5. LPs 8–19 report EfficiencyClass 0, i.e. Zen 5c.
- **Pinning:** the kernel runs on LP 2 (core 2), with its SMT sibling LP 3 kept idle and no other agent affinity on core 2. Avoid core 0 (interrupt load).
- **Recorded per run:** CPU-set map, HAGS state, timer resolution (`NtQueryTimerResolution`), power plan (currently Balanced, `powercfg /getactivescheme`), AC or battery.
  - The HAGS registry value `HwSchMode` is currently absent, meaning the OS default applies.

## GPU paths
- **Workloads:** torch 2.8 cu129 for ensembles, RBPF, DE-MCz/SBC likelihood batches, 256-coalition attribution and Pareto Monte Carlo. Dynamics use float32 with float64 accumulators.
- **Learned components** use `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.
- **Compilation:** `torch.compile` with triton-windows 3.4.x.
- **Memory:** `set_per_process_memory_fraction(0.8)`, chunked launches.
- **CUDA streaming comparators (G10):**
  - torch.compile `mode='reduce-overhead'`: static shapes, state in GPU buffers, `cudagraph_mark_step_begin`, branch-free relaxations.
  - ORT CUDA EP with IOBinding: single-step ONNX cell with explicit state I/O and no If/Loop/Scan, in a separate venv with a CUDA-12 build.

## Benchmark protocol (`benchmarks/latency.py`)
- **Process:** HIGH_PRIORITY_CLASS, pinned LP 2, AC power, GPU idle, exclusive window. If the requested bounded quiet
  wait expires without reaching its threshold, the runner records `blocked_nonquiet` and does not start timed phases.
- **Warm-up:** cold JIT and cache load reported separately; ≥1e4 warm-up ticks discarded.
- **Load:** ≥1e6 ticks from T0 replay, AC-gym T1, dense T2 and worst cases (contact, threshold chatter, kerb branching).
- **Statistics:** `perf_counter_ns` per chunk plus in-kernel counters; p50/p90/p99/p99.9/max histograms.
- **Allocations:** numba allocation statistics must be 0.
- **Paced run:** 10 min at 1 kHz with busy-wait pacing; lateness misses counted.

## Gates
- **Compute:** p99 ≤ 250 µs, p99.9 ≤ 600 µs.
- **Lateness:** >1 ms in ≤ 1e-5 of ticks.
- **Allocations:** 0.
- **Max:** reported, not gated.

## Thermal policy
- **Observed limits:** NVML enforced power limit 77.19 W (default 80 W; `power.limit` reads N/A, so it is not software-settable).
- **Polling:** NVML every 30 s.
- **Cool-down:** triggered only when HwThermalSlowdown, SwThermalSlowdown or SwPowerCap persists for more than 60 s. Checkpoint, cool down for 10 min, resume. There is no fixed temperature trigger.
- **Scheduling:** one GPU job at a time via a lock file.

## Repository layout

```
ground-effect-floor-stall-problem-statement/      (git on origin/main; explicit pushes allowed by ADR-0019)
  README.md  CLAUDE.md  pyproject.toml  uv.lock  .python-version(3.13)  .gitignore  .gitattributes
  .githooks/pre-push  .githooks/pre-commit          (pre-push is a passing placeholder; pre-commit runs fast checks)
  contracts/                                       (frozen pydantic models + JSON schemas, hashed; incl. ChannelMap)
  configs/
    vehicles/{f2_2024,f3_2025,f1_2022,f1_2023plus,gp2_f2_2018_reference}.yaml  (priors, KB ids, regulation issue, provenance class, datum)
    channel_maps/{marelli_wintax_export,motec_csv,acgym_ld}.yaml   (units, signs, rates, sensor install metadata)
    tracks/<circuit>/<epoch>.yaml   scenarios/{stall_16_22mm(datum:),null_floor}.yaml
    provenance/{kb_facts,circularity,evidence_registry}.yaml   campaigns/{cfd_3d_budget}.yaml   runtime/
  tools/
    ingest_fastf1/                                 (separate uv project: fastf1==3.8.3, pandas<3)
    ld_convert/                                    (separate env; external GPL converter run as process)
    pkl_sandbox/                                   (Dockerfile + static pickletools scanner; run --network none --read-only)
  src/adtfs/
    core/        units.py frames.py(fia_to_iso) schemas.py provenance.py rng.py config.py grades.py
    data/        importer.py channel_map.py openf1.py acgym.py store.py audit.py completeness.py
    track/       registration.py reference_line.py elevation.py kerbs.py roughness.py bumps.py twin.py
    localization/ projection.py odometry.py beacon.py map_matching_hmm.py
    kinematics/  ct_kalman.py input_bias.py rts_ffbs.py hierarchy.py derive.py envelope.py timing.py
    lapsim/      qss.py calibration_targets.py
    vehicle/     params.py ph_model.py gonzalez_dg.py itoh_abe.py tyre.py suspension.py contact.py wear_holes.py loads.py added_mass.py
    aero/        venturi.py venturi_isentropic.py front_wing.py body_map.py hysteresis.py hazard.py preisach.py rate_effects.py porpoising_screens.py
    truthsim/    (red-team owned) model.py integrators.py sensors.py degrade.py scenarios.py out_of_set.py
    estimation/  imm_shared_cov.py cusum_glr.py kerb_branch.py imm_rts_m8.py rbpf.py calibration.py bridge_sampling.py sbc.py identifiability.py info_bands.py
    events/      detect.py taxonomy.py interventions.py shapley.py clocks.py hysteresis_cost.py fix_card.py porpoising.py
    decision/    setup_space.py legality.py risk.py pareto.py voi.py kerb_policy.py
    runtime/     step_numba.py replay.py pacing.py bench.py cpu_sets.py nvml_monitor.py gpu_lock.py checkpoint.py cuda_comparators/
    cfd/         xlb_cases/ warp_d2q9/ openfoam_templates/ ladder.py protocols.py budget.py postprocess.py
    baselines/   gru.py tcn.py physics_guard.py static_map.py   (torch.amp bf16)
    viz/dashboard/  report/typst/  cli.py
  video/                                           (separate uv project, Manim CE)
  tests/  unit/ property/ differential/ integration/ regression/ gpu/   (markers: gpu slow data cfd)
  validation/  run_gates.py gates/g*.py reports/*.json ablations/ ood/ plausibility/
  benchmarks/  latency.py gpu_throughput.py cuda_streaming.py
  docs/  architecture.md equations.md conventions.md license_register.md mandate_trace.yaml
         adr/ milestones/ problem_statement/{instructions.md,sources_en.md}
  (data, CFD fields, checkpoints, sandbox outputs: ADTFS_DATA_ROOT outside repo, git-ignored)
```
Code, comments, docs and commit messages are all in English.

## Risks

| Risk | Mitigation |
|---|---|
| Public data (~3.7 Hz) cannot identify vertical, stall or in-band branch parameters | Report per-parameter posterior contraction and evidence grades. G4 compares T0 against PP0/PP1 and claims no vertical information. Sobol "what to log" tables. EVSI on team measurements |
| Streaming filter cannot see the branch because per-tick evidence is micrometres | Shared-covariance IMM with mode offsets accumulates evidence, backed by a CUSUM/GLR monitor. In-band identification gate at T1/T2. Offline IMM M=8 gives the final answer |
| Team data format, missing GPS and no live stream (F2 Art. 8.4.1/8.4.2/8.4.6/8.6.2; F3 "no telemetry") | Channel-map importer with a Marelli/WinTAX profile checked against a team sample. GPS-free localization with its own gate. Replay-based operating mode. Ask the user for a sample export |
| Laser ride-height sensors may be constrained (Art. 8.4.11), so grade A data may never exist for F2 | Plan for grade B: damper pots, pushrod strain gauges, brake pressure. Keep T2 as synthetic and simulator only |
| Inverse crime and circular gates | Red team owns the truth sim. Hashed worlds. Out-of-set truth classes. Circularity registry. Null world. No hotspot seeding at plausibility venues. Residual shared priors declared |
| AC-gym vertical channels absent from .ld; .pkl files unsafe to load; loader is GPL-tainted | M1 audit covering .ld channels, the Y-up axis convention, a static pickle scan and sandboxed loading. External converter process only. Fallback ADR to synthetic T1 |
| Approximations near switching thresholds and contact | Kerb branch-and-merge. Offline IMM-RTS/RBPF are final. Outputs tagged "provisional". Ablations B11/B14 |
| P2 relay porpoising missed or confused with P1 | Two classes with energy-balance detection. Describing-function test in G3. Per-class recall gate in G7 |
| Windows scheduling jitter; mixed Zen 5/Zen 5c cores | Pin to verified Zen 5 LP 2 with its sibling idle. Busy-wait pacing gate. RM4 fallback. Exclusive benchmark windows |
| CPU-streaming decision departs from the instructions.md CUDA/AMP mandate | ADR plus user decision. Measured CUDA comparators in G10. bf16 autocast for all learned components |
| 2D CFD misrepresents 3D mechanisms; 3D probe under-resolved or over budget | 2D results dimension-tagged. 3D counts only with 2-grid agreement plus the 17° loop and 10° control. ≤80 GPU-h budget with a stop rule. Canonical-body scope only |
| Wrong stall coordinate or rake sign; fixed-ground literature bias | Soft rake prior with posterior sign reported. Provenance classes. GP2 trends applied only to the reference pack. Held-out falsification |
| No hysteresis loop in F2/F3 floors | Spike-and-slab/bridge-sampled evidence over Δ. Loss prior allows ~0. Null-world gate |
| Added-mass or compressibility closures dominate dynamics | Torsion-analogy bounds and Π_m prior with sensitivity reporting. Isentropic variant with ablation B7 |
| Toolchain: XLB is Linux-only; Git for Windows sets autocrlf=true; PATH python is 3.11 | M1 smoke tests. Warp fallback. Repo-local autocrlf=false plus `.gitattributes`. Always call `py -3.13` explicitly |
| 8 GB VRAM and a non-settable ~77 W power limit | 3D capped at ≤30M cells. Throttling handled by persistent-reason duty cycling, checkpoints and a GPU lock |
| SBC or bridge sampling exceeds compute budget | Tiered SBC. N reduced only when measured throughput forces it, and documented |
| Licensing: OpenF1 NC, RACECAR NC, FastF1 data rights, GPL tools | Licence register, research-only tags, no vendored GPL. Commercial use only on team data after legal review |
| Accidental push | standing owner authorization is repo-scoped; stage only task-owned changes, check account, never force-push, and keep pushes out of gates |
| Artifact size or publishing limits unknown | Verified at M1. HTML budget = min(15 MB, verified limit). Fallback: decimated data with a local full-resolution HTML |
| Parallel-agent drift | Frozen contracts, frame property tests, physics reviewer, integrator-only merges |

## Honest limitations

- **No public F2/F3 data.** No public F2/F3 telemetry, ride-height or stall data exists. All F2/F3 stall numbers are prior-predictive (grade D) until team logs arrive.
- **F2/F3 data arrives only after the session.** Logs are Marelli exports with no GPS. Live transmission is prohibited, so this system cannot do live pit-wall stall detection for these series. The sub-millisecond latency figure means replay throughput and determinism.
- **Laser ride-height sensors may be restricted in F2.** Art. 8.4.11 allows only pitot tubes and pushrod-end strain gauges to protrude into the airflow. Grade A may never be available there; grade B (damper pots, strain gauges, brake pressure) is the realistic ceiling.
- **Public F1 data is too sparse for vertical dynamics.** Feeds run at about 3.7 Hz with no vertical channels, so content above ~1.85 Hz comes from model priors. Localization is zone-level, about ±10–25 m. The in-band floor branch cannot be identified from public data: grade C stall probabilities inside the hysteresis band are driven by the hazard prior.
- **Unverified scenario values.** The 16/22 mm and 30% figures exist only as scenario configs with a stated datum; the reference plane and plank bottom differ by 5 mm in F2/F3.
- **The floor model is a lumped closure.** The energy balance to base pressure, losses, edge and squeeze injection, and squeeze added mass are modelling assumptions. Only discrete flux telescoping inside the network is exact, and Navier–Stokes is not enforced online. 3D edge-vortex breakdown enters only through bounded closures and the left/right/front split.
- **Loop evidence is limited in scope.** Literature hysteresis evidence is quasi-static, model-scale and geometry-specific, partly from fixed-ground tests. Whether frozen F2/F3 floors have a static loop cannot be settled with public data. The held-out angle test is weak falsification, not confirmation.
- **Laptop CFD does not transfer to F2 floors.** It runs at low Reynolds number, and the 3D probe is under-resolved and may be inconclusive. Even a successful probe informs a canonical bluff body only; there is no validated transfer to F2 millimetres or newtons.
- **AC-gym is not ride-height ground truth.** The only independent vertical truth before team data is a community Dallara F317 simulation at 25–50 Hz. It covers suspension travel, damper pots, CG height and pitch/roll, but not ride height (none is recorded) and not floor-stall physics. Any ride height derived from it uses assumed geometry and is not independent. Its availability depends on the M1 audit.
- **Kerb and road inputs are priors.** Kerb geometry beyond the FIM profiles, kerb use, bump maps and roughness class are all priors, so kerb-related causes are probabilistic.
- **F2/F3 kinematics are simulated.** They come from a QSS lap simulation on F1-derived track twins, calibrated only to archived timing scalars if these can be obtained.
- **Streaming output is provisional.** The streaming filter is a shared-covariance approximation with factorized regions. Exact posteriors come only from offline smoothing (M=8).
- **Attributions depend on the model.** Values are Monte Carlo expectations under model-defined interventions. Unmodelled effects (tyre temperature, wind, dirty air, floor flex) can only appear as "unexplained".
- **The setup optimizer is illustrative until the manuals arrive.** It uses a placeholder spring, torsion-bar, packer and damper catalogue until the Dallara user manuals are supplied. No independent heave spring exists in F2 per the verified regulations and official car page. The requested "heave spring" axis is therefore interpreted as spring/torsion-bar rate plus packer/bump-rubber gap, pending confirmation.
- **Latency is statistical.** Guarantees are p99/p99.9 and miss rate; Windows offers no hard maximum.
- **Deviation from instructions.md.** Streaming inference runs on CPU and the physics is float64, not CUDA mixed precision. This rests on measurement and needs user approval.
- **Missing source.** Source #8 (internal NotebookLM compendium) was not available, and sources.md contains no FastF1 or Deep Dynamics URLs despite instructions.md saying it does.
- **Research use only.** F1 plausibility cases are confounded observational evidence. Public F1, OpenF1 and RACECAR data are for research use only.

## Novelty

Each claim below means "not found in the prior-art scan". Prior art that is acknowledged, not claimed:
- Goman–Khrabrov (GK) dynamic-stall model in ground effect (Jacuzzi & Granlund 2020)
- Relay-hysteresis porpoising simulations
- Gadola 2022
- Bauer et al. 2025
- Deep Dynamics
- IMM filters with state-dependent transitions and shared-covariance variants
- Causal Shapley values
- Describing-function analysis of relays with hysteresis

**Claims:**

1. **Joint virtual ride heights and a mode-conditioned floor state, with honest evidence scope.**
   - Ride heights come from public or team kinematics; for F2/F3 team logs, GPS-free localization is used.
   - The floor state is stochastic and hybrid, built from:
     - rake/roll/Re-shifted thresholds;
     - a bounded in-band intrinsic hazard;
     - a Rice hazard for residual roughness;
     - convective lags.
   - Streaming evidence accumulates through mode-conditioned offsets, and in-band branch identifiability is reported per data tier.
2. **Reduced-order floor with structural invariants for its own closures.**
   - Station flux telescoping, and ρuA flux in the isentropic variant.
   - Downforce is monotone in attachment.
   - A torsion-analogy squeeze added mass.
   - An exact discrete energy identity (Gonzalez discrete gradient with an explicit time-varying port), so aero work per cycle can be audited.
   - Two porpoising classes: smooth negative damping, and hysteresis-pumped limit cycles detected by energy balance.
3. **Evidence-scoped handling of bistability.**
   - Loop existence is treated as nested model selection using bridge-sampled evidence and out-of-candidate-set recovery tests.
   - A dimension-tagged evidence registry: 2D results never update loop width, and canonical-body 3D evidence never transfers to F2/F3 without an ADR.
   - The held-out angle test is used explicitly as falsification only.
4. **Well-defined causal explanation of each stall event.**
   - Shapley values over interventions on exogenous inputs or named mechanism replacements, computed on the time-unrolled model with shared exponential switching clocks.
   - Two baselines, plus probability of necessity.
   - Hysteresis cost split into memory, lag and intrinsic-collapse components.
   - Counterfactual fix cards restricted to legal setup changes.
5. **Nyquist-honest sensing that upgrades from public to team data.**
   - Per-band information ratios and error-vs-rate curves.
   - Upgrading to team data needs only a channel-map importer and localization operators; the model architecture and priors stay unchanged.
6. **Risk-calibrated legal setup analysis for frozen-aero spec series.**
   - Computes P(Pareto membership) using CVaR stall risk.
   - Wear is constrained at each designated plank hole, per the regulation hole positions.
   - Only regulation-legal levers are used; results are benchmarked against a memoryless map.
7. **Reduced inverse-crime validation standard for motorsport virtual sensors.**
   - A red-team-owned, structurally different truth simulator with hashed worlds, out-of-set truth classes, a null world, SBC and independent-physics simulator data.
   - A circularity registry enforced by the local gate runner.
   - Some priors are still shared with the estimator; these are declared.

## Open decisions raised by the panel (resolution in the overrides above and in docs/mandate_trace.yaml)

- Confirm the repo-local commit identity (name and email, e.g. <personal-profile noreply address>) and approve one scoped fetch using `gh auth token --user alvarovaqueroserantes` (the account is in the keyring but inactive). The global gh/git account will not be switched.
- The local folder contains an empty file 'Dimensionless' and a Spanish sources.md. Approve deleting 'Dimensionless' (or keeping it untracked). Approve committing an English translation of sources.md while the original stays untracked.
- Approve the CUDA/AMP deviation from instructions.md. Learned components would train and infer on CUDA with torch.amp bf16 autocast. The streaming kernel would run on CPU numba in float64, justified by measured CUDA comparators at M10. Alternative: require CUDA streaming as the default.
- Please export and share source #8 from sources.md, the internal NotebookLM 'Comprehensive Research Compendium', which has no URL. Also note that sources.md lists no FastF1 or Deep Dynamics URLs, although instructions.md says it does.
- Optional defence in depth for the no-push rule: approve a project-level `.claude/settings.json` deny rule for `git push` commands, on top of the git-level push-URL disabling. This changes persistent configuration.
- Approve research-only use of non-commercial or rights-unclear data: OpenF1 (CC BY-NC-SA), optional RACECAR (CC BY-NC) and FastF1 live-timing data. Approve converting AssettoCorsaGym .ld files with an external GPL-3.0 tool that is never vendored. Approve loading its .pkl files only inside a network-less, read-only Docker sandbox after a static scan.
- Can you provide legitimate full-text access to Ruhrmann & Zhang 2003, Senior & Zhang 2001 and the Zhang/Toet/Zerihan 2006 figures for digitizing the loops? Without access, only knowledge-base numbers are used and paywalls are never bypassed.
- Can Campos Racing (or another F2/F3 team) supply, under NDA: (a) a sample post-session logger export (Marelli/WinTAX or other) with its channel list, units and sensor installation details (Art. 8.4.7); (b) logs with damper pots, pushrod strain gauges and brake pressure, plus lasers if any are fitted under Art. 8.4.11; (c) the Dallara F2/F3 user manuals (spring/torsion-bar/packer/bump-rubber/damper catalogue, wing configurations, minimum tyre pressures)? Until then F2/F3 outputs are grade D, and the optimizer is a scenario analysis on a placeholder catalogue.
- Confirm that 'heave spring' in deliverable (c) may be mapped to spring/torsion-bar rate plus packer and bump-rubber gap. The verified F2 regulations and the official car page describe front torsion bars, rear springs and twin dampers with no independent third element.
- Optional: are you willing to record simulator sessions under your own licences (F1 25 UDP at 60 Hz, or iRacing IBT with 360 Hz shock logging) as extra ride-height validation for ground-effect cars?

## Revision notes (critic fixes)

## Must-fix items (all applied)

**1. G2 registration gate.** Removed "RMS <3 m vs TUMFTM"; 3.07 m is the racing-line-to-centreline offset, not registration error. G2 now checks four things:
- (a) ≥99% of samples inside the TUMFTM boundaries plus a 2σ margin;
- (b) lap-to-lap lateral scatter;
- (c) similarity-transform residual on the boundary polygon;
- (d) s-closure.

The unit check is now distance vs ∫speed over windows ≥1 km instead of per sample pair.

**2. Porpoising classes.** Two classes:
- P1: smooth negative aero damping (Λ<0, needs ∂D/∂h>0).
- P2: hysteresis-pumped relay limit cycle. Energy per band traversal is W=(D_A−D_S)(h_r−h_s)>0, with describing-function amplitude A²≈W/(πcω). Confirmed offline by per-cycle energy balance on sampled mode paths.

Added a G3 describing-function test and per-class recall in G7.

**3. In-band branch information.** GPB1 replaced by a shared-covariance IMM with mode-conditioned offsets δx_r, plus a CUSUM/GLR monitor. Added an in-band identification gate: Brier skill vs a ζ-only filter, T2 ≥0.5, T1 ≥0.3, T0 reported as ≈0. Offline IMM now covers all 8 L×R×F modes; factorized RBPF only after an agreement test.

**4. No-push enforcement (historical M0 state; replaced by ADR-0019 and ADR-0020).**
- `core.hooksPath` set; `remote set-url --push origin DISABLED_NO_PUSH`.
- Hook verified by running it directly; no gate runs `git push`.
- Repo-local `core.autocrlf false` (verified: the Git for Windows system config sets autocrlf=true), `.gitattributes`, README eol check.
- CLAUDE.md forbids `--no-verify` and pushurl edits.
- Optional deny rule offered as a user decision.

**5. Team data path.** Verified from F2 TR Iss.3: Art. 8.4.1/8.4.2/8.4.6/8.4.7/8.4.8/8.4.11/8.4.13/8.6.2/11.2.1. The F3 page says "no telemetry" and uses a Marelli logger; the F2 page lists Marelli logging. Changes:
- Channel-map importer with a Marelli/WinTAX profile; MoTeC becomes one profile among others.
- GPS-free localization (odometry, beacon, curvature/elevation map-matching) with its own gate.
- S-team renamed S-replay; sub-ms latency reframed as throughput/determinism.
- Laser constraint under 8.4.11 noted.

**6. AC-gym scope.** Verified: `structures.py` has cgHeight, pitch, roll, SuspensionTravel, damper pots and wheel loads, but no rideHeight. The loader keeps no vertical channels and checks 50±2 Hz→25 Hz. `motec_ldparser` credits gotzl/ldparser. Changes:
- Target renamed to suspension-travel/damper/CG-height truth.
- Per-band CRPS skill gates vs a static-squat baseline and the prior predictive.
- Axis-convention audit.
- Sandboxed .pkl path; loader treated as GPL-tainted reference only.

**7. CUDA/AMP deviation.** ADR 10 and a user decision; mandate-trace entry; G10 CUDA comparators; `torch.amp.autocast('cuda', bfloat16)` for learned components.

**8. GP2 and Kekus gates.** GP2 trends now apply only to a GP2/F2-2018 reference pack (diagnostic). Rake is a soft prior; the posterior P(β_θ>0) is reported. Priors carry a provenance class (moving vs fixed ground).

## Should-fix items (applied)
- **Added mass:** torsion-analogy form m_a=c_ma·ρβ(L/w)Lw³/(4h_eff), ≈39 kg vs 324 kg for the L³ form; Π_m prior; 2D rate constants dimension-tagged; B15.
- **Compressibility:** Prandtl–Glauert replaced by isentropic quasi-1D with an ρuA invariant; B7.
- **Integrator and tolerances:** Gonzalez discrete gradient (second order, exact identity); scaled Newton 1e-13; per-step 1e-12 with a derived cumulative 1e-6 drift bound; Kahan summation; Cholesky check with jitter replacing the eigenvalue floor; LBM mass test in float64.
- **Latency protocol:** busy-wait lateness vs compute time; pinned to LP 2 (verified Zen 5: LPs 0–7 EfficiencyClass 1); HAGS, timer resolution and power plan recorded; thermal trigger on persistent NVML reasons; enforced limit 77.19 W (default 80 W).
- **Truth simulator:** red-team ownership; hashed worlds; difficulty metrics; out-of-set truth classes; no hotspot seeding at plausibility venues; the "F3≤F2" and 2022→2023 checks labelled circular.
- **Hazard priors:** c₀ ~ logU(1e-4, 0.1) with multiplier κ_env; identifiability tables; ζ sign conventions; bridge-sampling evidence for Δ; randomized PIT ranks.
- **Counterfactuals:** hysteresis cost split into memory (ζ_r→ζ_s for S→A), lag and intrinsic parts; Shapley channels are exogenous or mechanism interventions; shared exponential clocks.
- **Equations:**
  - Tyre force/potential fixed; dampers asymmetric with F·v≥0.
  - Pitching moment from station integration only.
  - Aero implicit within the Newton step; X update split explicitly.
  - FIM kerb signs corrected; datum field added.
  - FIA→ISO frame conversion (verified Art. 2.13.1).
  - Branch ordering F_A≥F_S proven for b=0.
- **Setup space:** verified Art. 10.3.x, 10.4.3e/f and 3.3.2. Heave spring mapped to rate plus packer gap; tyre pressure ≥ minimum; ARB; wing configurations; camber; per-hole wear at the verified F2 hole positions.
- **Envelopes and timing:** promotional envelopes made soft; archived F2/F3 results audit at M1 (the `/Results` path tried returned 404).
- **3D CFD probe:** must reproduce the 17° loop and the 10° control; canonical-body scope only; ≤80 GPU-h, ≤15 GB, stop rule.
- **Gates:** OOD "detected or covered"; G6 run at T2/T1; PP0/PP1 defined; mutation testing with NUMBA_DISABLE_JIT.
- **Inputs:** T0 OU input-bias states; ι_b lookup tables.
- **Downloads:** allowlist CDN and back-end hosts added; Gadola via mdpi-res; Copernicus DEM on AWS without an account, with tile availability checked (some GLO-30 tiles are not public).

## Overclaims qualified
- Venturi "exact": now labelled a closure.
- F_S≤F≤F_A replaced by monotonicity in X.
- "Without inverse crime" changed to "reduced inverse crime".
- "Evidence decides" scoped to data able to decide.
- "MoTeC plug-in without retraining" and "S-team live" corrected.
- AC-gym ride-height truth removed.
- "Exact Shapley" corrected to efficient Shapley with Monte Carlo SE.
- 2D safety claim qualified.
- In-band calibration claim qualified per tier.
- Online "why" marked provisional.
- 3D-to-F2 transfer defaults to none.
- Porpoising criterion corrected.

## Missing items added
- Source #8 request; mandate-trace items.
- GPS-free localization; Marelli profile; scenario datum; c₀ prior; in-band gate.
- GPU/disk budgets; per-hole wear, tyre pressure, ARB and wing levers; no independent heave spring.
- F2/F3 results sources; local CI definition; core-type selection.
- Artifact-limit verification; sandboxed pickle handling with a licence note.

## Environment note
Several MCP connectors (GitHub, Notion, Slack, Atlassian, etc.) need authorization via claude.ai connector settings or /mcp. None are needed for this plan. The web-search budget was exhausted during verification; the remaining checks are scheduled as M1 audits.
