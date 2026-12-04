# ADR-0001: Streaming filter is a shared-covariance IMM with mode-conditioned offsets; full M=8 IMM runs offline

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0002, ADR-0003, ADR-0004, ADR-0010; gates G1 (spike), G4, G9, G10; ablations B11, B14

## Context

- The floor state has three regions r in {L, R, F}, each with attached/stalled modes A/S (`docs/equations.md` §5).
  Inside the hysteresis band the stall coordinate does not decide the branch: in the reference experiment the upper
  branch fell to the low curve under any disturbance (`hysteresis-05`). The branch must be inferred from load evidence.
- The mandate asks for sub-millisecond latency per tick. For F2/F3 this means post-session replay: live transmission is
  prohibited and logger data is downloaded after the session (`docs/architecture.md` "Real-time inference", citing the
  verified F2 regulation articles), and no public F2/F3 telemetry exists (`telemetry-22`, `telemetry-23`, `vehicle-08`).
- **Measured planning probe** (`docs/planning/design_panel.md`, "Judges" > feasibility judge > "(2) MEASURED LATENCY"):
  a dense, allocation-free numba IMM-EKF core (n=21, M=4, 3 measurements, Joseph form) gave p50 105 µs, p90 171 µs,
  p99 473 µs, **p99.9 1.25 ms**, max 11.1 ms; 357 of 200k calls exceeded 1 ms. Conditions: in-memory numba, normal
  priority, unpinned, machine shared with other work; mixing, hazard quadrature and substeps not included. Planning
  timings are not gate evidence (`docs/architecture.md` "CPU kernel"), but they motivate this design.
- **Critic must-fix 3** (`design_panel.md` "Critic"): a GPB1 filter that collapses to one Gaussian each tick cannot see
  the in-band branch. By the critic's estimate a ~3 kN branch force difference on a ~700 kg car moves heave by about
  2 µm in a 1 ms tick, so per-tick mode likelihood ratios are near 1 and the stall probability collapses to the hazard
  prior. The earlier offline IMM also used M=4 (L×R) and dropped the front region.

## Decision

1. **Streaming kernel (L4, online):** one common Gaussian N(x̄, P) with n = 14 (RM7) or 8 (RM4), plus per-region offsets
   δx_r = E[x | m_r=S] − E[x | m_r=A] (`docs/equations.md` §6):
   - propagation δx⁺ = Φ·δx + G·ΔF_r·Δt; reset and mixing on transitions with Gauss–Hermite quadrature on ζ
     (5 points × 3 regions per tick, `docs/architecture.md` "CPU kernel");
   - conditional mean x̄ + Σ_r (1[m_r=S] − μ_r)·δx_r; scalar innovations ν = y_i − H_i(x̄ + offset);
   - mode log-likelihood ratios **accumulate across ticks**; sequential scalar Joseph updates on the common P;
   - regions are factorized (one offset and one μ_r per region).
2. **Monitor and fallback:** a windowed GLR/CUSUM on the load residual over 50–200 ms.
3. **Kerb zones:** branch-and-merge with two mechanical copies merged at zone exit (up to two substeps if G3 requires it).
4. **Implementation:** numba `@njit(cache=True, nogil=True, fastmath=False)`, float64, `NUMBA_NUM_THREADS=1`,
   allocation-free, flat preallocated state (~140 doubles); Cholesky check with jitter on failure; no eigendecomposition.
5. **Offline (final answers):** IMM-RTS over all 8 joint L×R×F modes with full covariances; event-window RBPF-FFBSi;
   a factorized RBPF is allowed only after the agreement test in G4.
6. **Fallback:** if the G1 spike misses p99 ≤ 250 µs pinned, an RM4 ADR is written (`docs/validation_gates.md` G1).

## Consequences

- In-band branch evidence can accumulate at T1/T2. It is gated in G4: Brier skill against a ζ-only hazard filter
  ≥ 0.5 (T2) and ≥ 0.3 (T1); T0 is reported (expected ≈ 0) and labelled prior-driven.
- Streaming output is an approximation (shared covariance, factorized regions) and is tagged provisional. Exact
  posteriors and final event causes come from offline smoothing (`docs/architecture.md` "Honest limitations", Q4).
- Online and offline event records share one schema and cover the same three regions.
- Latency obligations (G10): compute p99 ≤ 250 µs and p99.9 ≤ 600 µs over ≥ 1e6 ticks including kerb branching,
  contact and dense T2; paced 10 min at 1 kHz with lateness > 1 ms in ≤ 1e-5 of ticks; zero allocations. The design
  budget (p50 40–80 µs, p99 ≤ 180 µs, kerb zones ×2) is an estimate, not a measurement.
- Offline M=8 agreement with any factorized RBPF must reach ≥ 99 % of events (G4).
- numba vs torch-CPU float64 equivalence ≤ 1e-9 m on smooth segments (G4) constrains the implementation.

## Alternatives considered

- **Dense IMM-EKF online (M=4 or M=8).** Rejected for streaming: the probe tail (p99.9 1.25 ms, before mixing and
  quadrature) exceeds the budget, and M=4 omits the front region. Kept offline as M=8 IMM-RTS.
- **GPB1 with a single collapsed Gaussian.** Rejected (critic must-fix 3). Kept as ablation B14 (GPB1 without offsets).
- **IMM-UKF or particle filter online.** Particle methods are offline only; IMM-UKF/PF is an ablation (B11 by its
  position in the B0–B13 list of `docs/validation_gates.md`).
- **CUSUM/GLR alone.** Rejected as the estimator (no per-region posterior); kept as monitor and fallback.
- **CUDA streaming kernel.** Not rejected; decided by measurement in ADR-0010.

## Evidence / KB ids

- KB: `hysteresis-05`, `hysteresis-03`, `telemetry-22`, `telemetry-23`, `vehicle-08`, `realtime-29` (latency
  estimates; unverifiable, to be measured).
- `docs/planning/design_panel.md`: feasibility judge "(2) MEASURED LATENCY"; estimation-first fatal flaws (same probe);
  "Critic" must_fix item on streaming GPB1.
- `docs/architecture.md` §5 item 1, "CPU kernel", "Risks"; `docs/equations.md` §6; `docs/validation_gates.md` G1, G4,
  G10, "Ablations".

## Revisit trigger

- The G1 spike misses p99 ≤ 250 µs pinned (RM4 ADR), or G10 fails at M10.
- G4 in-band identification fails at T1 or T2, or the offline M=8 vs online event comparison shows systematic flips.
- NIS or coverage failures near switching thresholds in G9, or team logs showing shared-covariance overconfidence.
- Ablation B14 shows no benefit of offsets over GPB1.
