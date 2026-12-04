# ADR-0003: Downforce is linear in attachment within each mode path; never mean-field

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0001, ADR-0002, ADR-0004, ADR-0005; gates G-inv, G3, G7; mean-field-X ablation (B0–B13 list)

## Context

- Each floor region carries a mode m_r in {A, S} and an attachment fraction X that relaxes toward its mode with
  convective lags: X⁺ = X* + (X − X*)·e^(−Δt/τ), τ_att ≥ τ_sep (`docs/equations.md` §5).
- The physics-first design let X relax toward T = 1 − p, where p was a stall probability, and fed X into the diffuser
  efficiency and base pressure. The physical-rigor judge showed that (u_t/U)² = (1 − C_p,b(X))/D(η_D(X)) is nonlinear
  in X, so F(1 − p) ≠ p·F_S + (1 − p)·F_A. Intermediate p creates half-stalled floors that never occur, biases the
  deficit-impulse severity and smears the switching-driven limit cycles that porpoising detection needs. The impact
  judge added that this is Jensen-biased near thresholds, where packer and ride-height decisions are made
  (`docs/planning/design_panel.md`, "Judges").
- The critic found that "F_S ≤ F ≤ F_A" was listed as exact although it fails when the clamp is active; only "stall
  never raises model downforce" holds (`design_panel.md` "Critic" > Overclaims).
- Evidence on magnitude is weak: no measured F2/F1 floor-stall loss or mm thresholds exist (`aero-20`). For the isolated
  17° diffuser bluff body the two branches differ by CL ≈ 1.9 vs ≈ 1.3–1.45 (`hysteresis-05`), read as roughly 25–35 %
  loss inside the loop (`src-aero-03`), with about a third lost below the maximum-downforce height (`hysteresis-06`);
  the map rises, peaks and falls through four regimes (`src-aero-01`).

## Decision

1. Per region and per mode path, the floor force is F = F_S + X·⟨F_A − F_S⟩₊, where F_A and F_S are the attached-branch
   and stalled-branch closure forces (`docs/architecture.md` §5 item 4; `docs/equations.md` §4–5).
2. X is a physical lag state conditioned on a mode path. A mode probability is never substituted for X.
3. Uncertainty over modes is represented by mixtures of forces over paths or modes: IMM modes and offsets online
   (ADR-0001), sampled mode paths offline.
4. Severity I = ∫(F_A − F)dt, P1/P2 porpoising classification, per-cycle energy balance and limit cycles are computed on
   sampled mode paths, never on a mean-field floor (`docs/equations.md` §7).
5. The exact invariant is stated as: F is non-decreasing in X and F ≥ F_S. F_A ≥ F_S is guaranteed when the net edge and
   squeeze injection term b = 0; for b ≠ 0 the clamp ⟨·⟩₊ may activate and its activity is logged (`docs/equations.md`
   §4, §10).

## Consequences

- "Stall cannot raise downforce" holds by construction for every tick, which answers part of Q3 without penalties.
- Online outputs report mode marginals and E[loss] from the mixture, while physical event quantities come from paths,
  so offline smoothing (sampled paths) is required for final severity and porpoising class.
- The offset propagation in ADR-0001 uses the branch force difference ΔF_r, which is consistent with this linear form.
- Gates: G-inv requires 0 violations of X in [0,1], F non-decreasing in X and F ≥ F_S over 1e7 fuzzed steps, F_A ≥ F_S
  in 100 % of fuzz cases with b = 0, and clamp activity ≤ 0.1 % of ticks in the validity domain. G7 scores event F1,
  memory/lag/intrinsic hysteresis-cost components (within 15 % of injected) and per-class porpoising recall (P1 ≥ 0.85,
  P2 ≥ 0.85, cross-class confusion ≤ 10 %).
- Linearity in X is a modelling choice for the transition between branches, not a measured law; the loss depth and
  branch closures remain priors with provenance (`aero-20`).

## Alternatives considered

- **Mean-field coupling X → 1 − p through η_D and C_p,b.** Rejected (judges' fatal flaw). Kept as an ablation
  ("mean-field X" in the B0–B13 list of `docs/validation_gates.md`; named B5 in the first-synthesis notes of
  `docs/planning/design_panel.md`).
- **Interpolating closure coefficients (η_D, C_p,b) in X inside one Venturi solve.** Rejected as the force law because
  F becomes nonlinear in X; monotonicity would then rest on a proof per closure instead of on the parameterization.
- **Deterministic relay without X.** Rejected: no convective lag and no calibrated probability (relay is a limit case;
  `docs/architecture.md` Q2).

## Evidence / KB ids

- KB: `aero-20`, `hysteresis-05`, `hysteresis-06`, `src-aero-01`, `src-aero-03`, `src-solvers-19`; KB `hysteresis`
  recommendations ("Aero output with hard bounds", CL = CL_sep + X·Δ with Δ ≥ 0).
- `docs/planning/design_panel.md`: impact and physical-rigor judges on physics-first; "First synthesis" (mean-field
  X replaced by mode-conditioned X and a mixture of forces); "Critic" overclaims.
- `docs/architecture.md` §5 item 4, Q3; `docs/equations.md` §4, §5, §7, §10; `docs/validation_gates.md` G-inv, G7.

## Revisit trigger

- Clamp activity exceeds 0.1 % of ticks in the validity domain, or the b = 0 branch-ordering property fails.
- Team logs (T1/T2) or accepted canonical-body CFD show a force transition between branches that a linear X law cannot
  represent (for example partial spanwise stall better captured by a Preisach bank, ablation H2).
- The mean-field ablation matches the mode-path model on G7 metrics at lower cost.
