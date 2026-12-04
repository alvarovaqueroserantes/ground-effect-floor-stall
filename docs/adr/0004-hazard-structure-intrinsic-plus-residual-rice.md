# ADR-0004: Stall hazard = bounded in-band intrinsic hazard + Rice term for residual roughness; excitations explicit

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0001, ADR-0003, ADR-0006; gates G4, G6, G7; ablation "no λ₀" (B0–B13 list)

## Context

- Quasi-static rate-independent bistability needs more than a Goman–Khrabrov lag (`hysteresis-03`, `src-solvers-19`).
  In the reference 17° diffuser experiment the upper branch fell to the low curve under any disturbance inside the loop,
  and starting the tunnel inside the loop always gave the low branch (`hysteresis-05`).
- The physics-first design used only a Rice level-crossing hazard. The physical-rigor judge found that on smooth asphalt
  deep inside the band the floor would then stay attached indefinitely, contradicting `hysteresis-05`. The feasibility
  and impact judges added that Rice assumes stationary Gaussian roughness through a linear transfer, while real triggers
  are packers, kerb square waves and localized, non-stationary bumps (`track-17`, `track-18`, `track-22`), and that
  its parameters are not identifiable from public data (`docs/planning/design_panel.md`, "Judges").
- The estimation-first design had a disturbance energy e and threshold e_c with no definition, units or band
  (physical-rigor judge).
- The critic noted that λ₀ = c₀U/L_f had no prior range: with c₀ ~ 1 the attached branch would collapse within about
  L_f/U ≈ 15 ms inside the band, erasing the downward loop, while quasi-static tunnel sweeps held the upper branch; and
  that c₀, Δ, ν⁺ and τ are confounded (`design_panel.md` "Critic" > should_fix).
- Published loops are quasi-static; no dynamic reattachment time constant is available (`src-aero-10`, unverifiable).

## Decision

Per region r and stall coordinate ζ (sign convention in ADR-0006), following `docs/equations.md` §5. The factor B is
not defined explicitly there; it is read as the in-band indicator, per the "band-uniform" wording of
`docs/architecture.md` §5 item 5, and the frozen M1 contracts must define it.

1. **Switching hazards:** λ_AS = λ_sw·S((ζ − ζ_s)/w_s) + (λ₀ + ν⁺)·B and λ_SA = λ_sw·S((ζ_r − ζ)/w_s).
2. **Intrinsic in-band hazard (A→S only):** λ₀ = c₀·κ_env·U/L_f with c₀ ~ logU(1e-4, 0.1) per convective time. The bound
   comes from quiet-tunnel branch survival (quasi-static sweeps held the upper branch across a band traversal of about
   5–10 convective times). κ_env ~ logU(1, 100) scales it for track disturbance.
3. **Rice term for residual stationary roughness only:** ν⁺ = (1/2π)(σ_ζ̇/σ_ζ)·exp(−(ζ_s − ζ)²/2σ_ζ²), served from
   lookup tables in speed.
4. **Explicit excitations, not hazards:** road input z_r = u_k·z_kerb + Σb_k + z_rough with kerb use
   u_k ~ Bernoulli(π_k(s)) on FIM baseline profiles (`track-15`) and bumps b_k as located events; packers and bump
   rubbers act through the suspension law (`docs/equations.md` §2–3).
5. **Unknown in-band history** (session start, data gaps) initializes on the low branch.
6. **Identifiability** of c₀, κ_env, Δ, ν⁺ and τ is tabulated per data tier (Fisher and Sobol).

## Consequences

- The loop can exist (upper branch survives a slow sweep) and still collapse under disturbance, as observed.
- Kerb, bump and packer causes remain separable in attribution because they are inputs; this enables the Shapley
  channels do(u_k = 0), do(b_k = 0), do(z_rough = 0) and the intrinsic component of the hysteresis cost (λ₀ → 0)
  (`docs/equations.md` §7). G7 checks memory/lag/intrinsic cost components within 15 % of injected.
- At T0 the in-band branch is prior-driven; G4 reports T0 in-band skill as expected ≈ 0 and gates only T2 (≥ 0.5) and
  T1 (≥ 0.3). Kerb advice is withheld below grade B (`docs/architecture.md` Q4).
- Kerb geometry beyond FIM profiles, kerb use and bump maps are priors, so kerb-related causes are probabilistic
  (`docs/architecture.md` "Honest limitations").
- Hazard parameters are confounded with loop width and lags; model selection over Δ uses bridge-sampled evidence
  (ADR-0006) and SBC uses randomized PIT ranks (`docs/equations.md` §6).

## Alternatives considered

- **Rice-only hazard.** Rejected: keeps the floor attached inside the band on smooth surfaces; mis-specified for
  non-stationary triggers.
- **Undefined disturbance-energy hazard.** Rejected: no units, band or derivation; replaced by λ₀ and explicit inputs.
- **Deterministic thresholds only (relay).** Rejected as the model: no in-band collapse and no calibrated probability;
  retained as a limit case.
- **Unbounded or c₀ ~ 1 intrinsic hazard.** Rejected: erases the quasi-static loop within ~15 ms.
- **Kerbs and bumps folded into a stationary roughness PSD.** Rejected: real profiles are non-stationary with discrete
  located defects (`track-18`).

## Evidence / KB ids

- KB: `hysteresis-03`, `hysteresis-05`, `src-solvers-19` (confirmed, low confidence), `src-aero-10` (unverifiable),
  `track-15`, `track-17`, `track-18`, `track-22`; `hysteresis` verifier note (initialize on the low branch).
- `docs/planning/design_panel.md`: physics-first math core §6 (Rice rates); feasibility, impact and physical-rigor
  judges; "First synthesis" (band-uniform intrinsic hazard added); "Critic" should_fix (hazard priors).
- `docs/architecture.md` §5 item 5, Q2, "Revision notes" (hazard priors); `docs/equations.md` §2, §5, §7;
  `docs/validation_gates.md` G4, G6, G7.

## Revisit trigger

- T1/T2 data or accepted canonical-body evidence contradict the c₀ bound (upper branch lives much shorter or longer).
- Identifiability tables show λ₀ and ν⁺ are indistinguishable at T1/T2, or the "no λ₀" ablation matches the full model.
- G7 misattributes kerb or bump events to the intrinsic component beyond its limits.
