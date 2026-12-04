# ADR-0006: Stall coordinate, rake sign and loop existence are decided by evidence; GP2 map is diagnostic only

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0004, ADR-0007, ADR-0008; gates G3 (diagnostics), G6; ablation "AR vs ĥ" (B0–B13 list)

## Context

- Two coordinates compete for the stall threshold. The area ratio AR is physically motivated: the physical-rigor judge
  derived that peak-downforce collapse at h/(dθ) ≈ 0.7 (`hysteresis-06`) implies a nearly angle-independent AR of about
  6, consistent with the "AR < 6 relatively safe" rule (`src-aero-15`, unchecked). But AR needs Dallara throat and exit
  geometry, which is not public (`vehicle-20`), so a gap coordinate ĥ is the alternative
  (`docs/planning/design_panel.md`, "Judges" > physical-rigor judge).
- **Rake sign.** In an AR coordinate, nose-down rake lowers the throat gap and raises AR, moving the tunnel toward stall.
  Kekus-Kumor & Angland measured the opposite: rake lowers the throat suction peak, strengthens edge vortices, suppresses
  separation and lowers the critical ride height (`src-aero-07`). Correctness then rests on an uncalibrated β_θ
  (physical-rigor judge).
- **Test conditions matter.** Stationary-ground data can shift or reverse attitude sensitivities (`aero-13`,
  unverifiable; `src-aero-18`, unchecked), and the Kekus evidence includes fixed-ground tunnel work.
- **Wrong car generation.** The only open F2-family map (GP2/pre-2024 F2) shows no steady stall down to FRH = 0 mm
  (`aero-07`, unverifiable). The F2 2024 floor is a Venturi-tunnel design morphed from an F1 baseline and deliberately
  not overdriven (`vehicle-20`). Critic must-fix 8 found that hard-gating GP2 trends and a Kekus sign onto the F2-2024
  pack would bias the attached branch and the loss prior (`design_panel.md` "Critic").
- **Loop existence.** Hysteresis appeared only for 15/17/20° diffusers, not at 5/10° (`aero-03`, `hysteresis-06`).
  The critic noted that the held-out angle test uses few qualitative labels and that its outcome is largely fixed by the
  parameterization (a constant Δ in ĥ cannot predict "no loop" at 5°/10°) ("Critic" > overclaims).

## Decision

1. **Coordinate by model selection.** Candidates ζ = AR = A_e/A_t − τ₂·(d/dt)AR, and ζ = −ĥ_t (sign stated so that stall
   is always ζ > ζ_s and reattachment ζ < ζ_r = ζ_s − Δ) (`docs/equations.md` §5). Ablation "AR vs ĥ" compares them.
2. **Threshold shifts with soft priors:** ζ_s = ζ_s0 + β_θ·θ_rake − β_φ·|φ| + β_Re·ln(Re/Re₀), with
   β_θ ~ N(μ > 0, σ) and prior P(β_θ < 0) ≈ 0.1, and β_φ ≥ 0. The posterior P(β_θ > 0) is reported, not gated.
3. **Loop width:** Δ = 0 and Δ > 0 are nested model classes compared by bridge-sampled evidence on DE-MCz output; a
   continuous shrinkage prior reporting P(Δ > ε) is the sensitivity check.
4. **Held-out diffuser-angle test is weak falsification only:** coordinates that predict a loop at 5°/10° inside the
   tested height range are rejected; passing never confirms that a loop exists (G6).
5. **GP2 trends apply only to the GP2/F2-2018 reference pack** as diagnostics (G3). F2-2024 and F3-2025 priors are weak
   and tagged with a provenance class (moving vs fixed ground), with sensitivity analysis.
6. Model-class decisions are made only at T2 and T1; T0 is reported as non-identifiable (G6).

## Consequences

- No gate can fail because the F2-2024 car disagrees with a GP2-era or fixed-ground trend.
- Pack parameters must carry prior, source, status and provenance class (G1: 100 % of pack parameters).
- G6 obligations: model-class recovery ≥ 90 % on N = 100 replicate sets for in-set classes; out-of-set truths flagged
  by posterior predictive checks ≥ 80 %; Bayes-factor stability ±20 % across 3 seeds.
- For F2/F3 with public data the posterior over coordinate, rake sign and Δ equals the prior; outputs stay grade D
  until team logs exist (`docs/architecture.md` "Honest limitations").
- The AR coordinate needs geometry priors (throat/exit areas) that are not public; its thresholds are not claimed in mm.

## Alternatives considered

- **Fixed AR coordinate with a hard-signed rake shift.** Rejected: the structural rake sign conflicts with `src-aero-07`
  and the geometry is not public.
- **Kekus rake-sign gate and GP2 balance-trend gate on the F2-2024 pack.** Rejected by critic must-fix 8 (wrong car
  generation, fixed-ground provenance); kept as reference-pack diagnostics.
- **Assume a loop exists (Δ > 0 fixed).** Rejected: loops are geometry-specific and absent at low angles.
- **Treat the held-out angle test as confirmation.** Rejected as an overclaim.

## Evidence / KB ids

- KB: `src-aero-07`, `src-aero-15` (unchecked), `src-aero-18` (unchecked), `aero-03`, `aero-07` (unverifiable),
  `aero-13` (unverifiable), `aero-14` (unchecked), `aero-16` (unverifiable), `hysteresis-06`, `vehicle-20`,
  `src-aero-09` (unverifiable; weak Re effect on critical height).
- `docs/planning/design_panel.md`: physical-rigor judge (AR estimate, rake sign); "First synthesis" (rake sign, held-out
  angle test); "Critic" must_fix 8, should_fix (ζ sign conventions, P(Δ=0) sampling) and overclaims.
- `docs/architecture.md` §5 item 6, Q2, "Revision notes" item 8, "Risks"; `docs/equations.md` §5;
  `docs/validation_gates.md` G1, G3, G6.

## Revisit trigger

- T1/T2 team data or accepted canonical-body 3D evidence (ADR-0007) that discriminate between coordinates.
- Dallara floor geometry or user manuals become available (AR coordinate can then be parameterized directly).
- G6 recovery or Bayes-factor stability fails, or the held-out test rejects both candidates.
