# ADR-0005: Floor pressure is computed from the full station flux u(x) = Q(x)/A(x), including squeeze and edge flux

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0002, ADR-0003, ADR-0007; gates G-inv, G3; ablations B6 (multiplicative pumping; numbered by its
  position in the B0–B13 list of `docs/validation_gates.md`), B7 (incompressible vs isentropic), B15 (added mass)

## Context

- The floor is a lumped quasi-1D Venturi network per tunnel j in {L, R}: a closure, not a conservation law of the real
  flow (`docs/architecture.md` Q3 and "Honest limitations").
- The physics-first design telescoped station fluxes exactly (its guarantee T4) but evaluated every pressure station
  with the single throat velocity scaled by area, u_t/a(x). Squeeze (dV/dt) and edge (q_e) fluxes therefore never reached
  the pressure field, and heave pumping entered as a multiplicative force factor g_sq (up to 1 + β) that side-stepped
  the total-pressure bound. The physical-rigor judge called both guarantees partly cosmetic
  (`docs/planning/design_panel.md`, "Judges" > physical-rigor judge > physics-first fatal flaws).
- The data-engine design used its quasi-1D head only as a feature, so its mass-flux invariant did not constrain the
  delivered loads (impact judge).
- Physically, flux injection matters: continuity on a channel of gap h(x,t) gives a squeeze-film flux that adds to the
  throat velocity during compression (KB `hysteresis` recommendations, quasi-1D underfloor prior); rake increases
  pumping at the floor front and strengthens edge vortices (`src-aero-07`); weak edge sealing changes whether the floor
  can stall at all (`src-aero-08`, unchecked); diffuser pumping ties exit pressure to base pressure (`src-aero-11`,
  unchecked). At high reduced frequency, downforce tracks vertical acceleration (added-mass regime; `aero-17`, `cfd-14`).
- The critic rejected the Prandtl–Glauert throat correction as inconsistent with internal quasi-1D flow and its
  invariants (`design_panel.md` "Critic" > should_fix). Throat Mach at 335 km/h is estimated at about 0.4–0.5 (physical-
  rigor judge).

## Decision

1. **Continuity drives pressure.** Per tunnel, Q(x) = Q_t − ∫(w·∂h/∂t − q_e)dx′ and u(x) = Q(x)/A(x). Normalized
   injection b = (Q_edge,d − Q_sq,d)/(A_e·U) enters the throat-speed quadratic
   [1 + K_t − η_D(1 − a²)]û_t² + 2η_D·a·b·û_t + η_D·b² − (1 − C_pb) = 0 (positive root; no root means flow reversal,
   which is flagged) (`docs/equations.md` §4).
2. **Pressures** use the local flux: upstream C_p = 1 − (1 + K)û², diffuser C_p = C_p,t + η_D(û_t² − û²), with the
   base-pressure closure C_pb setting the exit condition. The floor loads delivered to the vehicle port come from this
   network.
3. **Pumping enters through flux only.** No multiplicative pumping factor exists in the model; it survives only as
   ablation B6.
4. **Compressible variant (switchable):** isentropic quasi-1D stations with stagnation-pressure loss ratios; invariant
   ṁ(x) = ρuA telescoping with squeeze and edge mass sources; exit static pressure equals base pressure; throat Mach by
   bracketed scalar Newton (≤ 6 iterations); flag M_t > 0.7; must reduce to the incompressible quadratic as M∞ → 0.
5. **Squeeze added mass** is a separate vehicle-side closure (torsion analogy, `docs/equations.md` §3) whose energy is
   accounted in the discrete energy identity of ADR-0002, with time-varying terms in the ΔH_t port.
6. **Labelling:** flux telescoping inside the network is exact; non-increasing total pressure is conditional on
   monotone u(x) and property-tested; base-pressure balance, η_D, K, edge and squeeze injection and added mass are
   closures (`docs/equations.md` §10).

## Consequences

- The discrete flux identity now constrains the loads engineers see instead of serving only as a diagnostic.
- Squeeze and edge injection can activate the ⟨F_A − F_S⟩₊ clamp of ADR-0003 (branch ordering is proved only for
  b = 0); clamp activity is logged and gated (≤ 0.1 % of ticks in the validity domain, G-inv).
- Gates: flux telescoping ≤ 1e-12 relative, ρuA in the compressible variant (G-inv); Venturi closed form vs 1D
  integration ≤ 1e-6 and compressible → incompressible as M∞ → 0 within 1e-8 (G3).
- The throat quadratic adds a root-existence branch to the tick; reversal flags must be monitored in replay.
- Squeeze, added mass and edge pumping depend on 3D edge leakage, so any 2D-derived constants for these closures stay
  dimension-tagged and need a 3D or analytic correction before entering a pack (ADR-0007). F2/F3 tunnel geometry is not
  public (`vehicle-20`), so the closure parameters remain priors.

## Alternatives considered

- **Throat velocity scaled by area at every station (u_t/a(x)).** Rejected: injected flux does not reach pressure,
  making the flux guarantee cosmetic.
- **Multiplicative squeeze-number pumping factor on force.** Rejected: bypasses the total-pressure bound; kept as B6.
- **Prandtl–Glauert throat correction.** Rejected: freestream correction for thin external bodies, inconsistent with
  internal quasi-1D flow; replaced by the isentropic variant, compared in B7.
- **Quasi-1D head as a learned-model feature only.** Rejected: invariants would not constrain outputs.

## Evidence / KB ids

- KB: `src-aero-07`, `src-aero-08` (unchecked), `src-aero-11` (unchecked), `hysteresis-10` (unchecked; ideal recovery
  bound), `aero-17` (low confidence), `cfd-14`, `vehicle-20` (no published F2 2024 floor numbers, as cited by the
  impact judge); KB `hysteresis` recommendations (quasi-1D underfloor prior).
- `docs/planning/design_panel.md`: physics-first math core §5.1–5.2 and §8; physical-rigor and impact judges; "First
  synthesis" ("Pressure now uses u(x) = Q(x)/A(x)... Pumping enters via flux"); "Critic" should_fix (compressibility)
  and overclaims ("Structurally guaranteed Venturi floor").
- `docs/architecture.md` Q3, "Revision notes", "Overclaims qualified"; `docs/equations.md` §3, §4, §10;
  `docs/validation_gates.md` G-inv, G3, "Ablations".

## Revisit trigger

- Flux-telescoping or clamp-activity gates fail, or reversal (no-root) flags are frequent in the validity domain.
- Ablation B6 or B7 shows the rejected form fits truth-sim or team data better at equal complexity.
- Team pushrod-load and laser data (T1/T2) show floor loads inconsistent with flux-driven pumping.
