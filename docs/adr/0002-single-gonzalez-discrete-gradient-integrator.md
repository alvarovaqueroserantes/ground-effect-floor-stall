# ADR-0002: One Gonzalez discrete-gradient integrator, online and offline, with implicit aero coupling

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0001, ADR-0003, ADR-0005; gates G-inv, G3, G4, G10; ablation B16. Also records
  `docs/architecture.md` §5 item 3 ("Aero coupling").

## Context

- The vehicle is port-Hamiltonian: ẋ = (J − R)∇H + G·u with R ⪰ 0 (`docs/equations.md` §3). Porpoising is split into
  P1 (smooth negative aero damping) and P2 (hysteresis-pumped relay limit cycle, W = (D̄_A − D̄_S)(h_r − h_s) > 0); P2 is
  confirmed offline by per-cycle energy balance on sampled mode paths (`docs/equations.md` §3, §7). If the numerical
  scheme adds or removes energy, a porpoising flag can be an integrator artifact.
- The estimation-first design integrated online with semi-implicit symplectic Euler (bounded drift only) and kept
  exact discrete passivity offline. The impact judge flagged that streaming porpoising flags could then be integrator
  artifacts (`docs/planning/design_panel.md`, "Judges" > impact judge > estimation-first fatal flaws).
- The physics-first design used an Itoh–Abe/AVF discrete gradient. The critic noted Itoh–Abe is only first order,
  which matters for kerb inputs at 37.5–75 Hz with 1 ms steps (`design_panel.md` "Critic" should_fix on gate
  tolerances). The physical-rigor judge found that tyre growth c_g·v² and input-dependent road and squeeze-mass terms
  make H time-dependent, so the discrete energy identity needs an explicit port term to be exact (`design_panel.md`,
  "Judges" > physical-rigor judge > physics-first fatal flaws).
- The relevant dynamics sit at a few hertz: reported porpoising 4.8–5.4 Hz, heave about 4–5 Hz, pitch up to about
  7 Hz (`aero-10`, `vehicle-13`); a relay-hysteresis porpoising model gave 4.03 Hz (`hysteresis-23`).
- The critic also found the kernel computed aero forces before the Newton step while Q1 claimed implicit coupling, and
  that the pitching moment was defined twice (station forces and a separate balance sigmoid).

## Decision

1. **Integrator:** the Gonzalez (mean-value midpoint) discrete gradient with a scaled metric W, second order and
   symmetric (`docs/equations.md` §3):
   ∇̄H = ∇H(x̄) + [(H(x′) − H(x) − ∇H(x̄)ᵀΔx) / (ΔxᵀWΔx)]·WΔx, step x′ − x = Δt(J − R̄)∇̄H + ΔtGū.
2. **Exact energy identity** with an explicit time-varying port and logged Newton error:
   H(x′,t′) − H(x,t) = −Δt∇̄HᵀR̄∇̄H + Δt·ȳᵀū + ΔH_t + e_N.
3. **Solver tolerances:** Newton stops at scaled residual ≤ 1e-13, at most 8 iterations, with Δt bisection (depth ≤ 3);
   |e_N| is logged; energy terms use Kahan summation; allocation-free LU with analytic Jacobian in the numba kernel.
4. **The same integrator is used online (streaming kernel) and offline** (`docs/architecture.md` §5 item 2). Itoh–Abe
   is kept only as a fallback for nonsmooth stress tests and as ablation B16. The red-team truth simulator is outside
   this decision (ADR-0008).
5. **Aero coupling (architecture §5 item 3):** quasi-steady Venturi, wing and contact forces are evaluated at the
   midpoint inside the Newton loop, so heave/pitch/roll coupling is implicit. Floor mode probabilities and X are updated
   explicitly once per tick (first-order operator split). The front/rear pitching moment comes only from station
   integration; aero balance is a calibration prior.

## Consequences

- Aero work per step and per cycle is auditable, so the P2 energy-balance test measures physics, not the scheme.
- Invariant gates follow: per-step energy identity residual ≤ 1e-12·max(|H|, 1 J) with logged e_N (G-inv);
  undamped conservative drift ≤ 1e-6 relative over 1e6 steps, with the bound derived from the per-step gate and the
  observed value reported; second-order convergence on a linear oscillator (G3).
- Kerb strikes are checked by refinement (1 vs 0.125 ms: peak ≤ 0.1 mm, onset ≤ 1 ms); if that fails, kerb zones use
  2 substeps (G3). This adds cost only inside kerb zones.
- Newton iterations make the tick cost variable; the iteration cap and bisection depth bound the worst case, which the
  G10 latency gate must absorb (see ADR-0001).
- The floor-state update is a first-order operator split; the relay describing-function test in G3 (simulated P2
  amplitude within 15 % of A² = W/(π·c_eff·ω) across 3 band widths) is one check that limit cycles are not distorted.
- One integrator in all paths enables the numba vs torch-CPU float64 equivalence gate (≤ 1e-9 m on smooth segments, G4).

## Alternatives considered

- **Semi-implicit symplectic Euler online, discrete gradient offline.** Rejected: online porpoising flags could be
  artifacts, and online/offline results would differ by construction.
- **Itoh–Abe as the main scheme.** Rejected as default (first order); kept for nonsmooth stress tests and B16.
- **Explicit aero evaluation before the Newton step.** Rejected: contradicts the implicit coupling claim and splits the
  energy accounting.
- **Adaptive-step ODE solvers in the kernel.** Not chosen: variable per-sample cost; the KB recommends fixed-step or
  implicit discretization for deployment (`hysteresis-22`).

## Evidence / KB ids

- KB: `aero-10`, `vehicle-13`, `hysteresis-23`, `hysteresis-21` (unchecked; port-Hamiltonian structure),
  `hysteresis-22` (unchecked).
- `docs/planning/design_panel.md`: physics-first math core §4 (Itoh–Abe/AVF step); impact judge on estimation-first;
  physical-rigor judge on physics-first (time-dependent H needs an explicit port); "First synthesis" ("Online
  symplectic drift. Discrete gradient used online too."); "Critic" should_fix items on tolerances and equations.
- `docs/architecture.md` §5 items 2–3, "Revision notes" (integrator and tolerances); `docs/equations.md` §3, §7, §10;
  `docs/validation_gates.md` G-inv, G3, G4, "Ablations" (B16).

## Revisit trigger

- G-inv energy residual or G3 drift/convergence gates fail, or Newton non-convergence is frequent near contact.
- G10 misses its budget because of Newton cost (then consider RM4 per ADR-0001 before changing the integrator).
- B16 shows Itoh–Abe matches Gonzalez accuracy at lower cost, or the kerb refinement test needs more than 2 substeps.
