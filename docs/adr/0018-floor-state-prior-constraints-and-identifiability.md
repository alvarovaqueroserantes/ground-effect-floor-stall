# ADR-0018: The floor is attached at the reference attitude by construction; T1 class selection needs joint gap estimation

- **Status:** Accepted (M1)
- **Date:** 2026-09-16
- **Owner:** Orchestrator; physics and statistics reviewers
- **Related:** ADR-0004, ADR-0006, ADR-0007, ADR-0008, ADR-0017; gates G1 (pack audit), G4, G6, G7; `docs/equations.md` §5;
  orchestrator decisions D7 and D8; review findings 12 and 61

## Context

- **Threshold convention.** `docs/equations.md` §5 writes the gap coordinate as ζ = −ĥ_t, but the 1.0.0 packs stored a
  positive height prior under the name of ζ_s0, at a "station ride height" whose station the scenario placed elsewhere.
  Read against that height, the roll-shift wording meant roll delays stall, contrary to the cited sources (review finding
  61). A threshold with its own free prior can also place the floor stalled at rest.
- **Identifiability.** The schema-1 recovery spike scored the relay class with a closed-loop filter likelihood and the other
  classes open-loop, seeded classes asymmetrically and drew unpaired T1_nobias noise. Its T1 result and the loop erasure
  under the pack hazard priors had no recorded response (review finding 12). G6 requires ≥ 90 % model-class recovery on
  N = 100 replicate sets at T2 and T1.

## Decision

**Floor-state priors (D7)**

1. **Gap coordinate.** The threshold is a height with an explicit datum and station: h_s0 = RH_static(station) − m_h, with
   a margin prior whose support is strictly positive. The packs use station `front_axle` and datum `reference_plane`;
   ζ = −ĥ at that station and ζ_s0 = −h_s0.
2. **Area-ratio coordinate.** ζ_s0 = AR_ref + m_AR, with a strictly positive margin support.
3. **Shifts** are measured from the reference attitude (static ride heights, zero roll, Re₀). In height terms
   h_s = h_s0 − β_θθ_rake + β_φ|φ| − β_Re·ln(Re/Re₀): β_θ > 0 lowers h_s and β_φ ≥ 0 raises h_s (`docs/equations.md` §5).
   The floor is therefore attached at the reference attitude by construction.
4. **Pack audit.** No `stall_threshold_*` parameter may carry a free prior; the audit flags one, and any margin support that
   is not strictly positive. It reports P(stalled at the reference attitude) (target 0), P(reference attitude inside the
   band), P(h_s0 at or below plank contact at the station) and the absolute-rake sensitivity.
5. Margin priors stay placeholders: no source gives millimetre thresholds (KB `aero-20`, `src-aero-23`), and canonical-body
   loop limits need a transfer ADR (ADR-0007).

**Identifiability (D8)**

6. **Outcome.** Under like-for-like open-loop scoring with symmetric start budgets, T2 records identify the class
   completely, T1 records miss the G6 bar (pooled and for the relay class), and removing only the slow gap-estimate bias
   restores T1 recovery (Evidence). The G6 thresholds and N = 100 are unchanged.
7. **M4 plan (G4, estimation core).** (a) Estimate floor state and gap jointly; class likelihoods marginalize ride-height
   uncertainty, including a slow gap-bias state, and never plug in a point gap. (b) Score every candidate class through a
   filter with a comparable latent-state correction (IMM or RBPF with process noise on X for GK and Preisach, as for the
   relay). (c) Build the per-tier identifiability tables of c₀, κ_env, Δ and τ (ADR-0004 decision 6) with that filter.
   (d) Measure the cost per replicate of (a)–(b) to show that N = 100 at T1 fits the budget.
8. **M6 plan (G6).** Re-run recovery with (a)–(b) at N = 100 per in-set class and tier: paired T1/T1_nobias noise,
   symmetric start budgets, per-class recall and precision and the pooled rate. Select on held-out data with proper
   predictive scores (log score or CRPS), not open-loop RMSE. Report static-loop existence as P(Δ > ε) with an explicit ε
   and the hazard survival next to the class label. If T1 still misses 90 % after 3 fix rounds, the roadmap waiver path
   applies (waiver ADR, critic review, user visibility); the gate is not lowered.
9. **Hazard priors.** The pack priors c₀ ~ logU(1e-4, 0.1) and κ_env ~ logU(1, 100) (ADR-0004) stay at M1. In-band loop
   outputs (P(Δ > ε), in-band branch probabilities, the memory part of the hysteresis cost) are labelled prior-driven,
   together with the prior probability of loop erasure, unless the M6 tables show posterior contraction of the hazard
   parameters at that tier. The priors are revisited with the M6 re-run.
10. **G6 reading.** The T1 result fails both the pooled and the per-class reading of "recovery ≥ 90 % for in-set truth
    classes". The orchestrator fixes the wording at the M6 gate freeze; neither reading is relaxed here.

## Consequences

- Prior-predictive stall rates can no longer include floors stalled at rest. With the placeholder margins, however, about
  35–42 % of draws put h_s0 at or below plank contact, a floor that cannot stall before touching the ground; M9
  prior-predictive studies must report that share instead of tuning it away.
- The 16/22 mm scenario cannot condition on a static ride height above onset (frozen `ScenarioConfig`, ADR-0017), so its
  stalled-at-rest fraction is reported.
- Open-loop fits bias the relay thresholds, so parameter values recovered this way never become pack priors.
- Model selection never mixes likelihood types across candidate classes (decision 7b): the superseded asymmetry was larger
  than the typical BIC margin (Evidence).
- Filtering likelihoods for every class raise the cost of M4 calibration and of the M6 study; that cost is not measured yet.

## Alternatives considered

- A free height prior for the threshold (1.0.0): rejected; attachment at rest would not be guaranteed.
- A penalty on stalled-at-rest draws: rejected; guarantees are by construction (`CLAUDE.md`).
- Absolute rake as the shift origin: rejected as the convention and kept as a sensitivity.
- Lower the G6 bar or N at T1: rejected (D8).
- Count consensus-rule abstention as recovery: rejected; abstaining is not recovering a class. Reported as a diagnostic.
- Narrow the hazard priors at M1 to avoid loop erasure: rejected; no evidence narrows the ADR-0004 bounds yet.

## Evidence / KB ids

- `validation/reports/audit_packs.json` (generated 2026-09-16T17:13:02Z; 10⁶ draws, seed 20260916), `packs[].floor_state`:
  P(stalled at reference) 0 for both coordinates in f2_2024, f3_2025, f1_2022 and f1_2023plus. P(reference inside band),
  gap: 0.081447, 0.048749, 0.081057, 0.081387; area ratio: 0.055554, 0.033559, 0.055914, 0.055926. P(h_s0 at or below
  plank contact): 0.424423, 0.423815, 0.353726, 0.352715. Absolute-rake sensitivity, gap: 0.001754, 0.001788, 0.005534,
  0.005448. Scenario `stall_16_22mm`, P(static front-axle ride height below onset): F2 0.239588 (reference plane),
  0.440064 (plank bottom); F3 0.240389, 0.439983; F1 2022 0.033165, 0.366018.
- `validation/reports/spike_model_class_recovery.json` (schema 2, generated 2026-09-16T16:37:30Z, `git_dirty` true;
  synthetic truth worlds only; open-loop likelihood for every class; N = 100 per class and tier):
  - T2: BIC 300/300 (Wilson 95 % [0.987, 1.0]), precision 100/100 per class; held-out rule 272/300 (relay 72/100).
  - T1: BIC 262/300 (0.873, [0.831, 0.906]); recall GK 94, relay 71, Preisach 97 of 100; precision GK 94/97, relay
    71/75, Preisach 97/128; relay selected as Preisach 26 times; held-out rule 223/300 (relay 29/100); loop existence
    accuracy 0.91 (21 of 143 no-loop truths fitted with a loop); consensus abstention 0.24, correct when decided 211/228.
  - T1_nobias: BIC 291/300 (0.970, [0.944, 0.984]); relay recall 91/100; loop existence accuracy 0.97.
  - Paired T1 vs T1_nobias (BIC): right only without the bias 35, only with it 6 (exact McNemar p = 4.9e-6); GK 6 vs 0
    (p = 0.031), relay 26 vs 6 (p = 5.4e-4), Preisach 3 vs 0 (p = 0.25); held-out rule 48 vs 6 (p = 3.3e-9).
    Replicates 0–19: T1 54/60, T1_nobias 60/60. Sensitivity λ_sw = 5000 1/s: T1 262/300, T1_nobias 292/300.
  - Relay fits of relay truths, bias at T1: h_s +0.82 mm, Δ −0.43 mm (T2: +0.82 mm, −0.67 mm).
  - Prior predictive under the pack hazard priors: loop erased at quasi-static rates for 43 of 100 relay truths (Wilson
    [0.337, 0.528]).
  - Superseded asymmetry, open-loop minus filtered relay negll at the fit: median 640.3 nats at T1 (p95 5,968.5), 7,224.2 at
    T2; median T1 BIC margin 976.5.
- KB `aero-20`, `src-aero-23` (no millimetre thresholds), `src-aero-07` (rake trend, fixed ground), `src-aero-04` and
  `src-aero-17` (roll), `src-aero-15` (area-ratio design rule, unchecked), `hysteresis-05` (disturbances drop the upper
  branch), `src-aero-10` (quasi-static loops, unverifiable).

## Revisit trigger

- M4 filtering likelihoods implemented and costed; the M6 recovery re-run; the M6 gate freeze of the G6 wording.
- Team logs at T1/T2, a source for millimetre thresholds or margins, or evidence that narrows the hazard priors.
