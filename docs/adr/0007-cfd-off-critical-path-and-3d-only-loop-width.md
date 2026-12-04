# ADR-0007: CFD stays off the critical path; only qualified 3D evidence may update loop width, for a canonical body

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0005, ADR-0006, ADR-0008, ADR-0009; gates G5 (non-blocking), G6; milestone M5; evidence registry
  `configs/provenance/evidence_registry.yaml` (planned)

## Context

- The documented diffuser loop is a 3D phenomenon: one edge vortex bursts and the flow becomes asymmetric
  (`src-aero-01`, `src-aero-04`, `hysteresis-05`). 2D slabs cannot contain edge vortices, so all three judges flagged 2D
  evidence for loop existence or width as physically misinformed; 2D ramps may even invert the angle trend
  (`docs/planning/design_panel.md`, "Judges"; `src-aero-15`, unchecked).
- Laptop CFD is limited: 8 GB VRAM and a power limit that is not software-settable (`docs/architecture.md` "Thermal
  policy"); LBM force errors up to 2× at high Re without wall models (`cfd-04`); no production wall model in open LBM
  codes (`cfd-23`); wall-resolved floors at real Re are out of reach (`cfd-24`, `cfd-26`: Re_L ≈ 1.4e7, Re_h ≈ 9e4);
  realistic 3D bodies are ~100–150 cells long on this GPU (`cfd-25`); RANS loses accuracy in separated flow
  (`src-solvers-13`).
- The data-engine design put a from-scratch LBM and 120–350 GPU-h of campaigns on the critical path; the feasibility
  judge estimated 4–7 weeks at the 80 W default limit and a likely null or non-transferable loop.
- The critic found the planned 3D probe under-resolved (~7–10 cells across the gap), its 12M → 30M-cell refinement only
  ~1.36× linear, each quasi-static sweep ~5–15 GPU-h per grid and angle, and no mapping from a bluff-body Δ to F2 ζ
  units ("Critic" > should_fix). It also qualified "2D restricted to rate effects" as unsafe because squeeze, added mass
  and edge pumping depend on 3D edge leakage ("Critic" > overclaims).

## Decision

1. **Never on the critical path.** M5 (CFD) runs in the background and never blocks
   (critical path M0 → M1 → (M2 ‖ M3) → M4 → M6 → M7 → M8 → M9 → M11 → M12, `docs/roadmap.md`). Gate G5 is non-blocking.
2. **Dimension-tagged evidence registry.** Every CFD result carries its dimensionality. 2D results are
   dimension-conditioned: they never update loop width Δ, and never update pack rate constants (added mass, lag)
   without a 3D or analytic correction.
3. **3D probe counts only if all hold** (G5): branches and fold location agree on 2 grids (±0.02 h/d); the 17° loop is
   reproduced within h/d 0.17–0.22; the 10° control shows no loop. Budget ≤ 80 GPU-h and ≤ 15 GB of fields; 3D capped
   at ≤ 30M cells. Stop rule: no branch separation after 2 up/down sweeps on the coarse 17° grid → record inconclusive.
4. **A qualified 3D probe updates only a canonical-body Δ.** Transfer to F2/F3 packs is none by default; any transfer
   requires its own ADR (M6).
5. **URANS** is compared with LBM on attached-flow quantities only (within 10 %).
6. The G5 validation ladder (Ghia, DFG 2D-2, cylinder Re 100, closed-box mass drift in float64, Couette order) applies to
   the CFD lanes; 2D rate coefficients must agree within 5 % across 2 grids and stay tagged 2D.

## Consequences

- Downstream milestones proceed on literature priors if CFD slips or is inconclusive; the 3D probe is in the MVP cut
  order ("3D probe (literature priors remain)", `docs/roadmap.md`).
- G6 must prove from the registry that no 2D evidence entered Δ and no canonical-body Δ entered F2/F3 packs without a
  transfer ADR.
- Laptop CFD informs mechanism and model class for a canonical bluff body only; no F2 millimetres or newtons are claimed
  (`docs/architecture.md` "Honest limitations").
- The GPU budget and stop rule protect the single-GPU schedule (one GPU job at a time, `CLAUDE.md`).

## Alternatives considered

- **CFD data engine on the critical path (data-engine-first).** Rejected: multi-week GPU risk, resolution and wall-model
  limits, and no F2/F3 identifiability gained.
- **Updating Δ or the spike-and-slab prior from 2D sweeps.** Rejected: 2D cannot represent the mechanism.
- **3D probe without controls or budget.** Rejected: two under-resolved grids agreeing is not convergence.
- **Transferring canonical-body thresholds to F2/F3 by scaling priors.** Rejected as default; needs an ADR with evidence.
- **Supervising attachment from reversed wall-shear area.** Rejected by the judges: it mislabels the high-downforce
  plateau, where a separation bubble already exists (`aero-02`, `src-aero-20`). Branch identity from hold tests,
  circulation asymmetry Γ_L/Γ_R and C_L bimodality are used instead; reversed shear is a diagnostic only
  (`docs/equations.md` §8; "First synthesis").

## Evidence / KB ids

- KB: `src-aero-01`, `src-aero-04`, `hysteresis-05`, `hysteresis-06`, `aero-02`, `aero-03`, `src-aero-15` (unchecked),
  `src-aero-20`, `cfd-04`, `cfd-23`, `cfd-24` (low confidence), `cfd-25` (low confidence), `cfd-26` (low confidence),
  `src-solvers-13`, `src-aero-10` (unverifiable; loops are quasi-static).
- `docs/planning/design_panel.md`: feasibility, impact and physical-rigor judges on all three designs; "First synthesis";
  "Critic" should_fix (3D probe budget) and overclaims (2D safety, 3D transfer).
- `docs/architecture.md` §5 item 7, Q2, "Risks", "Honest limitations"; `docs/roadmap.md` M5, M6, critical path, MVP cut
  order; `docs/validation_gates.md` G5, G6.

## Revisit trigger

- A qualified 3D probe (all G5 conditions) yields a canonical-body Δ: write the M6 transfer ADR (default: no transfer).
- Legitimate access to digitizable loop data (Ruhrmann & Zhang 2003, Senior & Zhang 2001) or team aero data arrives.
- Measured GPU throughput diverges by more than 30 % from plan (re-plan rule in `docs/roadmap.md`).
