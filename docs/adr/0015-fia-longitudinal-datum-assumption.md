# ADR-0015: Assumed origins of the FIA X_F / X_R longitudinal datums until the Dallara manuals are available

- **Status:** Accepted (M1), provisional
- **Date:** 2026-09-14
- **Owner:** Orchestrator; physics reviewer
- **Related:** contracts `FiaFrameConversion`; packs `f2_2024`, `f3_2025`; `docs/audits/regulations_f2_f3.md`; ADR-0017
  (contracts 1.1.0 implement decision 2)

## Context

- The F2/F3 2025 technical regulations locate the plank and its designated holes with X_F / X_R coordinates, but none of
  the audited texts defines the origin of X_F or X_R; only plane A-A (X_A) and plane C-C at X_A = 1900 are defined
  (`docs/audits/regulations_f2_f3.md`).
- Plank-hole wear, plank clearance at the holes and pitch lever arms need longitudinal positions in the vehicle frame.

## Decision

1. Until a Dallara user manual or a team confirms the definitions, **X_F is assumed to originate at the front-axle
   centreline and X_R at the rear-axle centreline**, both positive in their FIA sense and converted to ISO 8855 with
   `x = x0 − X`, `y = −Y`, `z = Z` (contracts `FiaFrameConversion`).
2. Every parameter or result that depends on this assumption carries `status: estimated`, cites this ADR, and propagates a
   longitudinal position uncertainty prior of ±50 mm (1σ) on each hole.
3. With the F2 wheelbase of 3.135 m (KB `vehicle-05`) the assumption implies a 2.221 m plank with all holes on it; the F3
   2025 wheelbase is not in the KB, so its rear datum stays unplaced (placeholder).

## Consequences

- Per-hole wear and clearance outputs remain grade-limited and explicitly assumption-dependent.

## Alternatives considered

- Leave hole positions undefined: rejected, per-hole wear (G7/G8) would be impossible.

## Evidence

- `validation/reports/audit_regs_results_dem.json`; `docs/audits/regulations_f2_f3.md`.

## Revisit trigger

- Dallara F2 2024 / F3 2025 user manual or FIA clarification of the X_F/X_R origins.
