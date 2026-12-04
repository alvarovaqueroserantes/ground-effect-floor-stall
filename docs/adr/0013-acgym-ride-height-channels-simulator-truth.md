# ADR-0013: AssettoCorsaGym ride-height channels are simulator truth for the ride-height chain only, datum-free

- **Status:** Accepted (M1); amended 2026-09-16 (Amendment 1: dependence on suspension travel, split and scoring rules,
  orchestrator decision D9)
- **Date:** 2026-09-14 (amended 2026-09-16)
- **Owner:** Orchestrator
- **Related:** ADR-0008, ADR-0009, ADR-0016; gates G2, G4; `validation/reports/audit_acgym.json`;
  `docs/audits/acgym_ld_audit.md`; `configs/provenance/circularity.yaml`; review findings 7 and 31

Statements marked *[superseded by Amendment 1]* or *[amended by Amendment 1]* are kept for history.

## Context

- The design panel and CLAUDE.md assumed AssettoCorsaGym has no ride-height channel (KB groundtruth facts describe the
  plugin structures only) and banned any "ride-height truth from AC-gym" claim.
- The M1 audit of all 114 human Dallara F317 stints (BRN/RBR/MNZ) found that the ACTI-exported `.ld` files **do** contain
  `Ride Height FL/FR/RL/RR` channels (left equals right per axle in the sample), plus suspension travel, CG height,
  pitch/roll angles and rates, tyre loads, speeds and accelerations, logged at an effective 50 Hz.
- The simulator's ride-height datum (reference point, plank or chassis plane) and its aero map are unknown, the F317 is a
  community model of an older non-ground-effect F3 car, and the simulator has no floor-stall physics (KB groundtruth).
- Pitch and roll in the export are world-referenced (they include road grade and bank).

## Decision

1. *[amended by Amendment 1]* AC-gym `Ride Height` channels may be used as **simulator truth for the ride-height
   reconstruction chain (Q1) only**, as **datum-free dynamic variation**: each stint's static offset is removed (or fitted
   as a nuisance parameter) before any comparison, and results are reported as "simulator (AC F317), datum unknown".
2. *[amended by Amendment 1]* They are never used as truth for stall, hysteresis, downforce or absolute millimetre
   thresholds, and never as evidence for F2/F3 packs (circularity registry: validation role only, MNZ split).
3. *[amended by Amendment 1]* G4 AC-gym targets are: suspension travel, CG height, pitch/roll (after removing grade and
   bank) and, under decision 1, axle ride-height variation; scored per band (< 1 Hz, 1–3 Hz, > 3 Hz up to the 25 Hz Nyquist
   of the 50 Hz log) against the static-squat baseline and the prior predictive.
4. *[amended by Amendment 1]* The banned claim in CLAUDE.md becomes "absolute ride-height truth or any stall truth from
   AC-gym".

## Consequences

- *[superseded by Amendment 1]* Q1 gains an independent, structurally different ride-height validation source before
  team data exists.
- Datum-free scoring cannot validate absolute clearance; plank-clearance claims stay prior-driven until grade A/B data.

## Alternatives considered

- *[superseded by Amendment 1]* Keep ignoring the channels: rejected, it discards the only independent dynamic ride-height
  signal available.
- Use them as absolute truth: rejected, the datum and geometry are unknown.

## Evidence

- `validation/reports/audit_acgym.json` (channel manifest, rates, axis conventions, sign tests, 1 km distance ratio
  0.999642 median).

## Revisit trigger

- Documentation of the ACTI ride-height definition, or a simulator with a verified datum.

## Amendment 1 (2026-09-16): ride height is a geometric map of travel and loaded radius; split and scoring rules

### Context

- Review finding 7 showed that the channels are axle duplicates and that most of their variation is a linear function of
  the exported `Suspension Travel` and `Tire Loaded Radius` channels. The original audit never examined this, so the
  "independent, structurally different" claim was unsupported. The regenerated audit quantifies the dependence (Evidence).
- The ACTI export has no damper-potentiometer channel. The AssettoCorsaGym plugin defines its damper potentiometers as
  suspension travel (`channels.damper_note`), so "damper pots" and "suspension travel" are one target.

### Decision

1. The ACTI `Ride Height` channels are **datum-free simulator data** (AC F317): never absolute ride-height, clearance,
   stall, hysteresis, downforce or threshold truth, and never evidence for F2/F3 packs.
2. **Split.** BRN and RBR stints may be used to develop Q1 observation operators. MNZ stints are validation only. Registry
   items: `acgym_f317_ride_height_channels_brn_rbr_operator_development` and
   `acgym_f317_ride_height_channels_mnz_validation` (`configs/provenance/circularity.yaml`, ADR-0016).
3. **Residual-only scoring.** When suspension-travel or tyre channels are estimator inputs, ride-height variation is
   scored only as the residual after a geometric map fitted on BRN/RBR (`ride_height_dependence.development_map_brn_rbr`).
4. **Correlated evidence.** Ride-height skill and suspension-travel skill on the same stints are one correlated body of
   evidence. They are reported together and never count as independent confirmations.
5. **G4 AC-gym targets** (replacing decision 3's list): suspension travel (which is also the damper-position truth), CG
   height, pitch and roll after grade and bank removal, and axle ride-height variation under decisions 3 and 4. The bands,
   baselines and skill thresholds of G4 are unchanged (`docs/validation_gates.md`).
6. **Banned claim** (`CLAUDE.md`): absolute ride-height or any stall truth from AC-gym, or AC-gym ride-height skill
   presented as evidence independent of suspension travel.

### Consequences

- The original first consequence and first alternative are withdrawn: the channels are not an independent ride-height
  source.
- After the four-corner map, the MNZ residual is at most 0.211155 mm RMS in any band, small against the ride-height RMS.
  Residual-only scoring therefore adds little information beyond travel and loaded radius, and residual skill against the
  static-squat baseline may be uninformative. This risk is recorded, not resolved by lowering G4: the orchestrator decides
  at the M4 gate freeze how residual skill is reported next to the residual RMS.
- The map holds only with every tyre loaded. With airborne or kerb-strike rows kept, the in-sample R² medians fall to
  0.927202 (front) and 0.897162 (rear), so observation operators must treat unloaded-tyre rows separately.
- The channel audit recommends proceeding, so no synthetic-fallback ADR is needed (lead-engineer override 4).

### Alternatives considered

- Keep decision 3 unchanged (score raw variation next to travel): rejected; it would count one signal twice.
- Drop the ride-height channels: rejected; datum-free variation still tests an observation operator that must produce ride
  height from other inputs, provided the scoring rules above apply.

### Evidence / KB ids

`validation/reports/audit_acgym.json` (schema 2, generated 2026-09-16T17:19:45Z, `git_dirty` true), section
`ride_height_dependence`; eligible update rows with all four tyre loads > 0, demeaned per stint:

- Left equals right in every row: 114 of 114 stints, front and rear. Zero-load share of eligible rows: median 0.023205
  (range 0.006142–0.060054).
- In-sample per-stint medians, front: ride-height SD 4.792239 mm; R² 0.950287 (axle travel), 0.998303 (travel and loaded
  radius; residual RMS 0.192042 mm), 0.998574 (four-corner; 0.173112 mm). Rear: SD 8.293577 mm; R² 0.922588, 0.951301
  (1.833139 mm), 0.998995 (0.258978 mm).
- Four-corner map fitted on 95 BRN/RBR stints and applied unchanged to 19 MNZ stints: pooled R² 0.999058 (front) and
  0.999051 (rear). MNZ residual RMS for < 1 / 1–3 / > 3 Hz: front 0.03976 / 0.022238 / 0.090279 mm against ride-height RMS
  1.690963 / 0.533157 / 1.662118 mm; rear 0.063364 / 0.053309 / 0.211155 mm against 3.159624 / 0.972598 / 2.630108 mm.
- `channels.missing_required_concepts`: `damper_potentiometer`; `recommendation.decision`: `proceed`;
  `ride_height_dependence.scoring_rules` restates decisions 1–4.
- KB `groundtruth-12` (recorded plugin channels, unchecked), `groundtruth-13` (dataset licence, unchecked).

### Revisit trigger

- The M4 gate freeze of G4 (reporting of residual skill).
- Documentation of the ACTI ride-height computation, or a simulator whose ride height is not a map of exported channels.
