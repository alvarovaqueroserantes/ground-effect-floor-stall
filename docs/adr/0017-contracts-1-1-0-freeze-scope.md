# ADR-0017: Contracts 1.1.0 are frozen at M1, with validator sources hashed alongside the schemas

- **Status:** Accepted (M1)
- **Date:** 2026-09-16
- **Owner:** Orchestrator
- **Related:** ADR-0007, ADR-0012, ADR-0013, ADR-0015, ADR-0016, ADR-0018; gates G1, G7, G8, G11; `contracts/MANIFEST.json`;
  `src/adtfs/contracts/`; orchestrator decision D6; review findings 9 and 21

## Context

- The 1.0.0 manifest hashed only the generated JSON schemas. The validator rules (grade caps per tier, research-only
  profiles, no GPS for Marelli exports, placeholder and status consistency) live in `src/adtfs/contracts/*.py`, and the
  schemas carry no conditional keywords, so a validator edit passed `--check`. That source path was not orchestrator-owned
  in `CLAUDE.md` (review finding 9).
- ADR-0015 requires assumption-dependent positions to be `estimated`, to cite the ADR and to carry a ±50 mm (1σ) prior. In
  1.0.0 the FIA datum origins were plain floats and plank-hole positions were float points, so no prior could be expressed
  (review finding 21). XR = XF − wheelbase was a hard validator, although it holds only under that assumption.
- Graded products had no data tier or synthetic flag, so an output derived from synthetic data could claim grade A
  (`CLAUDE.md`: A means lasers).
- Minimum plank clearance accepted the reference-plane datum, and `plank_clearance` ignored the plank-thickness tolerance
  (KB `vehicle-03`: 5 ± 0.5 mm new).
- Literature values from fixed-ground and moving-ground tests were not distinguishable per parameter (KB `aero-13`,
  unverifiable; `src-aero-18`, unchecked).
- Scenario configs, provenance sidecars, registries and localization posteriors had no exported schema, and
  `ChannelSpec.nyquist_hz` suggested a measured property although feeds run slower than nominal (ADR-0012).

## Decision

1. **Version and manifest.** `CONTRACT_VERSION` is 1.1.0, frozen at M1. `contracts/MANIFEST.json` stores the contract
   version, the frozen milestone, the SHA-256 of every exported schema with a bundle hash, and the SHA-256 of every
   `src/adtfs/contracts/*.py` file (CRLF normalized to LF) with a sources bundle hash.
   `uv run python -m adtfs.contracts.export --check` fails on any changed, added or removed schema or source file.
2. **Ownership.** `src/adtfs/contracts/` is orchestrator-owned and frozen like `contracts/` (`CLAUDE.md` ownership map),
   and the pre-merge diff check must cover both paths (`docs/roadmap.md` Roles). The G1 row requires the manifest check
   in sync.
3. **Datum placements and hole positions (ADR-0015).** The FIA origins X_A, X_F and X_R are optional `ParameterSpec`s with
   status and prior. Any position that cites ADR-0015 is `estimated`, with a Normal prior of σ ≥ 0.05 m and `adr_refs`.
   Every plank hole carries a `longitudinal_position` whose σ is at least the datum placement σ and whose `adr_refs`
   include the placement's. XR = XF − wheelbase becomes an assumption-tagged check
   (`VehiclePack.datum_assumption_checks()`), not a validator.
4. **Plank holes** carry two independent flags, `reference_plane_support` and `wear_measurement` (at least one true),
   instead of a single role.
5. **Ground condition.** `ParameterSpec.ground_condition` (moving, fixed, unknown, not applicable) is required and must be
   allowed by the provenance class. `ProvenanceRecord` gains optional `ground_condition` and `final_host` (ADR-0016).
6. **Grades.** `AttributionRecord`, `FixCard` and `ParetoReport` carry `data_tier` and `synthetic`. Every graded product,
   including `StreamOutput`, `EventRecord`, `KinematicPosteriorSpec` and `LocalizationPosterior`, checks its grade against
   its tier, and synthetic data is capped at grade B.
7. **Clearance.** `EventRecord.min_plank_clearance` uses the `plank_bottom` datum; `plank_clearance` propagates the prior
   σ of the new-plank thickness.
8. **New exported schemas:** `ScenarioConfig`, `ProvenanceRecord`, `CircularityRegistry`, `KBFactRegistry` and
   `LocalizationPosterior` (σ_s and multimodal support), plus reserved stubs `StreamState` and `PosteriorStore` (M4) and
   `SynthWorld` (M3) that accept only identity fields and `reserved = true`.
9. **Rename.** `ChannelSpec.nyquist_hz` becomes `nominal_nyquist_hz` (informational); measured cadence is optional in
   `StreamFrameSpec.source_cadence`.
10. **Frozen scope** is exactly what the manifest hashes. It includes these additions beyond D6 reported by the contracts
    lane: the synthetic cap on the four extra graded products, `ParameterSpec.station`, `StreamFrameSpec.source_cadence`, a
    nullable `regulation_date` for reference packs, the registry rule that 2D evidence has no wildcard or loop-width pack
    consumer (ADR-0007), and the KB fact topic-consistency rule.

## Consequences

- A validator change is now a contract change: new version, regenerated manifest and orchestrator review.
- 1.1.0 breaks the 1.0.0 payload shape despite the minor bump (D6). Payloads stamped 1.0.0 pass the version check but fail
  field validation with explicit migration messages, so consumers must not infer compatibility from the version alone.
- All packs were migrated (contract 1.1.0, pack version 0.2.0). The GP2 reference pack places X_F as a placeholder because
  it converts no FIA coordinate. The F1 bench packs cite ADR-0015 for their X_F placement, although ADR-0015 was written for
  F2/F3; its scope is an open follow-up for the orchestrator (`docs/adr/README.md`).
- Grade A is unreachable for synthetic outputs by construction, so the grade-B kerb-advice gate (G8) acts on tier-capped
  grades.
- `ScenarioConfig` has no conditioning field, so the 16/22 mm scenario reports its stalled-at-rest fraction instead of
  conditioning on it (ADR-0018).
- The gate runner (`validation/gates/`, orchestrator) must call the manifest check at G1.

## Alternatives considered

- Hash only the schemas (1.0.0): rejected (review finding 9).
- Express validators as JSON-Schema conditionals: not pursued; cross-field rules such as prior σ comparisons and tier caps
  have no faithful schema form, while hashing the sources is exact.
- Version 2.0.0: not adopted; decision D6 fixed 1.1.0, and migration messages cover the break.
- Keep XR = XF − wheelbase as a validator: rejected; it would turn the ADR-0015 assumption into a law.
- Cap synthetic grades only on the three decision products named in D6: rejected; a synthetic A-graded event could then
  feed them.

## Evidence / KB ids

- `contracts/MANIFEST.json`: `contract_version` 1.1.0, `frozen_milestone` M1, 22 schemas (bundle SHA-256 `97bcee01…`),
  23 source files (sources bundle SHA-256 `58ea8fa5…`), normalization CRLF->LF. `uv run python -m adtfs.contracts.export
  --check` reported "in sync" on 2026-09-16.
- `validation/reports/audit_packs.json` (generated 2026-09-16T17:13:02Z, contract 1.1.0): position parameters F2 9
  (X_F, X_R and 7 holes), F3 4 (X_F and 3 holes), F1 2022 and F1 2023+ 1 each, all `estimated` with σ 0.05 m and
  `adr_refs` ADR-0015; GP2 1 (placeholder). `xr_is_xf_minus_wheelbase` applies to F2 only and passes (residual 0.0 m,
  σ 0.0707 m). Wear-measurement holes F2 7 of 7, F3 3 of 3; P(all holes on the plank) 1.0 for F2 and F3 (10⁶ draws).
  Ground condition on every counted F2 parameter (fixed 2, moving 7, unknown 4, not applicable 124).
- `validation/reports/audit_fastf1.json`, `stream_frame_conformance`: 160 frames against contract 1.1.0, 0 with problems.
- KB `vehicle-03` (plank thickness and designated holes), `vehicle-05` (F2 wheelbase), `aero-13` (unverifiable),
  `src-aero-18` (unchecked).

## Revisit trigger

- `SynthWorld` (M3) or `StreamState` and `PosteriorStore` (M4) become real models: a new contract version.
- A team export or a Dallara manual changes `ChannelMap`, plank or datum definitions (ADR-0015).
- A validator defect found by reviewers or bug hunters.
