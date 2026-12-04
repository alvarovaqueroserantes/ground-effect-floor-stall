# Architecture decision records (ADRs)

This directory records the irreversible or contested decisions of AD-TFS PRISM-ROM, one decision per file. The format
and process are defined in [ADR-0000](0000-record-architecture-decisions.md). The directory is owned by the orchestrator
(`CLAUDE.md` ownership map).

Sources for the initial set: `docs/architecture.md` (key decisions in §5, mandate answers, revision notes and the
lead-engineer overrides, which take precedence), `docs/equations.md`, `docs/validation_gates.md`, `docs/roadmap.md`,
`docs/data_sources.md`, `docs/knowledge_base.md` (fact ids) and the design-panel record `docs/planning/design_panel.md`.

## Index

| ADR | Decision | Status | architecture.md §5 item | Main gates |
|---|---|---|---|---|
| [0000](0000-record-architecture-decisions.md) | Record architecture decisions (template and process) | Accepted (M0) | — | — |
| [0001](0001-streaming-shared-covariance-imm.md) | Streaming shared-covariance IMM with mode offsets; M=8 IMM offline | Accepted (M0) | 1 | G1, G4, G10 |
| [0002](0002-single-gonzalez-discrete-gradient-integrator.md) | One Gonzalez discrete-gradient integrator online and offline; implicit aero coupling | Accepted (M0) | 2, 3 | G-inv, G3 |
| [0003](0003-downforce-linear-in-attachment-per-mode-path.md) | Downforce linear in attachment X within each mode path; never mean-field | Accepted (M0) | 4 | G-inv, G7 |
| [0004](0004-hazard-structure-intrinsic-plus-residual-rice.md) | Bounded in-band intrinsic hazard + residual Rice term; explicit kerb/bump/packer inputs | Accepted (M0) | 5 | G4, G6, G7 |
| [0005](0005-pressure-sees-all-flux.md) | Pressure from full station flux u = Q/A, incl. squeeze and edge flux | Accepted (M0) | — (Q3, revision notes) | G-inv, G3 |
| [0006](0006-stall-coordinate-and-rake-sign-by-evidence.md) | Stall coordinate, rake sign and loop existence by evidence; GP2 map diagnostic only | Accepted (M0) | 6 | G3, G6 |
| [0007](0007-cfd-off-critical-path-and-3d-only-loop-width.md) | CFD off the critical path; only qualified 3D evidence updates a canonical-body loop width | Accepted (M0) | 7 | G5, G6 |
| [0008](0008-reduced-inverse-crime-validation.md) | Reduced inverse-crime validation standard | Accepted (M0) | 8 | G4, G6–G9 |
| [0009](0009-environments-and-excluded-tools.md) | Isolated environments, file-exchange boundaries, no `.pkl` loading, excluded tools | Accepted (M0) | 9 (with override 4) | G0, G1 |
| [0010](0010-cuda-amp-vs-cpu-streaming-by-measurement.md) | CUDA + bf16 autocast for learned components; streaming device by measurement (M1 input: no accepted GPU streaming measurement yet) | Accepted; device choice pending M10 measurement; Amendment 1 (M1 input note, 2026-09-16) | 10 (with override 6) | G1, G10 |
| [0011](0011-local-git-push-disabled.md) | Local git on origin/main; push disabled by construction; user inputs byte-identical | Superseded by ADR-0019 (2026-09-16) | 11 (with overrides 1, 3, 5) | G0, G12 |
| [0012](0012-g1-completeness-definition.md) | G1 completeness against the shared feed-timestamp grid; interval-based counts and gap coverage are diagnostics | Accepted (M1); Amendment 1 (2026-09-16, decision D2) | — | G1 |
| [0013](0013-acgym-ride-height-channels-simulator-truth.md) | AC-gym ride-height channels: datum-free simulator data for the Q1 chain only; BRN/RBR development, MNZ validation; residual-only scoring and correlated evidence | Accepted (M1); Amendment 1 (2026-09-16, decision D9) | — | G2, G4 |
| [0014](0014-cfd-engine-native-warp-xlb-jax-excluded.md) | Native Warp LBM primary (smoke-tested, not validated before G5); XLB-Warp cross-check; XLB-JAX excluded until repeatable | Accepted (M1); Amendment 1 (2026-09-16, decision D11) | amends 9 | G1, G5 |
| [0015](0015-fia-longitudinal-datum-assumption.md) | Provisional X_F/X_R datum origins at the axle centrelines (±50 mm prior) | Accepted (M1), provisional | — | G7, G8 |
| [0016](0016-data-steward-decisions-m1.md) | Data-steward decisions at M1: redirect-only CDN host, promoter results PDFs, first-party caches, licence-register completeness, evidence registry | Accepted (M1) | — | G1 |
| [0017](0017-contracts-1-1-0-freeze-scope.md) | Contracts 1.1.0 frozen at M1 with validator sources hashed; datum priors, ground condition, tier-capped grades | Accepted (M1) | — (implements 12 with ADR-0015) | G1, G7, G8, G11 |
| [0018](0018-floor-state-prior-constraints-and-identifiability.md) | Floor attached at the reference attitude by construction; T1 model-class selection needs joint gap estimation and filtering likelihoods | Accepted (M1) | refines 5, 6 | G1, G4, G6, G7 |
| [0019](0019-push-policy-enabled.md) | Push enabled; its per-push authorization rule is superseded by ADR-0020 | Accepted (M1); partially superseded (2026-09-25) | supersedes 11 | G0 |
| [0020](0020-automatic-checkpoint-sync.md) | Standing owner authorization to commit and push scoped task checkpoints; WIP checkpoints remain explicit | Accepted (2026-09-25) | — | — |

## Numbering note

`docs/architecture.md` §5 numbers its decisions 1–12, and `docs/equations.md` cites them as "ADR n" (for example
"converted per ADR 12"). Files in this directory use four-digit ids `ADR-NNNN`, following the approved plan's list of
key ADRs. The two schemes coincide for items 1, 2 and 6–11; architecture item 3 (aero coupling) is recorded inside
ADR-0002, architecture items 4 and 5 are ADR-0003 and ADR-0004, and ADR-0005 has no architecture item of its own.

## Decisions not yet recorded as standalone ADRs

- **Coordinates and datum** (architecture §5 item 12): FIA frame converted to ISO 8855 by x = x₀ − X, y = −Y, z = Z;
  every pack coordinate stores its datum. Currently specified in `docs/architecture.md` §5, `docs/equations.md` §0 and
  `CLAUDE.md` "Physics and modelling conventions".
- **"Heave spring" mapping** (override 7): spring/torsion-bar rate plus packer/bump-rubber gap, pending confirmation
  against the Dallara user manuals.

## ADRs anticipated by the plan

- **RM4 fallback**, if the G1 shared-covariance IMM spike misses p99 ≤ 250 µs pinned (`docs/validation_gates.md` G1).
- ~~**AssettoCorsaGym synthetic fallback**~~ not needed: the M1 channel audit recommends proceeding (ADR-0013
  Amendment 1).
- **Canonical-body → F2/F3 transfer** of loop evidence at M6; the default is no transfer (ADR-0007).
- **Waiver ADRs** for gates still failing after 3 fix rounds, reviewed by the critics and shown to the user
  (`docs/roadmap.md`).
- **ADR-0010 amendment** with the M10 G10 measurements and the adopted streaming device (the M1 input note is
  Amendment 1).
- **G6 waiver ADR** at M6 if T1 model-class recovery stays below 90 % after 3 fix rounds (ADR-0018).

## Open follow-ups raised while writing these ADRs

- Resolved at M1 close-out: sandboxed `.pkl` handling is no longer described in `docs/data_sources.md` "Rules" (data
  steward), the G1 row of `docs/validation_gates.md`, or the M1 row, data steward role and "Safety rails" of
  `docs/roadmap.md`. The verbatim `docs/architecture.md` text is flagged by its M1 status notes (ADR-0009).
- Resolved at the M0 commit: `.gitattributes` lists `instructions.md -text` and `sources.md -text`, and G0 checks them
  (`input_attributes`) together with a repository-root allowlist (`root_hygiene`).
- The G0 row in `docs/validation_gates.md` does not yet check the `.claude/settings.json` deny rule that the approved
  plan lists for G0 (ADR-0011).
- The in-band factor B in the hazard λ_AS is not defined explicitly in `docs/equations.md` §5 (ADR-0004).

## Open follow-ups raised at M1 close-out (2026-09-16)

- **Amendment practice.** ADR-0000 decision 3 reserves dated amendments for results named as pending. ADR-0012, ADR-0013
  and ADR-0014 were nevertheless amended, not superseded, because orchestrator decisions D2, D9 and D11 asked for
  amendments; superseded statements are marked in place. The orchestrator may confirm this practice in ADR-0000.
- **ADR-0015 scope.** The F1 bench packs cite ADR-0015 for their X_F placement, although the ADR covers F2/F3 only
  (ADR-0017 consequences).
- **G4 residual scoring.** After the geometric map, AC-gym ride-height residuals are small (ADR-0013 Amendment 1). How
  residual skill is reported is fixed at the M4 gate freeze, without lowering G4.
- **G6 wording.** Pooled or per in-set class recovery is fixed at the M6 gate freeze; the M1 spike fails both readings
  at T1 (ADR-0018).
- **Pending M1 lane work that these ADRs depend on:** the circularity consumers of the renamed stall-threshold margins
  (the pack audit reports 5 issues); the licence inventory re-run after the `final_host` backfill (ADR-0016); the IMM
  latency re-run in an exclusive window (ADR-0010 Amendment 1); the OpenFOAM re-run once Docker Desktop starts
  (ADR-0014 Amendment 1); removal of the five F3 PDFs from the Recycle Bin (ADR-0016); stray zero-byte files at the
  repository root (G0 `root_hygiene`).
