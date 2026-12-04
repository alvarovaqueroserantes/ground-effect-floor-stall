# ground-effect-floor-stall-problem-statement

**AD-TFS PRISM-ROM** — probabilistic ride-height inference and transient floor-stall mechanics for ground-effect
single-seaters (Dallara F2 2024 / F3 2025 primary packs).

> Status: milestone **M1 close-out in progress**. Clean IMM latency evidence, a fresh G1 run and the round-2 review remain before M1 can be declared complete; see `docs/roadmap.md` for the milestone plan and validation gates.

Full project documentation and the current handoff are maintained in the shared Obsidian vault under `Proyectos/ground-effect-floor-stall-problem-statement-main/`.

## What this project does

Given race telemetry (public F1 feeds at ~3.7 Hz as a proxy, or post-session team logger exports), AD-TFS:

1. reconstructs virtual front/rear ride heights and floor gaps without ride-height sensors, as calibrated posteriors;
2. tracks a stochastic hybrid floor-attachment state with memory (separate stall and re-attachment thresholds, in-band
   collapse hazard, convective lag);
3. enforces physical invariants by construction (bounded states, stall never increases downforce, discrete mass-flux and
   energy identities of the reduced-order model);
4. detects, localizes and explains floor-stall and bottoming events (kerbs, bumps, compressions, braking dive) with causal
   attribution and minimal setup "fix cards";
5. runs a deterministic sub-millisecond per-tick replay kernel and offline GPU smoothing, calibration and setup analysis.

Every output carries an **evidence grade** (A lasers, B logger channels, C public kinematics, D F2/F3 prior-predictive).

## Honest scope

- There is no public F2/F3 telemetry or ride-height data; F2/F3 stall outputs remain grade D until team logs exist.
- Public F1 feeds run at ~3.7 Hz with no accelerations or ride heights; content above ~1.85 Hz is model-generated.
- The problem-statement figures (16 mm stall / 22 mm re-attachment, 30 % downforce loss) are unverified scenario values.

## Repository map

| Path | Content |
|---|---|
| `instructions.md`, `sources.md` | Original problem statement and curated sources (user inputs, unchanged) |
| `docs/architecture.md` | Final architecture (design panel revision 2 + lead-engineer overrides) |
| `docs/equations.md` | Math core |
| `docs/validation_gates.md` | Acceptance gates G0–G12, ablations, OOD suite |
| `docs/roadmap.md` | Milestones M0–M12 and multi-agent execution protocol |
| `docs/knowledge_base.md` | Verified research knowledge base (fact ids cited across the code) |
| `docs/data_sources.md` | Allowed data sources, licences and sizes |
| `docs/adr/` | Architecture decision records |
| `src/adtfs/` | Python package |
| `tools/ingest_fastf1/` | Isolated FastF1 ingestion project (pandas < 3) |
| `validation/` | Gate runner, gate scripts and JSON reports |

## Quick start (Windows, Python 3.13, uv)

```powershell
uv sync --all-groups
uv run pytest -m "not gpu and not slow and not data and not cfd"
uv run python -m validation.run_gates --milestone 0
```

This repository is private. Under the owner's standing authorization, scoped task checkpoints are committed and pushed
after validation; incomplete work is labelled WIP. Verify the active GitHub account before every remote operation; see
`CLAUDE.md` and ADR-0020.
