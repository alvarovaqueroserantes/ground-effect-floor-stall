# Ground-Effect Floor Stall

> Probabilistic ride-height inference and transient floor-stall mechanics for ground-effect race cars, from sparse telemetry.

![domain](https://img.shields.io/badge/domain-Physics-0A66C2)
![status](https://img.shields.io/badge/status-portfolio-555)
![license](https://img.shields.io/badge/license-MIT-blue)

**Domain:** Physics · Scientific ML · Motorsport  ·  **Topics:** `physics` `scientific-ml` `bayesian-inference` `aerodynamics` `motorsport`

---

## 1. Problem

Ground-effect cars lose downforce abruptly when the floor stalls near the track, but ride height is rarely measured and public telemetry is sparse (~3.7 Hz).

## 2. Approach

A reduced-order model with physical invariants enforced by construction, combined with Bayesian state estimation: reconstruct front/rear ride height and floor gap as calibrated posteriors, track a hybrid attached/stalled state with hysteresis, and attribute events (kerbs, bumps, braking dive) with causal explanations. Every output carries an evidence grade.

## 3. Architecture

```mermaid
flowchart LR
  T[Telemetry: public feeds or logger exports] --> E[Ride-height posterior inference]
  E --> H[Hybrid floor-attachment state: stall / re-attach hysteresis]
  H --> ROM[Reduced-order aero model with invariants]
  ROM --> D[Event detection + causal attribution]
  D --> F[Setup fix cards]
  ROM --> K[Sub-ms replay kernel / GPU smoothing]
```

## 4. Key capabilities

- Ride-height reconstruction without ride-height sensors
- Stochastic hybrid stall state with memory
- Physics invariants (bounded states, stall never adds downforce, mass/energy identities)
- Deterministic sub-millisecond per-tick replay
- Evidence grades A–D on every output
- Benchmarks and validation suites

## 5. Tech stack

Python · NumPy/SciPy · JAX/GPU smoothing · uv

## 6. Quickstart

```bash
uv sync
uv run pytest
uv run adtfs --help
```

## 7. Project structure

| Path | Purpose |
|---|---|
| `src/` | Models, estimators, kernels |
| `configs/` | Car packs and scenarios |
| `validation/, benchmarks/` | Validation and performance |
| `contracts/` | Interface contracts |
| `docs/` | Roadmap and theory |
| `tests/` | Tests |

## 8. Design decisions

- Honest scope: outputs without real team data stay grade D.
- Invariants by construction rather than by penalty.

## 9. Status & data policy

Milestone 1 close-out. Scenario figures are unverified assumptions, documented as such.

## 10. Research note

- [Synthetic model-recovery note](docs/research/floor_stall_model_recovery.md)
- [Paper PDF](docs/research/floor_stall_model_recovery.pdf)
- [Machine-readable report](validation/reports/spike_model_class_recovery.json)

This repository is **data-agnostic**: it contains no client data, personal data, credentials or proprietary
datasets. Inputs are supplied by the user at runtime and are never committed.

## 11. Author & license

Built by **[Álvaro Vaquero Serantes](https://github.com/alvarovaqueroserantes)** — physicist turned AI solutions
engineer (AI FDE · AI Engineer · AI Solutions Architect).

License: MIT. Detailed legacy documentation: [`docs/overview.md`](docs/overview.md).
