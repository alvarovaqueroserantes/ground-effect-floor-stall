---
title: "Can ride-height error hide floor-stall memory?"
author: "Álvaro Vaquero Serantes"
type: research-note
date: 2026-12-07
status: synthetic-only
code_revision: 5e75c187ff3ab389d1733ab8879eb96a1e4c1533
report: ../../validation/reports/spike_model_class_recovery.json
---

# Can ride-height error hide floor-stall memory?

## A synthetic model-recovery study

**Álvaro Vaquero Serantes** · Ground-Effect Floor Stall / AD-TFS PRISM-ROM · 7 December 2026

> **Scope:** This study uses synthetic truth worlds only. It contains no real-car, team or public telemetry and is not evidence that a floor-stall event has been detected on track.

## Abstract

Can three candidate models of underfloor attachment memory be distinguished when ride height is observed with noise and bias? This note reports a seeded synthetic recovery experiment in which lag-only, relay-with-hazard and Preisach-bank models each generated 100 records per observation tier. With a 1 kHz, low-noise T2-like observation, BIC selected the generating class in 300/300 cases. With a 200 Hz T1-like observation and a simulated slowly varying ride-height bias, recovery was 262/300 (87.3%; Wilson 95% CI 83.1-90.6), below the project's 90% target by point estimate. In a paired T1 sensitivity with that bias removed, recovery was 291/300 (97.0%; 94.4-98.4). The largest T1 confusion was relay-with-hazard truth selected as Preisach (26/100 cases). These results describe identifiability under the experiment's assumptions; they do not validate the candidate physics or demonstrate real-vehicle inference.

**Keywords:** ground effect; diffuser; hysteresis; system identification; synthetic recovery; measurement bias

## 1. Question

Ground-effect experiments on generic diffuser-equipped bluff bodies report ride-height-dependent force changes, separation and, for selected geometries, hysteresis [1, 2]. Those experiments motivate candidate floor-state models; they do not establish which model describes a particular racing car.

This study isolates a narrower question: **under a controlled synthetic experiment, how often does model selection recover the class that generated the load and gap records as ride-height observations become noisier and biased?** The experiment does not use a race lap or direct ride-height measurement from a vehicle.

## 2. Candidate models and fitting

Three model classes were compared:

1. **GK-like lag:** a smooth rate-dependent attachment response without a static hysteresis loop.
2. **Relay, lag and hazard:** separate stall and re-attachment thresholds, direction-dependent lag and an in-band transition hazard.
3. **Preisach bank and lag:** a weighted set of 12 relays with dispersed thresholds and a lag response.

Truth equations and fitted candidates are not identical, reducing direct inverse crime. All candidate classes use the same open-loop Gaussian profile-likelihood procedure and balanced optimization budget. BIC ranks fits on each training record; an independent speed realization is also recorded for a secondary held-out check. This report's headline recovery metric is BIC selection of the generating class.

## 3. Synthetic experiment

Each of the three truth classes generated 100 worlds. Every world was observed at all three tiers, giving 300 paired records per tier and 900 class-tier selections overall. The excitation combined slow and faster up/down gap sweeps, heave bursts, short kerb-like dips and in-band holds approached from both directions. Truth integration used a 2 kHz time step; training and held-out records used independent speed draws.

| Tier | Sampling | Synthetic gap observation | Load noise | Purpose |
|---|---:|---|---:|---|
| T2 | 1 kHz | 0.1 mm white noise; includes roughness; no bias | 1% | Higher-information reference |
| T1 | 200 Hz | 0.3 mm white noise plus 0.8 mm OU bias with 2 s correlation; misses roughness | 3% | Degraded observation |
| T1_nobias | 200 Hz | Paired T1 stream with the OU bias removed | 3% | Bias sensitivity |

The T1_nobias comparison reuses T1 white-gap noise, load noise and optimizer streams; only the OU bias is removed. This estimates sensitivity within this synthetic design, not a general causal effect in real telemetry.

## 4. Results

### Overall recovery

| Tier | Correct BIC selections | Recovery | Wilson 95% CI | Median gap RMS error |
|---|---:|---:|---:|---:|
| T2 | 300 / 300 | 100.0% | 98.7-100.0% | 0.100 mm |
| T1 | 262 / 300 | 87.3% | 83.1-90.6% | 0.884 mm |
| T1_nobias | 291 / 300 | 97.0% | 94.4-98.4% | 0.390 mm |

The T1 point estimate is below the project's 90% recovery target; its interval extends slightly above that threshold. Class-level recovery was:

| Truth class | T2 | T1 | T1_nobias |
|---|---:|---:|---:|
| GK-like lag | 100 / 100 | 94 / 100 | 100 / 100 |
| Relay, lag and hazard | 100 / 100 | 71 / 100 | 91 / 100 |
| Preisach bank and lag | 100 / 100 | 97 / 100 | 100 / 100 |

### T1 confusion matrix

Rows are the generating class; columns are the class selected by BIC. Each row has 100 synthetic records.

| Truth \ Selected | GK-like lag | Relay, lag and hazard | Preisach bank |
|---|---:|---:|---:|
| GK-like lag | 94 | 1 | 5 |
| Relay, lag and hazard | 3 | 71 | 26 |
| Preisach bank | 0 | 3 | 97 |

The main confusion is relay-with-hazard truth selected as Preisach (26/100). This identifies a difficult boundary for these candidate classes under T1-like noise; it does not show that either fitted class is the true physical law.

### Paired bias sensitivity

Across the 300 paired T1/T1_nobias records, 41 BIC selections changed. Of these, 35 were correct only without the simulated OU bias and 6 were correct only with it. The exact two-sided McNemar test gives *p* = 4.87e-6. This is evidence of sensitivity to the specified bias in this benchmark, not an estimate of field performance.

## 5. Interpretation and limits

The central result is narrow: **in the designed worlds and with the stated fitting procedure, the slowly varying gap bias coincides with poorer recovery of the relay-with-hazard class and lower pooled recovery at T1.** The paired ablation makes this sensitivity visible because other random streams are held fixed.

The study does not show that a real vehicle stalled, that its ride height can be inferred accurately, or that any of these three models is the correct physical law. It does not validate AD-TFS aerodynamic closure, stall thresholds, force loss, or event attribution. The experiment is in-set: every truth belongs to one of the three tested classes. BIC uses an open-loop Gaussian likelihood and its residual assumptions are imperfect; future work should evaluate latent ride-height uncertainty, out-of-family truths and proper held-out predictive scores.

Public telemetry context also matters. OpenF1 documents car-data samples at about 3.7 Hz with fields including speed, RPM, gear, throttle, brake and DRS [3]. This study used none of those data, the T1 tier is a synthetic 200 Hz assumption, and the documented endpoint is not a direct ride-height measurement.

## 6. Reproducibility

The report was generated from public code revision [`5e75c187ff3ab389d1733ab8879eb96a1e4c1533`](https://github.com/alvarovaqueroserantes/ground-effect-floor-stall/commit/5e75c187ff3ab389d1733ab8879eb96a1e4c1533). Its source manifest records `git_dirty: false`; the source and lockfile hashes were checked against that clean worktree. The report SHA-256 is `04b72cc576bbb6e61fcdd14147fc660a34eba38590185126406c906d38a9ed9a`.

Run from the repository root with Python 3.13 and the locked environment:

```bash
uv run python spikes/identifiability/run_model_class_recovery.py \
  --replicates 100 --tiers T2,T1,T1_nobias --workers 8
```

The summarized report is [`validation/reports/spike_model_class_recovery.json`](../../validation/reports/spike_model_class_recovery.json). Full per-replicate records are written outside Git under `ADTFS_DATA_ROOT`; the report stores a portable relative path, SHA-256 and count. The sidecar is intentionally not redistributed. The report was successfully resummarized from that sidecar on the same code revision, returning the same recovery metrics.

The initial sanitized public snapshot did not include the report JSON. Six source SHA-256 values differed from the historical local copy because of CRLF/LF differences; all seven recovery source files matched after newline normalization before the relative-path fix. The replay now has an explicit, clean public code revision and a machine-readable report.

## References

1. A. Ruhrmann and X. Zhang, “Influence of diffuser angle on a bluff body in ground effect,” *Journal of Fluids Engineering*, 125(2), 332-338, 2003. [doi:10.1115/1.1537252](https://doi.org/10.1115/1.1537252). The generic wind-tunnel model showed a hysteresis region for selected diffuser angles; this does not establish AD-TFS parameters.
2. A. E. Senior and X. Zhang, “The force and pressure of a diffuser-equipped bluff body in ground effect,” *Journal of Fluids Engineering*, 123(1), 105-111, 2001. [doi:10.1115/1.1340637](https://doi.org/10.1115/1.1340637).
3. OpenF1, [API documentation: car data](https://openf1.org/docs/). Accessed 7 December 2026.

---

**Research status:** exploratory computational note; not peer reviewed. Results are synthetic and do not support claims about real-car performance.
