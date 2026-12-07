# Audit: identifiability spikes (M1, lane `identifiability`)

- **History and current public state:** original M1 audit dated 2026-09-16. On 2026-12-07, the model-class recovery
  study was re-run from the public repository after the initial sanitized snapshot (`ebceaab`) was found to omit its
  machine-readable report.
- **Gate context:** the roadmap lists a "model-class recovery prototype" and a "GPS-free localization prototype" among the
  M1 spikes (`docs/roadmap.md`). They de-risk G6 (model-class recovery at T2/T1) and the GPS-free part of G2
  (`docs/validation_gates.md`). Neither spike is a gate run. The recovery result is below the project's 90% G6 target
  at T1-like conditions; it does not claim G6 passes.
- **Evidence:** synthetic truth worlds only. No real, public or team telemetry was used in the recovery experiment.
  Its machine-readable results are in `validation/reports/spike_model_class_recovery.json`. The GPS-free localization
  numbers later in this audit are historical results from the 2026-09-16 private run; that run's JSON is not present
  in this public snapshot and those numbers were not revalidated on 2026-12-07.
- **Recovery provenance:** the report's `source_manifest` pins the generating script and every loaded `idspike` module,
  `uv.lock`, interpreter and package versions. Its code revision is `5e75c187ff3ab389d1733ab8879eb96a1e4c1533`,
  `git_dirty` is false, and all seven source hashes and the lock hash were verified against the worktree. The report's
  SHA-256 is `04b72cc576bbb6e61fcdd14147fc660a34eba38590185126406c906d38a9ed9a`; the combined source-manifest hash is
  `9c149a3bf9334fc118c87250d2b7d0b1a92440b614311276008294b866ced7dd`.
- **Historical hash reconciliation:** the six raw source-hash differences noted against the private copy came from
  CRLF/LF line endings; after newline normalization, all seven source files had identical content before the portability
  fix below. The initial public report also lacked its JSON artifact. The result was therefore rerun and is now tied to
  the clean public code revision above.
- **Portable replicate reference:** the report stores a path relative to `ADTFS_DATA_ROOT`, plus the sidecar SHA-256 and
  record count. Full per-replicate records remain outside Git under the repository's existing data policy. Resummarizing
  the committed report from that sidecar succeeded and reproduced the same metrics; no absolute Windows user path is
  present in the published JSON.
- **Runtime:** recovery run took 849.8 s with 8 CPU workers and no GPU. Environment: Windows 11, Python 3.13.5,
  NumPy 2.5.3, SciPy 1.18.1, Numba 0.67.0, llvmlite 0.49.0 and uv 0.12.13.

## What changed and why

| Review finding | Problem | Change |
|---|---|---|
| 13 (major) | The relay candidate was scored by a closed-loop two-mode filter that re-synchronized its mode with the observed load at every sample. GK and Preisach were scored open-loop. Cross seeding and start counts favoured the relay | **Every class is now scored with the same open-loop Gaussian profile likelihood**; the relay uses its mean-field E[X]. Start budgets are symmetric: every class gets a blind first pass (4 starts), then a refinement pass with 5 starts (its own optimum plus 2 seeds from each other class). A 16-point Latin-hypercube top-up keeps the count at 5 when seeds coincide. Each class has its own random stream. The report adds per-class precision and full confusion matrices. The relay filter survives only as a diagnostic |
| 44 | The reports could not be tied to code; the recovery study was not re-run after edits; `design.filter` showed the pre-calibration γ | Both spikes were re-run with the final code, and both reports carry source manifests. `design.filter` now holds `base_spec` and the `evaluated_specs` actually used |
| 45 | T1_nobias used new noise and optimizer streams, so it was not paired | The OU gap bias now has its own child stream. T1_nobias reuses the T1 white gap noise, load noise and optimizer streams. The per-replicate causal tag was removed and replaced by an exact McNemar test |
| 46 | q_ds was calibrated at the edge of an unbracketed grid; calibration and evaluation shared one track and the exact curvature map | Calibration uses a bracketed log-space root search with grid extension. Per-variant brackets and between-drive intervals are reported. Evaluation adds a held-out layout B and maps built from noisy laps |
| 47 | Unknown-start convergence came from one fixed start position and was bimodal | 60 stratified random start positions per configuration. The report gives the distribution, P(converged by t), the worst sector and the corner/straight split. The fixed start is kept as one stratum |

The recovery study uses **N = 100 per truth class per tier**, the G6 sample size. The public rerun used the same
seeded truth program and fitting design; its exact environment and per-replicate outputs are represented by the
machine-readable report and external sidecar reference below.

## Summary

| Spike | Result |
|---|---|
| 1. Model-class recovery, hybrid floor state (`docs/equations.md` §5), like-for-like open-loop scoring, N = 100 per class and tier | **T2-like:** BIC recovered 300/300 (100.0 %, Wilson 95 % [98.7, 100.0]). **T1-like** (200 Hz, estimated gap, 0.884 mm median RMS gap error): 262/300 (87.3 %, [83.1, 90.6]), below the 90 % G6 target. Recall was GK 94, relay 71 and Preisach 97 (out of 100); the dominant error was relay → Preisach (26/100). **Paired T1_nobias:** 291/300 (97.0 %, [94.4, 98.4]). The paired comparison changed 41 selections: 35 were correct only without the simulated OU gap bias and 6 only with it (exact McNemar p = 4.87e-6) |
| 2. GPS-free localization (`docs/equations.md` §1), **historical; not reproduced in the public rerun** | The 2026-09-16 audit reported calibration and evaluation results, including the held-out layout B/laps-map coverage of 0.829. Its referenced JSON is absent from the sanitized public snapshot, so these localization figures remain historical context and are not independently tied to the current public revision |

## 1. Model-class recovery for the floor-attachment state

### 1.1 Question and design

Can the stall-memory class be told apart from load and gap records? The three candidates are lag-only
Goman-Khrabrov-like, relay + convective lag + in-band intrinsic hazard, and spanwise Preisach bank + lag. The literature
motivates the classes but cannot choose between them:

- GK loops are rate-only (`hysteresis-01`, `hysteresis-03`, `src-solvers-19`);
- the 17° diffuser loop is quasi-static, with an unstable upper branch (`hysteresis-05`, `aero-03`);
- a Preisach bank represents partial or spanwise stall (`hysteresis-13`, `src-aero-04`).

**Truth classes.** Parameters are drawn per replicate; the spike priors are listed in the report
`design.truth_classes`. The priors are unchanged from the superseded report.

- **GK lag:**
  - τ₁ dX/dt + X = Φ((h − τ₂ dh/dt − h_c)/σ_w), with a Gaussian-CDF static curve;
  - τ = c L_f/U with c₁ ∈ U(1, 8) and c₂ ∈ U(0.5, 8).
- **Relay + lag + hazard:**
  - hard thresholds h_s and h_r = h_s + Δ, with Δ ∈ U(3, 8) mm;
  - direction-dependent lag τ_att ≥ τ_sep, c ∈ [1, 8] (`docs/equations.md` §5);
  - in-band A→S hazard λ₀ = c₀ κ_env U/L_f, with c₀ ~ logU(1e-4, 0.1) and κ_env ~ logU(1, 100) (ADR-0004);
  - unknown in-band history starts on the low branch.
- **Preisach + lag:** 12 hard relays with random spanwise thresholds (spread U(0.8, 3.0) mm), jittered widths and
  Dirichlet weights, followed by the lag.
- **Shared by all classes:**
  - L_f ∈ U(0.5, 1.5) m (`docs/equations.md` §0);
  - stall loss U(0.10, 0.40) (`aero-20`);
  - load per branch linear in the gap, C = C_S + X (C_A − C_S), monotone in X (ADR-0003);
  - independent speeds U(45, 75) m/s for the training and held-out records;
  - truth integrated at 2 kHz.

**Candidates.** Each is structurally different from its truth, which reduces inverse crime (ADR-0008). The branch map
(4 coefficients) and the noise standard deviation are profiled out.

| Candidate | Structure | Scored by | k (BIC) |
|---|---|---|---|
| GK lag | Logistic static curve | open-loop Gaussian profile likelihood | 9 |
| Relay + lag + hazard | Soft switching λ_sw S((h_s − h)/w_s) with λ_sw = 500 1/s, as in `docs/equations.md` §5, plus in-band hazard | the same likelihood, on the mean-field expected attachment E[X] | 10 |
| Preisach + lag | 12 equal-weight mean-field soft relays at normal quantiles | the same likelihood | 10 |

**Diagnostic, never used for selection:** at the fitted relay optimum the report also stores the relay likelihood from
the superseded closed-loop two-mode filter, with up to 40 EM iterations, so the size of the old asymmetry is on record.

**Excitation program.** One realization lasts 69.6-78.8 s (5-95 % quantiles, report
`prior_predictive.record_duration_s_quantiles`):

- slow (~3 mm/s) and medium (~8 mm/s) up/down sweeps over 6-34 mm;
- 9 mm heave bursts at reduced frequency k = π f L_nom/U ∈ {0.02, 0.1, 0.3}, plus a 3 mm burst for minor loops;
- six kerb-like dips, 6-14 mm deep and 30-80 ms long;
- holds at three in-band levels, each approached both from above and from below after a dip;
- smooth road roughness under the floor, sd 0.25 mm (low class A scale, `track-17`).

The held-out record is an independent realization at an independent speed.

**Observation tiers.** These are spike assumptions, not sourced constants. Noise streams are keyed by the tier's
`noise_stream`. T1 and T1_nobias therefore share every draw except the OU bias, which has its own child stream. A unit
test checks that the load records are identical and that the gap records differ only by a slow OU series.

| Tier | Rate | Gap | Load noise | Realized gap error RMS (p5 / p50 / p95) |
|---|---|---|---|---|
| T2-like | 1 kHz (the quasi-static tunnel protocol of `src-aero-10` also samples force at 1 kHz) | measured, white 0.1 mm | 1 % of C_A0 | 0.100 / 0.100 / 0.100 mm |
| T1-like | 200 Hz | estimated: misses the roughness, OU bias 0.8 mm (2 s), white 0.3 mm | 3 % | 0.765 / 0.884 / 1.015 mm (inside the G4 T1 ride-height limit of 1.5 mm) |
| T1_nobias (paired) | 200 Hz | the T1 record without the OU bias | 3 %, same draws as T1 | 0.387 / 0.390 / 0.394 mm |

**Fitting.** Maximum likelihood with symmetric budgets:

- **Pass 1** for every class: a 48-point Latin-hypercube screen, 4 distinct starts, bounded Nelder-Mead (maxfev 350) and a
  polish restart.
- **Pass 2** for every class:
  - restart from its own pass-1 optimum plus 2 data-derived seeds from each other class's pass-1 optimum (a frozen
    snapshot, so the class order does not matter);
  - a 16-point Latin-hypercube top-up keeps exactly 5 distinct starts;
  - maxfev 200.

The report block `fit_budget_by_class` shows starts [4, 5] and cross seeds [0, 4] for every class at every tier. Median
evaluation counts at T1 are GK 1,384, relay 2,330 and Preisach 2,248. The caps are equal; GK needs fewer evaluations
because it has one fewer parameter.

**Selection rules.**

- BIC on the training record.
- Open-loop (gap-driven) load RMSE on the held-out record.
- Consensus: both rules agree, otherwise abstain.

**Checks and labels.**

- **Optimizer check:** the true-class fit is compared with the likelihood at the truth point mapped into candidate
  coordinates.
- **Static-loop label:**
  - Preisach: loop when Δ ≥ 1 mm;
  - relay: loop when Δ ≥ 1 mm and the upper branch survives a 3 mm/s band traversal with probability exp(−λ₀ Δ/r) ≥ 0.05;
  - GK: no loop.

### 1.2 Results (N = 100 per truth class per tier)

**Recall** (true class selected / truth replicates):

| Tier | Rule | GK | Relay | Preisach | Pooled (Wilson 95 %) |
|---|---|---|---|---|---|
| T2 | BIC | 100/100 | 100/100 | 100/100 | 300/300 (100.0 %, [99, 100] %) |
| T2 | held-out | 100/100 | 72/100 | 100/100 | 272/300 (90.7 %, [87, 93] %) |
| T1 | BIC | 94/100 [88, 97] % | 71/100 [61, 79] % | 97/100 [92, 99] % | 262/300 (87.3 %, [83, 91] %) |
| T1 | held-out | 96/100 | 29/100 | 98/100 | 223/300 (74.3 %, [69, 79] %) |
| T1_nobias | BIC | 100/100 | 91/100 [84, 95] % | 100/100 | 291/300 (97.0 %, [94, 98] %) |
| T1_nobias | held-out | 100/100 | 65/100 | 100/100 | 265/300 (88.3 %, [84, 91] %) |

**Precision** (true selections / all selections of the class, Wilson 95 %):

| Tier | Rule | GK | Relay | Preisach |
|---|---|---|---|---|
| T2 | BIC | 100/100 [96, 100] % | 100/100 [96, 100] % | 100/100 [96, 100] % |
| T2 | held-out | 100/103 [92, 99] % | 72/72 [95, 100] % | 100/125 [72, 86] % |
| T1 | BIC | 94/97 [91, 99] % | 71/75 [87, 98] % | 97/128 [68, 82] % |
| T1 | held-out | 96/126 [68, 83] % | 29/33 [73, 95] % | 98/141 [61, 77] % |
| T1_nobias | BIC | 100/100 [96, 100] % | 91/91 [96, 100] % | 100/109 [85, 96] % |
| T1_nobias | held-out | 100/107 [87, 97] % | 65/65 [94, 100] % | 100/128 [70, 84] % |

**Full confusion matrices.** Rows are the truth, columns the selection, in the order GK / relay / Preisach.

| Truth | T2 BIC | T2 held-out | T1 BIC | T1 held-out | T1_nobias BIC | T1_nobias held-out |
|---|---|---|---|---|---|---|
| GK lag | 100 / 0 / 0 | 100 / 0 / 0 | 94 / 1 / 5 | 96 / 2 / 2 | 100 / 0 / 0 | 100 / 0 / 0 |
| Relay + lag + hazard | 0 / 100 / 0 | 3 / 72 / 25 | 3 / 71 / 26 | 30 / 29 / 41 | 0 / 91 / 9 | 7 / 65 / 28 |
| Preisach + lag | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 3 / 97 | 0 / 2 / 98 | 0 / 0 / 100 | 0 / 0 / 100 |

**Consensus rule:**

| Tier | Abstains | Correct when decided (Wilson 95 %) |
|---|---|---|
| T2 | 9.3 % | 272/272 ([98.6, 100] %) |
| T1 | 24.0 % | 211/228 (92.5 %, [88.4, 95.3] %) |
| T1_nobias | 11.7 % | 261/265 (98.5 %, [96.2, 99.4] %) |

**Static-loop existence** (BIC-selected fit vs truth):

| Tier | Accuracy (Wilson 95 %) | Loop truths fitted without a loop | No-loop truths fitted with a loop |
|---|---|---|---|
| T2 | 98.0 % ([95.7, 99.1] %) | 4 of 157 | 2 of 143 |
| T1 | 91.0 % ([87.2, 93.7] %) | 6 of 157 | 21 of 143 |
| T1_nobias | 97.0 % ([94.4, 98.4] %) | 4 of 157 | 5 of 143 |

All six T2 misses are relay truths (from report replicates):

- four loop truths (upper-branch survival 0.143-0.490) fitted with survival 0.003-0.037;
- two no-loop truths (survival 0.000 and 0.008) fitted with survival 0.339 and 0.107.

**Selection margins and fit quality:**

- **Median BIC margin between the best and second-best class:** 39,215.3 (T2), 976.5 (T1), 1,484.3 (T1_nobias). The
  5 % quantiles are 395.5, 21.6 and 10.7.
- **Median relative held-out RMSE margin:** 0.333 (T2), 0.045 (T1) and 0.054 (T1_nobias).
- **Residual autocorrelation:** the median lag-1 autocorrelation of open-loop training residuals is 0.43 / 0.356 / 0.296
  at T1 and 0.812 / 0.699 / 0.41 at T2 (GK / relay / Preisach, from report replicates). BIC margins are therefore
  overstated.
- **Parameter recovery of the true class** (median absolute error, with mean bias in brackets):

  | Parameter | T2 | T1 | T1_nobias |
  |---|---|---|---|
  | GK h_c | 0.006 mm | 0.199 mm | 0.035 mm |
  | Relay h_s | 0.269 mm (+0.819) | 0.983 mm (+0.816) | 0.418 mm (+0.805) |
  | Relay Δ | 0.430 mm (−0.674) | 0.970 mm (−0.430) | 0.635 mm (−0.621) |
  | Preisach h_s | 0.443 mm | 0.544 mm | 0.458 mm |
  | Preisach Δ | 0.261 mm | 0.509 mm | 0.298 mm |
  | Preisach spread | 0.334 mm | 0.338 mm | 0.287 mm |

  The relay bias (h_s too high by about 0.8 mm, Δ too narrow by 0.4-0.7 mm at every tier) is a structural effect of
  open-loop scoring. The mean-field E[X] can only absorb hazard stalls that it cannot time by raising the stall threshold
  and narrowing the loop. The Preisach h_s error partly reflects a definitional mismatch: the candidate uses a
  quantile-bank median, the truth a weighted mean.
- **Optimizer:** the true-class fit finished more than 2 nats below its truth point three times, and every time it was
  still selected (from report replicates):
  - T2, relay replicate 44: 781.5 nats; 20.1 expected hazard stalls; margin 3,216.8;
  - T2, relay replicate 64: 1,068.1 nats; 21.4 expected hazard stalls; margin 4,431.9;
  - T1_nobias, relay replicate 16: 13.1 nats; 26.6 expected hazard stalls; margin 15.4.

**Prior-predictive finding (ADR-0004 hazard priors).** Of 100 relay truths, 43 have an upper branch that survives a
quasi-static (3 mm/s) band traversal with probability below 0.05 (Wilson [34, 53] %). The median survival is 0.149, and
the expected hazard stall count per training record has p5 / p50 / p95 of 0.13 / 5.25 / 29.1. Under the documented
c₀ × κ_env prior, about four in ten relay worlds therefore express no static loop at quasi-static rates.

**Sensitivity: candidate switching rate λ_sw = 5000 1/s** (T1 and T1_nobias; same worlds, records, noise and optimizer
streams, and the same symmetric likelihood). Changing λ_sw has almost no effect under open-loop scoring:

- T1 BIC recovery stays at 262/300: GK 94, relay 71, Preisach 97;
- T1_nobias recovery moves from 291/300 to 292/300;
- the paired comparison gives 36 discordant replicates recovered only in T1_nobias and 6 only in T1
  (McNemar p = 2.8e-6).

### 1.3 Paired effect of the T1 gap-estimate bias

T1 and T1_nobias share the records, the white gap noise, the load noise and the optimizer streams; only the OU gap bias
differs. Rule: BIC. Report block `paired_t1_vs_t1_nobias.bic`.

| Truth | Pairs | Both right | Right only in T1 | Right only in T1_nobias | Both wrong | Exact McNemar p |
|---|---|---|---|---|---|---|
| GK lag | 100 | 94 | 0 | 6 | 0 | 0.031 |
| Relay + lag + hazard | 100 | 65 | 6 | 26 | 3 | 5.4e-4 |
| Preisach + lag | 100 | 97 | 0 | 3 | 0 | 0.25 |
| Pooled | 300 | 256 | 6 | 35 | 3 | 4.9e-6 |

On the held-out rule the pooled split is 48 recovered only in T1_nobias against 6 only in T1 (p = 3.3e-9).

In replicates 0-19 alone, the paired BIC comparison is 6 vs 0 (p = 0.031); T1 recovers 54/60 and T1_nobias 60/60.

**This corrects one conclusion of review finding 13.** The reviewer re-scored the superseded unpaired records with a
symmetric likelihood and found 58/60 in both T1 tiers. The paired N = 100 design shows that the slow gap bias does cost
T1 decisions once scoring is like-for-like: a net 29 of 300.

### 1.4 Size of the superseded asymmetry

The diagnostic is open-loop negll minus closed-loop filter negll, both at the fitted (open-loop) relay optimum
(report `diagnostic_relay_openloop_minus_filtered_negll_at_fit_quantiles`):

| Tier | p5 | p50 | p95 |
|---|---|---|---|
| T2 | −13,350.5 | 7,224.2 | 77,921.0 |
| T1 | −394.6 | 640.3 | 5,968.5 |
| T1_nobias | −555.7 | 190.8 | 4,632.5 |

In BIC units (2 × nats), the median T1 bonus of about 1,281 exceeds the median T1 BIC margin of 976.5. The superseded
scoring could therefore decide selections by likelihood type rather than by model class.

Comparison on replicates 0-19. The superseded report has been overwritten by this study; its numbers are as quoted in
review finding 13 and in the 2026-09-14 version of this audit.

| | Superseded (asymmetric, unpaired) | Symmetric (paired) |
|---|---|---|
| T1 BIC recovery | 50/60 | 54/60 |
| T1 misclassifications | GK → relay 7, Preisach → relay 3 | relay → Preisach 4, relay → GK 1, Preisach → relay 1 |
| Relay recall at T1 | 20/20, relay precision 20/30 | 15/20, relay precision 15/16 |

The superseded design inflated relay recall and hid the relay/Preisach confusion.

### 1.5 Failure modes (descriptive tags, not causal attributions)

T1 BIC misclassifications (38), with counts from `summary.T1.failure_tag_counts_bic`:

1. **Relay → Preisach (26).** 21 carry `hazard_stalls_absorbed_by_threshold_spread`: the open-loop score cannot time
   hazard stalls, so a spread of deterministic thresholds reproduces the expected attachment. 5 carry
   `hazard_unexpressed_relay_equals_narrow_preisach`, with fewer than 0.5 expected hazard stalls.

   From report replicates, relay recall at T1 by expected hazard stalls in the training record:

   | Expected hazard stalls | T1 | T1_nobias |
   |---|---|---|
   | < 0.5 | 9/14 | 11/14 |
   | 0.5-5 | 29/33 | 31/33 |
   | 5-20 | 23/32 | 32/32 |
   | ≥ 20 | 10/21 | 17/21 |

   Relay recall is lowest when hazard stalls are frequent, and those cases degrade most with the gap bias.
2. **Relay → GK (3)**, tag `truth_loop_erased_by_hazard`: the truth loop is erased by the hazard, so the relay is nearly
   nested with a sharp memoryless curve.
3. **GK → Preisach or relay (6).** One carries `zero_width_preisach_mimics_memoryless_threshold`. The other five are
   tagged `unexplained`: the selected Preisach or relay fit has a narrow loop, Δ of 1.04-1.90 mm (from report
   replicates). They are spurious loops at the 1 mm label threshold, and all six are recovered in T1_nobias.
4. **Preisach → relay (3):** narrow spread (2) or spread absorbed by hazard and lag (1).
5. **Open-loop held-out RMSE under-selects the stochastic class at every tier.** Relay recall is 72/100 (T2), 29/100 (T1)
   and 65/100 (T1_nobias), even where BIC recovers all relay truths (T2). A gap-only predictor cannot know when hazard
   stalls happen.

### 1.6 Outcome for the D8 ADR (input for the docs lane) and implications for M4/M6 and G6

- **Like-for-like result.**
  - T2-like records identify the class completely: recall and precision are 100 % for all three classes (N = 100).
  - T1-like records under open-loop scoring reach 87.3 % ([83, 91] %), below the G6 threshold of 90 %. The weak points
    are relay recall (71 %) and Preisach precision (97/128).
  - The G6 thresholds are not changed.
- **Gap uncertainty must be in the likelihood at T1.** The paired design attributes a statistically significant part of
  the T1 loss to the slow gap-estimate bias (net 29 of 300 decisions, p = 4.9e-6). M6 class selection must marginalize
  ride-height uncertainty: joint floor-state and gap estimation (`docs/equations.md` §6), not a plug-in gap.
- **Filtering likelihoods, symmetric by construction.** Open-loop scoring discards the timing information that separates
  hazard stalls from threshold spread. The superseded closed-loop relay score captured that information, but only for
  one class.
  - M6 should score every class through a filter with a comparable latent-state correction (IMM or RBPF with process
    noise on X for GK and Preisach, as for the relay).
  - This spike did not test that; it is carried to M6.
- **Scoring.** Held-out selection should use proper predictive scores from filtering (log score or CRPS, the G6 wording),
  not open-loop RMSE, which recovered 29/100 relay truths at T1.
- **What to report.** Report static-loop existence next to the class label, as P(Δ > ε) with an explicit ε and the
  hazard survival (`docs/equations.md` §5). At T1, 21 of 143 no-loop truths were fitted with a loop, with fitted Δ of
  1.04-3.75 mm (from report replicates):
  - 16 are relay truths whose loop the hazard erases: 8 selected as relay with survival ≥ 0.05, 8 selected as
    Preisach;
  - 5 are GK truths.
- **Truth programs.** Holds approached from above and from below and sweeps at two rates were sufficient for complete T2
  recovery.

### 1.7 Limitations

- **Open-loop drive.** The gap is an imposed program with no vehicle dynamics or aero-heave coupling. Load is a linear
  branch map. Tier noise levels are assumptions.
- **Open-loop likelihood for every class.** It is like-for-like, but it is not the likelihood M6 will use, and it biases
  the relay thresholds (§1.2). BIC assumes iid Gaussian residuals, which the residual autocorrelation contradicts.
- **Not covered:**
  - no out-of-set truth classes;
  - no bridge-sampling Bayes factors;
  - no T0 tier;
  - left/right/front regions not modelled separately;
  - no rake, roll or Re threshold shifts.

## 2. GPS-free localization prototype

### 2.1 Question and design

How well can arc length s be tracked without GPS, as is required for F2/F3 logger data (`docs/architecture.md` L1b)?
The inputs are wheel-speed odometry with a rolling-radius bias state, a lap beacon at s = 0, and map matching of a_y
against v_ws² κ_ref(s) (`docs/equations.md` §1).

**Tracks.** Both layouts are hand-designed and generic, not copies of any circuit. Straight lengths are solved so the lap
closes. Both have 41 m total elevation (the COTA total in `track-13`) and a crossfall field with sd 0.02 (`track-14`).
Crossfall is now a fixed property of each track rather than being redrawn per drive.

| Layout | Role | Length | Corners | Min radius | Straights | Position closure | Max grade | Corner share (\|κ\| > 1e-3) | QSS lap |
|---|---|---|---|---|---|---|---|---|---|
| A | calibration and in-sample evaluation | 4,697 m | 14 | 22.0 m | 56-1,042 m | 0.42 m | 4.93 % | 30.9 % | 83.16 s at 85-284 km/h |
| B | held-out evaluation only | 4,301 m | 13 | 28.0 m | 63-593 m | 0.07 m | 6.89 % | 39.4 % | 77.09 s at 96-293 km/h |

Neither layout self-intersects. The QSS speed profile uses the F3 promotional envelope as generating values (|a_y| ≤ 2.6 g,
braking 1.9 g, 300 km/h, 380 hp; `vehicle-06`) and 722 kg plus assumed fuel (`vehicle-04`).

**Maps.** The filter's reference curvature map is one of two kinds:

- **Exact:** the truth curvature of the evaluated layout. This is optimistic.
- **Laps:** built from a separate mapping drive per layout (5 complete laps, radius error +1 %). Each beacon-to-beacon lap
  is placed by odometry rescaled to the known lap length; a_y/v_ws² is averaged over the laps and smoothed with a
  periodic Gaussian (sd 3 m). The truth is used only for the diagnostics below.

| Layout | RMS a_y-equivalent error | p95 a_y-equivalent error | Correlation with truth | Windowed s-offset \|median\| / p95 / max |
|---|---|---|---|---|
| A | 0.595 m/s² | 1.43 m/s² | 0.999 | 0.50 / 1.76 / 2.50 m |
| B | 0.690 m/s² | 1.53 m/s² | 0.998 | 1.00 / 2.25 / 2.50 m |

The s-offset is an arc-length warp of the map. It comes from speed-dependent odometry errors (tyre growth, braking slip)
that lap rescaling cannot remove.

**Truth drives.** Calibration and evaluation drives start 250 m after the start line and make nine start-line crossings.

- **Lap-to-lap variation:** speed 1.5 %, racing-line curvature 6 %, lateral line term 0.3 m/s², path length (0.4 % local,
  0.15 % per lap).
- **Wheel speed at 100 Hz:**
  - radius error exactly +1 % or −1 % on alternating drives (the G9 OOD perturbation);
  - tyre growth with speed (form of `vehicle-18`, value assumed) and braking slip;
  - white noise and 0.02 m/s quantization.
- **a_y at 100 Hz:** crossfall, an OU bias with 5 s correlation (`docs/equations.md` §1 input-bias range) and white noise.
- **Beacon:** 2 ms jitter.

**Filter.**

- **State and estimator:** bootstrap particle filter (2,000 particles) on (s, e), with e the odometry scale bias.
  Systematic resampling at ESS < N/2, with roughening scaled to the weighted spread.
- **Beacon update:** a Gaussian update with an outlier floor, plus a beacon reset when every particle is inconsistent.
- **Map matching:** at 5 Hz, a robust likelihood tempered by γ.

**Calibration** (layout A, 6 calibration drives with seeds disjoint from evaluation; bracketed root search on pooled
coverage90 − 0.90):

- **Stage 1a: q_ds on the beacon-only variants.** These do not use the map, so q_ds is identified independently of γ.
  - The grid 3e-4 … 3e-2 m²/m bracketed without extension. Two rounds of three log-spaced interior points narrowed it to
    **[2.62e-3, 2.80e-3]**, and 2.80e-3 was chosen (pooled coverage 0.900).
  - The lower search limit is 1e-4 m²/m, an order of magnitude below the truth's local path-length variance rate.
  - Coverage is not strictly monotone at this resolution (0.891 at 2.28e-3, 0.882 at 2.44e-3).
  - Per variant at the chosen value: beacon_only 0.891, with its crossing between 2.80e-3 and 3.0e-3;
    beacon_only_missed_mid 0.909, with its crossing between 2.44e-3 and 2.62e-3.
- **Stage 1b: γ on the map-matching variants, per map kind**, given q_ds. It bracketed without extension, and coverage is
  monotone in γ.
  - **Exact map:** bracket [0.426, 0.440], chosen **0.440**. Coverage at the chosen value: mm_beacon 0.902, first beacon
    missed 0.901, mm_only 0.895.
  - **Laps map:** bracket [0.264, 0.271], chosen **0.271**. Coverage at the chosen value: 0.898, 0.898 and 0.901.
  - Because the beacon-only coverage does not depend on γ, the two stages form a triangular, jointly consistent
    calibration.

### 2.2 Results (20 evaluation drives per configuration, 5 Hz outputs)

The evaluated filter specs are stored in `design.filter.evaluated_specs`. Cells show the pooled median abs error, the
p95 abs error, the pooled 90 % coverage and the between-drive mean coverage with its 95 % t-interval over drives.

| Variant | A, exact map | A, laps map | B (held out), exact map | B (held out), laps map |
|---|---|---|---|---|
| Map matching + beacons | 0.52 / 2.17 m / 0.897 / [0.890, 0.903] | 0.62 / 2.00 m / 0.895 / [0.886, 0.904] | 0.50 / 2.14 m / 0.896 / [0.886, 0.907] | **0.79 / 2.03 m / 0.829 / [0.818, 0.839]** |
| … first beacon missed | 0.53 / 2.22 m / 0.896 | 0.63 / 11.0257 m / 0.896 | 0.50 / 2.20 m / 0.894 | 0.80 / 2.04 m / 0.831 |
| … fifth beacon missed | 0.52 / 2.23 m / 0.895 | 0.63 / 2.00 m / 0.896 | 0.50 / 2.18 m / 0.894 | 0.80 / 2.03 m / 0.830 |
| Map matching only | 0.55 / 2.56 m / 0.892 | 0.65 / 2.07 m / 0.898 | 0.53 / 2.40 m / 0.885 | 0.81 / 2.12 m / 0.837 |
| Beacons only (map-independent) | 3.19 / 26.02 m / 0.911 / [0.869, 0.953] | — | 3.76 / 21.47 m / 0.837 / [0.788, 0.886] | — |
| Beacons only, first missed | 4.04 / 73.12 m / 0.932 | — | 4.47 / 64.92 m / 0.853 | — |
| Beacons only, fifth missed | 3.49 / 29.03 m / 0.926 | — | 4.07 / 23.59 m / 0.863 | — |

**Per-drive coverage range (p5-p95) and worst drive:**

| Configuration | p5-p95 | Worst drive |
|---|---|---|
| Map matching + beacons, A exact | 0.874-0.913 | — |
| Map matching + beacons, B laps | 0.801-0.862 | 0.794 |
| Beacons only, A | 0.758-1.000 | 0.690 |
| Beacons only, B | 0.647-0.981 | 0.619 |

**Missed beacon: the lap from the missed crossing to the next received beacon**, paired with the same time window in the
all-beacons run. Cells show median / p95 / max / coverage.

| Missed lap | With the missed beacon | Same window, all beacons | Error just before the next beacon (p50 / p95 / max) |
|---|---|---|---|
| A exact, map matching, first beacon | 0.54 / 2.54 / 5.6 m / 0.896 | 0.50 / 2.13 / 5.0 m / 0.906 | 2.33 / 4.04 / 4.90 m |
| A exact, map matching, fifth beacon | 0.61 / 2.79 / 5.1 m / 0.860 | 0.57 / 2.36 / 4.8 m / 0.870 | 11.01841 / 4.45 / 4.85 m |
| B laps, map matching, first beacon | 0.76 / 2.05 / 5.5 m / 0.857 | 0.74 / 1.96 / 4.2 m / 0.839 | 1.83 / 3.72 / 4.12 m |
| B laps, map matching, fifth beacon | 0.87 / 2.06 / 4.2 m / 0.817 | 0.85 / 2.00 / 3.3 m / 0.799 | 11.0257 / 3.05 / 3.49 m |
| A, beacons only, first beacon | 70.59 / 96.80 / 109.9 m / 1.000 | 2.24 / 12.83 / 21.9 m / 0.904 | 95.47 / 107.20 / 109.92 m |
| A, beacons only, fifth beacon | 7.61 / 34.30 / 49.8 m / 0.940 | 3.01 / 13.07 / 24.3 m / 0.943 | 8.65 / 37.63 / 49.08 m |

### 2.3 Unknown start position

**Fixed-start stratum** (the 20 evaluation drives, start 250 m after the start line; convergence = |error| < 10 m held
for 5 s):

| Configuration | Median | p95 | Max | P(converged by 5 s) | P(converged by 10 s) |
|---|---|---|---|---|---|
| A, exact map | 4.19 s | 11.01 s | 11.39 s | 0.70 | 0.80 |
| B, exact map | 5.39 s | 5.99 s | 5.99 s | 0.35 | 1.00 |
| B, laps map | 8.99 s | 13.61 s | 13.99 s | 0.00 | 0.75 |

On layout A the per-drive times are again bimodal: 14 drives at 3.99-4.19 s and 6 at 9.59-11.39 s. The beacon variant
and the map-matching-only variant give identical times in this stratum, because every drive converges before its first
beacon crossing.

**Random starts:** 60 stratified uniform start positions per configuration, three-lap drives, all converged.

| Configuration, variant | p5 / p50 / p95 / max | P(≤ 5 s) | P(≤ 10 s) | P(≤ 15 s) | P(≤ 20 s) | Worst sector by median (s range, median / max) |
|---|---|---|---|---|---|---|
| A exact, map matching + beacons | 1.97 / 6.39 / 13.40 / 15.19 s | 0.350 | 0.850 | 0.983 | 1.000 | sector 8 (3,131-3,523 m), 13.59 / 15.19 s |
| A exact, map matching only | 2.18 / 7.39 / 15.27 / 18.59 s | 0.267 | 0.767 | 0.933 | 1.000 | sector 10 (3,914-4,306 m), 14.99 / 16.79 s |
| B laps, map matching + beacons | 1.98 / 7.29 / 18.21 / 19.39 s | 0.250 | 0.717 | 0.917 | 1.000 | sector 2 (717-1,075 m), 14.19 / 18.19 s; slowest start in sector 1 (683 m), 19.39 s |
| B laps, map matching only | 2.96 / 8.39 / 18.21 / 19.39 s | 0.150 | 0.717 | 0.917 | 1.000 | sector 2 (717-1,075 m), 14.19 / 18.19 s |

- **Corner or straight:** the start location type matters little. On A (exact map, with beacons) the median is 7.39 s for
  the 20 corner starts and 5.79 s for the 40 straight starts. On B (laps map, with beacons) it is 7.99 s for 22 corner
  starts and 7.09 s for 38 straight starts. The Spearman correlation between the distance to the next corner and the
  convergence time is −0.18 and −0.17 respectively.
- **The fixed 250 m start is a favourable stratum on A:** 4.19 s median, against 6.39 s over the whole lap.
- **Relapses after convergence:** the error exceeded 10 m again in 3 of 60 runs (A, with beacons), 6 of 60 (A,
  map matching only), 0 of 60 (B, with beacons) and 3 of 60 (B, map matching only).

### 2.4 Against G2 (context only, not a gate run)

G2 asks for coverage 0.85-0.95 and median error ≤ 5 m on the truth sim.

- **Held-out layout B with a map built from noisy laps** (the configuration to quote): median 0.79 m, well inside the
  error limit. Pooled coverage 0.829, with a between-drive CI of [0.818, 0.839], is **below** the coverage band.
- **Exact maps and the calibration layout:** the map-matching variants sit at 0.885-0.898 on both layouts. These are
  optimistic references.
- **Beacon-only odometry** does not transfer from A to B: coverage 0.837 on B, with drives as low as 0.619.

### 2.5 Failure modes and observations

1. **Map warp is not in the likelihood.** The laps map on B is shifted locally by a median of 1.0 m (p95 2.25 m).
   Coverage drops to 0.83 while the median error stays sub-metre. This is consistent with the filter tracking the warped
   map using γ calibrated on layout A, where the warp is half as large and coverage holds (0.895).
2. **Beacon-only calibration holds only on average and does not transfer.** Pooled coverage on A is 0.911, but per drive
   it ranges from 0.69 to 1.00. On the held-out layout B it falls to 0.837. Speed-dependent scale errors (tyre growth,
   braking slip) are not in the odometry model and differ between layouts; the likely cause is this mismatch, but the
   spike does not isolate it.
3. **A missed first beacon is the worst case for odometry.** The radius bias has not been learnt yet, so the error grows
   to 109.9 m before the next beacon. Map matching bounds the same lap to p95 2.54 m (A) and 2.05 m (B, laps map).
4. **Global localization converges within 20 s from every tested start position**, but the time depends on the region:
   sector medians range from 1.8 s to 15.0 s. Short relapses above 10 m after convergence occur in up to 10 % of random
   starts. Convergence is fast because the particle cloud keeps diversity through roughening scaled to the weighted
   spread and the beacon reset (`test_beacon_reset_recovers_from_a_wrong_start`).

### 2.6 Limitations and next steps for M2

- **Not tested:** symmetric or repetitive circuits (a G9 OOD item), false or duplicate beacons, sensor misalignment,
  banking beyond crossfall, and the vertical-curvature or grade signature.
- **Lap length assumed known.** The laps map assumes the published lap length; the two synthetic layouts are only two
  tracks.
- **For the M2 implementation:**
  - model speed-dependent rolling radius explicitly;
  - represent map arc-length uncertainty (a warp or position-noise term) in the map-matching likelihood, or build maps
    from geometric centrelines;
  - calibrate on several layouts and validate on held-out ones;
  - add a symmetric-circuit OOD case.

## Reproduction

From the repository root (main environment; set `NUMBA_CACHE_DIR` to a short path if numba caching fails):

```text
uv run python spikes/identifiability/run_model_class_recovery.py --replicates 100 --tiers T2,T1,T1_nobias --workers 8
uv run python spikes/identifiability/run_model_class_recovery.py --replicates 100 --tiers T1,T1_nobias --workers 8 --lambda-switch 5000 --append-sensitivity lambda_switch_5000
uv run python spikes/identifiability/run_gps_free_localization.py --drives 20 --calibration-drives 6 --random-start-drives 60 --workers 8
uv run pytest spikes/identifiability/tests
uv run ruff check spikes/identifiability
uv run ruff format --check spikes/identifiability
```

- **Recovery options:** `--checkpoint <jsonl>` resumes an interrupted recovery run. `--resummarize` recomputes the
  summaries from the stored replicates without refitting, and records its own `resummarize_source_manifest`.
- **Localization debugging:** `--workers 0` runs the localization spike in-process.

## Files

- `spikes/identifiability/idspike/`:
  - `floor_models.py`: truth simulators and candidate kernels;
  - `excitation.py`: programs, tiers and paired noise streams;
  - `recovery.py`: symmetric fitting and selection;
  - `recovery_report.py`: confusion, recall, precision, paired McNemar and budgets;
  - `track.py`: layouts A and B, QSS and drive;
  - `localization.py`: particle filter and maps from laps;
  - `common.py`: statistics and the source manifest.
- `spikes/identifiability/run_model_class_recovery.py`, `spikes/identifiability/run_gps_free_localization.py`.
- `spikes/identifiability/tests/`: 39 tests (38 fast, 1 marked `slow`).
- `validation/reports/spike_model_class_recovery.json` (schema 2), `validation/reports/spike_gps_free_localization.json`
  (schema 2).
