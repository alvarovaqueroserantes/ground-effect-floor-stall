# AD-TFS roadmap and execution orchestration

## Lead-engineer overrides applied at plan approval (2026-09-14)

The design panel output below is reproduced verbatim except for e-mail redaction. Where it conflicts with the
approved plan, the following decisions take precedence:

1. **Commit identity** is the repo-local personal-profile identity
   `Alvaro Vaquero Serantes <227114990+alvarovaqueroserantes@users.noreply.github.com>`; never change the global Git
   identity. Select the GitHub CLI profile matching the remote with `ghuse` before remote operations.
2. **`Dimensionless`** (an empty file accidentally created by a planning subagent) was **deleted**, not excluded.
3. **`instructions.md` and `sources.md` are committed unchanged** as the user's problem inputs. The English bibliography lives in
   `docs/references.md`; no translated copy replaces the original, and the inputs are exempt from the English-only lint.
4. **Third-party `.pkl` files are never deserialized, not even inside a sandbox** (deserialization executes untrusted code). If the
   AssettoCorsaGym `.ld` files lack the required channels, a synthetic-fallback ADR is written instead.
5. The original no-push bootstrap controls were superseded by ADR-0019. ADR-0020 records the owner's standing
   authorization to commit and push scoped task checkpoints; account checks and the ban on force-push remain.
6. **CUDA/AMP (instructions.md requirement)**: learned components train and batch-infer on CUDA with
   `torch.amp.autocast('cuda', dtype=torch.bfloat16)`; physics stays float32/float64; the streaming kernel device (numba CPU vs CUDA
   graphs / ORT-CUDA) is decided by measurement (ADR-0010).
7. **"Heave spring"** in the setup optimizer maps to spring/torsion-bar rate plus packer/bump-rubber gap (no independent third
   element on the Dallara F2 2024 per the verified regulations and official car page).
8. **Concurrency**: up to ~12 simultaneous agents, of which at most 6 run heavy local builds/tests, plus one GPU job; benchmark
   windows are exclusive.

## Roadmap

Commits are in English and use Conventional Commits. Commit and push each coherent, scoped task checkpoint under the
standing authorization in ADR-0020. Label incomplete work `WIP` and state its blocker; do not rewrite published history.
After milestone gates pass, add a separate milestone-closeout commit. Check the GitHub account before every remote
operation; never force-push. Add co-author trailers only for actual contributors.

**Order of work:** the hardest unknowns go first. These are the team data format and localization, AC-gym channels, toolchains, streaming latency with offsets, and model-class recoverability.

| M | Scope | Depends | Gate | Commit |
|---|---|---|---|---|
| M0 Bootstrap | Git bootstrap: hooksPath and initial push governance (later superseded by ADR-0019), repo-local `core.autocrlf false` (Git for Windows system config has `autocrlf=true`), `.gitattributes`, README eol check. uv project Python 3.13 with the cu129 index. Ingest venv. ruff/mypy/pytest/hypothesis. Local gate runner and pre-commit. CLAUDE.md ownership map, no `--no-verify`, licence register and mandate trace. | – | G0 | `chore(repo): bootstrap AD-TFS on origin/main with enforced no-push governance` |
| M1 Contracts, audits, spikes | Frozen contracts 1.1.0 including `ChannelMap`, with schema and validator-source hashes (ADR-0017). Packs (F2-2024/F3-2025 primary; F1; GP2/F2-2018 reference) with provenance classes and ground condition, FIA→ISO frame with estimated datum placements (ADR-0015) and stall thresholds attached at the reference attitude by construction (ADR-0018). Circularity registry, which is also the evidence registry (ADR-0016). **Audits:** FastF1 ingest with shared-feed-grid completeness (ADR-0012); AC-gym .ld channels, axis convention and ride-height dependence (ADR-0013), no .pkl downloaded or deserialized (override 4); F3 TR articles; F2/F3 results archives; Copernicus tile availability; Artifact publishing path and size; CPU-set map; licence register with environment inventory (ADR-0016). **Spikes:** shared-covariance IMM latency, re-run in an exclusive window after the other lanes (ADR-0010); model-class recovery prototype with like-for-like scoring (ADR-0018); GPS-free localization prototype; Warp/XLB/OpenFOAM smoke tests (ADR-0014) | M0 | G1 | `feat(contracts,data): versioned packs, audited ingestion, localization and de-risking spikes` |
| M2 Track, kinematics, localization (‖ M3, M5) | Registration and elevation layers; kerb, bump and roughness layers (no hotspot seeding at plausibility venues); asynchronous KF/RTS/FFBS with OU input biases; GPS-free localization; QSS lap sim calibrated to official scalars if available | M1 | G2 | `feat(track,kinematics): track twin, asynchronous smoother and GPS-free localization` |
| M3 Physics family | Port-Hamiltonian RM4/RM7 with Gonzalez step and implicit aero; tyre, packers/bump rubbers, per-hole contact and wear; Venturi (incompressible and isentropic); torsion-analogy added mass; hybrid floor state; relay DF screens. **Red team, separately:** truth simulator plus T0/T1/T2 and GPS-free degraders, hashed worlds | M1 | G3, G-inv | `feat(physics): conservative reduced-order floor, hybrid attachment state and red-team truth simulator` |
| M4 Estimation core | Shared-covariance IMM with offsets and CUSUM/GLR; kerb branch-and-merge; IMM-RTS (M=8); RBPF; DE-MCz with bridge sampling; tiered SBC (randomized PIT); ι_b tables; identifiability tables | M2, M3 | G4 | `feat(estimation): evidence-accumulating hybrid filter, smoother and SBC-validated calibration` |
| M5 CFD (background) | Validation ladder; 2D rate lane (dimension-tagged); 3D 17° probe with 10° control, 2 grids, ≤80 GPU-h, ≤15 GB, stop rule; URANS attached checks | M1 | G5 | `feat(cfd): validated LBM ladder, 2D rate dataset and budgeted 3D canonical-body probe` |
| M6 Hysteresis evidence | Canonical-body loop prior; model selection at T2/T1; out-of-set recovery; held-out angle falsification; F2/F3 priors with transfer ADR (default none) | M4 (+M5 when ready) | G6 | `feat(hysteresis): evidence-scoped floor-state model class and priors` |
| M7 Events | Detection, localization, taxonomy with P1/P2 porpoising; Shapley with exogenous/mechanism interventions and shared clocks; PN; decomposed hysteresis cost; fix cards; per-hole wear | M6 | G7 | `feat(events): probabilistic stall events with well-defined causal attribution` |
| M8 Decisions | Legal setup space (placeholder catalogue until manuals arrive; "heave spring" mapped to spring/torsion-bar rate plus packer/bump-rubber gap); tyre pressure, ARB, wing configuration; CVaR; per-hole wear constraint; P(Pareto); kerb-policy gating; EVSI stretch | M7 | G8 | `feat(decision): risk-calibrated legal setup Pareto analysis` |
| M9 Studies | F1 bench, F2/F3 prior-predictive, ablations B0–B17, OOD, plausibility | M8 | G9 | `feat(studies): bench, prior-predictive studies, ablations and OOD suite` |
| M10 Runtime (‖ M9) | Replay API, busy-wait pacing, benchmark harness with CUDA comparators, NVML | M7 | G10 | `perf(runtime): deterministic sub-millisecond replay kernel with measured CUDA comparison` |
| M11 Deliverables | (a) Private HTML Artifact dashboard; (b) Typst report PDF; (c) optimizer CLI and report section; (d) Manim CE video | M9, M10 | G11 | `docs(deliverables): dashboard, technical report, optimizer report and video` |
| M12 Release audit | Bug hunts until dry, critics, clean-clone reproduction, local tag `v0.1.0-rc` | all | G12 | `chore(release): final audit and v0.1.0-rc` |

**Critical path:** M0 → M1 → (M2 ‖ M3) → M4 → M6 → M7 → M8 → M9 → M11 → M12. M5 never blocks.

**MVP cut order if time runs short:** EVSI → Preisach H2 → RBPF (IMM-RTS remains) → 3D probe (literature priors remain) → ORT comparator (torch CUDA-graph comparator remains) → Remotion.

## Execution orchestration

## Roles and approximate counts
- **Orchestrator (1)**
  - Owns contracts, hashed gate specs, ADRs, integration branches, the GPU schedule, squash commits and milestone summaries.
  - Writes only glue code.
- **Spec/test authors (2–3, M1)**
  - Turn the equations into interface stubs and failing tests.
- **Builders (2–4 per milestone), one lane each**
  - Work in `git worktree add ..\adtfs-wt\m{N}-{lane} -b m{N}/{lane} main`, each with its own `NUMBA_CACHE_DIR`.
  - Cannot edit `contracts/`, `src/adtfs/contracts/`, `validation/gates/` or `truthsim/`; a pre-merge diff check enforces this (ADR-0017).
- **Red team (2)**
  - Owns `src/adtfs/truthsim/` and the truth-world configs, hashed before estimator tuning.
  - Fuzzes numerics with NaN, duplicate timestamps, gaps, negative dt, contact chatter and branch explosion.
  - Designs out-of-set truth classes.
  - Its members never author estimators.
- **Adversarial reviewers (3, fresh context)**, each finding delivered as a failing test:
  - **Physics:** units, datums, the FIA→ISO frame, limit cases, energy and flux identities, P2 pumping sign, added-mass geometry.
  - **Statistics:** SBC, leakage, circularity, in-band identification, evidence claims.
  - **Performance:** allocations, p99, core pinning, thermal contamination.
- **Bug hunters (3–5 per round)**, one lens each:
  - numerics/conservation;
  - time bases, localization and ingestion;
  - config, units and versioning;
  - events and attribution;
  - runtime and concurrency.
- **Critics (2)**
  - *Completeness:* maps Q1–Q4, user decisions 1–6, deliverables (a)–(d) and every instructions.md requirement to evidence in `docs/mandate_trace.yaml`.
  - *Claims/honesty:* checks every number against gate JSON or a KB id. Banned claims: F2 validation, 100–200 Hz public telemetry, 30% as fact, live F2/F3 inference, absolute ride-height or any stall truth from AC-gym, AC-gym ride-height skill as evidence independent of suspension travel (ADR-0013), a "validated" CFD solver before G5 (ADR-0014).
- **Data steward (1, part-time):** licences, rate limits, allowlist (including redirect-only hosts), provenance, pickle ban, evidence registry (ADR-0016).
- **GPU campaign runner (1):** exclusive `ADTFS_DATA_ROOT/.gpu.lock`, 3D budget ledger.
- **Benchmark agent (1):** exclusive quiet windows, pinned LP 2.
- **Peak concurrency:** ≤6 CPU agents plus 1 GPU runner. No agent sets affinity on core 2 during benchmarks.

## Per-milestone loop (Workflow script with resume)
1. Freeze contracts, gates and truth configs (SHA-256). Write lane briefs covering KB ids, interfaces, acceptance tests and forbidden actions.
2. Builders fan out. Each lane must pass `uv run ruff`, `mypy` and `pytest -m "not gpu and not slow and not data"`.
3. Reviewers and the red team add failing tests; fixers iterate.
4. Merge into `int/m{N}` (no-ff). Run the full suite plus gates via `uv run python -m validation.run_gates --milestone N`.
   - The local runner is authoritative. GitHub Actions is supplementary and manual-dispatch only; pushing does not start it.
5. Loop until dry: stop after 2 consecutive rounds with 0 new root-cause defects (max 6, then escalate). Critical modules need ≥90% branch coverage.
6. **Pass:** squash-merge to main, commit C{N}, remove worktrees.
   **Fail:** at most 3 fix rounds, then a waiver ADR reviewed by the critics and surfaced to the user.
7. The completeness critic runs at M1, M4, M7, M9, M11 and M12.

## Background jobs
- Launch with `run_in_background` and track with Monitor until-loops.
- Checkpoint every 10–15 min; manifests allow resume.
- Duty-cycle on NVML persistent slowdown reasons.
- Re-plan if measured throughput diverges by more than 30%.
- Stop the 3D probe at the pre-registered budget.

## Git bootstrap (M0, single agent)

> Historical bootstrap procedure only. ADR-0019 superseded the no-push setup; ADR-0020 defines the current standing
> checkpoint-sync authorization. Do not reapply the push-disable commands below.

Verified machine state:
- `alvarovaqueroserantes` is present in the gh keyring but inactive.
- The Git for Windows system config sets `core.autocrlf=true`.
- There is no global `hooksPath`.

```bash
git init -b main
git config core.longpaths true && git config core.autocrlf false && git config core.hooksPath .githooks
git remote add origin https://github.com/alvarovaqueroserantes/ground-effect-floor-stall-problem-statement.git
git remote set-url --push origin DISABLED_NO_PUSH
git -c credential.helper= -c 'credential.helper=!f(){ echo username=x-access-token; echo "password=$(gh auth token --user alvarovaqueroserantes)"; }; f' fetch origin main
git reset origin/main && git checkout -- README.md && git branch -u origin/main
git merge-base --is-ancestor origin/main HEAD && git remote -v && git ls-files --eol README.md
```

- **Line endings:** `.gitattributes` (`* text=auto eol=lf`) is added before the first commit. If README.md's index eol is CRLF, add `README.md -text` so the file stays byte-identical.
- **Pre-push hook:** `.githooks/pre-push` is `exit 1` with a message. It is verified by running the hook directly, never by pushing.
- **Credentials:** the token is never echoed or stored, and the global account is never switched.
- **Identity:** set repo-local only after the user confirms it.
- **Local files:** `Dimensionless` goes into `.git/info/exclude` pending the user's decision. The Spanish `sources.md` stays untracked; its English translation is committed.
- **Optional defense in depth (user decision):** a project `.claude/settings.json` deny rule for `git push` commands, verified at M0 to be honored in the chosen permission mode.

## Safety rails
- Download only from allowlisted hosts. A redirect-only host is followed only from its allowlisted origin and recorded as `final_host` in the sidecar (ADR-0016).
- No account creation and no bypassing of bot checks.
- Third-party pickle files are never downloaded or deserialized, not even inside a sandbox (override 4; ADR-0009). FastF1 data is cached only by the ingest tool's own JSON serializer, and `.ff1pkl` files are never loaded (ADR-0016).
- Benchmarks and latency spikes count only when run in an exclusive window (ADR-0010).
- No copyrighted footage or logos.
- English-only lint on all artifacts.
