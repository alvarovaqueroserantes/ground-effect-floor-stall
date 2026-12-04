# ADR-0010: CUDA with bf16 autocast for learned components; streaming kernel device chosen by measurement

- **Status:** Accepted; device choice pending M10 measurement (M1 input note: Amendment 1, 2026-09-16)
- **Date:** 2026-09-14 (amended 2026-09-16)
- **Owner:** Orchestrator; benchmark agent (measurement)
- **Related:** ADR-0001, ADR-0002, ADR-0009; gates G1 (spike), G10; lead-engineer override 6; `docs/mandate_trace.yaml`
  (CUDA/AMP entry seeded at M0 per `docs/roadmap.md`); review finding 53

## Context

- `instructions.md` (Environmental Capabilities, item 1) requires training loops, tensor layers and inference scripts
  to leverage local CUDA acceleration and optimized VRAM practices, naming mixed precision via `torch.cuda.amp` as an
  example. The critic found that the pre-revision plan
  deviated silently (CPU streaming, bf16 only for baselines) with no ADR, user decision or mandate-trace entry, and that
  `torch.cuda.amp` is deprecated in favour of `torch.amp` (`docs/planning/design_panel.md` "Critic" must_fix 7).
- **Evidence against GPU batch-1 streaming (not measured on this machine):** eager PyTorch dispatch is about 3.6 µs per
  op on tiny tensors (`realtime-05`, derived figure); on a truly idle system kernel launch latency is "probably" below
  50 µs, but tails can reach milliseconds when the GPU drives a display, runs other work or the CPU is loaded
  (`realtime-06`); WDDM batches kernel launches unless HAGS is on (`realtime-07`). Per-step estimates (eager CUDA ~200 µs–2 ms; CUDA-graph replay ~50–300 µs plus synchronization;
  numba ~1–20 µs) are extrapolations, not measurements (`realtime-29`, unverifiable). The KB lists actual RTX 5070 Laptop
  latencies as an open question.
- **Evidence against assuming CPU is enough:** the only measured streaming-scale probe was a dense numba IMM core on CPU
  with p99 473 µs and p99.9 1.25 ms, unpinned and before mixing (ADR-0001; `design_panel.md` feasibility judge).
- **GPU streaming routes exist with strict constraints:** CUDA graphs need static shapes, no CPU sync and branch-free
  switching logic (`realtime-08`, `realtime-09` unchecked); ORT CUDA EP in CUDA-graph mode needs IOBinding, a flat
  single-step graph without If/Loop/Scan, and single-threaded use (`realtime-14`, `realtime-15`, both unchecked).
- **Precision:** CUDA autocast defaults to float16; bf16 must be passed explicitly; float64 ops are not autocast; physics
  residuals, integrator state and thresholds should stay in float32/float64 outside autocast (`realtime-21`).
- Override 6 records the approved plan default: the streaming kernel device (numba CPU vs CUDA graphs / ORT-CUDA) is
  decided by measurement. The plan text adds that the option meeting the gate wins and that this ADR carries the numbers.

## Decision

1. **Learned components** (black-box baselines, physics guards, learned residuals) train and batch-infer on CUDA with
   `torch.amp.autocast('cuda', dtype=torch.bfloat16)`. `torch.cuda.amp` is not used.
2. **Physics is not autocast.** Physics kernels run in float64; GPU batch dynamics may use float32 with float64
   accumulators (`docs/architecture.md` "GPU paths"; `CLAUDE.md`). This is the documented, justified exception.
3. **Offline GPU work** (ensembles, RBPF, DE-MCz/SBC likelihood batches, attribution coalitions, Pareto Monte Carlo)
   runs on CUDA via torch 2.8 cu129, `torch.compile` with triton-windows 3.4.x, memory fraction 0.8, chunked launches.
4. **Streaming device is an open measured choice.** Three candidates are benchmarked under the G10 protocol at M10:
   (a) numba CPU kernel (ADR-0001); (b) `torch.compile(mode='reduce-overhead')` CUDA graphs with static shapes, state in
   GPU buffers, `cudagraph_mark_step_begin` and branch-free relaxations; (c) ORT CUDA EP with IOBinding on a single-step
   ONNX cell with explicit state I/O, in a separate CUDA-12 venv (ADR-0009).
5. **Selection rule:** the device that meets the G10 gates is adopted, and this ADR is amended with the measured numbers
   from `validation/reports/*.json`. The approved plan gives no tie-break if several candidates pass, nor a fallback if
   none does; both are decided at M10 in the amendment. Until then the numba CPU kernel is the development default.
6. Runs with persistent NVML slowdown reasons are rejected; one GPU job at a time via the lock file.

## Consequences

- The `instructions.md` CUDA/AMP requirement is honoured for all learned components; the streaming deviation, if kept,
  rests on measured evidence, satisfying critic must-fix 7.
- G10 reports p50/p99 of both CUDA comparators against numba, besides the CPU gates (p99 ≤ 250 µs, p99.9 ≤ 600 µs,
  lateness > 1 ms ≤ 1e-5, zero allocations; RM4 public replay ≥ 50× and RM7 team replay ≥ 500× real time).
- A CUDA-graph kernel must re-express the data-dependent control flow of ADR-0001 and ADR-0002 (kerb branch-and-merge,
  contact, Newton stopping) with static shapes and branch-free relaxations (`realtime-08`); the numba vs torch
  equivalence gate (G4) then applies to the adopted device.
- Benchmark metadata must record HAGS state, timer resolution, power plan and NVML state (`docs/architecture.md`
  "Benchmark protocol"). The ORT comparator is in the MVP cut order; the torch CUDA-graph comparator remains.

## Alternatives considered

- **CUDA streaming as the mandated default.** Offered to the user as the alternative in the panel's open decisions; not
  adopted as a default before measurement, but it remains a candidate under the selection rule.
- **CPU streaming without any CUDA comparison.** Rejected: silent deviation from `instructions.md` (critic must-fix 7).
- **float16 autocast (default) or autocast over physics.** Rejected: bf16 is explicit; physics precision and invariants
  (ADR-0002) require float32/float64.
- **TensorRT-RTX EP.** Not planned: build-from-source and hardware-support contradictions (`realtime-17`).

## Evidence / KB ids

- KB: `realtime-05`, `realtime-06`, `realtime-07`, `realtime-08`, `realtime-09` (unchecked), `realtime-10`,
  `realtime-14` (unchecked), `realtime-15` (unchecked), `realtime-16`, `realtime-17`, `realtime-21`, `realtime-24`
  (unchecked), `realtime-29` (unverifiable estimates).
- `instructions.md` item 1; `docs/architecture.md` override 6, §5 item 10, "GPU paths", "Benchmark protocol", "Open
  decisions"; `docs/validation_gates.md` G10; `docs/roadmap.md` M10 and MVP cut order; `design_panel.md` "Critic" must_fix 7.

## Revisit trigger

- M10 G10 results are available (mandatory amendment with numbers and the adopted device).
- The G1 spike shows the CPU kernel cannot meet p99 ≤ 250 µs pinned even with RM4.
- A driver, torch or ORT upgrade changes launch latency materially, or the user requires CUDA streaming regardless.

## Amendment 1 (2026-09-16): M1 input note, no accepted GPU streaming measurement yet

### Context

- The M1 G1 spike (`validation/reports/spike_imm_latency.json`, run on 2026-09-14) has status `complete_contaminated`:
  `verdict.evidence_clean` is false because the timed CPU windows broke the pre-registered quiet-machine rules
  (`cpu_quality.issues`).
- Its only GPU measurement replays a hand-captured `torch.cuda.CUDAGraph` of eager ops (kernel launches per tick in
  `cuda.kernel_count_probe`). Decision 4 and G10 name different comparators: `torch.compile(mode='reduce-overhead')` CUDA
  graphs and ORT CUDA EP with IOBinding. Both GPU runs have `assessment.accepted` false (foreign GPU load before the run).
- `docs/audits/latency_spike.md` (section "ADR-0010 input") nevertheless calls the CPU streaming default "the measured
  leader" (review finding 53).

### Decision

1. The M1 input to this ADR is: **no accepted GPU streaming measurement yet.** The unfused CUDA-graph numbers are a
   rejected diagnostic and are never quoted as a device comparison.
2. The numba CPU kernel stays the development default under decision 5 as a default, not as a measured winner.
3. The IMM latency spike is re-run in an exclusive window after every other M1 lane has finished (orchestrator decision
   D12). Until that report exists, the G1 IMM spike item is not closed on the 2026-09-14 run and no RM4 decision
   (ADR-0001) is taken on it.
4. The device is chosen only from `torch.compile` reduce-overhead and ORT CUDA EP runs that pass the rejection rules
   (decision 6, G10), together with the numba baseline. Decision 5's selection rule is unchanged.

### Consequences

- No latency number from the 2026-09-14 run is quoted in this ADR; the D12 re-run report supersedes it.
- The "measured leader" wording in `docs/audits/latency_spike.md` is not ADR-0010 evidence. That audit belongs to the
  latency lane, which corrects it with the re-run.
- The `instructions.md` deviation traced in `docs/mandate_trace.yaml` (INS-ENV-01b) still rests on the pending M10
  measurement, not on M1 evidence.

### Alternatives considered

- Record the CPU kernel as the measured leader from the M1 spike: rejected; the GPU path measured was not a G10
  comparator and both of its runs were rejected.
- Wait for the D12 re-run before writing any M1 input: rejected; the audit wording needed an explicit correction now.

### Evidence / KB ids

- `validation/reports/spike_imm_latency.json`: `status` `complete_contaminated`; `verdict.evidence_clean` false;
  `verdict.cuda_graph_float64_accepted` false; `cuda.runs.float64.assessment` and `cuda.runs.float32.assessment` with
  `accepted` false; `cuda.kernel_count_probe`.
- KB `realtime-06` (launch-latency tails under display or other GPU load), `realtime-08` and `realtime-09` (CUDA-graph
  constraints, unchecked), `realtime-14` (ORT CUDA-graph mode, unchecked).

### Revisit trigger

- The D12 exclusive-window re-run report of the IMM latency spike.
- M10 G10 runs of the `torch.compile` reduce-overhead and ORT CUDA EP comparators (mandatory amendment with numbers).
