# Audit: shared-covariance IMM latency spike and CPU-set map (M1, lane `latency`)

- **Date:** 2026-09-14.
- **Gate context (`docs/validation_gates.md` G1):**
  - "CPU-set map recorded";
  - spike "shared-covariance IMM p99 ≤ 250 µs pinned (else RM4 ADR)";
  - a G10 preview only, with no G10 claim;
  - ADR-0001 (RM4 fallback) and ADR-0010 (streaming device chosen by measurement).
- **Reports.** Every number below comes from one of two files:
  - `validation/reports/spike_cpu_sets.json`: run 2026-09-14T11:21:51Z to 11:22:03Z;
  - `validation/reports/spike_imm_latency.json`: evidence run 11:06:53Z to 11:14:42Z, plus a supplementary CUDA
    kernel-count probe at 11:22:16Z that is logged in `supplementary_runs`.
- **Code state.**
  - git HEAD `6c7ad0511c42de64e8a21e68ccdc771ddaa72bff`. The lane is uncommitted, so HEAD does not pin the benchmark
    code.
  - The source manifest (SHA-256 and mtime per lane file) is stored in both reports. It shows that the timed code
    (`imm_kernel.py`) and the scenario (`imm_scenario.py`) were last modified before the evidence run.
  - Files changed afterwards received additions only: the kernel-count probe, the processor-power snapshot and the
    speed-probe summary. The CPU-set report was re-run after those changes.
- **Evidence grade.** Machine measurements on a synthetic replay scenario. No vehicle data was used, and nothing was
  downloaded.
- **Status.** `complete_contaminated`: the exclusive window was not quiet (section 5).

## Summary

| Item | Result |
|---|---|
| CPU-set map | LPs 0–7 have EfficiencyClass 1 and last-level cache 0: Zen 5, 4 cores. LPs 8–19 have EfficiencyClass 0 and cache 8: Zen 5c, 6 cores. LP 2 is on core 2 with SMT sibling LP 3 and is not parked |
| Timer, power, HAGS, AC | System timer 15.625 ms (finest 0.5 ms). Balanced plan, no power-mode overlay. `HwSchMode` absent, while D3DKMT reports hardware scheduling enabled on both GPUs. AC online, battery 100 % |
| **G1 latency** (adaptive tick, pinned LP 2, HIGH priority, 1e6 ticks) | **p50 12.1 µs, p99 20.0 µs, p99.9 29.3 µs**, max 5944.9 µs. The target of p99 ≤ 250 µs is met with a margin factor of 12.5 |
| Worst cases | 6 Newton corrections every tick: p99 29.5 µs. Kerb branch with two mechanical copies: p99 40.6 µs |
| Allocations | 0 NRT allocations inside ticks. The 15 per call are numba's argument wrappers at the Python boundary |
| Paced 1 kHz run, 120 s | **58 of 120,000 ticks emitted more than 1 ms late (4.83e-4)**, in 15 stall events. Arrival-to-start lateness reached 15.5 ms. Compute stayed small (p99.9 48.7 µs) |
| CUDA-graph comparator, float64 | Replay + synchronize: p50 5816.1 µs, p99 14330.0 µs. 2,969 CUDA kernels per tick. **Run rejected**: the GPU was 30–35 % busy with a foreign workload before it started |
| Contamination | All timed CPU windows violated the pre-registered quiet-machine rules: other LPs 57.6–94.9 % busy, SMT sibling 40.9–95.2 % busy |

**Verdict.**
- **G1.** The shared-covariance IMM prototype tick meets p99 ≤ 250 µs pinned to a Zen 5 LP. **No RM4 fallback ADR is
  recommended.** Because every window was contaminated, the verdict is provisional until a re-run in a quiet window
  confirms it.
- **G10 preview.** p99.9 ≤ 600 µs and zero allocations both hold. The paced lateness fraction (4.83e-4) exceeds the
  G10 limit (1e-5) under this load; this is the main latency risk to track.

## 1. CPU-set map and machine state (`spike_cpu_sets.json`)

`benchmarks/cpu_sets.py` reads `GetSystemCpuSetInformation` through ctypes and walks the records by their `Size`
field.

| Label | Logical processors | Cores (CoreIndex) | EfficiencyClass | LastLevelCacheIndex | SchedulingClass |
|---|---|---|---|---|---|
| Zen 5 | 0–7 | 0, 2, 4, 6 | 1 | 0 | 0 |
| Zen 5c | 8–19 | 8, 10, 12, 14, 16, 18 | 0 | 8 | 1 |

- **Labels.** Windows defines a higher EfficiencyClass as a higher-performance processor. The labels follow
  `docs/architecture.md` ("Core pinning (machine verified)"); the KB has no fact id for the core composition of the
  Ryzen AI 9 365.
- **Speed probe** (14×14 LU, HIGH priority, thread pinned to each LP in turn, background load not controlled):
  - median of per-LP medians: 0.5825 µs per LU on Zen 5 (range 0.564–0.650) and 0.8535 µs on Zen 5c (0.836–0.923);
  - ratio 1.465 on medians and 1.515 on fastest deciles;
  - every Zen 5c median is slower than every Zen 5 median.
  - The probe is load-sensitive. Two earlier invocations made while this report was being built did not separate the
    classes on the fastest-decile statistic. Their outputs were overwritten and are not quoted; the probe corroborates
    the labels and does not define them.
- **In-run class check.** In `spike_imm_latency.json` the check uses the benchmark tick itself. The median was
  13.46 µs on LP 2, 19.43 µs on Zen 5c LP 10, then 13.20 µs on LP 2 again (ratio 1.458).
- **Timer.**
  - `NtQueryTimerResolution` reports current 15.625 ms, finest 0.5 ms and coarsest 15.625 ms.
  - `timeGetDevCaps` gives a minimum period of 1 ms.
  - The QPC frequency is 10,000,000 Hz, and `perf_counter` resolution is 1e-7 s (`realtime-19`, `realtime-20`).
  - Pacing uses busy-waiting, so the timer resolution does not limit it.
- **Power plan.** `powercfg /getactivescheme` reports GUID `381b4222-f694-41f0-9685-ff5bb260df2e`, localized name
  "Equilibrado", i.e. Balanced. The effective and actual power-mode overlays are both the all-zero GUID (no overlay).
- **Power status.** AC online, battery 100 %, battery saver off.
- **Processor power information** (`CallNtPowerInformation`) reports 2000 MHz as maximum, current and limit on every
  LP. The field does not distinguish core types and flags no capping.
- **HAGS.**
  - `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\HwSchMode` is absent, so the OS/driver default applies.
  - `D3DKMTQueryAdapterInfo` (WDDM 2.7 caps, raw value 11) reports hardware scheduling supported and enabled, but not
    enabled by default, on the NVIDIA RTX 5070 Laptop GPU and on the AMD Radeon 880M. A third adapter without display
    sources reports 0.
  - This decoding of the documented bit field is a best-effort cross-check (`realtime-07`).
- **GPU** (NVML, at the time of the CPU-set report): display active on the RTX 5070; 3 % utilization, 65 °C,
  7765 MiB used; enforced power limit 69.31 W; no clock-event reasons.

## 2. What was timed: the prototype tick

`benchmarks/spikes/imm_kernel.py` is an allocation-free numba prototype with the shapes and operation counts of the
planned streaming filter (`docs/architecture.md` "CPU kernel"; `docs/equations.md` §3, §5, §6; ADR-0001, ADR-0002).
Every function is `@njit(cache=True, nogil=True, fastmath=False)`, float64, and writes only into caller-provided
buffers. Its physics is a synthetic RM7-like stand-in: it is not the M3 vehicle model or the M4 estimator, and none of
its outputs are physical evidence.

One tick does, in order:

1. **Mode prediction, 3 regions × 2 modes.**
   - Stall-coordinate moments come from the mode-conditioned means x̄ ∓ μ·δx_r and the shared 14×14 covariance
     (dense quadratic forms).
   - 5-point Gauss–Hermite averages of the A→S hazard (switching, intrinsic λ₀ = c₀κ_env U/L_f, Rice term, in-band
     factor) and of the S→A hazard.
   - Mode-probability prediction, exact scaling of the offsets under mixing, convective attachment lag.
2. **Gonzalez discrete-gradient step** of a 14-state port-Hamiltonian model: heave, pitch, roll and 4 unsprung masses,
   with their momenta.
   - Force elements: springs with smooth packers (closed-form potentials), tyres, anti-roll bars, asymmetric dampers
     and implicit midpoint aero per region.
   - Newton on the discrete-gradient residual, with the damper tangent in the Jacobian and a dense 14×14 LU with
     partial pivoting.
   - Each pass evaluates the residual and factors the Jacobian. At most 6 corrections are made, followed by a final
     factorization.
3. **Propagation.** Φ = 2A⁻¹ − I is built from the final LU (14 solves). Offsets are propagated as
   δx_r ← Φ·δx_r + Δt·ΔF_r·g_r, and the covariance as P ← Φ P Φᵀ + Q (two dense products).
4. **Three sequential scalar Joseph updates**: damper pot FL, damper pot RR, pushrod load FL (EKF-linearized).
   - Each update also applies per-region innovation differences H·δx_r and log-likelihood ratios, with mode-probability
     updates, the corresponding mean shift and CUSUM accumulation.
   - The Joseph form is evaluated in its exact O(n²) expansion. A unit test checks it against the literal
     (I − kh)P(I − kh)ᵀ + krkᵀ.
5. **Cholesky positive-definiteness check** (jitter on failure) and the emitted outputs: front and rear ride height
   ± σ, P(S) per region, expected loss, NIS and maximum CUSUM.

**Variants timed:**
- `adaptive`: Newton stops on the scaled residual (the G1 primary).
- `fixed6`: exactly 6 corrections every tick, the worst case allowed by the spike brief.
- `kerb2`: two mechanical copies (no kerb / kerb strike), updated and moment-matched every tick. This is heavier than
  the planned merge at zone exit.
- `adaptive_sibling_guard`: `adaptive` with the SMT sibling occupied by this process (diagnostic, section 3).

**Not in the prototype, and not measured:**
- the exact kinematic predict with OU input biases;
- per-hole plank contact and wear accumulators;
- road shaping filters;
- the Newton bisection fallback and kerb substeps;
- ι_b table lookups, the event state machine and the provisional margin decomposition;
- asynchronous ingest of real logger rows.

G10 (M10) must time the real kernel with these parts.

**Checks** (`benchmarks/tests/test_imm_kernel.py`, `test_imm_torch.py`):
- the gradient and stiffness match finite differences of the energy;
- the returned discrete gradient satisfies ḡ·Δx = H(x′) − H(x) to 1e-9;
- the filter stays symmetric positive definite with bounded NIS over a synthetic lap;
- NRT allocations inside ticks are zero;
- the PyTorch tick reproduces the numba worst-case tick to ≤ 1e-9 relative, on CPU float64 and as a CUDA graph.

**Scenario** (`benchmarks/spikes/imm_scenario.py`): a lap-periodic synthetic replay of 131,072 rows at 1 kHz.
- **Speed and loads:** speed 38.0–82.0 m/s, |a_y| up to 20.7 m/s².
- **Road:** RMS 1 mm, six bumps, and four FIM-profile kerb zones of 250 rows (`docs/equations.md` §2); the truth
  uses three of them.
- **Truth:** a deterministic relay floor, integrated with the same step for three laps. The truth stalled fraction is
  19.0 % (L), 20.3 % (R) and 6.9 % (F), with minimum gaps 13.8 / 14.0 / 25.4 mm. The scaled state jump at the lap wrap
  is 1.9e-13.
- **Sourced scales:** overall mass 795 kg and wheelbase 3135 mm (`vehicle-05`). Rate magnitudes are sized to
  `vehicle-14` (inference, low confidence) and `vehicle-18` (unverifiable).
- **Everything else** is a spike assumption, listed with its provenance in the scenario module.

## 3. Protocol

The orchestrator `uv run python -m benchmarks.spikes.imm_latency` runs each phase in a separate child process. The
report records the git HEAD, the lane source manifest, the machine state before and after, and the child environment
(`NUMBA_NUM_THREADS=1`, `NUMBA_NRT_STATS=1`, BLAS/OpenMP threads 1).

- **`jit` child.** Deletes this lane's cached numba files (107 files) and times the cold compilation of the entry
  points.
- **`cpu` child.** Never imports torch.
  - **CPU-set check.** LP 2 must classify as Zen 5.
  - **Pinning.** Process and thread are pinned to LP 2 with the HIGH priority class. The process and thread also opt
    out of EcoQoS power throttling. Priority (`high`), affinity (`[2]`) and the current processor (2) are read back.
  - **Warm-up.** Cache-load time is measured, then 5e4 global warm-up ticks run.
  - **Timed variants.** Each variant restores the same post-warm-up state, runs 1e4 warm-up ticks, then 1e6 timed ticks.
  - **Timing.** Each tick is bracketed by two RDTSC reads inside the kernel and stored in a pre-touched array.
    `perf_counter_ns` brackets every 1000-tick chunk call. TSC ticks are converted with best-of-200 brackets against
    `perf_counter_ns` (1.996205 ticks/ns). GC is disabled during timed loops.
  - **Checks between chunks.** The current processor is checked every 10 chunks. Around each window the process
    snapshot records thread cycle time vs. TSC (scheduled fraction), context switches, page faults and NRT counters.
  - **Allocation probe.** 200 calls with 0 ticks vs 200 calls with 1000 ticks. Equal NRT counters mean zero
    allocations inside ticks.
  - **Paced run.** 120 s at 1 kHz with absolute TSC deadlines. The kernel busy-waits on RDTSC until each release.
    Arrival-to-start and arrival-to-emit lateness are recorded, and a miss is an emit lateness > 1 ms.
  - **Class check.** Section 1.
- **`adaptive_sibling_guard` (diagnostic).** A second thread of the same process spins with PAUSE on LP 3; it ran on
  LP 3 for 886,684,483 spins. At HIGH priority it keeps other processes off the sibling. It is not part of the G1
  verdict.
- **`cuda` child.**
  - **Setup.**
    - Holds `ADTFS_DATA_ROOT/.gpu.lock` (waited 0.002 s, released afterwards).
    - Takes 5 idle NVML samples under the lock, before creating a CUDA context.
    - Pins the main thread to LP 2 (HIGH) and confines driver threads to LPs 2, 4–7.
    - Runs torch 2.8.0+cu129 (CUDA 12.9) with 1 thread and TF32 matmul off (`realtime-22`).
  - **Capture.** The branch-free PyTorch tick (`benchmarks/spikes/imm_torch.py`, always 6 Newton corrections) is
    captured once with `torch.cuda.CUDAGraph` after 10 side-stream warm-up steps (`realtime-08`).
  - **Equivalence.** 1000 replays are checked against the numba `fixed6` reference.
  - **Timing.**
    - 500 warm-up replays, then 10,000 timed replays with `perf_counter_ns` around `replay()` +
      `torch.cuda.synchronize()`.
    - 2,000 further replays add the emit copy to pinned host memory.
    - All of this runs in float64 (physics convention, `realtime-21`) and float32 (reference). NVML is sampled every
      500 ticks, outside the timed calls.
  - **Reference.** 200 eager CPU float64 PyTorch ticks.
- **Load monitor.** A separate process pinned to Zen 5c LP 19 at BELOW_NORMAL priority samples per-LP utilization every
  second. Samples are summarized per timed window.

**Pre-registered rules** (constants in `imm_latency.py` and `gpu_guard.py`, fixed before the evidence run):

| Rule | Threshold |
|---|---|
| G1 target | adaptive tick compute p99 ≤ 250 µs |
| Quiet machine, per timed window | other LPs mean ≤ 10 %; SMT sibling mean ≤ 5 % (not applied to the guard variant); thread scheduled fraction ≥ 0.99; never off LP 2; AC power |
| GPU run rejected if | a SwPowerCap / SwThermalSlowdown / HwThermalSlowdown / HwSlowdown / HwPowerBrakeSlowdown reason appears in a timed sample; temperature ≥ 87 °C; idle utilization before the run > 5 % (`realtime-24`) |

The GPU rule set changed once, after the smoke run and before the evidence run. Under WDDM with the display on the
RTX 5070, NVML lists desktop graphics processes (explorer, dwm, Electron GPU processes) as compute processes, so a
process-list rule would reject every run on this laptop. The process names are still recorded.

## 4. CPU results (`spike_imm_latency.json` → `cpu`)

**Tick compute time (µs, 1,000,000 ticks per variant, pinned LP 2):**

| Variant | p50 | p90 | p99 | p99.9 | max | mean | std | p99 − p50 | > 250 µs | > 600 µs | > 1 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adaptive (G1) | 12.1 | 15.6 | **20.0** | 29.3 | 5944.9 | 12.4 | 8.7 | 7.9 | 17 | 5 | 2 |
| fixed6 | 17.2 | 23.9 | 29.5 | 38.7 | 5854.5 | 19.5 | 10.1 | 12.3 | 26 | 9 | 6 |
| kerb2 | 26.1 | 32.5 | 40.6 | 57.1 | 9740.9 | 27.7 | 14.7 | 14.5 | 52 | 14 | 7 |
| adaptive_sibling_guard | 12.3 | 14.3 | 16.4 | 20.3 | 12107.1 | 12.8 | 15.4 | 4.1 | 15 | 7 | 6 |

**Kernel counters and process deltas:**

| Variant | Newton corrections histogram 0…6 | not converged | Cholesky failures | in-kernel / chunk time | scheduled fraction | context switches | page faults | processor checks off LP 2 |
|---|---|---|---|---|---|---|---|---|
| adaptive | 0, 0, 816911, 177942, 4505, 465, 177 | 21 | 0 | 0.9962 | 0.99552 | 197 | 85 | 0 / 100 |
| fixed6 | 0, 0, 0, 0, 0, 0, 1000000 | 0 | 0 | 0.9975 | 0.99553 | 360 | 1 | 0 / 100 |
| kerb2 (2e6 updates) | 0, 0, 1626860, 361967, 9897, 936, 340 | 49 | 0 | 0.9979 | 0.99399 | 809 | 208 | 0 / 100 |
| adaptive_sibling_guard | 0, 0, 816911, 177942, 4505, 465, 177 | 21 | 0 | 0.9981 | 0.99526 | 198 | 3 | 0 / 100 |

- **Consistency.** The guard variant replays the adaptive trajectory, and its Newton histogram is identical to the
  adaptive one.
- **Tails.**
  - Exceedances above 250 µs are isolated: 17 events (longest run 1) in `adaptive`, and 51 events (longest run 2) in
    `kerb2`.
  - They and the maxima of 5.9–12.1 ms are consistent with the thread being descheduled. The measured scheduled
    fraction of about 0.995 means the thread lost about 0.5 % of wall time.
  - Occupying the sibling lowered p99 from 20.0 to 16.4 µs and p99.9 from 29.3 to 20.3 µs, even though the other LPs
    were busier in that window (94.7 % vs 67.6 %). Much of the adaptive tail is therefore SMT-sibling contention.
- **Allocations.**
  - The in-kernel allocations per tick are 0 for all four NRT counters (alloc, free, mi_alloc, mi_free). Both probe
    series counted 3000 of each (15 per call, the argument wrappers), and nothing is left unfreed.
  - `zero_steady_state_allocations: true`.
- **JIT.** Cold compilation took 13.0 s for `run_timed` and 13.2 s for `run_paced`. Loading from the cache took 0.054 s
  and 0.053 s, with one cache hit per dispatcher.

**Busy-wait paced run at 1 kHz (120,000 ticks, 120.049 s):**

| Metric (µs) | p50 | p90 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| arrival → emit lateness | 22.0 | 26.7 | 36.8 | 153.5 | 15518.4 |
| arrival → start lateness | 0.005 | — | 0.154 | 95.2 | 15491.5 |
| tick compute | 22.0 | — | 35.6 | 48.7 | 2097.2 |

- **Misses.** 58 ticks were emitted > 1 ms late, a fraction of 4.83e-4, in 15 events with a longest run of 15 ticks.
  55 ticks also *started* > 1 ms late.
- **Pattern.** The late ticks come in catch-up sequences that fall by about 1 ms per tick from a stall of up to
  15.5 ms (for example 11724 → 10740 → … µs). The thread was not running while deadlines passed; the ticks themselves
  are not long.
- **Chunk boundaries.** No miss fell on the first tick of a 1000-tick chunk, and the largest start lateness of those
  ticks was 4.17 µs. Python overhead between chunks is therefore not the cause.
- **Process deltas.** 1873 context switches, 208 page faults, scheduled fraction 0.99543.
- **Paced vs timed compute.** Compute p50 in the paced run (22.0 µs) is higher than in the continuous `adaptive` run
  (12.1 µs). The SMT sibling was busier during pacing (91.7 % vs 57.9 %), and the core idles in a busy-wait loop between
  ticks. That cold-cache explanation is a hypothesis; it was not isolated.

## 5. Contamination (why the verdict is provisional)

The window was exclusive with respect to project lanes, not to other processes.

**Load monitor, mean per-LP utilization in each timed window:**

| Window | Samples | benchmark LP 2 | SMT sibling LP 3 | other LPs | top external processes (mean % of one LP) |
|---|---|---|---|---|---|
| adaptive | 8 | 100.0 | 57.9 | 67.6 | llama-server 456.7, vmmemWSL 160.6 |
| fixed6 | 15 | 100.0 | 40.9 | 57.6 | llama-server 438.9, vmmemWSL 208.8, MemCompression 83.5 |
| kerb2 | 11 | 100.0 | 95.2 | 94.9 | llama-server 765.9, vmmemWSL 220.9 |
| adaptive_sibling_guard | 8 | 100.0 | 100.0 (guard thread) | 94.7 | llama-server 832.7, vmmemWSL 218.6 |
| paced | 70 | 100.0 | 91.7 | 91.7 | llama-server 869.5, vmmemWSL 150.4 |
| cuda phase | 121 | 99.0 | 92.0 | 91.7 | llama-server 836.4, vmmemWSL 156.9 |

- **Load sources.**
  - `llama-server` is a local Ollama model server doing CPU and GPU inference.
  - `vmmemWSL` is the WSL2 VM, which includes a Docker job of another project.
  - Several MCP servers and the Claude desktop app also ran, and memory compression was active.
  - None of these belong to this lane, and they were not stopped.
- **Rule violations.** Every CPU window broke the pre-registered other-LP rule (> 10 %), and every window except the
  guard variant broke the sibling rule (> 5 %). The scheduled-fraction, pinning and AC rules held.
- **Expected direction.** Background load is expected to lengthen latencies (SMT and cache contention, preemption), so
  the pass margin is probably conservative. A quiet run can change the tail, and above all the paced miss count.
- **Machine state.** The system background load was 54.2 % before the run and 85.5 % after.

## 6. CUDA-graph comparator (`spike_imm_latency.json` → `cuda`)

**Per tick, µs:**

| dtype | Replays | p50 | p90 | p99 | p99.9 | max | with emit copy: p50 / p99 | Equivalence vs numba `fixed6`, 1000 ticks (max relative diff x / P / emit) | Cholesky jitter events |
|---|---|---|---|---|---|---|---|---|---|
| float64 | 10,000 | 5816.1 | 8913.9 | 14330.0 | 17698.2 | 24492.5 | 5734.8 / 12419.4 | 1.5e-12 / 9.3e-12 / 1.2e-12 | 0 |
| float32 | 10,000 | 6170.5 | 9872.6 | 15894.4 | 20462.0 | 36262.9 | 6969.9 / 16961.1 | 8.9e-3 / 1.2e-2 / 1.0e-3 | 8211 of 12,500 replays |

- **Rejection.** Both runs are rejected under the pre-registered rules. Idle GPU utilization before the run was
  30–35 % (`llama-server` on the GPU). Across the 52 NVML samples no slowdown clock-event reason was active; the
  temperature was 65–70 °C, power 26.0–56.9 W, and the enforced limit 65.0–69.4 W.
- **Rejected numbers are informative.** They are not evidence for G10, but they are not uninformative:
  - Every one of the 10,000 float64 replays exceeded 1 ms; the minimum was 4213.6 µs.
  - The supplementary profiler probe counts **2,969 CUDA kernel launches per float64 tick** (2,995 GPU events,
    17 memcpy calls) and 2,998 per float32 tick.
  - At batch size 1, the graph replays about 3,000 tiny kernels per tick. This is the structural cost that `realtime-05`,
    `realtime-06` and `realtime-29` anticipated; the estimates in `realtime-29` are unverifiable, and this spike
    measured the cost instead.
  - Eager CPU PyTorch float64 took p50 11283.2 µs per tick (200 ticks).
- **float32 is not viable for this covariance form as written.** The positive-definiteness check needed jitter on
  8211 of 12,500 replays, and the state drifted by up to 1.2e-2 relative.

## 7. Implications and recommendations for the orchestrator

1. **G1.** Record the latency spike as met (p99 20.0 µs vs 250 µs), marked provisional, and do not write the RM4
   fallback ADR on this evidence. Before G1 is frozen, re-run
   `uv run python -m benchmarks.spikes.imm_latency` and `uv run python -m benchmarks.cpu_sets --speed-probe` in a quiet
   window:
   - without the Ollama server, the WSL2/Docker workloads or heavy desktop applications;
   - on AC power.

   Stopping those processes is the user's decision.
2. **G10 risk.** The paced lateness fraction (4.83e-4) comes from scheduling stalls of up to 15.5 ms of a pinned
   HIGH-priority thread, not from compute time. If it persists in a quiet window, M10 needs a measured mitigation;
   each option below changes system or user-level configuration and is not in this lane's authority:
   - keep the SMT sibling occupied, which this spike showed tightens the tail;
   - scheduler-class or MMCSS changes;
   - interrupt steering away from core 2.
3. **ADR-0010 input.**
   - At batch size 1 a manually captured CUDA graph of this tick issues about 3,000 kernels per replay and ran at
     milliseconds on this laptop. The run was rejected as contaminated, so this is not a clean measurement.
   - The CPU streaming default stays the measured leader.
   - A fused comparator (`torch.compile(mode="reduce-overhead")` with triton-windows, `realtime-10`) and ORT CUDA EP
     remain G10 work.
   - A clean-GPU re-run should also record whether the display is on the dGPU (`realtime-06`).
4. **Precision.** Keep the streaming covariance in float64. If a GPU path ever needs float32, it must use a square-root
   or UD covariance form, given the 8211 jitter events above.

## 8. Deviations from the plan

1. **Quiet window not available.** External processes loaded the CPU, SMT sibling and GPU (section 5). They were not
   stopped, and contamination was measured and reported instead. The SMT sibling LP 3 therefore was not idle, as
   `docs/architecture.md` requires.
2. **EcoQoS opt-out.** In addition to HIGH priority, the benchmark processes opted out of Windows EcoQoS throttling
   (per-process and per-thread HighQoS hint, no system setting). This is recorded in `pinning`.
3. **Newton tolerance.** The scaled-residual tolerance is 1e-10 instead of the 1e-13 of `docs/equations.md` §3.
   - While building the spike, the float64 roundoff floor of this residual scaling was measured at about 1e-13 to
     1e-12.
   - The cap is 6 corrections (lane brief), not 8.
   - `fixed6` bounds the cost of any tolerance within that cap.
4. **Kerb branching.** `kerb2` merges every tick instead of at zone exit (conservative).
5. **Added diagnostic.** `adaptive_sibling_guard` is not in the plan and does not enter the verdict.
6. **Paced run length.** 120 s (lane brief), not the G10 10 min; G10 lateness is previewed only.
7. **GPU rejection rule.** The process-list rule was replaced by the idle-utilization rule before the evidence run
   (section 3).
8. **Additional machine state.** Beyond the plan, the reports record the power-mode overlay, per-adapter D3DKMT
   scheduling state, processor power information and a lane source manifest.
9. **Supplementary probe.** The CUDA kernel count was measured at 11:22:16Z, after the evidence run had finished at
   11:14:42Z. It carries its own timestamps and manifest and was merged into the same report.
10. **Numba cache.** Scenario generation (`truth_run`, `measure_truth`) uses `cache=False`. Numba does not invalidate a
    cached caller when a callee in another module changes, and a stale cache was observed while building the spike.
    The timed kernel functions share one module and keep `cache=True`.

## 9. Limitations and observations outside the lane

- **Prototype, not the filter.** The timed code is the prototype tick of section 2, not the M4 estimator. Kinematic
  predict, contact, wear, road filters, bisection and the event logic are not included, and nothing here validates
  vehicle or floor physics.
- **Synthetic scenario.** The scenario is synthetic and shares its model with the filter (inverse crime). This is
  acceptable for a latency measurement only.
- **Type checking.** mypy is not clean on this lane: numba 0.67's typed `Dispatcher.__call__` rejects unpacked buffer
  tuples, and numba's config attributes are untyped. The project's mypy scope is `packages = ["adtfs"]`, so the gate is
  unaffected. Ruff check and format are clean, and all 47 lane tests pass: fast, slow and GPU.
- **Stray file outside the lane.** The repository root contains an untracked file `c_sep` that predates this lane's
  work. G0 `root_hygiene` will flag it; it was left untouched.

## 10. Reproduction

Run from the repository root in an exclusive, quiet window: no other lane, and no heavy desktop, LLM or VM workloads.
Use AC power and keep the GPU idle for the comparator.

```powershell
uv run python -m benchmarks.cpu_sets --speed-probe          # validation/reports/spike_cpu_sets.json
uv run python -m benchmarks.spikes.imm_latency              # validation/reports/spike_imm_latency.json (~10 min, incl. kernel count)
uv run python -m benchmarks.spikes.imm_latency --quick --out <scratch.json>   # smoke run, not evidence
uv run pytest benchmarks/tests -m "not gpu and not slow"    # fast tests
uv run pytest benchmarks/tests -m "slow or gpu"             # kernel, equivalence and CUDA-graph tests (GPU lock)
```

Lane files:
- `benchmarks/cpu_sets.py`, `benchmarks/lp_speed_probe.py`, `benchmarks/winproc.py`;
- `benchmarks/spikes/imm_kernel.py`, `imm_scenario.py`, `imm_torch.py`, `imm_latency.py`, `gpu_guard.py`,
  `latency_stats.py`, `load_monitor.py`;
- tests in `benchmarks/tests/`.
