# FastF1 native-stream ingest audit

- **Milestone / gate:** M1, G1 (FastF1 items: ≥ 4 circuits × ≥ 10 clean laps with completeness ≥ 95 %, unit ratio, car–position offset)
- **Machine-readable report:** `validation/reports/audit_fastf1.json`, generated 2026-09-16T17:17:07Z (runtime 176.9 s). Every
  number below comes from it (rounded) or from a knowledge-base (KB) fact id. Its `source_manifest` records the SHA-256 of the
  15 generating sources, package and tool versions, the command line and `git_dirty = true` (the sources are untracked).
- **Completeness definition:** ADR-0012 as amended by orchestrator decision D2 (2026-09-16): shared feed-timestamp grid.
- **Code:** `tools/ingest_fastf1` (isolated FastF1 3.8.3 / pandas 2 environment) writes the store; `src/adtfs/data` (main
  environment, never imports FastF1) reads it. Command lines are in §11.
- **Data:** FastF1 3.8.3 / Formula 1 live timing. Licence `LicenseRef-F1-timing-data-rights-unclear`, research only (KB
  `telemetry-17`; `docs/license_register.md` §3.1). Raw data lives under `ADTFS_DATA_ROOT` and never enters git.

## Decision

**The FastF1 part of G1 passes** (`g1_fastf1.passed = true`): all four circuits pass every FastF1 criterion.

| circuit | clean laps | laps passing the D2 lap rule | completeness ≥ 10 laps | unit ratio | offset estimated | G1 flag (`g1_fastf1.circuits[].passed`) |
|---|---|---|---|---|---|---|
| Catalunya | 1271 | 1271 | pass | pass | pass | **pass** |
| Monza | 994 | 994 | pass | pass | pass | **pass** |
| Spa-Francorchamps | 877 | 877 | pass | pass | pass | **pass** |
| Spielberg | 1340 | 1340 | pass | pass | pass | **pass** |

- **Lap rule (D2).** For each stream (car, position), completeness = the car's measured samples inside the lap window divided
  by the distinct feed timestamps of that stream across all cars of the session inside the window. A clean lap passes when
  both streams reach 0.95 and the car has no gap > 1 s that is absent from the shared grid. The audit adds one precondition:
  the session's grid must be verified (§5.1); all 16 session-streams are.
- **Why every clean lap passes.** In every clean lap the car holds every feed timestamp of both streams (completeness exactly
  1.0, no car-specific gap). The shortfall that the first M1 report attributed to "missing samples" is the feed cadence
  itself, which the grid statistic does not penalize.
- **Feed-wide gaps are not loss.** Grid intervals > 1 s occur in 303–462 clean laps per circuit and stream (§5.2). They are
  reported as a feed-cadence statistic and still matter downstream ("no stall inference" windows).
- **Superseded definitions.** Nominal count, mean-interval count, median-interval count (the pre-D2 ADR text) and gap coverage
  remain in the report as labelled diagnostics without pass flags. Their operating characteristics are in §5.4.
- **Unit ratio.** Median of ≥ 1 km window ratios 0.9972 to 1.0044 per circuit (§6).
- **Offset.** Reported per session with drivers as clusters and a total uncertainty (§7). Cross-fitted session estimates
  range from +0.085 s to +0.151 s, with total sigma 0.013–0.034 s.

## 1. Scope

- **Sessions.** 2024 Qualifying and Race at four circuits, all loaded on the first try; no 2023 fallback was needed (§9).

  | circuit (live-timing short name) | event | location |
  |---|---|---|
  | Catalunya | Spanish Grand Prix | Barcelona |
  | Spielberg | Austrian Grand Prix | Spielberg (Red Bull Ring) |
  | Spa-Francorchamps | Belgian Grand Prix | Spa-Francorchamps |
  | Monza | Italian Grand Prix | Monza |

- **Drivers.** 20 drivers per session.
- **Store.** 674 files, 152.4 MB (`storage.raw_store_bytes`). The JSON HTTP cache is 154.3 MB. Both sit far inside the 20 GiB
  FastF1 budget (`docs/data_sources.md`).
- **Not covered.** The other G1 items (AC-gym, F3 TR, results archives, packs, licence register, spikes) belong to other lanes.

## 2. Ingestion method (`tools/ingest_fastf1`)

### 2.1 Native streams only

- Each session is loaded with `session.load(laps=True, telemetry=True, weather=False, messages=True)`.
- Only `Session.car_data[drv]`, `Session.pos_data[drv]` and `Session.laps` are exported.
- `get_telemetry`, `merge_channels` and `resample_channels` are never called (KB `telemetry-05`, `telemetry-11`).

### 2.2 Raw-stream cross-check

FastF1 3.8.3 changes the native streams in three ways (pinned by `tools/ingest_fastf1/tests/test_transform.py`): it casts
brake to `bool` (raw 104 becomes `True`), zero-fills rows for drivers missing from a feed entry, and truncates `Date` to
microseconds before rounding it to milliseconds. The tool decodes the cached `CarData.z` / `Position.z` pages itself (no
extra request) for the raw brake code and to verify FastF1's values: `n_raw_value_mismatches = 0` and
`n_raw_timestamps_missing_in_fastf1 = 0` for both streams at all circuits.

### 2.3 Row and channel policy

- **Rows.** FastF1 fill rows (`Source` not `car`/`pos`) are dropped and counted; rows are stably sorted by `Date` (KB
  `telemetry-04`); duplicate timestamps are dropped keeping the first occurrence.
- **Channels.**

  | channel | stored as | rule |
  |---|---|---|
  | Speed | `speed_mps` | ÷ 3.6 (KB `telemetry-03`) |
  | X, Y, Z | metres | × 0.1, from 1/10 m (KB `telemetry-03`, `telemetry-04`) |
  | Throttle | `throttle_pct` | values outside 0–100 become NaN, mask false (KB `telemetry-03`) |
  | Brake | `brake` | 1.0 for raw 100, 0.0 for raw 0, otherwise NaN, mask false (KB `telemetry-06`) |
  | nGear | `n_gear` | outside 0–8 becomes null (KB `telemetry-06`) |
  | positions | `x_m`, `y_m`, `z_m` | rows with X = Y = Z = 0 are masked (`xyz_measured = false`) |

### 2.4 Cache, allowlist, rate limits and provenance

- **No pickles.** The HTTP cache uses requests-cache's JSON serializer; FastF1 stage-2 `.ff1pkl` files are never read
  (`Cache.ci_mode`) or written (`_write_cache` is a no-op). `storage.http_cache_pickle_files = 0`. Per decision D5 (register
  Q2) this cache is first-party; only JSON values are ever decoded.
- **Allowlist.** Every request passes a host check: `livetiming.formula1.com`, `api.jolpi.ca` and `raw.githubusercontent.com`.
  On `raw.githubusercontent.com` only the path prefix `/theOehrly/f1schedule/` is allowed, the FastF1 3.8.3 default schedule
  backend registered in `docs/data_sources.md` ("FastF1 event-schedule data"). FastF1's silent fallback to
  `livetiming-mirror.fastf1.dev` is refused. No request was ever blocked.
- **Rate limits.** FastF1's own limiter (≥ 0.25 s between requests, ≤ 500 calls/h; KB `telemetry-15`) plus a pause between
  sessions; a tripped hard limit stops the plan instead of retrying.
- **Provenance.** Every data file has a sidecar with the frozen `ProvenanceRecord` fields (contracts 1.1.0).
  - Licence `LicenseRef-F1-timing-data-rights-unclear`; the prose "F1 timing data rights unclear; research only (KB
    telemetry-17)" is in `notes`. The 336 session sidecars were relabelled in place by
    `adtfs-ingest-fastf1 maintain-store --relabel-sidecars`, which re-hashed every data file first.
  - The attempt ledger `raw/fastf1/ingest_attempts.jsonl` and the HTTP cache `cache/fastf1/fastf1_http_cache_json.sqlite` now
    have sidecars. Both files change with every ingest run, so the CLI re-hashes them after each run
    (`storage.ledger.verified = true`, `storage.http_cache.verified = true`). The cache sidecar records 89 cached responses
    (76 `livetiming.formula1.com`, 12 `api.jolpi.ca`, 1 `raw.githubusercontent.com`), licence
    `LicenseRef-F1-timing-data-rights-unclear AND LicenseRef-Jolpica-F1-data-unverified`, and that the schedule JSON has no
    recorded licence.
  - `tests/unit/data/test_fastf1_audit.py` (marker `data`) validates every session sidecar against `ProvenanceRecord`.

### 2.5 Parquet contract and stream frames

| file | schema id | columns |
|---|---|---|
| `car_NN.parquet` | `adtfs.fastf1.car.v1` | `t_ns` (int64 UTC epoch ns from `Date`), `session_time_ns`, `speed_mps`, `rpm`, `n_gear`, `throttle_pct`, `brake`, `brake_raw`, `drs`, `speed_measured`, `rpm_measured`, `gear_measured`, `throttle_measured`, `brake_measured`, `drs_measured` |
| `pos_NN.parquet` | `adtfs.fastf1.pos.v1` | `t_ns`, `session_time_ns`, `x_m`, `y_m`, `z_m`, `status`, `xyz_measured` |
| `laps.parquet` | `adtfs.fastf1.laps.v1` | lap timing, sectors, pit times, track status, accuracy/deletion flags, tyre and speed-trap columns |

The store format is the ingest tool's; downstream layers read it as contract stream frames (§8).

## 3. Findings on the native streams

| circuit | car rows written | FastF1 fill rows dropped (car / pos) | duplicate timestamps dropped | throttle invalid | brake invalid | X = Y = Z = 0 rows | gear invalid |
|---|---|---|---|---|---|---|---|
| Catalunya | 1023020 | 0 / 0 | 0 | 183211 | 183282 | 140113 | 0 |
| Monza | 932480 | 0 / 0 | 0 | 179403 | 179502 | 120261 | 0 |
| Spa-Francorchamps | 957100 | 0 / 0 | 0 | 117497 | 117593 | 110540 | 0 |
| Spielberg | 986094 | 5886 / 6174 | 0 | 170515 | 170624 | 118357 | 27 |

- **Brake code 104.** Every invalid brake and throttle value carries raw code 104; the KB documents 104 only for throttle
  (`telemetry-03`). FastF1's `Brake` column reports these samples as `True`, which is why the brake channel comes from the raw
  code.
- **Positions.** X = Y = Z = 0 rows are masked; none falls inside a clean lap. Every position sample reports `OnTrack`.
- **Fill rows** occur only at Spielberg; they are why a Spielberg car covers 0.98993 (race, car stream) of its session grid.

## 4. Clean laps

- **Criteria** (`adtfs.data.clean_laps`): `IsAccurate` true; `Deleted` known and false; no pit-in or pit-out time; track
  status only `'1'`; lap time and lap start date present; not generated by FastF1.
- **Lap window:** `[LapStartDate, LapStartDate + LapTime]`. Rejection counts overlap.

| circuit | laps | clean | not accurate | lap time missing | pit in / out | deleted | not green |
|---|---|---|---|---|---|---|---|
| Catalunya | 1567 | 1271 | 277 | 97 | 129 / 130 | 15 | 10 |
| Monza | 1284 | 994 | 265 | 100 | 123 / 122 | 15 | 24 |
| Spa-Francorchamps | 1189 | 877 | 285 | 117 | 119 / 118 | 11 | 19 |
| Spielberg | 1725 | 1340 | 352 | 117 | 154 / 154 | 18 | 49 |

## 5. Completeness (`adtfs.data.feed_grid`, diagnostics in `adtfs.data.completeness`)

### 5.1 Shared-grid check

The live-timing feed delivers one car-data and one position entry per timestamp for all cars, so D2 first verifies that the
timestamps are shared. For each car, the check measures the share of its timestamps that also appear for at least one other
car (leave-one-out; with the car itself included the share would be 1 by construction). A tolerance grid (1 ms) is built
only if the pooled share is below 0.99.

- All 16 session-streams: 20 cars, leave-one-out share **1.0000** (pooled and per car minimum), exact grid (tolerance 0),
  verified. The median grid interval is 0.240 s in every session and stream.
- Grid coverage per car is 1.0 except at Spielberg: 0.99932 (qualifying, position) and 0.98993 / 0.98997 (race, car /
  position), from the dropped FastF1 fill rows (§3).
- The grid holds every stored row of the stream, valid or not. The numerator counts measured samples only (`speed_measured`,
  `xyz_measured`).

### 5.2 Primary results

| circuit | clean laps | car completeness min | position completeness min | laps with a car-specific gap | laps with feed-wide gaps (car / pos) | longest feed interval in a clean lap (car / pos) |
|---|---|---|---|---|---|---|
| Catalunya | 1271 | 1.0 | 1.0 | 0 | 373 / 303 | 1.320 / 1.380 s |
| Monza | 994 | 1.0 | 1.0 | 0 | 317 / 282 | 1.320 / 1.380 s |
| Spa-Francorchamps | 877 | 1.0 | 1.0 | 0 | 403 / 462 | 5.507 / 1.301 s |
| Spielberg | 1340 | 1.0 | 1.0 | 0 | 424 / 377 | 1.440 / 1.260 s |

- **Gap classification.** A car interval is a car-specific gap when, after subtracting the feed-wide gaps (grid intervals
  > 1 s) it contains, it is still longer than 1 s. Such an interval always skips grid points the feed delivered. The per-lap
  table (`ADTFS_DATA_ROOT/processed/audits/fastf1/audit_fastf1_laps.parquet`) holds grid points, samples, completeness,
  car-specific and feed-wide gap statistics per stream.
- **Unit test pin.** `tests/unit/data/test_fastf1_feed_grid.py` pins the statistic on skewed, 40 ms-quantized intervals
  whose median (240 ms) differs from the mean (270 ms): the grid value equals samples / grid points exactly, the
  median-interval count flags a car that misses nothing, and the mean reference absorbs isolated loss.

### 5.3 Diagnostics (no pass flags)

| circuit | nominal count car / pos median | mean-interval count car / pos median (p05) | median-interval count car / pos median | gap coverage car / pos p05 |
|---|---|---|---|---|
| Catalunya | 0.9039 / 0.8463 | 0.9990 (0.9579) / 0.9947 (0.9590) | 0.9039 / 0.9233 | 0.9738 / 0.9809 |
| Monza | 0.8993 / 0.8484 | 0.9938 (0.9666) / 0.9958 (0.9707) | 0.8993 / 0.9256 | 0.9846 / 0.9746 |
| Spa-Francorchamps | 0.8995 / 0.8455 | 0.9924 (0.9665) / 0.9954 (0.9698) | 0.8995 / 0.9224 | 0.9670 / 0.9792 |
| Spielberg | 0.9048 / 0.8428 | 0.9958 (0.9564) / 0.9976 (0.9622) | 0.9048 / 0.9195 | 0.9713 / 0.9810 |

Reference intervals: nominal 0.240 / 0.220 s (KB `telemetry-04`); per-driver mean of intervals ≤ 1 s 0.2639–0.2656 s (car)
and 0.2574–0.2598 s (position); session-pooled median exactly 0.240 s for both streams in all eight sessions.

### 5.4 Operating characteristics

**Baseline:** clean laps whose car holds every grid timestamp of both streams and has no car-specific gap. All 4482 clean
laps qualify (1271 / 994 / 877 / 1340), so every incomplete flag on them is a false incomplete.

| statistic | false-incomplete laps | rate |
|---|---|---|
| **shared feed grid (primary, G1 lap rule)** | 0 / 4482 | 0.000 |
| nominal count | 4482 / 4482 | 1.000 |
| mean-interval count | 113 / 4482 | 0.025 (Catalunya 0.041, Monza 0.004, Spa 0.007, Spielberg 0.038) |
| median-interval count (pre-D2 ADR text) | 4477 / 4482 | 0.999 |
| gap coverage | 20 / 4482 | 0.004 (all at Spa-Francorchamps, from feed-wide gaps) |

**Detection** of injected loss on the 4482 baseline laps. One stream at a time loses ceil(level × its samples in the lap),
either a uniformly drawn subset (random) or one run of consecutive samples (burst); the other stream, the grid and the
diagnostic reference intervals stay fixed (seed 20260916). Rates are the share of laps flagged.

| stream | pattern | loss | primary (grid) | mean-interval | median-interval | nominal | gap coverage |
|---|---|---|---|---|---|---|---|
| car | random | 2 % | 0.037 | 0.129 | 1.000 | 1.000 | 0.005 |
| car | random | 5 % | 0.966 | 0.619 | 1.000 | 1.000 | 0.006 |
| car | random | 10 % | 1.000 | 0.9996 | 1.000 | 1.000 | 0.017 |
| car | burst | 2 % | 1.000 | 0.129 | 1.000 | 1.000 | 0.044 |
| car | burst | 5 % | 1.000 | 0.619 | 1.000 | 1.000 | 0.914 |
| car | burst | 10 % | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| position | random | 2 % | 0.037 | 0.099 | 1.000 | 1.000 | 0.004 |
| position | random | 5 % | 0.959 | 0.635 | 1.000 | 1.000 | 0.005 |
| position | random | 10 % | 1.000 | 1.000 | 1.000 | 1.000 | 0.012 |
| position | burst | 2 % | 1.000 | 0.099 | 1.000 | 1.000 | 0.041 |
| position | burst | 5 % | 1.000 | 0.635 | 1.000 | 1.000 | 0.904 |
| position | burst | 10 % | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **Reading.** Random loss of 2 % stays below the 5 % the gate tolerates and is correctly passed (flags at 2 % come from
  several adjacent drops forming a car-specific gap > 1 s). At 5 % the realized completeness is at or just below 0.95
  (median 0.9485), which the grid rule flags in 96–97 % of laps; the rest sit exactly on 0.95. Bursts of 2 % (about 7
  consecutive samples, roughly 2 s) are always caught by the gap rule.
- **Weak diagnostics.** The nominal and median-interval counts flag every lap, lossy or not, so they detect nothing. The
  mean-interval count misses 37–38 % of 5 % loss because the loss inflates the reference interval. Gap coverage misses
  sparse loss at every level (its few random-loss flags include the 20 Spa-Francorchamps baseline false incompletes).
- **Limit.** Loss shared by every car (a feed-wide gap) is invisible to any per-car statistic; it is reported as feed cadence.

## 6. Unit ratio (`adtfs.data.kinematic_consistency`)

- 3-D path length over consecutive measured position samples against the trapezoidal speed integral on native car samples,
  on consecutive windows of ≥ 1 km inside clean laps, never a single sample pair (KB `telemetry-09`). Windows touching an
  interval > 1 s are rejected.

| circuit | windows (rejected) | median | p05 | p95 | share within ±0.02 | planar (XY) median | whole-lap median (laps) | per-session medians Q / R |
|---|---|---|---|---|---|---|---|---|
| Catalunya | 4566 (518) | 0.9972 | 0.9856 | 1.0109 | 0.989 | 0.9969 | 0.9977 (823) | 0.9948 / 0.9974 |
| Monza | 4480 (490) | 1.0023 | 0.9908 | 1.0142 | 0.991 | 1.0023 | 1.0027 (589) | 1.0012 / 1.0024 |
| Spa-Francorchamps | 4605 (657) | 1.0044 | 0.9887 | 1.0174 | 0.975 | 1.0032 | 1.0032 (342) | 0.9997 / 1.0052 |
| Spielberg | 4703 (657) | 1.0009 | 0.9905 | 1.0125 | 0.998 | 0.9997 | 1.0011 (797) | 0.9991 / 1.0010 |

A wrong position unit would give a ratio of 10 or 0.1; the unit tests inject exactly that fault.

## 7. Car–position time offset (`adtfs.data.kinematic_consistency`, `adtfs.data.offset_stats`)

- **Sign.** A positive offset means car-stream timestamps are later than position-stream timestamps for the same motion.
- **Estimators per clean lap** (laps with a gap > 1 s in their ±3 s neighbourhood are not estimable): speed
  cross-correlation at cutoffs 0.3, 0.5, 0.7 and 1.0 Hz (zero-phase smoothing splines on both signals, ±1 s search, 20 ms
  grid with parabolic refinement), and distance matching (cumulative path length against the cumulative speed integral; no
  smoothing).
- **Smoothing and delay.** On synthetic streams with corner-speed amplitude modulation (85 m/s straights, −45 m/s² braking
  into 25–60 m/s corners), 40 ms-quantized clocks, 1 km/h and 0.1 m quantization, with and without 20 ms position jitter, the
  cross-correlation recovers an injected 0.1 s delay at 0.2, 0.3, 0.5 and 1.0 Hz (median error within ±0.01 s, ±0.02 s at
  0.2 Hz; `test_smoothing_adds_no_delay_on_corner_modulated_speed`). On real sessions the estimate moves with the cutoff, so
  the real streams are not related by one constant delay; the cutoff is a systematic uncertainty, not a neutral choice.
- **Session statistic.** The median of the per-driver median offsets, with a driver-cluster bootstrap (2000 replicates) for
  its standard deviation and 95 % interval.
- **Cross-fitted cutoff.** For each circuit the cutoff is chosen on the other three circuits only: the highest candidate
  whose median peak correlation over usable laps reaches 0.95 (keep as much bandwidth as the position noise allows). On the
  selection circuits the median peak correlation is 0.9953–0.9959 (0.3 Hz), 0.9884–0.9891 (0.5 Hz), 0.9701–0.9716 (0.7 Hz) and
  0.9210–0.9245 (1.0 Hz), so **0.7 Hz is selected for every circuit**. The 0.95 floor was declared at this close-out, after
  the first M1 run had shown the 0.5 Hz and 1.0 Hz correlations; the selection itself never sees the reported circuit. The
  pooled within-driver robust sigma falls monotonically as the cutoff is lowered (0.031–0.032 s at 0.3 Hz, 0.037–0.039 s at
  1.0 Hz), so
  a precision rule would always pick the most smoothed candidate; it is reported but not used.
- **Total uncertainty** = hypot(bootstrap sd, systematic); systematic = the largest difference between any method's session
  estimate (0.3/0.5/0.7/1.0 Hz, distance matching) and the cross-fitted estimate.

| session | cross-fitted estimate (0.7 Hz) | bootstrap 95 % interval | bootstrap sd | systematic | total sigma | drivers / usable laps | Kruskal–Wallis p across drivers (0.5 Hz) |
|---|---|---|---|---|---|---|---|
| Catalunya Q | +0.151 s | +0.141 … +0.165 | 0.006 | 0.034 | **0.034** | 20 / 51 | 0.079 |
| Catalunya R | +0.114 s | +0.111 … +0.118 | 0.002 | 0.027 | **0.027** | 20 / 753 | 4.5e-5 |
| Monza Q | +0.093 s | +0.086 … +0.109 | 0.006 | 0.030 | **0.030** | 20 / 56 | 0.73 |
| Monza R | +0.097 s | +0.091 … +0.099 | 0.002 | 0.029 | **0.029** | 20 / 517 | 0.068 |
| Spa-Francorchamps Q | +0.085 s | +0.073 … +0.094 | 0.005 | 0.012 | **0.013** | 20 / 42 | 0.77 |
| Spa-Francorchamps R | +0.089 s | +0.082 … +0.100 | 0.005 | 0.026 | **0.026** | 20 / 285 | 0.043 |
| Spielberg Q | +0.113 s | +0.094 … +0.120 | 0.007 | 0.023 | **0.024** | 20 / 55 | 0.47 |
| Spielberg R | +0.106 s | +0.099 … +0.110 | 0.003 | 0.013 | **0.013** | 20 / 710 | 1.5e-5 |

- **Sessions differ.** Qualifying minus race at 0.5 Hz, independent driver-cluster bootstraps: Catalunya +0.035 s
  (95 % +0.023 … +0.050), Monza +0.003 s (−0.007 … +0.013), Spa-Francorchamps −0.009 s (−0.024 … +0.007), Spielberg
  +0.005 s (−0.012 … +0.023). Pooling sessions per circuit is therefore not justified at Catalunya.
- **Drivers differ** within the Catalunya and Spielberg races (p 4.5e-5 and 1.5e-5). These p-values treat laps as
  independent and are optimistic; the cluster bootstrap is the reportable uncertainty.
- **Method spread.** The per-circuit medians of the pooled laps (kept for the G1 count) spread across methods by (0.034 / 0.037 / 0.023 / 0.021 s for Catalunya / Monza / Spa-Francorchamps / Spielberg); distance matching sits
  above cross-correlation at Catalunya and Spa and below it at Monza and Spielberg.
- **G1 'offset estimated'.** At least 10 usable `speed_xcorr_0.5hz` laps per circuit: 804 / 573 / 328 / 765 laps. The fixed
  0.5 Hz method is kept only for this count.
- **For M2.** Treat the offset as a per-session parameter with a prior centred on the cross-fitted session estimate and a
  width of at least its total sigma, or estimate it jointly with the timing-jitter term of `docs/equations.md` §1. Do not
  hard-code one value per circuit.

## 8. Stream-frame conformance (contracts 1.1.0)

- `configs/channel_maps/fastf1_native.yaml` is a `ChannelMap` (profile `fastf1_native`, UTC `Date` axis, research only) with
  canonical channels `speed` [m/s], `engine_speed` [rad/s], `gear`, `throttle` [fraction], `brake_on`, `drs`, `x`, `y`, `z`
  [m]. Nominal rates are the documentation values (KB `telemetry-04`) and are informational only.
- `adtfs.data.stream_frames.load_stream_frame` turns one driver-session of the store into a stream frame: `t_ns` int64,
  `source` string (`car`/`pos`), one float64 SI column per channel and a `<channel>__measured` bool mask, rows ordered by
  time, native timestamps only. It returns the matching `StreamFrameSpec` with session metadata, source-file SHA-256 and the
  measured median cadence per stream.
- **Result.** All 160 driver-sessions load as conformant frames: `StreamFrameSpec.check_columns` reports no problem, time is
  ordered, each source is strictly increasing, and masks and values agree (`stream_frame_conformance.n_frames = 160`,
  `n_frames_with_problems = 0`; also the `data`-marked `test_real_store_frames_conform`). Tests pin the map's scales against
  the ingest tool's conversion constants.

## 9. Ingest attempts

The ledger `ADTFS_DATA_ROOT/raw/fastf1/ingest_attempts.jsonl` is append-only and now holds 19 records.

| records | what | network requests |
|---|---|---|
| 1 | **backfill** (`record_type = backfill_unledgered_download`): the exploratory Spanish GP Qualifying download of 2026-09-14T08:11:04Z–08:11:19Z, before the ledger existed | 11 (9 livetiming, 1 Jolpica, 1 schedule JSON) |
| 2 | Spanish GP Qualifying: first single-session run and a forced re-run | 0 |
| 1 | `skipped_existing` for that session inside the G1 plan run | 0 |
| 7 | remaining sessions of the G1 plan run | 10–12 each |
| 8 | forced re-export of all eight sessions from the HTTP cache with the final tool version | 0 |

- **Backfill evidence.** URL, creation time and HTTP status of each cached response, read through a read-only SQLite
  connection with JSON decoding only. All 11 responses returned 200 from allowlisted hosts. Not recorded at the time and not
  reconstructable: blocked URLs, cache-miss probes and FastF1 warnings of that load.
- **FastF1 warnings.** 0–1 per Catalunya and Monza session, 0 and 4 at Spa (Q, R), 19 and 38 at Spielberg (Q, R), matching
  the Spielberg fill rows.

## 10. Deviations

1. **Grid precondition.** A lap passes only when both session grids are verified (≥ 2 cars, leave-one-out share ≥ 0.99).
   D2 does not state this; it only makes the rule stricter and holds for all 16 session-streams.
2. **Diagnostics.** Besides the nominal and mean-interval counts named in D2, the median-interval count (pre-D2 ADR text)
   and gap coverage are kept as diagnostics without pass flags, to document why they were superseded.
3. **Offset reporting.** Session estimates use a cross-fitted cutoff chosen by a correlation floor declared at the M1
   close-out (§7); the candidate set is 0.3/0.5/0.7/1.0 Hz (0.2 Hz dropped, 0.7 Hz added). The fixed 0.5 Hz method, chosen at
   the first M1 run on these sessions, only feeds the G1 count.
4. **Raw page decoding.** The tool decodes `CarData.z` / `Position.z` from its own HTTP cache for the brake code and value
   cross-checks; stored values still come from `Session.car_data` / `Session.pos_data`.
5. **Row handling.** FastF1 fill rows are dropped (counted); X = Y = Z = 0 position rows are masked; `t_ns` has millisecond
   resolution because FastF1 rounds `Date`.
6. **Extra output.** Per-lap results go to `ADTFS_DATA_ROOT/processed/audits/fastf1/audit_fastf1_laps.parquet` with a sidecar.

## 11. Reproduction

```powershell
# isolated FastF1 environment (tools/ingest_fastf1)
uv run adtfs-ingest-fastf1 g1-plan --season 2024 --fallback-season 2023 --sessions Q R `
    --out <home>\adtfs-data\raw\fastf1 --cache <home>\adtfs-data\cache\fastf1
# offline maintenance: licence ids, ledger backfill, ledger and cache sidecars
uv run adtfs-ingest-fastf1 maintain-store --relabel-sidecars --backfill-ledger `
    --out <home>\adtfs-data\raw\fastf1 --cache <home>\adtfs-data\cache\fastf1
# main environment (repository root)
uv run python -m adtfs.data.audit_fastf1 --root <home>/adtfs-data/raw/fastf1 `
    --cache <home>/adtfs-data/cache/fastf1 --out validation/reports/audit_fastf1.json
```

- **Idempotency.** Completed sessions are skipped unless `--force`; a forced re-export makes no network request while the
  cache holds the pages. The backfill is appended once.
- **Tests.** Tool: `uv run pytest` in `tools/ingest_fastf1` (offline). Main environment: `uv run pytest tests/unit/data`; the
  `data`-marked tests read the real store (sidecars against `ProvenanceRecord`, ledger and cache sidecars, the shared-grid
  precondition, raw cross-check counters, stream-frame conformance), and `test_committed_report_follows_the_d2_rule`
  re-derives the G1 block of the committed report.
