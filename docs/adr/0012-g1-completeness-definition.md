# ADR-0012: G1 completeness is measured against the measured stream rate, not the nominal 240/220 ms

- **Status:** Accepted (M1); amended 2026-09-16 (Amendment 1: shared feed-timestamp grid, orchestrator decision D2)
- **Date:** 2026-09-14 (amended 2026-09-16)
- **Owner:** Orchestrator
- **Related:** gate G1; ADR-0016; `validation/reports/audit_fastf1.json`; `docs/audits/fastf1_ingest_audit.md`; KB
  `telemetry-04`, `telemetry-07`; review findings 2, 3 and 16

Statements marked *[superseded by Amendment 1]* are kept for history and no longer apply.

## Context

- The G1 row requires "≥ 4 circuits × ≥ 10 clean laps with completeness ≥ 95 %". The M1 lane brief defined completeness as
  the sample count divided by the count expected from the *nominal* intervals (car ~240 ms, position ~220 ms, KB
  `telemetry-04`, "usually").
- On the 2024 Q/R sessions at Catalunya, Spielberg, Spa-Francorchamps and Monza the *measured* mean intervals are
  0.2639–0.2656 s (car) and 0.2574–0.2598 s (position) (`audit_fastf1.json`). Nominal-count completeness is therefore
  capped at about 0.90 (car) and 0.85 (position) even for a perfect feed, and no clean lap can reach 95 %.
- The nominal figure is a documentation approximation, not a property of the feed. A completeness metric must detect
  missing data, not penalize the feed's true cadence.

## Decision

1. *[superseded by Amendment 1]* **Primary G1 completeness = rate-normalized count**: samples in the clean lap divided by
   `lap_duration / median_interval_session_stream`, per stream (car, position), where the median interval is measured per
   session and stream. A clean lap is complete when both streams reach ≥ 0.95.
2. *[superseded by Amendment 1 as a gated criterion; the downstream flag is kept]* **Secondary (reported, also gated)**:
   gap coverage = fraction of the lap duration covered by inter-sample intervals ≤ 1 s. Laps with any interval > 1 s are
   flagged for "no stall inference" windows downstream (KB telemetry verifier note on > 1 s gaps).
3. The nominal-count metric stays in the report as a diagnostic and is never quoted as a pass/fail figure.
4. *[superseded by Amendment 1]* G1 passes the FastF1 item when ≥ 4 circuits each have ≥ 10 clean laps that are complete
   under decision 1 and have gap coverage ≥ 0.95.

## Consequences

- *[superseded by Amendment 1]* G1 becomes achievable without weakening its purpose: dropped samples still lower the
  rate-normalized count.
- Downstream estimators must use the measured per-session cadence, never the nominal 240/220 ms.

## Alternatives considered

- Keep the nominal definition and waive the item: rejected, the metric would be wrong by construction.
- Gap coverage only: rejected as primary because it ignores sparse-but-regular dropouts shorter than 1 s.

## Evidence

- *[superseded by Amendment 1: these counts came from an implementation that used the per-driver mean of intervals ≤ 1 s,
  not the median of decision 1 (review findings 2 and 3)]* `validation/reports/audit_fastf1.json` (rate-normalized
  complete clean laps 1219/990/871/1289; gap coverage 1271/994/857/1340 for Catalunya/Monza/Spa/Spielberg).

## Revisit trigger

- A FastF1/OpenF1 feed change that alters the cadence, or ingestion of a new season with a different median interval.

## Amendment 1 (2026-09-16): completeness against the shared feed-timestamp grid

### Context

- Decision 1 named the session median interval, but the code used the per-driver mean of intervals ≤ 1 s, and the
  Evidence counts came from that code (review findings 2 and 3). The two statistics differ because feed intervals are
  skewed and quantized (KB `telemetry-07`). The session-pooled median is exactly 0.24 s for both streams in all 8 sessions,
  so a median-based count flags laps that miss nothing. A mean-based reference absorbs the sub-second dropouts that it
  should detect.
- Both statistics turn a duration into an expected count. The feed gives a direct reference instead: within a session,
  all cars are sampled at the same feed timestamps.

### Decision

1. **Primary per-lap completeness**, per stream s ∈ {car, position}: the car's measured samples inside
   [LapStartDate, LapStartDate + LapTime] divided by the distinct feed timestamps of stream s across all cars of the same
   session inside that window.
2. **Grid verification.** A session-stream grid is used only if it holds ≥ 2 cars and its leave-one-out share (the fraction
   of a car's timestamps also present for another car) is ≥ 0.99. If the exact share is below 0.99, the grid is rebuilt with
   a 1 ms tolerance and the report says so. The share leaves the car out because it is 1 by construction otherwise.
3. **A clean lap passes** when both grids are verified, completeness is ≥ 0.95 for both streams, and the car has no
   gap > 1 s that is absent from the shared grid.
4. **Feed-wide gaps** (intervals > 1 s present in the grid) are reported per lap as a feed-cadence statistic, not as loss.
   Every interval > 1 s, car-specific or feed-wide, still marks a "no stall inference" window downstream (decision 2).
5. **Diagnostics without pass flags**, labelled in the report: nominal count (KB `telemetry-04`), per-driver mean-interval
   count, session-median-interval count (decision 1 as written) and gap coverage. None is quoted as a pass/fail figure.
6. **G1 FastF1 item:** ≥ 4 circuits, each with ≥ 10 clean laps that pass decision 3, together with the unit-ratio and offset
   criteria of the G1 row.
7. **Operating characteristics** are reported for the primary rule and every diagnostic: the false-incomplete rate on the
   real store, and the detection rate against injected random and burst loss of 2, 5 and 10 % per stream.
8. A unit test pins the statistic on skewed, quantized synthetic intervals whose median and mean differ
   (`tests/unit/data/test_fastf1_feed_grid.py`).

### Consequences

- Completeness no longer depends on an average interval, so text and code cannot disagree about which average is meant.
- Loss shared by every car of a session is invisible to any per-car statistic. It is reported as feed cadence and remains a
  downstream "no stall inference" window.
- The primary rule cannot flag a lap that holds every grid timestamp, so its false-incomplete rate on such laps is 0
  whenever the grids verify. That figure exposes the diagnostics' bias; it is not an independent test of specificity.
- The 0.95 threshold tolerates small scattered loss: 2 % random loss is rarely flagged, while a 2 % burst always is (it
  opens a car-specific gap > 1 s). Laps with 5 % random loss that pass sit at the threshold.
- The grid precondition is stricter than decision D2 alone: a session with one car or unshared timestamps fails its laps.

### Alternatives considered

- Keep decision 1 (session median interval): rejected; it flags 4,477 of 4,482 clean laps without car-specific loss.
- Per-driver mean of intervals ≤ 1 s (the pre-amendment code): rejected; it flags 113 of those laps and detects only 579
  of 4,482 laps with 2 % random car loss.
- Gap coverage as a gated secondary: rejected; it detects 75 of 4,482 laps with 10 % random car loss.

### Evidence / KB ids

`validation/reports/audit_fastf1.json` (generated 2026-09-16T17:17:07Z, `git_dirty` true; 2024 Q and R sessions):

- `g1_fastf1.passed` true; clean laps passing / clean laps: Catalunya 1271/1271, Monza 994/994, Spa-Francorchamps 877/877,
  Spielberg 1340/1340.
- Grids: leave-one-out share min 1.0000 with an exact grid in 4 of 4 session-streams at every circuit; grid median interval
  0.24 s for car and position in all 8 sessions (`circuits[].completeness.grid_checks`).
- Clean laps with feed-wide gaps > 1 s (car/position): Catalunya 373/303, Monza 317/282, Spa-Francorchamps 403/462,
  Spielberg 424/377.
- False-incomplete laps out of 4,482 clean laps without car-specific loss: primary 0; nominal count 4,482; mean-interval
  count 113; median-interval count 4,477; gap coverage 20.
- Detection, seed 20260916, removed samples = ceil(level × samples); laps flagged out of 4,482 by the primary rule
  (car/position): random 2 % 165/164, 5 % 4,331/4,298, 10 % 4,482/4,482; burst 2, 5 and 10 % 4,482/4,482. Diagnostics
  for random car loss at 2/5/10 %: mean-interval count 579/2,774/4,480; gap coverage 22/25/75. Gap coverage for a 5 % car
  burst: 4,097.
- KB `telemetry-04` (nominal intervals, "usually"), `telemetry-07` (measured irregular intervals).

### Revisit trigger

- Cars of a session no longer share feed timestamps (leave-one-out share < 0.99 even with a 1 ms tolerance).
- A FastF1 change to fill rows or timestamps, or a season or series with a different feed structure.
