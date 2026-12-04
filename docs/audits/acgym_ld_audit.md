# AssettoCorsaGym `.ld` channel, axis and ride-height audit

- **Milestone / gate:** M1, G1 (AC-gym item: `.ld` channel list and axis conventions)
- **Machine-readable report:** `validation/reports/audit_acgym.json` (schema version 2; every number below comes from it)
- **Tool:** `tools/ld_convert` (GPL-3.0, separate uv environment, run as an external process; see its `LICENSE-NOTICE.md`)
- **Main-environment checks:** `tests/unit/boundary/` (GPL boundary, file exchange, `acgym_ld` channel map)
- **Orchestrator decisions applied:** D1 (download hosts and file scope) and D9 (ride-height channels), 2026-09-16
- **Date:** 2026-09-16 (first version 2026-09-14)

## Decision

**Proceed.** The human Dallara F317 stints on Barcelona (BRN), Red Bull Ring (RBR) and Monza (MNZ) contain per-corner
suspension travel, CG height, pitch and roll (angles and rates), per-corner tyre load, speed and three-axis acceleration in
every one of the 114 stints. All five criteria in `recommendation.criteria` are true, and no body-channel sign decision is
left undecided (`recommendation.sign_decisions_not_agreed` is empty).

Four limits apply. They are part of the decision:

1. **Damper-potentiometer truth reduces to suspension travel.** There is no separate damper-position or damper-velocity
   channel (`missing_required_concepts = ["damper_potentiometer"]`). §4.4 explains why.
2. **The `Ride Height` channels are not independent information.** With all four tyres loaded, a fixed linear map of the
   exported suspension travel and tyre loaded radius, fitted on BRN and RBR, reproduces the Monza ride heights with a
   pooled R² of 0.999058 (front) and 0.999051 (rear) (§7). Under ADR-0013 as amended by D9 they stay datum-free simulator
   data and are never absolute ride-height, clearance or stall truth.
3. **Pitch and roll are world attitudes.** They include road grade and bank (§6.3). They are not body attitude relative to
   the road.
4. **Individual stints often cannot vote.** 53 of 114 stints have fewer than 5 lap blocks for the row-based sign tests, and
   43 stints come from one recording session (BRN/20240426_XX). The sign decisions therefore rest on significant votes
   counted per session (§6).

## 1. Scope and rules applied

- **Question.** Can AssettoCorsaGym serve as suspension-travel, damper and CG-height truth, and what do its `Ride Height`
  channels add?
  - The KB lists SuspensionTravel, wheel load, loaded radius and CG height among the recorded channels, with a 25 Hz control
    rate and 300 Hz AC physics (KB `groundtruth-12`, unchecked).
  - Dataset licence: CC BY 4.0 (KB `groundtruth-13`, unchecked).
- **No pickles.**
  - Third-party `.pkl` files were neither downloaded nor opened (lead-engineer override 4, ADR-0009), and the downloader
    refuses them. `downloads.pickle_files_on_disk` is empty.
  - The G1 wording about a `.pkl` static scan and sandboxed load is superseded by override 4.
- **Downloads (D1).**
  - `us.aws.cdn.hf.co` is a redirect-only host: never requested directly, and followed only in a redirect chain that starts
    at `huggingface.co` (`docs/data_sources.md`, Download allowlist). The 114 `.ld` files downloaded through it are accepted.
  - File scope: `.ld`, `.ldx` and `laps_info.csv` of Dallara F317 human sessions on BRN, RBR and MNZ. The code repository's
    `data/paths.yml` is a YAML index read with `yaml.safe_load` only.
- **GPL isolation.**
  - ldparser (gotzl/ldparser, GPL-3.0) is imported only inside `tools/ld_convert`.
  - `tests/unit/boundary/test_gpl_boundary.py` runs in the main environment. It parses every Python file under `src/`,
    `tests/`, `spikes/`, `benchmarks/`, `validation/` and the other `tools/` projects with the AST. It catches
    `import os, ldparser`, `from ld_convert... import`, `importlib.import_module(...)`, `__import__(...)` and
    `runpy.run_module(...)` with either name. It also asserts that neither module is importable
    (`importlib.util.find_spec`), that neither distribution is installed, that no `.pth` file names them, that the root
    `pyproject.toml` and `uv.lock` do not depend on them, and that importing every `adtfs` module loads neither.
  - `tools/ld_convert/tests/test_boundary.py` keeps its tool-side checks.
  - The main-environment file-exchange check is a committed script (§11).

## 2. Method

| Step | Command | Output |
|---|---|---|
| Listing | `uv run ld-convert list` (inside `tools/ld_convert`) | `raw/acgym/listing.json`; reference `data/paths.yml`; sidecars for both |
| Download | `uv run ld-convert download --all-human` | `.ld`, `.ldx` and `laps_info.csv` of all human sessions, after a budget check; refuses non-human sessions |
| D1 sidecar backfill | `uv run ld-convert backfill-final-host` | Adds `final_host` to the sidecars written before D1, from the host chain recorded in their notes; no network access |
| Conversion | `uv run ld-convert convert-sessions --all-human` | `processed/acgym/dallara_f317/<TRACK>/<session>/stint_<n>/channels.json` and `rate_<Hz>hz.parquet`, with sidecars |
| Audit | `uv run ld-convert audit --report ../../validation/reports/audit_acgym.json` | The report, with `source_manifest` |
| Exchange check | `uv run python tests/unit/boundary/acgym_exchange_check.py` (repository root, main environment) | Section `main_env_file_exchange_check` merged into the report |

Paths in the Output column are relative to `ADTFS_DATA_ROOT`, except the report.

**Pins.**

- ldparser commit `57935b7d7b15cce2532a593afba66728dc0927fe`. The build hook checks the SHA-256 of `ldparser.py`
  (`df453e0b…`) and of `LICENSE` (the GPL v3 text, `3972dc97…`). All 114 manifests record this commit with
  `matches_pinned_sha256 = true` (`conversion.converter_versions`).
- Dataset revision `ad1df12c49cce10f159ba31967744750bb9edd8b`.
- Code repository commit `ef0fa502bdd257fc2affad9361c02b3dbdfe1632`, used only for `data/paths.yml`.

**Human selection.** A session counts as human when `data/paths.yml` labels it `human` and its id carries no controller
token (SAC, MPC, ACAI, ensemble).

**Sign references.** Every sign is tested against a physical reference, never against a channel name:

- Lateral load transfer: right-minus-left tyre load is positive in a left turn.
- Brake dive and squat: the front suspension compresses relative to the rear under deceleration.
- Vertical load: tyre normal load rises when the car is accelerated upward.
- Same-position lap differencing: comparing the same track position on different laps cancels road grade, bank and
  crossfall. This test needs at least 100 position-matched pairs per stint.

**Uncertainty of the sign tests** (`audit_parameters.sign_test_uncertainty`; finding 32).

- Each test statistic (a correlation, a slope or the grade coefficient) gets a block-bootstrap standard error with 1,000
  replicates. The blocks are laps (lap-time resets); position-matched pairs are grouped by lap pair. The seed is taken from
  the stint's source SHA-256, so reruns reproduce the report.
- A stint votes only when at least 5 blocks hold enough data (10 s of rows, 10 one-second windows or 20 pairs).
- A vote is `agree` or `contrary` only when `estimate ± z · se` excludes zero, with z Bonferroni-split over the stints
  that can vote on that test (for example z = 3.346065 for 61 stints). Otherwise the vote is `undetermined`.
- A decision is `agree` when no stint is significantly contrary and at least one recording session per track agrees
  significantly. Votes are also counted per session, because all 114 stints share one channel schema and the convention
  cannot differ between them.
- The meaning of the grade coefficient and of the XY heading test depends on whether Car Coord Z points up. Both are
  derived from the global up decision (`axis_conventions.decisions.derived`), never from a stint's own up vote.

**Ride-height dependence** (`ride_height_dependence`, `audit_parameters.ride_height_dependence`; D9, finding 7): §7.

**Source manifests.** The report's `source_manifest` holds the SHA-256 of every `tools/ld_convert` module, its
`pyproject.toml` and `uv.lock`, the package versions, the UTC time and the git state (`git_dirty = true`: the sources are
untracked). The exchange-check section has its own `source_manifest` for its script and the channel map.

All thresholds, windows and matching distances are recorded in the report section `audit_parameters`.

## 3. Dataset, selection and downloads

**Dataset at the pinned revision.**

- 17,624 entries with 146,957,323,796 bytes of files. KB `groundtruth-13` estimates about 120 GB for a full clone.
- 15,882 `.pkl` files (143,432,287,165 bytes) and 202 `.ld` files (2,213,811,866 bytes) across all cars and tracks.
- The card licence is `cc-by-4.0`, and the card mentions a telemetry rate of `50Hz`.

| Track | F317 sessions | Human `.ld` stints | Human `.ld` bytes | Non-human sessions |
|---|---|---|---|---|
| BRN | 19 | 70 | 574,552,428 | 20240311_SAC, 20240325_SAC_10M |
| RBR | 19 | 25 | 273,090,052 | 20240330_SAC_10M |
| MNZ | 17 | 19 | 241,878,410 | 20240328_SAC_10M, 20240501_MPC |

The 114 human stints come from 50 recording sessions (`selection.human_sessions`, `conversion.recording_sessions`).

**Label issues** (`selection.label_discrepancies`):

- MNZ `20240501_MPC` is labelled `human` in `paths.yml`, but its id marks an MPC controller. It is excluded.
- BRN `20240311_ACAI` is listed in `paths.yml` but absent on Hugging Face.

**Downloads** (`downloads`).

- **Files.** 259 files, 1,089,636,590 bytes, against a 10,000,000,000-byte budget: 114 `.ld` (1,089,520,890 bytes),
  115 `.ldx` (103,905 bytes) and 30 `laps_info.csv` (11,795 bytes) (`present_by_type`).
- **Verification.** 114 files match the LFS SHA-256 published in the repository tree, and 145 small files match their git
  blob SHA-1. Every sidecar verifies.
- **Hosts (D1).** Every request went to `huggingface.co` under the allowlisted path prefix
  (`request_urls_outside_docs_allowlist` is empty). The recorded chains are `huggingface.co -> us.aws.cdn.hf.co` (114 `.ld`
  files) and `huggingface.co -> huggingface.co` (145 small files). `hosts_outside_docs_allowlist` is empty and
  `redirect_only_host_violations` is 0.
- **`final_host` field.** All 259 download sidecars now carry `final_host` (`us.aws.cdn.hf.co` 114, `huggingface.co`
  145), and it agrees with the recorded chain in all 259 (`final_host_consistent_with_recorded_chain`). The field was
  backfilled from the notes without downloading again; each backfilled sidecar says so in its notes.
- **Open detail.** The 145 same-host redirects stayed on `huggingface.co`, but their redirect paths were not recorded
  before D1. Conformance to the path-prefixed `huggingface.co` entries is therefore verified for the request URLs only.
  The downloader now checks every hop against host and path prefix and fails closed on anything else
  (`same_host_redirect_note`).
- **Reference index.** `data/paths.yml` was requested from `raw.githubusercontent.com` without a redirect (`final_host` is
  null), its sidecar verifies, and it is parsed with `yaml.safe_load` only (`reference_index_paths_yml`).

**Main-environment exchange check:** §11.

## 4. Channel inventory

All 114 stints share one schema: 169 channels with identical names, short names and units
(`conversion.schema_identical_across_stints`). The sample header reads "AC v1.16.4 data exported using ACTI v1.1.2". The
Parquet export totals 889,229,038 bytes. The full channel list of the sample stint, with units, is in
`channels.inventory_sample_stint`.

### 4.1 Channels for the audit question

The quantization step (LSB) varies per file because ACTI stores integer codes with a per-file shift and scale. No stint
reaches the integer limits on any listed channel (`channels.encoding_across_stints`, `saturated_fraction_max = 0`).

| Concept | Channels (unit) | Stints with channel | LSB range across stints |
|---|---|---|---|
| Suspension travel | Suspension Travel FL/FR/RL/RR (mm) | 114 | 0.000333–0.0025 mm |
| Damper potentiometer | none | 0 | — |
| CG height | CG Height (mm) | 114 | 0.001–0.016667 mm |
| Pitch | Chassis Pitch Angle (deg), Chassis Pitch Rate (deg/s) | 114 | 0.0001–0.001 deg; 0.0005–0.005 deg/s |
| Roll | Chassis Roll Angle (deg), Chassis Roll Rate (deg/s) | 114 | 0.0001–0.001 deg; 0.001–0.01 deg/s |
| Wheel load | Tire Load FL/FR/RL/RR (N) | 114 | 0.1–1.0 N |
| Speed | Ground Speed (km/h); Chassis Velocity X/Y/Z (m/s) | 114 | 0.003333–0.005 km/h; X 0.001–0.001667 m/s |
| Acceleration | CG Accel Longitudinal/Lateral/Vertical (G) | 114 | 0.0001–0.01 G; 0.0001–0.002 G; 0.00005–0.000333 G |
| Ride height | Ride Height FL/FR/RL/RR (mm) | 114 | FL/FR 0.0005–0.02 mm; RL/RR 0.001–0.016667 mm |
| Tyre loaded radius | Tire Loaded Radius FL/FR/RL/RR (mm) | 114 | 0.000333–0.003333 mm |

### 4.2 Other channels used by the audit

- Car Coord X/Y/Z (m) and Chassis Yaw Rate (deg/s).
- Max Sus Travel (mm) and Steering Angle (deg).
- Lap Time (s), Num Tires Off Track and In Pit.
- Raw Data Sample Rate (Hz).

### 4.3 Ride-height channels

`Ride Height FL/FR/RL/RR` (mm) exist in all 114 stints. Their datum and reference point are undocumented. §7 reports how
they depend on the other channels; ADR-0013 as amended by D9 sets how they may be used.

### 4.4 Damper channels

The ACTI export has no damper-potentiometer or damper-velocity channel. The AssettoCorsaGym plugin (`structures.py`, read
as reference only) fills its damper-potentiometer fields from the same simulator quantity as SuspensionTravel. Damper-position
truth is therefore the Suspension Travel channel, and damper velocity can only be obtained by differentiating it at the
effective update rate (§5).

## 5. Rates

- **Log rate.** 50 Hz in 111 stints and 100 Hz in 3 stints (BRN, MNZ and RBR `20240229_HC/stint_1`).
- **Effective update rate.** 50 Hz in all 114 stints (median, minimum and maximum 50.0). Update rows are rows where any
  dynamic channel changes; the effective rate is the log rate divided by the median distance between update rows.
- **100 Hz stints.** These are 50 Hz data held for two samples. In the sample stint, 63,566 samples (635.66 s) contain
  31,783 update rows; 31,578 update intervals are two samples long, 102 are one and 102 are three. Its
  `Raw Data Sample Rate` channel has a median of 47.619 Hz.
- **50 Hz stints.** Nearly every row is an update (update-row fraction median 1.0). The `Raw Data Sample Rate` channel has a
  median of 333.335 Hz across stints, which suggests ACTI keeps the latest sample from a faster source. KB `groundtruth-12`
  gives the AC physics rate as 300 Hz (unchecked).
- **Consequences.**
  - Content above 25 Hz is not observable.
  - Duplicate samples in 100 Hz logs must be removed before differentiating.
  - The 25 Hz of KB `groundtruth-12` is the reinforcement-learning control rate, not the logging rate. The AssettoCorsaGym
    loader downsamples 50 Hz to 25 Hz (architecture must-fix 6).

## 6. Axis and sign conventions

### 6.1 World frame (`Car Coord X/Y/Z`)

- **Vertical axis: Car Coord Z in 114/114 stints.**
  - The horizontal path over integrated speed has a median of 0.998612 in the XY plane (range 0.998058–1.002695), against
    0.636595 for XZ and 0.688736 for YZ.
  - Median spans are 971.8 m (X), 1151.81 m (Y) and 30.14325 m (Z).
- **Units.** The G1-style ratio of position-derived distance to ∫speed·dt over windows of at least 1 km has a
  median-of-medians of 0.999642 (range 0.998811–1.000073). The 3D ratio is 1.000039.
- **Z points up: decision `agree`.** The vertical acceleration derived from Car Coord Z correlates positively with
  high-passed total tyre load (median 0.245983). 61 stints can vote: 60 agree significantly and 1 is undetermined
  (BRN/20240229_HC/stint_1, estimate 0.118751, bootstrap SE 0.071997). No stint is significantly contrary. 44 of 50
  sessions agree (BRN 16, RBR 16, MNZ 12). RBR/20240229_HC/stint_1, the stint with the only negative estimate
  (−0.032147), has 3 lap blocks and cannot vote. The earlier 90 % stint-vote threshold counted it as a contrary vote.
- **Right-handed with Z up: decision `agree`.** Heading change in the (X, Y) plane correlates with right-minus-left tyre
  load with a median of 0.96477 (minimum 0.921604). 61 stints agree significantly, 0 are contrary, and 45 sessions agree
  (BRN 17, RBR 16, MNZ 12). With the global Z-up decision this makes the frame right-handed
  (`decisions.derived.world_frame_right_handed`).
- **Complete laps are clockwise.** In both fully reported stints every complete lap has a negative signed area, and the
  integrated ISO yaw is about −360° per lap (`sample_stint.axes.laps`, `reference_50hz_stint.axes.laps`).
- **Native frame.** The G1 wording describes the native Assetto Corsa frame as Y-up, and the ACTI `.ld` export is already
  Z-up. Do not apply a Y-up transform to `.ld` data. The AssettoCorsaGym reference code implies native (x, y, z) = (−X, Z, Y).
  Native handedness cannot be observed in `.ld` files and is not needed for ingestion.

### 6.2 Body channels mapped to ISO 8855

ISO 8855: x forward, y left, z up; θ > 0 nose-down; φ > 0 lifts the left side. g0 = 9.80665 m/s². "Stints" counts
significant family-wise votes (agree / contrary / undetermined); "sessions" counts sessions with a significant agreeing
vote.

| ISO quantity | Expression | Evidence (`axis_conventions`) | Stints | Sessions (BRN/RBR/MNZ) |
|---|---|---|---|---|
| a_x | +g0 · CG Accel Longitudinal | dv/dt against a_x·g0 over 1 s windows: slope median 0.986101, corr median 0.995565 | 61/0/53 | 17/16/12 |
| a_y | +g0 · CG Accel Lateral | Corr with right-minus-left load median 0.953878; a_y·g0 against v·(Chassis Yaw Rate) slope median −0.977087 | 61/0/53 | 17/16/12 |
| a_z | +g0 · CG Accel Vertical | Corr with high-passed total load median 0.452895; mean 0.016986 G, so gravity is excluded | 61/0/53 | 17/16/12 |
| r | −(π/180) · Chassis Yaw Rate | Corr with right-minus-left load median −0.865465; XY heading change against integrated yaw rate slope median −0.96266 | 61/0/53 | 17/16/12 |
| θ | −(π/180) · Chassis Pitch Angle | Grade coefficient median 0.993956 (R² median 0.997304), positive: 61/0/53, 17/16/12 sessions; with Z up this means nose-up positive. Brake dive: slope median −0.028936 deg/mm, 54/0/60, 16/13/14 sessions. Squat: slope median 0.085727 deg/G, 47/0/67, 13/12/14 sessions | 61/0/53 | 17/16/12 |
| q | −(π/180) · Chassis Pitch Rate | Corr with d(pitch)/dt median 0.968423 | 61/0/53 | 17/16/12 |
| φ | +(π/180) · Chassis Roll Angle | Same-position differences against suspension roll: slope median 0.095094 deg/mm (53/0/61, 16/12/12 sessions); against a_y: 0.192591 deg/G (49/0/65, 15/11/11 sessions) | 53/0/61 | 16/12/12 |
| p | +(π/180) · Chassis Roll Rate | Corr with d(roll)/dt median 0.954145 | 61/0/53 | 17/16/12 |
| v_x | +Chassis Velocity X | Ratio to Ground Speed / 3.6 median 1.000031 | — | — |
| Steering | −(π/180) · Steering Angle (ISO: positive for a left turn) | Corr with right-minus-left load median −0.743308 (ACTI positive in right turns) | 61/0/53 | 17/16/12 |
| Suspension travel | +10⁻³ · Suspension Travel [mm], positive in compression | Corr with tyre load medians FL 0.787098, FR 0.797499, RL 0.831485, RR 0.817933 | 61/0/53 each corner | 17/16/12 |
| CG height | +10⁻³ · CG Height [mm] | Corr with v² median −0.74358 | — | — |

Chassis Velocity Y correlates positively with right-minus-left load (median 0.574562), but its sign relative to ISO v_y is
not established because sideslip mixes in, so it is not mapped.

The pooled regression of (g0·a_x − dv/dt) on g0·sin(grade) has slope 0.104078 (n = 53,660 windows, R² 0.003378). The
longitudinal acceleration is therefore kinematic, with gravity excluded.

### 6.3 Pitch and roll include grade and bank

- **Pitch.** Chassis Pitch Angle follows road grade with a coefficient close to 1: the interval test
  0.8 < coefficient < 1.2 is `agree` (60 stints agree, 0 contrary, 54 undetermined). The body's own pitch response is
  small: in the 50 Hz reference stint MNZ/20240410_A_21_231/stint_5 (3,118 position-matched pairs), pitch changes by
  −0.029014 deg per mm of dive.
- **Roll.** Raw roll correlates with the left-turn indicator with a median of −0.524899, although bank-free body roll is
  left-side-up positive. Bank therefore dominates the raw roll signal.
- **Consequence.** Estimator outputs must be compared with these channels only after removing grade and bank (track twin),
  or through lap-differenced quantities.

### 6.4 What the significance bands changed

- The unbanded audit counted every stint as a vote, so a null correlation became a contrary vote. The stints that used to
  disagree are now undetermined: RBR/20240229_HC/stint_1 for Z up (3 lap blocks), and BRN/20240426_XX/stint_40 (3 lap
  pairs), RBR/20240410_A_21_231/stint_5 (estimate 0.018373, SE 0.015613) and RBR/20240426_NiM/stint_3 (estimate 0.023603,
  SE 0.020165) for brake dive.
- The largest session, BRN/20240426_XX, holds 43 of the 114 stints; 7 of them agree significantly on Z up. Counting
  sessions keeps this session from standing in for independent confirmation.
- At the unadjusted per-stint 95 % level, two stints would have been contrary on squat
  (`unadjusted_95pct_stints`); with the family-wise interval both are undetermined, for example RBR/20240426_NiM/stint_3
  (estimate −0.343523, SE 0.11382).

## 7. Ride-height dependence (D9)

Method (`ride_height_dependence.method`): eligible update rows with all four tyre loads above zero; every stint demeaned;
linear maps without intercept of the axle ride height (Ride Height FL for the front axle, RL for the rear) on (a) mean
axle travel, (b) mean axle travel and mean axle loaded radius, (c) all four travels and loaded radii. Band powers come
from 10.24 s Hann windows (512 update rows at 50 Hz, 50 % overlap), so the lowest band starts at 0.097656 Hz. The
development map is fitted on the pooled BRN and RBR stints (95) and applied unchanged to every track; MNZ is out of sample.

**Identity.** Ride Height FL equals FR and RL equals RR in every log row of all 114 stints
(`left_equals_right`). The four channels are two axle signals.

**Airborne and crash rows.** A fraction of each stint's eligible rows has at least one unloaded tyre (median 0.023205,
range 0.006142–0.060054). In those rows the loaded radius saturates at the free radius and ride height can reach hundreds
of millimetres, so a contact map cannot describe them. They are excluded from the maps. With them kept, the in-sample
axle model (b) gives R² medians of 0.927202 (front, minimum 0.115566) and 0.897162 (rear, minimum 0.235882), and the
ride-height SD medians are 5.298625 mm and 8.861991 mm (`in_sample_with_zero_load_rows_kept`). These values match the
reviewer's read-only analysis.

**In sample, per stint, all four tyres loaded** (`in_sample_per_stint`, medians with minima):

| Axle | Ride-height SD (mm) | (a) travel R² | (b) travel + loaded radius R² | (b) residual RMS (mm) | (c) four corners R² | (c) residual RMS (mm) |
|---|---|---|---|---|---|---|
| Front | 4.792239 | 0.950287 (0.918008) | 0.998303 (0.994578) | 0.192042 | 0.998574 (0.995503) | 0.173112 |
| Rear | 8.293577 | 0.922588 (0.864148) | 0.951301 (0.901151) | 1.833139 | 0.998995 (0.997172) | 0.258978 |

The rear channel is not the mean of the rear axle: model (b) leaves a residual RMS of 1.833139 mm and model (c) one of
0.258978 mm. In the development map of model (c) the rear channel follows the rear-left corner most (travel_rl −0.955739,
loaded_radius_rl 1.013313) and adds front left-right differences (travel_fl 0.442832, travel_fr −0.496861,
loaded_radius_fl −0.462441, loaded_radius_fr 0.437434) (`development_map_brn_rbr.coefficients`). ACTI does not document
the reference points of either channel.

**Development map applied unchanged, model (c)** (`development_map_applied.four_corner_travel_and_loaded_radius`):

| Axle | Track (role) | Stints | Pooled R² | Per-stint R² median (min) | Explained fraction and residual RMS per band: < 1 Hz / 1–3 Hz / > 3 Hz |
|---|---|---|---|---|---|
| Front | BRN (development) | 70 | 0.998346 | 0.998449 (0.996981) | 0.999162, 0.05847 mm / 0.995739, 0.027185 mm / 0.995257, 0.105663 mm |
| Front | RBR (development) | 25 | 0.998289 | 0.99857 (0.995274) | 0.999535, 0.047434 mm / 0.99923, 0.021337 mm / 0.996695, 0.066223 mm |
| Front | MNZ (validation) | 19 | 0.999058 | 0.99917 (0.998549) | 0.999447, 0.03976 mm / 0.99826, 0.022238 mm / 0.99705, 0.090279 mm |
| Rear | BRN (development) | 70 | 0.998827 | 0.99895 (0.997086) | 0.999379, 0.093379 mm / 0.996456, 0.050927 mm / 0.99439, 0.177294 mm |
| Rear | RBR (development) | 25 | 0.998404 | 0.998744 (0.99714) | 0.999397, 0.098009 mm / 0.997342, 0.071737 mm / 0.994976, 0.142331 mm |
| Rear | MNZ (validation) | 19 | 0.999051 | 0.999199 (0.998642) | 0.999598, 0.063364 mm / 0.996996, 0.053309 mm / 0.993555, 0.211155 mm |

For MNZ the ride-height RMS per band is 1.690963 / 0.533157 / 1.662118 mm (front) and 3.159624 / 0.972598 / 2.630108 mm
(rear). With the axle model (b) the MNZ residual RMS per band is 0.055422 / 0.034397 / 0.097019 mm (front) and
0.463385 / 0.456999 / 0.792137 mm (rear).

**Consequences** (`ride_height_dependence.scoring_rules`; D9):

1. With all four tyres loaded, the ACTI ride height is, to within the residual RMS above, a fixed linear function of the
   exported suspension travel and tyre loaded radius, and the map transfers from BRN/RBR to MNZ unchanged. It is not an
   independent or structurally different validation source, and ride-height and suspension-travel skill are correlated
   evidence.
2. When suspension-travel or tyre channels are estimator inputs, ride-height variation is scored only as the residual
   after the BRN/RBR geometric map. After the four-corner map (c) that residual is at most 0.211155 mm RMS in any band on
   MNZ, so this score can carry little information beyond the travel and radius channels themselves. It is a flag for the
   G4 and ADR-0013 owners (§12).
3. The simulator ride height is still datum-free (ADR-0013): no absolute ride-height, clearance, stall or threshold claim,
   BRN/RBR for Q1 operator development only, MNZ validation only.

## 8. Data quality

- **Across stints.** The fraction of update rows usable by the axis tests (`audit_parameters.eligible_rows`: moving at more
  than 15 m/s, on track, not in pit) has a median of 0.9041 (range 0.431949–0.994753). The off-track fraction has a
  median of 0.053001 (maximum 0.275923). The fraction with at least one tyre load at zero has a median of 0.053285 (range
  0.010242–0.207637).
- **Sample stint BRN/20240229_HC/stint_1.**
  - Suspension travel lies outside [0, Max Sus Travel] in fractions 0.038071 (FL), 0.038134 (FR), 0.003807 (RL) and
    0.00409 (RR).
  - CG height percentiles are 262.77782 mm (p0.1), 277.66 mm (p50) and 400.1489 mm (p99.9).
  - The off-track fraction is 0.096939.
- **Masking.** Truth use needs masks for off-track samples, zero-load (airborne or crash) samples, travel outside its
  limits, pit samples and out-laps.

## 9. Laps and duration

| Track | Stints | Sessions | Lap-time resets | `laps_info.csv` rows (session level) | Duration (s) |
|---|---|---|---|---|---|
| BRN | 70 | 17 | 238 | 78 | 33,224.06 |
| RBR | 25 | 18 | 157 | 78 | 15,772.71 |
| MNZ | 19 | 15 | 117 | 70 | 13,914.45 |

Lap-time resets count lap boundaries per stint, including out-laps. `laps_info.csv` is a session-level file whose rows do
not map one-to-one to stints.

## 10. Channel map `acgym_ld` and exchange format (finding 30)

- **Channel map.** `configs/channel_maps/acgym_ld.yaml` (map id `acgym_ld_f317_acti`, 36 channels) validates against the
  frozen `adtfs.contracts.ChannelMap`. `tests/unit/boundary/test_acgym_channel_map.py` checks every sign against
  `axis_conventions.iso8855_mapping`, requires the decisions behind them to be `agree` with no contrary stint, and checks
  every source name, source unit and scale against `channels.inventory_sample_stint`.
- **World attitudes.** `ChannelSpec` only applies `sign · (scale · raw + offset)` and has no derived channels. The map
  therefore names the attitude channels `pitch_world` and `roll_world`, and its notes state that grade and bank are
  removed downstream with the track twin (M2) before any G4 comparison. It does not claim body attitude.
- **Ride height.** Only Ride Height FL and RL are mapped (`ride_height_front_sim`, `ride_height_rear_sim`), with the
  ADR-0013/D9 restrictions in their notes. FR and RR are identical copies.
- **Exchange format.** The processed Parquet is a pre-L0 exchange format, not a StreamFrame
  (`conversion.exchange_format_note`): one table per log rate with `sample_index` and float `time_s` from the stint start,
  sample-and-hold rows and raw ACTI names and units. The L0 importer applies the channel map, keeps update rows only, and
  writes `t_ns` and the `__measured` masks.

## 11. Main-environment exchange check (finding 29)

`tests/unit/boundary/acgym_exchange_check.py` runs in the main environment, imports nothing from `tools/ld_convert`, and
replaces only the section `main_env_file_exchange_check` of the report. The audit command carries an older section over
unchanged, flagged `carried_over_from_previous_report`, until the check runs again;
`tests/unit/boundary/test_acgym_exchange_check.py` fails on a carried-over section.

- 261 raw and 228 processed sidecars validate against the frozen `adtfs.contracts.ProvenanceRecord` and match their
  SHA-256 and size. 260 raw sidecars are download sidecars with a `final_host` field (`huggingface.co` 145,
  `us.aws.cdn.hf.co` 114, none for the redirect-free `paths.yml`); none of them lacks the field.
- 114 Parquet files (3,212,241 rows, 171 columns each, all with `time_s`) and 114 manifests (169 channels each) are
  readable with the main environment's pyarrow.
- All 36 source channels of the `acgym_ld` map exist in all 114 manifests with the documented units.
- `ld_convert_or_ldparser_imported` and `ld_convert_or_ldparser_importable` are both false.

## 12. Conditions and follow-ups

**Conditions for using the data.**

1. **Channel map.** Ingest through `configs/channel_maps/acgym_ld.yaml` (§10). Treat `Car Coord` as a right-handed, Z-up
   frame.
2. **Update rows.** Resample to update rows (50 Hz) before differentiating. Tag content above 25 Hz as unobservable.
3. **Masks.** Apply the masks of §8.
4. **Gate targets.** In the G4 AC-gym gate, read "damper pots" as suspension travel, or drop the item.
5. **Attitude.** Compare pitch and roll only after removing grade and bank, or use same-position lap differences.
6. **Ride height.** Follow §7: datum-free, BRN/RBR development and MNZ validation only, residual after the BRN/RBR geometric
   map when travel or tyre channels are inputs, correlated with travel skill.
7. **Scope.** This is simulated physics without an aero-height channel or floor-stall physics (KB `groundtruth-12`). It
   supports vertical-dynamics tests only, never floor-stall claims.

**Flags for document owners** (outside this lane):

- **ADR-0013 and G4 (docs lane, orchestrator).** Drop the "independent, structurally different ride-height validation
  source" wording (D9). Decide whether an axle ride-height target is still worth scoring, given that the residual after
  the four-corner geometric map is at most 0.211155 mm RMS per band on MNZ (§7).
- **`docs/license_register.md` Q5 and Q11.** The report keys changed: `downloads.hosts_outside_docs_allowlist` is now an
  empty mapping, and the host evidence lives in `observed_host_chains`, `observed_final_hosts` and
  `redirect_only_host_violations`. Q11 can cite `final_host` in the sidecars. The redirect paths of the 145 same-host
  redirects were not recorded (§3).
- **`docs/data_sources.md` AC-gym row.** The "~21.5 MB .ld + 33.9 MB .pkl per stint" wording no longer applies: no `.pkl`
  is downloaded, and the measured scope is 259 files, 1,089,636,590 bytes.
- **Licence inventory.** `tools/licence_inventory` hashes `validation/reports/audit_acgym.json` as an input; its recorded
  digest predates this regeneration.
- **Upstream `data/paths.yml`.** It mislabels `20240501_MPC` as human and lists `20240311_ACAI`, which is not on Hugging
  Face.

## 13. Reproduction

```powershell
cd tools\ld_convert
uv sync
uv run ld-convert list
uv run ld-convert download --all-human        # refuses .pkl, non-human sessions and anything over the 10 GB budget
uv run ld-convert backfill-final-host         # only for sidecars written before D1; idempotent
uv run ld-convert convert-sessions --all-human
uv run ld-convert audit --report ..\..\validation\reports\audit_acgym.json
uv run pytest                                  # add -m "not data" when the data are absent
cd ..\..
uv run python tests\unit\boundary\acgym_exchange_check.py
uv run pytest tests\unit\boundary
```
