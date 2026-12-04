# M1 audit: public F2/F3 results sources (2024–2025, Barcelona, Red Bull Ring, Spa, Monza)

Lane `regs`, milestone M1. Script: `spikes/audits/audit_results.py`, run with
`uv run --project spikes/audits python spikes/audits/audit_results.py` (locked environment `spikes/audits/uv.lock`).
Machine-readable results: `validation/reports/audit_regs_results_dem.json`, section `sections.results` (all numbers below
come from that section; its `source_manifest` records the script SHA-256, package versions and git state). Gate: G1
"F2/F3 results archives located or recorded as unavailable" (`summary.g1_f2_f3_results_archives`).

Since orchestrator decision D4 (2026-09-16) the script makes no network request
[`summary.results_network_requests_this_run` = 0]. It carries the series-site probes and the FIA listing of the single
network run unchanged [`listing_generated_utc`] and regenerates the samples from the files still stored locally, or from
the per-value citations recorded before a file was removed.

## 1. Verdict

| Scalar target (QSS calibration, architecture Q1) | Status | Source |
|---|---|---|
| Best lap time per driver (practice, qualifying) | **Available** for all 16 series-season-venues | FIA final classification PDFs on fia.com |
| Race fastest lap and the lap it was set on | **Available** (feature final classification at 16/16 venue-seasons after title checks) | FIA race classification PDFs |
| Average speed of the best lap (qualifying/practice), race average speed | **Available** (KM/H column) | same PDFs |
| Best sector times | **Unavailable** from allowlisted, script-accessible sources | no FIA document type; series sites no longer serve 2024/2025 results |
| Speed traps | **Unavailable** from allowlisted, script-accessible sources | same; live timing shows them only during sessions (KB `telemetry-22`) |

No page behind a login, API key, bot check or off-allowlist host was requested [`series_sites.probes`].

## 2. Series websites (fiaformula2.com, fiaformula3.com)

| Probe | F2 | F3 | Meaning |
|---|---|---|---|
| `/robots.txt` | 404 | 404 | no robots file published |
| `/Results` (path named in `docs/data_sources.md`) | 404 | 404 | legacy results path gone |
| `/en/racing/2024`, `/en/racing/2025` | 500 | 500 | past-season calendar and results pages fail |
| `/en/racing/{2024,2025}/{barcelona,spielberg,spa-francorchamps,monza}` | 404 (8 of 8) | 404 (8 of 8) | no archived race pages under the current URL scheme |
| `/en/racing/2026` | 200 | 200 | current season only; results are loaded from `https://api.formula1.com` with an embedded key |
| `/livetiming/index.html` | 200 | 200 | live SignalR stream (`https://ltss.fiaformula2.com/streaming`), live sessions only; not requested |

`api.formula1.com` is not on the download allowlist and is key-gated, so it was not used
[`results_api_host_allowlisted` = false, `results_api_requires_key` = true]. Recorded as unavailable.

## 3. FIA decision-document archive (fia.com)

URL scheme (server-rendered, no JavaScript needed):
`https://www.fia.com/documents/championships/{championship}/season/{season}/event/{event}` with championship
`formula-2-championship-44` (F2) or `fia-formula-3-championship-1012` (F3) and season `season-2024-2043` or
`season-2025-2071`. Event labels are venue names in 2025 ("Spielberg") and Grand Prix names in 2024 ("Austrian Grand
Prix"). Document files live under `/sites/default/files/decision-document/` (2024, file names with spaces) or
`/system/files/decision-document/` (2025).

| Series | Season | Venue | Event label | Documents listed | TD reports | Final classifications (document number, published) | Notes |
|---|---|---|---|---|---|---|---|
| F2 | 2024 | Barcelona | Spanish Grand Prix | 59 | 4 | Q Doc 19 (21.06.24), sprint Doc 41, feature Doc 58 (23.06.24) | |
| F2 | 2024 | Red Bull Ring | Austrian Grand Prix | 52 | 6 | Q Doc 34 (28.06.24), sprint Doc 42, feature Doc 53 (30.06.24) | amended practice classification also listed |
| F2 | 2024 | Spa | Belgian Grand Prix | 66 | 2 | Q Doc 37 (26.07.24), sprint Doc 52, feature Doc 66 (28.07.24) | |
| F2 | 2024 | Monza | Italian Grand Prix | 69 | 4 | Q Doc 27 (30.08.24), sprint Doc 57, feature Doc 67 (01.09.24) | page uses a second HTML markup (handled) |
| F2 | 2025 | Barcelona | Barcelona | 56 | 5 | Q Doc 20 (30.05.25), sprint Doc 33, feature Doc 54 (01.06.25) | |
| F2 | 2025 | Red Bull Ring | Spielberg | 80 | 8 | Q Doc 36 (27.06.25), sprint Doc 57, feature Doc 78 (29.06.25) | amended practice classification |
| F2 | 2025 | Spa | Spa-Francorchamps | 60 | 5 | Q Doc 25 (25.07.25), race 1 Doc 41, feature Doc 59 (27.07.25) | sprint titled "Race 1" |
| F2 | 2025 | Monza | Monza | 56 | 4 | Q Doc 23 (05.09.25), race 1 Doc 45, feature Doc 55 (07.09.25) | sprint titled "Race 1" |
| F3 | 2024 | Barcelona | Spanish Grand Prix | 69 | 5 | Q Doc 35 (21.06.24), sprint Doc 57, feature Doc 70 (23.06.24) | Doc 70 is listed as "Sprint Race" but its table is the feature race (§5) |
| F3 | 2024 | Red Bull Ring | Austrian Grand Prix | 77 | 7 | Q Doc 38 (28.06.24), sprint Doc 53, feature Doc 75 (30.06.24) | qualifying titled "Final Result"; amended practice classification |
| F3 | 2024 | Spa | Belgian Grand Prix | 104 | 4 | Q Doc 40 (26.07.24), sprint Doc 85, feature Doc 103 (28.07.24) | |
| F3 | 2024 | Monza | Gran Premio Monza | 136 | 6 | Q Docs 64/65 groups A/B (30.08.24), sprint Doc 99, feature Doc 136 (01.09.24) | split qualifying |
| F3 | 2025 | Barcelona | Barcelona | 67 | 5 | Q Doc 25 (30.05.25), sprint Doc 41, feature Doc 66 (01.06.25) | |
| F3 | 2025 | Red Bull Ring | Spielberg | 65 | 8 | Q Doc 19 (27.06.25), sprint Doc 44, feature Doc 65 (29.06.25) | |
| F3 | 2025 | Spa | Spa-Francorchamps | 64 | 4 | Q Doc 28 (25.07.25), sprint Doc 55; feature: decision Doc 62 in lieu of a final classification (27.07.25) | feature provisional classification after 1 lap (§5) |
| F3 | 2025 | Monza | Monza | 73 | 6 | Q Docs 33/34 groups A/B (05.09.25), sprint Doc 60, feature Doc 71 (07.09.25) | split qualifying |

Coverage [`summary.venue_seasons_with_final_classification_by_session_after_title_checks`]: practice 16/16, qualifying
16/16, sprint 16/16, feature 16/16 (15/16 by listing title alone). Timing-detail documents (sectors, speed traps, lap
charts, lap analyses) found: 0 [`summary.timing_detail_documents_found`].

Several Technical Delegate reports are published per event (2 to 8 at the audited events). The sampled one lists the
checks performed (cars weighed, underfloor height, rear wing configuration, skid plank thickness, sensor declaration,
camber) but publishes no measured values [`samples[2].parsed`].

## 4. Formats

Each classification PDF has two pages: an FIA stewards cover sheet and one timing table.

| Layout | Header columns | Leader row content |
|---|---|---|
| Practice / qualifying | NO, DRIVER, NAT, TEAM, TIME, LAPS, %, GAP, INT, KM/H, TIME OF DAY | TIME = best lap; KM/H = average speed of that lap; no GAP/INT |
| Sprint / feature race | NO, DRIVER, NAT, TEAM, LAPS, TIME, GAP, INT, KM/H, FASTEST, ON, PTS | TIME = race time; KM/H = race average; FASTEST = fastest lap; ON = its lap number |

No sector or speed-trap columns in any of the 9 sampled classifications [`samples_with_sector_columns` = 0,
`samples_with_speed_trap_columns` = 0]. F3 tables add a heading with the session name and, for races, the laps and
distance covered.

## 5. Samples (11 picked, 10 cited, 5 files still stored under `ADTFS_DATA_ROOT/raw/results/`)

[`summary.samples_total` = 11, `samples_cited` = 10, `sample_files_present` = 5,
`reserved_files_removed_from_data_root` = 5]. Every cited sample carries a `citations` block with the document title,
publication time, URL, SHA-256, size, table page and the cited leader values, plus a `parse_record` (parse time and
parser SHA-256; `carried: true` once the file is gone).

| Sample [`kind`] | Document | Stored | Size (B) | SHA-256 (first 16) | Parsed leader values | Derived lap length |
|---|---|---|---|---|---|---|
| F2 2025 Barcelona, qualifying [`qualifying_final`] | Doc 20 final classification | retained | 765515 | `44ff7f45c255f79a` | best lap 85.180 s, 9 laps, 196.820 km/h, 22 rows | 4657.0 m (speed × time) |
| F2 2025 Barcelona, feature [`feature_final`] | Doc 54 final classification | retained | 596414 | `f0fcd6275db705b0` | 37 laps in 3529.191 s, 175.637 km/h, fastest 90.346 s on lap 4, 21 rows | 4653.6 m |
| F2 2025 Barcelona, TD report [`technical_report_last`] | Doc 53 Technical Delegate report 5 | retained | 447672 | `2e3b8c0f21a93b9d` | checks listed, no numeric plank values | — |
| F2 2024 Monza, qualifying [`qualifying_final`] | Doc 27 final classification | retained | 595508 | `6dafad66a67f4fdc` | best lap 92.160 s, 7 laps, 226.289 km/h, 21 rows | 5793.0 m |
| F2 2024 Monza, feature [`feature_final`] | Doc 67 final classification | retained | 785715 | `cbeabcedd95a60d0` | 30 laps in 3030.337 s, 206.093 km/h, fastest 92.942 s on lap 30, 19 rows | 5782.7 m |
| F3 2025 Spa, qualifying [`qualifying_final`] | Doc 28 final classification | removed (D4) | 807052 | `8d82fca298916462` | best lap 124.253 s, 12 laps, 202.927 km/h, 30 rows | 7004.0 m |
| F3 2025 Spa, feature closing document [`feature_final`] | Doc 62 stewards' decision in lieu of a final classification | never stored (not retrieved, D4) | — | — | — | — |
| F3 2025 Spa, feature provisional [`feature_provisional`] | Doc 58 provisional classification | removed (D4) | 805358 | `adbea1a4eeca7cab` | 1 lap, 228.554 s, 108.368 km/h, no fastest-lap value, 27 rows | 6880.0 m (header: 1 lap, 6.880 km) |
| F3 2024 Red Bull Ring, qualifying [`qualifying_final`] | Doc 38 "Final Result" | removed (D4) | 664411 | `2ce775bc8b27421c` | best lap 80.222 s, 14 laps, 193.772 km/h, 30 rows | 4318.0 m |
| F3 2024 Red Bull Ring, feature [`feature_final`] | Doc 75 final classification | removed (D4) | 2288863 | `690538c463558086` | 26 laps in 2242.286 s, 180.044 km/h, fastest 84.206 s on lap 4, 27 rows | 4313.2 m (header: 26 laps, 112.142 km) |
| F3 2024 Barcelona, title check [`doc:70`] | Doc 70 listed as "Sprint Race - Final Classification" | removed (D4) | 2329472 | `5e8ef5662e47f195` | table heading "Feature Race Final Classification", 25 laps, 116.299 km, fastest 92.070 s on lap 2 | 4652.0 m |

Sample rule [`pick_sample`]: for a session it takes the final classification, then a stewards' decision in lieu of a
final classification, then a provisional classification. The first pass ignored decisions in lieu and labelled the
F3 2025 Spa provisional classification (Doc 58) as the feature final sample; under the corrected rule the closing document
is Doc 62, which was never downloaded and, under D4, is recorded as not retrieved
[`summary.samples_not_retrieved`]. Doc 58 stays cited under its own kind, `feature_provisional`.

Derived lap lengths are consistency checks, not official circuit lengths: speed × time for qualifying, and race distance
divided by laps for races. Race-derived values read a few metres short of the qualifying-derived ones at the same event
(4313.2 m vs 4318.0 m per lap, F3 Red Bull Ring 2024), so the timed race distance is not an exact multiple of the lap. The F3 2025 Spa
provisional table covers a 1-lap race, so its 6.880 km is not a lap length. Cross-checks against the TUMFTM centerline
lengths are in `summary.cross_check_lap_length_vs_tumftm_centerline` and `docs/audits/copernicus_dem.md`.

## 6. Licensing and use constraints

- The classifications are published as FIA decision documents, with timing tables from the series promoter. Sidecars
  follow `docs/license_register.md` §3.2: classifications `LicenseRef-promoter-copyright` / `research_only: false`; the
  Technical Delegate report, an FIA document rather than a results table, `LicenseRef-FIA-copyright` /
  `research_only: false`. Explanatory text is in the sidecar `notes` [`samples[*].document.licence`;
  `sections.sidecars`].
- The timing tables of all five F3 samples carry a Formula Motorsport Limited notice that reserves reproduction, storage
  in a retrieval system and transmission of the results/data to its prior permission, with a press exception
  [`summary.samples_with_copyright_storage_restriction_notice` = 5]. The notice was not detected in the text layer of the
  four F2 table samples.
- **Decision D4 (2026-09-16):** the five F3 PDFs and their sidecars were removed from `ADTFS_DATA_ROOT`
  [`summary.reserved_files_still_in_data_root` = 0]. They were moved to the Windows Recycle Bin, not hard-deleted, so the
  owner still has to empty it to make the removal permanent. The report keeps only per-value citations with URL and
  SHA-256. The F2 PDFs stay. No further scripted results retrieval: `RESULTS_RETRIEVAL_ALLOWED = False` in the script, and
  its network functions raise if called.
- Consequence for M2: building a results database from these PDFs is exactly the kind of storage the notice reserves.
  Cite individual values per document for research calibration only. Any further retrieval needs a Q13 owner decision and
  is done manually.
- Test fixtures for the table parser are synthetic (invented names, teams, times, distances and notice wording) and still
  cover the session layout, the race layout with header distance, and notice detection
  (`spikes/audits/tests/test_audit_results.py`).
- The single network run (2026-09-14) made 10 sample downloads and a small number of listing requests at a 2 s per-host
  interval [`listing_request_log`].

## 7. Implications for the QSS lap-simulation calibration (M2)

1. Usable official scalars per venue-season: best lap per driver per session, race fastest laps with lap number, average
   speeds, laps and race times. No sector or speed-trap targets.
2. F2 2024 and 2025 results come from the same car generation (same TR structure and plank geometry; mass 785 → 788 kg,
   `docs/audits/regulations_f2_f3.md` §3). F3 2024 results come from the previous car (different TR, 698 kg with driver) and
   must not calibrate the F3-2025 pack without an explicit transfer decision.
3. Session caveats to encode per event: split qualifying (F3 Monza 2024 and 2025), a feature race stopped after 1 lap with a stewards'
   decision instead of a final classification (F3 Spa 2025), amended practice classifications (F2 Red Bull Ring 2024 and
   2025, F3 Red Bull Ring 2024), mislabeled listing titles (F3 Barcelona 2024 Doc 70).
4. Regulation issue per event (mass prior): see `docs/audits/regulations_f2_f3.md` §8.

## 8. Unavailable items and how they are recorded

| Item | Why unavailable | Recorded in |
|---|---|---|
| Best sector times 2024/2025 | not in FIA documents; series result pages for past seasons return 404/500; current results API is off-allowlist and key-gated | `summary.availability.best_sector_times` |
| Speed traps 2024/2025 | same; live timing only during sessions | `summary.availability.speed_traps` |
| Archived series result pages | 404/500 on all probed 2024/2025 URLs | `series_sites.probes` |

If sector or speed-trap scalars become necessary, the owner can transcribe them manually from an authorised source;
no scripted workaround is proposed.
