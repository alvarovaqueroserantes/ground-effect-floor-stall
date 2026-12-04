# M1 audit: Copernicus DEM GLO-30 / GLO-90 tiles for every venue used by G1, G2, G9 and the plausibility checks

Lane `regs`, milestone M1. Script: `spikes/audits/audit_dem.py`, run with
`uv run --project spikes/audits python spikes/audits/audit_dem.py` (locked environment `spikes/audits/uv.lock`).
Machine-readable results: `validation/reports/audit_regs_results_dem.json`, section `sections.dem` (all numbers below come
from that section or from `summary.cross_check_lap_length_vs_tumftm_centerline`; `sections.dem.source_manifest` records
the script SHA-256, package versions and git state). Purpose: the M1 audit "Copernicus tile availability per venue" in
`docs/roadmap.md` and the check requested in `docs/data_sources.md` (some GLO-30 tiles are not public; check each venue,
e.g. Baku, and fall back to GLO-90).

No full tile was downloaded [`summary.full_tiles_downloaded` = 0]. Each tile was checked with an HTTP HEAD, an S3 prefix
listing, the bucket tile list and, when the object exists, one header-only range read of the first 65536 bytes.

## 1. Audited venues and why

[`summary.audited_venues`, `circuits.*.uses`]

| Code | Venue | Used by |
|---|---|---|
| BRN | Circuit de Barcelona-Catalunya | G1 FastF1 audit circuit; AC-gym Dallara F317 stints (ADR-0013); M9 study fan-out (G9) |
| RBR | Red Bull Ring | G1 FastF1 audit circuit; AC-gym stints; M9 fan-out (G9) |
| SPA | Circuit de Spa-Francorchamps | G1 FastF1 audit circuit; G2 elevation total 102.2 m (KB `track-13`); M9 fan-out (G9) |
| MNZ | Autodromo Nazionale di Monza | G1 FastF1 audit circuit; AC-gym stints; M9 fan-out (G9) |
| COTA | Circuit of the Americas | G2 elevation total 41 m (KB `track-13`); plausibility check COTA 2023 plank energy (KB `track-21`); M9 fan-out (G9) |
| BAK | Baku City Circuit | plausibility check Baku 2022 oscillation (KB `track-23`); M9 fan-out (G9) |

G9 itself names no venue in `docs/validation_gates.md`; the venue list is the M9 study fan-out in
`docs/planning/design_panel.md` (BRN, RBR, MNZ, SPA, COTA-2023, BAK-2022).

## 2. Verdict

| Venue | Tiles touched by the venue (OSM extent) | Extra tile in the conservative box | GLO-30 | GLO-90 | Dataset to use |
|---|---|---|---|---|---|
| Barcelona | N41_00_E002_00 | — | available | available | GLO-30 |
| Red Bull Ring | N47_00_E014_00 | — | available | available | GLO-30 |
| Spa | N50_00_E005_00 | N50_00_E006_00 (circuit 1594.5 m from the 6°E edge) | available (both tiles) | available (both tiles) | GLO-30 |
| Monza | N45_00_E009_00 | — | available | available | GLO-30 |
| COTA | N30_00_W098_00 | — | available | available | GLO-30 |
| Baku | N40_00_E049_00 | — | **not public** (HEAD 404, not in the tile list) | available | **GLO-90 fallback** |

[`summary.tiles_intersecting_osm_extent_per_circuit`, `summary.tiles_checked_per_circuit`,
`summary.glo30_all_checked_tiles_available` = false, `summary.glo90_all_checked_tiles_available` = true,
`summary.glo30_unavailable_venues` = [baku], `summary.dataset_per_venue`, `summary.glo90_fallback_venues` = [baku]]

The top-level report flag is scoped to the audited venues and lists them: `summary.copernicus_glo30_available_all_audited_venues`
= false, `copernicus_glo90_available_all_audited_venues` = true, `copernicus_dem_audited_venues` (six entries). The
first-pass flag `copernicus_glo30_available_all_venues`, which covered only the four FastF1 circuits, no longer exists.

Downloading every checked tile would take 214857621 B (GLO-30, the six public tiles) or 29465084 B (GLO-90, seven tiles)
[`summary.glo30_bytes_total_checked_tiles`, `summary.glo90_bytes_total_checked_tiles`], well inside the data budget in
`docs/data_sources.md`.

## 3. Bucket facts (from the bucket itself)

Stored with provenance under `ADTFS_DATA_ROOT/raw/dem/copernicus/` [`buckets`]:

| File | Size (B) | SHA-256 (first 16) | Content used |
|---|---|---|---|
| `copernicus-dem-30m.s3.amazonaws.com/readme.html` | 8536 | `922461d55070e3c7` | naming, pixel spacing by latitude band, licence pointer |
| `copernicus-dem-30m.s3.amazonaws.com/tileList.txt` | 1110900 | `10604e3052c98a09` | 26450 GLO-30 tiles |
| `copernicus-dem-90m.s3.amazonaws.com/tileList.txt` | 1111950 | `e5a5efe088e70506` | 26475 GLO-90 tiles |

- The GLO-90 list has 25 more tiles than the public GLO-30 list, consistent with the readme statement that GLO-30 Public
  has limited coverage (some tiles withheld by the Copernicus programme). The Baku tile is one of them. Ocean-only areas
  have no tiles.
- Object naming: `Copernicus_DSM_COG_{10|30}_{N|S}{lat:02}_00_{E|W}{lon:03}_00_DEM/…_DEM.tif`, with 10 = 1 arc second
  (GLO-30) and 30 = 3 arc seconds (GLO-90); the name is the south-west integer corner.
- The product is a Digital Surface Model (buildings, infrastructure and vegetation included), in agreement with KB
  `track-19`.
- Licence: the readme states both datasets are free for the general public under the Copernicus DEM licence and links
  to a spacedata.copernicus.eu page. That page is not on the download allowlist, so the exact licence and attribution
  wording (`docs/license_register.md` Q7) remain unrecorded; tiles must not be redistributed until it is.

## 4. Venue reference coordinates and extents

Three public sources, stored with provenance under `ADTFS_DATA_ROOT/raw/dem/reference/{jolpica,tumftm,osm}/`. For the
four first-pass venues the files retrieved on 2026-09-14 under `raw/tracks/` were copied with their original source
URL, retrieval time and SHA-256 [`download.status` = `copied`]; the COTA and Baku files were downloaded on 2026-09-16
[`download.status` = `downloaded`].

| Venue | Jolpica reference point (lat, lon) | OSM raceway complex (N–S × E–W) | Longest closed OSM loop | TUMFTM centerline (x span × y span, length) |
|---|---|---|---|---|
| Barcelona | 41.57, 2.26111 | 1175.9 m × 1336.2 m (31 of 35 raceway ways) | "Circuit de Barcelona-Catalunya", 4680.0 m | 970.0 m × 1157.6 m, 4649.8 m |
| Red Bull Ring | 47.2197, 14.7647 | 876.3 m × 1255.2 m (34 of 36 ways) | unnamed 487.3 m way (the circuit itself appears as open segments) | 1256.6 m × 791.0 m, 4315.4 m |
| Spa-Francorchamps | 50.4372, 5.97139 | 2067.3 m × 1277.4 m (33 of 35 ways) | none (circuit mapped as open segments) | 1269.9 m × 2040.1 m, 7000.1 m |
| Monza | 45.6156, 9.28111 | 3483.0 m × 1280.6 m (50 of 51 ways) | unnamed 538.4 m way | 1254.0 m × 2171.3 m, 5790.2 m |
| COTA | 30.1328, −97.6411 | 1040.2 m × 1828.8 m (35 of 36 ways) | "COTA Short Track", 3988.2 m | 1827.6 m × 1053.8 m, 5507.5 m |
| Baku | 40.3725, 49.8533 | 1508.4 m × 1755.5 m (9 of 9 ways) | none | not in the database (KB `track-01`) |

- **Jolpica-F1** (`api.jolpi.ca`, one record per venue; data licence unverified per `docs/license_register.md` Q10,
  research metadata only). In all six cases the reference point lies inside the OSM raceway complex
  [`reference_point_inside_osm_complex`].
- **OpenStreetMap** via Overpass (`overpass-api.de`, ODbL): `highway=raceway` ways in a ±3000 m box around the reference
  point; motocross and karting ways are excluded from the complex. The complex includes pit lanes and secondary layouts
  (at Monza its north–south span is far larger than the TUMFTM span, so it includes raceway ways beyond the Grand Prix
  circuit), so it is a conservative circuit extent. Baku is a street circuit: only 9 raceway ways lie in the box and they
  form no closed loop, so its OSM extent is not a circuit outline. The COTA and Baku queries succeeded at the first
  attempt [`osm.download.attempt_statuses` = [200]]; during the first pass the public instance returned HTTP 504
  repeatedly, and those runs recorded "unavailable" without any workaround.
- **TUMFTM racetrack-database** (`raw.githubusercontent.com`, LGPL-3.0, KB `track-01`–`track-03`): the CSV header is
  `x_m, y_m, w_tr_right_m, w_tr_left_m` with no latitude or longitude, confirming that TUMFTM cannot geo-reference a
  circuit on its own [`tumftm.has_lat_lon_columns` = false]. Where OSM gives a closed loop or a comparable span, the spans
  agree with TUMFTM treating x as east and y as north (Spa: OSM 1277.4 m E–W and 2067.3 m N–S versus TUMFTM 1269.9 m and
  2040.1 m; COTA: OSM 1828.8 m E–W and 1040.2 m N–S versus 1827.6 m and 1053.8 m). That orientation is an observation, not
  a documented property of the database.
- **Conservative box** [`conservative_box_deg`, `conservative_box_rule`]: reference point ± TUMFTM centerline diagonal
  (orientation-free), so that the tile set does not depend on OSM availability. Baku has no centerline, so its box is the
  reference point ± 5000 m [`no_centerline_half_size_m`]: a closed circuit of lap length L has a diameter of at most L/2,
  so a point inside its convex hull lies within L/2 of every point of the circuit, and 5000 m covers laps up to 10 km
  (the longest lap in the results audit is Spa, 7004.0 m derived). The box assumes the Jolpica point lies inside the
  circuit's convex hull, which is not verified for Baku. Only at Spa does a box reach a second tile.

## 5. Tile checks

| Venue | Dataset | Tile | HEAD | Size (B) | Last modified | In tile list | Raster (px) | Pixel size (arcsec, lon × lat) | Spacing at venue (E–W × N–S) |
|---|---|---|---|---|---|---|---|---|---|
| Barcelona | GLO-30 | N41_00_E002_00 | 200 | 22233652 | 09 May 2022 | yes | 3600 × 3600 | 1.0 × 1.0 | 23.17 m × 30.85 m |
| Barcelona | GLO-90 | N41_00_E002_00 | 200 | 2724397 | 09 May 2022 | yes | 1200 × 1200 | 3.0 × 3.0 | 69.51 m × 92.55 m |
| Red Bull Ring | GLO-30 | N47_00_E014_00 | 200 | 43146534 | 09 May 2022 | yes | 3600 × 3600 | 1.0 × 1.0 | 21.04 m × 30.88 m |
| Red Bull Ring | GLO-90 | N47_00_E014_00 | 200 | 5320167 | 09 May 2022 | yes | 1200 × 1200 | 3.0 × 3.0 | 63.12 m × 92.65 m |
| Spa | GLO-30 | N50_00_E005_00 | 200 | 31085741 | 09 May 2022 | yes | 2400 × 3600 | 1.5 × 1.0 | 29.6 m × 30.9 m |
| Spa | GLO-30 | N50_00_E006_00 | 200 | 30359565 | 09 May 2022 | yes | 2400 × 3600 | 1.5 × 1.0 | 29.6 m × 30.9 m |
| Spa | GLO-90 | N50_00_E005_00 | 200 | 3749957 | 09 May 2022 | yes | 800 × 1200 | 4.5 × 3.0 | 88.8 m × 92.7 m |
| Spa | GLO-90 | N50_00_E006_00 | 200 | 3703764 | 09 May 2022 | yes | 800 × 1200 | 4.5 × 3.0 | 88.8 m × 92.7 m |
| Monza | GLO-30 | N45_00_E009_00 | 200 | 44155932 | 09 May 2022 | yes | 3600 × 3600 | 1.0 × 1.0 | 21.67 m × 30.87 m |
| Monza | GLO-90 | N45_00_E009_00 | 200 | 5212138 | 09 May 2022 | yes | 1200 × 1200 | 3.0 × 3.0 | 65.0 m × 92.62 m |
| COTA | GLO-30 | N30_00_W098_00 | 200 | 43876197 | 09 May 2022 | yes | 3600 × 3600 | 1.0 × 1.0 | 26.77 m × 30.79 m |
| COTA | GLO-90 | N30_00_W098_00 | 200 | 5228438 | 09 May 2022 | yes | 1200 × 1200 | 3.0 × 3.0 | 80.3 m × 92.38 m |
| Baku | GLO-30 | N40_00_E049_00 | 404 | — | — | no | — | — | — |
| Baku | GLO-90 | N40_00_E049_00 | 200 | 3526223 | 09 May 2022 | yes | 1200 × 1200 | 3.0 × 3.0 | 70.77 m × 92.53 m |

For every available tile the S3 listing reports the same object size as the HEAD response and five auxiliary files in
`AUXFILES/` (EDM, FLM, HEM and WBM rasters plus an ACM KML file) [`listing_dem_size_bytes`, `listing_auxfiles`]. For the
Baku GLO-30 tile the prefix listing returns no object [`listing_object_count` = 0], so no header read was made.

Decoded GeoTIFF headers [`tiles.*.geotiff`]: classic TIFF, 32-bit float samples, DEFLATE compression (code 8) with the
floating-point predictor (3), internal tiles of 1024 px (GLO-30) or 2048 px (GLO-90), raster type PixelIsPoint with the
tie point on the north-west pixel centre. Example: N41_00_E002_00 (GLO-30) covers pixel edges from 1.999861111°E to
2.999861111°E and 41.000138889°N to 42.000138889°N, which confirms the readme: the name gives the south-west corner, the
left column is centred on the integer longitude, and the southern row was removed. The 1.5 arc-second longitude spacing
at Spa matches the readme's 50–60° latitude band.

## 6. Distances to tile edges

| Venue | Closest tile edge to the OSM complex | Reference point distances (S / N / W / E) |
|---|---|---|
| Barcelona | west edge, 20655.8 m | 63307.0 / 47757.9 / 21778.2 / 61628.0 m |
| Red Bull Ring | east edge, 17373.3 m | 24425.2 / 86750.0 / 57921.2 / 17822.5 m |
| Spa | east edge (6°E), 1594.5 m | 48633.0 / 62604.5 / 69010.9 / 2032.6 m |
| Monza | west edge, 21869.3 m | 68420.1 / 42723.7 / 21926.0 / 56071.9 m |
| COTA | south edge (30°N), 14416.7 m | 14721.5 / 96133.2 / 34582.7 / 61774.8 m |
| Baku | east edge (50°E), 12300.3 m | 41363.1 / 69678.7 / 72469.1 / 12458.9 m |

Spa is the only venue where a smoothing or registration window wider than about 1.5 km east of the circuit needs the
neighbouring tile N50_00_E006_00. It is available in both datasets, so fetch both Spa tiles when the elevation layer is
built at M2. Baku's ±5000 m conservative box stays 7458.9 m inside its tile's east edge
[`conservative_box_distance_to_tile_edges_m`].

## 7. Cross-check with the results audit

TUMFTM centerline length against the lap length implied by an official best lap and its average speed
(`docs/audits/f2_f3_results_sources.md` §5) [`summary.cross_check_lap_length_vs_tumftm_centerline`]:

| Venue | Results sample | Derived from official best lap | TUMFTM centerline | Relative difference |
|---|---|---|---|---|
| Barcelona | F2 2025 qualifying | 4657.0 m | 4649.8 m | −0.00155 |
| Red Bull Ring | F3 2024 qualifying | 4318.0 m | 4315.4 m | −0.0006 |
| Spa | F3 2025 qualifying | 7004.0 m | 7000.1 m | −0.00056 |
| Monza | F2 2024 qualifying | 5793.0 m | 5790.2 m | −0.00048 |

The TUMFTM centerlines are within 0.16 % of the timing-derived lap lengths, which supports using them as the 2D
reference line (KB `track-01`, `track-03`). The difference is a property of the smoothed OSM-based centerline and the
timing line, not a verified error of either source. The results audit has no COTA or Baku sample, so those venues have no
cross-check. The F3 values are cited from documents that were removed from `ADTFS_DATA_ROOT` under decision D4; the
report keeps their URL and SHA-256.

## 8. Suitability notes for the M2 elevation layer

- Pixel spacing of 21–31 m (GLO-30) supports total elevation change and long-wavelength grade only; it cannot resolve
  crests, dips or kerbs (KB `track-19`, `docs/knowledge_base.md` track recommendations). The G2 elevation totals at Spa
  and COTA can use GLO-30.
- Baku has only GLO-90: about 71 m × 93 m spacing at the venue, a long-wavelength prior at best. The Baku plausibility
  check concerns oscillation, not elevation, so the fallback does not block it, but any Baku elevation layer must rely on
  multi-lap FastF1 Z first.
- The DSM includes trees and structures, which matters at wooded Spa, around grandstands and between Baku's buildings;
  use it as a weak prior next to multi-lap FastF1 Z.
- Keep tiles local and unredistributed until the licence wording is recorded (Q7).

## 9. Provenance and licence terms

Sidecars carry the bare identifiers and flags of `docs/license_register.md` §3.1, with explanatory text in `notes`:
Copernicus files `LicenseRef-Copernicus-DEM` / `research_only: false`, TUMFTM `LGPL-3.0` / `false`, OSM `ODbL-1.0` /
`false`, Jolpica `LicenseRef-Jolpica-F1-data-unverified` / `true`. `spikes/audits/audit_sidecars.py` checks every file
stored by this lane, including the first-pass copies still under `raw/tracks/`, and records the result in
`sections.sidecars` (`summary.all_match_register_terms`).
