# M1 audit: FIA Formula 2 and Formula 3 Technical Regulations

Lane `regs`, milestone M1. Script: `spikes/audits/audit_regs.py`, run with
`uv run --project spikes/audits python spikes/audits/audit_regs.py` (locked environment `spikes/audits/uv.lock`, which
pins pdfplumber 0.11.10, pdfminer.six 20260107 and httpx 0.28.1). Machine-readable results:
`validation/reports/audit_regs_results_dem.json`, section `sections.regulations` (all numbers below come from that
section; JSON keys are given in brackets; `sections.regulations.source_manifest` records the script SHA-256, package
versions and git state). Gate: G1 "F3 TR data/setup articles verified"
(`summary.g1_f3_tr_data_setup_articles_verified` = `true`).

All regulation text is © FIA. This page gives short English paraphrases only; the PDFs stay under
`ADTFS_DATA_ROOT/raw/regulations` with provenance sidecars and are never redistributed. Sidecars carry the register values
`LicenseRef-FIA-copyright` / `research_only: false` (`docs/license_register.md` §3.2), with explanatory text in `notes`;
`sections.sidecars` checks them. Extracted article text is no longer written by default (`--write-derived-text` writes it
to `ADTFS_DATA_ROOT/raw/regulations/derived`); the first-pass extracts under `processed/audits/regulations` remain with
corrected sidecars.

## 1. Documents audited

| Key | Document | Role | Printed issue / date (page 1) | Pages | Size (B) | SHA-256 (first 16) |
|---|---|---|---|---|---|---|
| `f2_2025_iss3` | 2025 F2 TR, file "Issue 3" ([api.fia.com](https://api.fia.com/sites/default/files/documents/2025_fia_formula_2_technical_regulations_-_issue_3_-_2025.03.24.pdf)) | primary (F2-2024 car pack, 2025 rounds) | Issue 3, 24 March 2025 | 33 | 336410 | `e9660cfbe399cee7` |
| `f3_2025_iss4b` | 2025 F3 TR, file "Issue 4b" ([api.fia.com](https://api.fia.com/sites/default/files/documents/2025_fia_formula_3_technical_regulations_-_issue_4b_-_2025.03.24.pdf)) | primary (F3-2025 pack) | Issue 4, 25 March 2025 | 33 | 336591 | `7e7e692d42c73f98` |
| `f3_2025_iss5` | 2025 F3 TR, file "Issue 5" ([fia.com](https://www.fia.com/system/files/documents/2025_fia_formula_3_technical_regulations_-_issue_5_-_2025.07.23.pdf)) | primary (F3-2025 pack) | Issue 5, 23 July 2025 | 33 | 335473 | `7ef8a22d9a90c568` |
| `f2_2024_iss4_1` | 2024 F2 TR "Issue 4.1" ([fia.com](https://www.fia.com/sites/default/files/2024_fia_formula_2_technical_regulations_-_issue_4.1.pdf)) | supplementary (2024 F2 results) | Issue 4.1, 17 October 2024 | 33 | 334023 | `50b5d4ac48807e19` |
| `f3_2024_iss2` | 2024 F3 TR "Issue 2" ([fia.com](https://www.fia.com/sites/default/files/2024_fia_f3_technical_regulations_-_issue2_-_2024.06.11.pdf)) | supplementary (2024 F3 results, previous car) | Issue 2, 11 June 2024 | 13 | 357021 | `a2f89b2ae73884c9` |

URLs: F2 Issue 3 and F3 Issue 4b from `docs/data_sources.md` (KB `vehicle-03`, `vehicle-04`); F3 Issue 5, F2 2024 and
F3 2024 from the FIA index pages [category 106](https://www.fia.com/regulation/category/106) (F3) and
[category 829](https://www.fia.com/regulation/category/829) (F2), both HTTP 200 [`index_pages`].

Technical-regulation versions listed on the index pages today [`index_pages.*.technical_regulation_pdfs`]:

- **F2:** 2026 Issue 3; 2025 Issue 3 (no later 2025 issue listed); 2024 Issue 4.1; 2023 v1.5; 2022 v1.0; 2021 v1.7 and v1.6.
- **F3:** 2026 Issue 3; 2025 Issue 5 and Issue 4b; 2024 Issue 2; 2023 v1.3; 2022 v1.0; 2021 v1.6 and v1.5 (plus Regional
  documents).

Identity detail: the file published as "Issue 4b" prints "Issue 4" and 25 March 2025 on every page, while its file name
says 2025.03.24 [`documents.f3_2025_iss4b.facts`]. Packs should store the file name, printed issue and SHA-256.

## 2. Method

1. Download with provenance (allowlisted hosts only; honest user agent; no redirects off the allowlist).
2. Line-level text with pdfplumber (`y_tolerance=5`, so subscripts such as X<sub>F</sub> stay on their line). FIA change
   marks are decoded from the PDF itself: magenta characters are "modified wording", and characters crossed through the
   middle by a thin horizontal rule are deleted wording. Deleted wording is removed before extraction. This matters: F2
   Issue 3 and F3 Issue 4b still contain struck-through text in Art. 3.2.2e, 10.4.3f and 17.1 (verified visually on
   rendered crops of the F2 pages).
3. The body is split into numbered articles with their physical page (page numbers in this document are PDF pages;
   they equal the printed page numbers in these files).
4. One extractor per topic returns the values below; a check is `verified` only when every required value is found.
   All 18 checks are verified for the four 2024+ F2 / 2025 F3 documents, and all 15 applicable checks for F3 2024
   [`summary.verified_per_document`].

## 3. Headline findings

1. **Minimum mass (car with driver, without fuel):** F2 2025 = 788 kg; F2 2024 = 785 kg; F3 2025 = 722 kg in Issue 4b,
   raised to 725 kg in Issue 5 (722 struck through, 725 inserted). The F3 2025 definition (Art. 2.7) includes the driver in
   full racing apparel, which closes the open question in KB `vehicle-04`. F3 2024 (previous car): 698 kg with driver; that
   clause states no fuel condition [`checks.minimum_mass`, `checks.car_mass_definition`].
2. **Plank geometry differs between series.** F2: forward edge X<sub>F</sub> = 480, rear edge X<sub>R</sub> = −434, seven designated
   holes (three 80 mm reference/wear holes and four 50 mm wear holes). F3 2025: forward edge X<sub>F</sub> = 506, rear edge
   X<sub>R</sub> = −239, only three 82 mm holes (reference plane and wear) and no 50 mm wear holes. Both: 5 mm ± 0.5 mm new,
   4 mm minimum after wear, M6 grade 12.9/10.9 fasteners, no fastener more than 5 mm below the reference plane
   [`checks.plank_assembly`]. This refines KB `vehicle-03`.
3. **X<sub>F</sub> and X<sub>R</sub> have no defined origin in any audited text.** Art. 2.13.1 defines only X<sub>A</sub> (zero on the survival-cell
   front bulkhead, plane A-A) and plane C-C at X<sub>A</sub> = 1900; X<sub>F</sub>, X<sub>R</sub> and X<sub>C</sub> are used without definition
   [`documents.*.facts.x_coordinate_symbols_used` = A, C, F, R; `x_f_or_x_r_origin_defined` = false]. ADR 12 needs an
   explicit datum assumption for X<sub>F</sub> and X<sub>R</sub> (see §6).
4. **F3 Issue 4b → Issue 5 changes one article substantively: Art. 4.1 (mass).** The other wording differences visible in
   raw text (3.2.2e wear sentence, 10.4.3f camber wording, 17.1 Type 3 parts) were already struck through in Issue 4b;
   Issue 5 only accepts those marks [`comparisons.f3_2025_iss4b_vs_iss5.article_text_changes.changed_substantive` = 4.1].
5. **F2 2024 Issue 4.1 → 2025 Issue 3:** plank thickness tolerance ±0.2 → ±0.5 mm; hole diameter tolerance ±0.15 → ±1.0 mm;
   wear checked only at the four 50 mm holes (2024, Art. 3.4.3) → at the designated holes, 80 mm holes now also designated
   for wear (2025); fastener area limits (total below 22000 mm², single at most 750 mm²) removed; mass 785 → 788 kg;
   written approval of additional sensors per competition added (8.4.7); camber rule no longer says "maximum"
   [`comparisons.f2_2024_iss4_1_vs_2025_iss3`].
6. **Setup freedoms are identical in F2 and F3 2025 (Art. 10.3.1–10.3.8)** and match KB `vehicle-07`. No anti-roll bar,
   heave spring or third element is named anywhere in the five texts [`facts.mentions_anti_roll_bar`,
   `mentions_heave_or_third_element` = false]. Any ARB adjustment would fall under the supplier-margin clause 10.3.1. This is
   consistent with lead-engineer override 7 (heave spring = spring/torsion-bar rate plus packer or bump-rubber gap), but
   the absence of a named element in the TR does not prove the car has none; the Dallara user manual decides.
7. **Tyre pressure minimum and camber limits are not numbers in the TR.** Both are set by the tyre manufacturer's
   technical preview and apply at all times during events and official tests; the TPMS is mandatory and may be used to
   monitor the minimum [`checks.tyre_pressure_and_camber.*.values.numeric_pressure_value_in_text` = false].
8. **Data path (F2 and F3 2025 identical):** telemetry means wireless data transmission, and adding wireless systems is
   forbidden except cameras, TPMS and approved biometric/medical devices; voice radio must carry no other data; the only
   GPS is the one in the promoter's marshalling system (official tests excepted); all logger data is kept in the system
   format and handed to the promoter within one hour of the last session; extra sensors may only be logged to the
   original ECU/logger through analogue inputs, one sensor per channel, after written approval for each competition; only
   the pitot tube and pushrod-end strain gauges may protrude into the external airflow; contactless speed/slip ("Datron")
   sensors and car-mounted infrared cameras are banned; one brake pressure sensor is mandatory; a timing transponder is
   mandatory [`checks.telemetry_wireless_radio`, `gps`, `logger_data_handover`, `additional_sensors`,
   `positioning_and_timing_systems`, `brake_pressure_sensor`]. This confirms KB `vehicle-08` and architecture must-fix 5.
9. **Laser ride-height sensors are not banned by name.** The 2025 texts restrict protrusion into the external airflow
   (8.4.11) and require approval, but do not list or forbid sensor types. The 2024 F3 text (previous car) explicitly
   whitelisted, as additional sensors: two laser ride-height sensors, four damper-travel potentiometers, a 3-axis
   accelerometer, a gyro, a steering-angle sensor, a pitot tube, a brake pressure sensor and a gearbox oil temperature
   sensor, with only the pitot tube allowed to protrude [`checks.additional_sensors.f3_2024_iss2.values.explicit_sensor_whitelist`].
   The architecture risk "laser installs may be constrained by Art. 8.4.11" should read "lasers must not protrude and need
   approval"; grade A (laser) team data is plausible and should be asked for (Dallara/team confirmation needed).
10. **Printed tolerance band typo:** Art. 3.4.2b reads "375 ≤ Y ≤ 375" in all four 2024+ texts; on a rendered crop of the F2
    2025 page the minus sign is absent from the printed page itself, and the other three text layers read the same. Read as
    |Y| ≤ 375 mm [`z0_band_lower_bound_sign_missing_in_text` = true].
11. **F2 prints the paired hole positions without a sign** ("Y=90", "Y=100"); symmetry follows from the both-sides clause and
    the Y = 0 symmetry requirement of Art. 3.2.2. F3 prints "+/-90" explicitly [`hole_groups[*].positions[*].y_sign`].

## 4. Article table (F2 2025 Issue 3 vs F3 2025 Issue 5)

Pages are identical in both 2025 documents unless noted. "F2 vs F3" lists only differences found by the extractors or the
article comparison [`comparisons.f2_2025_iss3_vs_f3_2025_iss5`]. F3 Issue 4b has the same article numbers and pages.

| Topic | Article (page) | Concise paraphrase | F2 vs F3 | Constrains (pack parameter / data layer) | Check id |
|---|---|---|---|---|---|
| Car mass definition | 2.7 (p. 7) | Car mass always includes the driver in complete racing apparel. | same | `pack.mass.m_min` datum | `car_mass_definition` |
| Minimum mass | 4.1 (p. 12) | Car without fuel must weigh at least the stated minimum at all times; provisional until the first official test weighing; dry tyres used when checking. | F2 788 kg; F3 725 kg (Iss.5), 722 kg (Iss.4b) | `pack.mass.m_min_kg` per issue; mass prior m(t) = m_min + ballast margin + fuel(t) | `minimum_mass` |
| Ballast | 4.2 (p. 12) | Ballast must be tool-secured, immobile and only at supplier-specified positions; sealable. | same | CG position prior (supplier positions only) | `ballast` |
| Reference plane | 2.12.1 (p. 8) | Plane at the bottom of the sprung car (plank excluded) through three contact points inside the designated plank holes, after permitted shims/filler. | same | `pack.datum.reference_plane` (plank top, Z = 0); c<sub>pl</sub> = RH − t<sub>pl</sub> | `reference_plane` |
| Coordinates | 2.12.3, 2.12.4, 2.13.1–2.13.2 (p. 8) | Right-handed X rearward (X<sub>A</sub> = 0 on the front bulkhead plane A-A), Y to the car's right (0 on centre plane), Z up (0 on reference plane); plane C-C at X<sub>A</sub> = 1900; measurements with wheels straight, car stationary on a flat surface. | same | `pack.frame.fia_to_iso` x = x₀ − X, y = −Y, z = Z (ADR 12); datums X<sub>A</sub>, X<sub>C</sub>, X<sub>F</sub>, X<sub>R</sub> | `coordinate_system` |
| Numerical limits | 2.14 (p. 8) | Stated maxima/minima are limits regardless of the decimals quoted. | same | pack constants are hard limits | `numerical_precision` |
| Ground-gap devices, flexibility | 3.1.1 (p. 9), 3.5 (p. 11) | Aero parts rigid and immobile (DRS excepted); any device bridging the sprung car and the ground is prohibited; load/deflection tests may be introduced, nominally linear, flexibility as specified by the supplier. | same | floor model: no sealing skirts; `pack.floor.flex` prior | `ground_gap_and_flexibility` |
| Plank assembly | 3.2.2 (p. 9–10) | Plank top at Z = 0, symmetric about Y = 0; given forward/rear edges; 5 mm ± 0.5 mm new; 4 mm minimum accepted after wear, to be met at at least one position on the designated-hole peripheries; designated holes as listed in §5; M6 grade 12.9/10.9 fasteners, none more than 5 mm below the reference plane. | F2 X<sub>F</sub> 480 / X<sub>R</sub> −434, 7 holes; F3 X<sub>F</sub> 506 / X<sub>R</sub> −239, 3 holes | `pack.plank.t_new_m`, `t_tol_m`, `t_min_m`, `x_front_XF_m`, `x_rear_XR_m`, `holes[]`; decision constraint P(min t<sub>pl,i</sub> < 4 mm) ≤ ε | `plank_assembly` |
| Wing configurations | 3.3.2 (p. 10) | Front and rear wing assemblies only in user-manual configurations; the "HDF" rear wing configuration (acronym not expanded in the TR) may not be raced except at Monaco; tape on side-pod and brake ducts for temperature only. | same | `pack.aero.wing_config` (categorical); race-legality constraint on HDF | `wing_configurations` |
| Height measurement, tolerances | 3.4.1, 3.4.2 (p. 11) | Heights measured normal to the reference plane with 20 kg on the underfloor each side; ±5 mm positional tolerance for wings and floor behind X<sub>R</sub> = 0; Z ±5 mm for parts on Z = 0 within −375 ≤ Y ≤ 375 (sign restored, see finding 10) ahead of X<sub>R</sub> = 0; other bodywork ±5 mm. | same | `pack.floor.static_offset_prior` (±5 mm geometric tolerance, car-to-car RH offset) | `bodywork_measurement_and_tolerance` |
| Telemetry, wireless, radio | 8.1.5 (p. 16), 8.4.1 (p. 17), 8.6.2 (p. 18), 8.14 (p. 19) | Telemetry = wireless data transmission; no added wireless systems except cameras, TPMS, homologated biometric and approved medical devices; voice radio stand-alone with no data; radio equipment for voice only. | same | S-replay only for team logs; no telemetry profile in `ChannelMap` | `telemetry_wireless_radio` |
| GPS | 8.4.2 (p. 17) | Only the marshalling-system GPS; at official tests a camera-linked GPS not recorded on the ECU/logger is allowed. | same | L1b GPS-free localization for team logs | `gps` |
| Logger data | 8.4.3, 8.4.6 (p. 17), 8.4.13 (p. 18) | Original sensors may not be removed; all data recorded in the system format and copied to promoter staff within one hour of the last session each running day; cockpit flash recorder removable after qualifying and races. | same | L0 importer: post-session Marelli-format export | `logger_data_handover` |
| Additional sensors | 8.4.7 (p. 17), 8.4.8–8.4.15 (p. 18) | Extra sensors only logged to the original ECU/logger, analogue inputs, one sensor per channel, passive only, written approval per competition, no extra loggers or CAN extensions; nothing protrudes into the external flow except pitot tube and pushrod-end strain gauges; no tyre-temperature recorders except TPMS; no Datron-type speed/slip sensors or car-mounted infrared cameras. | same | T1/T2 observation operators and sensor-installation metadata; T2 lasers only if non-protruding and approved | `additional_sensors` |
| Positioning, timing | 8.9, 8.12 (p. 19) | Mandatory marshalling system with car positioning and race-control link; mandatory timing transponder. | same | L1b beacon/transponder resets | `positioning_and_timing_systems` |
| Setup freedoms | 10.3.1–10.3.8 (p. 23) | Settings within supplier adjustment margins; mounting points fixed; camber only via supplier spacers within tyre-supplier limits; only supplier springs and torsion bars; damper adjustment free within the supplied range; valves only from the manual range; no damper sub-component changes; thrust bearings/spacers at spring platforms allowed; only solid packers, metal wool washers and bump rubbers on damper shafts (no Belleville washers or extra coil springs). | same | setup space: spring/torsion-bar catalogue, damper clicks and valves, packer and bump-rubber gap, camber spacers | `suspension_setup_freedoms` |
| Tyres and pressure | 10.4.2, 10.4.3 (p. 24) | Air or nitrogen only; no tyre heating; promoter TPMS mandatory; carcass temperature not shown to teams; minimum pressures and camber limits from the tyre manufacturer's technical preview, respected at all times. | same (F3 Iss.5 accepts the struck "maximum" mark already present in F2 Iss.3) | decision constraint p<sub>tyre</sub> ≥ p<sub>min</sub>(event) (value not in TR); camber within tyre-supplier limits | `tyre_pressure_and_camber` |
| Brake pressure sensor | 11.2.1 (p. 26) | One brake pressure sensor is mandatory; a second one is optional data-acquisition equipment. | same | T1 channel always present | `brake_pressure_sensor` |

Other F2/F3 article differences (not pack-relevant): the power-unit definition includes a turbocharger only in F2
(5.1.2, 5.1.4); differential preload shims only in F2 (9.3.2); the F3 text garbles the series name in 10.2.1–10.2.2 (a
document typo, not a technical difference); 1.8, 2.5 and 2.12.4 differ only in case or punctuation.

## 5. Plank designated holes (coordinates in mm, FIA frame)

| Series / document | Holes (count × diameter ± tolerance) | Positions (X<sub>F</sub>, Y) | Role |
|---|---|---|---|
| F2 2025 Iss.3 | 3 × 80 ± 1.0 | (1080, +90), (1080, −90), (2580, 0) | reference-plane support and wear measurement |
| F2 2025 Iss.3 | 4 × 50 ± 1.0 | (630, 0), (1830, +100), (1830, −100), (2310, 0) | wear measurement |
| F2 2024 Iss.4.1 | 3 × 80 ± 0.15 and 4 × 50 ± 0.15 | same positions as 2025 | 80 mm: reference plane only; 50 mm: wear (Art. 3.4.3) |
| F3 2025 Iss.4b/Iss.5 | 3 × 82 ± 1.0 | (1200, +90), (1200, −90), (2700, 0) | reference-plane support and wear measurement |
| F3 2024 Iss.2 (previous car) | not listed in the TR (drawings in the Dallara manual) | — | thickness 5 ± 1 mm at all times, measured at one position around each original scrutineering hole (Art. 4.2) |

The F2 positions agree with `docs/equations.md` §0. For F3 the pack must not reuse the F2 wear-hole set.

## 6. Coordinate conventions and datum assumptions

- FIA frame (Art. 2.13.1): X rearward, Y right, Z up, right-handed; ISO 8855 conversion per ADR 12: x = x₀ − X, y = −Y,
  z = Z. Plank and hole positions are given in X<sub>F</sub> and X<sub>R</sub>, whose origins are not defined in the TR.
- **Inference (labelled, not a verified fact):** if X<sub>F</sub> = 0 and X<sub>R</sub> = 0 are the front and rear axle centre lines
  (the F1 convention suggested by KB `vehicle-22`, itself an unverified snippet) and the F2 wheelbase is 3135 mm (KB
  `vehicle-05`), the F2 plank runs from X<sub>F</sub> = 480 to X<sub>F</sub> = 2701, i.e. 2221 mm long, and all seven designated holes lie on
  it [`inferences.f2_2025_plank_geometry_with_axle_datum_assumption`, tagged `status: estimated`, `adr_refs: [ADR-0015]`].
  The same check cannot be run for F3 2025 because no F3 2025 wheelbase is in the KB. ADR-0015 records this datum as a
  provisional assumption for the packs until the Dallara manual or a team confirms it.
- Heights for legality are measured with 20 kg on each side of the underfloor (Art. 3.4.1c); static ride-height priors
  derived from legality drawings must carry that load case.

## 7. Wear rule interpretation (equations.md §3 "to be confirmed")

- 2025 wording (F2 Iss.3 after its change marks, F3 Iss.4b/Iss.5): the 4 mm minimum must be respected at at least one
  position on the peripheries of the designated holes.
- 2024 F2 wording (Art. 3.4.3): checked only at the four 50 mm holes, where at least one position on the periphery must
  reach the minimum. 2024 F3 wording (Art. 4.2): measured at one position around the periphery of each original hole.
- **Interpretation used for the packs (inference):** each designated hole is assessed separately, and it passes when at
  least one point on its periphery is ≥ 4 mm. Supporting evidence: the per-hole wording of the 2024 texts and the 2024 F2
  disqualification measured at the rearmost hole (KB `vehicle-21`). The per-hole wear model in `docs/equations.md` §3
  matches this reading; F2 2025 has seven assessed holes, F3 2025 three.

## 8. Issue applicability per audited event (inference from dates)

Regulation dates [`documents.*.facts.date_printed_page1`] compared with the publication dates of the event documents in
`sections.results` (see `docs/audits/f2_f3_results_sources.md`):

- F2 2025 rounds (Barcelona, Spielberg, Spa, Monza) all postdate Issue 3 (24 March 2025), the only 2025 issue listed.
- F3 2025 Barcelona (qualifying classification published 30.05.25) and Spielberg (27.06.25) predate Issue 5 (23 July
  2025): Issue 4b (722 kg). Spa (25.07.25) and Monza (05.09.25) postdate it: Issue 5 (725 kg), unless the FIA set another
  effective date (not stated in the text).
- F2 2024 rounds (June to September 2024) predate Issue 4.1 (17 October 2024). Its change marks against Issue 4.0 touch only
  Art. 7.2 [`facts.flagged_modified_articles`], so the audited articles read the same in Issue 4.0; issues before 4.0 are not
  on the index and were not audited.
- F3 2024 rounds postdate Issue 2 (11 June 2024), the only 2024 F3 issue listed. That issue describes the previous car
  (13-page structure, 698 kg with driver, no X<sub>F</sub>/X<sub>R</sub> plank geometry): 2024 F3 data must not calibrate the F3-2025 pack.

## 9. Knowledge-base and design follow-ups

| Item | Status after this audit |
|---|---|
| KB `vehicle-03` (plank, holes) | Confirmed with refinements: F2 hole Y signs are implied, not printed; F3 2025 has no 50 mm wear holes; wear wording as in §7. |
| KB `vehicle-04` (masses) | Confirmed: F2 788 kg, F3 722 kg (Iss.4b); F3 Art. 2.7 includes the driver. F3 Iss.5 = 725 kg (KB verifier note, `vehicle-06`). |
| KB `vehicle-07` (setup) | Confirmed for F2 and F3 2025; no ARB or third element named in the TR. |
| KB `vehicle-08` (data rules) | Confirmed for F2 and F3 2025. |
| `docs/architecture.md` laser risk (8.4.11) | Needs rewording: protrusion and approval constraints, not a laser ban (finding 9). |
| `docs/equations.md` §3 wear legality | Interpretation documented in §7 (inference with evidence). |
| ADR 12 datums | X<sub>F</sub>/X<sub>R</sub> origins undefined in the TR; the assumption is recorded in ADR-0015 (§6). |

## 10. Open items

- X<sub>F</sub>/X<sub>R</sub> origins, F3 2025 wheelbase, wing-configuration list, spring/torsion-bar catalogue and packer ranges: Dallara
  user manuals via the team (architecture open question, KB `vehicle-07` recommendation).
- Numeric minimum tyre pressures and camber limits per event: tyre-supplier technical previews, not in the TR and not
  audited here.
- Whether laser ride-height sensors are currently approved for F2/F3 2025 cars: team or promoter confirmation.
- Team Documentation SFTP items referenced by the TR (measurement procedures, TPMS procedure) are not public.
