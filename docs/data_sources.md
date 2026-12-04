# AD-TFS data sources and downloads

Only resources that are in the knowledge base (KB) or verified during review are used. Raw data lives in `ADTFS_DATA_ROOT` outside the repo, with a total budget of ≤60 GB: ≤20 GB FastF1 cache, ≤10 GB AssettoCorsaGym (AC-gym), ≤15 GB CFD fields, ≤10 GB checkpoints, and the remainder as margin. Every downloaded file carries a provenance sidecar (URL, licence, time, SHA-256); the `licence` and `research_only` values are those of `docs/license_register.md` §3.

| Resource | URL | Licence | Size | Purpose |
|---|---|---|---|---|
| FastF1 3.8.3 (isolated venv) | https://github.com/theOehrly/Fast-F1 | MIT code; F1 data rights unclear (research only) | ≤20 GB | Native streams 2020+; track twin; kinematics bench |
| FastF1 event-schedule data (default schedule backend of FastF1 3.8.3) | https://raw.githubusercontent.com/theOehrly/f1schedule/master/schedule_2024.json | Repository licence not recorded; schedule data derived from F1 timing and calendar data (research only, `docs/license_register.md` §3.1) | one small JSON file per season | Event schedule lookup inside the ingest tool only |
| OpenF1 REST | https://openf1.org/docs/ | CC BY-NC-SA 4.0 | API, ≤30 req/min | Cross-check (research only) |
| Jolpica-F1 (via FastF1) | https://github.com/jolpica/jolpica-f1 | Apache-2.0 code; data licence unverified | metadata | Schedules and results |
| TUMFTM racetrack-database | https://github.com/TUMFTM/racetrack-database | LGPL-3.0 | ~16 MB | Centerlines and track boundaries |
| OSM raceways (Overpass) | https://wiki.openstreetmap.org/wiki/Tag:highway=raceway | ODbL | per circuit | Circuits missing from TUMFTM |
| Copernicus DEM GLO-30/90 on AWS, no account (`--no-sign-request`, buckets `copernicus-dem-30m`/`-90m`) | https://registry.opendata.aws/copernicus-dem/ | Copernicus DEM free licence (exact wording pending, register Q7) | tiles | Long-wavelength elevation check. Some GLO-30 tiles are not public, so tile availability is checked per venue (e.g. Baku); fall back to GLO-90 |
| AC-gym dataset: Dallara F317 × BRN/RBR/MNZ human stints | https://huggingface.co/datasets/dasgringuen/assettoCorsaGym | CC BY 4.0 | 259 files, 1,089,636,590 bytes, for the 114 human stints (`validation/reports/audit_acgym.json`); ≤10 GB | Suspension travel, CG height and pitch/roll truth, plus the ACTI `Ride Height` channels as datum-free simulator data (ADR-0013; evidence roles in `configs/provenance/circularity.yaml`). File scope: `.ld`, `.ldx` and `laps_info.csv` only (decision D1); no `.pkl` |
| AC-gym code | https://github.com/dasGringuen/assetto_corsa_gym | MIT, but `motec_ldparser.py` credits GPL-3.0 gotzl/ldparser | small | Reference only (GPL-tainted); no code is copied or imported. Its data index `data/paths.yml` at a pinned commit is read as data with `yaml.safe_load` only (decision D1) |
| ldparser | https://github.com/gotzl/ldparser | GPL-3.0 | small | External .ld→Parquet converter in a separate tool venv, invoked as a process |
| RACECAR (optional) | https://github.com/linklab-uva/RACECAR_DATA | CC BY-NC 4.0 | subset | IMU-vs-GNSS derivation check (research only). Not downloaded: its data bucket `s3://racecar-dataset` is not on the allowlist |
| FIA F1 TR 2023 Iss.4/Iss.7; 2025 Iss.2 | https://www.fia.com/sites/default/files/fia_2023_formula_1_technical_regulations_-_issue_4_-_2022-12-07.pdf ; https://www.fia.com/sites/default/files/fia_2023_formula_1_technical_regulations_-_issue_7_-_2023-08-31.pdf ; https://www.fia.com/system/files/documents/fia_2025_formula_1_technical_regulations_-_issue_02_-_2025-02-26.pdf | © FIA | ~2 MB each | F1 bench packs |
| FIA F2 TR 2025 Iss.3 (verified: Art. 2.12–2.13 frames, 3.2.2 plank and holes, 3.3.2 wing configs, 8.4.1–8.4.15 data rules, 8.6.2, 8.9, 8.12, 10.3.1–10.3.8, 10.4.3e/f, 11.2.1); F3 TR 2025 Iss.4b and Iss.5 index | https://api.fia.com/sites/default/files/documents/2025_fia_formula_2_technical_regulations_-_issue_3_-_2025.03.24.pdf ; https://api.fia.com/sites/default/files/documents/2025_fia_formula_3_technical_regulations_-_issue_4b_-_2025.03.24.pdf ; https://www.fia.com/regulation/category/106 | © FIA | ~0.3 MB | Packs, setup space, per-hole wear, data-path constraints. F3 equivalents verified at M1 |
| Official F2/F3 car pages (verified: Marelli logging; F3 "no telemetry"; F2 front torsion bars / rear springs, twin dampers; F3 ±2.6 g / −1.9 g) | https://www.fiaformula2.com/About/14LCsEEMG9yyx5DkhcN1J8/the-car-and-engine-f2 ; https://www.fiaformula3.com/en/latest/article/the-car-and-engine-f3.5tGE8Qr5FdTJJwaUN0YbWq | © promoters | 1 page each | Wheelbase 3135 mm, suspension layout, soft envelopes |
| Official F2/F3 results and classifications (best laps, race fastest laps, average speeds) | FIA decision documents on fia.com (located at M1, `docs/audits/f2_f3_results_sources.md`) | © promoters (classifications); © FIA (other decision documents) | scalars | QSS calibration targets, cited per value with URL and SHA-256. No further scripted retrieval (decision D4). F3 classifications that reserve storage in a retrieval system are not kept under `ADTFS_DATA_ROOT` |
| FIA Appendix O 2026; FIM Circuit Standards 2022 | https://www.fia.com/system/files/documents/appendix_o_2026_published_23122025.pdf ; https://www.fim-moto.com/fileadmin/user_upload/Documents/2022/Circuits_Standards_2022_updated_05May2022.pdf | public | 0.7 / 2.4 MB | Geometric bounds; kerb baseline (0→+25 / 0→−25 mm) |
| Oxford ORA papers (Imani Masouleh & Limebeer; Perantoni & Limebeer ×2) | https://ora.ox.ac.uk/objects/uuid:856dd2b0-3df9-4daa-a4f7-9462dc7cd2f8/files/m3fb7226495d64be875ddfdc868095771 ; https://ora.ox.ac.uk/objects/uuid:ce1a7106-0a2c-41af-8449-41541220809f/files/m776aa23411ad9d78c36f96620a0e0f0b ; https://ora.ox.ac.uk/objects/uuid:3a7cfbe2-facf-479f-9208-089b1b22b2ae/files/m5feeaf402b8fd560735c9b24a344dca5 | repository copies | ~1–1.5 MB | Tyre and ride-height laws, priors |
| Gadola et al. 2022 (use the mdpi-res path; www.mdpi.com returns 403) | https://mdpi-res.com/d_attachment/energies/energies-15-06677/article_deploy/energies-15-06677.pdf (DOI 10.3390/en15186677) | CC BY 4.0 | ~5 MB | Map form, decay baseline, consistency trends (GP2/F2-2018 reference pack only) |
| Porcar/Toet/Gamez-Montero 2021; Ma et al. 2026 | https://mdpi-res.com/d_attachment/designs/designs-05-00045/article_deploy/designs-05-00045.pdf ; https://mdpi-res.com/d_attachment/applsci/applsci-16-00874/article_deploy/applsci-16-00874.pdf | CC BY / MDPI OA | 3.25 / 17.5 MB | Regime relations; moving-ground provenance |
| Zhang/Toet/Zerihan 2006 (KB numbers only unless legitimately accessed); Kekus thesis; Ayancik & Mulleners | https://asmedigitalcollection.asme.org/appliedmechanicsreviews/article/59/1/33/450607/Ground-Effect-Aerodynamics-of-Race-Cars ; https://eprints.soton.ac.uk/454321/1/PK_Thesis.pdf ; https://arxiv.org/abs/2110.08516 | ASME / repository / arXiv | — | Canonical-body loop prior; rake trend (fixed-ground provenance class); τ priors |
| CFD benchmarks (Ghia, DFG 2D-2, cylinder Re 100) | https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219 ; https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html ; https://arxiv.org/pdf/2605.02185 | public | tables | Ladder. The gist and FeatFlow hosts are not on the allowlist: tests use the KB values (`cfd-09`, `cfd-10`, `cfd-11`). One gist page access by the CFD lane on 2026-09-14 is a recorded deviation (register Q11) |
| XLB 0.3.1 (WSL2); Warp 1.17; OpenFOAM ESI v2512 (Docker) | https://github.com/Autodesk/XLB ; https://github.com/NVIDIA/warp ; https://www.openfoam.com/news/main-news/openfoam-v2512 | Apache-2.0 / Apache-2.0 / GPL-3.0 | wheels / container | CFD |
| PyTorch 2.8.0+cu129 (installed); triton-windows 3.4.x; onnxruntime-gpu ≤1.26 (CUDA 12 build, comparator only, separate venv) | https://download.pytorch.org/whl/cu129/torch/ ; https://github.com/triton-lang/triton-windows | BSD-3 / MIT / MIT | wheels | GPU batch and CUDA streaming comparators |
| uv, hypothesis, pydantic-settings, pyarrow, nvidia-ml-py, plotly 7, Typst binding, Manim CE | https://github.com/astral-sh/uv ; https://pypi.org/project/plotly/ | permissive except hypothesis (MPL-2.0, class W in `docs/license_register.md`) | small | Environment, testing, products |

## Required user inputs
- **Source #8** in `sources.md`, "Comprehensive Research Compendium" (internal NotebookLM document with no URL). Needs a user export.
- **Team sample export** (Marelli/WinTAX or other), plus the channel list and sensor installation details (Art. 8.4.7).

## Download allowlist
Hosts are matched exactly. A bare domain also covers its `www.` host; any other subdomain is listed on its own. An entry with a path allows only that path prefix on the host.

- **Packages and code:** `pypi.org`, `files.pythonhosted.org`, `download.pytorch.org`, `github.com`, `objects.githubusercontent.com`, `raw.githubusercontent.com`, `codeload.github.com`.
- **Hugging Face:** `huggingface.co/datasets/dasgringuen` (dataset files) and `huggingface.co/api/datasets/dasgringuen` (Hub API listing of the same dataset), with the LFS/Xet CDN hosts `cdn-lfs.huggingface.co` and `cas-bridge.xethub.hf.co`.
- **Redirect-only hosts:** `us.aws.cdn.hf.co` (Hugging Face LFS CDN; reached only through redirects that start at huggingface.co and never requested directly; decision D1, 2026-09-16).
- **F1 data:** `livetiming.formula1.com`, `api.jolpi.ca`, `api.openf1.org`.
- **Maps and elevation:** `overpass-api.de`, `copernicus-dem-30m.s3.amazonaws.com`, `copernicus-dem-90m.s3.amazonaws.com`.
- **Regulations and series sites:** `fia.com`, `api.fia.com`, `fim-moto.com`, `fiaformula2.com`, `fiaformula3.com`.
- **Literature:** `arxiv.org`, `mdpi-res.com`, `ora.ox.ac.uk`, `eprints.soton.ac.uk`.
- **Containers and WSL:** `registry-1.docker.io`, `auth.docker.io`, `production.cloudflare.docker.com`, `archive.ubuntu.com`, `security.ubuntu.com`.

A tool that follows redirects checks every hop against this list and records the last hop in the sidecar field `final_host` (the full host chain goes in `notes`). Redirects to a redirect-only host are followed only when the chain starts at `huggingface.co`.

## Rules
- Physics uses no merged or interpolated FastF1 samples.
- Third-party `.pkl` files are never downloaded or deserialized, in any form and in any environment (lead-engineer override 4; ADR-0009). FastF1 `.ff1pkl` files are never written or loaded; the ingest tool caches HTTP responses with its own JSON serializer, and only caches it wrote on this machine are read (decision D5).
- No vendored GPL code. No FluidX3D, no Taichi.
- No account creation, no bypassing paywalls or bot checks.
- A new source or host gets a row in this document and in `docs/license_register.md` before its first download.
