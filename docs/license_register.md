# AD-TFS licence register

Engineering record of the licences that govern the code, Python environments, external tools, data and literature used by
AD-TFS PRISM-ROM. It is not legal advice: operational or commercial use for a team requires legal review first
(`docs/architecture.md`, Risks: "Commercial use only on team data after legal review").

- **Status:** M1 close-out version, updated 2026-09-17 (M0 bootstrap version 2026-09-14). Gate G1 requires "Licence register
  complete" (`docs/validation_gates.md`); its status is computed in `validation/reports/audit_licences.json` (§5.1).
- **Owner:** data steward (`docs/roadmap.md`, Roles: "licences, rate limits, allowlist, provenance").
- **Project licence:** `Proprietary - all rights reserved` (`pyproject.toml`). Copyleft code cannot be merged into it; GPL-3.0 is
  incompatible with a closed commercial tool (KB `oss-21`).
- **Scope:** the repository (`src/`, `tools/`, `spikes/`, `tests/`, `validation/`, `benchmarks/`, `video/`), every Python
  environment (including the `spikes/audits` project and the environments cached by `uv run --with`), external tools, data under
  `ADTFS_DATA_ROOT`, literature, and the M11 deliverables.
- **Orchestrator decisions applied (2026-09-16):** D1 (AC-gym host and file scope), D4 (promoter results PDFs), D5 (register
  owner decisions on Q2, Q5, Q11, Q13, Q16, Q17, Q22, Q23) and D9 (evidence registry and AC-gym ride-height roles).

### Evidence tags

| Tag | Meaning |
|---|---|
| KB `id` | Licence stated in a fact of `docs/knowledge_base.md`. |
| KB §topic section | Stated in a KB section without a fact id (resources table, open questions, verifier-added facts). When the KB marks the entry "inferred" or "not verified", the cell says so. |
| doc | Stated in the named repository document or in the approved plan, with no KB fact behind it. |
| M0 metadata, M0 read | Read locally at M0 from installed files: `.venv/Lib/site-packages/` (mainly `*.dist-info/`), `tools/ingest_fastf1/.venv/Lib/site-packages/`, `tools/ld_convert/.venv/Lib/site-packages/` (including SBOM files under `*.dist-info/sboms/`), the `pyvenv.cfg` of these environments and the base CPython installation that `pyvenv.cfg` names. From the local uv cache (`%LOCALAPPDATA%\uv\cache`): the unpacked `hatchling` wheel and the cached `uv run --with` environments (§2.5). Also the repository files named in the cell and the provenance sidecars under `ADTFS_DATA_ROOT/raw/acgym/`. Nothing was downloaded or installed. |
| M1 inventory | Read on 2026-09-16 by `tools/licence_inventory/licence_inventory.py` from installed metadata, licence files and SBOM files of every existing environment, with no network access (§2.6). Results, per-distribution licence-file SHA-256 values and the source manifest are in `validation/reports/audit_licences.json`. |
| verified 2026-09-16 | The M1 inventory normalized the licence the distribution declares for itself and it equals the value in this register (`audit_licences.json`, `register_claims`, status `matched`), or the named local licence file was read. |
| carried to Mn | Not verifiable from local files at M1; the check is carried to milestone Mn with the owner and reason given in §5. |

## 1. Policy

### 1.1 Sources and precedence

1. `CLAUDE.md`, sections "Forbidden actions" and "Environment".
2. `docs/architecture.md`, "Lead-engineer overrides applied at plan approval (2026-09-14)". The overrides take precedence over the
   design-panel text reproduced below them. The same overrides head `docs/roadmap.md`.
3. Orchestrator decisions for the M1 close-out (D1–D12, 2026-09-16); for this register D1, D4, D5 and D9.
4. Approved plan, §3 (user decisions and approved defaults) and §8 (data rules).
5. KB §oss Recommendations: "Keep a license register in the repo (MIT/BSD/Apache allowed; LGPL only as unmodified dependency; GPL
   and CC-NC only as reference)". KB §cfd Recommendations: never ship FluidX3D; keep OpenFOAM as a separate external tool that
   exchanges files only (the KB labels this an inferred licensing interpretation to verify).

### 1.2 Licence classes

| Class | Licences | Allowed | Not allowed | Basis |
|---|---|---|---|---|
| **P** permissive | MIT, MIT-0, MIT-CMU, BSD-2-Clause, BSD-3-Clause, 0BSD, ISC, Zlib, CC0-1.0, Apache-2.0 (including `WITH LLVM-exception`), PSF-2.0 and PSF-based licences. **M1 amendment:** the permissive identifiers found in unmodified wheels by the M1 inventory: `MIT-Modern-Variant`, `Unicode-3.0`, `Unicode-DFS-2016`, `BSL-1.0`, `Unlicense`, `X11`, `HPND`, `IJG`, `libtiff`, `WTFPL`, `BSD-3-Clause-Open-MPI`, `Python-2.0`, `FTL` (as the non-GPL FreeType option), `CC-BY-4.0` data files inside wheels, and the font licences `OFL-1.1`, `Bitstream-Charter` and the BaKoMa fonts licence (font embedding in deliverables stays under Q15) | Runtime or dev dependency. Vendoring or porting small parts while keeping copyright notices, the licence text and any Apache-2.0 `NOTICE` file | Removing notices | KB §oss Recommendations; M1 inventory (§2.6) |
| **W** weak copyleft | MPL-2.0 | Unmodified dependency only: `hypothesis`, `pathspec`, `certifi`, `tqdm` (`MPL-2.0 AND MIT`); and MPL-2.0 components compiled into unmodified wheels (Rust crates listed by the SBOMs of `hf-xet` and `ruff`; §2.6) | Copying or modifying MPL-covered files inside this repository | This register |
| **L** lesser copyleft | LGPL-2.1, LGPL-3.0 | Unmodified dependency; components of unmodified wheels (`libquadmath` in the Linux `numpy` and `scipy` wheels and FriBiDi in the Linux `pillow` wheel of the WSL venv, LGPL texts listed in the `torch` licence file; §2.6); unmodified input data with attribution (TUMFTM racetrack-database) | Modifying, vendoring or copying LGPL code | KB §oss Recommendations; KB `oss-08`, `track-01`; approved plan §8 ("LGPL-3.0, unmodified") |
| **G** strong copyleft | GPL-2.0-only, GPL-2.0-or-later, GPL-3.0 (including `GPL-3.0-only`), AGPL-3.0, without a licence exception or a non-GPL alternative (those cases are class E) | Running as an external process from a separate environment that exchanges files; inside that environment, a first-party wrapper that imports the GPL code and is itself licensed under the GPL (`tools/ld_convert/`, `GPL-3.0-only`; §2.4, Q4); reading as a methodology reference | Vendoring GPL code; importing, linking or copying it into proprietary code or its environments (for example ldparser, fluidfoam, OpenLAP) | `CLAUDE.md`; architecture §5 ADR 9 and repository layout; KB `oss-21` |
| **E** GPL family with an exception or a non-GPL alternative (**confirmed**, D5) | `GPL-3.0-or-later WITH GCC-exception-3.1`; `FTL OR GPL-2.0-or-later`; `Apache-2.0 OR GPL-2.0-only` | Components bundled in the unmodified upstream wheel of a locked dependency (§2.6: GCC runtime library in `numpy` and `scipy`, FreeType in `matplotlib`, `pillow` and `pypdfium2`, the `self_cell` crate in `cryptography`) | Extracting, modifying, vendoring or redistributing the bundled binaries; using such a component other than through that wheel | D5 (2026-09-16), Q22 |
| **PROP** proprietary vendor runtimes | `LicenseRef-NVIDIA-Proprietary` wheels; NVIDIA CUDA and Intel OpenMP terms inside the `torch` and `warp-lang` wheels | Unmodified, inside local research environments, never redistributed | Redistribution; extraction of DLLs or shared objects | Q14 (carried to M10) |
| **NC** non-commercial data | CC BY-NC 4.0, CC BY-NC-SA 4.0 | Research only, with `research_only: true` in the provenance sidecar and attribution | Commercial or operational use, product input, redistribution of raw data | `CLAUDE.md`; approved plan §3; KB `telemetry-16`, `groundtruth-14`; `docs/planning/design_panel.md` (licensing risk: "no redistribution of raw data") |
| **R** reserved or unclear rights | F1 timing data through FastF1; © FIA and promoter documents; publisher-copyright papers; repository copies without a stated licence; code without a licence file | Research use; citing individual values with their source; files kept under `ADTFS_DATA_ROOT` unless their terms reserve storage (D4) | Redistributing files; copying code or figures; bypassing paywalls or bot checks | KB `telemetry-17`; KB §oss verifier-added facts; `CLAUDE.md`; D4 |
| **X** excluded | FluidX3D (custom non-commercial licence); Taichi (technical exclusion); deserializing third-party pickles (security) | Nothing | Any use | `CLAUDE.md`; architecture ADR 9 and override 4; KB `cfd-03`, `cfd-08` |

### 1.3 Binding rules

1. **GPL isolation.** GPL code is never vendored or imported; GPL tools run only as external processes (`CLAUDE.md`). OpenFOAM runs
   in Docker and exchanges files only (architecture ADR 9). The `.ld` converter runs from its own environment in
   `tools/ld_convert/`: a `GPL-3.0-only` project with its own `uv.lock` and `.venv`; `src/adtfs` never imports it, and the two
   exchange files only (`tools/ld_convert/LICENSE-NOTICE.md`; §2.4, §4). A static scan of the M1 inventory finds no import of
   `ldparser` outside `tools/ld_convert/` and no import of the AC-gym loader anywhere (`audit_licences.json`, check
   `no_acgym_loader_or_ldparser_import_outside_converter`). Class E components inside unmodified wheels are allowed (D5, §1.2).
2. **Excluded components.** No FluidX3D and no Taichi (`CLAUDE.md`; architecture ADR 9). FluidX3D's licence allows only public
   research, education or personal use and forbids fee-based services, military use and AI training on its source (KB `cfd-03`).
   Taichi is excluded for technical reasons: its last release v1.7.4 (2024-07-31) predates Blackwell and there are open
   `CUDA_ERROR_ILLEGAL_ADDRESS` reports on RTX 5080/5090 (KB `cfd-08`). Its licence is not recorded in the KB.
3. **No pickle deserialization.** Third-party `.pkl` files are never downloaded or deserialized in any form, including sandboxes
   (`CLAUDE.md`; override 4). FastF1 `.ff1pkl` files are never written or loaded. HTTP-response caches that the ingest tool wrote on
   this machine with its JSON serializer are first-party data (D5, Q2); caches written elsewhere are never loaded. The M1 inventory
   finds no `.pkl`, `.pickle` or `.ff1pkl` file under `ADTFS_DATA_ROOT`.
4. **Research-only data.** OpenF1 and RACECAR data are for research only (`CLAUDE.md`). F1 timing data obtained through FastF1 is
   research-only as well (approved plan §3; KB `telemetry-17`). Outputs derived from research-only inputs carry a research-only
   tag (architecture Risks; `docs/planning/design_panel.md`, "research-only tags on derived outputs").
5. **Commercial path.** Operational or commercial use for a team relies on team-owned data after legal review (architecture Risks).
6. **Provenance.** Every downloaded file gets a sidecar with URL, licence, UTC time and SHA-256 (`CLAUDE.md`). The fields
   `ProvenanceRecord.licence` and `ProvenanceRecord.research_only` take the values of §3: the `licence` field holds the bare SPDX
   or `LicenseRef-*` identifier and any prose goes to `notes`. A download that follows redirects records the last hop in a dedicated
   `final_host` field and the host chain in `notes` (D1). Self-generated outputs follow §3.5.
7. **Hosts and access.** Downloads come only from the allowlist in `docs/data_sources.md`, whose host-matching rules are binding: a
   bare domain also covers its `www.` host, other subdomains are listed separately, a path entry allows only that path prefix, and
   redirect-only hosts are reached only through redirects that start at `huggingface.co` (D1). No account creation, no paywall or
   bot-check bypass (`CLAUDE.md`).
8. **Deliverables.** No copyrighted footage or logos (`CLAUDE.md`); F1 marks belong to Formula One Licensing B.V. (KB
   `telemetry-17`). The video uses self-generated visuals (G11). Literature figures digitized for internal validation are never
   redistributed (`docs/planning/design_panel.md`, Data strategy D1). By default, third-party figures and drawings are redrawn
   from cited values rather than reproduced.
9. **No third-party data in git.** Raw data, CFD fields, checkpoints and media live under `ADTFS_DATA_ROOT` (`CLAUDE.md`);
   `.gitignore` excludes `*.ld`, `*.ldx`, `*.pkl`, `*.pickle`, `*.ibt` and `*.parquet`, among others.
10. **Paywalled literature.** Only knowledge-base numbers are used unless the text is legitimately accessed (`docs/data_sources.md`,
    Zhang/Toet/Zerihan row; approved plan §12).
11. **Terms that reserve storage.** Files whose terms reserve storage in a retrieval system are not kept under `ADTFS_DATA_ROOT`;
    only per-value citations with URL and SHA-256 are kept (D4).

### 1.4 Named third-party code and its class

| Component | Licence | Class | Decision | Evidence |
|---|---|---|---|---|
| gotzl/ldparser | GPL-3.0 (the upstream `LICENSE` is the GNU GPL v3 text; the module itself carries no licence notice) | G | Imported only inside the `GPL-3.0-only` converter `tools/ld_convert/`, which installs it at a pinned commit and runs as a separate process (§2.4, §4) | doc: `docs/data_sources.md`; architecture Revision notes, must-fix 6 and open decisions (no KB fact id); M0 read: `tools/ld_convert/LICENSE-NOTICE.md`, `tools/ld_convert/ldparser_dist/hatch_build.py`, the installed `ldparser.py` |
| dasGringuen/assetto_corsa_gym (loader code) | MIT, but its `motec_ldparser.py` credits GPL-3.0 gotzl/ldparser | G (tainted) | Reference only; no code copied or imported (M1 static scan, §1.3 rule 1). Its session-label index `data/paths.yml` is read as data at a pinned commit with `yaml.safe_load` only (D1; §3.1) | KB `groundtruth-13` (code MIT); doc: architecture Revision notes 6 and Risks, `docs/data_sources.md`; M1 inventory checks `no_acgym_loader_or_ldparser_import_outside_converter` and `paths_yml_loaded_with_safe_load` |
| OpenF1 server code (br-g/openf1) | CC BY-NC-SA 4.0 | NC | Not vendored or modified; public API only, for research | KB `oss-03` |
| fluidfoam | GPL-3.0-or-later | G | Not imported; kept out of any distributed runtime | KB `oss-25`, `src-solvers-18` |
| OpenLAP (MATLAB) and its Python ports; OpenLapSim | GPL-3.0 | G | Methodology reference only | KB `oss-21` |
| quadprog; trajectory-planning-helpers (pins quadprog) | GPLv2+; LGPL-3.0 | G; L | Neither is a dependency; scipy splines instead | KB `oss-10` |
| TUMFTM laptime-simulation | LGPL-3.0 | L | Sanity-prior reference; unmodified if ever used | KB `oss-08` |
| linklab-uva/deep-dynamics | GPL-3.0 | G | Reimplemented from the paper, never vendored | KB §hysteresis Resources |
| nrsyed/half-car | GPL-3.0 | G | Not copied | KB `oss-27` |
| merlresearch/MetaLIC | AGPL-3.0 | G | Not copied | KB `oss-19` |
| FluidX3D | Custom non-commercial | X | Excluded | KB `cfd-03`; `CLAUDE.md` |
| Taichi | Not recorded in the KB | X (technical) | Excluded | KB `cfd-08`; `CLAUDE.md` |
| roussel-ryan/diff_hysteresis; lucaswsn/full-car-model; fddf22/Preisachmodel; YUANLei2021/Bouc-Wen-model | No licence file | R | Algorithm reference only; write from papers or textbooks | KB `oss-19`, `oss-27`, §oss verifier-added facts |
| TracingInsights acceleration gist | No licence stated | R | Baseline method reimplemented in-house; no gist code copied; no TracingInsights files downloaded (Q21 closed) | KB `oss-06`; KB §oss Recommendations |
| Ghia cavity data gist (ivan-pi) | No explicit licence; values come from a published paper | R | Values cited to Ghia, Ghia & Shin (1982) through KB `cfd-11`; gist file not copied. One format inspection of the gist page by the CFD lane on 2026-09-14 (host outside the allowlist; scratch copy deleted; none of its values used) is a recorded deviation (Q11) | KB §cfd Resources, `cfd-11`; `docs/audits/cfd_toolchain_smoke.md` |
| CommonRoad vehicle models | BSD-3-Clause | P | Equation reference, ported with attribution | KB `oss-07` |
| MonotonicNetworks | MIT | P | May be a dependency or vendored with attribution | KB `oss-18`, §oss verifier-added facts |

### 1.5 Inconsistencies in repository documents: status at the M1 close-out

These documents are owned by other lanes unless stated; this register records the conflict and follows §1.1.

- **Pickle sandbox. Resolved.** `docs/data_sources.md` no longer describes a sandbox (data steward, M1). The G1 row of
  `docs/validation_gates.md` states that no `.pkl` is downloaded or deserialized. `docs/architecture.md` (ADR 9 text,
  `tools/pkl_sandbox/` in the layout) and `docs/roadmap.md` (M1 row, Safety rails, data-steward role) keep the wording only inside
  the verbatim design-panel text that override 4 supersedes (Q6 closed).
- **Hypothesis licence. Resolved.** The last row of `docs/data_sources.md` now marks `hypothesis` as MPL-2.0 (class W). Approved
  plan §8 still says "MIT/Apache"; this register (M1 inventory) governs.
- **Bundled GPL-family components. Resolved.** Class E is confirmed for components inside unmodified wheels (D5, Q22); the M1
  inventory itemizes them (§2.6).
- **Gadola et al. 2022. Open.** KB §aero Resources says "CC BY 4.0 (stated on page)" and KB `hysteresis-25` says CC-BY, while KB
  §vehicle Resources says "CC BY assumed, not verified" (Q12, carried to M11).
- **Allowlist gaps. Resolved.** `us.aws.cdn.hf.co` is a redirect-only host (D1); the Hub API path
  `huggingface.co/api/datasets/dasgringuen` is listed; RACECAR (`s3://racecar-dataset`) is not downloaded; the Ghia gist and DFG
  2D-2 hosts stay off the list and the one gist page access is a recorded deviation (Q11). The 114 redirected `.ld` sidecars
  under `ADTFS_DATA_ROOT/raw/acgym/data_sets` now carry `final_host=us.aws.cdn.hf.co`; the closure check passes.
- **AssettoCorsaGym download scope. Resolved.** D1 widens the scope to `.ld`, `.ldx` and `laps_info.csv`; `data/paths.yml` is read
  with `yaml.safe_load` only (Q5).
- **AC-gym ride-height channels. Resolved in the evidence registry.** ADR-0013 decision 2 (validation role only) and decision 3
  (axle ride-height variation in G4 with the BRN-train/RBR-val/MNZ-test split) conflicted. D9 settles it:
  `configs/provenance/circularity.yaml` gives the BRN/RBR `Ride Height` channels a development role for the Q1 observation
  operators and the MNZ channels a validation role, scored as datum-free variation (residual after the geometric map when
  suspension-travel or tyre channels are estimator inputs), with ride-height and suspension-travel skill counted as correlated
  evidence. The ADR text itself is amended by the docs lane.
- **Evidence registry. Resolved.** `docs/architecture.md` and ADR-0007 plan `configs/provenance/evidence_registry.yaml`; D9
  declares `configs/provenance/circularity.yaml` to be that registry (header note), and
  `tests/unit/provenance/test_provenance_evidence_registry.py` checks that no 2D item feeds a loop-width parameter.
- **FastF1 schedule backend. Registered.** FastF1 3.8.3 loads the event schedule from `theOehrly/f1schedule` on
  `raw.githubusercontent.com` (already allowlisted); the source now has rows in §3.1 and `docs/data_sources.md`. Open action for the
  ingest and FastF1-audit lanes: the `LICENCE_LABEL` constants (`tools/ingest_fastf1/src/adtfs_ingest/schema.py`,
  `src/adtfs/data/audit_fastf1.py`) still write prose instead of `LicenseRef-F1-timing-data-rights-unclear` (§5.1, criterion 3).
- **Mandate trace. Open.** `docs/mandate_trace.yaml` PLAN-DEF-05 and PLAN-M0-02 still describe `tools/ld_convert/` as not present
  at trace creation; they are left for the trace owner to refresh.
- **TracingInsights data. Resolved.** `docs/validation_gates.md` (Ablations) and `docs/mandate_trace.yaml` (INS-PREM-02) use
  TracingInsights accelerations; the baseline is recomputed in-house (Q21), so no `docs/data_sources.md` row is needed.
- **triton-windows. Open until M10.** `CLAUDE.md` and KB `realtime-10` require `triton-windows` 3.4.x for `torch.compile`, but it is
  not declared in `pyproject.toml`, not in `uv.lock` and not installed in `.venv` (M1 inventory). Its registration and the TinyCC
  licence check are carried to M10 (Q15).

## 2. Python dependencies

Declared in `pyproject.toml`; locked versions from `uv.lock`. The main lock has 79 entries at M0 (the project, the declared
packages and their dependencies, including 14 Linux-only `nvidia-*-cu12` wheels, the Linux `triton` 3.4.0 and two `torch`
variants). The M1 inventory (§2.6) reads 68 distributions in `.venv` (63 at M0, plus `jsonschema` and its four dependencies now
in the dev group), 49 in `tools/ingest_fastf1/.venv`, 32 in `tools/ld_convert/.venv` and 27 in the new `spikes/audits/.venv`.
Outside `tools/ld_convert/.venv`, no distribution declares a GPL, LGPL, AGPL, non-commercial or proprietary licence for itself;
inside it, the converter project `adtfs-ld-convert` and the packaging shim `gotzl-ldparser` declare `GPL-3.0-only` (class G,
§2.4). MPL-2.0 appears for `hypothesis`, `pathspec`, `certifi` and, as `MPL-2.0 AND MIT`, `tqdm` (class W). Of the 104 licence
statements of §2 and §4 that the inventory compares with installed metadata, 103 match exactly and one (`nvidia-ml-py`) matches
by class only (`audit_licences.json`, `register_claims`).

Bundled components are different. The inventory itemizes every component outside class P that wheel licence files, `License`
fields or SBOMs list (§2.6). In the Windows environments:

- `scipy` 1.18.1 and `numpy` 2.5.3: the GCC runtime library, statically linked into the bundled OpenBLAS DLL, under
  `GPL-3.0-or-later WITH GCC-exception-3.1` (class E). Their Linux wheels in the WSL venv also bundle `libgfortran` (the same
  GCC runtime component) and `libquadmath` under `LGPL-2.1-or-later` (class L).
- `matplotlib` 3.11.2, `pillow` 12.3.0 and `pypdfium2` 5.13.0: FreeType under `FTL OR GPL-2.0-or-later` (class E).
- `pillow` 12.3.0: its SBOM also lists the optional `libimagequant` 4.4.1 (`GPL-3.0-or-later`) and FriBiDi (`LGPL-2.1-or-later`).
  `PIL.features.version` returns `None` for `libimagequant`, `fribidi` and `raqm` in every Windows environment that has pillow, so
  these components are not built into the installed wheel.
- `cryptography` 50.0.1 (ingest, `spikes/audits` and the uv cache environments): the `self_cell` crate under `Apache-2.0 OR GPL-2.0-only` (class E)
  and a statically linked OpenSSL 4.0.2 with no licence assertion in the SBOM (carried to M12).
- `torch` 2.8.0+cu129: its licence file contains a GPL-3.0 text attributed to a third-party source-tree test directory
  (`third_party\kineto\libkineto\third_party\dynolog\third_party\cpr\test`; carried to M12), two LGPL texts (class L) and Intel
  licence terms (Q14).
- `warp-lang` 1.17.0: NVIDIA CUDA and libmathdx licence terms among its third-party notices (Q14).

Usage modes: **runtime** = imported by `src/adtfs`, installed unmodified from PyPI (or, for `torch` on Windows, the explicit
`pytorch-cu129` index) and never vendored; **dev** = tests, lint and type checks, not imported by shipped code; **build** = build
backend only.

### 2.1 Runtime dependencies (`[project.dependencies]`)

| Package | Constraint | Locked | Licence | Evidence | Mode | Notes |
|---|---|---|---|---|---|---|
| `numpy` | `>=2.2,<3` | 2.5.3 | BSD-3-Clause, with bundled parts under 0BSD, MIT, Zlib and CC0-1.0; bundled GCC runtime library under `GPL-3.0-or-later WITH GCC-exception-3.1` (class E) | verified 2026-09-16 (M1 inventory); metadata `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`; `licenses/LICENSE.txt` lists OpenBLAS (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI) and the GCC runtime library | runtime | The GCC runtime library is statically linked into the bundled OpenBLAS DLL and is not listed in `License-Expression` (§2; D5, Q22). |
| `scipy` | `>=1.15` | 1.18.1 | BSD-3-Clause; bundled GCC runtime library (class E) | verified 2026-09-16 (M1 inventory); BSD classifier refined to three clauses from the `License` field text, which also lists OpenBLAS, LAPACK and the GCC runtime library | runtime | §2; D5, Q22. |
| `numba` | `>=0.62` | 0.67.0 | BSD-2-Clause | verified 2026-09-16 (M1 inventory); metadata `BSD`, two-clause `LICENSE` | runtime | Pulls `llvmlite` 0.49.0, declared `BSD-2-Clause AND Apache-2.0 WITH LLVM-exception` (verified 2026-09-16). |
| `pandas` | `>=2.2` | 3.0.5 | BSD-3-Clause | verified 2026-09-16 (M1 inventory); metadata `BSD 3-Clause License` | runtime | The main environment runs pandas 3. FastF1 needs `pandas<3` and lives in `tools/ingest_fastf1/` (§2.3; `CLAUDE.md`; KB `telemetry-02`). |
| `pyarrow` | `>=21` | 25.0.1 | Apache-2.0 | verified 2026-09-16 (M1 inventory); metadata `Apache-2.0`, with `NOTICE.txt` | runtime | Parquet is the exchange format with the ingest tool (`CLAUDE.md`). |
| `pydantic` | `>=2.10` | 2.13.5 | MIT | verified 2026-09-16 (M1 inventory) | runtime | Pulls `pydantic-core` 2.46.5 (MIT, verified 2026-09-16). |
| `pydantic-settings` | `>=2.7` | 2.15.0 | MIT | verified 2026-09-16 (M1 inventory) | runtime | Pulls `python-dotenv` 1.2.3 (BSD-3-Clause, verified 2026-09-16). |
| `pyyaml` | `>=6.0` | 6.0.3 | MIT | verified 2026-09-16 (M1 inventory) | runtime | — |
| `torch` | `==2.8.0` | 2.8.0 from PyPI (non-Windows); 2.8.0+cu129 from the `pytorch-cu129` index (Windows) | BSD-3-Clause | verified 2026-09-16 (M1 inventory); KB §realtime Resources (PyTorch wheel indexes) | runtime | The Windows wheel bundles NVIDIA CUDA and cuDNN DLLs and Intel OpenMP (`libiomp5md`) in `torch/lib`. Its `LICENSE` contains NVIDIA notices, Intel terms, two LGPL texts and a GPL-3.0 text attributed to a third-party test directory (§2; Q14; carried to M12). On Linux the lock resolves the NVIDIA libraries as separate `nvidia-*-cu12` wheels. |
| `warp-lang` | `>=1.17` | 1.17.0 | Apache-2.0 | verified 2026-09-16 (M1 inventory); KB `oss-23`, `cfd-07` | runtime | PyPI wheels are built with the CUDA 12.9 runtime (KB `cfd-07`). The wheel ships third-party notices, including `cuda-LICENSE.txt` (NVIDIA Software License Agreement and CUDA Supplement), `nvrtc-LICENSE.txt`, `libmathdx-LICENSE.txt` and `llvm-LICENSE.txt` (Q14). |
| `nvidia-ml-py` | `>=12.570` | 13.610.43 | BSD-3-Clause | M1 inventory 2026-09-16: metadata `BSD` without a clause count (same class); M0 read: three-clause header in `pynvml.py` | runtime | The package holds only `pynvml.py` and `example.py`; `pynvml.py` loads `nvml.dll` from the installed NVIDIA driver (§4). |
| `psutil` | `>=6.0` | 7.2.2 | BSD-3-Clause | verified 2026-09-16 (M1 inventory) | runtime | — |
| `matplotlib` | `>=3.10` | 3.11.2 | Matplotlib License (PSF-based); bundled FreeType under `FTL OR GPL-2.0-or-later` (class E) | verified 2026-09-16 (M1 inventory); metadata "License agreement for matplotlib versions 1.3.0 and later", PSF classifier; the `License` field lists FreeType, HarfBuzz (`MIT-Modern-Variant`), Qhull and the bundled fonts | runtime | Ships DejaVu, STIX and other fonts under `OFL-1.1`, `Bitstream-Charter` and the BaKoMa fonts licence; check font terms before embedding fonts in deliverables (Q15). |
| `plotly` | `>=6.0` | 7.0.0 | MIT | verified 2026-09-16 (M1 inventory); KB `oss-26` | runtime | The dashboard inlines plotly.js (`include_plotlyjs='inline'`, KB `oss-26`). The bundled `plotly.min.js` (v4.0.0) starts with a copyright and MIT notice (M0 read); keep that header in the inlined HTML. |
| `typer` | `>=0.15` | 0.27.2 | MIT | verified 2026-09-16 (M1 inventory) | runtime | `adtfs` CLI. |
| `rich` | `>=13.9` | 15.0.0 | MIT | verified 2026-09-16 (M1 inventory) | runtime | — |

### 2.2 Dev group (`[dependency-groups].dev`) and build backend

| Package | Constraint | Locked | Licence | Evidence | Mode | Notes |
|---|---|---|---|---|---|---|
| `pytest` | `>=8.4` | 9.1.1 | MIT | verified 2026-09-16 (M1 inventory) | dev | — |
| `pytest-cov` | `>=6.0` | 7.1.0 | MIT | verified 2026-09-16 (M1 inventory) | dev | Pulls `coverage` 7.16.1 (Apache-2.0, verified 2026-09-16). |
| `hypothesis` | `>=6.130` | 6.168.0 | MPL-2.0 | verified 2026-09-16 (M1 inventory); KB §realtime Resources ("MPL-2.0 (inferred)") | dev | Class W: unmodified dependency only; no Hypothesis source is copied into the repository. |
| `ruff` | `>=0.12` | 0.16.7 | MIT | verified 2026-09-16 (M1 inventory) | dev | Its SBOM lists three MPL-2.0 Rust crates (`colored`, `option-ext`, `version-ranges`; class W) and `Unicode-3.0` crates (class P). |
| `mypy` | `>=1.17` | 2.3.1 | MIT | verified 2026-09-16 (M1 inventory) | dev | Pulls `pathspec` 1.1.1 (MPL-2.0, class W), `librt` and `ast-serialize` (both MIT) (verified 2026-09-16). |
| `types-PyYAML` | `>=6.0` | 6.0.12.20260906 | Apache-2.0 | verified 2026-09-16 (M1 inventory) | dev | Type stubs. |
| `types-psutil` | `>=6.0` | 7.2.2.20260906 | Apache-2.0 | verified 2026-09-16 (M1 inventory) | dev | Type stubs. |
| `jsonschema` | `>=4.26.0` (added to the dev group at the M1 close-out, D14) | 4.26.0 | MIT | verified 2026-09-16 (M1 inventory) | dev | Used by `tests/unit/contracts/test_contracts_roundtrip.py`. Pulls `attrs` 26.1.0, `jsonschema-specifications` 2025.9.1, `referencing` 0.37.0 and `rpds-py` 2026.6.3, all MIT (verified 2026-09-16). Closes the `jsonschema` part of Q23. |
| `hatchling` | `>=1.27` (`[build-system]`) | not in `uv.lock` or `.venv` (uv cache: 1.32.0) | MIT | verified 2026-09-16 (M1 inventory of the uv cache wheels) | build | Also the build backend of `tools/ingest_fastf1/`, `tools/ld_convert/` and its `ldparser_dist/` shim. The build-backend version is not locked; the `WHEEL` files of the locally built wheels name `hatchling 1.32.0` (M0 read). |

### 2.3 Isolated and planned Python packages (outside the main lock)

| Package | Environment | Constraint | Licence | Evidence | Mode | Notes |
|---|---|---|---|---|---|---|
| `fastf1` | `tools/ingest_fastf1/` (own uv project and lock) | `==3.8.3` | MIT | verified 2026-09-16 (M1 inventory); KB `telemetry-02`, `oss-01` | runtime of the ingest tool only | The main package never imports FastF1 (`CLAUDE.md`). The code licence does not cover the F1 data or the schedule data it loads (§3.1, KB `telemetry-17`). Its dependencies in the ingest venv declare permissive licences for themselves except `certifi` (MPL-2.0). Bundled components: `numpy`, `scipy`, `matplotlib`, `pillow` and `cryptography` as in §2. |
| `pandas` (ingest) | `tools/ingest_fastf1/` | `>=2.2,<3` (locked 2.3.3) | BSD-3-Clause | verified 2026-09-16 (M1 inventory) | runtime of the ingest tool | Needed by FastF1 (KB `telemetry-02`). |
| `numpy` (ingest) | `tools/ingest_fastf1/` | `>=2.2,<3` (locked 2.5.3) | As in §2.1 | verified 2026-09-16 (M1 inventory) | runtime of the ingest tool | Same locked version and licence files as the main environment (§2.1). |
| `pyarrow` (ingest) | `tools/ingest_fastf1/` | `>=21` (locked 25.0.1) | Apache-2.0 | verified 2026-09-16 (M1 inventory) | runtime of the ingest tool | Writes the Parquet files that the main package reads (`CLAUDE.md`). |
| `pytest`, `hypothesis` (ingest `dev` group) | `tools/ingest_fastf1/` | `>=8.4`; `>=6.130` (locked 9.1.1; 6.168.0) | MIT; MPL-2.0 | verified 2026-09-16 (M1 inventory) | dev (ingest tests) | They pull `colorama` 0.4.6 (BSD-3-Clause from its licence text), `iniconfig` 2.3.0 and `pluggy` 1.6.0 (MIT), `pygments` 2.21.0 (BSD-2-Clause) and `sortedcontainers` 2.4.0 (Apache-2.0) (verified 2026-09-16). `hypothesis` is class W. |
| `triton-windows` | Main environment, planned | 3.4.x for torch 2.8 | MIT | KB §realtime Resources ("MIT (Triton upstream license; inferred)"); KB `realtime-10` | runtime (GPU `torch.compile` path) | Not declared or installed at M1 (§1.5). It bundles TinyCC (KB `realtime-10`), whose licence is checked from the wheel's notices when it is installed: carried to M10 (Q15). |
| `onnxruntime-gpu` | Separate comparator environment | `<=1.26` (CUDA 12 build) | MIT | KB §realtime Resources; doc: `docs/data_sources.md` | Benchmark comparator only (G10) | Environment created at M10; the inventory is re-run then (Q16). Builds 1.27 and later use CUDA 13 and would mix CUDA runtimes with torch cu129 (KB §realtime verifier-added facts). |

XLB (with JAX), Manim Community Edition (with PyAV) and the Typst binding are listed with the external tools in §4.

### 2.4 `tools/ld_convert/` environment (GPL-3.0-only converter)

Own uv project (`tools/ld_convert/pyproject.toml`: `license = "GPL-3.0-only"`, licence files `COPYING` and `LICENSE-NOTICE.md`)
with its own `uv.lock` (32 packages) and `.venv` (32 distributions, M1 inventory). `LICENSE-NOTICE.md` places everything under
`tools/ld_convert/` under `GPL-3.0-only`; the `Proprietary - all rights reserved` licence of the root `pyproject.toml` does not
cover it. The tool runs only as a separate process (for example `uv run --project tools/ld_convert ld-convert ...`) and exchanges
files with `adtfs`: Parquet channel exports, JSON manifests, the dataset listing, provenance sidecars and
`validation/reports/audit_acgym.json` (`LICENSE-NOTICE.md`). `tools/ld_convert/tests/test_boundary.py` fails if a `src/adtfs`
module imports `ld_convert` or `ldparser`, if the root `pyproject.toml` depends on the converter, or if an `ldparser.py` is stored
in the tool tree outside `.venv`. Modes: **tool runtime** = used by `ld_convert` inside `tools/ld_convert/.venv` only; **tool
dev** = the tool's tests and type checks.

| Package | Constraint | Locked | Licence | Evidence | Mode | Notes |
|---|---|---|---|---|---|---|
| `adtfs-ld-convert` (the converter) | project | 0.1.0 (editable) | `GPL-3.0-only` (class G, first-party) | M1 inventory: metadata `GPL-3.0-only`; M0 read: `pyproject.toml`, `LICENSE-NOTICE.md` and `COPYING`, the GNU GPL v3 text with the same SHA-256 as the upstream ldparser `LICENSE` (§4) | tool runtime | `src/ld_convert/ld_reader.py` is its only module that imports `ldparser` (M0 read). The repository is not auto-pushed; explicit pushes follow `CLAUDE.md` and ADR-0019. Any distribution of it would carry this directory under its GPL terms, with `COPYING` (licence term; confirm in legal review). |
| `gotzl-ldparser` (packaging shim for gotzl/ldparser) | `==2026.2.22`, path source `ldparser_dist` in `[tool.uv.sources]` | 2026.2.22, built locally (not from PyPI) | Upstream GPL-3.0 (GNU GPL v3 `LICENSE`); shim metadata `GPL-3.0-only` (class G) | verified 2026-09-14: `gotzl_ldparser-2026.2.22.dist-info/extra_metadata/ldparser-LICENSE` is the GNU GPL v3 text and matches the digest pinned in `ldparser_dist/hatch_build.py`; the installed `ldparser.py` matches its pinned digest (M0 read); verified 2026-09-16 (M1 inventory) | tool runtime | Upstream commit, digests and build path: §4. The shim depends only on `numpy` (`uv.lock`). Its locally built wheel is also unpacked in the uv cache (§2.6). |
| `huggingface-hub` | `>=0.34,<2` | 1.31.0 | Apache-2.0 | verified 2026-09-16 (M1 inventory) | tool runtime | Hugging Face client for the dataset listing (§4). |
| `hf-xet` | via `huggingface-hub` | 1.6.0 | Apache-2.0 for the package; its compiled binary includes Rust crates under their own licences | verified 2026-09-16 (M1 inventory); SBOM `sboms/hf_xet.cyclonedx.json`: 238 components, among them `colored` 3.1.1 and `option-ext` 0.2.0 under MPL-2.0 (class W) and ICU4X crates under `Unicode-3.0` (class P, M1 amendment); no GPL or LGPL entry | tool runtime (installed; not imported by `ld_convert` code) | — |
| `defusedxml` | `>=0.7.1` | 0.7.1 | PSF-2.0 | verified 2026-09-16 (M1 inventory) | tool runtime | Parses the MoTeC `.ldx` files (`convert.py`). Class P. |
| `tqdm` | via `huggingface-hub` | 4.70.1 | `MPL-2.0 AND MIT` | verified 2026-09-16 (M1 inventory) | tool runtime | Class W: unmodified dependency only. |
| `numpy`; `pyarrow`; `pyyaml` | `>=2.2,<3`; `>=21`; `>=6.0` | 2.5.3; 25.0.1; 6.0.3 | As in §2.1 | verified 2026-09-16 (M1 inventory) | tool runtime | `numpy.libs` holds the bundled OpenBLAS DLL (§2); `numpy.libs` and `pyarrow.libs` hold Microsoft C++ runtime DLLs (`msvcp140*.dll`) (§4). |
| Other runtime dependencies (12) | via the packages above | `anyio` 4.15.1, `certifi` 2026.7.22, `click` 8.5.0, `colorama` 0.4.6, `filelock` 3.32.6, `fsspec` 2026.7.0, `h11` 0.16.0, `httpcore` 1.0.9, `httpx` 0.28.1, `idna` 3.19, `packaging` 26.3, `typing-extensions` 4.16.0 | MIT (`anyio`, `filelock`, `h11`); BSD-3-Clause (`click`, `colorama`, `fsspec`, `httpcore`, `httpx`, `idna`); `Apache-2.0 OR BSD-2-Clause` (`packaging`); PSF-2.0 (`typing-extensions`); MPL-2.0 (`certifi`) | verified 2026-09-16 (M1 inventory) | tool runtime | Class P, except `certifi` (class W). |
| Dev group and its dependencies (11) | `pytest>=8.4`, `mypy>=1.17`, `types-PyYAML>=6.0`, `types-defusedxml>=0.7` | `pytest` 9.1.1, `mypy` 2.3.1, `types-pyyaml` 6.0.12.20260906, `types-defusedxml` 0.7.0.20260504, `iniconfig` 2.3.0, `pluggy` 1.6.0, `pygments` 2.21.0, `librt` 0.15.0, `ast-serialize` 0.11.2, `mypy-extensions` 1.1.0, `pathspec` 1.1.1 | MIT (`pytest`, `mypy`, `iniconfig`, `pluggy`, `librt`, `ast-serialize`, `mypy-extensions`); Apache-2.0 (both stub packages); BSD-2-Clause (`pygments`); MPL-2.0 (`pathspec`) | verified 2026-09-16 (M1 inventory) | tool dev | Class P, except `pathspec` (class W). |

### 2.5 `spikes/audits` project and packages formerly added with `uv run --with`

Q23 is closed (D5): packages used by a gate-counted script are pinned by a lock file. `spikes/audits` is its own uv project
(`spikes/audits/pyproject.toml`, `package = false`) whose `uv.lock` pins `httpx` 0.28.1, `pdfplumber` 0.11.10, `pdfminer.six`
20260107, `pydantic` 2.13.5 and `pydantic-settings` 2.15.0, with `pytest` 9.1.1 in its dev group; its `.venv` holds 27
distributions (M1 inventory). `jsonschema` is in the main dev group (§2.2). The four environments that earlier `uv run --with`
commands left in the uv cache are still inventoried (§2.6) but no gate-counted command depends on them. A new `uv run --with`
package needs a row here and a lock file before its output counts toward a gate (§6).

| Package | Used by | Version | Licence | Evidence | Mode | Notes |
|---|---|---|---|---|---|---|
| `pdfplumber` | `spikes/audits/audit_regs.py`, `audit_results.py` (locked in `spikes/audits/uv.lock`) | 0.11.10 | MIT | verified 2026-09-16 (M1 inventory) | spike and audit scripts | Pulls `pdfminer.six` 20260107 (MIT), `pypdfium2` 5.13.0, `pillow` 12.3.0 (MIT-CMU), `charset-normalizer` 3.5.1 (MIT), `cryptography` 50.0.1 (`Apache-2.0 OR BSD-3-Clause`), `cffi` 2.1.1 (MIT-0) and `pycparser` 3.0 (BSD-3-Clause) (verified 2026-09-16). `pypdfium2` declares "BSD-3-Clause, Apache-2.0, dependency licenses" and ships `pdfium.dll` with build licence files for PDFium and its bundled libraries; FreeType among them is class E, and the IJG README wording that restricts a cited journal article (not the library) was reviewed (§2.6). |
| `httpx` | `spikes/audits/audit_common.py` (the allowlist-enforcing HTTP client of the audit scripts) and its tests (locked in `spikes/audits/uv.lock`) | 0.28.1 | BSD-3-Clause | verified 2026-09-16 (M1 inventory) | spike and audit scripts | Pulls `httpcore` 1.0.9 (BSD-3-Clause), `h11` 0.16.0 (MIT), `anyio` 4.15.1 (MIT), `idna` 3.19 (BSD-3-Clause), `certifi` 2026.7.22 (MPL-2.0, class W) and `typing-extensions` 4.16.0 (PSF-2.0). The DEM audit reaches the Copernicus buckets with plain HTTPS requests through it (§4, S3 client row). |
| `jsonschema` | `tests/unit/contracts/test_contracts_roundtrip.py` | 4.26.0 | MIT | verified 2026-09-16 (M1 inventory) | tests | Now locked in the main dev group (§2.2). |

### 2.6 M1 inventory (re-run 2026-09-17; initial close-out 2026-09-16)

`tools/licence_inventory/licence_inventory.py` (standard library only; command
`uv run --no-sync python tools/licence_inventory/licence_inventory.py`) read installed metadata, licence files and SBOM files of
every environment that exists at M1, without downloading anything, and wrote `validation/reports/audit_licences.json`. The WSL XLB
venv was read by its own Python 3.14.4 through `wsl -d Ubuntu`. The only code executed inside inspected environments is
`PIL.features.version`, to learn whether the optional copyleft components of the pillow SBOM are built in.

| Environment | Location | Distributions | Declared classes |
|---|---|---|---|
| `main` | `.venv` | 68 | P 65, W 2, first-party 1 |
| `ingest` | `tools/ingest_fastf1/.venv` | 49 | P 46, W 2, first-party 1 |
| `ld_convert` | `tools/ld_convert/.venv` | 32 | P 27, W 3, G 1 (`gotzl-ldparser`), first-party 1 (`adtfs-ld-convert`, GPL-3.0-only) |
| `spikes_audits` | `spikes/audits/.venv` | 27 | P 26, W 1 |
| uv `--with` cache environments (4) | `%LOCALAPPDATA%\uv\cache\archive-v0\*` with `pyvenv.cfg` | 7, 5, 8, 15 | P, with `certifi` (W) in two of them |
| `uv_cache_wheels` | every unpacked wheel in the uv cache, including the `hatchling` build backend | 109 | P 101, W 4, G 1 (`gotzl-ldparser` shim wheel), first-party 3 |
| `wsl_xlb` | `wsl -d Ubuntu`: `/path/to/adtfs-xlb/venv` | 62 | P 48, W 1, PROP 13 (the `nvidia-*-cu12` wheels, `LicenseRef-NVIDIA-Proprietary`) |
| comparator, video | — | absent | Inventory re-run when they are created (M10, M11) |

Every flag (a distribution or bundled component outside class P) carries a decision. The report lists 114 flags: 72 approved
(class W packages and crates, class E components under D5, class L components, the GPL converter shim and its cached wheel,
SBOM entries without a licence assertion that the wheel's own metadata or licence file covers, and the reviewed IJG README
wording in `pypdfium2`, which restricts a cited journal article rather than the library), 7 carried to M12, 1 carried to M5, 27
carried with Q14 to M10, and 7 marked not present. The main decisions:

- **Class E (D5, Q22):** the GCC runtime library in `numpy` and `scipy` (Windows and Linux wheels; the Linux `libgfortran` of
  the WSL `scipy` wheel is stated in its licence file as that component), FreeType in `matplotlib`, `pillow` and `pypdfium2`,
  and the `self_cell` crate (`Apache-2.0 OR GPL-2.0-only`) in `cryptography`.
- **Not present:** `libimagequant` (`GPL-3.0-or-later`) listed in the pillow SBOM is not built into any installed pillow wheel
  (`PIL.features.version('libimagequant')` is `None` in all six environments checked, and the uv cache holds the same wheel).
  The Linux pillow wheel of the WSL venv does include FriBiDi 1.0.16 (LGPL-2.1-or-later, class L) and raqm.
- **Carried to M12 (release audit):** the GPL-3.0 text in the `torch` licence file attributed to a third-party test directory;
  OpenSSL 4.0.2 statically linked into `cryptography` without an SBOM licence assertion (OpenSSL 3.0 and later is published under
  Apache-2.0 upstream, not verified from a local file).
- **Carried to M5:** `libXau` grafted by auditwheel into the Linux pillow wheel of the WSL CFD venv without a licence assertion.
- **Carried with Q14 to M10:** the 13 NVIDIA CUDA wheels of the WSL venv, the NVIDIA terms inside `warp-lang` (Windows 1.17.0 and
  WSL 1.12.1) and the Intel terms inside `torch`.

The WSL venv also holds `xlb` 0.3.1 (`Apache License 2.0`), `jax`, `jaxlib`, `jax-cuda12-plugin` and `jax-cuda12-pjrt` 0.11.1
(Apache-2.0), `warp-lang` 1.12.1 (Apache-2.0), `pyvista` 0.49.0 and `trimesh` 5.1.0 (MIT), `vtk` 9.7.0 (BSD-3-Clause) and
`numpy-stl` 4.0.1 (BSD-3-Clause) (M1 inventory).

## 3. Data sources

One row per source in `docs/data_sources.md`, plus the TracingInsights data that other repository documents use, the
`data/paths.yml` index from the AC-gym code repository and the FastF1 schedule data. The code and tool rows of
`docs/data_sources.md` are in §2 and §4. The "Sidecar" column gives the binding `licence` string and `research_only` flag for
`ProvenanceRecord` (§1.3 rule 6). `LicenseRef-*` marks a licence without an SPDX identifier or not yet verified. Usage modes:
**research-only** (no product input, no redistribution); **attribution** (open licence, credit and change notes); **unmodified**
(files kept byte-identical, derived products computed separately); **reference** (values and articles cited, files never
redistributed); **confidential** (terms set by the data owner). The M1 inventory compares every sidecar under
`ADTFS_DATA_ROOT` with these values (§5.1, criterion 3).

### 3.1 Telemetry, track and dataset sources

| Source | Licence | Evidence | Sidecar (`licence` / `research_only`) | Usage mode | Attribution | Constraints |
|---|---|---|---|---|---|---|
| F1 timing, car and position data through FastF1 3.8.3 (cache ≤20 GB) | No licence grant exists for the timing data; the data belongs to Formula 1 and FastF1 is unofficial. Library: MIT | KB `telemetry-17`, `telemetry-02`, `oss-01`; Q1 closed | `LicenseRef-F1-timing-data-rights-unclear` / `true` (also for derived Parquet and audit outputs) | research-only (proxy and validation bench, `CLAUDE.md` Mission) | "Formula 1 timing data accessed with FastF1 (MIT licence); FastF1 is unofficial and not associated with the Formula 1 companies." No F1 logos | ≥0.25 s between requests; hard limits of 200 calls/h to Jolpica and 500 calls/h to other APIs; bulk download once, never query at runtime (KB `telemetry-15`). The live-timing client needs an F1 account since v3.7.0 and is not used (KB §telemetry verifier-added facts; `CLAUDE.md`). No `.ff1pkl` files; the ingest tool's JSON HTTP cache is first-party (D5, Q2). No redistribution of the raw cache or derived Parquet. Hosts: `livetiming.formula1.com`, `api.jolpi.ca`, and `raw.githubusercontent.com` for the schedule data (next row) |
| FastF1 event-schedule data: `theOehrly/f1schedule` (`schedule_<season>.json`), the default schedule backend of FastF1 3.8.3 | Repository licence not recorded; schedule content derived from F1 calendar and timing data, so the first row's rights apply | M1 read: `fastf1/events.py` of FastF1 3.8.3 in `tools/ingest_fastf1/.venv` sets `_SCHEDULE_BASE_URL` to `https://raw.githubusercontent.com/theOehrly/f1schedule/master/`; the M1 licensing review found `schedule_2024.json` in the ingest HTTP cache | `LicenseRef-F1-timing-data-rights-unclear` / `true` | research-only; used inside the ingest tool only | As the first row | Cached by the ingest tool; never redistributed. Host `raw.githubusercontent.com` (allowlisted). The repository licence is read when the ingest lane next touches the schedule path, or the ingest tool switches to FastF1's live-timing schedule backend on an allowlisted host (ingest lane) |
| OpenF1 REST API | CC BY-NC-SA 4.0, "intended for educational purposes, personal learning projects, research, and non-commercial fan engagement"; separate API-data terms for commercial use not found | KB `telemetry-16`, `oss-03`; KB §oss Open questions | `CC-BY-NC-SA-4.0` / `true` | research-only cross-check of timestamps and units | "OpenF1 (openf1.org), CC BY-NC-SA 4.0", with a licence link and a note of changes. Adapted material, if ever shared, stays under the same licence | Free tier ≤3 req/s and ≤30 req/min (KB `telemetry-16`). Historical data only: data from 30 min before to 30 min after a session counts as live and needs a paid tier (KB §realtime verifier-added facts), so no live queries. No OpenF1 data stored at M1 (M1 inventory). Commercial terms: Q3, carried to M12. Host: `api.openf1.org` |
| Jolpica-F1 (via FastF1 and direct circuit records) | Code Apache-2.0; data licence not confirmed | KB §telemetry Resources and Open questions; doc: `docs/data_sources.md` | `LicenseRef-Jolpica-F1-data-unverified` / `true` | research-only metadata (schedules, results, circuit reference points) | "Jolpica-F1 (Ergast successor)" | 200 calls/h through the FastF1 client (KB `telemetry-15`); Jolpica's own rate limits not confirmed (Q10, carried to M2). Host: `api.jolpi.ca` |
| TracingInsights season telemetry repositories with published `acc_x`, `acc_y` and `acc_z` | Apache-2.0 repositories built from FastF1, so the F1 timing-data rights of the first row also apply | KB `telemetry-20`, `telemetry-17`; KB §telemetry Summary and Resources | `Apache-2.0 AND LicenseRef-F1-timing-data-rights-unclear` / `true` (only if ever downloaded) | Not used: the "TracingInsights accelerations" ablation recomputes the baseline in-house from FastF1 data following KB `telemetry-20` (Q21 closed) | — | No TracingInsights file under `ADTFS_DATA_ROOT` (M1 inventory). A download would first need a `docs/data_sources.md` row (§6) |
| TUMFTM racetrack-database (~16 MB) | LGPL-3.0 (the KB does not say `-only` or `-or-later`) | KB `track-01`, `oss-09`; approved plan §8 ("unmodified") | `LGPL-3.0` / `false` (the variant is recorded under Q9, carried to M2) | unmodified input data (centerlines and widths) | "TUMFTM racetrack-database (github.com/TUMFTM/racetrack-database), LGPL-3.0" | Upstream CSVs are never edited in place; track twins are computed separately. Any redistribution of the files keeps them unmodified with attribution and the licence text ("LGPL allows bundling with attribution", KB `track-01`). Hosts: `github.com`, `raw.githubusercontent.com`, `codeload.github.com` |
| OpenStreetMap `highway=raceway` ways via Overpass | ODbL (general OSM licence, not re-checked in the KB) | KB §track Resources, `track-20`; doc: `docs/data_sources.md` | `ODbL-1.0` / `false` | unmodified input for circuits missing from TUMFTM | "© OpenStreetMap contributors" (standard OSM credit; wording and share-alike reach recorded under Q8, carried to M11) | OSM-derived geometry stays internal (Q8). Overpass usage policy not recorded in the KB. Host: `overpass-api.de` |
| Copernicus DEM GLO-30/GLO-90 on AWS | Bucket readme: GLO-30 Public and GLO-90 are free for the general public under the Copernicus DEM licence; the licence page is on a host outside the allowlist | doc: `docs/data_sources.md`, `docs/audits/copernicus_dem.md`; KB §track Resources ("not verified in this session") | `LicenseRef-Copernicus-DEM` / `false` | reference (long-wavelength elevation prior and check only, KB `track-19`) | Wording recorded under Q7 (carried to M2) | Anonymous HTTPS access to buckets `copernicus-dem-30m` and `copernicus-dem-90m`. Some GLO-30 tiles are not public: check each venue and fall back to GLO-90. Tiles never redistributed. Hosts: `copernicus-dem-30m.s3.amazonaws.com`, `copernicus-dem-90m.s3.amazonaws.com` |
| AssettoCorsaGym dataset: Dallara F317 × BRN/RBR/MNZ human stints | CC BY 4.0 | KB `groundtruth-12`, `groundtruth-13` | `CC-BY-4.0` / `false` (raw files, listing and converted Parquet/JSON) | attribution. File scope `.ld`, `.ldx` and `laps_info.csv` (D1); `.pkl` files are never downloaded. Converted by the external GPL converter `tools/ld_convert` (§2.4). Suspension-travel, CG-height and pitch/roll truth; the ACTI `Ride Height` channels are datum-free simulator data with BRN/RBR development and MNZ validation roles (D9; `configs/provenance/circularity.yaml`); never absolute ride-height or stall truth (`CLAUDE.md`, ADR-0013) | "AssettoCorsaGym dataset (Hugging Face `dasgringuen/assettoCorsaGym`; arXiv 2407.16680), CC BY 4.0", plus a statement of changes (format conversion, channel selection, resampling) | `validation/reports/audit_acgym.json`: 259 files present (1,089,636,590 bytes) for 114 human stints; no pickle files. Budget ≤10 GB; download per car and track (KB `groundtruth-13`). Hosts: `huggingface.co/datasets/dasgringuen`, `huggingface.co/api/datasets/dasgringuen`, the LFS/Xet CDN hosts, and the redirect-only host `us.aws.cdn.hf.co`, which served the 114 `.ld` files (D1: accepted). Sidecars of redirected downloads record `final_host` (D1; closure verified 2026-09-17) |
| AssettoCorsaGym code repository: session-label index `data/paths.yml` at commit `ef0fa502bdd257fc2affad9361c02b3dbdfe1632` | MIT (code repository licence) | KB `groundtruth-13` ("code repo MIT"); M0 read: `tools/ld_convert/src/ld_convert/hf_dataset.py`, `listing.py` and the file's provenance sidecar | `MIT` / `false` | reference data read with `yaml.safe_load` only (D1): `human`/`ai` session labels for the stint selection; not loader code, and no repository code is copied or imported | Repository and commit recorded in the sidecar and the listing. The file is not copied or redistributed, so no notice needs to travel with it | Downloaded from `raw.githubusercontent.com` (allowlisted) with a sidecar; no published digest exists, so the sidecar SHA-256 is the integrity record. Q5 closed |
| RACECAR (optional subset) | CC BY-NC 4.0 | KB `groundtruth-14` | `CC-BY-NC-4.0` / `true` | research-only IMU-vs-GNSS derivation check; kept out of any commercial deliverable (KB §groundtruth Recommendations) | "RACECAR dataset (linklab-uva/RACECAR_DATA; arXiv 2306.03252), CC BY-NC 4.0" | Not downloaded: its data sit in `s3://racecar-dataset` (us-west-2), a host not on the allowlist (Q11 closed; M1 inventory finds no RACECAR source) |

### 3.2 Regulations and series documents

| Source | Licence | Evidence | Sidecar (`licence` / `research_only`) | Usage mode | Attribution | Constraints |
|---|---|---|---|---|---|---|
| FIA F1 Technical Regulations 2023 Issue 4 and Issue 7; 2025 Issue 2 | © FIA; publicly downloadable, not openly licensed | KB §vehicle Resources; doc: `docs/data_sources.md` | `LicenseRef-FIA-copyright` / `false` | reference (F1 bench packs) | Document title, issue, date and article for every value | PDFs stay under `ADTFS_DATA_ROOT` and are never redistributed; drawings are not reproduced. Hosts: `fia.com` (and `www.fia.com`), `api.fia.com` |
| FIA F2 Technical Regulations 2025 Issue 3 (and 2024 Issue 4.1); F3 2025 Issue 4b and Issue 5; F3 2024 Issue 2 | © FIA | KB §vehicle Resources; doc: `docs/data_sources.md`; `validation/reports/audit_regs_results_dem.json` | `LicenseRef-FIA-copyright` / `false` (also for derived regulation JSON) | reference (F2/F3 packs, setup space, per-hole wear, data-path constraints) | As above | As above |
| FIA stewards and Technical Delegate decision documents other than classifications (for example the F2 Technical Delegates Report) | © FIA | `docs/audits/f2_f3_results_sources.md` | `LicenseRef-FIA-copyright` / `false` | reference (values cited per document) | Document title, number and publication time | Never redistributed |
| Official F2 and F3 car pages | © F2 Promoter; © F3 Promoter | KB §vehicle Resources; doc: `docs/data_sources.md` ("© promoters") | `LicenseRef-promoter-copyright` / `false` | reference | Page URL for every value | No images or logos (`CLAUDE.md`). Manual retrieval only (Q13) |
| Official F2/F3 results and classifications (published as FIA decision documents) | © promoters; the F3 timing tables carry a Formula Motorsport Limited notice that reserves reproduction, storage in a retrieval system and transmission | `docs/audits/f2_f3_results_sources.md` §6; `audit_regs_results_dem.json` (`samples_with_copyright_storage_restriction_notice` = 5) | `LicenseRef-promoter-copyright` / `false` | reference (QSS calibration scalars), values cited per document with URL and SHA-256 | Source document for every value | D4: the five F3 classification PDFs with the storage reservation are deleted from `ADTFS_DATA_ROOT` with their sidecars (M1 inventory: none present); F2 results PDFs stay; no further scripted results retrieval; test fixtures copied from any results PDF are replaced with synthetic rows (regs lane). Q13 closed |
| FIA Appendix O 2026 | "FIA public document"; no open licence recorded | KB §track Resources, `track-14`; doc: `docs/data_sources.md` ("public") | `LicenseRef-FIA-public-document` / `false` | reference (geometric bounds) | Document and article | Not redistributed. Host: `fia.com` |
| FIM Standards for Circuits 2022 | "FIM public document"; no open licence recorded | KB §track Resources, `track-15`; doc: `docs/data_sources.md` ("public") | `LicenseRef-FIM-public-document` / `false` | reference (kerb baseline 0→+25 mm and 0→−25 mm) | Document and Art. 4.7 | Not redistributed. Host: `fim-moto.com` |

### 3.3 Literature and benchmark tables

| Source | Licence | Evidence | Sidecar (`licence` / `research_only`) | Usage mode | Attribution | Constraints |
|---|---|---|---|---|---|---|
| Gadola, Chindamo, Magri & Sandrini 2022, Energies 15(18):6677 | CC BY 4.0 | KB §aero Resources ("stated on page"), `hysteresis-25`; KB §vehicle Resources says "assumed, not verified" (§1.5; Q12 carried to M11) | `CC-BY-4.0` (confirm on retrieval) / `false` | attribution; GP2/F2-2018 reference pack and trend diagnostics only (`docs/data_sources.md`) | Full citation, DOI 10.3390/en15186677, licence, and changes to any adapted figure | Retrieved through `mdpi-res.com` because `www.mdpi.com` returns 403 |
| Porcar, Toet & Gamez-Montero 2021, Designs 5(3):45 | CC BY 4.0 (stated in the article) | KB §src-aero Resources | `CC-BY-4.0` / `false` | attribution; regime relations | Full citation and licence | Host: `mdpi-res.com` |
| Ma, Li, Zhang, Zou & Massaro 2026, Appl. Sci. 16(2):874 | MDPI gold open access; CC BY expected but not verified in the text | KB §src-aero Resources; KB §aero Resources ("CC BY assumed") | `LicenseRef-MDPI-OA-unverified` / `false` | reference until verified (Q12, carried to M11) | Full citation | Host: `mdpi-res.com` |
| Oxford ORA copies: Imani Masouleh & Limebeer; Perantoni & Limebeer (two papers) | Repository copies; licence not verified | KB §vehicle Resources, §track Resources; doc: `docs/data_sources.md` ("repository copies") | `LicenseRef-ORA-repository-copy` / `false` | reference (tyre and ride-height laws, priors) | Full citation for every value | Not redistributed. Host: `ora.ox.ac.uk` |
| Zhang, Toet & Zerihan 2006, Appl. Mech. Rev. 59(1):33-49 | ASME copyright; redistribution restricted | KB §aero Resources, §hysteresis Resources | `LicenseRef-ASME-copyright` / `false` | reference through KB numbers only unless legitimately accessed (`docs/data_sources.md`) | Full citation | The ASME host is not on the allowlist. No mirror copy is downloaded, stored or redistributed, and paywalls are never bypassed (`CLAUDE.md`). The KB values in `hysteresis-05` to `hysteresis-08` were extracted during planning from a third-party full-text copy on `f1-forecast.com`, which is not an allowlisted host (KB §hysteresis Resources; `docs/references.md` §3.2). Design documents rely on them: ADR-0003, ADR-0004, ADR-0007 and mandate trace INS-Q2 cite them, among others, and the G5 17° loop window (h/d 0.17–0.22) matches `hysteresis-05`. They are replaced with values from a legitimately accessed copy once one exists (approved plan §12; architecture Open decisions) |
| Kekus 2021 PhD thesis, University of Southampton ePrints 454321 | Not stated on retrieval | KB §src-aero Resources | `LicenseRef-Soton-ePrints-unstated` / `false` | reference (rake trend, fixed-ground provenance class) | Full citation | Not redistributed. Host: `eprints.soton.ac.uk` |
| Ayancik & Mulleners, arXiv 2110.08516 (JFM 2022) | arXiv preprint; licence not recorded | KB §hysteresis Resources | `LicenseRef-arXiv-unverified` / `false` | reference (τ priors; Q12, carried to M11) | Full citation | Host: `arxiv.org` |
| CFD benchmark values: Ghia, Ghia & Shin 1982 (gist); DFG 2D-2 (FeatFlow page); cylinder at Re 100 (arXiv 2605.02185) | Gist without an explicit licence (values from a published paper); public web benchmark; arXiv licence not recorded | KB §cfd Resources; KB `cfd-09`, `cfd-10`, `cfd-11` | `LicenseRef-benchmark-reference-values` / `false` | reference values in tests, from the KB only | The original publications (Ghia, Ghia & Shin 1982; Schäfer–Turek/FeatFlow; Posdziech & Grundmann 2007 as cited in KB `cfd-10`) | `gist.github.com` and `wwwold.mathematik.tu-dortmund.de` stay off the allowlist. Recorded deviation (Q11): one format inspection of the Ghia gist page by the CFD lane on 2026-09-14; scratch copy deleted; only KB `cfd-11` values used (`docs/audits/cfd_toolchain_smoke.md`) |

### 3.4 Required user inputs

| Source | Licence | Evidence | Sidecar (`licence` / `research_only`) | Usage mode | Attribution | Constraints |
|---|---|---|---|---|---|---|
| Source #8, "Comprehensive Research Compendium" (internal NotebookLM document, no URL) | Unknown | doc: `docs/data_sources.md` | `LicenseRef-user-provided-terms-unknown` / `true` until the user states terms | confidential reference | As the user specifies | Pending a user export; never committed (Q19, carried to M2) |
| Team sample export (Marelli/WinTAX or other), channel list and sensor installation details | Team-owned; supplied under NDA | doc: `docs/data_sources.md`; approved plan §12; architecture open decisions | `LicenseRef-team-NDA` / `false` (terms set by the NDA) | confidential; the basis for operational use after legal review (architecture Risks) | Per NDA | Never committed; handling rules come from the NDA, which does not exist yet (Q19) |

### 3.5 Self-generated outputs and tool-bundled files

| Files | Sidecar (`licence` / `research_only`) | Notes |
|---|---|---|
| Outputs generated by AD-TFS scripts from inputs that are not research-only (for example CFD smoke-test fields, logs and results under `ADTFS_DATA_ROOT/cfd/`) | `LicenseRef-ADTFS-proprietary` / `false` | `source_url` starts with `generated:` and names the script and commit. Prose such as "self-generated AD-TFS output" goes to `notes`. |
| Outputs derived from research-only or reserved-rights inputs | The identifier of the most restrictive input (for example `LicenseRef-F1-timing-data-rights-unclear` / `true`) | Research-only tags follow derived outputs (§1.3 rule 4). |
| OpenFOAM tutorial case files copied from the `opencfd/openfoam-default:2512` image | `GPL-3.0-or-later` / `false` | The Debian copyright files in the image state `License: GPL-3+` (`validation/reports/spike_cfd_toolchain.json`, `licence_evidence`). Kept under `ADTFS_DATA_ROOT`, never in git. |
| Third-party licence texts stored as evidence (for example `cfd/smoke/licences/microsoft_WSL_2.6.1_LICENSE.txt`) | The licence's own bare identifier (`MIT` for that file) / `false` | Downloaded from an allowlisted host with a sidecar. |
| Caches and ledgers that are not downloads: `cache/**` (first-party JSON HTTP cache, D5), `numba_cache/**`, `.gpu.lock`, `**/ingest_attempts.jsonl` | No sidecar required | Listed as exemptions in `audit_licences.json`. |

## 4. External tools

| Tool | Version | Licence | Evidence | Execution mode | Notes |
|---|---|---|---|---|---|
| OpenFOAM ESI (OpenCFD) | v2512 | GPL-3.0-or-later | verified 2026-09-16: `License: GPL-3+` in `/usr/share/doc/openfoam2512/copyright` and `/usr/share/doc/openfoam2512-tutorials/copyright` inside the image (`spike_cfd_toolchain.json`, `licence_evidence`); KB §cfd Resources | Inside a Docker container; case directories in, results out, file exchange only; never linked or imported (architecture ADR 9). Optional (approved plan §8) | Case templates in `src/adtfs/cfd/openfoam_templates/` are written in-house; tutorial cases are not copied into the repository (§3.5). That file exchange keeps the product outside the GPL is an inferred interpretation (KB §cfd Recommendations). |
| OpenFOAM container image | `opencfd/openfoam-default:2512@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319` | OpenFOAM GPL-3.0-or-later; base-image packages under their own licences | Image digest recorded in `spike_cfd_toolchain.json`; KB `cfd-15`. Base-image package licences: carried to M5 (the CFD milestone that uses the image) | Pulled from `registry-1.docker.io` (allowlisted); never pushed or redistributed | — |
| ldparser (gotzl/ldparser) | Commit `57935b7d7b15cce2532a593afba66728dc0927fe` (2026-02-22), installed as `gotzl-ldparser` 2026.2.22 in `tools/ld_convert/.venv` | GPL-3.0: the upstream `LICENSE` is the GNU GPL v3 text (SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`); `ldparser.py` carries no licence notice | verified 2026-09-14: `tools/ld_convert/LICENSE-NOTICE.md`; M0 read: the digests pinned in `tools/ld_convert/ldparser_dist/hatch_build.py` match the installed `ldparser-LICENSE` and `ldparser.py` (SHA-256 `df453e0b74309bc425f92e659f7d9bedc99a74496bbe961b2c279817961f56d5`) | Imported only by `tools/ld_convert/src/ld_convert/ld_reader.py`, inside the `GPL-3.0-only` converter (§2.4) that runs as a separate process from its own environment and exchanges files; never imported by `src/adtfs` and never vendored | Upstream has no packaging metadata, so the hatchling build hook of `ldparser_dist/` fetches `ldparser.py` and `LICENSE` at the pinned commit from `raw.githubusercontent.com` (allowlisted) and refuses to build on a digest mismatch. Q4 closed. |
| Hugging Face Hub client (`huggingface-hub`, with `hf-xet`) | 1.31.0 (`hf-xet` 1.6.0), locked in `tools/ld_convert/uv.lock` | Apache-2.0 (both packages); `hf-xet` compiles crates under MPL-2.0 (class W) and `Unicode-3.0` (class P) | verified 2026-09-16 (M1 inventory) | Python library inside `tools/ld_convert/.venv` only: `listing.py` calls `HfApi.dataset_info` and `HfApi.list_repo_tree`, which query URLs under `https://huggingface.co/api/datasets/dasgringuen/assettoCorsaGym` (allowlisted path since 2026-09-16); file downloads go through `urllib` with the tool's own host allowlist | Not used by `src/adtfs`. |
| XLB | 0.3.1 in the WSL venv `/path/to/adtfs-xlb/venv` | Apache-2.0 | verified 2026-09-16 (M1 inventory of the WSL venv: metadata `Apache License 2.0`); KB `oss-24`, `cfd-05` | Python library inside WSL2 Ubuntu; results exchanged as files | The venv pins `warp-lang` 1.12.1 for XLB 0.3.1 and holds `jax` 0.11.1 with its CUDA 12 plugins (Apache-2.0, verified 2026-09-16) and 13 `nvidia-*-cu12` wheels under `LicenseRef-NVIDIA-Proprietary` (Q14, carried to M10). |
| WSL2 with Ubuntu | WSL 2.6.1.0 (Microsoft Corporation); Ubuntu 26.04 LTS | WSL: MIT (repository `LICENSE` at tag 2.6.1). Ubuntu: the packages' own licences | WSL: no licence file is installed under `C:\Program Files\WSL` (M1 inventory); the MIT `LICENSE` of `github.com/microsoft/WSL` at tag 2.6.1 is stored by the CFD lane at `ADTFS_DATA_ROOT/cfd/smoke/licences/microsoft_WSL_2.6.1_LICENSE.txt` (SHA-256 `c2cfccb812fe482101a8f04597dfc5a9991a6b2748266c47ac91b6a5aae15383`, read 2026-09-16). Ubuntu: M1 inventory of the 544 installed packages, all with a `/usr/share/doc/<package>/copyright` file (463 with machine-readable `License:` lines; licence families by package: GPL 323, MIT/Expat/X11 213, LGPL 190, BSD 179, public domain 86, Apache 67, Artistic 24, MPL 14, other 233; no proprietary or non-commercial value) | Linux user space for XLB and JAX; used unmodified on this workstation | Q17 closed (D5): documented for personal research use on this workstation; re-checked before any team or commercial deployment (Q18). Packages only from `archive.ubuntu.com` and `security.ubuntu.com` (allowlist). |
| Docker Desktop | 4.48.0 (build 207573), engine 28.5.1 | Proprietary: Docker Subscription Service Agreement, last updated 2 July 2025 | verified 2026-09-16: `C:\Program Files\Docker\Docker\frontend\resources\LICENSE.rtf` (SHA-256 `8a9b643bbd34e8cb0ebaae7d1d95bf8e4f91be31a4dc79e532cb82870c829202`). Its section 4.2 restricts Docker Desktop without a paid subscription to non-commercial open-source projects or commercial undertakings with fewer than 250 employees and less than USD 10 million annual revenue | Local container runtime for OpenFOAM | Q17 closed (D5): documented for personal research use on this workstation; any team or commercial deployment re-checks the subscription terms first (Q18). The `tools/pkl_sandbox/` image in the architecture layout is not built (override 4). |
| Typst (Python binding `typst` and compiler) | Binding 0.15 (abi3 Windows wheel) | Apache-2.0 | doc: `docs/planning/design_panel.md`; not installed at M1: carried to M11 (Q15) | In-process build step that compiles the technical report to PDF (`report/typst/` in the architecture layout) | Not yet declared in `pyproject.toml`. Fonts embedded in the PDF carry their own licences (Q15). |
| Manim Community Edition | 0.21 | MIT | doc: `docs/planning/design_panel.md`; not installed at M1: carried to M11 (Q15) | Separate uv project `video/` (architecture layout); renders self-generated visuals only (G11) | Bundles PyAV (`av>=15`), so no system ffmpeg is needed; the licences of PyAV and of the FFmpeg libraries in its wheels are checked when `video/` is created (Q15). |
| uv | 0.12.13 (M1 inventory, `uv --version`) | MIT OR Apache-2.0 | KB §realtime Resources ("Apache-2.0/MIT" for the uv guide); the standalone binary installs no licence file (M1 inventory); licence-file check carried to M12 | Standalone binary at `%USERPROFILE%\.local\bin\uv.exe` (`CLAUDE.md`); manages environments; not shipped | Resolves only from allowlisted package hosts (`pypi.org`, `files.pythonhosted.org`, `download.pytorch.org`). |
| CPython | 3.13.5, the base interpreter of `.venv`, `tools/ingest_fastf1/.venv`, `tools/ld_convert/.venv`, `spikes/audits/.venv` and the cached `uv run --with` environments (`pyvenv.cfg`) | PSF-2.0 (Python Software Foundation License Version 2), with conditions for embedded Microsoft Distributable Code and bundled libraries | verified 2026-09-16: `%LOCALAPPDATA%\Programs\Python\Python313\LICENSE.txt` contains the PSF licence version 2 text (SHA-256 `62bec384df47b0328307db41455ff6ea2559e5546b394ac69148561b21703120`) | System component; started through uv or as `py -3.13` (`CLAUDE.md`); never redistributed | Class P. The `python` 3.11 on PATH is never used (`CLAUDE.md`). The WSL venv runs Ubuntu's CPython 3.14.4. |
| Git for Windows (`git`) | 2.53.0.2 | GPL-2.0-only (Git). The components bundled by Git for Windows carry their own licences | verified 2026-09-16: `C:\Program Files\Git\LICENSE.txt` contains the GNU GPL version 2 text (SHA-256 `5b2198d1645f767585e8a88ac0499b04472164c0d2da22e75ecf97ef443ab32e`); bundled component licences not itemized (external tool, never redistributed; carried to M12) | External processes only: `git` for the version-control workflow and the G0 checks, and its `sh` for the `.githooks/` scripts; never linked, imported or redistributed | Class G tool used as §1.3 rule 1 allows. The hooks are project scripts, not Git code. |
| GitHub CLI (`gh`) | 2.100.0 | MIT | KB: not recorded; no licence file is installed with `gh.exe`; licence-file check carried to M12 | External process only: `gh auth token --user <account>` supplied the credential for the single bootstrap `git fetch` (`docs/roadmap.md`, Git bootstrap); never redistributed | The credential is scoped to that one command and never echoed, stored or placed in a URL; the global account is never switched (ADR-0011, decision 4; `CLAUDE.md` Git rules). |
| NVIDIA driver (CUDA driver, NVML) | 592.19 (DriverStore `nvhm.inf`, `DriverVer` 32.0.15.9219) | NVIDIA licence terms not stored locally | M1 inventory: the driver package's `license.txt` holds third-party notices only (SHA-256 `9006e6f9ac1be55664f872c0f80f5837c566e9ba92590139102a0d184e1041d8`); carried to M10 (Q14) | System component used by torch, Warp and `nvidia-ml-py` | Never redistributed. |
| Microsoft Visual C++ runtime DLLs | Inside the CPython installation (`vcruntime140*.dll`) and inside wheels (`msvcp140*.dll` under `numpy.libs`, `pandas.libs`, `pyarrow.libs`, `llvmlite.libs`, `rapidfuzz.libs`) | Microsoft software licence terms (proprietary) | M0 read; the redistributable package itself (needed by the planned `triton-windows`) is checked at M10 (Q15) | System and wheel-bundled runtime libraries; never redistributed | No Microsoft download host is on the allowlist (§1.3 rule 7). Visual Studio Build Tools are not installed and not planned (KB §realtime Verifier-added facts). |
| S3 client for Copernicus DEM tiles | None used | — | Closed: `spikes/audits/audit_dem.py` uses HEAD requests, S3 prefix listings and header-only range reads over HTTPS through `httpx` (§2.5, locked in `spikes/audits/uv.lock`) | — | A future S3 client needs a row here before first use (§6). |
| Remotion | Not installed | Unknown | Fallback only; checked before any use: carried to M11 (Q15) | Fallback to Manim only (`docs/roadmap.md`, MVP cut order) | Not installed until its licence is checked. |

## 5. Licence questions: status at the M1 close-out (updated 2026-09-17)

Owner: data steward. Every question is closed with evidence or carried to a named milestone with owner and reason. A closed
question has closure checks computed by `tools/licence_inventory/licence_inventory.py`. The current report has no
`action_pending` checks; carried questions keep their rule until the named milestone.

| # | Question | Status | Resolution, or carry-forward (milestone, owner, reason) and rule until then | Evidence and closure checks |
|---|---|---|---|---|
| Q1 | Rights on F1 timing data accessed through FastF1 | Closed | No licence grant exists; the data belongs to Formula 1 and FastF1 is unofficial. Final rule for public F1 data: research-only proxy and validation bench, no redistribution of raw or derived data, no product input, no F1 logos; sidecar `LicenseRef-F1-timing-data-rights-unclear` / `true`. Commercial or team use is Q18. | KB `telemetry-17`, `telemetry-02`, `oss-01`; `CLAUDE.md` Mission |
| Q2 | FastF1 cache versus the no-pickle rule | Closed (D5) | JSON HTTP caches written by the ingest tool on this machine are first-party; `.ff1pkl` files are never written or loaded; caches written elsewhere are never loaded. | `tools/ingest_fastf1/src/adtfs_ingest/cache_policy.py`; checks `no_pickle_like_files_in_data_root`, `fastf1_json_cache_present` |
| Q3 | OpenF1 API-data terms for commercial use | Carried to **M12**, data steward | Reason: commercial terms matter only for a commercial deliverable. Rule: research only; ShareAlike; no live queries. | KB `telemetry-16`, `oss-03`; no OpenF1 data stored |
| Q4 | GPL-3.0 ldparser invocation and exclusion of the AC-gym loader | Closed | Option (b) implemented (§2.4); point (c) confirmed by the static import scan. | `tools/ld_convert/LICENSE-NOTICE.md`, `tests/test_boundary.py`; check `no_acgym_loader_or_ldparser_import_outside_converter` |
| Q5 | AssettoCorsaGym dataset terms and download scope | Closed (D1, D5) | Scope widened to `.ld`, `.ldx` and `laps_info.csv` (CC BY 4.0 metadata) for Dallara F317 BRN/RBR/MNZ human stints; `data/paths.yml` read with `yaml.safe_load` only; `.pkl` never downloaded. | `audit_acgym.json`; checks `acgym_raw_files_within_scope`, `no_pickle_like_files_in_data_root`, `paths_yml_loaded_with_safe_load` |
| Q6 | Stale pickle-sandbox text | Closed | `docs/data_sources.md` fixed; G1 row fixed; remaining wording sits in verbatim design-panel text superseded by override 4 (§1.5). | checks `data_sources_has_no_sandbox_text`, `validation_gates_g1_has_no_sandbox_load` |
| Q7 | Copernicus DEM licence and attribution wording | Carried to **M2**, data steward | Reason: the M2 elevation layer is the first product use of tiles; the licence page is on a host outside the allowlist, so the owner allowlists it or records the wording from an allowlisted copy before then. Rule: internal long-wavelength checks only; tiles never redistributed. | `docs/audits/copernicus_dem.md` |
| Q8 | ODbL share-alike for OSM-derived track twins; Overpass usage policy | Carried to **M11**, data steward | Reason: deliverables are the first place OSM-derived geometry could be published. Rule: OSM-derived geometry stays internal; figures carry "© OpenStreetMap contributors". | KB §track Resources |
| Q9 | LGPL-3.0 variant of TUMFTM racetrack-database and its reading for CSV data | Carried to **M2**, data steward | Reason: the M2 track twin is the first derived product built from the centerlines. Rule: unmodified files, attribution, no redistribution; sidecars `LGPL-3.0`. | KB `track-01`, `oss-09` |
| Q10 | Jolpica-F1 data licence and rate limits | Carried to **M2**, data steward | Reason: QSS calibration metadata at M2 is the first substantive use. Rule: research only; 200 calls/h through FastF1; sidecars `research_only: true`. | KB §telemetry Open questions |
| Q11 | Allowlist gaps | Closed (D1, D5) | `us.aws.cdn.hf.co` allowlisted as a redirect-only host (Hugging Face LFS CDN, reached only through redirects from `huggingface.co`); the 114 `.ld` files are accepted; the final redirect host goes into the sidecar field `final_host`. Hub API path listed. Gist page access recorded as a CFD-lane deviation (only KB `cfd-11` values used). RACECAR not downloaded; the DFG 2D-2 host stays off the list. | `docs/data_sources.md` Download allowlist; checks `allowlist_names_redirect_only_hf_cdn`, `sidecar_hosts_within_allowlist`, `acgym_redirected_downloads_record_final_host`, `racecar_not_downloaded` |
| Q12 | Licences of unverified literature | Carried to **M11**, data steward | Reason: the technical report is the first document that could reproduce figures. Rule: values cited and extracted only; figures redrawn; PDFs never redistributed. | §3.3 |
| Q13 | FIA, FIM and promoter terms | Closed (D4) | The five F3 classification PDFs with the storage reservation are deleted with their sidecars; per-value citations with URL and SHA-256 stay in `audit_regs_results_dem.json`; F2 results PDFs stay with sidecars `LicenseRef-promoter-copyright`; FIA Technical Delegate reports keep `LicenseRef-FIA-copyright`; no further scripted results retrieval; synthetic test fixtures replace rows copied from results PDFs (regs lane). Car pages: manual retrieval, values cited per page. | `docs/audits/f2_f3_results_sources.md` §6; checks `f3_results_pdfs_removed`, `f2_results_sidecars_relabelled` |
| Q14 | NVIDIA and Intel terms for the GPU stack | Carried to **M10**, data steward | Reason: the CUDA comparator environments are created at M10, and the driver's NVIDIA terms are not stored locally. Evidence recorded now: NVIDIA and Intel licence files in the `torch` and `warp-lang` wheels, 13 NVIDIA wheels in the WSL venv (§2.6). Rule: wheels, DLLs, drivers and environments are used unmodified and never redistributed. | `audit_licences.json` flags and `system_tools.nvidia_driver` |
| Q15 | Deliverable toolchain licences (Typst, Manim/PyAV/FFmpeg, fonts, TinyCC) | Carried to **M11** (TinyCC and the MSVC redistributable with `triton-windows` at **M10**), data steward | Reason: none of these tools is installed at M1. Rule: no toolchain binaries redistributed; the plotly.js MIT header stays in the inlined dashboard. | §2.3, §4 |
| Q16 | Transitive inventory for every environment | Closed (D5) | §2.6 inventory of every existing environment, including the uv cache and the WSL XLB venv; every flag carries a decision. The comparator and video environments are inventoried when created. | `audit_licences.json`; checks `inventory_covers_all_existing_environments`, `no_unresolved_inventory_flags` |
| Q17 | Docker Desktop and WSL2 terms | Closed (D5) | Documented for personal research use on this workstation (§4 rows): Docker Subscription Service Agreement section 4.2; WSL MIT licence at tag 2.6.1; Ubuntu package copyright files. Re-checked before any team or commercial deployment (Q18). | checks `docker_subscription_agreement_recorded`, `wsl_ubuntu_package_copyrights_inventoried` |
| Q18 | Research-only derived outputs in material shared with a team | Carried to **M12**, orchestrator with legal review | Reason: sharing decisions belong to the release audit. Rule: outputs derived from research-only inputs are labelled research-only; nothing is shared. | architecture Risks |
| Q19 | Terms of user-supplied inputs | Carried to **M2**, data steward with the user | Reason: M2 localization is the first milestone that would ingest a team export. Rule: confidential; never committed; terms recorded before first use. | `docs/data_sources.md` Required user inputs |
| Q20 | Optional simulator recordings (EA F1 25, iRacing) | Carried to **M9**, orchestrator (user decision) with the data steward | Reason: studies at M9 are the first use. Rule: nothing recorded or used until the terms are checked. | KB §groundtruth Resources |
| Q21 | TracingInsights files versus in-house recomputation | Closed | In-house recomputation from FastF1 data following KB `telemetry-20`, research only; no TracingInsights files downloaded; no gist code copied. | check `tracinginsights_not_downloaded` |
| Q22 | Classification of GPL-with-exception and dual-licence components in wheels | Closed (D5) | Class E confirmed for components inside unmodified wheels (§1.2); itemized in §2.6. | check `class_e_components_itemized` |
| Q23 | Registration and pinning of packages added with `uv run --with` | Closed (D5) | `spikes/audits` is its own uv project whose lock pins `pdfplumber` and `httpx`; `jsonschema` is in the main dev group (§2.5). | checks `jsonschema_locked_in_main_dev_group`, `audits_project_lock_pins_packages` |

### 5.1 G1 completion criteria

D5 defines the G1 item "licence register complete" as: no question without a closure or a carry-forward entry, and the §2.6
inventory exists. `validation/reports/audit_licences.json` computes `summary.g1_licence_register_complete` more strictly:

1. All 23 questions have a closure or a carry-forward entry with milestone, owner and reason (§5).
2. The §2.6 inventory covers every existing environment, and every flag outside classes P, W and L carries a recorded decision or
   carry-forward (check `no_unresolved_inventory_flags`).
3. Every closure check passes, so no question is `action_pending`.

The report also computes, without making it part of the G1 item, whether every file under `ADTFS_DATA_ROOT` has a sidecar whose
`licence` and `research_only` values equal §3 (`criterion3_sidecar_values_match_register`, per-group mismatch counts with the
owning lane). At the 2026-09-17 run the remaining mismatches belong to other lanes: FastF1 raw streams and audit outputs still carry
the prose label instead of `LicenseRef-F1-timing-data-rights-unclear` (ingest and FastF1-audit lanes), and CFD sidecars still
append prose to the identifier or use the project licence text instead of `LicenseRef-ADTFS-proprietary` (CFD lane). All
closure checks pass at that run.

## 6. Maintenance

- Add a row here before adding any Python dependency, external tool or data source; update the allowlist in
  `docs/data_sources.md` in the same change. A package used by a gate-counted script is pinned by a lock file (Q23).
- When a carried item is checked, replace "carried to Mn" with "verified YYYY-MM-DD" and cite the licence file path or URL.
- Re-run `uv run --no-sync python tools/licence_inventory/licence_inventory.py` whenever a `pyproject.toml`, a `uv.lock`, a tool
  environment, the WSL venv or a sidecar convention changes, and before every gate that includes the licence item.

| Date | Change |
|---|---|
| 2026-09-14 | Initial register (M0 bootstrap). |
| 2026-09-14 | Added the `tools/ld_convert/` environment (§2.4), `uv run --with` packages (§2.5, Q23) and the ingest `dev` group (§2.3); the inventory section became §2.6. Recorded the pinned ldparser commit and `GPL-3.0-only` wrapper (§1.2, §1.3, §4, Q4), the Hugging Face client (§4), the AssettoCorsaGym download scope, `data/paths.yml` and the `us.aws.cdn.hf.co` host (§1.5, §3.1, Q5, Q11), and the stale mandate-trace entries (§1.5). |
| 2026-09-16 | M1 close-out: recorded decisions D1, D4, D5 and D9; ran the §2.6 inventory (`tools/licence_inventory/`, `validation/reports/audit_licences.json`) and replaced the "verify at M1" tags with verified evidence or carry-forwards; closed Q1, Q2, Q4, Q5, Q6, Q11, Q13, Q16, Q17, Q21, Q22 and Q23 and carried the rest with milestone and owner; confirmed class E, amended classes P, W and L and added class PROP (§1.2); added the FastF1 schedule source, the FIA Technical Delegate document row and §3.5; updated the §1.5 status and the G1 criteria (§5.1). |
| 2026-09-17 | Re-ran the inventory after the AC-gym sidecar audit; confirmed all closure checks pass and refreshed the M1 evidence report. |
