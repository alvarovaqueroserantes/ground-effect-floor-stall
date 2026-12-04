# Licence notice: `tools/ld_convert`

## This tool is GPL-3.0

Everything under `tools/ld_convert/` (source, tests, the `ldparser_dist/` packaging shim and this notice) is licensed under the
**GNU General Public License, version 3** (`GPL-3.0-only`). The full licence text is in [`COPYING`](COPYING).

The reason is that the converter **imports and links the GPL-3.0 MoTeC reader
[gotzl/ldparser](https://github.com/gotzl/ldparser)**. The upstream licence was verified on 2026-09-14: the repository
`LICENSE` file is the unmodified GNU GPL v3 text (SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`,
identical to `COPYING`) and the module carries no "or later" statement. The tool installs ldparser at the pinned commit
`57935b7d7b15cce2532a593afba66728dc0927fe` (2026-02-22) through `ldparser_dist/`, whose build hook downloads `ldparser.py`
(SHA-256 `df453e0b74309bc425f92e659f7d9bedc99a74496bbe961b2c279817961f56d5`) and `LICENSE` and refuses to build on any digest
mismatch. **No ldparser code is stored in this repository.**

## Boundary with the AD-TFS `adtfs` package

The main package (`src/adtfs`, proprietary) and this tool are separate programs that only exchange files:

1. **External process only.** The tool runs from its own uv environment (`tools/ld_convert/.venv`, created with `uv sync`
   inside this folder), for example `uv run --project tools/ld_convert ld-convert --help`. It is never installed into the main
   environment.
2. **File exchange only.** Its outputs are data files: Parquet channel exports, JSON channel manifests, the dataset listing,
   provenance sidecars under `ADTFS_DATA_ROOT`, and the audit report `validation/reports/audit_acgym.json`.
3. **Never imported.** `adtfs` never imports `ld_convert` or `ldparser`, never vendors or copies their code and never links
   to them. In the main environment, `tests/unit/boundary/test_gpl_boundary.py` (repository root) fails if any Python file
   under `src/`, `tests/`, `spikes/`, `benchmarks/`, `validation/` or another `tools/` project imports either name,
   statically or dynamically, or if either module is importable or installed there. Inside this tool,
   `tests/test_boundary.py` repeats the check for `src/adtfs`. The main-environment script
   `tests/unit/boundary/acgym_exchange_check.py` reads the exchanged files without importing this tool.
4. **Output licensing.** The exported data derive from the AssettoCorsaGym dataset and carry its licence (CC BY 4.0), not the
   GPL. Attribution: "AssettoCorsaGym dataset (Hugging Face `dasgringuen/assettoCorsaGym`; arXiv 2407.16680), CC BY 4.0";
   changes: format conversion (MoTeC `.ld` to Parquet/JSON) and channel selection (`docs/license_register.md` §3.1;
   KB `groundtruth-12`, `groundtruth-13`).

This follows `CLAUDE.md` ("Forbidden actions": no vendoring or importing GPL code; GPL tools only as external processes),
ADR-0009 decision 4, and `docs/license_register.md` §1.3 rule 1 and open question Q4.

## Other third-party material handled by the tool

- **AssettoCorsaGym code** (`dasGringuen/assetto_corsa_gym`, MIT, but its `motec_ldparser.py` credits GPL-3.0 gotzl/ldparser):
  reference only. No code from it is copied or imported. The data index `data/paths.yml` (human/policy stint labels) is
  downloaded as data at a pinned commit, with a provenance sidecar, and read with `yaml.safe_load` only (orchestrator
  decision D1, 2026-09-16).
- **Pickle files:** third-party `.pkl` files are never downloaded, opened or deserialized. The downloader refuses them
  (lead-engineer override 4; `CLAUDE.md`).
