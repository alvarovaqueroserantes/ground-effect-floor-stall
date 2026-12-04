# ADR-0009: Isolated environments, file-exchange boundaries and excluded tools

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator; data steward (licences, provenance)
- **Related:** ADR-0007, ADR-0008, ADR-0010; gates G0, G1; `docs/data_sources.md`; lead-engineer override 4

## Context

- **Python and GPU stack.** The scientific stack runs on Python 3.13; the `python` on PATH is 3.11
  (`docs/planning/design_panel.md` physics-first "Environment facts"; `CLAUDE.md`). The machine has an RTX 5070 Laptop
  GPU (sm_120, 8 GB) with torch 2.8.0+cu129; `torch.compile` on Windows needs triton-windows pinned to the torch minor
  (3.4 for 2.8) (`realtime-10`, `realtime-11`).
- **FastF1 conflicts with the main stack:** FastF1 3.8.3 pins pandas < 3 (`telemetry-02`, `realtime-03`), and merged
  FastF1 telemetry contains interpolated samples that must not feed physics (`telemetry-11`).
- **CFD tools:** XLB is Apache-2.0 but its README lists Linux platforms only (`cfd-05`, `oss-24`); the feasibility judge
  found 0.3.1 is the latest release ("0.3.2" does not exist). Warp 1.17 ships Windows wheels built with CUDA 12.9
  (`cfd-07`, `oss-23`, unchecked). OpenFOAM ESI images run in Docker/WSL2 and support overset motion (`cfd-15`); OpenFOAM is
  GPL-3.0 (`docs/data_sources.md`). JAX GPU wheels are Linux-only (`oss-15`).
- **Licences:** FluidX3D forbids commercial or fee-based use (`cfd-03`). Taichi's last release predates Blackwell and
  has open illegal-address reports on RTX 50 GPUs (`cfd-08`). OpenF1 is CC BY-NC-SA 4.0 (`telemetry-16`, `oss-03`),
  RACECAR is CC BY-NC 4.0 (`groundtruth-14`), FastF1 data rights are unclear (`telemetry-17`). fluidfoam and OpenLAP are
  GPL (`oss-25`, `oss-21`, unchecked). The AC-gym `.ld` reader credits GPL-3.0 gotzl/ldparser (`docs/data_sources.md`;
  "Critic" must_fix 6 in `design_panel.md`).
- **Untrusted files:** AC-gym stints ship `.pkl` files next to MoTeC `.ld` files; unpickling executes code from the file
  (feasibility judge). The design panel proposed a network-less, read-only Docker sandbox for `.pkl` conversion.

## Decision

1. **Main environment:** uv project on Python 3.13 (`uv sync --all-groups`, `uv run ...`), torch 2.8.0 from the cu129
   index, triton-windows 3.4.x for `torch.compile`; never the PATH `python` (`pyproject.toml`, `CLAUDE.md`).
2. **FastF1 is isolated** in `tools/ingest_fastf1/` (its own uv project, pandas < 3). The main package never imports
   FastF1; it reads the Parquet files (int64 UTC ns, measured mask) that the ingest tool writes. Merged or interpolated
   FastF1 samples never reach physics.
3. **CFD:** XLB 0.3.1 in WSL2 when its smoke test passes, with a native Warp D2Q9 fallback. OpenFOAM ESI runs in Docker
   and exchanges files only (no linking, no vendoring).
4. **GPL tools run only as external processes** (e.g. the `.ld` → Parquet converter in its own tool environment). No GPL
   code is vendored or imported (ldparser, fluidfoam, OpenLAP).
5. **Third-party `.pkl` files are never deserialized, not even inside a sandbox** (override 4). If the AC-gym `.ld` files
   lack the required channels, a synthetic-fallback ADR is written instead. The pre-commit hook also refuses committing
   `.pkl`, `.ld`, `.ibt`, Parquet and media artifacts.
6. **Excluded:** FluidX3D and Taichi, for any purpose.
7. **Data:** all downloads come from the allowlist in `docs/data_sources.md`, live under `ADTFS_DATA_ROOT` (outside git)
   with a provenance sidecar (URL, licence, UTC time, SHA-256). FastF1 (F1 timing data), OpenF1 and RACECAR data, and
   outputs derived from them, are research-only (approved plan §3; `telemetry-17`; `docs/architecture.md` "Risks").
8. **Separate comparator venv:** onnxruntime-gpu ≤ 1.26 (CUDA 12 build) lives in its own environment for the G10
   comparator only, to avoid mixing CUDA 12 and 13 runtimes (`realtime-16` verifier note; ADR-0010).

## Consequences

- G0 checks the 3.13 venv, CUDA sm_120, numba, native Warp and FastF1 import inside the ingest venv; G1 runs the
  XLB-WSL2 and OpenFOAM smoke tests and the AC-gym `.ld` channel audit.
- File-exchange boundaries (Parquet, CFD fields) add conversion steps and provenance records but keep licences clean.
- Without `.pkl` loading, AC-gym vertical truth depends entirely on the `.ld` channel audit; if it fails, T1 validation
  becomes synthetic only.
- **Superseded text:** these passages still describe sandboxed `.pkl` handling:
  - `docs/architecture.md`: §5 item 9, the `tools/pkl_sandbox/` entry of its repository layout, "Risks", "Open
    decisions raised by the panel", and the revision notes ("Must-fix items" item 6 and "Missing items added");
  - `docs/data_sources.md` "Rules";
  - `docs/validation_gates.md` G1 (".pkl static scan and sandboxed load report, or fallback ADR");
  - `docs/roadmap.md`: the M1 row ("sandboxed .pkl"), the data steward role ("pickle sandbox") and "Safety rails"
    ("Pickle files are handled only inside the sandbox").

  Override 4 and this ADR take precedence on that point. The architecture body is a verbatim design-panel record and
  stays as history. `docs/data_sources.md` "Rules" should be amended so it no longer describes a loading path, and the
  three roadmap passages should be reconciled with override 4 before the M1 lane briefs are written (`docs/roadmap.md`
  "Per-milestone loop" step 1). Gate specs are frozen and SHA-256 hashed at milestone start (`docs/validation_gates.md`
  header), so G1 must be reworded before it is frozen at M1: it should ask for the `.ld` channel audit or the
  synthetic-fallback ADR, not a `.pkl` load report.

## Alternatives considered

- **Single environment with FastF1.** Rejected: pandas < 3 conflict.
- **JAX/diffrax core stack.** Rejected: GPU wheels are Linux-only on this machine (`oss-15`).
- **FluidX3D for speed.** Rejected: licence forbids the intended use.
- **Taichi GPU kernels.** Rejected: unsupported on this Blackwell GPU per open issues.
- **Sandboxed `.pkl` conversion (design panel).** Rejected by override 4: deserialization executes untrusted code.
- **Vendoring the GPL `.ld` parser.** Rejected: GPL obligations; external process instead.

## Evidence / KB ids

- KB: `telemetry-02`, `telemetry-11`, `telemetry-16`, `telemetry-17`, `realtime-03`, `realtime-10`, `realtime-11`,
  `realtime-16`, `cfd-03`, `cfd-05`, `cfd-07`, `cfd-08`, `cfd-15`, `oss-03`, `oss-15`, `oss-21` (unchecked),
  `oss-23` (unchecked), `oss-24`, `oss-25`, `groundtruth-12` (unchecked), `groundtruth-13` (unchecked), `groundtruth-14`.
- `docs/architecture.md` "Lead-engineer overrides" item 4, §5 item 9, "Risks"; `docs/data_sources.md`;
  `docs/validation_gates.md` header, G0, G1; `docs/roadmap.md` M1 row, "Roles and approximate counts" (data steward),
  "Per-milestone loop", "Safety rails"; `CLAUDE.md` "Environment" and "Forbidden actions"; `pyproject.toml`;
  `.githooks/pre-commit`; `docs/planning/design_panel.md` feasibility judge "(1) ENVIRONMENT" and "(4) TOOLCHAIN".
- Approved plan §3 (research-only data; no `.pkl` deserialization); `docs/license_register.md` §1.3 rules 3–4 and §1.5;
  `docs/mandate_trace.yaml` PLAN-DEF-04 and PLAN-DEF-06.

## Revisit trigger

- The XLB-WSL2 or OpenFOAM smoke test fails at M1 (fallback path recorded), or XLB gains native Windows support.
- The AC-gym `.ld` audit shows missing channels (synthetic-fallback ADR).
- FastF1 supports pandas 3, or a torch upgrade moves the stack to cu130 (triton-windows and ORT pins must move together).
- The user approves commercial use, which requires legal review of OpenF1, RACECAR and FastF1 data rights.
