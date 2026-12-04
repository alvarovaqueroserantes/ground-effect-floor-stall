# ADR-0016: Data-steward decisions at M1: redirect-only CDN host, promoter results PDFs, first-party caches, register completeness

- **Status:** Accepted (M1)
- **Date:** 2026-09-16
- **Owner:** Orchestrator; data steward
- **Related:** ADR-0007, ADR-0009, ADR-0012, ADR-0013, ADR-0014, ADR-0017; gate G1 (AC-gym audit, results archives,
  licence register); orchestrator decisions D1, D4, D5 and D9; `docs/data_sources.md`; `docs/license_register.md`;
  `configs/provenance/circularity.yaml`; review findings 0, 28, 33, 35 and 48

## Context

- Hugging Face served the AC-gym LFS files through redirects from huggingface.co to us.aws.cdn.hf.co, a host that was not
  on the allowlist. 114 `.ld` files arrived that way before the host was reviewed (review finding 0).
- Five F3 classification PDFs carry a Formula Motorsport Limited reservation on reproduction and storage in a retrieval
  system (register Q13).
- FastF1 caches parsed data as `.ff1pkl` pickles (KB `telemetry-15`), which lead-engineer override 4 forbids loading. The
  ingest tool keeps its own HTTP cache instead (register Q2).
- G1 requires the licence register "complete", but the register had 23 open questions and no inventory of the licences
  installed in each environment (Q16, Q17, Q22, Q23).
- `docs/architecture.md` and ADR-0007 planned an evidence registry separate from the circularity registry.
- On 2026-09-14 the CFD lane opened one gist.github.com page, a host outside the allowlist.

## Decision

1. **AC-gym host and scope (D1).** us.aws.cdn.hf.co is a redirect-only host: it is never requested directly and is followed
   only on redirect chains that start at huggingface.co. The 114 `.ld` files are accepted. Sidecars record the last hop in
   `final_host` and the host chain in `notes`. File scope: Dallara F317 BRN/RBR/MNZ human stints, `.ld`, `.ldx` and
   `laps_info.csv` (CC BY 4.0 metadata). `data/paths.yml` of the code repository is read with `yaml.safe_load` only.
   `.pkl` files are never downloaded.
2. **Promoter results PDFs (D4).** The five reserved F3 classification PDFs and their sidecars are deleted from
   ADTFS_DATA_ROOT; per-value citations with URL and SHA-256 stay in the report. F2 results PDFs stay, with sidecars
   relabelled `LicenseRef-promoter-copyright`. Scripted results retrieval ends. Test fixtures copied from a results PDF are
   replaced by synthetic rows that exercise the same parser branches.
3. **First-party caches (D5, Q2).** Caches written on this machine by the ingest tool with its own JSON serializer are
   first-party data. `.ff1pkl` files are never written or loaded.
4. **Register questions (D5).** Q5 is widened per decision 1. Q11 records us.aws.cdn.hf.co, the one-off gist.github.com
   access as a deviation (only KB `cfd-11` values are used) and that RACECAR was not downloaded. Q13 follows decision 2.
   Q16/Q17: an inventory from installed metadata of every environment (main `.venv`, ingest, ld_convert, `uv --with`
   caches or the lock that replaces them, WSL XLB venv), plus the Docker Desktop and WSL terms as documented for personal
   research use on this workstation. Q22: class E for GPL-with-exception and dual-licence components inside unmodified
   wheels. Q23: packages used by any gate-counted script are pinned by a lock file (`spikes/audits` is its own uv project;
   `jsonschema` is in the main dev group).
5. **"Licence register complete" (G1)** means every question is closed with evidence or carried forward with a named
   milestone, owner and reason, and the register §2.6 inventory exists. Stricter checks computed by
   `tools/licence_inventory` are reported next to it.
6. **Evidence registry (D9).** `configs/provenance/circularity.yaml` is the evidence registry; no separate file exists. A
   test proves that no 2D CFD item feeds a loop-width parameter, and the contract loader rejects 2D items with wildcard or
   loop-width consumers (ADR-0007, ADR-0017). AC-gym ride-height items follow ADR-0013 Amendment 1.

## Consequences

- The allowlist gains a redirect-only class, so every downloader checks each hop and writes `final_host`.
- Removed F3 PDFs stay citable by value, URL and SHA-256 but cannot be re-parsed. QSS calibration at M2 uses cited values.
- The five PDFs were moved to the Windows Recycle Bin, not hard-deleted, because agents do not permanently delete data.
  Decision 2 is complete only when the owner removes them from the Recycle Bin.
- The G1 licence item cannot yet be scored from `audit_licences.json`: its snapshot predates the AC-gym `final_host`
  backfill and shows Q11 as action pending. The inventory is re-run after the acgym, ingest and cfd lanes finish, and
  again whenever `docs/validation_gates.md` or another hashed input changes.
- Criterion 3 (sidecar licence values equal to the register) is reported but is not part of the G1 item. Its mismatches
  belong to the FastF1 and CFD lanes.

## Alternatives considered

- Delete and re-download the 114 `.ld` files, or remove the CDN host: rejected (D1). The CDN is Hugging Face's own LFS
  storage reached from an allowlisted origin, so a re-download would take the same route.
- Keep the reserved F3 PDFs as research-only copies: rejected; the reservation covers storage in a retrieval system.
- Read FastF1's `.ff1pkl` cache inside a sandbox: rejected by override 4.
- "Complete" meaning every question closed: rejected; several questions matter only at their first use, which a
  carry-forward entry names.
- A separate evidence registry file: rejected; two registries could disagree.

## Evidence / KB ids

- `validation/reports/audit_acgym.json` (generated 2026-09-16T17:19:45Z), `downloads`: 259 of 259 planned files present,
  1,089,636,590 bytes, `all_present_verified` true; 259 sidecars with `final_host`, 259 consistent with the recorded chain;
  `redirect_only_host_violations` 0; `request_urls_outside_docs_allowlist` empty; `pickle_files_on_disk` empty.
- `validation/reports/audit_regs_results_dem.json` (generated 2026-09-16T16:38:01Z), `sections.results.summary`: 5 samples
  with a storage-restriction notice, 5 reserved files removed, 0 still in ADTFS_DATA_ROOT, 0 results network requests in
  this run; final classifications located for 16 of 16 venue-seasons.
- `validation/reports/audit_fastf1.json`, `storage`: `http_cache_pickle_files` 0; the JSON HTTP cache has a verified
  sidecar.
- `validation/reports/audit_licences.json` (generated 2026-09-16T16:56:59Z, before the `final_host` backfill): 23
  questions, 11 closed, 11 carried (Q3 M12, Q7 M2, Q8 M11, Q9 M2, Q10 M2, Q12 M11, Q14 M10, Q15 M11, Q18 M12, Q19 M2,
  Q20 M9), 1 action pending (Q11, check `acgym_redirected_downloads_record_final_host` on 114 files);
  `every_question_has_closure_or_carry_entry` true; `inventory_exists` true; stricter `g1_licence_register_complete` false;
  114 inventory flags, each with a decision; 1,063 data files with sidecars, 0 host violations, 0 pickle-like files;
  523 criterion-3 mismatches.
- `validation/reports/spike_cfd_toolchain.json`, `deviations`: `cfd-gist-2026-09-14`.
- `validation/reports/audit_packs.json`, `circularity`: 36 items (prior 22, validation 5, plausibility 4, labelled
  circular 4, scenario only 1), 5 scope restrictions.
- KB `telemetry-15` (FastF1 caches parsed data as `.ff1pkl` pickles), `groundtruth-13` (AC-gym dataset licence,
  unchecked), `cfd-11` (Ghia table values, unchecked).

## Revisit trigger

- Hugging Face changes its CDN hosts or redirect paths; the promoter changes its terms.
- A new environment, tool or gate-counted script appears (inventory and lock rules apply).
- The re-run inventory shows an unresolved flag or a question without closure or carry-forward entry.
