# ld_convert (GPL-3.0 external tool)

Isolated converter for the AssettoCorsaGym Dallara F317 MoTeC `.ld` stints. It runs only as a separate process from its own
uv environment and exchanges files with the proprietary `adtfs` package; see [`LICENSE-NOTICE.md`](LICENSE-NOTICE.md).

```powershell
cd tools\ld_convert
uv sync                                   # builds gotzl-ldparser from GitHub at the pinned commit (SHA-256 checked)
uv run ld-convert list                    # HF listing + session labels -> %ADTFS_DATA_ROOT%\raw\acgym\listing.json
uv run ld-convert download --session BRN/20240229_HC        # .ld/.ldx/laps_info.csv of human F317 sessions only, never .pkl
uv run ld-convert backfill-final-host     # adds the D1 sidecar field final_host to sidecars written before D1 (no network)
uv run ld-convert convert-sessions --session BRN/20240229_HC  # -> processed\acgym\dallara_f317\BRN\...\channels.json + Parquet
uv run ld-convert audit --report ..\..\validation\reports\audit_acgym.json
uv run pytest                             # add -m "not data" when no data are downloaded
```

Then, from the repository root in the main environment (nothing from this tool is imported there):

```powershell
uv run python tests\unit\boundary\acgym_exchange_check.py   # merges main_env_file_exchange_check into the report
uv run pytest tests\unit\boundary
```

**Downloads** (orchestrator decision D1). Requests must match the download allowlist of `docs/data_sources.md` by host and
path prefix. Every redirect hop is checked the same way; the redirect-only host `us.aws.cdn.hf.co` is followed only in a
chain that starts at `huggingface.co` and is never requested directly. Each file is verified against the SHA-256 (LFS oid)
or git blob id published in the repository tree. Its provenance sidecar has the fields of the frozen contract
`adtfs.contracts.ProvenanceRecord`, with the last redirect hop in `final_host` (null without a redirect) and the host
chain in `notes`. File scope: `.ld`, `.ldx` and `laps_info.csv` of Dallara F317 human sessions on BRN, RBR and MNZ; the
code repository's `data/paths.yml` is read with `yaml.safe_load` only.

**Outputs.** The processed Parquet is a pre-L0 exchange format (raw ACTI names and units, sample-and-hold rows, float
`time_s`); `configs/channel_maps/acgym_ld.yaml` maps it onto ISO 8855 SI channels. The audit report carries a
`source_manifest` (module digests, package versions, UTC time, git state).
