"""Convert one MoTeC ``.ld`` stint into a JSON channel manifest plus one Parquet table per sample rate.

Values are exported exactly as decoded (original units, float64). Each Parquet table has ``sample_index`` (int64) and
``time_s`` (float64, ``sample_index / rate``) followed by one column per channel. Every output gets a provenance
sidecar.

This is a pre-L0 exchange format, not an ``adtfs`` StreamFrame: rows are ACTI sample-and-hold rows at the log rate and
columns keep the raw ACTI names and units. The main package's L0 importer applies ``configs/channel_maps/acgym_ld.yaml``
(SI units, ISO 8855 signs), keeps update rows only and writes ``t_ns`` and the ``__measured`` masks.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from defusedxml import ElementTree

from ld_convert import __version__
from ld_convert.ld_reader import ChannelMeta, LdFile, LdReadError, ldparser_fingerprint
from ld_convert.provenance import read_sidecar, sha256_file, sidecar_path, utc_timestamp, write_sidecar

MANIFEST_SCHEMA = "adtfs-acgym-ld-manifest/1"
MANIFEST_NAME = "channels.json"
PARQUET_METADATA_KEY = b"adtfs.ld_convert"
_MAX_SIDE_FILE_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class ConversionResult:
    manifest_path: Path
    parquet_paths: tuple[Path, ...]
    manifest: dict[str, Any]


def unique_column_names(channels: list[ChannelMeta]) -> dict[int, str]:
    """Channel index to Parquet column name; repeated names get a ``#<index>`` suffix."""
    counts: dict[str, int] = defaultdict(int)
    for chan in channels:
        counts[chan.name] += 1
    reserved = {"sample_index", "time_s"}
    names: dict[int, str] = {}
    for chan in channels:
        base = chan.name or f"channel_{chan.index}"
        duplicate = counts[chan.name] > 1 or base in reserved
        names[chan.index] = f"{base}#{chan.index}" if duplicate else base
    return names


def parse_ldx(path: Path) -> dict[str, Any]:
    """Markers (seconds) and detail strings from a MoTeC ``.ldx`` sidecar, parsed with defusedxml."""
    if path.stat().st_size > _MAX_SIDE_FILE_BYTES:
        msg = f"{path} is unexpectedly large for an .ldx file"
        raise ValueError(msg)
    root = ElementTree.parse(path).getroot()
    if root is None:
        msg = f"{path} has no XML root element"
        raise ValueError(msg)
    markers = []
    for group in root.iter("MarkerGroup"):
        for marker in group.iter("Marker"):
            time_us = marker.get("Time")
            markers.append(
                {
                    "group": group.get("Name"),
                    "name": marker.get("Name"),
                    "class": marker.get("ClassName"),
                    "flags": marker.get("Flags"),
                    "time_s": float(time_us) / 1e6 if time_us is not None else None,
                }
            )
    details = {item.get("Id"): item.get("Value") for item in root.iter("String") if item.get("Id") is not None}
    return {"file_name": path.name, "sha256": sha256_file(path), "markers": markers, "details": details}


def parse_laps_info(path: Path) -> dict[str, Any]:
    """Rows of a session ``laps_info.csv`` (kept as strings)."""
    if path.stat().st_size > _MAX_SIDE_FILE_BYTES:
        msg = f"{path} is unexpectedly large for laps_info.csv"
        raise ValueError(msg)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    return {
        "file_name": path.name,
        "sha256": sha256_file(path),
        "scope": "session (one file per recording folder; rows do not map one-to-one to stints)",
        "rows": rows,
    }


def _source_record(ld_path: Path, source_url: str | None, licence: str | None) -> dict[str, Any]:
    sidecar = read_sidecar(ld_path) if sidecar_path(ld_path).exists() else None
    sha = sha256_file(ld_path)
    if sidecar is not None and sidecar.sha256 != sha:
        msg = f"{ld_path} does not match the SHA-256 in its provenance sidecar"
        raise ValueError(msg)
    return {
        "file_name": ld_path.name,
        "local_path": str(ld_path),
        "source_url": source_url or (sidecar.source_url if sidecar else None),
        "licence": licence or (sidecar.licence if sidecar else None),
        "sha256": sha,
        "size_bytes": ld_path.stat().st_size,
        "provenance_sidecar": sidecar is not None,
    }


def convert_ld(
    ld_path: Path,
    out_dir: Path,
    *,
    source_url: str | None = None,
    licence: str | None = None,
    attribution: str = "",
    stint_label: str | None = None,
    ldx_path: Path | None = None,
    laps_info_path: Path | None = None,
) -> ConversionResult:
    """Write ``channels.json`` and ``rate_<Hz>hz.parquet`` tables for ``ld_path`` into ``out_dir``."""
    source = _source_record(ld_path, source_url, licence)
    ld = LdFile(ld_path)
    channels = ld.channels
    columns = unique_column_names(channels)
    groups: dict[tuple[int, int], list[ChannelMeta]] = defaultdict(list)
    errors: dict[int, str] = {}
    values: dict[int, np.ndarray] = {}
    for chan in channels:
        try:
            values[chan.index] = ld.values(chan.index)
        except (LdReadError, ValueError) as exc:
            errors[chan.index] = str(exc)
            continue
        groups[(chan.frequency_hz, chan.sample_count)].append(chan)

    out_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = ldparser_fingerprint()
    rates_with_several_lengths = {rate for rate, _ in groups if sum(1 for r, _ in groups if r == rate) > 1}
    parquet_records: list[dict[str, Any]] = []
    parquet_paths: list[Path] = []
    channel_file: dict[int, str] = {}
    for (rate, count), members in sorted(groups.items()):
        suffix = f"_n{count}" if rate in rates_with_several_lengths else ""
        file_name = f"rate_{rate}hz{suffix}.parquet"
        index = np.arange(count, dtype=np.int64)
        arrays = [pa.array(index), pa.array(index / rate if rate > 0 else np.full(count, np.nan))]
        names = ["sample_index", "time_s"]
        for chan in members:
            arrays.append(pa.array(values[chan.index]))
            names.append(columns[chan.index])
            channel_file[chan.index] = file_name
        table_meta = {
            "source_sha256": source["sha256"],
            "source_file": ld_path.name,
            "frequency_hz": rate,
            "rows": count,
            "channels": [
                {"column": columns[c.index], "name": c.name, "short_name": c.short_name, "unit": c.unit}
                for c in members
            ],
            "converter": f"adtfs-ld-convert {__version__}",
            "ldparser_commit": fingerprint["commit"],
        }
        table = pa.Table.from_arrays(arrays, names=names).replace_schema_metadata(
            {PARQUET_METADATA_KEY: json.dumps(table_meta).encode("utf-8")}
        )
        parquet_path = out_dir / file_name
        pq.write_table(table, parquet_path, compression="zstd")
        record = write_sidecar(
            parquet_path,
            source_url=str(source["source_url"] or ld_path.name),
            licence=str(source["licence"] or "unknown"),
            notes=(
                f"Derived from {ld_path.name} (SHA-256 {source['sha256']}): MoTeC .ld decoded with gotzl/ldparser@"
                f"{fingerprint['commit']} by adtfs-ld-convert {__version__}; {len(members)} channels at {rate} Hz, "
                f"original units. {attribution}".strip()
            ),
        )
        parquet_paths.append(parquet_path)
        parquet_records.append(
            {
                "file": file_name,
                "frequency_hz": rate,
                "rows": count,
                "channels": len(members),
                "sha256": record.sha256,
                "size_bytes": record.size_bytes,
            }
        )

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": utc_timestamp(),
        "converter": {"name": "adtfs-ld-convert", "version": __version__, "ldparser": fingerprint},
        "stint_label": stint_label,
        "source": {**source, "attribution": attribution},
        "header": asdict(ld.header),
        "rates_hz": sorted({c.frequency_hz for c in channels}),
        "channels": [
            {
                **asdict(chan),
                "duration_s": chan.duration_s,
                "column": columns[chan.index],
                "parquet": channel_file.get(chan.index),
                "exported": chan.index in channel_file,
                "error": errors.get(chan.index),
            }
            for chan in channels
        ],
        "parquet": parquet_records,
        "ldx": parse_ldx(ldx_path) if ldx_path is not None and ldx_path.exists() else None,
        "laps_info": parse_laps_info(laps_info_path)
        if laps_info_path is not None and laps_info_path.exists()
        else None,
    }
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_sidecar(
        manifest_path,
        source_url=str(source["source_url"] or ld_path.name),
        licence=str(source["licence"] or "unknown"),
        notes=f"Channel manifest of {ld_path.name} (SHA-256 {source['sha256']}) by adtfs-ld-convert {__version__}.",
    )
    return ConversionResult(manifest_path=manifest_path, parquet_paths=tuple(parquet_paths), manifest=manifest)
