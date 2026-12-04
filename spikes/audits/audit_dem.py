"""Audit 3 (M1, lane regs): Copernicus DEM GLO-30 / GLO-90 tile availability for every venue the gates use.

Run from the repository root::

    uv run --project spikes/audits python spikes/audits/audit_dem.py

Venues (:data:`CIRCUITS`): the four FastF1 G1 circuits, which are also the AC-gym BRN/RBR/MNZ tracks (Barcelona, Red
Bull Ring, Spa, Monza), the G2 elevation venues (Spa, COTA), the plausibility venues (COTA 2023, Baku 2022) and the M9
study fan-out behind G9 (BRN, RBR, MNZ, SPA, COTA-2023, BAK-2022).

What it does

1. Reference coordinates and extents from public sources on allowlisted hosts, stored under
   ``ADTFS_DATA_ROOT/raw/dem/reference`` (files already retrieved by the first-pass audit under ``raw/tracks`` are
   copied with their original source URL, retrieval time and SHA-256 instead of being downloaded again):
   * Jolpica-F1 circuit record (api.jolpi.ca): one reference point per venue.
   * OpenStreetMap ``highway=raceway`` ways around that point (overpass-api.de, ODbL): bounding box of the motor raceway
     complex and of the longest closed loop. The public Overpass instance is often busy; failures are retried politely
     and then recorded. Street circuits may have no raceway ways at all.
   * TUMFTM racetrack-database centerline (raw.githubusercontent.com, LGPL-3.0) where the database has the track: local
     metric x/y only (no geo reference), used for the circuit span, an orientation-free conservative box around the
     reference point and the centerline length.
2. Stores the bucket documentation (``readme.html``) and both tile lists (``tileList.txt``) with provenance.
3. Derives the 1x1 degree tiles touched by (a) the OSM extent, (b) the OSM extent plus a 1 km margin and (c) the
   conservative box, and checks the union: HTTP HEAD (status, size, last modified), S3 prefix listing, tile-list
   membership and a header-only range read (first 64 KiB, never the full tile) decoding the GeoTIFF extent, raster
   size and pixel spacing.
4. Chooses the dataset per venue: GLO-30 when every checked tile is public, otherwise the GLO-90 fallback when every
   checked GLO-90 tile is available (``docs/data_sources.md``), otherwise none.
5. Writes ``sections.dem`` of ``validation/reports/audit_regs_results_dem.json``.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote
from xml.etree import ElementTree

from audit_common import (
    TERMS_COPERNICUS_DEM,
    TERMS_JOLPICA,
    TERMS_OSM,
    TERMS_TUMFTM,
    DownloadRecord,
    JsonDict,
    PoliteClient,
    SourceTerms,
    build_source_manifest,
    copy_with_provenance,
    data_root,
    download_with_provenance,
    rel_to_data_root,
    update_report,
    utc_now_iso,
    verify_sidecar,
)

BUCKETS: dict[str, JsonDict] = {
    "GLO-30": {"base": "https://copernicus-dem-30m.s3.amazonaws.com", "resolution_code": "10"},
    "GLO-90": {"base": "https://copernicus-dem-90m.s3.amazonaws.com", "resolution_code": "30"},
}
HEADER_BYTES = 65536
MARGIN_M = 1000.0
# Venues without a TUMFTM centerline: conservative half-size of the box around the reference point. A closed circuit of
# length L has a diameter of at most L/2, so any point inside its convex hull lies within L/2 of every point of the
# circuit; 5000 m covers laps up to 10 km, above the longest lap in the results audit (Spa, derived 7004 m).
NO_CENTERLINE_HALF_SIZE_M = 5000.0
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_ATTEMPTS = 4
OVERPASS_BACKOFF_S = 60.0
EXCLUDED_SPORTS = {"motocross", "karting", "cycling", "bmx", "horse_racing", "running", "athletics"}


@dataclass(frozen=True)
class Circuit:
    key: str
    code: str
    name: str
    jolpica_id: str
    tumftm_csv: str | None
    uses: tuple[str, ...]


_FASTF1_G1 = "G1 FastF1 audit circuit (tools/ingest_fastf1 g1-plan; validation/reports/audit_fastf1.json)"
_M9 = "M9 study fan-out behind G9 (docs/planning/design_panel.md, M9 row: BRN, RBR, MNZ, SPA, COTA-2023, BAK-2022)"
_ACGYM = "AC-gym Dallara F317 human stints (docs/data_sources.md; ADR-0013)"

CIRCUITS: tuple[Circuit, ...] = (
    Circuit(
        "barcelona", "BRN", "Circuit de Barcelona-Catalunya", "catalunya", "Catalunya.csv", (_FASTF1_G1, _ACGYM, _M9)
    ),
    Circuit("red_bull_ring", "RBR", "Red Bull Ring", "red_bull_ring", "Spielberg.csv", (_FASTF1_G1, _ACGYM, _M9)),
    Circuit(
        "spa",
        "SPA",
        "Circuit de Spa-Francorchamps",
        "spa",
        "Spa.csv",
        (_FASTF1_G1, "G2 elevation total 102.2 m (docs/validation_gates.md; KB track-13)", _M9),
    ),
    Circuit("monza", "MNZ", "Autodromo Nazionale di Monza", "monza", "Monza.csv", (_FASTF1_G1, _ACGYM, _M9)),
    Circuit(
        "cota",
        "COTA",
        "Circuit of the Americas",
        "americas",
        "Austin.csv",
        (
            "G2 elevation total 41 m (docs/validation_gates.md; KB track-13)",
            "plausibility check COTA 2023 plank energy (docs/validation_gates.md; KB track-21)",
            _M9,
        ),
    ),
    Circuit(
        "baku",
        "BAK",
        "Baku City Circuit",
        "baku",
        None,  # not in the TUMFTM racetrack-database (KB track-01)
        ("plausibility check Baku 2022 oscillation (docs/validation_gates.md; KB track-23)", _M9),
    ),
)

BBox = tuple[float, float, float, float]  # (south, west, north, east) in degrees


# --------------------------------------------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------------------------------------------------


def tile_id(lat_floor: int, lon_floor: int) -> str:
    """Copernicus 1x1 degree tile id from the south-west integer corner, e.g. (41, 2) -> 'N41_00_E002_00'."""
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00"


def tile_object_key(dataset: str, lat_floor: int, lon_floor: int) -> str:
    """S3 object key of the DEM COG for a tile (naming documented in the bucket readme)."""
    code = BUCKETS[dataset]["resolution_code"]
    stem = f"Copernicus_DSM_COG_{code}_{tile_id(lat_floor, lon_floor)}_DEM"
    return f"{stem}/{stem}.tif"


def metres_per_degree(lat_deg: float) -> tuple[float, float]:
    """WGS84 metres per degree of latitude and longitude at ``lat_deg`` (standard series expansion)."""
    phi = math.radians(lat_deg)
    m_lat = 111132.954 - 559.822 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi) + 0.118 * math.cos(5 * phi)
    return m_lat, m_lon


def expand_bbox(bbox: BBox, margin_m: float) -> BBox:
    """Expand (south, west, north, east) in degrees by ``margin_m`` metres on every side."""
    south, west, north, east = bbox
    m_lat, m_lon = metres_per_degree(0.5 * (south + north))
    dlat, dlon = margin_m / m_lat, margin_m / m_lon
    return south - dlat, west - dlon, north + dlat, east + dlon


def tiles_for_bbox(bbox: BBox) -> list[tuple[int, int]]:
    """All (lat_floor, lon_floor) tiles intersecting a (south, west, north, east) box."""
    south, west, north, east = bbox
    return [
        (lat, lon)
        for lat in range(math.floor(south), math.floor(north) + 1)
        for lon in range(math.floor(west), math.floor(east) + 1)
    ]


def distance_to_tile_edges_m(lat: float, lon: float) -> JsonDict:
    """Distance from a point to the four edges of its 1x1 degree tile."""
    m_lat, m_lon = metres_per_degree(lat)
    lat0, lon0 = math.floor(lat), math.floor(lon)
    return {
        "south_m": round((lat - lat0) * m_lat, 1),
        "north_m": round((lat0 + 1 - lat) * m_lat, 1),
        "west_m": round((lon - lon0) * m_lon, 1),
        "east_m": round((lon0 + 1 - lon) * m_lon, 1),
    }


def bbox_edges_distance_m(bbox: BBox) -> JsonDict:
    """Smallest distance from a box to the edges of the tile holding its south-west corner (negative = crosses)."""
    south, west, north, east = bbox
    m_lat, m_lon = metres_per_degree(0.5 * (south + north))
    lat0, lon0 = math.floor(south), math.floor(west)
    return {
        "south_m": round((south - lat0) * m_lat, 1),
        "north_m": round((lat0 + 1 - north) * m_lat, 1),
        "west_m": round((west - lon0) * m_lon, 1),
        "east_m": round((lon0 + 1 - east) * m_lon, 1),
    }


def polyline_length_m(points: list[tuple[float, float]], closed: bool) -> float:
    """Length of an x/y polyline in metres (closing segment added when ``closed``)."""
    pts = [*points, points[0]] if closed and points else points
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(pts))


def geodesic_way_length_m(geometry: list[JsonDict]) -> float:
    """Approximate length of an OSM way (equirectangular per segment, adequate below a few km)."""
    total = 0.0
    for a, b in itertools.pairwise(geometry):
        m_lat, m_lon = metres_per_degree(0.5 * (a["lat"] + b["lat"]))
        total += math.hypot((b["lat"] - a["lat"]) * m_lat, (b["lon"] - a["lon"]) * m_lon)
    return total


def parse_tumftm_csv(text: str) -> JsonDict:
    """Span, diagonal and centerline length of a TUMFTM track CSV (columns x_m, y_m, w_tr_right_m, w_tr_left_m)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header = lines[0] if lines and lines[0].startswith("#") else ""
    rows = [ln.split(",") for ln in lines if not ln.startswith("#")]
    pts = [(float(r[0]), float(r[1])) for r in rows if len(r) >= 2]
    if not pts:
        return {"ok": False}
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x_span, y_span = max(xs) - min(xs), max(ys) - min(ys)
    return {
        "ok": True,
        "header_line": header,
        "has_lat_lon_columns": bool(re.search(r"lat|lon", header, re.IGNORECASE)),
        "points": len(pts),
        "x_span_m": round(x_span, 1),
        "y_span_m": round(y_span, 1),
        "diagonal_m": round(math.hypot(x_span, y_span), 1),
        "centerline_length_closed_m": round(polyline_length_m(pts, closed=True), 1),
    }


def select_osm_ways(elements: list[JsonDict]) -> JsonDict:
    """Motor raceway complex box (sport=motor or untagged, excluding motocross/karting) and the longest closed loop."""
    motor = [e for e in elements if str(e.get("tags", {}).get("sport", "")).lower() not in EXCLUDED_SPORTS]
    lats = [p["lat"] for e in motor for p in e.get("geometry", [])]
    lons = [p["lon"] for e in motor for p in e.get("geometry", [])]
    result: JsonDict = {"ways_total": len(elements), "motor_ways": len(motor)}
    if not lats:
        result["ok"] = False
        return result
    result["ok"] = True
    result["complex_bbox_deg"] = {"south": min(lats), "west": min(lons), "north": max(lats), "east": max(lons)}
    loops = []
    for e in motor:
        geometry = e.get("geometry", [])
        if len(geometry) > 3 and geometry[0] == geometry[-1]:
            loops.append((geodesic_way_length_m(geometry), e))
    if loops:
        length, way = max(loops, key=lambda item: item[0])
        g = way["geometry"]
        result["longest_closed_loop"] = {
            "osm_way_id": way.get("id"),
            "name": way.get("tags", {}).get("name"),
            "length_m": round(length, 1),
            "bbox_deg": {
                "south": min(p["lat"] for p in g),
                "west": min(p["lon"] for p in g),
                "north": max(p["lat"] for p in g),
                "east": max(p["lon"] for p in g),
            },
        }
    return result


_TIFF_TYPES: dict[int, tuple[str, int]] = {
    1: ("B", 1),
    2: ("s", 1),
    3: ("H", 2),
    4: ("I", 4),
    5: ("II", 8),
    6: ("b", 1),
    7: ("B", 1),
    8: ("h", 2),
    9: ("i", 4),
    10: ("ii", 8),
    11: ("f", 4),
    12: ("d", 8),
    16: ("Q", 8),
    17: ("q", 8),
}
_TAGS = {
    256: "ImageWidth",
    257: "ImageLength",
    258: "BitsPerSample",
    259: "Compression",
    277: "SamplesPerPixel",
    317: "Predictor",
    322: "TileWidth",
    323: "TileLength",
    339: "SampleFormat",
    33550: "ModelPixelScale",
    33922: "ModelTiepoint",
    34735: "GeoKeyDirectory",
    42113: "GDAL_NODATA",
}


def parse_geotiff_header(data: bytes) -> JsonDict:
    """Decode the first IFD of a (Big)TIFF from its leading bytes: raster size, tiling and GeoTIFF georeferencing."""
    if len(data) < 16 or data[:2] not in (b"II", b"MM"):
        return {"ok": False, "reason": "not a TIFF"}
    endian = "<" if data[:2] == b"II" else ">"
    version = struct.unpack(endian + "H", data[2:4])[0]
    if version == 42:
        ifd_offset = struct.unpack(endian + "I", data[4:8])[0]
        count_fmt, entry_size, value_size, count_size = "H", 12, 4, 2
    elif version == 43:
        ifd_offset = struct.unpack(endian + "Q", data[8:16])[0]
        count_fmt, entry_size, value_size, count_size = "Q", 20, 8, 8
    else:
        return {"ok": False, "reason": f"unknown TIFF version {version}"}
    if ifd_offset + count_size > len(data):
        return {"ok": False, "reason": "first IFD beyond fetched bytes"}
    n_entries = struct.unpack(endian + count_fmt, data[ifd_offset : ifd_offset + count_size])[0]
    tags: dict[str, Any] = {}
    for index in range(n_entries):
        start = ifd_offset + count_size + index * entry_size
        entry = data[start : start + entry_size]
        if len(entry) < entry_size:
            return {"ok": False, "reason": "IFD truncated"}
        if version == 42:
            tag, typ, count = struct.unpack(endian + "HHI", entry[:8])
            value_field = entry[8:12]
        else:
            tag, typ, count = struct.unpack(endian + "HHQ", entry[:12])
            value_field = entry[12:20]
        if tag not in _TAGS or typ not in _TIFF_TYPES:
            continue
        fmt, size = _TIFF_TYPES[typ]
        total = size * count
        if total <= value_size:
            raw = value_field[:total]
        else:
            offset = struct.unpack(endian + ("I" if version == 42 else "Q"), value_field)[0]
            if offset + total > len(data):
                tags[_TAGS[tag]] = None
                continue
            raw = data[offset : offset + total]
        if typ == 2:
            tags[_TAGS[tag]] = raw.rstrip(b"\x00").decode("ascii", errors="replace")
        elif typ in (5, 10):
            pairs = struct.unpack(endian + fmt[0] * (2 * count), raw)
            tags[_TAGS[tag]] = [pairs[i] / pairs[i + 1] for i in range(0, len(pairs), 2)]
        else:
            values = list(struct.unpack(endian + fmt * count, raw))
            tags[_TAGS[tag]] = values[0] if count == 1 else values
    result: JsonDict = {"ok": True, "tiff_version": version, "tags": tags}
    width, height = tags.get("ImageWidth"), tags.get("ImageLength")
    scale, tie = tags.get("ModelPixelScale"), tags.get("ModelTiepoint")
    geokeys = tags.get("GeoKeyDirectory")
    raster_type = None
    if isinstance(geokeys, list) and len(geokeys) >= 4:
        for k in range(4, 4 + 4 * geokeys[3], 4):
            if geokeys[k] == 1025:  # GTRasterTypeGeoKey: 1 = PixelIsArea, 2 = PixelIsPoint
                raster_type = {1: "PixelIsArea", 2: "PixelIsPoint"}.get(geokeys[k + 3], str(geokeys[k + 3]))
    result["raster_type"] = raster_type
    if (
        isinstance(width, int)
        and isinstance(height, int)
        and isinstance(scale, list)
        and isinstance(tie, list)
        and len(tie) >= 6
    ):
        sx, sy = float(scale[0]), float(scale[1])
        west = float(tie[3]) - float(tie[0]) * sx
        north = float(tie[4]) + float(tie[1]) * sy
        if raster_type == "PixelIsPoint":
            west -= 0.5 * sx
            north += 0.5 * sy
        result.update(
            {
                "width_px": width,
                "height_px": height,
                "pixel_size_deg": [sx, sy],
                "pixel_size_arcsec": [round(sx * 3600, 6), round(sy * 3600, 6)],
                "extent_deg": {
                    "west": round(west, 9),
                    "north": round(north, 9),
                    "east": round(west + width * sx, 9),
                    "south": round(north - height * sy, 9),
                },
            }
        )
    return result


def parse_s3_listing(xml_text: str) -> list[JsonDict]:
    """Keys, sizes and timestamps from an S3 ListObjectsV2 response."""
    root = ElementTree.fromstring(xml_text)
    ns = {"s3": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    prefix = "s3:" if ns else ""
    items = []
    for contents in root.findall(f"{prefix}Contents", ns):
        key = contents.findtext(f"{prefix}Key", default="", namespaces=ns)
        size = contents.findtext(f"{prefix}Size", default="0", namespaces=ns)
        modified = contents.findtext(f"{prefix}LastModified", default="", namespaces=ns)
        items.append({"key": key, "size_bytes": int(size), "last_modified": modified})
    return items


def box_around_point(lat: float, lon: float, half_size_m: float) -> BBox:
    return expand_bbox((lat, lon, lat, lon), half_size_m)


def as_bbox(d: JsonDict) -> BBox:
    return float(d["south"]), float(d["west"]), float(d["north"]), float(d["east"])


def bbox_json(b: BBox) -> JsonDict:
    return {"south": round(b[0], 7), "west": round(b[1], 7), "north": round(b[2], 7), "east": round(b[3], 7)}


# --------------------------------------------------------------------------------------------------------------------
# Network steps
# --------------------------------------------------------------------------------------------------------------------


def dem_dir() -> Path:
    return data_root() / "raw" / "dem" / "copernicus"


def reference_dir() -> Path:
    """Reference inputs of this audit (Jolpica, TUMFTM, OSM) inside the lane data path ``raw/dem``."""
    return data_root() / "raw" / "dem" / "reference"


def legacy_tracks_dir() -> Path:
    """Location used by the first-pass audit (2026-09-14); files there are copied, never re-downloaded."""
    return data_root() / "raw" / "tracks"


def fetch_reference(
    client: PoliteClient,
    url: str,
    subdir: str,
    file_name: str,
    *,
    terms: SourceTerms,
    notes: str,
    attempts: int = 1,
    backoff_s: float = 0.0,
) -> DownloadRecord:
    """Stored copy under ``raw/dem/reference``: cached, copied from the first-pass location, or downloaded."""
    dest = reference_dir() / subdir / file_name
    legacy = legacy_tracks_dir() / subdir / file_name
    if legacy.exists():
        notes = f"{notes}; first retrieved by the first-pass audit to ADTFS_DATA_ROOT/{rel_to_data_root(legacy)}"
    if not (dest.exists() and verify_sidecar(dest)) and legacy.exists() and verify_sidecar(legacy):
        return copy_with_provenance(legacy, dest, terms=terms, notes=notes)
    return download_with_provenance(client, url, dest, terms=terms, notes=notes, attempts=attempts, backoff_s=backoff_s)


def fetch_bucket_metadata(client: PoliteClient) -> tuple[JsonDict, dict[str, set[str]]]:
    meta: JsonDict = {}
    tile_lists: dict[str, set[str]] = {}
    for dataset, cfg in BUCKETS.items():
        entry: JsonDict = {}
        names = ("readme.html", "tileList.txt") if dataset == "GLO-30" else ("tileList.txt",)
        for name in names:
            dest = dem_dir() / dataset.lower() / name
            record = download_with_provenance(
                client,
                f"{cfg['base']}/{name}",
                dest,
                terms=TERMS_COPERNICUS_DEM,
                notes=f"{dataset} bucket metadata ({name})",
            )
            entry[name] = record.to_json(data_root())
            if record.status not in {"downloaded", "cached"}:
                continue
            content = dest.read_text(encoding="utf-8")
            if name == "tileList.txt":
                tiles = {ln.strip() for ln in content.splitlines() if ln.strip()}
                tile_lists[dataset] = tiles
                entry["tile_count"] = len(tiles)
                entry["example_entries"] = sorted(tiles)[:2]
            else:
                text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", content))
                entry["readme_facts"] = {
                    "glo30_public_limited_coverage": "limited worldwide coverage at 30 meters" in text,
                    "naming_pattern_documented": "Copernicus_DSM_COG_[resolution]_[northing]_[easting]_DEM" in text,
                    "resolution_code_glo30_is_10": "10 for GLO-30" in text,
                    "resolution_code_glo90_is_30": "30 for GLO-90" in text,
                    "is_digital_surface_model": "Digital Surface Model" in text,
                    "ocean_areas_have_no_tiles": "ocean areas do not have tiles" in text,
                    "licence_free_for_general_public": "available on a free basis for the general public" in text,
                    "licence_links": re.findall(r'href="(https://spacedata\.copernicus\.eu[^"]*#Licencing)"', content),
                }
        meta[dataset] = entry
    return meta, tile_lists


def fetch_jolpica(client: PoliteClient, circuit: Circuit) -> JsonDict:
    url = f"https://api.jolpi.ca/ergast/f1/circuits/{circuit.jolpica_id}.json"
    name = f"circuit_{circuit.jolpica_id}.json"
    record = fetch_reference(client, url, "jolpica", name, terms=TERMS_JOLPICA, notes="Jolpica-F1 circuit record")
    out: JsonDict = {"download": record.to_json(data_root())}
    if record.status in {"downloaded", "cached", "copied"}:
        data = json.loads(record.path.read_bytes())
        entries = data["MRData"]["CircuitTable"]["Circuits"]
        if entries:
            loc = entries[0]["Location"]
            out.update(
                {
                    "circuit_name": entries[0].get("circuitName"),
                    "lat": float(loc["lat"]),
                    "lon": float(loc["long"]),
                    "locality": loc.get("locality"),
                    "country": loc.get("country"),
                }
            )
    return out


def overpass_bbox_query(lat: float, lon: float, half_size_m: float) -> str:
    """Overpass QL for raceway ways in a square box around a point (a bbox filter is cheaper than ``around``)."""
    south, west, north, east = box_around_point(lat, lon, half_size_m)
    box = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    return f'[out:json][timeout:90];way["highway"="raceway"]({box});out tags geom;'


def fetch_osm(client: PoliteClient, circuit: Circuit, lat: float, lon: float, half_size_m: int = 3000) -> JsonDict:
    query = overpass_bbox_query(lat, lon, float(half_size_m))
    url = f"{OVERPASS_URL}?data={quote(query)}"
    record = fetch_reference(
        client,
        url,
        "osm",
        f"{circuit.key}_raceways_box{half_size_m}m.json",
        terms=TERMS_OSM,
        notes=f"Overpass query: {query}",
        attempts=OVERPASS_ATTEMPTS,
        backoff_s=OVERPASS_BACKOFF_S,
    )
    out: JsonDict = {"query": query, "download": record.to_json(data_root())}
    if record.status in {"downloaded", "cached", "copied"}:
        payload = json.loads(record.path.read_bytes())
        out["osm_base_timestamp"] = payload.get("osm3s", {}).get("timestamp_osm_base")
        out.update(select_osm_ways(payload.get("elements", [])))
        if not out.get("ok"):
            out["unavailable_reason"] = "no highway=raceway ways in the query box"
    else:
        out["ok"] = False
        out["unavailable_reason"] = "Overpass API busy or timed out after polite retries (no bypass attempted)"
    return out


def fetch_tumftm(client: PoliteClient, circuit: Circuit) -> JsonDict:
    if circuit.tumftm_csv is None:
        return {"ok": False, "unavailable_reason": "track not in the TUMFTM racetrack-database (KB track-01)"}
    url = f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{circuit.tumftm_csv}"
    record = fetch_reference(
        client,
        url,
        "tumftm",
        circuit.tumftm_csv,
        terms=TERMS_TUMFTM,
        notes="TUMFTM racetrack-database centerline (local metric frame)",
    )
    out: JsonDict = {"download": record.to_json(data_root())}
    if record.status in {"downloaded", "cached", "copied"}:
        out.update(parse_tumftm_csv(record.path.read_text(encoding="utf-8")))
    return out


def check_tile(
    client: PoliteClient, dataset: str, lat_floor: int, lon_floor: int, tile_list: set[str] | None
) -> JsonDict:
    base = BUCKETS[dataset]["base"]
    key = tile_object_key(dataset, lat_floor, lon_floor)
    stem = key.split("/")[0]
    head = client.request(f"{base}/{key}", method="HEAD")
    listing = client.request(f"{base}/?list-type=2&prefix={quote(stem)}/&max-keys=50")
    items = parse_s3_listing(listing.text) if listing.ok else []
    dem_item = next((i for i in items if i["key"] == key), None)
    entry: JsonDict = {
        "tile_id": tile_id(lat_floor, lon_floor),
        "object_url": f"{base}/{key}",
        "head_status": head.status,
        "available": head.status == 200,
        "content_length_bytes": int(head.headers["content-length"]) if head.headers.get("content-length") else None,
        "last_modified": head.headers.get("last-modified"),
        "etag": head.headers.get("etag"),
        "listing_status": listing.status,
        "listing_object_count": len(items),
        "listing_dem_size_bytes": dem_item["size_bytes"] if dem_item else None,
        "listing_auxfiles": sorted(i["key"].split("/")[-1] for i in items if "/AUXFILES/" in i["key"]),
        "in_tile_list": (stem in tile_list) if tile_list is not None else None,
    }
    if head.status == 200:
        ranged = client.request(f"{base}/{key}", headers={"Range": f"bytes=0-{HEADER_BYTES - 1}"})
        entry["header_range_status"] = ranged.status
        entry["header_bytes_read"] = len(ranged.content)
        if ranged.status == 206:
            entry["geotiff"] = parse_geotiff_header(ranged.content)
    return entry


def choose_dataset(all_available: dict[str, bool]) -> JsonDict:
    """GLO-30 when all checked tiles are public, else the GLO-90 fallback (docs/data_sources.md), else none."""
    if all_available.get("GLO-30"):
        return {"dataset": "GLO-30", "fallback": False}
    if all_available.get("GLO-90"):
        return {"dataset": "GLO-90", "fallback": True}
    return {"dataset": None, "fallback": False}


def run(client: PoliteClient) -> JsonDict:
    section: JsonDict = {
        "generated_utc": utc_now_iso(),
        "margin_m": MARGIN_M,
        "no_centerline_half_size_m": NO_CENTERLINE_HALF_SIZE_M,
        "circuits": {},
    }
    meta, tile_lists = fetch_bucket_metadata(client)
    section["buckets"] = meta
    for circuit in CIRCUITS:
        entry: JsonDict = {"name": circuit.name, "code": circuit.code, "uses": list(circuit.uses)}
        jolpica = fetch_jolpica(client, circuit)
        entry["jolpica"] = jolpica
        tumftm = fetch_tumftm(client, circuit)
        entry["tumftm"] = tumftm
        if "lat" not in jolpica:
            entry["status"] = "no reference coordinate"
            section["circuits"][circuit.key] = entry
            continue
        lat, lon = float(jolpica["lat"]), float(jolpica["lon"])
        entry["reference_point_distance_to_tile_edges_m"] = distance_to_tile_edges_m(lat, lon)
        osm = fetch_osm(client, circuit, lat, lon)
        entry["osm"] = osm
        tile_sets: dict[str, list[tuple[int, int]]] = {}
        if osm.get("ok"):
            extent = as_bbox(osm["complex_bbox_deg"])
            m_lat, m_lon = metres_per_degree(0.5 * (extent[0] + extent[2]))
            entry["osm_complex_extent_m"] = {
                "north_south": round((extent[2] - extent[0]) * m_lat, 1),
                "east_west": round((extent[3] - extent[1]) * m_lon, 1),
            }
            entry["reference_point_inside_osm_complex"] = (
                extent[0] <= lat <= extent[2] and extent[1] <= lon <= extent[3]
            )
            entry["osm_complex_distance_to_tile_edges_m"] = bbox_edges_distance_m(extent)
            tile_sets["osm_extent"] = tiles_for_bbox(extent)
            tile_sets["osm_extent_plus_margin"] = tiles_for_bbox(expand_bbox(extent, MARGIN_M))
        if tumftm.get("ok"):
            conservative = box_around_point(lat, lon, float(tumftm["diagonal_m"]))
            entry["conservative_box_rule"] = "reference point +/- TUMFTM centerline diagonal (orientation-free)"
        else:
            conservative = box_around_point(lat, lon, NO_CENTERLINE_HALF_SIZE_M)
            entry["conservative_box_rule"] = (
                f"reference point +/- {NO_CENTERLINE_HALF_SIZE_M:.0f} m (no TUMFTM centerline; closed-circuit "
                "diameter <= lap length / 2)"
            )
        entry["conservative_box_deg"] = bbox_json(conservative)
        entry["conservative_box_distance_to_tile_edges_m"] = bbox_edges_distance_m(conservative)
        tile_sets["conservative_box"] = tiles_for_bbox(conservative)
        union = sorted({t for tiles in tile_sets.values() for t in tiles})
        entry["tile_sets"] = {name: [tile_id(*t) for t in tiles] for name, tiles in tile_sets.items()}
        entry["tiles_checked"] = [tile_id(*t) for t in union]
        entry["tiles"] = {}
        for dataset in BUCKETS:
            checks = [check_tile(client, dataset, la, lo, tile_lists.get(dataset)) for la, lo in union]
            m_lat_c, m_lon_c = metres_per_degree(lat)
            for check in checks:
                geo = check.get("geotiff", {})
                if geo.get("extent_deg"):
                    sx, sy = geo["pixel_size_deg"]
                    check["pixel_spacing_m_at_reference_latitude"] = {
                        "north_south": round(sy * m_lat_c, 2),
                        "east_west": round(sx * m_lon_c, 2),
                    }
                    ext = geo["extent_deg"]
                    check["reference_point_inside_tile"] = (
                        ext["south"] <= lat <= ext["north"] and ext["west"] <= lon <= ext["east"]
                    )
            entry["tiles"][dataset] = checks
        entry["all_checked_tiles_available"] = {d: all(c["available"] for c in entry["tiles"][d]) for d in BUCKETS}
        entry["dataset_choice"] = choose_dataset(entry["all_checked_tiles_available"])
        section["circuits"][circuit.key] = entry

    circuits = section["circuits"]
    values = list(circuits.values())
    section["summary"] = {
        "circuits": len(CIRCUITS),
        "audited_venues": [{"key": c.key, "code": c.code, "name": c.name} for c in CIRCUITS],
        "tiles_checked_per_circuit": {k: v.get("tiles_checked") for k, v in circuits.items()},
        "tiles_intersecting_osm_extent_per_circuit": {
            k: v.get("tile_sets", {}).get("osm_extent") for k, v in circuits.items()
        },
        "osm_extent_available": {k: bool(v.get("osm", {}).get("ok")) for k, v in circuits.items()},
        "tumftm_centerline_available": {k: bool(v.get("tumftm", {}).get("ok")) for k, v in circuits.items()},
        "glo30_all_checked_tiles_available": all(
            v.get("all_checked_tiles_available", {}).get("GLO-30", False) for v in values
        ),
        "glo90_all_checked_tiles_available": all(
            v.get("all_checked_tiles_available", {}).get("GLO-90", False) for v in values
        ),
        "glo30_unavailable_venues": sorted(
            k for k, v in circuits.items() if not v.get("all_checked_tiles_available", {}).get("GLO-30", False)
        ),
        "dataset_per_venue": {k: v.get("dataset_choice", {}).get("dataset") for k, v in circuits.items()},
        "glo90_fallback_venues": sorted(k for k, v in circuits.items() if v.get("dataset_choice", {}).get("fallback")),
        "glo30_bytes_total_checked_tiles": sum(
            t["content_length_bytes"] or 0 for v in values for t in v.get("tiles", {}).get("GLO-30", [])
        ),
        "glo90_bytes_total_checked_tiles": sum(
            t["content_length_bytes"] or 0 for v in values for t in v.get("tiles", {}).get("GLO-90", [])
        ),
        "full_tiles_downloaded": 0,
        "header_bytes_read_per_tile": HEADER_BYTES,
    }
    return section


def main() -> None:
    with PoliteClient(min_interval_s=1.0, timeout_s=120.0) as client:
        section = run(client)
        section["request_log"] = client.request_log
    section["source_manifest"] = build_source_manifest(["spikes/audits/audit_dem.py"])
    path = update_report("dem", section)
    print(f"wrote {path}")
    print(json.dumps(section["summary"], indent=1))


if __name__ == "__main__":
    main()
