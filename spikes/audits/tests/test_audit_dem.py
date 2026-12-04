"""Tests for the Copernicus DEM audit: venues, tile naming, geometry helpers, reference inputs and GeoTIFF headers."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from adtfs.core.provenance import write_sidecar

import audit_dem
from audit_common import read_sidecar, verify_sidecar
from audit_dem import (
    CIRCUITS,
    NO_CENTERLINE_HALF_SIZE_M,
    Circuit,
    bbox_edges_distance_m,
    box_around_point,
    choose_dataset,
    distance_to_tile_edges_m,
    expand_bbox,
    fetch_reference,
    fetch_tumftm,
    metres_per_degree,
    overpass_bbox_query,
    parse_geotiff_header,
    parse_s3_listing,
    parse_tumftm_csv,
    polyline_length_m,
    select_osm_ways,
    tile_id,
    tile_object_key,
    tiles_for_bbox,
)


def test_venues_cover_g1_g2_g9_and_plausibility() -> None:
    codes = {c.code for c in CIRCUITS}
    assert {"BRN", "RBR", "SPA", "MNZ", "COTA", "BAK"} <= codes
    by_code = {c.code: c for c in CIRCUITS}
    assert any("G2 elevation" in use for use in by_code["COTA"].uses)
    assert any("plausibility" in use for use in by_code["BAK"].uses)
    assert by_code["BAK"].tumftm_csv is None  # KB track-01: Baku is not in the TUMFTM database
    assert all(any("G9" in use for use in c.uses) for c in CIRCUITS)


def test_choose_dataset_falls_back_to_glo90() -> None:
    assert choose_dataset({"GLO-30": True, "GLO-90": True}) == {"dataset": "GLO-30", "fallback": False}
    assert choose_dataset({"GLO-30": False, "GLO-90": True}) == {"dataset": "GLO-90", "fallback": True}
    assert choose_dataset({"GLO-30": False, "GLO-90": False}) == {"dataset": None, "fallback": False}


def test_no_centerline_box_covers_a_closed_circuit_of_ten_km() -> None:
    south, west, north, east = box_around_point(40.37, 49.85, NO_CENTERLINE_HALF_SIZE_M)
    m_lat, m_lon = metres_per_degree(40.37)
    assert (north - south) * m_lat == pytest.approx(10_000.0, rel=1e-9)
    assert (east - west) * m_lon == pytest.approx(10_000.0, rel=1e-9)


def test_fetch_tumftm_records_missing_track_without_network() -> None:
    circuit = Circuit("example", "EX", "Example Street Circuit", "example", None, ("test",))
    result = fetch_tumftm(None, circuit)  # type: ignore[arg-type]
    assert result == {"ok": False, "unavailable_reason": "track not in the TUMFTM racetrack-database (KB track-01)"}


def test_fetch_reference_copies_first_pass_file_without_network(data_root_tmp: Path) -> None:
    legacy = data_root_tmp / "raw" / "tracks" / "jolpica" / "circuit_example.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"MRData": {}}', encoding="utf-8")
    write_sidecar(legacy, source_url="https://api.jolpi.ca/x.json", licence="LicenseRef-x (prose)", research_only=True)
    url = "https://api.jolpi.ca/ergast/f1/circuits/example.json"
    record = fetch_reference(
        None,  # type: ignore[arg-type]
        url,
        "jolpica",
        "circuit_example.json",
        terms=audit_dem.TERMS_JOLPICA,
        notes="Jolpica-F1 circuit record",
    )
    assert record.status == "copied"
    dest = data_root_tmp / "raw" / "dem" / "reference" / "jolpica" / "circuit_example.json"
    assert record.path == dest
    assert verify_sidecar(dest)
    copied = read_sidecar(dest)
    assert copied.source_url == "https://api.jolpi.ca/x.json"
    assert copied.retrieved_utc == read_sidecar(legacy).retrieved_utc
    assert (copied.licence, copied.research_only) == ("LicenseRef-Jolpica-F1-data-unverified", True)
    assert "raw/tracks/jolpica/circuit_example.json" in copied.notes
    again = fetch_reference(
        None,  # type: ignore[arg-type]
        url,
        "jolpica",
        "circuit_example.json",
        terms=audit_dem.TERMS_JOLPICA,
        notes="Jolpica-F1 circuit record",
    )
    assert again.status == "cached"
    assert not again.sidecar_terms_updated


def test_tile_id_and_object_key() -> None:
    assert tile_id(41, 2) == "N41_00_E002_00"
    assert tile_id(-1, -1) == "S01_00_W001_00"
    assert tile_id(50, 5) == "N50_00_E005_00"
    assert tile_object_key("GLO-30", 41, 2) == (
        "Copernicus_DSM_COG_10_N41_00_E002_00_DEM/Copernicus_DSM_COG_10_N41_00_E002_00_DEM.tif"
    )
    assert tile_object_key("GLO-90", 45, 9).startswith("Copernicus_DSM_COG_30_N45_00_E009_00_DEM/")


def test_tiles_for_bbox_crossing_edges() -> None:
    assert tiles_for_bbox((50.42, 5.95, 50.45, 5.99)) == [(50, 5)]
    assert tiles_for_bbox((50.42, 5.95, 50.45, 6.01)) == [(50, 5), (50, 6)]
    assert tiles_for_bbox((-0.5, -0.5, 0.5, 0.5)) == [(-1, -1), (-1, 0), (0, -1), (0, 0)]


def test_metres_per_degree_reference_values() -> None:
    m_lat0, m_lon0 = metres_per_degree(0.0)
    assert m_lat0 == pytest.approx(110574.3, abs=1.0)
    assert m_lon0 == pytest.approx(111319.5, abs=1.0)
    _, m_lon60 = metres_per_degree(60.0)
    assert m_lon60 == pytest.approx(55800.0, rel=0.002)


def test_expand_bbox_and_edge_distances() -> None:
    south, west, north, east = expand_bbox((45.6, 9.28, 45.6, 9.28), 1000.0)
    m_lat, m_lon = metres_per_degree(45.6)
    assert (north - south) * m_lat == pytest.approx(2000.0, rel=1e-9)
    assert (east - west) * m_lon == pytest.approx(2000.0, rel=1e-9)
    edges = distance_to_tile_edges_m(45.5, 9.5)
    assert edges["south_m"] == pytest.approx(edges["north_m"], rel=1e-3)
    crossing = bbox_edges_distance_m((50.4, 5.9, 50.5, 6.02))
    assert crossing["east_m"] < 0


def test_polyline_and_tumftm_csv() -> None:
    assert polyline_length_m([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)], closed=True) == pytest.approx(12.0)
    csv = "# x_m,y_m,w_tr_right_m,w_tr_left_m\n0,0,5,5\n100,0,5,5\n100,50,5,5\n0,50,5,5\n"
    parsed = parse_tumftm_csv(csv)
    assert parsed["points"] == 4
    assert parsed["x_span_m"] == 100.0
    assert parsed["y_span_m"] == 50.0
    assert parsed["centerline_length_closed_m"] == 300.0
    assert not parsed["has_lat_lon_columns"]


def test_select_osm_ways_excludes_motocross_and_finds_loop() -> None:
    loop = [
        {"lat": 41.0, "lon": 2.0},
        {"lat": 41.01, "lon": 2.0},
        {"lat": 41.01, "lon": 11.0257},
        {"lat": 41.0, "lon": 2.0},
    ]
    elements = [
        {"id": 1, "tags": {"sport": "motor", "name": "GP"}, "geometry": loop},
        {"id": 2, "tags": {"sport": "motocross"}, "geometry": [{"lat": 40.0, "lon": 1.0}, {"lat": 40.1, "lon": 1.1}]},
        {"id": 3, "tags": {}, "geometry": [{"lat": 41.005, "lon": 2.02}, {"lat": 41.006, "lon": 2.03}]},
    ]
    result = select_osm_ways(elements)
    assert result["motor_ways"] == 2
    assert result["complex_bbox_deg"] == {"south": 41.0, "west": 2.0, "north": 41.01, "east": 2.03}
    assert result["longest_closed_loop"]["osm_way_id"] == 1


def _tiff_header(endian: str) -> bytes:
    """Minimal classic TIFF with one IFD: 3600x3600, 1 arcsec, tiepoint (0,0)->(2,42), PixelIsPoint."""
    entries: list[tuple[int, int, int, bytes]] = []
    data_blobs: list[bytes] = []

    def add(tag: int, typ: int, values: list[float] | list[int]) -> None:
        fmt = {3: "H", 4: "I", 12: "d"}[typ]
        entries.append((tag, typ, len(values), struct.pack(endian + fmt * len(values), *values)))

    add(256, 3, [3600])
    add(257, 3, [3600])
    add(33550, 12, [1 / 3600, 1 / 3600, 0.0])
    add(33922, 12, [0.0, 0.0, 0.0, 2.0, 42.0, 0.0])
    add(34735, 3, [1, 1, 0, 1, 1025, 0, 1, 2])
    ifd_offset = 8
    ifd_size = 2 + 12 * len(entries) + 4
    cursor = ifd_offset + ifd_size
    ifd = struct.pack(endian + "H", len(entries))
    for tag, typ, count, payload in entries:
        if len(payload) <= 4:
            value = payload.ljust(4, b"\x00")
        else:
            value = struct.pack(endian + "I", cursor)
            data_blobs.append(payload)
            cursor += len(payload)
        ifd += struct.pack(endian + "HHI", tag, typ, count) + value
    ifd += struct.pack(endian + "I", 0)
    magic = b"II" if endian == "<" else b"MM"
    return magic + struct.pack(endian + "HI", 42, ifd_offset) + ifd + b"".join(data_blobs)


@pytest.mark.parametrize("endian", ["<", ">"])
def test_parse_geotiff_header_pixel_is_point(endian: str) -> None:
    result = parse_geotiff_header(_tiff_header(endian))
    assert result["ok"]
    assert result["raster_type"] == "PixelIsPoint"
    assert result["width_px"] == 3600
    assert result["pixel_size_arcsec"] == [1.0, 1.0]
    extent = result["extent_deg"]
    assert extent["west"] == pytest.approx(2.0 - 0.5 / 3600)
    assert extent["north"] == pytest.approx(42.0 + 0.5 / 3600)
    assert extent["south"] == pytest.approx(41.0 + 0.5 / 3600)


def test_parse_geotiff_header_rejects_non_tiff() -> None:
    assert not parse_geotiff_header(b"<html>not a tiff</html>")["ok"]


def test_parse_s3_listing() -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<Contents><Key>a/b.tif</Key><LastModified>2022-05-09T14:21:52.000Z</LastModified><Size>22233652</Size></Contents>"
        "<Contents><Key>a/AUXFILES/c.kml</Key><LastModified>2022-05-09T14:21:52.000Z</LastModified><Size>666</Size></Contents>"
        "</ListBucketResult>"
    )
    items = parse_s3_listing(xml)
    assert items[0] == {"key": "a/b.tif", "size_bytes": 22233652, "last_modified": "2022-05-09T14:21:52.000Z"}
    assert len(items) == 2


def test_overpass_bbox_query_box_is_centered() -> None:
    query = overpass_bbox_query(50.4372, 5.97139, 3000.0)
    assert query.startswith('[out:json][timeout:90];way["highway"="raceway"](')
    south, west, north, east = (float(v) for v in query.split("(", 1)[1].split(")", 1)[0].split(","))
    assert (south + north) / 2 == pytest.approx(50.4372, abs=1e-6)
    assert (west + east) / 2 == pytest.approx(5.97139, abs=1e-6)
    expected = box_around_point(50.4372, 5.97139, 3000.0)
    assert (south, west, north, east) == pytest.approx(expected, abs=1e-6)
