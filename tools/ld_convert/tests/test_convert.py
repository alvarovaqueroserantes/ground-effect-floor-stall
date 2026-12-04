from __future__ import annotations

import json
from pathlib import Path

import ldparser
import numpy as np
import pyarrow.parquet as pq
import pytest

from ld_convert.convert import PARQUET_METADATA_KEY, convert_ld, parse_laps_info, parse_ldx, unique_column_names
from ld_convert.ld_reader import LdFile, ldparser_fingerprint
from ld_convert.provenance import verify_sidecar, write_sidecar
from synthetic import SyntheticChannel, write_ld

LDX = """<?xml version="1.0" encoding="utf-8"?>
<LDXFile Version="1.6" Locale="English">
  <Layers>
    <Layer>
      <MarkerBlock>
        <MarkerGroup Name="Beacons" Index="3">
          <Marker Version="100" ClassName="BCN" Name="Manual.1" Flags="77" Time="0.000000"/>
          <Marker Version="100" ClassName="BCN" Name="Manual.2" Flags="77" Time="118567000.000000"/>
        </MarkerGroup>
      </MarkerBlock>
    </Layer>
    <Details>
      <String Id="Total Laps" Value="2"/>
      <String Id="Fastest Time" Value="1:58.567"/>
    </Details>
  </Layers>
</LDXFile>
"""


@pytest.fixture
def synthetic_ld(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    n100, n10 = 1000, 100
    k = np.arange(n100, dtype=np.float64)
    expected = {
        "Ground Speed": 100.0 + 0.5 * (k % 200),  # int16, shift 100, scale 2 -> exactly representable
        "Suspension Travel FL": 5.0 + 0.25 * (k % 40),  # float32
        "Tire Load FL": 2000.0 + (k % 300),  # int16, shift 2000
        "Fuel Level": 50.0 - np.arange(n10) * 0.5,  # 10 Hz float32
    }
    channels = [
        SyntheticChannel(
            "Ground Speed", "Gnd Spd", "km/h", 100, expected["Ground Speed"], np.int16, shift=100, scale=2
        ),
        SyntheticChannel("Suspension Travel FL", "STravel", "mm", 100, expected["Suspension Travel FL"], np.float32),
        SyntheticChannel("Tire Load FL", "TLoad", "N", 100, expected["Tire Load FL"], np.int16, shift=2000),
        SyntheticChannel("Fuel Level", "Fuel", "l", 10, expected["Fuel Level"], np.float32),
    ]
    path = tmp_path / "raw" / "test_&_stint_1.ld"
    path.parent.mkdir(parents=True)
    write_ld(path, channels, driver="someone")
    path.with_suffix(".ldx").write_text(LDX, encoding="utf-8")
    (path.parent / "laps_info.csv").write_text(",LapCount,LapTime\n0,1.0,118.567\n", encoding="utf-8")
    write_sidecar(path, source_url="https://huggingface.co/datasets/x/resolve/r/test.ld", licence="CC-BY-4.0")
    return path, expected


def test_reader_matches_ldparser(synthetic_ld: tuple[Path, dict[str, np.ndarray]]) -> None:
    path, expected = synthetic_ld
    ld = LdFile(path)
    upstream = ldparser.ldData.fromfile(str(path))
    assert [c.name for c in ld.channels] == list(expected)
    for index, chan in enumerate(ld.channels):
        np.testing.assert_array_equal(ld.values(index), np.asarray(upstream.channs[index].data, dtype=np.float64))
        np.testing.assert_allclose(ld.values(index), expected[chan.name], rtol=0, atol=1e-4)
    header = ld.header
    assert header.vehicle_id == "test_vehicle"
    assert header.driver_field_filled
    assert header.event_session == "HOTLAP"
    assert ldparser_fingerprint()["matches_pinned_sha256"] is True


def test_convert_writes_manifest_parquet_and_sidecars(
    synthetic_ld: tuple[Path, dict[str, np.ndarray]], tmp_path: Path
) -> None:
    path, expected = synthetic_ld
    out = tmp_path / "processed"
    result = convert_ld(
        path,
        out,
        attribution="test attribution",
        stint_label="TST/session/stint_1",
        ldx_path=path.with_suffix(".ldx"),
        laps_info_path=path.parent / "laps_info.csv",
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest == json.loads(json.dumps(result.manifest))
    assert "driver" not in json.dumps(manifest["header"]).replace("driver_field_filled", "")
    assert manifest["source"]["licence"] == "CC-BY-4.0"
    assert manifest["source"]["provenance_sidecar"] is True
    assert manifest["rates_hz"] == [10, 100]
    by_name = {c["name"]: c for c in manifest["channels"]}
    assert by_name["Ground Speed"]["short_name"] == "Gnd Spd"
    assert by_name["Ground Speed"]["unit"] == "km/h"
    assert by_name["Ground Speed"]["sample_count"] == 1000
    assert by_name["Ground Speed"]["duration_s"] == pytest.approx(10.0)
    assert by_name["Fuel Level"]["frequency_hz"] == 10
    assert all(c["exported"] for c in manifest["channels"])
    assert {p["file"] for p in manifest["parquet"]} == {"rate_10hz.parquet", "rate_100hz.parquet"}
    assert manifest["ldx"]["details"]["Total Laps"] == "2"
    assert manifest["ldx"]["markers"][1]["time_s"] == pytest.approx(118.567)
    assert manifest["laps_info"]["rows"][0]["LapTime"] == "118.567"

    table = pq.read_table(out / "rate_100hz.parquet")
    assert table.column_names == ["sample_index", "time_s", "Ground Speed", "Suspension Travel FL", "Tire Load FL"]
    np.testing.assert_allclose(table.column("time_s").to_numpy(), np.arange(1000) / 100.0)
    np.testing.assert_allclose(table.column("Tire Load FL").to_numpy(), expected["Tire Load FL"], atol=1e-9)
    meta = json.loads(table.schema.metadata[PARQUET_METADATA_KEY])
    assert meta["frequency_hz"] == 100
    assert meta["source_sha256"] == manifest["source"]["sha256"]
    for parquet in result.parquet_paths:
        assert verify_sidecar(parquet)
    assert verify_sidecar(result.manifest_path)


def test_convert_refuses_file_that_no_longer_matches_its_sidecar(
    synthetic_ld: tuple[Path, dict[str, np.ndarray]], tmp_path: Path
) -> None:
    path, _ = synthetic_ld
    with path.open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(ValueError, match="does not match"):
        convert_ld(path, tmp_path / "out")


def test_unique_column_names() -> None:
    from ld_convert.ld_reader import ChannelMeta

    def meta(index: int, name: str) -> ChannelMeta:
        return ChannelMeta(index, name, "s", "u", 50, 10, "int16", 0, 1, 1, 0)

    names = unique_column_names([meta(0, "Lap Time"), meta(1, "Lap Time"), meta(2, "time_s"), meta(3, "Speed")])
    assert names == {0: "Lap Time#0", 1: "Lap Time#1", 2: "time_s#2", 3: "Speed"}


def test_side_file_parsers(tmp_path: Path) -> None:
    ldx = tmp_path / "a.ldx"
    ldx.write_text(LDX, encoding="utf-8")
    parsed = parse_ldx(ldx)
    assert [m["name"] for m in parsed["markers"]] == ["Manual.1", "Manual.2"]
    csv_path = tmp_path / "laps_info.csv"
    csv_path.write_text(",LapCount\n0,1.0\n1,2.0\n", encoding="utf-8")
    assert len(parse_laps_info(csv_path)["rows"]) == 2
