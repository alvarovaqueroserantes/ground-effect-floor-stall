from __future__ import annotations

import json
from pathlib import Path

import pytest

from ld_convert.cli import build_parser, cmd_download, data_root, select_sessions, stint_output_dir

LISTING = {
    "f317_selection": {
        "sessions": [
            {"track_code": "BRN", "session_id": "20240229_HC", "is_human": True, "files": []},
            {"track_code": "BRN", "session_id": "20240311_SAC", "is_human": False, "files": []},
            {"track_code": "MNZ", "session_id": "20240501_MPC", "is_human": False, "files": []},
        ]
    }
}


def test_parser_subcommands() -> None:
    args = build_parser().parse_args(["download", "--session", "BRN/20240229_HC", "--dry-run"])
    assert args.session == ["BRN/20240229_HC"]
    assert args.dry_run
    assert build_parser().parse_args(["audit", "--report", "r.json"]).report == "r.json"
    assert build_parser().parse_args(["backfill-final-host"]).func.__name__ == "cmd_backfill_final_host"


def test_download_refuses_non_human_sessions(tmp_path: Path) -> None:
    listing = {"dataset": {"revision": "r"}, **LISTING}
    (tmp_path / "raw" / "acgym").mkdir(parents=True)
    (tmp_path / "raw" / "acgym" / "listing.json").write_text(json.dumps(listing), encoding="utf-8")
    args = build_parser().parse_args(["--data-root", str(tmp_path), "download", "--session", "BRN/20240311_SAC"])
    assert cmd_download(args) == 2


def test_select_sessions() -> None:
    assert [s["session_id"] for s in select_sessions(LISTING, [], all_human=True)] == ["20240229_HC"]
    assert len(select_sessions(LISTING, ["MNZ/20240501_MPC"], all_human=False)) == 1
    with pytest.raises(SystemExit):
        select_sessions(LISTING, ["RBR/nope"], all_human=False)


def test_stint_output_dir_hides_driver_names(tmp_path: Path) -> None:
    out, label = stint_output_dir(tmp_path, "BRN", "20240229_HC", "ks_barcelona_&_dallara_f317_&_someone_&_stint_12.ld")
    assert label == "BRN/20240229_HC/stint_12"
    assert out == tmp_path / "processed" / "acgym" / "dallara_f317" / "BRN" / "20240229_HC" / "stint_12"


def test_data_root_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ADTFS_DATA_ROOT", str(tmp_path))
    assert data_root(None) == tmp_path
    assert data_root("elsewhere") == Path("elsewhere")
