from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import pytest

from ld_convert import hf_dataset
from ld_convert.hf_dataset import (
    ALLOWLIST,
    REDIRECT_CHAIN_START_HOST,
    REDIRECT_ONLY_HOSTS,
    DisallowedDownloadError,
    IntegrityError,
    RepoEntry,
    check_host,
    check_redirect,
    controller_token,
    download_repo_file,
    fetch_url,
    git_blob_sha1,
    group_f317_sessions,
    in_download_scope,
    is_downloadable,
    label_discrepancies,
    load_paths_labels,
    resolve_url,
)
from ld_convert.provenance import read_sidecar

REPO_ROOT = Path(__file__).resolve().parents[3]

PATHS_YML = """
monza:
  dallara_f317:
    - {id: 20240328_SAC_10M, type: ai, auto_shift: True, ff: True, data_type: pkl}
    - {id: 20240501_MPC, type: human, auto_shift: True, ff: True, data_type: motec}
    - {id: 20240229_HC, type: human, auto_shift: True, ff: False, data_type: motec}
    - {id: 20240999_GONE, type: human, auto_shift: True, ff: False, data_type: motec}
  bmw_z4_gt3:
    - {id: 20240229_HC, type: human, auto_shift: True, ff: False, data_type: motec}
"""


def entry(path: str, size: int = 10) -> RepoEntry:
    return RepoEntry(path=path, kind="file", size=size)


def test_download_policy_refuses_pickles() -> None:
    assert is_downloadable("a/b/laps/x_stint_1.ld")
    assert is_downloadable("a/b/laps/x_stint_1.LDX")
    assert is_downloadable("a/b/laps/laps_info.csv")
    assert not is_downloadable("a/b/laps/x_stint_1.pkl")
    assert not is_downloadable("a/b/laps/x_stint_1.PKL")
    assert not is_downloadable("a/b/laps/x.pickle")
    assert not is_downloadable("a/b/eval_summary.csv")


def test_download_repo_file_refuses_pickle_before_any_network(tmp_path: Path) -> None:
    with pytest.raises(DisallowedDownloadError):
        download_repo_file(entry("data_sets/monza/dallara_f317/x/laps/s.pkl"), "rev", tmp_path)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("session_id", "token"),
    [
        ("20240311_SAC", "SAC"),
        ("20240325_SAC_10M", "SAC"),
        ("20240501_MPC", "MPC"),
        ("20240311_ACAI", "ACAI"),
        ("20240410_A_12_123", None),
        ("20240426_NiM", None),
        ("20240229_HC", None),
    ],
)
def test_controller_token(session_id: str, token: str | None) -> None:
    assert controller_token(session_id) == token


def test_sessions_labels_and_discrepancies() -> None:
    labels = load_paths_labels(PATHS_YML)
    assert labels[("monza", "dallara_f317", "20240229_HC")] == "human"
    entries = [
        entry("data_sets/monza/dallara_f317/20240229_HC/laps/m_stint_1.ld", 100),
        entry("data_sets/monza/dallara_f317/20240229_HC/laps/m_stint_1.pkl", 300),
        entry("data_sets/monza/dallara_f317/20240229_HC/laps/laps_info.csv", 5),
        entry("data_sets/monza/dallara_f317/20240501_MPC/laps/m_stint_1.ld", 100),
        entry("data_sets/monza/dallara_f317/20240328_SAC_10M/laps/m_stint_1.ld", 100),
        entry("data_sets/monza/dallara_f317/20240777_NEW/laps/m_stint_1.ld", 100),
        entry("data_sets/monza/bmw_z4_gt3/20240229_HC/laps/m_stint_1.ld", 100),
        entry("data_sets/indi/dallara_f317/20240229_HC/laps/m_stint_1.ld", 100),
    ]
    sessions = group_f317_sessions(entries, labels)
    by_id = {s.session_id: s for s in sessions}
    assert set(by_id) == {"20240229_HC", "20240501_MPC", "20240328_SAC_10M", "20240777_NEW"}
    assert by_id["20240229_HC"].is_human
    assert not by_id["20240501_MPC"].is_human
    assert not by_id["20240328_SAC_10M"].is_human
    assert not by_id["20240777_NEW"].is_human
    human = by_id["20240229_HC"]
    assert [f.name for f in human.downloadable()] == ["m_stint_1.ld", "laps_info.csv"]
    assert human.bytes_by_suffix()[".pkl"] == 300
    issues = {(i["session_id"], i["issue"].split(" ")[0]) for i in label_discrepancies(sessions, labels)}
    assert ("20240501_MPC", "paths.yml") in issues
    assert ("20240777_NEW", "folder") in issues
    assert ("20240999_GONE", "listed") in issues


def test_direct_requests_need_host_and_path_prefix() -> None:
    url = "https://huggingface.co/datasets/dasgringuen/assettoCorsaGym/resolve/abc/data_sets/x.ld"
    assert check_host(url) == "huggingface.co"
    assert check_host("https://huggingface.co/api/datasets/dasgringuen/assettoCorsaGym/tree/abc") == "huggingface.co"
    assert check_host("https://raw.githubusercontent.com/dasGringuen/assetto_corsa_gym/abc/data/paths.yml")
    for refused in (
        "http://huggingface.co/datasets/dasgringuen/assettoCorsaGym",  # not HTTPS
        "https://huggingface.co/datasets/someone_else/data",  # outside the path prefix
        "https://huggingface.co/datasets/dasgringuenX/data",  # prefix matches whole path segments only
        "https://example.com/file.ld",
        "https://us.aws.cdn.hf.co/xet-bridge-us/abc",  # redirect-only host is never requested directly
    ):
        with pytest.raises(DisallowedDownloadError):
            check_host(refused)


def test_redirect_only_host_needs_a_chain_starting_at_huggingface() -> None:
    cdn = "https://us.aws.cdn.hf.co/xet-bridge-us/abc?signature=redacted"
    assert check_redirect(cdn, ["huggingface.co"]) == "us.aws.cdn.hf.co"
    assert check_redirect(cdn, ("huggingface.co", "cdn-lfs.huggingface.co")) == "us.aws.cdn.hf.co"
    with pytest.raises(DisallowedDownloadError):
        check_redirect(cdn, ["raw.githubusercontent.com"])
    with pytest.raises(DisallowedDownloadError):
        check_redirect(cdn, [])
    with pytest.raises(DisallowedDownloadError):
        check_redirect("http://us.aws.cdn.hf.co/abc", ["huggingface.co"])
    assert check_redirect("https://cas-bridge.xethub.hf.co/x", ["huggingface.co"]) == "cas-bridge.xethub.hf.co"
    with pytest.raises(DisallowedDownloadError):
        check_redirect("https://huggingface.co/api/resolve-cache/datasets/dasgringuen/x", ["huggingface.co"])
    with pytest.raises(DisallowedDownloadError):
        check_redirect("https://evil.example/x", ["huggingface.co"])


def _allowlist_section(text: str) -> dict[str, set[str]]:
    section = text.split("## Download allowlist", 1)[1].split("\n## ", 1)[0]
    entries: dict[str, set[str]] = {"direct": set(), "redirect_only": set()}
    for line in section.splitlines():
        if not line.startswith("- **"):
            continue
        kind = "redirect_only" if line.startswith("- **Redirect-only hosts:**") else "direct"
        entries[kind].update(re.findall(r"`([a-z0-9.\-]+\.[a-z]{2,}(?:/[A-Za-z0-9_/.\-]+)?)`", line))
    return entries


def test_tool_allowlist_mirrors_docs_data_sources() -> None:
    docs = _allowlist_section((REPO_ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8"))
    assert {entry.spelling for entry in ALLOWLIST} <= docs["direct"]
    assert set(REDIRECT_ONLY_HOSTS) == docs["redirect_only"]
    assert REDIRECT_CHAIN_START_HOST == "huggingface.co"
    assert not set(REDIRECT_ONLY_HOSTS) & docs["direct"]


def test_download_scope_is_f317_on_three_tracks() -> None:
    base = "data_sets/ks_barcelona-layout_gp/dallara_f317/20240229_HC/laps/"
    assert in_download_scope(base + "s_stint_1.ld")
    assert in_download_scope(base + "s_stint_1.ldx")
    assert in_download_scope(base + "laps_info.csv")
    assert in_download_scope("data_sets/monza/dallara_f317/20240410_A/laps/s_stint_2.ld")
    assert not in_download_scope(base + "s_stint_1.pkl")
    assert not in_download_scope("data_sets/ks_barcelona-layout_gp/bmw_z4_gt3/20240229_HC/laps/s_stint_1.ld")
    assert not in_download_scope("data_sets/indianapolis/dallara_f317/20240229_HC/laps/s_stint_1.ld")
    assert not in_download_scope("README.md")


def test_download_repo_file_refuses_out_of_scope_before_any_network(tmp_path: Path) -> None:
    with pytest.raises(DisallowedDownloadError):
        download_repo_file(entry("data_sets/indianapolis/dallara_f317/x/laps/s.ld"), "rev", tmp_path)
    assert not any(tmp_path.iterdir())


def test_resolve_url_quotes_ampersand_and_spaces() -> None:
    url = resolve_url("data_sets/a/b/x_&_KC Sim_&_stint_2.ld", "abc123")
    assert url.endswith("/resolve/abc123/data_sets/a/b/x_%26_KC%20Sim_%26_stint_2.ld")


def test_git_blob_sha1_matches_git() -> None:
    assert git_blob_sha1(6, [b"hel", b"lo\n"]) == "ce013625030ba8dba906f756967f9e9ca394464a"


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _FakeOpener:
    """Stands in for ``urllib.request.build_opener``; replays scripted redirects through the real redirect handler."""

    def __init__(self, payload: bytes, handlers: tuple[Any, ...] = (), redirects: tuple[str, ...] = ()) -> None:
        self.payload = payload
        self.handlers = handlers
        self.redirects = redirects

    def open(self, request: Any, timeout: float) -> _FakeResponse:
        for newurl in self.redirects:
            for handler in self.handlers:
                request = handler.redirect_request(request, io.BytesIO(), 302, "Found", {}, newurl)
        return _FakeResponse(self.payload)


def test_fetch_url_records_final_host_after_redirects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"motec" * 50
    redirects = ("https://us.aws.cdn.hf.co/xet-bridge-us/abc",)
    monkeypatch.setattr(
        hf_dataset.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(payload, handlers, redirects),
    )
    target = tmp_path / "s.ld"
    result = fetch_url(
        "https://huggingface.co/datasets/dasgringuen/assettoCorsaGym/resolve/r/s.ld",
        target,
        licence="CC-BY-4.0",
        notes="test.",
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    assert result.host_chain == ("huggingface.co", "us.aws.cdn.hf.co")
    assert result.final_host == "us.aws.cdn.hf.co"
    record = read_sidecar(target)
    assert record.final_host == "us.aws.cdn.hf.co"
    assert "Host chain: huggingface.co -> us.aws.cdn.hf.co." in record.notes


def test_fetch_url_refuses_redirect_outside_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    redirects = ("https://mirror.example/s.ld",)
    monkeypatch.setattr(
        hf_dataset.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(b"x", handlers, redirects),
    )
    with pytest.raises(DisallowedDownloadError):
        fetch_url(
            "https://huggingface.co/datasets/dasgringuen/assettoCorsaGym/resolve/r/s.ld",
            tmp_path / "s.ld",
            licence="CC-BY-4.0",
            notes="test.",
        )
    assert not (tmp_path / "s.ld").exists()


def test_fetch_url_verifies_digest_and_writes_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"motec-bytes" * 100
    monkeypatch.setattr(hf_dataset.urllib.request, "build_opener", lambda *handlers: _FakeOpener(payload))
    target = tmp_path / "raw" / "s.ld"
    result = fetch_url(
        "https://huggingface.co/datasets/dasgringuen/x/resolve/r/s.ld",
        target,
        licence="CC-BY-4.0",
        notes="test.",
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        expected_size=len(payload),
    )
    assert target.read_bytes() == payload
    assert "LFS oid" in result.verification
    record = read_sidecar(target)
    assert record.size_bytes == len(payload)
    assert record.is_download
    assert record.final_host is None


def test_fetch_url_rejects_digest_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_dataset.urllib.request, "build_opener", lambda *handlers: _FakeOpener(b"tampered"))
    target = tmp_path / "s.ld"
    with pytest.raises(IntegrityError):
        fetch_url(
            "https://huggingface.co/datasets/dasgringuen/x/resolve/r/s.ld",
            target,
            licence="CC-BY-4.0",
            notes="test.",
            expected_sha256="0" * 64,
        )
    assert not target.exists()
    assert not any(tmp_path.iterdir())


def test_fetch_url_checks_git_blob_for_small_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"hello\n"
    monkeypatch.setattr(hf_dataset.urllib.request, "build_opener", lambda *handlers: _FakeOpener(payload))
    result = fetch_url(
        "https://huggingface.co/datasets/dasgringuen/x/resolve/r/laps_info.csv",
        tmp_path / "laps_info.csv",
        licence="CC-BY-4.0",
        notes="test.",
        expected_blob_id="ce013625030ba8dba906f756967f9e9ca394464a",
    )
    assert "git blob" in result.verification
