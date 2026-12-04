"""Pickle-free cache configuration, host allowlist and request ledger (offline)."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
from adtfs_ingest.cache_policy import (
    ALLOWED_HOSTS,
    ALLOWED_PATH_PREFIXES,
    GuardedCachedSession,
    GuardedSession,
    HostNotAllowedError,
    RequestLedger,
    check_host,
    configure_cache,
    count_pickle_files,
)
from fastf1 import _api as ff1_api
from fastf1.req import Cache


def test_allowlist_matches_data_sources() -> None:
    assert frozenset({"livetiming.formula1.com", "api.jolpi.ca", "raw.githubusercontent.com"}) == ALLOWED_HOSTS


def test_raw_githubusercontent_is_limited_to_the_schedule_repository() -> None:
    assert ALLOWED_PATH_PREFIXES == {"raw.githubusercontent.com": ("/theOehrly/f1schedule/",)}
    ledger = RequestLedger()
    check_host("https://raw.githubusercontent.com/theOehrly/f1schedule/master/schedule_2024.json", ledger)
    other = "https://raw.githubusercontent.com/someone/else/main/data.json"
    with pytest.raises(HostNotAllowedError, match="path"):
        check_host(other, ledger)
    assert ledger.blocked_urls == [other]


def test_check_host_blocks_mirror_and_records_it() -> None:
    ledger = RequestLedger()
    check_host(ff1_api.base_url + "/static/2024/Index.json", ledger)
    with pytest.raises(HostNotAllowedError, match="allowlist"):
        check_host(ff1_api.base_url_mirror + "/static/2024/Index.json", ledger)
    assert ledger.blocked_urls == [ff1_api.base_url_mirror + "/static/2024/Index.json"]


def _response(status: int, from_cache: bool) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.from_cache = from_cache  # type: ignore[attr-defined]
    return response


def test_ledger_classification() -> None:
    ledger = RequestLedger()
    url = "https://livetiming.formula1.com/static/x"
    ledger.record(url, _response(504, True), only_if_cached=True)
    ledger.record(url, _response(200, False))
    ledger.record(url, _response(200, True))
    snapshot = ledger.snapshot()
    assert snapshot["cache_miss_probes"] == 1
    assert snapshot["network_requests"] == 1
    assert snapshot["cache_hits"] == 1
    assert snapshot["status_counts"] == {"200": 2}
    assert snapshot["host_counts"] == {"livetiming.formula1.com": 3}
    assert url in ledger.fetched_utc
    ledger.reset()
    assert ledger.snapshot()["network_requests"] == 0


def test_configure_cache_is_pickle_free_and_guarded(tmp_path: Path) -> None:
    db = configure_cache(tmp_path)
    try:
        session = Cache._requests_session_cached
        assert isinstance(session, GuardedCachedSession)
        assert isinstance(Cache._requests_session, GuardedSession)
        assert session.cache.responses.serializer.name == "json"
        assert Cache._ci_mode is True
        assert db.name == "fastf1_http_cache_json.sqlite"
        Cache._write_cache({"version": 1, "data": [1, 2, 3]}, str(tmp_path / "probe.ff1pkl"))
        assert count_pickle_files(tmp_path) == 0
        with pytest.raises(HostNotAllowedError):
            session.get("https://livetiming-mirror.fastf1.dev/static/2024/Index.json")
        with pytest.raises(HostNotAllowedError):
            Cache._requests_session.get("https://example.org/")
    finally:
        Cache._requests_session_cached.cache.close()
