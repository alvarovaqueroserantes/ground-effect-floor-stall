"""Tests for the allowlist-enforcing HTTP client and provenance downloads (need httpx; mocked transport, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx", reason="httpx is pinned in spikes/audits/uv.lock, not in the main environment")

from adtfs.core.provenance import write_sidecar  # noqa: E402

from audit_common import (  # noqa: E402
    TERMS_FIA_REGULATIONS,
    TERMS_OSM,
    PoliteClient,
    download_with_provenance,
    read_sidecar,
    sidecar_path,
    verify_sidecar,
)


def _no_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected network call to {request.url}")


def test_blocked_host_is_never_requested() -> None:
    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(_no_network)) as client:
        result = client.request("https://api.formula1.com/v2/core-fom-results")
    assert result.blocked_reason is not None
    assert result.status is None
    assert not result.ok


def test_redirect_to_off_allowlist_host_is_blocked() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://example.org/elsewhere"})

    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        result = client.request("https://www.fia.com/start")
    assert calls == ["https://www.fia.com/start"]
    assert result.blocked_reason is not None
    assert result.redirect_chain == ["https://www.fia.com/start"]


def test_allowed_redirect_is_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(301, headers={"location": "/b"})
        return httpx.Response(200, content=b"done")

    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        result = client.request("https://www.fia.com/a")
    assert result.ok
    assert result.final_url == "https://www.fia.com/b"
    assert result.text == "done"


def test_download_with_provenance_writes_register_terms_and_caches(tmp_path: Path) -> None:
    body = b"%PDF-1.7\n% test document\n"
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=body, headers={"content-type": "application/pdf"})

    dest = tmp_path / "doc.pdf"
    url = "https://www.fia.com/doc.pdf"
    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        first = download_with_provenance(client, url, dest, terms=TERMS_FIA_REGULATIONS, notes="n", expect_pdf=True)
        second = download_with_provenance(client, url, dest, terms=TERMS_FIA_REGULATIONS, notes="n", expect_pdf=True)
    assert first.status == "downloaded"
    assert second.status == "cached"
    assert not second.sidecar_terms_updated
    assert calls["n"] == 1
    assert sidecar_path(dest).exists()
    assert verify_sidecar(dest)
    record = json.loads(sidecar_path(dest).read_text(encoding="utf-8"))
    assert record["source_url"] == url
    assert record["size_bytes"] == len(body)
    assert (record["licence"], record["research_only"]) == ("LicenseRef-FIA-copyright", False)


def test_cached_download_realigns_legacy_sidecar_without_network(tmp_path: Path) -> None:
    dest = tmp_path / "doc.pdf"
    dest.write_bytes(b"%PDF-1.7\n% legacy\n")
    write_sidecar(
        dest,
        source_url="https://www.fia.com/doc.pdf",
        licence="LicenseRef-FIA-copyright (c) FIA; prose",
        research_only=True,
    )
    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(_no_network)) as client:
        record = download_with_provenance(
            client, "https://www.fia.com/doc.pdf", dest, terms=TERMS_FIA_REGULATIONS, notes="Issue 5"
        )
    assert record.status == "cached"
    assert record.sidecar_terms_updated
    assert (read_sidecar(dest).licence, read_sidecar(dest).research_only) == ("LicenseRef-FIA-copyright", False)


def test_download_rejects_non_pdf(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>challenge</html>", headers={"content-type": "text/html"})

    dest = tmp_path / "doc.pdf"
    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        record = download_with_provenance(
            client, "https://www.fia.com/doc.pdf", dest, terms=TERMS_FIA_REGULATIONS, expect_pdf=True
        )
    assert record.status == "failed"
    assert not dest.exists()


def test_download_retries_transient_status(tmp_path: Path) -> None:
    statuses = iter([504, 429, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, content=b'{"ok": true}' if status == 200 else b"busy")

    dest = tmp_path / "osm.json"
    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        record = download_with_provenance(
            client, "https://overpass-api.de/api/interpreter?data=x", dest, terms=TERMS_OSM, attempts=4, backoff_s=0.0
        )
    assert record.status == "downloaded"
    assert record.attempt_statuses == [504, 429, 200]
    assert json.loads(dest.read_text(encoding="utf-8")) == {"ok": True}


def test_download_does_not_retry_permanent_errors(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, content=b"missing")

    with PoliteClient(min_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        record = download_with_provenance(
            client, "https://www.fia.com/missing.pdf", tmp_path / "m.pdf", terms=TERMS_FIA_REGULATIONS, attempts=3
        )
    assert record.status == "failed"
    assert calls["n"] == 1
