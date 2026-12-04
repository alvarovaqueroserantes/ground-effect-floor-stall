"""Pickle-free, allowlisted HTTP cache configuration for FastF1 3.8.3.

FastF1's default cache (``fastf1.req.Cache``) has two stages:

* stage 1, a requests-cache SQLite database whose default serializer is ``pickle``;
* stage 2, parsed API objects written with ``pickle.dump`` and read back with ``pickle.load`` (``*.ff1pkl``).

AD-TFS never deserializes pickle files (CLAUDE.md, lane rules), so :func:`configure_cache`:

1. keeps the stage-1 HTTP cache but stores responses with requests-cache's JSON serializer (bodies base64, lossless);
2. disables stage 2 completely: ``Cache.ci_mode(True)`` makes FastF1 skip reading ``*.ff1pkl`` files and
   ``Cache._write_cache`` is replaced by a no-op so none are ever written;
3. routes every request through a host allowlist taken from ``docs/data_sources.md``. FastF1 silently falls back to a
   live-timing mirror (``livetiming-mirror.fastf1.dev``) that is not on the allowlist; such requests raise
   :class:`HostNotAllowedError` and are recorded in the :data:`LEDGER`.

FastF1's own rate limiter (at least 0.25 s between requests and at most 500 calls per hour, KB ``telemetry-15``) is
inherited unchanged because the guarded sessions subclass FastF1's rate-limited session classes.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
from fastf1.req import Cache, _CachedSessionWithRateLimiting, _SessionWithRateLimiting

ALLOWED_HOSTS: frozenset[str] = frozenset({"livetiming.formula1.com", "api.jolpi.ca", "raw.githubusercontent.com"})
"""Hosts FastF1 may contact (subset of the docs/data_sources.md allowlist actually used by FastF1)."""

ALLOWED_PATH_PREFIXES: dict[str, tuple[str, ...]] = {"raw.githubusercontent.com": ("/theOehrly/f1schedule/",)}
"""Per-host path restrictions: on raw.githubusercontent.com FastF1 may only read its event-schedule repository, the
source registered in docs/data_sources.md ("FastF1 event-schedule data")."""

HTTP_CACHE_NAME = "fastf1_http_cache_json"
HTTP_CACHE_EXPIRY = dt.timedelta(hours=12)


class HostNotAllowedError(requests.exceptions.RequestException):
    """Raised when FastF1 tries to contact a host outside the AD-TFS download allowlist."""


@dataclass
class RequestLedger:
    """Counts of HTTP activity, used for rate-limit accounting and provenance."""

    network_requests: int = 0
    cache_hits: int = 0
    cache_miss_probes: int = 0
    blocked_urls: list[str] = field(default_factory=list)
    status_counts: Counter[int] = field(default_factory=Counter)
    host_counts: Counter[str] = field(default_factory=Counter)
    fetched_utc: dict[str, str] = field(default_factory=dict)

    def record(self, url: str, response: requests.Response, *, only_if_cached: bool = False) -> None:
        """Classify one response as a network request, a cache hit or a cache-only probe that missed (HTTP 504)."""
        from_cache = bool(getattr(response, "from_cache", False))
        if only_if_cached and int(response.status_code) == 504:
            self.cache_miss_probes += 1
            self.host_counts[urlsplit(url).hostname or ""] += 1
            return
        if from_cache:
            self.cache_hits += 1
            created = getattr(response, "created_at", None)
            if isinstance(created, dt.datetime):
                stamp = created if created.tzinfo is not None else created.replace(tzinfo=dt.UTC)
                self.fetched_utc.setdefault(url, stamp.astimezone(dt.UTC).isoformat())
        else:
            self.network_requests += 1
            self.fetched_utc[url] = dt.datetime.now(dt.UTC).isoformat()
        self.status_counts[int(response.status_code)] += 1
        self.host_counts[urlsplit(url).hostname or ""] += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "network_requests": self.network_requests,
            "cache_hits": self.cache_hits,
            "cache_miss_probes": self.cache_miss_probes,
            "blocked_urls": list(self.blocked_urls),
            "status_counts": {str(k): v for k, v in sorted(self.status_counts.items())},
            "host_counts": dict(sorted(self.host_counts.items())),
        }

    def reset(self) -> None:
        self.network_requests = 0
        self.cache_hits = 0
        self.cache_miss_probes = 0
        self.blocked_urls.clear()
        self.status_counts.clear()
        self.host_counts.clear()
        self.fetched_utc.clear()


LEDGER = RequestLedger()


def check_host(url: str, ledger: RequestLedger = LEDGER) -> None:
    """Raise :class:`HostNotAllowedError` unless ``url`` points to an allowlisted host (and allowed path prefix)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if host not in ALLOWED_HOSTS:
        ledger.blocked_urls.append(url)
        raise HostNotAllowedError(f"host {host!r} is not in the AD-TFS download allowlist: {url}")
    prefixes = ALLOWED_PATH_PREFIXES.get(host)
    if prefixes is not None and not parts.path.startswith(prefixes):
        ledger.blocked_urls.append(url)
        raise HostNotAllowedError(f"path {parts.path!r} on {host!r} is not in the AD-TFS download allowlist: {url}")


class _AllowlistMixin:
    """Checks the host before any cache lookup or network access and records the outcome."""

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        check_host(url)
        response: requests.Response = super().send(request, **kwargs)  # type: ignore[misc]
        probe = "only-if-cached" in str(request.headers.get("Cache-Control", "")) or bool(kwargs.get("only_if_cached"))
        LEDGER.record(url, response, only_if_cached=probe)
        return response


class GuardedCachedSession(_AllowlistMixin, _CachedSessionWithRateLimiting):
    """FastF1's rate-limited cached session with a host allowlist."""


class GuardedSession(_AllowlistMixin, _SessionWithRateLimiting):
    """FastF1's rate-limited uncached session with a host allowlist."""


def _no_pickle_write(*_args: Any, **_kwargs: Any) -> None:
    """Replacement for ``Cache._write_cache``: stage-2 pickles are never written."""


def configure_cache(cache_dir: Path) -> Path:
    """Enable the pickle-free, allowlisted FastF1 cache in ``cache_dir`` and return the HTTP cache database path."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    Cache.enable_cache(str(cache_dir), use_requests_cache=False)
    db_base = cache_dir / HTTP_CACHE_NAME
    Cache._requests_session_cached = GuardedCachedSession(
        cache_name=str(db_base),
        backend="sqlite",
        serializer="json",
        allowable_methods=("GET", "POST"),
        expire_after=HTTP_CACHE_EXPIRY,
        cache_control=True,
        stale_if_error=True,
        filter_fn=Cache._custom_cache_filter,
    )
    Cache._requests_session = GuardedSession()
    Cache.ci_mode(True)
    Cache._write_cache = staticmethod(_no_pickle_write)  # type: ignore[method-assign,assignment]
    return db_base.with_suffix(".sqlite")


def count_pickle_files(cache_dir: Path) -> int:
    """Number of FastF1 stage-2 pickle files under ``cache_dir`` (expected to stay 0)."""
    return sum(1 for _ in cache_dir.rglob("*.ff1pkl"))
