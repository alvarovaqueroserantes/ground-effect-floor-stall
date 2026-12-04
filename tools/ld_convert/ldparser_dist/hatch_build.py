"""Hatchling build hook: fetch gotzl/ldparser (GPL-3.0) at a pinned commit and verify its SHA-256.

Upstream (https://github.com/gotzl/ldparser) is a single module without packaging metadata, so uv cannot install it
directly. This hook downloads ``ldparser.py`` and ``LICENSE`` from ``raw.githubusercontent.com`` at the pinned commit,
checks both digests and places them in the wheel. No ldparser code is stored in this repository.

For an offline build, set ``LD_CONVERT_LDPARSER_SOURCE`` to a directory holding the same two files; the digests are
still enforced.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

UPSTREAM_REPO = "gotzl/ldparser"
UPSTREAM_COMMIT = "57935b7d7b15cce2532a593afba66728dc0927fe"  # master, 2026-02-22 ("handle special dtype combination")
PINNED_SHA256 = {
    "ldparser.py": "df453e0b74309bc425f92e659f7d9bedc99a74496bbe961b2c279817961f56d5",
    "LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",  # GNU GPL v3 text
}
_TIMEOUT_S = 60.0
_OFFLINE_ENV = "LD_CONVERT_LDPARSER_SOURCE"


def _fetch(name: str) -> bytes:
    offline = os.environ.get(_OFFLINE_ENV)
    if offline:
        return (Path(offline) / name).read_bytes()
    url = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/{name}"
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response:
        payload: bytes = response.read()
    return payload


class LdparserFetchHook(BuildHookInterface):  # type: ignore[type-arg]
    """Place the pinned, digest-verified upstream module into the wheel."""

    _workdir: Path | None = None

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return
        self._workdir = Path(tempfile.mkdtemp(prefix="gotzl-ldparser-"))
        for name, expected in PINNED_SHA256.items():
            payload = _fetch(name)
            digest = hashlib.sha256(payload).hexdigest()
            if digest != expected:
                msg = f"{name} at {UPSTREAM_REPO}@{UPSTREAM_COMMIT} has SHA-256 {digest}, expected {expected}"
                raise RuntimeError(msg)
            (self._workdir / name).write_bytes(payload)
        build_data["force_include"][str(self._workdir / "ldparser.py")] = "ldparser.py"
        build_data["extra_metadata"][str(self._workdir / "LICENSE")] = "ldparser-LICENSE"
        build_data["pure_python"] = True
        build_data["tag"] = "py3-none-any"

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None
