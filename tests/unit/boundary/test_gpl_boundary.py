"""Main-environment guard of the GPL boundary around ``tools/ld_convert`` (licence register Q4, section 2.4).

``tools/ld_convert`` is a GPL-3.0-only converter that imports ldparser and runs only as an external process from its own
uv environment. Nothing that runs in the main environment may import it: this test scans every Python file under
``src/``, ``tests/``, ``spikes/``, ``benchmarks/``, ``validation/`` and the other ``tools/`` projects with the AST
(so ``import os, ldparser``, ``importlib.import_module("ldparser")`` and ``__import__("ld_convert")`` are caught), and
checks that neither module is importable or installed in the running environment.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
import site
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FORBIDDEN_MODULES = frozenset({"ldparser", "ld_convert"})
FORBIDDEN_DISTRIBUTIONS = frozenset({"gotzl-ldparser", "adtfs-ld-convert"})
SCANNED_ROOTS = ("src", "tests", "spikes", "benchmarks", "validation", "tools")
GPL_TOOL = Path("tools") / "ld_convert"
SKIPPED_PARTS = frozenset(
    {".venv", "venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache", "node_modules"}
)
DYNAMIC_IMPORTERS = frozenset({"import_module", "__import__", "run_module", "find_loader"})


def _top_level(name: str) -> str:
    return name.split(".", 1)[0]


def forbidden_imports(source: str, filename: str = "<source>") -> list[str]:
    """Import statements and dynamic imports of ldparser or ld_convert in ``source`` (as ``line: statement``)."""
    tree = ast.parse(source, filename=filename)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(
                f"{node.lineno}: import {alias.name}"
                for alias in node.names
                if _top_level(alias.name) in FORBIDDEN_MODULES
            )
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and _top_level(node.module) in FORBIDDEN_MODULES:
                hits.append(f"{node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if name not in DYNAMIC_IMPORTERS or not node.args:
                continue
            first = node.args[0]
            literal = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
            if literal is not None and _top_level(literal) in FORBIDDEN_MODULES:
                hits.append(f"{node.lineno}: {name}({literal!r})")
    return hits


def main_environment_sources(root: Path = REPO_ROOT) -> Iterator[Path]:
    """Python files that run in, or are imported by, the main environment (everything except the GPL tool)."""
    for top in SCANNED_ROOTS:
        base = root / top
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            relative = path.relative_to(root)
            if SKIPPED_PARTS & set(relative.parts):
                continue
            if relative.parts[: len(GPL_TOOL.parts)] == GPL_TOOL.parts:
                continue
            yield path


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import ldparser", 1),
        ("import os, ldparser", 1),
        ("import ldparser as reader", 1),
        ("from ld_convert.audit import run_audit", 1),
        ("from ld_convert import cli", 1),
        ("import importlib\nimportlib.import_module('ldparser')", 1),
        ("from importlib import import_module\nimport_module('ld_convert.hf_dataset')", 1),
        ("__import__('ld_convert')", 1),
        ("import runpy\nrunpy.run_module('ld_convert')", 1),
        ("import ldparser_compat\nfrom . import ldparser\nx = 'import ldparser'", 0),
        ("import subprocess\nsubprocess.run(['uv', 'run', '--project', 'tools/ld_convert', 'ld-convert'])", 0),
    ],
)
def test_scanner_detects_static_and_dynamic_imports(source: str, expected: int) -> None:
    assert len(forbidden_imports(source)) == expected


def test_scan_covers_the_main_environment_trees() -> None:
    files = list(main_environment_sources())
    tops = {path.relative_to(REPO_ROOT).parts[0] for path in files}
    assert {"src", "tests", "validation"} <= tops
    assert Path(__file__).resolve() in {path.resolve() for path in files}
    assert not any(path.relative_to(REPO_ROOT).parts[:2] == GPL_TOOL.parts for path in files)


def test_no_main_environment_source_imports_the_gpl_converter() -> None:
    offenders: dict[str, list[str]] = {}
    for path in main_environment_sources():
        hits = forbidden_imports(path.read_text(encoding="utf-8"), filename=str(path))
        if hits:
            offenders[path.relative_to(REPO_ROOT).as_posix()] = hits
    assert offenders == {}


def test_gpl_modules_are_not_importable_or_installed_in_this_environment() -> None:
    for module in sorted(FORBIDDEN_MODULES):
        assert importlib.util.find_spec(module) is None, module
    installed = {(dist.metadata["Name"] or "").lower() for dist in importlib.metadata.distributions()}
    assert installed.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    for directory in {*site.getsitepackages(), site.getusersitepackages()}:
        for pth in sorted(Path(directory).glob("*.pth")) if Path(directory).is_dir() else []:
            text = pth.read_text(encoding="utf-8", errors="replace").lower()
            assert "ld_convert" not in text
            assert "ldparser" not in text


def test_main_project_and_lock_do_not_depend_on_the_gpl_converter() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = [*project["project"].get("dependencies", [])]
    for group in project.get("dependency-groups", {}).values():
        declared.extend(item for item in group if isinstance(item, str))
    for extra in project["project"].get("optional-dependencies", {}).values():
        declared.extend(extra)
    lowered = " ".join(declared).lower()
    for name in ("ldparser", "ld-convert", "ld_convert"):
        assert name not in lowered
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {str(package.get("name", "")).lower() for package in lock.get("package", [])}
    assert locked.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    assert not any("ld_convert" in str(package.get("source", "")) for package in lock.get("package", []))


def test_importing_every_adtfs_module_loads_no_gpl_module() -> None:
    probe = (
        "import importlib, json, pkgutil, sys\n"
        "import adtfs\n"
        "errors = {}\n"
        "for info in pkgutil.walk_packages(adtfs.__path__, 'adtfs.'):\n"
        "    try:\n"
        "        importlib.import_module(info.name)\n"
        "    except Exception as exc:\n"
        "        errors[info.name] = type(exc).__name__\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('ldparser', 'ld_convert'))\n"
        "print(json.dumps({'loaded': loaded, 'errors': errors}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, cwd=REPO_ROOT, timeout=300
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result["loaded"] == []
