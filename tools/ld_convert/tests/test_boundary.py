"""Tool-side guard: the proprietary adtfs package must never import the GPL tool or ldparser (AST scan, no import).

The authoritative guard runs in the main environment: ``tests/unit/boundary/test_gpl_boundary.py`` scans every tree that
runs there (src, tests, spikes, benchmarks, validation and the other tools), including dynamic imports, and checks the
installed distributions. This copy keeps the check visible from inside the GPL environment.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FORBIDDEN = frozenset({"ldparser", "ld_convert"})
DYNAMIC_IMPORTERS = frozenset({"import_module", "__import__", "run_module"})


def imports_gpl_module(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in FORBIDDEN for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] in FORBIDDEN:
            return True
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            first = node.args[0]
            if (
                name in DYNAMIC_IMPORTERS
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.split(".")[0] in FORBIDDEN
            ):
                return True
    return False


def test_scanner_catches_comma_and_dynamic_imports() -> None:
    assert imports_gpl_module("import os, ldparser")
    assert imports_gpl_module("import importlib\nimportlib.import_module('ld_convert.cli')")
    assert not imports_gpl_module("x = 'import ldparser'")


def test_adtfs_never_imports_gpl_converter() -> None:
    sources = sorted((REPO_ROOT / "src" / "adtfs").rglob("*.py"))
    assert sources, "src/adtfs not found; the guard would be vacuous"
    offenders = [str(p.relative_to(REPO_ROOT)) for p in sources if imports_gpl_module(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_main_project_does_not_depend_on_gpl_converter() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = " ".join(project["project"]["dependencies"]).lower()
    groups = " ".join(" ".join(v) for v in project.get("dependency-groups", {}).values()).lower()
    for name in ("ldparser", "ld-convert", "ld_convert"):
        assert name not in dependencies
        assert name not in groups


def test_no_ldparser_source_is_vendored_in_this_tool() -> None:
    tool_root = Path(__file__).resolve().parents[1]
    tracked = [p for p in tool_root.rglob("ldparser.py") if ".venv" not in p.parts]
    assert tracked == []
