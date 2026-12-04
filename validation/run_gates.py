"""Local gate runner: the project's authoritative local CI.

Remote CI is supplementary and runs only after an explicit push or manual dispatch; this runner never pushes.

Usage: ``uv run python -m validation.run_gates --milestone 0``
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    # Keep the documented file-path invocation working as well as ``-m``.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.gates import g0_env, g1_audit
from validation.gates.base import GateReport, write_report

GATES: dict[int, list[tuple[str, Callable[[], GateReport]]]] = {
    0: [("g0_env", g0_env.run)],
    1: [("g1_audit", g1_audit.run)],
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milestone", type=int, required=True, help="milestone number whose gates to run")
    args = parser.parse_args(argv)
    gates = GATES.get(args.milestone)
    if not gates:
        print(f"no gates registered for milestone {args.milestone}", file=sys.stderr)
        return 2
    all_passed = True
    for name, gate in gates:
        report = gate()
        path = write_report(report, name)
        all_passed &= report.passed
        print(f"[{'PASS' if report.passed else 'FAIL'}] {report.gate} -> {path}")
        for check in report.checks:
            print(f"   {'ok ' if check.passed else 'BAD'} {check.id}: {check.detail}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
