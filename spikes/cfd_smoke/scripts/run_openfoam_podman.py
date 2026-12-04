"""Run the OpenFOAM cavity smoke test with Podman, preserving the historical Docker evidence."""

from __future__ import annotations

from run_openfoam_docker import main

if __name__ == "__main__":
    raise SystemExit(main("podman"))
