"""M1 CFD toolchain smoke tests: native Warp D2Q9 cavity, XLB in WSL2 and OpenFOAM ESI in Docker.

Spike code only (lane ``cfd``). Results go to ``validation/reports/spike_cfd_toolchain.json`` and the write-up to
``docs/audits/cfd_toolchain_smoke.md``. Heavy outputs live under ``ADTFS_DATA_ROOT/cfd/smoke`` with provenance sidecars.
"""

__all__: list[str] = []
