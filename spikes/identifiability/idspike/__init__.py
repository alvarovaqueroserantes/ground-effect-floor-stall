"""Identifiability spikes for AD-TFS PRISM-ROM milestone M1.

Two CPU prototypes, both on synthetic data only:

* ``floor_models`` / ``excitation`` / ``recovery``: model-class recovery for the hybrid floor-attachment state
  (lag-only Goman-Khrabrov-like, relay + convective lag + in-band intrinsic hazard, spanwise Preisach bank + lag) at
  T2-like and T1-like observation tiers (``docs/equations.md`` section 5, gate G6 context).
* ``track`` / ``localization``: GPS-free localization on a synthetic closed circuit with wheel-speed odometry, a lap
  beacon and lateral-acceleration curvature map-matching (``docs/equations.md`` section 1, gate G2 context).

Spike code is exploratory and lives outside ``src/adtfs``; nothing here is a frozen contract.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
