"""Shared, cached loaders for the vehicle-pack, scenario and provenance-registry tests.

The repository configs are read-only inputs: cached objects are frozen pydantic models, and tests that need to mutate
a config take a deep-copied raw payload from the ``*_payload`` helpers.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from adtfs.contracts.vehicle import VehiclePack
from adtfs.core.packs import (
    CIRCULARITY_RELATIVE_PATH,
    SCENARIOS_RELATIVE_DIR,
    VEHICLES_RELATIVE_DIR,
    CircularityRegistry,
    KnowledgeBaseIndex,
    MonteCarloSettings,
    RegulationAuditStore,
    ScenarioConfig,
    load_circularity_registry,
    load_kb_index,
    load_scenario,
    load_vehicle_pack,
    read_yaml,
    repo_root,
)

ROOT: Path = repo_root()
PACK_IDS: tuple[str, ...] = ("f1_2022", "f1_2023plus", "f2_2024", "f3_2025", "gp2_f2_2018_ref")
PRIMARY_PACK_IDS: tuple[str, ...] = ("f2_2024", "f3_2025")
F1_PACK_IDS: tuple[str, ...] = ("f1_2022", "f1_2023plus")
STALL_PACK_IDS: tuple[str, ...] = ("f1_2022", "f1_2023plus", "f2_2024", "f3_2025")
SCENARIO_IDS: tuple[str, ...] = ("null_floor", "stall_16_22mm")
REGULATION_AUDIT_REPORT: Path = ROOT / "validation" / "reports" / "audit_regs_results_dem.json"
FAST_MC: MonteCarloSettings = MonteCarloSettings(draws=40_000)
"""Monte Carlo settings for unit tests (the committed report uses the module default)."""

RENAMED_PACK_CONSUMERS: Mapping[str, str] = MappingProxyType(
    {
        "pack:f1_2022.stall_threshold_gap_height": "pack:f1_2022.stall_threshold_gap_margin",
        "pack:f1_2023plus.stall_threshold_gap_height": "pack:f1_2023plus.stall_threshold_gap_margin",
        "pack:*.stall_threshold_gap_height": "pack:*.stall_threshold_gap_margin",
        "pack:*.stall_threshold_area_ratio": "pack:*.stall_threshold_area_ratio_margin",
    }
)
"""Consumer renames that follow the D7 threshold margins (packs lane, M1 close-out); a no-op once
``configs/provenance/circularity.yaml`` carries them."""


def pack_path(pack_id: str) -> Path:
    """Path of a vehicle pack YAML file."""
    return ROOT / VEHICLES_RELATIVE_DIR / f"{pack_id}.yaml"


def scenario_path(scenario_id: str) -> Path:
    """Path of a scenario YAML file."""
    return ROOT / SCENARIOS_RELATIVE_DIR / f"{scenario_id}.yaml"


@cache
def kb() -> KnowledgeBaseIndex:
    """Parsed knowledge base."""
    return load_kb_index()


@cache
def packs() -> Mapping[str, VehiclePack]:
    """Every vehicle pack of the repository, keyed by pack id."""
    return MappingProxyType(
        {path.stem: load_vehicle_pack(path) for path in sorted(pack_path("x").parent.glob("*.yaml"))}
    )


@cache
def scenarios() -> Mapping[str, ScenarioConfig]:
    """Every scenario config of the repository, keyed by scenario id."""
    directory = scenario_path("x").parent
    return MappingProxyType({path.stem: load_scenario(path) for path in sorted(directory.glob("*.yaml"))})


@cache
def circularity() -> CircularityRegistry:
    """The circularity registry."""
    return load_circularity_registry()


def audits() -> RegulationAuditStore:
    """Fresh regulation audit store rooted at the repository."""
    return RegulationAuditStore(ROOT)


def pack_payload(pack_id: str) -> dict[str, Any]:
    """Deep copy of a pack's raw YAML payload, for mutation in negative tests."""
    return copy.deepcopy(read_yaml(pack_path(pack_id)))


def scenario_payload(scenario_id: str) -> dict[str, Any]:
    """Deep copy of a scenario's raw YAML payload."""
    return copy.deepcopy(read_yaml(scenario_path(scenario_id)))


def circularity_payload() -> dict[str, Any]:
    """Deep copy of the circularity registry's raw YAML payload."""
    return copy.deepcopy(read_yaml(ROOT / CIRCULARITY_RELATIVE_PATH))


def current_circularity_payload() -> dict[str, Any]:
    """Circularity payload with :data:`RENAMED_PACK_CONSUMERS` applied, for tests of the cross-check logic that must not
    depend on when the evidence registry picks up the renamed threshold parameters."""
    payload = circularity_payload()
    for item in payload["items"]:
        item["consumers"] = [RENAMED_PACK_CONSUMERS.get(consumer, consumer) for consumer in item["consumers"]]
    return payload


@cache
def current_circularity() -> CircularityRegistry:
    """The circularity registry with :data:`RENAMED_PACK_CONSUMERS` applied."""
    return CircularityRegistry.model_validate(current_circularity_payload())


def pack_parameter_payload(payload: dict[str, Any], group: str, name: str) -> dict[str, Any]:
    """The raw parameter ``name`` of ``group`` (``plank`` means the plank parameters) inside a pack payload."""
    entries = payload["plank"]["parameters"] if group == "plank" else payload[group]
    return find_entry(entries, "name", name)


def find_entry(entries: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
    """Return the dict in ``entries`` whose ``key`` equals ``value`` (``KeyError`` when absent)."""
    for entry in entries:
        if entry.get(key) == value:
            return entry
    raise KeyError(f"no entry with {key}={value!r}")
