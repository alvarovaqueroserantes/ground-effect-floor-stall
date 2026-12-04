"""Evidence registry ``configs/provenance/circularity.yaml``: declaration, disjoint roles, 2D items, AC-gym roles.

Orchestrator decision D9 (2026-09-16) declares the circularity registry to be the dimension-tagged evidence registry of
ADR-0007. The structural checks read the raw YAML so that they stay independent of pack-contract migrations; one test
also validates the file with the contract loader.
"""

from __future__ import annotations

import copy
import fnmatch
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = ROOT / "configs" / "provenance" / "circularity.yaml"
VEHICLES_DIR = ROOT / "configs" / "vehicles"
EVALUATION_ROLES = frozenset({"validation", "plausibility"})
ALL_ROLES = frozenset({"prior", "validation", "plausibility", "labelled_circular", "scenario_only"})
LOOP_WIDTH_MARKER = "loop_width"
ACGYM_DATASET = "assettocorsagym_dallara_f317"
PRIOR_TRACKS = ("barcelona", "red_bull_ring")
HELD_OUT_TRACK = "monza"
RH_PRIOR_ITEM = "acgym_f317_ride_height_channels_brn_rbr_operator_development"
RH_VALIDATION_ITEM = "acgym_f317_ride_height_channels_mnz_validation"
_PACK_CONSUMER = re.compile(r"^pack:(?P<pack>\*|[a-z][a-z0-9_]*)\.(?P<name>\*|[a-z][a-z0-9_]*)$")

LoopWidthElements = Mapping[str, Mapping[str, frozenset[str]]]


@cache
def _registry_text() -> str:
    return REGISTRY_PATH.read_text(encoding="utf-8")


def registry_payload() -> dict[str, Any]:
    """Deep copy of the raw registry, safe to mutate."""
    payload: dict[str, Any] = yaml.safe_load(_registry_text())
    return copy.deepcopy(payload)


def _item(payload: Mapping[str, Any], item_id: str) -> dict[str, Any]:
    matches = [item for item in payload["items"] if item["item_id"] == item_id]
    assert len(matches) == 1, item_id
    item: dict[str, Any] = matches[0]
    return item


def _walk(node: object) -> Iterator[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


@cache
def loop_width_elements() -> LoopWidthElements:
    """Pack id -> loop-width element name -> KB fact ids, read from the raw vehicle-pack YAML files."""
    elements: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
    for path in sorted(VEHICLES_DIR.glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        pack_id = str(document.get("pack_id", path.stem))
        for node in _walk(document):
            name = node.get("name")
            if isinstance(name, str) and LOOP_WIDTH_MARKER in name:
                facts = frozenset(str(fact) for fact in node.get("kb_fact_ids") or ())
                elements[pack_id][name] = elements[pack_id].get(name, frozenset()) | facts
    return {pack: dict(names) for pack, names in elements.items()}


def two_d_loop_width_violations(payload: Mapping[str, Any], elements: LoopWidthElements) -> list[str]:
    """2D items that name, match by wildcard, or share KB facts with a loop-width parameter (ADR-0007 decision 2)."""
    violations: list[str] = []
    for item in payload["items"]:
        if item["dimension"] != "2D":
            continue
        for consumer in item["consumers"]:
            match = _PACK_CONSUMER.match(consumer)
            if match is None:
                continue
            pack_pattern, name_pattern = match.group("pack"), match.group("name")
            known = [
                name
                for pack_id, names in elements.items()
                if fnmatch.fnmatchcase(pack_id, pack_pattern)
                for name in names
                if fnmatch.fnmatchcase(name, name_pattern)
            ]
            if known or LOOP_WIDTH_MARKER in name_pattern or fnmatch.fnmatchcase("loop_width_gap", name_pattern):
                violations.append(f"{item['item_id']} consumer {consumer} reaches loop-width parameters {known}")
        facts = set(item.get("kb_fact_ids") or ())
        for pack_id, names in elements.items():
            for name, cited in names.items():
                if facts & cited:
                    violations.append(f"{pack_id}.{name} cites 2D facts {sorted(facts & cited)} of {item['item_id']}")
    return violations


def test_header_and_description_declare_the_evidence_registry() -> None:
    header = "\n".join(line for line in _registry_text().splitlines()[:12] if line.startswith("#"))
    assert "IS the evidence registry" in header
    assert "D9" in header
    assert "ADR-0007" in header
    assert "evidence_registry.yaml" in header
    assert registry_payload()["description"].startswith("Evidence registry")


def test_registry_validates_with_the_contract_loader() -> None:
    packs = pytest.importorskip("adtfs.core.packs")
    registry = packs.load_circularity_registry(REGISTRY_PATH)
    assert registry.role_conflicts() == []
    assert {item.item_id for item in registry.items} >= {RH_PRIOR_ITEM, RH_VALIDATION_ITEM}


def test_every_item_has_one_role_and_dimension_and_ground_tags() -> None:
    payload = registry_payload()
    ids = [item["item_id"] for item in payload["items"]]
    assert len(ids) == len(set(ids))
    for item in payload["items"]:
        assert isinstance(item["role"], str)
        assert item["role"] in ALL_ROLES, item["item_id"]
        assert item["dimension"] in {"2D", "3D", "full_scale", "not_applicable"}, item["item_id"]
        assert item["ground_condition"] in {"moving", "fixed", "unknown", "not_applicable"}, item["item_id"]


def test_prior_and_evaluation_roles_are_disjoint_per_dataset_subset() -> None:
    roles: dict[tuple[str, str], set[str]] = defaultdict(set)
    for item in registry_payload()["items"]:
        roles[(item["dataset_key"], item["subset_key"])].add(item["role"])
    conflicts = {key: found for key, found in roles.items() if "prior" in found and found & EVALUATION_ROLES}
    assert conflicts == {}
    for item in registry_payload()["items"]:
        if item["role"] in EVALUATION_ROLES:
            assert not any(_PACK_CONSUMER.match(consumer) for consumer in item["consumers"]), item["item_id"]


def test_no_2d_item_feeds_loop_width_parameters() -> None:
    payload = registry_payload()
    elements = loop_width_elements()
    assert any(item["dimension"] == "2D" for item in payload["items"])
    assert any(LOOP_WIDTH_MARKER in name for names in elements.values() for name in names)
    assert two_d_loop_width_violations(payload, elements) == []


@pytest.mark.parametrize(
    "consumer",
    [
        "pack:f2_2024.loop_width_gap",
        "pack:*.loop_width_area_ratio",
        "pack:*.*",
        "pack:f3_2025.*",
        "pack:gp2_f2_2018_ref.*",
    ],
)
def test_2d_loop_width_check_rejects_direct_and_wildcard_consumers(consumer: str) -> None:
    payload = registry_payload()
    two_d = next(item for item in payload["items"] if item["dimension"] == "2D")
    two_d["consumers"].append(consumer)
    assert two_d_loop_width_violations(payload, loop_width_elements())


def test_2d_loop_width_check_rejects_shared_kb_facts() -> None:
    payload = registry_payload()
    two_d = next(item for item in payload["items"] if item["dimension"] == "2D")
    fact = two_d["kb_fact_ids"][0]
    elements = {pack: dict(names) for pack, names in loop_width_elements().items()}
    pack_id = sorted(elements)[0]
    name = sorted(elements[pack_id])[0]
    elements[pack_id][name] = elements[pack_id][name] | {fact}
    assert two_d_loop_width_violations(payload, elements)


def test_acgym_prior_items_use_brn_rbr_and_evaluation_items_use_mnz_only() -> None:
    acgym = [item for item in registry_payload()["items"] if item["dataset_key"] == ACGYM_DATASET]
    priors = [item for item in acgym if item["role"] == "prior"]
    evaluations = [item for item in acgym if item["role"] in EVALUATION_ROLES]
    assert {item["role"] for item in acgym} <= {"prior", "validation"}
    assert len(priors) >= 2
    assert len(evaluations) >= 2
    for item in priors:
        assert HELD_OUT_TRACK not in item["subset_key"], item["item_id"]
        assert all(track in item["subset_key"] for track in PRIOR_TRACKS), item["item_id"]
    for item in evaluations:
        assert HELD_OUT_TRACK in item["subset_key"], item["item_id"]
        assert not any(track in item["subset_key"] for track in PRIOR_TRACKS), item["item_id"]
    for item in acgym:
        assert not any(_PACK_CONSUMER.match(consumer) for consumer in item["consumers"]), item["item_id"]


def test_acgym_ride_height_items_are_datum_free_and_scoped() -> None:
    payload = registry_payload()
    development = _item(payload, RH_PRIOR_ITEM)
    validation = _item(payload, RH_VALIDATION_ITEM)
    assert development["role"] == "prior"
    assert validation["role"] == "validation"
    assert "datum-free" in development["subset_key"].replace("_", "-")
    assert "residual_after_geometric_map" in validation["subset_key"]
    assert all(consumer.startswith("doc:") for consumer in development["consumers"])
    assert all(consumer.startswith("gate:G4") for consumer in validation["consumers"])
    notes = validation["notes"].lower()
    assert "correlated evidence" in notes
    assert "datum unknown" in notes
    assert "never evidence for f2/f3 packs" in notes
    assert "never stall" in development["notes"].lower()
    restriction = next(r for r in payload["scope_restrictions"] if r["restriction_id"] == "acgym_not_in_vehicle_packs")
    assert restriction["allowed_packs"] == []
    assert {"groundtruth-12", "groundtruth-13"} <= set(restriction["kb_fact_ids"])


def test_stale_acgym_channel_claims_are_gone() -> None:
    for item in registry_payload()["items"]:
        text = f"{item['description']} {item.get('notes', '')}".lower()
        assert "no ride-height channel exists" not in text, item["item_id"]
        assert "damper pots" not in text, item["item_id"]
