"""Cross-cutting contract conventions: frozen/forbid config, documented fields, versions, enums and KB citations."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from contract_factories import model_spec_payload
from pydantic import ValidationError

from adtfs import contracts
from adtfs.contracts import (
    CONTRACT_VERSION,
    ChannelProfile,
    ContractDocument,
    ContractModel,
    DataTier,
    Datum,
    EventClass,
    EvidenceGrade,
    FloorMode,
    FloorRegion,
    GroundCondition,
    ModelSpec,
    ParameterStatus,
    ProvenanceClass,
    is_compatible_contract_version,
)
from adtfs.contracts.base import KB_TOPICS, parse_semver
from adtfs.contracts.export import EXPORTED_MODELS

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACTS_SRC = REPO_ROOT / "src" / "adtfs" / "contracts"
KNOWLEDGE_BASE = REPO_ROOT / "docs" / "knowledge_base.md"


def _all_contract_models() -> list[type[ContractModel]]:
    found: list[type[ContractModel]] = []
    pending: list[type[ContractModel]] = [ContractModel]
    while pending:
        cls = pending.pop()
        for sub in cls.__subclasses__():
            if sub.__module__.startswith("adtfs.contracts") and sub not in found:
                found.append(sub)
                pending.append(sub)
    return sorted(found, key=lambda cls: cls.__name__)


MODELS = _all_contract_models()


def test_contract_model_discovery_is_not_empty() -> None:
    names = {model.__name__ for model in MODELS}
    assert {"VehiclePack", "ParameterSpec", "Normal", "StreamOutput", "ParetoReport"} <= names
    assert len(MODELS) >= 60


@pytest.mark.parametrize("model", MODELS, ids=lambda model: model.__name__)
def test_models_are_frozen_forbid_extra_and_documented(model: type[ContractModel]) -> None:
    assert model.model_config.get("extra") == "forbid"
    assert model.model_config.get("frozen") is True
    assert model.model_config.get("allow_inf_nan") is False
    assert model.CONTRACT_VERSION == CONTRACT_VERSION
    assert model.__doc__
    assert model.__doc__.strip()
    undocumented = [name for name, field in model.model_fields.items() if not (field.description or "").strip()]
    assert not undocumented, f"{model.__name__} fields without description: {undocumented}"


def test_exported_documents_carry_the_contract_version() -> None:
    for model in EXPORTED_MODELS:
        if issubclass(model, ContractDocument):
            assert model.model_fields["contract_version"].default == CONTRACT_VERSION
    documents = {
        model.__name__ for model in MODELS if issubclass(model, ContractDocument) and model is not ContractDocument
    }
    exported = {model.__name__ for model in EXPORTED_MODELS}
    assert documents <= exported, f"documents missing from the export: {sorted(documents - exported)}"


def test_contract_version_compatibility() -> None:
    major, minor, patch = parse_semver(CONTRACT_VERSION)
    assert is_compatible_contract_version(CONTRACT_VERSION)
    assert not is_compatible_contract_version(f"{major + 1}.0.0")
    assert not is_compatible_contract_version(f"{major}.{minor}.{patch + 1}")
    assert not is_compatible_contract_version("1.0")
    assert not is_compatible_contract_version("v1.0.0")
    with pytest.raises(ValidationError, match="contract_version"):
        ModelSpec.model_validate(model_spec_payload() | {"contract_version": f"{major}.{minor}.{patch + 1}"})
    with pytest.raises(ValidationError, match="contract_version"):
        ModelSpec.model_validate(model_spec_payload() | {"contract_version": f"{major + 1}.0.0"})
    assert ModelSpec.model_validate(model_spec_payload()).contract_version == CONTRACT_VERSION


def test_frozen_and_extra_forbidden_at_runtime() -> None:
    spec = ModelSpec.model_validate(model_spec_payload())
    with pytest.raises(ValidationError):
        spec.model_id = "changed"
    with pytest.raises(ValidationError, match="Extra inputs"):
        ModelSpec.model_validate(model_spec_payload() | {"stall_threshold_m": 0.01})


def test_brief_enumerations_are_exact() -> None:
    assert [grade.value for grade in EvidenceGrade] == ["A", "B", "C", "D"]
    assert [tier.value for tier in DataTier] == ["T0", "T1", "T2"]
    assert [datum.value for datum in Datum] == ["reference_plane", "plank_bottom"]
    assert [item.value for item in ProvenanceClass] == [
        "regulation",
        "official_spec",
        "measured",
        "simulator",
        "cfd_moving_ground",
        "cfd_fixed_ground",
        "wind_tunnel_moving_ground",
        "wind_tunnel_fixed_ground",
        "literature_estimate",
        "placeholder",
    ]
    assert [item.value for item in ParameterStatus] == [
        "fixed_by_regulation",
        "official",
        "estimated",
        "calibrated",
        "placeholder",
    ]
    assert [item.value for item in FloorRegion] == ["L", "R", "F"]
    assert [item.value for item in FloorMode] == ["A", "S"]
    assert [item.value for item in ChannelProfile] == [
        "fastf1_native",
        "openf1",
        "marelli_wintax",
        "motec_csv",
        "acgym_ld",
    ]
    assert [item.value for item in EventClass] == [
        "kerb",
        "bump",
        "vertical_compression",
        "braking_dive",
        "roll",
        "aero_squat",
        "grounding_coupled",
        "porpoising_p1",
        "porpoising_p2",
        "unexplained",
    ]
    assert ProvenanceClass.CFD_FIXED_GROUND.ground_condition == "fixed"
    assert ProvenanceClass.WIND_TUNNEL_MOVING_GROUND.ground_condition is GroundCondition.MOVING
    assert ProvenanceClass.REGULATION.ground_condition is None
    assert ProvenanceClass.REGULATION.allowed_ground_conditions == {GroundCondition.NOT_APPLICABLE}
    assert [item.value for item in GroundCondition] == ["moving", "fixed", "unknown", "not_applicable"]


def test_public_api_exports_resolve() -> None:
    missing = [name for name in contracts.__all__ if not hasattr(contracts, name)]
    assert not missing


def _kb_verdicts() -> dict[str, str]:
    text = KNOWLEDGE_BASE.read_text(encoding="utf-8")
    return {
        match.group(1): match.group(2) for match in re.finditer(r"^- `([a-z-]+-\d{2,3})` \[([A-Za-z]+)", text, re.M)
    }


def test_kb_topic_allowlist_matches_the_knowledge_base() -> None:
    topics = {fact_id.rsplit("-", 1)[0] for fact_id in _kb_verdicts()}
    assert topics == set(KB_TOPICS)


def test_kb_fact_ids_cited_in_contracts_exist_and_are_not_refuted() -> None:
    verdicts = _kb_verdicts()
    pattern = re.compile(r"\b(?:" + "|".join(KB_TOPICS) + r")-\d{2,3}\b")
    sources = sorted(CONTRACTS_SRC.glob("*.py")) + sorted(Path(__file__).parent.glob("*.py"))
    cited: dict[str, set[str]] = {}
    for path in sources:
        for fact_id in pattern.findall(path.read_text(encoding="utf-8")):
            cited.setdefault(fact_id, set()).add(path.name)
    assert cited, "the contracts must cite knowledge-base fact ids"
    unknown = {fact_id: files for fact_id, files in cited.items() if fact_id not in verdicts}
    assert not unknown, f"cited fact ids missing from docs/knowledge_base.md: {unknown}"
    refuted = [fact_id for fact_id in cited if verdicts[fact_id].upper() == "REFUTED"]
    assert not refuted
