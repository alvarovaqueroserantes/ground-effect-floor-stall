"""JSON round trips of every exported contract and conformance of sample payloads to the exported JSON schemas."""

from __future__ import annotations

import json
from typing import Any

import pytest
from contract_factories import examples
from pydantic import BaseModel

from adtfs.contracts.export import EXPORTED_MODELS, default_contracts_dir

CASES = examples()


def test_every_exported_model_has_a_round_trip_case() -> None:
    covered = {model.__name__ for model, _ in CASES.values()}
    assert covered == {model.__name__ for model in EXPORTED_MODELS}


@pytest.mark.parametrize("case", sorted(CASES))
def test_json_round_trip_is_lossless(case: str) -> None:
    model, payload = CASES[case]
    instance: BaseModel = model.model_validate(payload)
    as_json = instance.model_dump_json()
    assert model.model_validate_json(as_json) == instance
    assert model.model_validate(json.loads(as_json)) == instance
    assert model.model_validate(instance.model_dump()) == instance
    # serialization is stable: dumping the re-parsed instance reproduces the same bytes
    assert model.model_validate_json(as_json).model_dump_json() == as_json


@pytest.mark.parametrize("case", sorted(CASES))
def test_payloads_conform_to_exported_json_schemas(case: str) -> None:
    jsonschema: Any = pytest.importorskip("jsonschema")
    model, payload = CASES[case]
    schema_path = default_contracts_dir() / "schemas" / f"{model.__name__}.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    instance = model.model_validate(payload)
    errors = sorted(validator.iter_errors(instance.model_dump(mode="json")), key=lambda error: list(error.path))
    assert not errors, [f"{list(error.path)}: {error.message}" for error in errors]


def test_schema_rejects_an_extra_property() -> None:
    jsonschema: Any = pytest.importorskip("jsonschema")
    model, payload = CASES["ModelSpec"]
    schema = json.loads((default_contracts_dir() / "schemas" / "ModelSpec.schema.json").read_text(encoding="utf-8"))
    document = model.model_validate(payload).model_dump(mode="json") | {"unexpected": 1}
    assert not jsonschema.Draft202012Validator(schema).is_valid(document)
