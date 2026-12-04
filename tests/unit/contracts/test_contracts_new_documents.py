"""Contracts added in 1.1.0: localization posterior, provenance record, scenario config, registries, reserved stubs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from contract_factories import (
    circularity_payload,
    deep,
    ingest_provenance_payload,
    kb_registry_payload,
    localization_payload,
    provenance_payload,
    scenario_payload,
)
from pydantic import ValidationError

from adtfs.contracts import (
    CircularityRegistry,
    Datum,
    EvidenceRole,
    KBFactRegistry,
    LocalizationPosterior,
    PosteriorStore,
    ProvenanceRecord,
    ScenarioConfig,
    StreamState,
    SynthWorld,
)
from adtfs.contracts.localization import LOCALIZATION_SUMMARY_COLUMNS
from adtfs.contracts.registries import LOOP_WIDTH_NAME_MARKER

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------------------------------------------------
# LocalizationPosterior
# ---------------------------------------------------------------------------------------------------------------------


def test_particle_posterior_with_unknown_start_and_modes() -> None:
    spec = LocalizationPosterior.model_validate(localization_payload())
    assert spec.multimodal
    columns = [name for name, _ in spec.expected_columns()]
    assert columns[: len(LOCALIZATION_SUMMARY_COLUMNS)] == [name for name, _ in LOCALIZATION_SUMMARY_COLUMNS]
    assert "sigma_s_m" in columns
    assert {"eps_r_mean", "eps_r_sigma", "ess"} <= set(columns)
    assert [name for name in columns if name.startswith("mode_")] == [
        f"mode_{k}_{stem}" for k in range(3) for stem in ("weight", "s_m", "sigma_m")
    ]
    assert [name for name, _ in spec.expected_particle_columns()] == [
        "t_ns",
        "particle_index",
        "s_m",
        "log_weight",
        "eps_r",
    ]


def test_single_gaussian_posterior_layout() -> None:
    payload = deep(localization_payload()) | {
        "data_tier": "T0",
        "synthetic": False,
        "grade": "C",
        "localization_sources": ["gps"],
        "initialization": "known_start",
        "representation": "gaussian",
        "max_modes": 1,
        "mode_weight_floor": None,
        "n_particles": None,
        "particles_stored": False,
        "rolling_radius_bias": False,
    }
    spec = LocalizationPosterior.model_validate(payload)
    assert not spec.multimodal
    assert spec.expected_columns() == LOCALIZATION_SUMMARY_COLUMNS
    assert spec.expected_particle_columns() == ()


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        (
            "unknown start as one Gaussian",
            lambda p: p.update(
                representation="gaussian", max_modes=1, mode_weight_floor=None, n_particles=None, particles_stored=False
            ),
            "unknown start",
        ),
        (
            "gaussian with modes",
            lambda p: p.update(representation="gaussian", initialization="known_start"),
            "max_modes",
        ),
        (
            "mixture without floor",
            lambda p: p.update(representation="gaussian_mixture", mode_weight_floor=None),
            "floor",
        ),
        (
            "mixture with particles",
            lambda p: p.update(representation="gaussian_mixture", particles_stored=False),
            "n_particles",
        ),
        ("particles without count", lambda p: p.update(n_particles=None), "n_particles"),
        ("fewer particles than modes", lambda p: p.update(n_particles=2), "at least max_modes"),
        (
            "stored particles for a mixture",
            lambda p: p.update(representation="gaussian_mixture", n_particles=None),
            "particles_stored",
        ),
        ("bias without odometry", lambda p: p.update(localization_sources=["beacon", "map_matching"]), "wheel_speed"),
        ("uniform grid without rate", lambda p: p.update(time_grid="uniform"), "uniform_rate_hz"),
        ("duplicate source", lambda p: p["localization_sources"].append("beacon"), "duplicate"),
        ("synthetic grade A", lambda p: p.update(data_tier="T2", grade="A"), "synthetic"),
        ("zero lap length", lambda p: p.update(lap_length_m=0.0), "lap_length_m"),
    ],
)
def test_localization_posterior_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(localization_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        LocalizationPosterior.model_validate(payload)


# ---------------------------------------------------------------------------------------------------------------------
# ProvenanceRecord
# ---------------------------------------------------------------------------------------------------------------------


def test_provenance_records_accept_tool_extras_and_redirect_host() -> None:
    record = ProvenanceRecord.model_validate(provenance_payload())
    assert record.final_host == "us.aws.cdn.hf.co"
    ingest = ProvenanceRecord.model_validate(ingest_provenance_payload())
    assert ingest.tool == "adtfs-ingest 0.1.0"
    assert ingest.research_only


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("naive retrieval time", lambda p: p.update(retrieved_utc="2026-09-14T08:00:00"), "retrieved_utc"),
        ("non-UTC retrieval time", lambda p: p.update(retrieved_utc="2026-09-14T10:00:00+02:00"), "UTC"),
        ("bad sha", lambda p: p.update(sha256="ABC"), "sha256"),
        ("negative size", lambda p: p.update(size_bytes=-1), "size_bytes"),
        ("upper-case host", lambda p: p.update(final_host="US.AWS.CDN.HF.CO"), "final_host"),
        ("host with scheme", lambda p: p.update(final_host="https://huggingface.co"), "final_host"),
        ("path in file name", lambda p: p.update(file_name="raw/acgym/file.ld"), "bare file name"),
        ("missing licence", lambda p: p.pop("licence"), "licence"),
        ("unknown field", lambda p: p.update(uploader="someone"), "uploader"),
        ("bad ground condition", lambda p: p.update(ground_condition="rolling"), "ground_condition"),
    ],
)
def test_provenance_record_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(provenance_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        ProvenanceRecord.model_validate(payload)


@pytest.mark.data
def test_every_sidecar_under_the_data_root_validates() -> None:
    root = Path(os.environ.get("ADTFS_DATA_ROOT", str(Path.home() / "adtfs-data")))
    sidecars = sorted(root.rglob("*.provenance.json")) if root.is_dir() else []
    if not sidecars:
        pytest.skip(f"no provenance sidecars under {root}")
    invalid: list[str] = []
    for path in sidecars:
        try:
            ProvenanceRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValidationError, ValueError) as exc:
            invalid.append(f"{path.relative_to(root)}: {exc}")
    assert not invalid, f"{len(invalid)} of {len(sidecars)} sidecars invalid: {invalid[:5]}"


# ---------------------------------------------------------------------------------------------------------------------
# ScenarioConfig
# ---------------------------------------------------------------------------------------------------------------------


def test_scenario_variants_are_datum_explicit() -> None:
    scenario = ScenarioConfig.model_validate(scenario_payload())
    reference = scenario.variant_for_datum(Datum.REFERENCE_PLANE)
    bottom = scenario.variant("plank_bottom")
    assert reference.thresholds is not None
    assert bottom.thresholds is not None
    converted = reference.thresholds.to_datum(Datum.PLANK_BOTTOM, plank_thickness_m=0.005)
    assert converted.stall_onset.value_m == pytest.approx(bottom.thresholds.stall_onset.value_m)
    assert reference.thresholds.loop_width_m == pytest.approx(0.006)
    with pytest.raises(KeyError):
        scenario.variant("missing")


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        ("one datum only", lambda p: p["variants"].pop(), "both reference_plane and plank_bottom"),
        ("not scenario-only", lambda p: p.update(scenario_only=False), "scenario_only"),
        (
            "thresholds in another datum",
            lambda p: p["variants"][0]["thresholds"]["stall_onset"].update(datum="plank_bottom"),
            "same datum",
        ),
        (
            "reattachment below onset",
            lambda p: p["variants"][0]["thresholds"]["reattachment"].update(value_m=0.005),
            "exceed",
        ),
        ("no locations", lambda p: p.update(ride_height_locations=[]), "ride_height_locations"),
        ("null floor with stalling variants", lambda p: p.update(kind="null_floor"), "null-floor"),
    ],
)
def test_scenario_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(scenario_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        ScenarioConfig.model_validate(payload)


# ---------------------------------------------------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Citation:
    pack_id: str
    name: str
    kb_fact_ids: tuple[str, ...]


def test_circularity_registry_fixture() -> None:
    registry = CircularityRegistry.model_validate(circularity_payload())
    assert registry.item("circular_check").role is EvidenceRole.LABELLED_CIRCULAR
    assert registry.role_conflicts() == []
    assert [item.item_id for item in registry.items_consumed_by("f2_2024_test", "lag_constant_separation")] == [
        "regulation_prior",
        "two_d_rate_constants",
    ]
    restriction = registry.scope_restrictions[0]
    assert restriction.violated_by(_Citation("f2_2024_test", "loop_width_gap", ("hysteresis-05",)))
    assert not restriction.violated_by(_Citation("f2_2024_test", "intrinsic_hazard_c0", ("hysteresis-05",)))
    with pytest.raises(KeyError):
        registry.item("missing")


@pytest.mark.parametrize(
    ("label", "mutate", "message"),
    [
        (
            "2D evidence feeding a loop width",
            lambda p: p["items"][1].update(consumers=["pack:f2_2024_test.loop_width_gap"]),
            "2D evidence never updates a loop width",
        ),
        (
            "2D evidence with a wildcard parameter",
            lambda p: p["items"][1].update(consumers=["pack:f2_2024_test.*"]),
            "without wildcards",
        ),
        (
            "prior and validation on one subset",
            lambda p: p["items"][2].update(dataset_key="regulation_prior_dataset"),
            "both as prior",
        ),
        (
            "validation consumed by a pack",
            lambda p: p["items"][2].update(consumers=["pack:f2_2024_test.stall_threshold_gap_height"]),
            "cannot be consumed",
        ),
        ("plausibility without packs", lambda p: p["items"][3].update(applies_to_packs=[]), "name the packs"),
        ("circular without prior", lambda p: p["items"][4].update(circular_with=["held_out_angles"]), "not a prior"),
        (
            "circular_with on a prior",
            lambda p: p["items"][0].update(circular_with=["two_d_rate_constants"]),
            "only for",
        ),
        ("malformed consumer", lambda p: p["items"][0].update(consumers=["pack:F2.x"]), "malformed"),
        ("duplicate item", lambda p: p["items"].append(deep(p["items"][0])), "duplicate"),
        ("bad ground condition", lambda p: p["items"][0].update(ground_condition="rolling"), "ground_condition"),
        ("bad dimension", lambda p: p["items"][0].update(dimension="1D"), "dimension"),
    ],
)
def test_circularity_registry_rules(label: str, mutate: Any, message: str) -> None:
    payload = deep(circularity_payload())
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        CircularityRegistry.model_validate(payload)


def test_kb_fact_registry_rules() -> None:
    registry = KBFactRegistry.model_validate(kb_registry_payload())
    assert registry.facts["vehicle-03"].cited_by == ("pack:f2_2024_test",)
    payload = deep(kb_registry_payload())
    payload["facts"]["vehicle-03"]["topic"] = "aero"
    with pytest.raises(ValidationError, match="topic"):
        KBFactRegistry.model_validate(payload)
    payload = deep(kb_registry_payload())
    payload["facts"]["vehicle-03"]["cited_by"] = []
    with pytest.raises(ValidationError, match="cited_by"):
        KBFactRegistry.model_validate(payload)
    payload = deep(kb_registry_payload())
    payload["facts"]["vehicle-3"] = payload["facts"].pop("vehicle-03")
    with pytest.raises(ValidationError, match="facts"):
        KBFactRegistry.model_validate(payload)


def _yaml(relative: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((REPO_ROOT / relative).read_text(encoding="utf-8"))
    return data


def test_repository_registries_and_scenarios_validate_against_the_frozen_schemas() -> None:
    circularity = CircularityRegistry.model_validate(_yaml("configs/provenance/circularity.yaml"))
    assert circularity.items
    two_d = [item for item in circularity.items if item.dimension == "2D"]
    assert all(LOOP_WIDTH_NAME_MARKER not in name for item in two_d for _, name in item.pack_consumers())
    KBFactRegistry.model_validate(_yaml("configs/provenance/kb_facts.yaml"))
    scenarios = sorted((REPO_ROOT / "configs" / "scenarios").glob("*.yaml"))
    assert scenarios
    for path in scenarios:
        assert ScenarioConfig.model_validate(_yaml(str(path.relative_to(REPO_ROOT)))).scenario_id == path.stem


# ---------------------------------------------------------------------------------------------------------------------
# Reserved stubs
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (StreamState, {"session_id": "s", "model_id": "m"}),
        (PosteriorStore, {"store_id": "s", "model_id": "m", "pack_id": "p"}),
        (SynthWorld, {"world_id": "w", "config_sha256": "0" * 64}),
    ],
    ids=lambda item: getattr(item, "__name__", ""),
)
def test_reserved_stubs_accept_only_their_identity(model: Any, payload: dict[str, Any]) -> None:
    stub = model.model_validate(payload)
    assert stub.reserved is True
    with pytest.raises(ValidationError, match="Extra inputs"):
        model.model_validate(payload | {"p_stalled": 0.5})
    with pytest.raises(ValidationError, match="reserved"):
        model.model_validate(payload | {"reserved": False})
