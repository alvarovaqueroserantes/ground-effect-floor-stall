"""Vehicle packs, scenario configs and provenance registries: typed loaders, evidence checks and the G1 pack audit.

Vehicle packs (``configs/vehicles/*.yaml``) are validated against the frozen
:class:`~adtfs.contracts.vehicle.VehiclePack` contract, scenario configs (``configs/scenarios/*.yaml``) against
:class:`~adtfs.contracts.scenario.ScenarioConfig`, and the provenance registries against
:class:`~adtfs.contracts.registries.KBFactRegistry` and :class:`~adtfs.contracts.registries.CircularityRegistry`. On top
of the contracts this module checks the evidence behind every value (``CLAUDE.md``: cite knowledge-base fact ids;
``docs/validation_gates.md`` G1):

- every cited fact id exists in ``docs/knowledge_base.md`` and is not REFUTED;
- no parameter, lever or catalogue claims a stronger status than its evidence: ``fixed_by_regulation`` and ``official``
  need a KB fact whose verdict is confirmed or corrected with high or medium confidence, or a verified regulation
  audit record referenced from ``regulation_ref`` as ``[audit: <report>#<check>/<document>[/<value_key>]]``; when a
  value key is given, the audited value must equal the parameter's nominal value;
- ride heights, clearances and height thresholds carry an explicit datum;
- designated plank holes carry the purpose flags of the audited regulation text (M1 review finding 20);
- positions that depend on the assumed FIA X_F / X_R origins cite ADR-0015 (status estimated, +/-50 mm prior);
- aero parameters derived from CFD, wind-tunnel or literature aero evidence state a ground condition;
- floor-state stall thresholds are the reference value minus (gap coordinate) or plus (area-ratio coordinate) a
  strictly positive margin, so the floor is attached at the reference attitude by construction (orchestrator decision
  D7); the prior probabilities of a stalled or in-band reference attitude are reported, as are the scenario
  equivalents;
- priors that cite a regulation bound respect it for every draw (F1 front-plank load line) and designated holes lie on
  the plank under the axle-datum assumption (ADR-0015);
- ``configs/provenance/kb_facts.yaml`` lists every cited fact with the verdict and confidence parsed from the KB;
- ``configs/provenance/circularity.yaml`` keeps evidence used for priors apart from evidence used for validation or
  plausibility checks, restricts literature that may only inform some packs, and names only existing pack elements
  (ADR-0006, ADR-0007, ADR-0008).

G1 completeness is reported twice (orchestrator decision D10): the *strict* source fraction counts parameters that cite
a KB fact id, a regulation reference, an ADR or a calibration record; the *inclusive* fraction also accepts the explicit
rationale of a placeholder. G1 requires the inclusive fraction to be 1.0 for every pack, with value or prior, status,
provenance class and ground condition on every parameter.

Command line:

- ``uv run python -m adtfs.core.packs audit`` prints the JSON audit to stdout (exit code 1 on any issue);
- ``uv run python -m adtfs.core.packs report`` writes ``validation/reports/audit_packs.json`` with a source manifest
  (exit code 1 unless the G1 pack criterion holds and no issue is found);
- ``uv run python -m adtfs.core.packs write-kb-facts`` regenerates the KB fact registry.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import Field, NonNegativeInt
from scipy import special

from adtfs.contracts.base import (
    CONTRACT_VERSION,
    KB_TOPICS,
    AdrRef,
    ContractModel,
    Identifier,
    KBFactId,
    NonEmptyStr,
    Probability,
    SemVer,
)
from adtfs.contracts.enums import (
    STRONG_PARAMETER_STATUSES,
    Datum,
    EvidenceRole,
    FiaLongitudinalDatum,
    GroundCondition,
    KBConfidence,
    KBVerdict,
    PackRole,
    ParameterStatus,
    ProvenanceClass,
    ScenarioKind,
    Series,
    StallCoordinate,
)
from adtfs.contracts.frames import FIA_DATUM_ASSUMPTION_ADR
from adtfs.contracts.parameters import ParameterSpec
from adtfs.contracts.priors import (
    Fixed,
    LogNormal,
    LogUniform,
    Normal,
    Prior,
    SpikeAndSlab,
    TruncatedNormal,
    Uniform,
)
from adtfs.contracts.quantities import ProbabilityEstimate
from adtfs.contracts.registries import (
    EVALUATION_ROLES,
    CircularityRegistry,
    EvidenceItem,
    KBFactRecord,
    KBFactRegistry,
    ScopeRestriction,
)
from adtfs.contracts.scenario import RideHeightLocation, ScenarioConfig, ScenarioThresholds, ScenarioVariant
from adtfs.contracts.vehicle import PLANK_THICKNESS_NEW, WHEELBASE, AssumptionCheck, PlankHole, VehiclePack

__all__ = [
    "AUDIT_REPORT_RELATIVE_PATH",
    "F1_FRONT_PLANK_LOAD_LINE",
    "STALL_THRESHOLD_CONSTRUCTIONS",
    "AuditPointer",
    "CircularityRegistry",
    "Citation",
    "EvidenceItem",
    "EvidenceRole",
    "G1Completeness",
    "HolePlacementReport",
    "KBConfidence",
    "KBFact",
    "KBFactRecord",
    "KBFactRegistry",
    "KBVerdict",
    "KnowledgeBaseIndex",
    "MonteCarloSettings",
    "PackAuditSummary",
    "PlankLoadLineReport",
    "PositionSummary",
    "RegulationAuditStore",
    "RepositoryConfigs",
    "RideHeightLocation",
    "ScenarioConfig",
    "ScenarioKind",
    "ScenarioReferenceAttitude",
    "ScenarioThresholds",
    "ScenarioVariant",
    "ScopeRestriction",
    "StallThresholdConstruction",
    "ThresholdConstructionReport",
    "audit_pack",
    "audit_repository",
    "build_audit_report",
    "build_kb_fact_registry",
    "check_circularity",
    "check_floor_state_construction",
    "check_ground_conditions",
    "check_kb_fact_registry",
    "check_pack_evidence",
    "check_plank_holes_against_audit",
    "check_position_assumptions",
    "check_scenario_leaks",
    "collect_repository_citations",
    "g1_completeness",
    "hole_placement_report",
    "iter_pack_citations",
    "load_circularity_registry",
    "load_kb_fact_registry",
    "load_kb_index",
    "load_repository_configs",
    "load_scenario",
    "load_vehicle_pack",
    "main",
    "parse_audit_pointers",
    "parse_knowledge_base",
    "plank_load_line_report",
    "read_yaml",
    "repo_root",
    "sample_prior",
    "scenario_reference_attitudes",
    "source_manifest",
    "threshold_construction_reports",
    "unmatched_pack_consumers",
    "write_audit_report",
    "write_kb_fact_registry",
]

KB_RELATIVE_PATH: Final[str] = "docs/knowledge_base.md"
VEHICLES_RELATIVE_DIR: Final[str] = "configs/vehicles"
SCENARIOS_RELATIVE_DIR: Final[str] = "configs/scenarios"
KB_FACTS_RELATIVE_PATH: Final[str] = "configs/provenance/kb_facts.yaml"
CIRCULARITY_RELATIVE_PATH: Final[str] = "configs/provenance/circularity.yaml"
REPORTS_RELATIVE_DIR: Final[str] = "validation/reports"
AUDIT_REPORT_RELATIVE_PATH: Final[str] = "validation/reports/audit_packs.json"
REGULATION_AUDIT_RELATIVE_PATH: Final[str] = "validation/reports/audit_regs_results_dem.json"
KB_FACTS_GENERATOR: Final[str] = "uv run python -m adtfs.core.packs write-kb-facts"
AUDIT_REPORT_GENERATOR: Final[str] = "uv run python -m adtfs.core.packs report"

_VALUE_TOLERANCE_REL: Final[float] = 1e-9
_VALUE_TOLERANCE_ABS: Final[float] = 1e-12
_GEOMETRY_TOLERANCE_M: Final[float] = 1e-9
_HOLE_MATCH_TOLERANCE_M: Final[float] = 5e-4
_DATUM_NAME_MARKERS: Final[tuple[str, ...]] = ("ride_height", "clearance")
"""Parameter-name markers of heights above the road that must carry a datum (``CLAUDE.md``: datums explicit)."""
_AERO_PARAMETER_GROUPS: Final[frozenset[str]] = frozenset({"aero_maps", "floor_geometry", "hysteresis_priors"})
_AERO_EVIDENCE_TOPICS: Final[frozenset[str]] = frozenset({"aero", "src-aero"})
_PLANK_AUDIT_CHECK: Final[str] = "plank_assembly"
_FIA_COORDINATE_SUFFIXES: Final[tuple[str, ...]] = ("_x_from_xa", "_x_from_xf", "_x_from_xr")


def repo_root() -> Path:
    """Repository root: the nearest ancestor of this file (or of the working directory) holding the knowledge base."""
    candidates = [*Path(__file__).resolve().parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]
    for candidate in candidates:
        if (candidate / KB_RELATIVE_PATH).is_file():
            return candidate
    raise FileNotFoundError(f"cannot locate the repository root (no {KB_RELATIVE_PATH} found)")


# ---------------------------------------------------------------------------------------------------------------------
# Strict YAML loading
# ---------------------------------------------------------------------------------------------------------------------


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of silently keeping the last one."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.Node) -> dict[Any, Any]:
    if not isinstance(node, yaml.MappingNode):
        raise yaml.constructor.ConstructorError(None, None, "expected a mapping node", node.start_mark)
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def read_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML document whose top level is a mapping, rejecting duplicate keys (no arbitrary object tags)."""
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.load(handle, Loader=_UniqueKeySafeLoader)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: top-level YAML node must be a mapping")
    return payload


# ---------------------------------------------------------------------------------------------------------------------
# Knowledge base index
# ---------------------------------------------------------------------------------------------------------------------

_VERIFYING_VERDICTS: Final[frozenset[KBVerdict]] = frozenset({KBVerdict.CONFIRMED, KBVerdict.CORRECTED})
_VERIFYING_CONFIDENCES: Final[frozenset[KBConfidence]] = frozenset({KBConfidence.HIGH, KBConfidence.MEDIUM})

_SECTION_RE: Final = re.compile(r"^##\s+(?P<title>.+?)\s*(?:\[`(?P<topic>[a-z-]+)`\])?\s*$")
_FACT_RE: Final = re.compile(r"^\s*[-*]\s+`(?P<fact_id>[a-z][a-z-]*-[0-9]{2,3})`\s*\[(?P<tags>[^\]]+)\](?P<body>.*)$")
_URL_RE: Final = re.compile(r"<(https?://[^>\s]+)>")


class KBFact(ContractModel):
    """One fact of the knowledge base with its verification tags."""

    fact_id: KBFactId
    """Fact id, e.g. ``vehicle-03``."""
    topic: NonEmptyStr
    """Topic prefix of the fact id and of its KB section."""
    verdict: KBVerdict
    """Verification verdict."""
    confidence: KBConfidence
    """Confidence grade."""
    critical: bool
    """True when the fact is tagged critical."""
    line: int = Field(ge=1)
    """1-based line number in the knowledge base."""
    section: NonEmptyStr
    """Title of the KB section holding the fact."""
    source_url: str | None = None
    """Last URL cited by the fact, if any."""

    @property
    def verifies_claims(self) -> bool:
        """True when the fact can back a regulation or official claim (confirmed/corrected, high/medium)."""
        return self.verdict in _VERIFYING_VERDICTS and self.confidence in _VERIFYING_CONFIDENCES

    @property
    def tag(self) -> str:
        """Compact ``verdict/confidence[/critical]`` tag."""
        return f"{self.verdict}/{self.confidence}" + ("/critical" if self.critical else "")


def parse_knowledge_base(text: str) -> dict[str, KBFact]:
    """Parse every ``- `topic-NN` [verdict/confidence(/critical)]`` fact line of the knowledge base.

    Raises ``ValueError`` on malformed tags, unknown topics, ids outside their topic section or duplicate ids.
    """
    facts: dict[str, KBFact] = {}
    section_title = ""
    section_topic: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        heading = _SECTION_RE.match(line)
        if heading is not None:
            section_title, section_topic = heading.group("title"), heading.group("topic")
            continue
        match = _FACT_RE.match(line)
        if match is None:
            continue
        fact_id = match.group("fact_id")
        topic = fact_id.rsplit("-", 1)[0]
        if topic not in KB_TOPICS:
            raise ValueError(f"line {number}: fact {fact_id!r} has unknown topic {topic!r}")
        if section_topic != topic:
            raise ValueError(f"line {number}: fact {fact_id!r} sits in section topic {section_topic!r}")
        if fact_id in facts:
            raise ValueError(f"line {number}: duplicate fact id {fact_id!r}")
        tags = [tag.strip().lower() for tag in match.group("tags").split("/")]
        if len(tags) not in (2, 3) or (len(tags) == 3 and tags[2] != "critical"):
            raise ValueError(f"line {number}: malformed tags {match.group('tags')!r} on {fact_id!r}")
        try:
            verdict, confidence = KBVerdict(tags[0]), KBConfidence(tags[1])
        except ValueError as exc:
            raise ValueError(f"line {number}: unknown verdict or confidence on {fact_id!r}: {exc}") from exc
        urls = _URL_RE.findall(match.group("body"))
        facts[fact_id] = KBFact(
            fact_id=fact_id,
            topic=topic,
            verdict=verdict,
            confidence=confidence,
            critical=len(tags) == 3,
            line=number,
            section=section_title or topic,
            source_url=urls[-1] if urls else None,
        )
    return facts


@dataclass(frozen=True, slots=True)
class KnowledgeBaseIndex:
    """Parsed knowledge base: facts by id plus the SHA-256 of the file they came from."""

    path: Path
    sha256: str
    facts: Mapping[str, KBFact]

    def __contains__(self, fact_id: object) -> bool:
        return fact_id in self.facts

    def fact(self, fact_id: str) -> KBFact:
        """Return fact ``fact_id``; ``KeyError`` when the KB has no such fact."""
        try:
            return self.facts[fact_id]
        except KeyError:
            raise KeyError(f"knowledge base has no fact {fact_id!r}") from None


def load_kb_index(path: Path | None = None) -> KnowledgeBaseIndex:
    """Load and parse ``docs/knowledge_base.md`` (or ``path``)."""
    kb_path = path if path is not None else repo_root() / KB_RELATIVE_PATH
    data = kb_path.read_bytes()
    return KnowledgeBaseIndex(
        path=kb_path, sha256=hashlib.sha256(data).hexdigest(), facts=parse_knowledge_base(data.decode("utf-8"))
    )


def _fact_sort_key(fact_id: str) -> tuple[int, int]:
    topic, number = fact_id.rsplit("-", 1)
    return (KB_TOPICS.index(topic) if topic in KB_TOPICS else len(KB_TOPICS), int(number))


def _fact_topic(fact_id: str) -> str:
    return fact_id.rsplit("-", 1)[0]


# ---------------------------------------------------------------------------------------------------------------------
# KB fact registry (configs/provenance/kb_facts.yaml; schema adtfs.contracts.registries.KBFactRegistry)
# ---------------------------------------------------------------------------------------------------------------------


def build_kb_fact_registry(kb: KnowledgeBaseIndex, citations: Mapping[str, Iterable[str]]) -> KBFactRegistry:
    """Build the registry for ``citations`` (fact id -> citing config labels); unknown ids raise ``KeyError``."""
    records: dict[str, KBFactRecord] = {}
    for fact_id in sorted(citations, key=_fact_sort_key):
        fact = kb.fact(fact_id)
        records[fact_id] = KBFactRecord(
            verdict=fact.verdict,
            confidence=fact.confidence,
            critical=fact.critical,
            topic=fact.topic,
            section=fact.section,
            line=fact.line,
            source_url=fact.source_url,
            cited_by=tuple(sorted(set(citations[fact_id]))),
        )
    return KBFactRegistry(
        knowledge_base=KB_RELATIVE_PATH, knowledge_base_sha256=kb.sha256, generated_by=KB_FACTS_GENERATOR, facts=records
    )


def load_kb_fact_registry(path: Path | None = None) -> KBFactRegistry:
    """Load ``configs/provenance/kb_facts.yaml`` (or ``path``)."""
    registry_path = path if path is not None else repo_root() / KB_FACTS_RELATIVE_PATH
    return KBFactRegistry.model_validate(read_yaml(registry_path))


def write_kb_fact_registry(registry: KBFactRegistry, path: Path) -> None:
    """Write the registry as YAML with a generated-file header (LF line endings)."""
    payload = registry.model_dump(mode="json")
    header = (
        "# GENERATED FILE - do not edit by hand. Regenerate with: " + KB_FACTS_GENERATOR + "\n"
        "# Every knowledge-base fact cited by configs/vehicles, configs/scenarios and\n"
        "# configs/provenance/circularity.yaml, with verdict and confidence parsed from\n"
        "# docs/knowledge_base.md (whose SHA-256 is recorded below).\n"
        "# Schema: adtfs.contracts.registries.KBFactRegistry\n"
    )
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(header + body)


def check_kb_fact_registry(
    registry: KBFactRegistry, kb: KnowledgeBaseIndex, citations: Mapping[str, Iterable[str]]
) -> list[str]:
    """Issues that make the registry stale: wrong KB hash, missing or extra facts, tags or citers out of sync."""
    issues: list[str] = []
    if registry.knowledge_base_sha256 != kb.sha256:
        issues.append("kb_facts.yaml was generated from a different knowledge_base.md (SHA-256 mismatch); regenerate")
    for fact_id in sorted(set(citations) - set(registry.facts), key=_fact_sort_key):
        issues.append(f"kb_facts.yaml is missing cited fact {fact_id}")
    for fact_id in sorted(set(registry.facts) - set(citations), key=_fact_sort_key):
        issues.append(f"kb_facts.yaml lists {fact_id}, which nothing cites")
    for fact_id, record in registry.facts.items():
        if fact_id not in kb:
            issues.append(f"kb_facts.yaml lists {fact_id}, which is not in the knowledge base")
            continue
        fact = kb.fact(fact_id)
        parsed = (fact.verdict, fact.confidence, fact.critical, fact.topic, fact.section, fact.line, fact.source_url)
        stored = (
            record.verdict,
            record.confidence,
            record.critical,
            record.topic,
            record.section,
            record.line,
            record.source_url,
        )
        if parsed != stored:
            issues.append(f"kb_facts.yaml entry {fact_id} does not match the knowledge base ({fact.tag})")
        if fact_id in citations and set(record.cited_by) != set(citations[fact_id]):
            issues.append(f"kb_facts.yaml entry {fact_id} has stale cited_by {sorted(record.cited_by)}")
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# Regulation audit records referenced from regulation_ref
# ---------------------------------------------------------------------------------------------------------------------

_AUDIT_POINTER_RE: Final = re.compile(
    r"\[audit:\s*(?P<path>[^\s#\]]+)#(?P<check>[a-z0-9_]+)/(?P<document>[a-z0-9_]+)(?:/(?P<key>[a-z0-9_]+))?\s*\]"
)


@dataclass(frozen=True, slots=True)
class AuditPointer:
    """Reference ``[audit: <report>#<check>/<document>[/<value_key>]]`` to a verified regulation audit check."""

    path: str
    check: str
    document: str
    value_key: str | None = None

    def label(self) -> str:
        """Human-readable pointer."""
        suffix = f"/{self.value_key}" if self.value_key else ""
        return f"{self.path}#{self.check}/{self.document}{suffix}"


def parse_audit_pointers(text: str | None) -> tuple[AuditPointer, ...]:
    """Extract every audit pointer from a ``regulation_ref`` string."""
    if not text:
        return ()
    return tuple(
        AuditPointer(match.group("path"), match.group("check"), match.group("document"), match.group("key"))
        for match in _AUDIT_POINTER_RE.finditer(text)
    )


def _audited_value_in_si(key: str, raw: object) -> tuple[float, str] | None:
    """Convert an audited numeric value to SI using its key suffix; ``None`` for non-numeric values."""
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    if key.endswith("_mm") or "_mm_" in key:
        return float(raw) * 1e-3, "m"
    if key.endswith("_kg") or "_kg_" in key:
        return float(raw), "kg"
    return float(raw), "1"


@dataclass
class RegulationAuditStore:
    """Loads regulation audit reports (``validation/reports/*.json``) and resolves audit pointers against them."""

    root: Path
    _cache: dict[str, dict[str, Any] | None] = field(default_factory=dict)

    def _report(self, relative: str) -> dict[str, Any] | None:
        if relative not in self._cache:
            path = (self.root / relative).resolve()
            reports = (self.root / REPORTS_RELATIVE_DIR).resolve()
            loaded: dict[str, Any] | None = None
            if path.is_file() and reports in path.parents:
                data = json.loads(path.read_text(encoding="utf-8"))
                loaded = data if isinstance(data, dict) else None
            self._cache[relative] = loaded
        return self._cache[relative]

    def record(self, pointer: AuditPointer) -> dict[str, Any] | None:
        """The per-document audit record a pointer names, or ``None`` when the report or record is missing."""
        report = self._report(pointer.path)
        if report is None:
            return None
        record = report.get("sections", {}).get("regulations", {}).get("checks", {}).get(pointer.check, {})
        entry = record.get("per_document", {}).get(pointer.document) if isinstance(record, dict) else None
        return entry if isinstance(entry, dict) else None

    def check_pointer(self, pointer: AuditPointer, spec: ParameterSpec | None = None) -> str | None:
        """Return ``None`` when the pointer resolves to a verified check (and matching value), else the problem."""
        if self._report(pointer.path) is None:
            return f"audit report {pointer.path} is missing or outside {REPORTS_RELATIVE_DIR}"
        entry = self.record(pointer)
        if entry is None:
            return f"audit record {pointer.label()} does not exist"
        if entry.get("verified") is not True:
            return f"audit record {pointer.label()} is not verified"
        if pointer.value_key is None:
            return None
        values = entry.get("values", {})
        if not isinstance(values, dict) or pointer.value_key not in values:
            return f"audit record {pointer.label()} has no value {pointer.value_key!r}"
        converted = _audited_value_in_si(pointer.value_key, values[pointer.value_key])
        if converted is None:
            return f"audit value {pointer.label()} is not numeric"
        if spec is None:
            return f"audit value pointer {pointer.label()} is only meaningful on a parameter"
        value, unit = converted
        if unit != spec.unit:
            return f"audit value {pointer.label()} is in {unit!r} but parameter {spec.name!r} is in {spec.unit!r}"
        if not math.isclose(spec.nominal, value, rel_tol=_VALUE_TOLERANCE_REL, abs_tol=_VALUE_TOLERANCE_ABS):
            return f"parameter {spec.name!r} nominal {spec.nominal!r} {spec.unit} differs from audited {value!r}"
        return None


# ---------------------------------------------------------------------------------------------------------------------
# Pack citations and evidence checks
# ---------------------------------------------------------------------------------------------------------------------

CitationKind = Literal["parameter", "catalogue_property", "catalogue", "lever", "hole"]


@dataclass(frozen=True, slots=True)
class Citation:
    """Evidence cited by one element of a vehicle pack."""

    pack_id: str
    kind: CitationKind
    owner: str
    """Element label, e.g. ``plank.plank_thickness_new`` or ``lever.front_torsion_bar``."""
    name: str
    """Parameter, lever, catalogue or hole name used by consumer and scope matching."""
    kb_fact_ids: tuple[str, ...]
    status: ParameterStatus | None
    provenance_class: ProvenanceClass | None
    regulation_ref: str | None
    calibration_ref: str | None = None
    spec: ParameterSpec | None = None


def iter_pack_citations(pack: VehiclePack) -> Iterator[Citation]:
    """Yield the citations of every parameter (groups, datum placements, hole positions), catalogue property,
    catalogue, lever and plank hole."""
    for group, spec in pack.iter_parameters():
        yield Citation(
            pack.pack_id,
            "parameter",
            f"{group}.{spec.name}",
            spec.name,
            spec.kb_fact_ids,
            spec.status,
            spec.provenance_class,
            spec.regulation_ref,
            spec.calibration_ref,
            spec,
        )
    for catalogue in pack.setup_space.catalogues:
        yield Citation(
            pack.pack_id,
            "catalogue",
            f"catalogue.{catalogue.catalogue_id}",
            catalogue.catalogue_id,
            catalogue.kb_fact_ids,
            catalogue.status,
            catalogue.provenance_class,
            catalogue.regulation_ref,
        )
        for entry in catalogue.entries:
            for spec in entry.properties:
                yield Citation(
                    pack.pack_id,
                    "catalogue_property",
                    f"catalogue.{catalogue.catalogue_id}.{entry.entry_id}.{spec.name}",
                    spec.name,
                    spec.kb_fact_ids,
                    spec.status,
                    spec.provenance_class,
                    spec.regulation_ref,
                    spec.calibration_ref,
                    spec,
                )
    for lever in pack.setup_space.levers:
        yield Citation(
            pack.pack_id,
            "lever",
            f"lever.{lever.name}",
            lever.name,
            lever.kb_fact_ids,
            lever.status,
            lever.provenance_class,
            lever.regulation_ref,
        )
    for hole in pack.plank.holes:
        yield Citation(
            pack.pack_id,
            "hole",
            f"hole.{hole.hole_id}",
            hole.hole_id,
            hole.kb_fact_ids,
            None,
            None,
            hole.regulation_ref,
        )


def _requires_datum(group: str, spec: ParameterSpec) -> bool:
    """True for heights above the road: ride heights, clearances and height thresholds of the floor state (in m).

    Threshold margins are height differences and never carry a datum; their construction is checked by
    :func:`check_floor_state_construction`.
    """
    if spec.unit != "m" or spec.name in _MARGIN_NAMES:
        return False
    if any(marker in spec.name for marker in _DATUM_NAME_MARKERS):
        return True
    return group == "hysteresis_priors" and "threshold" in spec.name


def check_pack_evidence(
    pack: VehiclePack, kb: KnowledgeBaseIndex, audits: RegulationAuditStore | None = None
) -> list[str]:
    """Evidence issues of a contract-valid pack (empty list when every claim is backed by strong enough evidence)."""
    store = audits if audits is not None else RegulationAuditStore(repo_root())
    issues: list[str] = []
    prefix = f"{pack.pack_id}:"
    for citation in iter_pack_citations(pack):
        where = f"{prefix}{citation.owner}"
        known: list[KBFact] = []
        for fact_id in citation.kb_fact_ids:
            if fact_id not in kb:
                issues.append(f"{where} cites unknown KB fact {fact_id}")
                continue
            fact = kb.fact(fact_id)
            if fact.verdict is KBVerdict.REFUTED:
                issues.append(f"{where} cites REFUTED KB fact {fact_id}")
            known.append(fact)
        pointer_problems = [
            problem
            for pointer in parse_audit_pointers(citation.regulation_ref)
            if (problem := store.check_pointer(pointer, citation.spec)) is not None
        ]
        issues.extend(f"{where}: {problem}" for problem in pointer_problems)
        audited = bool(parse_audit_pointers(citation.regulation_ref)) and not pointer_problems
        if citation.status in STRONG_PARAMETER_STATUSES and not (
            audited or any(fact.verifies_claims for fact in known)
        ):
            cited = ", ".join(f"{fact.fact_id} [{fact.tag}]" for fact in known) or "no KB facts"
            issues.append(
                f"{where} claims status {citation.status} but neither a confirmed/corrected high/medium KB fact nor a "
                f"verified regulation audit record supports it (cites {cited})"
            )
        if citation.provenance_class is ProvenanceClass.REGULATION and not citation.regulation_ref:
            issues.append(f"{where} has provenance 'regulation' without a regulation_ref")
        if citation.provenance_class is ProvenanceClass.OFFICIAL_SPEC and not citation.kb_fact_ids:
            issues.append(f"{where} has provenance 'official_spec' without a KB fact")
        if citation.status is ParameterStatus.CALIBRATED:
            reference = citation.calibration_ref or ""
            path = (store.root / reference).resolve()
            if not (path.is_file() and (store.root / REPORTS_RELATIVE_DIR).resolve() in path.parents):
                issues.append(f"{where} is calibrated but its calibration_ref {reference!r} is not a report file")
    for group, spec in pack.iter_parameters():
        if _requires_datum(group, spec) and spec.datum is None:
            issues.append(f"{prefix}{group}.{spec.name} is a height above the road but has no explicit datum")
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# Structural pack checks: plank holes, datum assumptions, ground conditions
# ---------------------------------------------------------------------------------------------------------------------


def _audited_hole_group(groups: object, hole: PlankHole) -> Mapping[str, Any] | None:
    """The audited hole group holding ``hole`` (same X_F, Y and diameter within 0.5 mm), or ``None``."""
    if not isinstance(groups, list) or hole.position.x_datum is not FiaLongitudinalDatum.XF:
        return None
    for group in groups:
        if not isinstance(group, dict):
            continue
        diameter = group.get("diameter_mm")
        if not isinstance(diameter, int | float) or abs(diameter * 1e-3 - hole.diameter_m) > _HOLE_MATCH_TOLERANCE_M:
            continue
        for position in group.get("positions", []):
            x_mm, y_mm = position.get("x_f_mm"), position.get("y_mm")
            if not (isinstance(x_mm, int | float) and isinstance(y_mm, int | float)):
                continue
            if (
                abs(x_mm * 1e-3 - hole.position.x_m) <= _HOLE_MATCH_TOLERANCE_M
                and abs(y_mm * 1e-3 - hole.position.y_m) <= _HOLE_MATCH_TOLERANCE_M
            ):
                return group
    return None


def check_plank_holes_against_audit(pack: VehiclePack, audits: RegulationAuditStore) -> list[str]:
    """Issues when designated holes and their purpose flags disagree with the verified regulation audit.

    Every hole must point at a ``plank_assembly`` audit record; the hole must appear in that record's hole groups with
    the same X_F, Y and diameter, its ``reference_plane_support`` and ``wear_measurement`` flags must equal the audited
    ``used_for_reference_plane_support`` and ``used_for_wear_measurement``, and every audited hole must be in the pack
    (M1 review findings 20 and 59).
    """
    issues: list[str] = []
    prefix = pack.pack_id
    matched: dict[AuditPointer, int] = defaultdict(int)
    for hole in pack.plank.holes:
        where = f"{prefix}:hole.{hole.hole_id}"
        pointers = [
            pointer for pointer in parse_audit_pointers(hole.regulation_ref) if pointer.check == _PLANK_AUDIT_CHECK
        ]
        if not pointers:
            issues.append(f"{where} has no [audit: ...#{_PLANK_AUDIT_CHECK}/<document>] pointer for its purpose flags")
            continue
        for pointer in pointers:
            entry = audits.record(pointer)
            if entry is None or entry.get("verified") is not True:
                continue  # reported by check_pack_evidence
            group = _audited_hole_group(entry.get("values", {}).get("hole_groups"), hole)
            if group is None:
                issues.append(f"{where} is not among the audited designated holes of {pointer.document}")
                continue
            matched[AuditPointer(pointer.path, pointer.check, pointer.document)] += 1
            for flag, audited_key in (
                ("reference_plane_support", "used_for_reference_plane_support"),
                ("wear_measurement", "used_for_wear_measurement"),
            ):
                expected = group.get(audited_key)
                if isinstance(expected, bool) and getattr(hole, flag) is not expected:
                    issues.append(
                        f"{where} has {flag}={getattr(hole, flag)} but {pointer.document} sets {audited_key}={expected}"
                    )
    for pointer, count in sorted(matched.items(), key=lambda item: item[0].label()):
        entry = audits.record(pointer) or {}
        groups = entry.get("values", {}).get("hole_groups", [])
        audited_count = sum(len(group.get("positions", [])) for group in groups if isinstance(group, dict))
        if audited_count != count:
            issues.append(
                f"{prefix}: {pointer.document} designates {audited_count} plank holes but the pack matches {count}"
            )
    return issues


def _uses_fia_coordinates(pack: VehiclePack) -> bool:
    """True when the pack holds FIA-frame X coordinates (designated holes or ``*_x_from_x?`` parameters)."""
    return bool(pack.plank.holes) or any(
        spec.name.endswith(_FIA_COORDINATE_SUFFIXES) for _, spec in pack.iter_parameters()
    )


def check_position_assumptions(pack: VehiclePack) -> list[str]:
    """Issues when a datum placement or hole position hides its dependence on the assumed X_F / X_R origins.

    A placement or hole position is either backed by evidence strong enough for ``fixed_by_regulation``/``official``
    (checked by :func:`check_pack_evidence`) or cites ADR-0015, which the contract turns into status ``estimated`` with
    a Normal prior of sigma >= 0.05 m. A placeholder placement is accepted only in a pack that converts no FIA
    coordinate (M1 review finding 21).
    """
    issues: list[str] = []
    uses_fia = _uses_fia_coordinates(pack)
    for group, spec in pack.iter_position_parameters():
        if spec.status in STRONG_PARAMETER_STATUSES or FIA_DATUM_ASSUMPTION_ADR in spec.adr_refs:
            continue
        if spec.status is ParameterStatus.PLACEHOLDER and not uses_fia:
            continue
        issues.append(
            f"{pack.pack_id}:{group}.{spec.name} depends on the assumed FIA X_F / X_R origins but does not cite "
            f"{FIA_DATUM_ASSUMPTION_ADR} (status estimated, Normal prior with sigma >= 0.05 m)"
        )
    return issues


def check_ground_conditions(pack: VehiclePack) -> list[str]:
    """Issues when an aero parameter backed by aero evidence declares ground condition ``not_applicable``.

    Non-placeholder parameters of the aero, floor and hysteresis groups that cite ``aero`` or ``src-aero`` facts come
    from CFD, wind-tunnel or literature aero evidence, so they state moving, fixed or unknown ground (M1 review finding
    56; ``unknown`` when the source does not report it).
    """
    issues: list[str] = []
    for group, spec in pack.iter_parameters():
        if group not in _AERO_PARAMETER_GROUPS or spec.status is ParameterStatus.PLACEHOLDER:
            continue
        aero_facts = sorted(fact for fact in spec.kb_fact_ids if _fact_topic(fact) in _AERO_EVIDENCE_TOPICS)
        if aero_facts and spec.ground_condition is GroundCondition.NOT_APPLICABLE:
            issues.append(
                f"{pack.pack_id}:{group}.{spec.name} cites aero evidence {aero_facts} but declares ground_condition "
                "not_applicable; classify it as moving, fixed or unknown"
            )
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# Prior sampling for audit diagnostics (independent marginals; the contract has no joint prior)
# ---------------------------------------------------------------------------------------------------------------------

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
DEFAULT_MONTE_CARLO_DRAWS: Final[int] = 1_000_000
"""Default Monte Carlo draws per audit check (standard error at most 5e-4 on a probability)."""
DEFAULT_MONTE_CARLO_SEED: Final[int] = 20_260_916
"""Default base seed of the audit's Monte Carlo diagnostics."""


@dataclass(frozen=True, slots=True)
class MonteCarloSettings:
    """Draw count and base seed of the audit's Monte Carlo diagnostics (deterministic per pack and check)."""

    draws: int = DEFAULT_MONTE_CARLO_DRAWS
    seed: int = DEFAULT_MONTE_CARLO_SEED

    def rng(self, *keys: str) -> np.random.Generator:
        """Generator seeded from the base seed and a stable hash of ``keys`` (adding checks never shifts others)."""
        digest = hashlib.sha256("\x1f".join(keys).encode("utf-8")).digest()
        return np.random.default_rng([self.seed, int.from_bytes(digest[:8], "little")])


def sample_prior(prior: Prior, size: int, rng: np.random.Generator) -> FloatArray:
    """Draw ``size`` independent samples of a contract prior in the parameter's unit."""
    if isinstance(prior, Fixed):
        return np.full(size, prior.value, dtype=np.float64)
    if isinstance(prior, Normal):
        return rng.normal(prior.mu, prior.sigma, size)
    if isinstance(prior, LogNormal):
        return rng.lognormal(prior.mu_log, prior.sigma_log, size)
    if isinstance(prior, Uniform):
        return rng.uniform(prior.lower, prior.upper, size)
    if isinstance(prior, LogUniform):
        return np.exp(rng.uniform(math.log(prior.lower), math.log(prior.upper), size))
    if isinstance(prior, TruncatedNormal):
        low, high = prior.support()
        cdf_low = 0.0 if math.isinf(low) else float(special.ndtr((low - prior.mu) / prior.sigma))
        cdf_high = 1.0 if math.isinf(high) else float(special.ndtr((high - prior.mu) / prior.sigma))
        uniforms = rng.uniform(cdf_low, cdf_high, size)
        values = np.asarray(prior.mu + prior.sigma * special.ndtri(uniforms), dtype=np.float64)
        return np.clip(values, low, high)
    if isinstance(prior, SpikeAndSlab):
        slab = sample_prior(prior.slab, size, rng)
        spike = rng.random(size) < prior.pi0
        return np.asarray(np.where(spike, prior.spike_value, slab), dtype=np.float64)
    raise TypeError(f"unsupported prior {type(prior).__name__}")


def _draw(pack: VehiclePack, name: str, settings: MonteCarloSettings, *keys: str) -> FloatArray:
    return sample_prior(pack.parameter(name).effective_prior, settings.draws, settings.rng(pack.pack_id, name, *keys))


def _probability(mask: BoolArray) -> ProbabilityEstimate:
    count = int(mask.size)
    value = float(np.count_nonzero(mask)) / count
    return ProbabilityEstimate(value=value, mc_standard_error=math.sqrt(value * (1.0 - value) / count), n_samples=count)


# ---------------------------------------------------------------------------------------------------------------------
# Floor-state thresholds by construction (orchestrator decision D7; M1 review findings 24 and 61)
# ---------------------------------------------------------------------------------------------------------------------

STALL_THRESHOLD_MARKER: Final[str] = "stall_threshold"
"""Name marker of stall-threshold parameters in the hysteresis group."""


@dataclass(frozen=True, slots=True)
class StallThresholdConstruction:
    """How a stall threshold is built from a reference value and a strictly positive margin.

    In the stall coordinate zeta (stall when zeta > zeta_s, ``docs/equations.md`` §5) the threshold at the reference
    attitude is zeta_s0 = zeta_ref + m with m > 0, so the floor is attached there by construction:

    - gap coordinate (``h_hat``): zeta = -h_hat, h_s0 = RH_static(station) - m_h with the datum of the static ride
      height and the station named by the margin, and zeta_s0 = -h_s0;
    - area-ratio coordinate (``AR``): zeta_s0 = AR_ref + m_AR.

    The rake, roll and Reynolds shifts are measured from the reference attitude, so they vanish there.
    """

    coordinate: StallCoordinate
    margin_name: str
    loop_width_name: str
    rake_shift_name: str
    area_ratio_reference_name: str = "tunnel_area_ratio_reference"

    def reference_name(self, margin: ParameterSpec) -> str | None:
        """Name of the reference parameter of ``margin`` (``None`` when a gap margin names no station)."""
        if self.coordinate is StallCoordinate.AR:
            return self.area_ratio_reference_name
        return None if margin.station is None else f"static_ride_height_{margin.station}"


STALL_THRESHOLD_CONSTRUCTIONS: Final[tuple[StallThresholdConstruction, ...]] = (
    StallThresholdConstruction(StallCoordinate.H_HAT, "stall_threshold_gap_margin", "loop_width_gap", "rake_shift_gap"),
    StallThresholdConstruction(
        StallCoordinate.AR, "stall_threshold_area_ratio_margin", "loop_width_area_ratio", "rake_shift_area_ratio"
    ),
)
"""Threshold constructions of every stall coordinate."""

_MARGIN_NAMES: Final[frozenset[str]] = frozenset(item.margin_name for item in STALL_THRESHOLD_CONSTRUCTIONS)


def _parameter_group(pack: VehiclePack, name: str) -> str | None:
    return next((group for group, spec in pack.iter_parameters() if spec.name == name), None)


def check_floor_state_construction(pack: VehiclePack) -> list[str]:
    """Issues when a stall threshold is not the reference value plus a strictly positive margin (decision D7)."""
    issues: list[str] = []
    prefix = pack.pack_id
    for group, spec in pack.iter_parameters():
        if STALL_THRESHOLD_MARKER in spec.name and spec.name not in _MARGIN_NAMES:
            issues.append(
                f"{prefix}:{group}.{spec.name} is a free stall-threshold prior; define the threshold as the reference "
                "value minus (gap) or plus (area ratio) a strictly positive margin so that the floor is attached at "
                "the reference attitude by construction (orchestrator decision D7)"
            )
    for construction in STALL_THRESHOLD_CONSTRUCTIONS:
        margin = pack.find_parameter(construction.margin_name)
        if margin is None:
            continue
        where = f"{prefix}:{_parameter_group(pack, margin.name)}.{margin.name}"
        if _parameter_group(pack, margin.name) != "hysteresis_priors":
            issues.append(f"{where} must be in hysteresis_priors")
        low, _ = margin.effective_prior.support()
        if not low > 0.0:
            issues.append(f"{where} prior support starts at {low!r}; the margin must be strictly positive")
        if margin.unit != construction.coordinate.unit:
            issues.append(
                f"{where} must be in {construction.coordinate.unit!r} for coordinate {construction.coordinate}"
            )
        if margin.datum is not None:
            issues.append(f"{where} is a height difference and carries no datum; the threshold takes its reference's")
        if construction.coordinate is StallCoordinate.H_HAT and margin.station is None:
            issues.append(f"{where} must name the station of the threshold (e.g. front_axle)")
        reference_name = construction.reference_name(margin)
        if reference_name is None:
            continue
        reference = pack.find_parameter(reference_name)
        if reference is None:
            issues.append(f"{where} needs the reference parameter {reference_name!r}")
        elif reference.unit != construction.coordinate.unit:
            issues.append(f"{prefix}:{reference_name} must be in {construction.coordinate.unit!r}")
        elif construction.coordinate is StallCoordinate.H_HAT and reference.datum is None:
            issues.append(f"{prefix}:{reference_name} has no datum, so the stall threshold would have none")
    return issues


class ThresholdConstructionReport(ContractModel):
    """Prior diagnostics of one stall-threshold construction (independent marginals, Monte Carlo)."""

    coordinate: StallCoordinate
    """Stall coordinate."""
    margin_parameter: Identifier
    """Margin parameter m (> 0)."""
    reference_parameter: Identifier
    """Reference parameter: static ride height at the station or the reference area ratio."""
    threshold_definition: NonEmptyStr
    """The threshold in terms of the two parameters, with datum and station."""
    datum: Datum | None
    """Datum of the height threshold h_s0 (``None`` for the area ratio)."""
    station: Identifier | None
    """Station of the height threshold (``None`` for the area ratio)."""
    margin_support: tuple[float, float]
    """Support of the margin prior (lower > 0 by construction)."""
    p_stalled_at_reference: ProbabilityEstimate
    """P(zeta_ref > zeta_s0): the floor already stalled at the reference attitude (0 by construction)."""
    p_reference_inside_hysteresis_band: ProbabilityEstimate | None
    """P(m < Delta): the reference attitude lies inside the loop band, where an unknown history is initialized on the
    low branch (``docs/equations.md`` §5); ``None`` without a loop-width parameter."""
    p_threshold_at_or_below_plank_contact: ProbabilityEstimate | None
    """Gap only: P(h_s0 <= t_pl,new), a threshold the reference plane cannot reach before the new plank touches the road
    (a floor that cannot stall within reach)."""
    p_stalled_at_static_rake_if_rake_is_absolute: ProbabilityEstimate | None
    """Sensitivity to the convention: P(m + beta_theta theta_static < 0) if theta_rake were the absolute static rake
    theta_static = (RH_rear - RH_front) / wheelbase instead of the change from the reference attitude; ``None`` when a
    needed parameter is missing."""


def threshold_construction_reports(
    pack: VehiclePack, settings: MonteCarloSettings | None = None
) -> tuple[ThresholdConstructionReport, ...]:
    """Monte Carlo diagnostics of every well-formed threshold construction of ``pack``."""
    config = settings if settings is not None else MonteCarloSettings()
    reports: list[ThresholdConstructionReport] = []
    for construction in STALL_THRESHOLD_CONSTRUCTIONS:
        margin_spec = pack.find_parameter(construction.margin_name)
        if margin_spec is None:
            continue
        reference_name = construction.reference_name(margin_spec)
        reference_spec = pack.find_parameter(reference_name) if reference_name is not None else None
        if reference_name is None or reference_spec is None:
            continue
        margin = _draw(pack, construction.margin_name, config, "floor_state")
        reference = _draw(pack, reference_name, config, "floor_state")
        gap = construction.coordinate is StallCoordinate.H_HAT
        zeta_reference = -reference if gap else reference
        zeta_threshold = zeta_reference + margin
        in_band = None
        if pack.find_parameter(construction.loop_width_name) is not None:
            loop_width = _draw(pack, construction.loop_width_name, config, "floor_state")
            in_band = _probability(margin < loop_width)
        below_contact = None
        if gap:
            thickness = _draw(pack, PLANK_THICKNESS_NEW, config, "floor_state")
            below_contact = _probability(reference - margin <= thickness)
        absolute_rake = None
        rear_name = "static_ride_height_rear_axle"
        needed = (construction.rake_shift_name, WHEELBASE, "static_ride_height_front_axle", rear_name)
        if all(pack.find_parameter(name) is not None for name in needed):
            rake_shift = _draw(pack, construction.rake_shift_name, config, "floor_state")
            wheelbase = _draw(pack, WHEELBASE, config, "floor_state")
            front = _draw(pack, "static_ride_height_front_axle", config, "floor_state")
            rear = _draw(pack, rear_name, config, "floor_state")
            absolute_rake = _probability(margin + rake_shift * (rear - front) / wheelbase < 0.0)
        if gap:
            definition = (
                f"h_s0 = {reference_name} - {construction.margin_name} (datum {reference_spec.datum}, station "
                f"{margin_spec.station}); zeta = -h_hat at that station, zeta_s0 = -h_s0; in height terms "
                "h_s = h_s0 - beta_theta theta_rake + beta_phi |phi| - beta_Re ln(Re/Re0) with the attitude measured "
                "from the reference attitude"
            )
        else:
            definition = (
                f"zeta_s0 = {reference_name} + {construction.margin_name}; "
                "zeta_s = zeta_s0 + beta_theta theta_rake - beta_phi |phi| + beta_Re ln(Re/Re0) with the attitude "
                "measured from the reference attitude"
            )
        reports.append(
            ThresholdConstructionReport(
                coordinate=construction.coordinate,
                margin_parameter=construction.margin_name,
                reference_parameter=reference_name,
                threshold_definition=definition,
                datum=reference_spec.datum if gap else None,
                station=margin_spec.station if gap else None,
                margin_support=margin_spec.effective_prior.support(),
                p_stalled_at_reference=_probability(zeta_reference > zeta_threshold),
                p_reference_inside_hysteresis_band=in_band,
                p_threshold_at_or_below_plank_contact=below_contact,
                p_stalled_at_static_rake_if_rake_is_absolute=absolute_rake,
            )
        )
    return tuple(reports)


# ---------------------------------------------------------------------------------------------------------------------
# Geometric consistency under the axle-datum assumption (ADR-0015; M1 review finding 58)
# ---------------------------------------------------------------------------------------------------------------------


class HolePlacementReport(ContractModel):
    """Whether every X_F-located designated hole lies on the plank when X_R = X_F - wheelbase (ADR-0015)."""

    assumption: NonEmptyStr
    """The assumption the check depends on."""
    adr_refs: tuple[AdrRef, ...]
    """ADRs recording the assumption."""
    applicable: bool
    """False when the pack lacks holes, plank edges or a wheelbase."""
    min_wheelbase_m: float | None = None
    """Smallest wheelbase with every hole (centre +/- radius) between the plank edges [m]."""
    front_edges_clear: bool | None = None
    """True when every hole's front edge lies behind the plank front edge (independent of the wheelbase)."""
    wheelbase_support_m: tuple[float, float] | None = None
    """Support of the wheelbase prior [m]."""
    p_all_holes_on_plank: ProbabilityEstimate | None = None
    """P(wheelbase >= min_wheelbase_m) under the wheelbase prior."""
    detail: NonEmptyStr
    """Human-readable explanation."""


def hole_placement_report(pack: VehiclePack, settings: MonteCarloSettings | None = None) -> HolePlacementReport:
    """Check that designated holes lie on the plank for every wheelbase draw under the axle-datum assumption."""
    config = settings if settings is not None else MonteCarloSettings()
    assumption = "X_F and X_R originate at the front and rear axle centre lines, so X_F = wheelbase + X_R"
    front_edge = pack.find_parameter("plank_front_edge_x_from_xf")
    rear_edge = pack.find_parameter("plank_rear_edge_x_from_xr")
    wheelbase = pack.find_parameter(WHEELBASE)
    holes = [hole for hole in pack.plank.holes if hole.position.x_datum is FiaLongitudinalDatum.XF]
    if not holes or front_edge is None or rear_edge is None or wheelbase is None:
        return HolePlacementReport(
            assumption=assumption,
            adr_refs=(FIA_DATUM_ASSUMPTION_ADR,),
            applicable=False,
            detail="not applicable: the pack lacks X_F-located holes, plank edges or a wheelbase",
        )
    rear_limit = max(hole.position.x_m + 0.5 * hole.diameter_m for hole in holes)
    front_limit = min(hole.position.x_m - 0.5 * hole.diameter_m for hole in holes)
    min_wheelbase = rear_limit - rear_edge.nominal
    front_clear = front_limit >= front_edge.nominal - _GEOMETRY_TOLERANCE_M
    draws = _draw(pack, WHEELBASE, config, "hole_placement")
    on_plank = draws >= min_wheelbase - _GEOMETRY_TOLERANCE_M
    return HolePlacementReport(
        assumption=assumption,
        adr_refs=(FIA_DATUM_ASSUMPTION_ADR,),
        applicable=True,
        min_wheelbase_m=min_wheelbase,
        front_edges_clear=front_clear,
        wheelbase_support_m=wheelbase.effective_prior.support(),
        p_all_holes_on_plank=_probability(on_plank if front_clear else np.zeros(draws.size, dtype=np.bool_)),
        detail=(
            f"rearmost hole edge at X_F = {rear_limit:.4f} m and plank rear edge at X_R = {rear_edge.nominal:.4f} m "
            f"need a wheelbase of at least {min_wheelbase:.4f} m; foremost hole edge at X_F = {front_limit:.4f} m "
            f"versus plank front edge at X_F = {front_edge.nominal:.4f} m"
        ),
    )


def _hole_placement_issues(pack: VehiclePack, report: HolePlacementReport) -> list[str]:
    if not report.applicable or report.min_wheelbase_m is None or report.wheelbase_support_m is None:
        return []
    issues: list[str] = []
    if report.front_edges_clear is False:
        issues.append(f"{pack.pack_id}: a designated hole reaches ahead of the plank front edge")
    if report.wheelbase_support_m[0] < report.min_wheelbase_m - _GEOMETRY_TOLERANCE_M:
        issues.append(
            f"{pack.pack_id}:geometry.wheelbase prior reaches {report.wheelbase_support_m[0]!r} m, below the "
            f"{report.min_wheelbase_m:.4f} m that keeps every designated hole on the plank under "
            f"{FIA_DATUM_ASSUMPTION_ADR}"
        )
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# Regulation bounds on contact priors (F1 2023 front-plank load test; M1 review finding 60)
# ---------------------------------------------------------------------------------------------------------------------

F1_FRONT_PLANK_LOAD_LINE: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 0.0),
    (0.001, 0.0),
    (0.005, 4000.0),
    (0.025, 6000.0),
)
"""Minimum front-plank resistance of FIA F1 TR 2023 Iss.4 Art. 3.15.6 as (deflection [m], load [N]) breakpoints
(``docs/knowledge_base.md`` vehicle-section verifier note, no fact id): the plank must resist a load on or above it."""
_PLANK_LOAD_LINE_MARKER: Final[str] = "Art. 3.15.6"


class PlankLoadLineReport(ContractModel):
    """Compliance of the plank contact priors F_c = k_c <delta - delta_db>+ with a minimum-resistance load line."""

    article: NonEmptyStr
    """Regulation article of the load line."""
    line_points: tuple[tuple[float, float], ...]
    """Breakpoints (deflection [m], load [N])."""
    p_compliant: ProbabilityEstimate
    """P(F_c(delta) >= line(delta) for every delta on the line) under the independent contact priors."""
    p_dead_band_beyond_line_knee: ProbabilityEstimate
    """P(delta_db > first loaded breakpoint)."""
    p_stiffness_below_line_slope: ProbabilityEstimate
    """P(k_c < slope of the first loaded segment)."""


def plank_load_line_report(pack: VehiclePack, settings: MonteCarloSettings | None = None) -> PlankLoadLineReport | None:
    """Load-line compliance of the contact priors when both cite Art. 3.15.6; ``None`` otherwise."""
    config = settings if settings is not None else MonteCarloSettings()
    stiffness_spec = pack.find_parameter("plank_contact_stiffness")
    dead_band_spec = pack.find_parameter("plank_contact_dead_band")
    if stiffness_spec is None or dead_band_spec is None:
        return None
    if not all(_PLANK_LOAD_LINE_MARKER in (spec.regulation_ref or "") for spec in (stiffness_spec, dead_band_spec)):
        return None
    stiffness = _draw(pack, stiffness_spec.name, config, "load_line")
    dead_band = _draw(pack, dead_band_spec.name, config, "load_line")
    deflections = np.array([point[0] for point in F1_FRONT_PLANK_LOAD_LINE], dtype=np.float64)
    loads = np.array([point[1] for point in F1_FRONT_PLANK_LOAD_LINE], dtype=np.float64)
    compliant = np.ones(stiffness.size, dtype=np.bool_)
    # F_c - line is piecewise linear with kinks at the breakpoints and at delta_db: checking those points is exact.
    for deflection, load in zip(deflections, loads, strict=True):
        compliant &= stiffness * np.maximum(deflection - dead_band, 0.0) >= load
    inside = (dead_band > deflections[0]) & (dead_band < deflections[-1])
    compliant &= ~inside | (np.interp(dead_band, deflections, loads) <= 0.0)
    knee_index = int(np.argmax(loads > 0.0)) - 1
    slope = (loads[knee_index + 1] - loads[knee_index]) / (deflections[knee_index + 1] - deflections[knee_index])
    return PlankLoadLineReport(
        article=f"FIA F1 TR 2023 Iss.4 {_PLANK_LOAD_LINE_MARKER}",
        line_points=F1_FRONT_PLANK_LOAD_LINE,
        p_compliant=_probability(compliant),
        p_dead_band_beyond_line_knee=_probability(dead_band > deflections[knee_index]),
        p_stiffness_below_line_slope=_probability(stiffness < slope),
    )


# ---------------------------------------------------------------------------------------------------------------------
# G1 completeness (orchestrator decision D10; M1 review finding 22)
# ---------------------------------------------------------------------------------------------------------------------


class G1Completeness(ContractModel):
    """G1 bookkeeping over the parameters, datum placements, hole positions and catalogue properties of a pack.

    Value or prior, status, provenance class and ground condition are required by the contract, so they are present on
    every parameter of a contract-valid pack; they are still counted so the report states them.
    """

    n_parameters: NonNegativeInt
    """Parameters counted: group parameters, datum placements, hole positions and catalogue entry properties."""
    n_with_value_or_prior: NonNegativeInt
    """Parameters with a value or a prior."""
    n_with_status: NonNegativeInt
    """Parameters with a status."""
    n_with_provenance_class: NonNegativeInt
    """Parameters with a provenance class."""
    n_with_ground_condition: NonNegativeInt
    """Parameters with a ground condition (moving, fixed, unknown, not_applicable)."""
    n_strict_source: NonNegativeInt
    """Parameters citing a KB fact id, a regulation reference, an ADR or a calibration record."""
    n_placeholder_rationale_only: NonNegativeInt
    """Placeholders whose only source is their explicit rationale in ``notes``."""
    strict_source_fraction: Probability
    """n_strict_source / n_parameters."""
    inclusive_fraction: Probability
    """Fraction with value or prior, status, provenance class, ground condition and a strict source or an explicit
    placeholder rationale (G1 requires 1.0)."""
    strict_source_fraction_by_group: dict[str, Probability]
    """Strict source fraction per group (``catalogue_properties`` for catalogue entry properties)."""
    placeholder_rationale_only: tuple[str, ...]
    """``group.name`` of the placeholders counted only through their rationale."""


def g1_completeness(pack: VehiclePack) -> G1Completeness:
    """Strict and inclusive G1 fractions of a pack."""
    entries: list[tuple[str, str, ParameterSpec]] = [
        (group, f"{group}.{spec.name}", spec) for group, spec in pack.iter_parameters()
    ]
    entries += [
        ("catalogue_properties", f"catalogue.{catalogue}.{entry}.{spec.name}", spec)
        for catalogue, entry, spec in pack.iter_catalogue_parameters()
    ]
    total = len(entries)

    def rationale(spec: ParameterSpec) -> bool:
        return spec.status is ParameterStatus.PLACEHOLDER and bool(spec.notes.strip())

    def described(spec: ParameterSpec) -> bool:
        return (
            spec.status in ParameterStatus
            and spec.provenance_class in ProvenanceClass
            and spec.ground_condition in GroundCondition
        )

    strict = [spec.has_source for _, _, spec in entries]
    rationale_only = [label for _, label, spec in entries if not spec.has_source and rationale(spec)]
    inclusive = sum(1 for _, _, spec in entries if described(spec) and (spec.has_source or rationale(spec)))
    by_group: dict[str, list[bool]] = defaultdict(list)
    for (group, _, _), has_strict in zip(entries, strict, strict=True):
        by_group[group].append(has_strict)
    return G1Completeness(
        n_parameters=total,
        n_with_value_or_prior=sum(1 for _, _, spec in entries if spec.value is not None or spec.prior is not None),
        n_with_status=sum(1 for _, _, spec in entries if spec.status in ParameterStatus),
        n_with_provenance_class=sum(1 for _, _, spec in entries if spec.provenance_class in ProvenanceClass),
        n_with_ground_condition=sum(1 for _, _, spec in entries if spec.ground_condition in GroundCondition),
        n_strict_source=sum(strict),
        n_placeholder_rationale_only=len(rationale_only),
        strict_source_fraction=sum(strict) / total if total else 0.0,
        inclusive_fraction=inclusive / total if total else 0.0,
        strict_source_fraction_by_group={group: sum(flags) / len(flags) for group, flags in by_group.items()},
        placeholder_rationale_only=tuple(rationale_only),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Pack audit summary
# ---------------------------------------------------------------------------------------------------------------------


class PositionSummary(ContractModel):
    """A datum placement or plank-hole ISO x position with its assumption status."""

    group: Literal["fia_frame", "plank_holes"]
    """Pseudo-group of the position."""
    name: Identifier
    """Parameter name."""
    status: ParameterStatus
    """Status."""
    nominal_m: float
    """Nominal ISO x [m]."""
    sigma_m: float
    """Prior standard deviation [m]."""
    adr_refs: tuple[AdrRef, ...]
    """ADRs the position depends on."""


class HoleSummary(ContractModel):
    """A designated plank hole with its purpose flags."""

    hole_id: Identifier
    """Hole id."""
    diameter_m: float
    """Diameter [m]."""
    x_datum: FiaLongitudinalDatum
    """FIA datum of the regulation coordinates."""
    x_m: float
    """FIA X from the datum [m]."""
    y_m: float
    """FIA Y [m]."""
    reference_plane_support: bool
    """Supports the reference plane."""
    wear_measurement: bool
    """Wear is measured at this hole."""


class PackAuditSummary(ContractModel):
    """Machine-readable audit of one vehicle pack (G1 bookkeeping, structural checks and prior diagnostics)."""

    pack_id: Identifier
    """Pack id."""
    version: SemVer
    """Pack content version."""
    contract_version: SemVer
    """Contract version the pack payload declares."""
    series: Series
    """Racing series."""
    role: PackRole
    """Pack role."""
    regulation_issue: NonEmptyStr
    """Regulation document and issue."""
    n_group_parameters: NonNegativeInt
    """Parameters in the nine parameter groups."""
    n_position_parameters: NonNegativeInt
    """Datum placements and hole ISO x positions."""
    n_catalogue_properties: NonNegativeInt
    """Physical properties of catalogue entries."""
    n_levers: NonNegativeInt
    """Setup levers."""
    n_catalogues: NonNegativeInt
    """Discrete catalogues."""
    n_plank_holes: NonNegativeInt
    """Designated plank holes."""
    status_counts: dict[str, int]
    """Parameter, position and catalogue-property counts per status."""
    provenance_counts: dict[str, int]
    """Parameter, position and catalogue-property counts per provenance class."""
    ground_condition_counts: dict[str, int]
    """Parameter, position and catalogue-property counts per ground condition."""
    g1_complete_fraction: Probability
    """Inclusive G1 fraction (same as ``g1.inclusive_fraction``)."""
    g1_strict_source_fraction: Probability
    """Strict G1 source fraction (same as ``g1.strict_source_fraction``)."""
    g1: G1Completeness
    """G1 bookkeeping."""
    uses_placeholder_catalogue: bool
    """True while any lever range or catalogue is a placeholder."""
    kb_fact_ids: tuple[KBFactId, ...]
    """Distinct KB facts cited anywhere in the pack."""
    positions: tuple[PositionSummary, ...]
    """Datum placements and hole positions."""
    plank_holes: tuple[HoleSummary, ...]
    """Designated plank holes and their purpose flags."""
    n_wear_measurement_holes: NonNegativeInt
    """Holes at which wear is measured."""
    datum_assumption_checks: tuple[AssumptionCheck, ...]
    """Assumption-tagged datum checks of the contract (ADR-0015)."""
    hole_placement: HolePlacementReport
    """Designated holes on the plank under the axle-datum assumption."""
    floor_state: tuple[ThresholdConstructionReport, ...]
    """Stall-threshold constructions and their prior diagnostics (decision D7)."""
    plank_load_line: PlankLoadLineReport | None
    """Plank contact priors against a cited minimum-resistance load line."""
    issues: tuple[str, ...]
    """Evidence and structural issues (empty for a clean pack)."""


def audit_pack(
    pack: VehiclePack,
    kb: KnowledgeBaseIndex,
    audits: RegulationAuditStore | None = None,
    settings: MonteCarloSettings | None = None,
) -> PackAuditSummary:
    """Count parameters, statuses, provenance classes and ground conditions; run every pack check and diagnostic."""
    store = audits if audits is not None else RegulationAuditStore(repo_root())
    config = settings if settings is not None else MonteCarloSettings()
    specs = [spec for _, spec in pack.iter_parameters()] + [spec for _, _, spec in pack.iter_catalogue_parameters()]
    fact_ids = {fact_id for citation in iter_pack_citations(pack) for fact_id in citation.kb_fact_ids}
    completeness = g1_completeness(pack)
    placement = hole_placement_report(pack, config)
    floor_state = threshold_construction_reports(pack, config)
    load_line = plank_load_line_report(pack, config)
    checks = pack.datum_assumption_checks()
    issues = check_pack_evidence(pack, kb, store)
    issues += check_plank_holes_against_audit(pack, store)
    issues += check_position_assumptions(pack)
    issues += check_ground_conditions(pack)
    issues += check_floor_state_construction(pack)
    issues += _hole_placement_issues(pack, placement)
    issues += [
        f"{pack.pack_id}: assumption check {check.check_id} fails ({check.detail})"
        for check in checks
        if check.applicable and check.passed is False
    ]
    issues += [
        f"{pack.pack_id}:{report.margin_parameter} leaves a stalled reference attitude with prior probability "
        f"{report.p_stalled_at_reference.value}"
        for report in floor_state
        if report.p_stalled_at_reference.value > 0.0
    ]
    if load_line is not None and load_line.p_compliant.value < 1.0:
        issues.append(
            f"{pack.pack_id}:plank contact priors cite {load_line.article} but only {load_line.p_compliant.value:.4f} "
            "of the draws respect its minimum-resistance line"
        )
    return PackAuditSummary(
        pack_id=pack.pack_id,
        version=pack.version,
        contract_version=pack.contract_version,
        series=pack.series,
        role=pack.role,
        regulation_issue=pack.regulation_issue,
        n_group_parameters=sum(len(group) for group in pack.parameter_groups().values()),
        n_position_parameters=sum(1 for _ in pack.iter_position_parameters()),
        n_catalogue_properties=sum(1 for _ in pack.iter_catalogue_parameters()),
        n_levers=len(pack.setup_space.levers),
        n_catalogues=len(pack.setup_space.catalogues),
        n_plank_holes=len(pack.plank.holes),
        status_counts=dict(sorted(Counter(str(spec.status) for spec in specs).items())),
        provenance_counts=dict(sorted(Counter(str(spec.provenance_class) for spec in specs).items())),
        ground_condition_counts=dict(sorted(Counter(str(spec.ground_condition) for spec in specs).items())),
        g1_complete_fraction=completeness.inclusive_fraction,
        g1_strict_source_fraction=completeness.strict_source_fraction,
        g1=completeness,
        uses_placeholder_catalogue=pack.setup_space.uses_placeholder_catalogue,
        kb_fact_ids=tuple(sorted(fact_ids, key=_fact_sort_key)),
        positions=tuple(
            PositionSummary(
                group="fia_frame" if group == "fia_frame" else "plank_holes",
                name=spec.name,
                status=spec.status,
                nominal_m=spec.nominal,
                sigma_m=spec.sigma,
                adr_refs=spec.adr_refs,
            )
            for group, spec in pack.iter_position_parameters()
        ),
        plank_holes=tuple(
            HoleSummary(
                hole_id=hole.hole_id,
                diameter_m=hole.diameter_m,
                x_datum=hole.position.x_datum,
                x_m=hole.position.x_m,
                y_m=hole.position.y_m,
                reference_plane_support=hole.reference_plane_support,
                wear_measurement=hole.wear_measurement,
            )
            for hole in pack.plank.holes
        ),
        n_wear_measurement_holes=len(pack.plank.holes_for_wear()),
        datum_assumption_checks=checks,
        hole_placement=placement,
        floor_state=floor_state,
        plank_load_line=load_line,
        issues=tuple(issues),
    )


def load_vehicle_pack(path: Path) -> VehiclePack:
    """Load and validate a vehicle pack; the file stem must equal the pack id."""
    pack = VehiclePack.model_validate(read_yaml(path))
    if pack.pack_id != path.stem:
        raise ValueError(f"{path}: pack_id {pack.pack_id!r} does not match the file name")
    return pack


# ---------------------------------------------------------------------------------------------------------------------
# Scenario configs (configs/scenarios/*.yaml; schema adtfs.contracts.scenario.ScenarioConfig)
# ---------------------------------------------------------------------------------------------------------------------


def load_scenario(path: Path) -> ScenarioConfig:
    """Load and validate a scenario config; the file stem must equal the scenario id."""
    scenario = ScenarioConfig.model_validate(read_yaml(path))
    if scenario.scenario_id != path.stem:
        raise ValueError(f"{path}: scenario_id {scenario.scenario_id!r} does not match the file name")
    return scenario


def _prior_location_numbers(spec: ParameterSpec) -> list[float]:
    """Values, means and bounds of a parameter's prior in its own unit (log-space and scale fields excluded)."""
    numbers: list[float] = []

    def collect(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"value", "mu", "lower", "upper", "spike_value"} and isinstance(value, int | float):
                    numbers.append(float(value))
                elif isinstance(value, dict):
                    collect(value)

    collect(spec.effective_prior.model_dump())
    return numbers


def check_scenario_leaks(packs: Iterable[VehiclePack], scenarios: Iterable[ScenarioConfig]) -> list[str]:
    """Flag pack parameters whose value, mean or prior bound equals a what-if scenario threshold or loss fraction."""
    heights: set[float] = set()
    losses: set[float] = set()
    for scenario in scenarios:
        if scenario.kind is not ScenarioKind.FLOOR_STALL_WHAT_IF:
            continue
        for variant in scenario.variants:
            if variant.thresholds is not None:
                heights.update((variant.thresholds.stall_onset.value_m, variant.thresholds.reattachment.value_m))
            losses.add(variant.downforce_loss_fraction_max)
    issues: list[str] = []
    for pack in packs:
        specs = [(f"{group}.{spec.name}", spec) for group, spec in pack.iter_parameters()]
        specs += [
            (f"catalogue.{cat}.{entry}.{spec.name}", spec) for cat, entry, spec in pack.iter_catalogue_parameters()
        ]
        for owner, spec in specs:
            targets = heights if spec.unit == "m" else losses if spec.unit == "1" and "loss" in spec.name else set()
            for number in _prior_location_numbers(spec):
                if any(math.isclose(number, target, rel_tol=0.0, abs_tol=_VALUE_TOLERANCE_ABS) for target in targets):
                    issues.append(f"{pack.pack_id}:{owner} reuses scenario value {number!r} (scenario-only values)")
    return issues


class ScenarioReferenceAttitude(ContractModel):
    """Prior probability that a what-if scenario's imposed thresholds already hold at a pack's static attitude."""

    scenario_id: Identifier
    """Scenario id."""
    pack_id: Identifier
    """Pack whose static ride-height and plank-thickness priors are used."""
    variant_id: Identifier
    """Scenario variant."""
    datum: Datum
    """Datum of the variant's thresholds."""
    location: RideHeightLocation
    """Ride-height location the thresholds are applied at."""
    static_ride_height_parameter: Identifier
    """Pack parameter giving the static ride height at the location (reference plane)."""
    stall_onset_m: float
    """Imposed stall-onset height in the variant datum [m]."""
    reattachment_m: float
    """Imposed reattachment height in the variant datum [m]."""
    p_stalled_at_reference: ProbabilityEstimate
    """P(RH_static(location) in the variant datum < stall onset)."""
    p_inside_band_at_reference: ProbabilityEstimate
    """P(stall onset <= RH_static(location) in the variant datum < reattachment)."""


def scenario_reference_attitudes(
    scenario: ScenarioConfig, packs: Mapping[str, VehiclePack], settings: MonteCarloSettings | None = None
) -> tuple[ScenarioReferenceAttitude, ...]:
    """Reference-attitude diagnostics of a floor-stall what-if for every applicable pack, variant and location."""
    config = settings if settings is not None else MonteCarloSettings()
    rows: list[ScenarioReferenceAttitude] = []
    if scenario.kind is not ScenarioKind.FLOOR_STALL_WHAT_IF:
        return ()
    for pack_id in scenario.applies_to_packs:
        pack = packs.get(pack_id)
        if pack is None:
            continue
        thickness = _draw(pack, PLANK_THICKNESS_NEW, config, "scenario", scenario.scenario_id)
        for location in scenario.ride_height_locations:
            name = f"static_ride_height_{location}"
            spec = pack.find_parameter(name)
            if spec is None or spec.datum is None:
                continue
            static = _draw(pack, name, config, "scenario", scenario.scenario_id)
            if spec.datum is Datum.PLANK_BOTTOM:
                static = static + thickness
            for variant in scenario.variants:
                if variant.thresholds is None:
                    continue
                height = static - thickness if variant.datum is Datum.PLANK_BOTTOM else static
                onset = variant.thresholds.stall_onset.value_m
                reattachment = variant.thresholds.reattachment.value_m
                rows.append(
                    ScenarioReferenceAttitude(
                        scenario_id=scenario.scenario_id,
                        pack_id=pack_id,
                        variant_id=variant.variant_id,
                        datum=variant.datum,
                        location=location,
                        static_ride_height_parameter=name,
                        stall_onset_m=onset,
                        reattachment_m=reattachment,
                        p_stalled_at_reference=_probability(height < onset),
                        p_inside_band_at_reference=_probability((height >= onset) & (height < reattachment)),
                    )
                )
    return tuple(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Circularity registry (configs/provenance/circularity.yaml; schema adtfs.contracts.registries.CircularityRegistry)
# ---------------------------------------------------------------------------------------------------------------------


def load_circularity_registry(path: Path | None = None) -> CircularityRegistry:
    """Load ``configs/provenance/circularity.yaml`` (or ``path``)."""
    registry_path = path if path is not None else repo_root() / CIRCULARITY_RELATIVE_PATH
    return CircularityRegistry.model_validate(read_yaml(registry_path))


def _pack_element_names(pack: VehiclePack) -> set[str]:
    return {citation.name for citation in iter_pack_citations(pack)}


def check_circularity(
    registry: CircularityRegistry, packs: Mapping[str, VehiclePack], kb: KnowledgeBaseIndex
) -> list[str]:
    """Cross-check the registry against the packs: facts exist, scopes hold, evaluation evidence never shapes priors."""
    issues: list[str] = []
    for item in registry.items:
        issues.extend(f"circularity:{item.item_id} cites unknown KB fact {f}" for f in item.kb_fact_ids if f not in kb)
        for pack_id in item.applies_to_packs:
            if pack_id not in packs:
                issues.append(f"circularity:{item.item_id} applies to unknown pack {pack_id!r}")
        for pack_id, name in item.pack_consumers():
            if pack_id != "*" and pack_id not in packs:
                issues.append(f"circularity:{item.item_id} consumer names unknown pack {pack_id!r}")
            elif pack_id != "*" and name != "*" and name not in _pack_element_names(packs[pack_id]):
                issues.append(f"circularity:{item.item_id} consumer names unknown element {pack_id}.{name}")
    for restriction in registry.scope_restrictions:
        issues.extend(
            f"scope restriction {restriction.restriction_id} cites unknown KB fact {f}"
            for f in restriction.kb_fact_ids
            if f not in kb
        )
    evaluation = [item for item in registry.items if item.role in EVALUATION_ROLES]
    priors = [item for item in registry.items if item.role is EvidenceRole.PRIOR]
    for pack_id, pack in sorted(packs.items()):
        for citation in iter_pack_citations(pack):
            where = f"{pack_id}:{citation.owner}"
            for restriction in registry.scope_restrictions:
                if restriction.violated_by(citation):
                    issues.append(f"{where} violates scope restriction {restriction.restriction_id}")
            for fact_id in citation.kb_fact_ids:
                blocking = [
                    item.item_id for item in evaluation if fact_id in item.kb_fact_ids and item.applies_to(pack_id)
                ]
                if not blocking:
                    continue
                declared = any(
                    fact_id in item.kb_fact_ids and item.applies_to(pack_id) and item.consumes(pack_id, citation.name)
                    for item in priors
                )
                if not declared:
                    issues.append(
                        f"{where} cites {fact_id}, which is evaluation evidence in {sorted(blocking)}, without a prior "
                        "item that declares this consumer on a separate subset"
                    )
    return issues


def unmatched_pack_consumers(registry: CircularityRegistry, packs: Mapping[str, VehiclePack]) -> list[str]:
    """Wildcard pack consumers (``pack:*.<name>`` or ``pack:<id>.*`` patterns) that match no element of any pack.

    Exact consumers naming a missing element are issues of :func:`check_circularity`; a wildcard that matches nothing
    usually points at a renamed parameter and silently stops declaring its consumer, so it is reported too.
    """
    names = {pack_id: _pack_element_names(pack) for pack_id, pack in packs.items()}
    unmatched: list[str] = []
    for item in registry.items:
        for pack_pattern, name_pattern in item.pack_consumers():
            if "*" not in pack_pattern and "*" not in name_pattern:
                continue
            if not any(
                fnmatch.fnmatchcase(pack_id, pack_pattern) and fnmatch.fnmatchcase(name, name_pattern)
                for pack_id, elements in names.items()
                for name in elements
            ):
                unmatched.append(
                    f"circularity:{item.item_id} consumer pack:{pack_pattern}.{name_pattern} matches no pack element"
                )
    return unmatched


# ---------------------------------------------------------------------------------------------------------------------
# Repository-level loading and audit
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepositoryConfigs:
    """Every pack, scenario and provenance registry of the repository, validated."""

    root: Path
    kb: KnowledgeBaseIndex
    packs: Mapping[str, VehiclePack]
    scenarios: Mapping[str, ScenarioConfig]
    circularity: CircularityRegistry
    kb_facts: KBFactRegistry | None


def load_repository_configs(root: Path | None = None, *, require_kb_facts: bool = True) -> RepositoryConfigs:
    """Load and validate ``configs/vehicles``, ``configs/scenarios`` and ``configs/provenance`` of ``root``."""
    base = root if root is not None else repo_root()
    packs = {path.stem: load_vehicle_pack(path) for path in sorted((base / VEHICLES_RELATIVE_DIR).glob("*.yaml"))}
    scenarios = {path.stem: load_scenario(path) for path in sorted((base / SCENARIOS_RELATIVE_DIR).glob("*.yaml"))}
    kb_facts_path = base / KB_FACTS_RELATIVE_PATH
    kb_facts = load_kb_fact_registry(kb_facts_path) if require_kb_facts or kb_facts_path.is_file() else None
    return RepositoryConfigs(
        root=base,
        kb=load_kb_index(base / KB_RELATIVE_PATH),
        packs=packs,
        scenarios=scenarios,
        circularity=load_circularity_registry(base / CIRCULARITY_RELATIVE_PATH),
        kb_facts=kb_facts,
    )


def collect_repository_citations(
    packs: Iterable[VehiclePack], scenarios: Iterable[ScenarioConfig], circularity: CircularityRegistry | None
) -> dict[str, set[str]]:
    """KB fact id -> citing configs (``pack:<id>``, ``scenario:<id>``, ``circularity:<item_id>``)."""
    citations: dict[str, set[str]] = defaultdict(set)
    for pack in packs:
        for citation in iter_pack_citations(pack):
            for fact_id in citation.kb_fact_ids:
                citations[fact_id].add(f"pack:{pack.pack_id}")
    for scenario in scenarios:
        for fact_id in scenario.kb_fact_ids:
            citations[fact_id].add(f"scenario:{scenario.scenario_id}")
    if circularity is not None:
        for item in circularity.items:
            for fact_id in item.kb_fact_ids:
                citations[fact_id].add(f"circularity:{item.item_id}")
        for restriction in circularity.scope_restrictions:
            for fact_id in restriction.kb_fact_ids:
                citations[fact_id].add(f"circularity:{restriction.restriction_id}")
    return dict(citations)


def _scenario_datum_table(scenario: ScenarioConfig, packs: Mapping[str, VehiclePack]) -> dict[str, Any]:
    """Every what-if variant converted to both datums with each applicable pack's new-plank thickness [m]."""
    table: dict[str, Any] = {}
    for pack_id in scenario.applies_to_packs:
        pack = packs.get(pack_id)
        if pack is None:
            continue
        thickness = pack.plank.thickness_new_m
        rows: dict[str, Any] = {"plank_thickness_new_m": thickness}
        for variant in scenario.variants:
            if variant.thresholds is None:
                continue
            for datum in (Datum.REFERENCE_PLANE, Datum.PLANK_BOTTOM):
                converted = variant.thresholds.to_datum(datum, thickness)
                rows[f"{variant.variant_id}_as_{datum}"] = {
                    "stall_onset_m": converted.stall_onset.value_m,
                    "reattachment_m": converted.reattachment.value_m,
                }
        table[pack_id] = rows
    return table


def audit_repository(root: Path | None = None, settings: MonteCarloSettings | None = None) -> dict[str, Any]:
    """JSON-serializable audit of every pack, scenario and registry with a flat list of issues."""
    config = settings if settings is not None else MonteCarloSettings()
    configs = load_repository_configs(root, require_kb_facts=False)
    store = RegulationAuditStore(configs.root)
    summaries = [audit_pack(pack, configs.kb, store, config) for pack in configs.packs.values()]
    issues: list[str] = [issue for summary in summaries for issue in summary.issues]
    citations = collect_repository_citations(configs.packs.values(), configs.scenarios.values(), configs.circularity)
    if configs.kb_facts is None:
        issues.append(f"{KB_FACTS_RELATIVE_PATH} is missing; run: {KB_FACTS_GENERATOR}")
    else:
        issues.extend(check_kb_fact_registry(configs.kb_facts, configs.kb, citations))
    issues.extend(check_circularity(configs.circularity, configs.packs, configs.kb))
    unmatched = unmatched_pack_consumers(configs.circularity, configs.packs)
    issues.extend(unmatched)
    issues.extend(check_scenario_leaks(configs.packs.values(), configs.scenarios.values()))
    for scenario in configs.scenarios.values():
        issues.extend(
            f"scenario:{scenario.scenario_id} applies to unknown pack {pack_id!r}"
            for pack_id in scenario.applies_to_packs
            if pack_id not in configs.packs
        )
        issues.extend(
            f"scenario:{scenario.scenario_id} cites unknown KB fact {fact_id}"
            for fact_id in scenario.kb_fact_ids
            if fact_id not in configs.kb
        )
    verdicts = Counter(str(configs.kb.fact(fact_id).verdict) for fact_id in citations if fact_id in configs.kb)
    g1_passed = all(summary.g1.inclusive_fraction == 1.0 for summary in summaries)
    return {
        "knowledge_base_sha256": configs.kb.sha256,
        "g1_pack_criterion": {
            "definition": (
                "every parameter, datum placement, hole position and catalogue property of every pack carries a value "
                "or prior, a status, a provenance class with its ground condition, and a source: a KB fact id, a "
                "regulation reference, an ADR or a calibration record (strict), or for a placeholder its explicit "
                "rationale (inclusive). G1 requires the inclusive fraction to be 1.0; the strict fraction is reported "
                "(orchestrator decision D10)."
            ),
            "required_inclusive_fraction": 1.0,
            "inclusive_fraction": {summary.pack_id: summary.g1.inclusive_fraction for summary in summaries},
            "strict_source_fraction": {summary.pack_id: summary.g1.strict_source_fraction for summary in summaries},
            "passed": g1_passed,
        },
        "packs": [summary.model_dump(mode="json") for summary in summaries],
        "scenarios": {
            scenario_id: {
                "kind": str(scenario.kind),
                "version": scenario.version,
                "contract_version": scenario.contract_version,
                "variants": [variant.variant_id for variant in scenario.variants],
                "datum_table": _scenario_datum_table(scenario, configs.packs),
                "reference_attitude": [
                    row.model_dump(mode="json") for row in scenario_reference_attitudes(scenario, configs.packs, config)
                ],
            }
            for scenario_id, scenario in configs.scenarios.items()
        },
        "kb_facts": {"cited_fact_count": len(citations), "cited_verdict_counts": dict(sorted(verdicts.items()))},
        "circularity": {
            "item_count": len(configs.circularity.items),
            "role_counts": dict(sorted(Counter(str(item.role) for item in configs.circularity.items).items())),
            "scope_restriction_count": len(configs.circularity.scope_restrictions),
            "unmatched_wildcard_consumers": unmatched,
        },
        "monte_carlo": {
            "draws": config.draws,
            "seed": config.seed,
            "note": "independent prior marginals (the pack contract has no joint prior); per-check seeds derived "
            "from the base seed and a SHA-256 of pack id, parameter and check",
        },
        "issues": issues,
        "passed": not issues and g1_passed,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Report file with source manifest (validation/reports/audit_packs.json)
# ---------------------------------------------------------------------------------------------------------------------

_MANIFEST_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    ("generator", "src/adtfs/core/packs.py"),
    ("generator", "src/adtfs/contracts/*.py"),
    ("input", "configs/vehicles/*.yaml"),
    ("input", "configs/scenarios/*.yaml"),
    ("input", "configs/provenance/*.yaml"),
    ("input", KB_RELATIVE_PATH),
    ("input", REGULATION_AUDIT_RELATIVE_PATH),
    ("input", "contracts/MANIFEST.json"),
)
_MANIFEST_PACKAGES: Final[tuple[str, ...]] = ("numpy", "scipy", "pydantic", "pyyaml")


def _git(root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout


def source_manifest(root: Path | None = None) -> dict[str, Any]:
    """SHA-256 of generating modules and inputs, tool and package versions, UTC time and the git dirty flag.

    ``git_dirty`` is true when any listed file is untracked or modified, or when git cannot be queried.
    """
    base = root if root is not None else repo_root()
    files: list[dict[str, str]] = []
    for role, pattern in _MANIFEST_PATTERNS:
        for path in sorted(base.glob(pattern)):
            if path.is_file():
                relative = path.relative_to(base).as_posix()
                files.append({"path": relative, "role": role, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    paths = [entry["path"] for entry in files]
    status = _git(base, "status", "--porcelain", "--untracked-files=all", "--", *paths)
    head = _git(base, "rev-parse", "HEAD")
    dirty_paths = sorted(line[3:].strip() for line in (status or "").splitlines() if line.strip())
    packages: dict[str, str] = {}
    for package in _MANIFEST_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not installed"
    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": AUDIT_REPORT_GENERATOR,
        "files": files,
        "sha256_note": "SHA-256 of the raw file bytes as read on this machine",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "contract_version": CONTRACT_VERSION,
        "git_head": (head or "").strip() or None,
        "git_dirty": status is None or bool(dirty_paths),
        "git_dirty_paths": dirty_paths,
    }


def build_audit_report(root: Path | None = None, settings: MonteCarloSettings | None = None) -> dict[str, Any]:
    """The ``audit_packs`` report: repository audit, G1 pack criterion and source manifest."""
    audit = audit_repository(root, settings)
    manifest = source_manifest(root)
    return {
        "report": "audit_packs",
        "gate": "G1",
        "milestone": "M1",
        "generated_utc": manifest["generated_utc"],
        "generated_by": AUDIT_REPORT_GENERATOR,
        "contract_version": CONTRACT_VERSION,
        **audit,
        "source_manifest": manifest,
    }


def write_audit_report(report: Mapping[str, Any], path: Path) -> None:
    """Write the report as indented JSON with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: ``audit``, ``report`` or ``write-kb-facts``."""
    parser = argparse.ArgumentParser(prog="python -m adtfs.core.packs", description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit", help="validate packs, scenarios and registries; print JSON to stdout")
    report_parser = commands.add_parser("report", help=f"write the G1 pack audit report ({AUDIT_REPORT_RELATIVE_PATH})")
    report_parser.add_argument("--output", type=Path, default=None, help="report path (default: the repository report)")
    for sub in (audit_parser, report_parser):
        sub.add_argument("--draws", type=int, default=DEFAULT_MONTE_CARLO_DRAWS, help="Monte Carlo draws per check")
        sub.add_argument("--seed", type=int, default=DEFAULT_MONTE_CARLO_SEED, help="Monte Carlo base seed")
    commands.add_parser("write-kb-facts", help=f"regenerate {KB_FACTS_RELATIVE_PATH} from the cited KB facts")
    args = parser.parse_args(argv)
    if args.command in ("audit", "report"):
        if args.draws < 1:
            parser.error("--draws must be positive")
        settings = MonteCarloSettings(draws=args.draws, seed=args.seed)
        if args.command == "audit":
            audit = audit_repository(settings=settings)
            sys.stdout.write(json.dumps(audit, indent=2) + "\n")
            return 0 if audit["passed"] else 1
        report = build_audit_report(settings=settings)
        target = args.output if args.output is not None else repo_root() / AUDIT_REPORT_RELATIVE_PATH
        write_audit_report(report, target)
        g1 = report["g1_pack_criterion"]
        sys.stdout.write(
            f"wrote {target}: G1 pack criterion {'passed' if g1['passed'] else 'FAILED'}, "
            f"{len(report['issues'])} issue(s), passed={report['passed']}\n"
        )
        return 0 if report["passed"] else 1
    configs = load_repository_configs(require_kb_facts=False)
    citations = collect_repository_citations(configs.packs.values(), configs.scenarios.values(), configs.circularity)
    registry = build_kb_fact_registry(configs.kb, citations)
    target = configs.root / KB_FACTS_RELATIVE_PATH
    write_kb_fact_registry(registry, target)
    sys.stdout.write(f"wrote {len(registry.facts)} KB facts to {target}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
