"""Knowledge-base parsing: fact ids, verdict and confidence tags, and the strictness of the parser."""

from __future__ import annotations

import hashlib
import re

import pytest
from packs_testkit import ROOT, kb

from adtfs.core.packs import KB_RELATIVE_PATH, KBConfidence, KBVerdict, parse_knowledge_base

SECTION = "## Vehicle, regulation and suspension parameters [`vehicle`]\n\n### Facts\n"


def test_real_knowledge_base_parses_every_fact_line() -> None:
    index = kb()
    text = (ROOT / KB_RELATIVE_PATH).read_text(encoding="utf-8")
    fact_lines = re.findall(r"^\s*[-*]\s+`[a-z][a-z-]*-[0-9]{2,3}`", text, flags=re.MULTILINE)
    assert len(fact_lines) > 300
    assert len(index.facts) == len(fact_lines)
    assert index.sha256 == hashlib.sha256((ROOT / KB_RELATIVE_PATH).read_bytes()).hexdigest()
    assert "vehicle-03" in index
    assert "vehicle-99" not in index
    with pytest.raises(KeyError, match="vehicle-99"):
        index.fact("vehicle-99")


@pytest.mark.parametrize(
    ("fact_id", "verdict", "confidence", "critical", "verifies"),
    [
        ("vehicle-02", KBVerdict.CONFIRMED, KBConfidence.HIGH, True, True),
        ("vehicle-03", KBVerdict.CONFIRMED, KBConfidence.HIGH, True, True),
        ("vehicle-04", KBVerdict.UNCHECKED, KBConfidence.HIGH, False, False),
        ("vehicle-05", KBVerdict.CONFIRMED, KBConfidence.MEDIUM, False, True),
        ("vehicle-06", KBVerdict.CORRECTED, KBConfidence.MEDIUM, True, True),
        ("vehicle-14", KBVerdict.CORRECTED, KBConfidence.LOW, True, False),
        ("vehicle-18", KBVerdict.UNVERIFIABLE, KBConfidence.LOW, True, False),
        ("vehicle-22", KBVerdict.CONFIRMED, KBConfidence.LOW, False, False),
        ("aero-07", KBVerdict.UNVERIFIABLE, KBConfidence.HIGH, True, False),
        ("hysteresis-02", KBVerdict.CONFIRMED, KBConfidence.HIGH, True, True),
        ("src-aero-15", KBVerdict.UNCHECKED, KBConfidence.HIGH, False, False),
        ("telemetry-10", KBVerdict.CONFIRMED, KBConfidence.MEDIUM, False, True),
    ],
)
def test_fact_tags_match_the_knowledge_base(
    fact_id: str, verdict: KBVerdict, confidence: KBConfidence, critical: bool, verifies: bool
) -> None:
    fact = kb().fact(fact_id)
    assert (fact.verdict, fact.confidence, fact.critical) == (verdict, confidence, critical)
    assert fact.verifies_claims is verifies
    assert fact.topic == fact_id.rsplit("-", 1)[0]
    line = (ROOT / KB_RELATIVE_PATH).read_text(encoding="utf-8").splitlines()[fact.line - 1]
    assert f"`{fact_id}`" in line


def test_source_url_and_section_are_extracted() -> None:
    fact = kb().fact("vehicle-05")
    assert fact.source_url is not None
    assert fact.source_url.startswith("https://www.fiaformula2.com/")
    assert fact.section.startswith("Vehicle, regulation and suspension parameters")


def test_parser_reads_refuted_and_multiple_topics() -> None:
    text = (
        SECTION
        + "- `vehicle-01` [REFUTED/low] Wrong claim. <https://example.org/a>\n"
        + "- `vehicle-02` [corrected/medium/critical] Fixed claim <https://example.org/b> then <https://example.org/c>\n"
        + "## Curated sources sweep A [`src-aero`]\n"
        + "* `src-aero-01` [unverifiable/high] A starred bullet.\n"
        + "Not a fact: `vehicle-03` [confirmed/high] inline mention.\n"
    )
    facts = parse_knowledge_base(text)
    assert set(facts) == {"vehicle-01", "vehicle-02", "src-aero-01"}
    assert facts["vehicle-01"].verdict is KBVerdict.REFUTED
    assert not facts["vehicle-01"].verifies_claims
    assert facts["vehicle-02"].critical
    assert facts["vehicle-02"].source_url == "https://example.org/c"
    assert facts["src-aero-01"].topic == "src-aero"
    assert facts["src-aero-01"].source_url is None


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("- `vehicle-01` [confirmed/high]\n- `vehicle-01` [confirmed/high]\n", "duplicate"),
        ("- `vehicle-01` [confirmed]\n", "malformed"),
        ("- `vehicle-01` [confirmed/high/urgent]\n", "malformed"),
        ("- `vehicle-01` [maybe/high]\n", "unknown verdict"),
        ("- `vehicle-01` [confirmed/huge]\n", "unknown verdict"),
        ("- `aero-01` [confirmed/high]\n", "section topic"),
        ("- `physics-01` [confirmed/high]\n", "unknown topic"),
    ],
)
def test_parser_rejects_malformed_fact_lines(body: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_knowledge_base(SECTION + body)
