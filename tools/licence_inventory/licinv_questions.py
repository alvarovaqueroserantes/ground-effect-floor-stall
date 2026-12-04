"""Closure or carry-forward entries for licence questions Q1-Q23 of ``docs/license_register.md`` section 5.

Each entry is either ``closed`` (with the evidence and the named checks that must pass) or ``carried`` (with milestone,
owner and reason). A ``closed`` entry whose checks fail is reported as ``action_pending``: the decision exists but its
evidence on disk does not yet match it. Decisions D1-D12 are the orchestrator decisions for the M1 close-out
(2026-09-16).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal


@dataclass(frozen=True, slots=True)
class Carry:
    """Carry-forward of an open question to a named milestone."""

    milestone: str
    owner: str
    reason: str


@dataclass(frozen=True, slots=True)
class Question:
    """One licence question with its M1 resolution."""

    qid: str
    title: str
    status: Literal["closed", "carried"]
    resolution: str
    evidence: tuple[str, ...]
    decision_refs: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    carry: Carry | None = None
    rule_until_then: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)


STEWARD: Final = "data steward"

QUESTIONS: Final[tuple[Question, ...]] = (
    Question(
        "Q1",
        "Rights on F1 timing data accessed through FastF1",
        "closed",
        "No licence grant exists for the timing data (the data belongs to Formula 1; FastF1 is unofficial). The M1 "
        "rule "
        "is final for public F1 data: research-only proxy and validation bench, no redistribution of raw or derived "
        "data, no product input, no F1 logos; sidecar identifier LicenseRef-F1-timing-data-rights-unclear with "
        "research_only true. Any commercial or team use is Q18.",
        ("KB telemetry-17, telemetry-02, oss-01", "CLAUDE.md Mission and Forbidden actions", "register section 3.1"),
    ),
    Question(
        "Q2",
        "FastF1 cache versus the no-pickle rule",
        "closed",
        "HTTP-response caches that the ingest tool wrote on this machine with its JSON serializer are first-party data "
        "(D5). FastF1 .ff1pkl files are never written or loaded, and no cache written elsewhere is ever loaded.",
        (
            "tools/ingest_fastf1/src/adtfs_ingest/cache_policy.py",
            "ADTFS_DATA_ROOT/cache/fastf1 (JSON-serialized cache)",
        ),
        ("D5",),
        ("no_pickle_like_files_in_data_root", "fastf1_json_cache_present"),
    ),
    Question(
        "Q3",
        "OpenF1 API-data terms for commercial use",
        "carried",
        "Not needed for any M1-M11 use: OpenF1 is a research-only cross-check and no OpenF1 data is stored.",
        ("KB telemetry-16, oss-03", "sidecar audit: no OpenF1 source URL under ADTFS_DATA_ROOT"),
        carry=Carry(
            "M12", STEWARD, "Commercial API-data terms matter only for a commercial deliverable (release audit)."
        ),
        rule_until_then="Research only; ShareAlike; no live queries.",
    ),
    Question(
        "Q4",
        "GPL-3.0 ldparser invocation and exclusion of the AC-gym loader",
        "closed",
        "Option (b): ldparser is imported only inside the GPL-3.0-only converter tools/ld_convert, which runs as a "
        "separate process and exchanges files. Point (c) is confirmed by a static scan: no Python file outside the "
        "converter imports ldparser, and no file imports the AC-gym loader (motec_ldparser or assetto_corsa_gym).",
        (
            "tools/ld_convert/LICENSE-NOTICE.md",
            "tools/ld_convert/tests/test_boundary.py",
            "register sections 2.4 and 4",
        ),
        checks=("no_acgym_loader_or_ldparser_import_outside_converter",),
    ),
    Question(
        "Q5",
        "AssettoCorsaGym dataset terms and download scope",
        "closed",
        "D1 widens the scope for Dallara F317 BRN/RBR/MNZ human stints to .ld, .ldx and laps_info.csv (CC BY 4.0 "
        "metadata). data/paths.yml from the AC-gym code repository is a YAML index read with yaml.safe_load only. "
        ".pkl files are never downloaded. Attribution as in register section 3.1.",
        ("validation/reports/audit_acgym.json (downloads)", "KB groundtruth-12, groundtruth-13"),
        ("D1", "D5"),
        ("acgym_raw_files_within_scope", "no_pickle_like_files_in_data_root", "paths_yml_loaded_with_safe_load"),
    ),
    Question(
        "Q6",
        "Stale pickle-sandbox text",
        "closed",
        "docs/data_sources.md no longer describes a sandbox (data steward, M1). The G1 row of docs/validation_gates.md "
        "states that no .pkl is downloaded or deserialized. Remaining sandbox wording in docs/architecture.md and "
        "docs/roadmap.md sits in the verbatim design-panel text that override 4 at the head of both documents "
        "supersedes.",
        ("docs/architecture.md and docs/roadmap.md override 4", "CLAUDE.md Forbidden actions"),
        checks=("data_sources_has_no_sandbox_text", "validation_gates_g1_has_no_sandbox_load"),
    ),
    Question(
        "Q7",
        "Copernicus DEM licence and attribution wording",
        "carried",
        "The bucket readme states that GLO-30 Public and GLO-90 are free for the general public under the Copernicus "
        "DEM licence, but the licence page is on a host outside the allowlist, so the exact wording is not recorded.",
        ("docs/audits/copernicus_dem.md", "ADTFS_DATA_ROOT/raw/dem sidecars"),
        carry=Carry(
            "M2",
            STEWARD,
            "The M2 elevation layer is the first product use of tiles; the owner either allowlists the licence page "
            "host "
            "or records the wording from an allowlisted copy before then.",
        ),
        rule_until_then="Internal long-wavelength checks only; tiles are never redistributed.",
    ),
    Question(
        "Q8",
        "ODbL share-alike for OSM-derived track twins; Overpass usage policy",
        "carried",
        "No OSM-derived geometry leaves the workstation at M1.",
        ("KB track section Resources", "ADTFS_DATA_ROOT/raw/tracks/osm sidecars"),
        carry=Carry("M11", STEWARD, "Deliverables are the first place OSM-derived geometry could be published."),
        rule_until_then=(
            "OSM-derived geometry stays internal; figures carry the credit '(c) OpenStreetMap contributors'."
        ),
    ),
    Question(
        "Q9",
        "LGPL-3.0 variant of TUMFTM racetrack-database and its reading for CSV data",
        "carried",
        "The repository licence file was not stored at M1; sidecars keep LGPL-3.0.",
        ("KB track-01, oss-09", "ADTFS_DATA_ROOT/raw/tracks/tumftm sidecars"),
        carry=Carry("M2", STEWARD, "The M2 track twin is the first derived product built from the centerlines."),
        rule_until_then="Unmodified files, attribution, no redistribution.",
    ),
    Question(
        "Q10",
        "Jolpica-F1 data licence and rate limits",
        "carried",
        "Only per-circuit reference records (research-only metadata) are stored.",
        ("KB telemetry section Open questions", "ADTFS_DATA_ROOT/raw/tracks/jolpica sidecars"),
        carry=Carry("M2", STEWARD, "QSS calibration metadata at M2 is the first substantive use."),
        rule_until_then="Research only; 200 calls/h through FastF1; sidecars research_only true.",
    ),
    Question(
        "Q11",
        "Allowlist gaps",
        "closed",
        "D1: us.aws.cdn.hf.co is the Hugging Face LFS CDN, allowlisted as a redirect-only host reached only through "
        "redirects that start at huggingface.co; the 114 .ld files are accepted and sidecars record the final redirect "
        "host in a dedicated final_host field. The Hub API path of the dataset listing is spelled out. The one-off "
        "gist.github.com page access by the CFD lane is recorded as a deviation (only KB cfd-11 values are used, the "
        "scratch copy was deleted). RACECAR is not downloaded; the DFG 2D-2 page host stays off the list (KB cfd-09, "
        "cfd-10 values).",
        ("docs/data_sources.md Download allowlist", "docs/audits/cfd_toolchain_smoke.md", "audit_acgym.json downloads"),
        ("D1", "D5"),
        (
            "allowlist_names_redirect_only_hf_cdn",
            "sidecar_hosts_within_allowlist",
            "acgym_redirected_downloads_record_final_host",
            "racecar_not_downloaded",
        ),
    ),
    Question(
        "Q12",
        "Licences of unverified literature",
        "carried",
        "Values are cited per KB fact; no paper is redistributed.",
        ("register section 3.3",),
        carry=Carry("M11", STEWARD, "The technical report is the first document that could reproduce figures."),
        rule_until_then="Values cited and extracted only; figures redrawn, not reproduced; PDFs never redistributed.",
    ),
    Question(
        "Q13",
        "FIA, FIM and promoter terms",
        "closed",
        "D4: the five F3 classification PDFs that carry the Formula Motorsport Limited reproduction and storage "
        "reservation are deleted from ADTFS_DATA_ROOT with their sidecars; per-value citations with URL and SHA-256 "
        "stay "
        "in the regulations/results report. F2 results PDFs stay, with sidecars relabelled "
        "LicenseRef-promoter-copyright. No further scripted results retrieval. Test fixtures copied from any results "
        "PDF are replaced by synthetic rows.",
        ("validation/reports/audit_regs_results_dem.json (results)", "docs/audits/f2_f3_results_sources.md section 6"),
        ("D4",),
        ("f3_results_pdfs_removed", "f2_results_sidecars_relabelled"),
    ),
    Question(
        "Q14",
        "NVIDIA and Intel terms for the GPU stack",
        "carried",
        "The M1 inventory records the NVIDIA and Intel licence files inside the torch cu129 and warp-lang wheels and "
        "the 13 LicenseRef-NVIDIA-Proprietary nvidia-*-cu12 wheels of the WSL XLB venv. The display-driver package "
        "ships only third-party notices locally; its NVIDIA licence text is not stored on this workstation.",
        ("validation/reports/audit_licences.json environments and system_tools",),
        carry=Carry(
            "M10",
            STEWARD,
            "The CUDA comparator environments (triton-windows, onnxruntime-gpu) are created at M10; the driver terms "
            "are recorded then, together with any new NVIDIA wheels.",
        ),
        rule_until_then="Wheels, DLLs, drivers and environments are used unmodified and never redistributed.",
    ),
    Question(
        "Q15",
        "Deliverable toolchain licences (Typst, Manim/PyAV/FFmpeg, fonts, TinyCC)",
        "carried",
        "None of these tools is installed at M1.",
        ("register sections 2.3 and 4",),
        carry=Carry(
            "M11",
            STEWARD,
            "Typst, Manim CE, PyAV/FFmpeg and embedded fonts are installed for the M11 deliverables; TinyCC is checked "
            "when triton-windows is installed at M10.",
        ),
        rule_until_then="No toolchain binaries redistributed; the plotly.js MIT header stays in the inlined dashboard.",
    ),
    Question(
        "Q16",
        "Transitive inventory for every environment",
        "closed",
        "D5: the section 2.6 inventory reads installed metadata of every existing environment (main .venv, ingest, "
        "ld_convert, the uv cache environments and cached wheels, and the WSL XLB venv through wsl -d Ubuntu with its "
        "own Python) and flags every component outside the approved classes with a decision or a carry-forward. The "
        "comparator and video environments do not exist yet; the inventory is re-run when they are created.",
        ("validation/reports/audit_licences.json environments",),
        ("D5",),
        ("inventory_covers_all_existing_environments", "no_unresolved_inventory_flags"),
    ),
    Question(
        "Q17",
        "Docker Desktop and WSL2 terms",
        "closed",
        "D5: documented for personal research use on this workstation. Docker Desktop 4.48.0 ships the Docker "
        "Subscription Service Agreement, whose section 4.2 restricts use without a paid subscription to non-commercial "
        "open-source projects or commercial undertakings below 250 employees and USD 10 million annual revenue. WSL "
        "2.6.1.0 installs no licence file locally; the LICENSE of github.com/microsoft/WSL at tag 2.6.1 (stored "
        "with a sidecar under ADTFS_DATA_ROOT/cfd/smoke/licences) is the MIT licence. Ubuntu 26.04 LTS packages "
        "carry their own copyright files (inventoried). Re-checked before any team or commercial deployment (Q18).",
        ("C:/Program Files/Docker/Docker/frontend/resources/LICENSE.rtf", "WSL /usr/share/doc/*/copyright"),
        ("D5",),
        ("docker_subscription_agreement_recorded", "wsl_ubuntu_package_copyrights_inventoried"),
    ),
    Question(
        "Q18",
        "Research-only derived outputs in material shared with a team",
        "carried",
        "Nothing is shared with a team at M1.",
        ("docs/architecture.md Risks",),
        carry=Carry("M12", "orchestrator with legal review", "Sharing decisions belong to the release audit."),
        rule_until_then="Outputs derived from research-only inputs are labelled research-only; nothing is shared.",
    ),
    Question(
        "Q19",
        "Terms of user-supplied inputs (source #8, team export)",
        "carried",
        "No user input has arrived.",
        ("docs/data_sources.md Required user inputs",),
        carry=Carry(
            "M2",
            "data steward with the user",
            "M2 localization is the first milestone that would ingest a team export.",
        ),
        rule_until_then="Confidential; never committed; terms recorded before first use.",
    ),
    Question(
        "Q20",
        "Optional simulator recordings (EA F1 25, iRacing)",
        "carried",
        "Recording sessions is an open user decision; nothing is recorded.",
        ("KB groundtruth section Resources", "docs/architecture.md open decisions"),
        carry=Carry("M9", "orchestrator (user decision) with the data steward", "Studies at M9 are the first use."),
        rule_until_then="Nothing recorded or used until the terms are checked.",
    ),
    Question(
        "Q21",
        "TracingInsights files versus in-house recomputation",
        "closed",
        "In-house recomputation from FastF1 data following the method of KB telemetry-20, research only; no "
        "TracingInsights files are downloaded and no gist code is copied.",
        ("KB telemetry-20, oss-06", "sidecar audit"),
        checks=("tracinginsights_not_downloaded",),
    ),
    Question(
        "Q22",
        "Classification of GPL-with-exception and dual-licence components in wheels",
        "closed",
        "D5: class E is confirmed for GPL-with-exception and dual-licence components inside unmodified wheels (GCC "
        "runtime library in numpy and scipy; FreeType in matplotlib and pillow). The inventory itemizes each with its "
        "licence-file path.",
        ("validation/reports/audit_licences.json class_e_components",),
        ("D5",),
        ("class_e_components_itemized",),
    ),
    Question(
        "Q23",
        "Registration and pinning of packages added with uv run --with",
        "closed",
        "D5: packages used by any gate-counted script are pinned by a lock file. spikes/audits is its own uv project "
        "with a uv.lock that pins pdfplumber and httpx; jsonschema is in the main dev group and uv.lock.",
        ("pyproject.toml dev group", "spikes/audits/pyproject.toml and uv.lock"),
        ("D5",),
        ("jsonschema_locked_in_main_dev_group", "audits_project_lock_pins_packages"),
    ),
)


def evaluate_questions(checks: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Report entry per question; ``closed`` becomes ``action_pending`` when a named check fails or is missing."""
    rows: list[dict[str, Any]] = []
    for question in QUESTIONS:
        results = {
            name: dict(checks.get(name, {"passed": False, "detail": "check not computed"})) for name in question.checks
        }
        failing = sorted(name for name, result in results.items() if not result.get("passed"))
        status = "action_pending" if question.status == "closed" and failing else question.status
        row: dict[str, Any] = {
            "id": question.qid,
            "question": question.title,
            "status": status,
            "resolution": question.resolution,
            "decision_refs": list(question.decision_refs),
            "evidence": list(question.evidence),
            "checks": results,
            "failing_checks": failing,
        }
        if question.carry is not None:
            row["carried_to"] = {
                "milestone": question.carry.milestone,
                "owner": question.carry.owner,
                "reason": question.carry.reason,
            }
            row["rule_until_then"] = question.rule_until_then
        rows.append(row)
    return rows
