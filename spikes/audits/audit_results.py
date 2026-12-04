"""Audit 2 (M1, lane regs): public F2/F3 results documents for 2024 and 2025 at Barcelona, Red Bull Ring, Spa, Monza.

Run from the repository root::

    uv run --project spikes/audits python spikes/audits/audit_results.py

Scripted results retrieval is closed (orchestrator decision D4, licence register Q13), so this script makes **no network
request**. It regenerates ``sections.results`` of ``validation/reports/audit_regs_results_dem.json`` from

1. the series-site probes and the FIA decision-document listing recorded by the one network run of 2026-09-14
   (``series_sites``, ``fia_documents``; carried forward unchanged, with their original time stamp), and
2. the sample PDFs still stored under ``ADTFS_DATA_ROOT/raw/results``.

For every sample it picks the document again with :func:`pick_sample` (final classification, then a stewards'
decision in lieu of a final classification, then a provisional classification), parses the stored PDF when present,
brings its sidecar in line with the licence register and records per-value citations (document URL, SHA-256, table
page). A PDF whose timing table carries a reproduction/storage reservation is flagged ``remove_under_d4``; once it has
been removed from ``ADTFS_DATA_ROOT`` its values are carried forward from the run that parsed it, together with that
run's parser SHA-256. A picked document that was never stored is recorded as not retrieved; it is not fetched.

The network code that produced the listing (``probe_series_sites``, ``collect_listing``) is kept for traceability and
refuses to run while :data:`RESULTS_RETRIEVAL_ALLOWED` is False.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote

from audit_common import (
    TERMS_FIA_DOCUMENT,
    TERMS_PROMOTER_RESULTS,
    TERMS_PROMOTER_RESULTS_RESERVED,
    JsonDict,
    PoliteClient,
    SourceTerms,
    build_source_manifest,
    data_root,
    ensure_sidecar_terms,
    host_is_allowed,
    load_report_sections,
    rel_to_data_root,
    sha256_file,
    update_report,
    utc_now_iso,
    verify_sidecar,
)

# Orchestrator decision D4 (2026-09-16): no further scripted results retrieval. Changing this needs an owner decision.
RESULTS_RETRIEVAL_ALLOWED = False

FIA = "https://www.fia.com"
SERIES: dict[str, JsonDict] = {
    "F2": {"championship_slug": "formula-2-championship-44", "site": "https://www.fiaformula2.com"},
    "F3": {"championship_slug": "fia-formula-3-championship-1012", "site": "https://www.fiaformula3.com"},
}
SEASON_SLUGS: dict[int, str] = {2024: "season-2024-2043", 2025: "season-2025-2071"}
# Event labels on fia.com are venue names in 2025 ("Spielberg") and Grand Prix names in 2024 ("Austrian Grand Prix").
VENUES: dict[str, JsonDict] = {
    "barcelona": {
        "label_patterns": (r"\bbarcelona\b", r"\bspanish grand prix\b", r"\bcatalunya\b"),
        "site_slug": "barcelona",
    },
    "red_bull_ring": {
        "label_patterns": (r"\bspielberg\b", r"\baustrian grand prix\b", r"\bred bull ring\b"),
        "site_slug": "spielberg",
    },
    "spa": {"label_patterns": (r"\bspa\b", r"\bbelgian grand prix\b"), "site_slug": "spa-francorchamps"},
    "monza": {"label_patterns": (r"\bmonza\b", r"\bitalian grand prix\b"), "site_slug": "monza"},
}
# (series, season, venue, wanted sample kinds): the documents sampled by the 2026-09-14 run.
SAMPLES: tuple[tuple[str, int, str, tuple[str, ...]], ...] = (
    ("F2", 2025, "barcelona", ("qualifying_final", "feature_final", "technical_report_last")),
    ("F2", 2024, "monza", ("qualifying_final", "feature_final")),
    ("F3", 2025, "spa", ("qualifying_final", "feature_final", "feature_provisional")),
    ("F3", 2024, "red_bull_ring", ("qualifying_final", "feature_final")),
    # Title check: the only late "final classification" at this event is titled as a sprint race (possible mislabel).
    ("F3", 2024, "barcelona", ("doc:70",)),
)
# Preference order for a session classification: a stewards' decision in lieu of a final classification is the
# official closing document when no final classification is issued, so it ranks above a provisional classification.
SAMPLE_STATUS_PREFERENCE: dict[str, tuple[str | None, ...]] = {
    "qualifying_final": ("final", "decision_in_lieu_of_final", "provisional", None),
    "feature_final": ("final", "decision_in_lieu_of_final", "provisional", None),
    "feature_provisional": ("provisional",),
}
SAMPLE_SESSIONS: dict[str, tuple[str, ...]] = {
    "qualifying_final": ("qualifying",),
    "feature_final": ("feature", "race_2"),  # some seasons label the feature race only as "Race 2"
    "feature_provisional": ("feature", "race_2"),
}


# --------------------------------------------------------------------------------------------------------------------
# HTML parsing (pure functions, unit-tested)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DocRow:
    """One document listed on an FIA decision-document event page."""

    title: str
    url: str
    published: str | None

    @property
    def file_name(self) -> str:
        return unquote(self.url.rsplit("/", 1)[-1])


_OPTION_RE = re.compile(r'<option[^>]*value="([^"]*)"[^>]*>([^<]*)</option>', re.IGNORECASE)


def parse_event_options(page: str) -> dict[str, str]:
    """Map event label -> absolute event URL from the event drop-down of an FIA documents page."""
    events: dict[str, str] = {}
    for value, label in _OPTION_RE.findall(page):
        if "/event/" in value:
            events[html.unescape(label).strip()] = FIA + html.unescape(value)
    return events


def parse_season_options(page: str, championship_slug: str) -> dict[str, str]:
    """Map season label (e.g. 'SEASON 2024') -> absolute URL for one championship."""
    seasons: dict[str, str] = {}
    for value, label in _OPTION_RE.findall(page):
        text = html.unescape(label).strip()
        if championship_slug in value and text.upper().startswith("SEASON"):
            seasons[text.upper()] = FIA + html.unescape(value)
    return seasons


def parse_document_rows(page: str) -> list[DocRow]:
    """Extract (title, PDF URL, published time) for every document row of an FIA event page."""
    rows: list[DocRow] = []
    for chunk in re.split(r'<li class="document-row', page)[1:]:
        href = re.search(r'href="(/(?:system|sites/default)/files/decision-document/[^"]+)"', chunk)
        # Two markups exist: a field wrapper inside <div class="title"> (most pages) or plain text (some 2024 pages).
        title_block = re.search(
            r'<div class="title">(.*?)(?:<div class="panel-separator">|<div class="published">)', chunk, re.DOTALL
        )
        date = re.search(r'class="date-display-single"[^>]*>([^<]+)<', chunk)
        if href and title_block:
            title = re.sub(r"<[^>]+>", " ", title_block.group(1))
            path = quote(unquote(html.unescape(href.group(1))), safe="/")
            rows.append(
                DocRow(
                    title=re.sub(r"\s+", " ", html.unescape(title)).strip(),
                    url=FIA + path,
                    published=date.group(1).strip() if date else None,
                )
            )
    return rows


def match_venue(label: str) -> str | None:
    """Return the audited venue key for an FIA event label (word-boundary match), if any."""
    low = label.lower()
    for key, venue in VENUES.items():
        if any(re.search(pattern, low) for pattern in venue["label_patterns"]):
            return key
    return None


_TIMING_DETAIL_RE = re.compile(r"sector|speed ?trap|lap chart|lap analysis|history chart|fastest laps|lap times", re.I)


def classify_title(title: str) -> JsonDict:
    """Classify a document title into a coarse kind and, for classifications, session and status."""
    low = title.lower()
    info: JsonDict = {"kind": "other", "session": None, "status": None}
    in_lieu = "in lieu of" in low and "classification" in low
    if in_lieu:
        info["kind"] = "classification"
    elif re.search(r"\b(infringement|decision|summons|offence|no further action|right of review)\b", low):
        info["kind"] = "stewards"
    elif _TIMING_DETAIL_RE.search(low):
        info["kind"] = "timing_detail"
    elif re.search(r"classification|\bresults?\b", low):
        info["kind"] = "classification"
    elif re.search(r"\bgrid\b", low):
        info["kind"] = "starting_grid"
    elif "technical delegate" in low:
        info["kind"] = "technical_delegate_report"
    elif "championship" in low:
        info["kind"] = "championship_standings"
    elif "entry list" in low:
        info["kind"] = "entry_list"
    elif "circuit map" in low:
        info["kind"] = "circuit_map"
    elif "event notes" in low or "bulletin" in low or "pit procedures" in low:
        info["kind"] = "event_notes_or_bulletin"
    if info["kind"] in {"classification", "starting_grid", "timing_detail"}:
        if "practice" in low:
            info["session"] = "practice"
        elif "qualifying" in low:
            info["session"] = "qualifying"
        elif "sprint" in low:
            info["session"] = "sprint"
        elif "feature" in low:
            info["session"] = "feature"
        elif match := re.search(r"race\s*(\d)", low):
            info["session"] = f"race_{match.group(1)}"
        if in_lieu:
            info["status"] = "decision_in_lieu_of_final"
        elif "final" in low:
            info["status"] = "final"
        elif "provisional" in low:
            info["status"] = "provisional"
    return info


def session_from_heading(heading: str | None) -> str | None:
    """Session named by the table heading printed inside a classification PDF."""
    if not heading:
        return None
    low = heading.lower()
    for token, session in (
        ("feature race", "feature"),
        ("sprint race", "sprint"),
        ("qualifying", "qualifying"),
        ("practice", "practice"),
    ):
        if low.startswith(token):
            return session
    return None


def pick_sample(rows: list[DocRow], kind: str) -> DocRow | None:
    """Choose the document for a wanted sample kind.

    Session kinds try the statuses of :data:`SAMPLE_STATUS_PREFERENCE` in order (final, decision in lieu of final,
    provisional, unlabelled) across the sessions of :data:`SAMPLE_SESSIONS`, so a stewards' decision in lieu of a final
    classification is preferred over a provisional classification of the same race.
    """
    if kind.startswith("doc:"):
        prefix = f"Doc {kind.split(':', 1)[1]} -"
        return next((row for row in rows if row.title.startswith(prefix)), None)
    classified = [(row, classify_title(row.title)) for row in rows]
    if kind == "technical_report_last":
        reports = [row for row, info in classified if info["kind"] == "technical_delegate_report"]

        def number(row: DocRow) -> int:
            found = re.findall(r"(\d+)\s*$", row.title)
            return int(found[-1]) if found else 0

        return max(reports, key=number) if reports else None
    sessions = SAMPLE_SESSIONS[kind]
    for status in SAMPLE_STATUS_PREFERENCE[kind]:
        for session in sessions:
            for row, info in classified:
                if info["kind"] == "classification" and info["session"] == session and info["status"] == status:
                    return row
    return None


# --------------------------------------------------------------------------------------------------------------------
# PDF parsing
# --------------------------------------------------------------------------------------------------------------------


def time_to_seconds(token: str) -> float | None:
    """Parse 'm:ss.sss' or 'h:mm:ss.sss' (also 'mm:ss.sss') into seconds."""
    parts = token.split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None
    return None


_LAP = r"\d{1,2}:\d{2}\.\d{3}"
_DURATION = r"(?:\d{1,2}:)?\d{1,2}:\d{2}\.\d{3}"
_SESSION_ROW = re.compile(
    rf"^(?P<pos>\d{{1,2}})\s+(?P<no>\d{{1,2}})\s+(?P<names>.+?)\s+(?P<time>{_LAP})\s+(?P<laps>\d{{1,3}})\s+(?P<rest>.*)$"
)
_RACE_ROW = re.compile(
    rf"^(?P<pos>\d{{1,2}})\s+(?P<no>\d{{1,2}})\s+(?P<names>.+?)\s+(?P<laps>\d{{1,3}})\s+(?P<time>{_DURATION})\s*(?P<rest>.*)$"
)
_THREE_DECIMALS = re.compile(r"\b\d{1,3}\.\d{3}\b")
_HEADER_RE = re.compile(r"^NO\s+DRIVER\b")
# Any wording that reserves reproduction and storage in a retrieval system, and any copyright line of the form
# "(c) YYYY Holder" on its own line.
_NOTICE_RE = re.compile(r"reproduced[\s\S]{0,60}?stored in a retrieval system", re.IGNORECASE)
_HOLDER_RE = re.compile(r"^\s*©\s*(\d{4})\s+(\S[^\n]*?)\s*$", re.MULTILINE)


def parse_classification_text(pages: list[str]) -> JsonDict:
    """Summarise an F2/F3 classification table: header columns, classified rows and the P1 scalars.

    Practice/qualifying layout: ``NO DRIVER NAT TEAM TIME LAPS % GAP INT KM/H TIME OF DAY`` (TIME = best lap,
    KM/H = its average speed). Race layout: ``NO DRIVER NAT TEAM LAPS TIME GAP INT KM/H FASTEST ON PTS``. The leader
    has no GAP/INT, so values are located by pattern (the speed is the last three-decimal number before FASTEST /
    TIME OF DAY), never by fixed token position.
    """
    title = next((m.group(1).strip() for p in pages if (m := re.search(r"^Title\s+(.+)$", p, re.M))), None)
    joined = "\n".join(pages)
    header_line = next((ln.strip() for ln in joined.splitlines() if _HEADER_RE.match(ln.strip())), "")
    table_page = next(
        (
            index
            for index, page in enumerate(pages, start=1)
            if any(_HEADER_RE.match(ln.strip()) for ln in page.split("\n"))
        ),
        None,
    )
    columns = re.findall(r"TIME OF DAY|KM/H|%|[A-Z]+", header_line)
    race_layout = "FASTEST" in columns
    row_re = _RACE_ROW if race_layout else _SESSION_ROW
    rows = [m for ln in joined.splitlines() if (m := row_re.match(ln.strip()))]
    distance = re.search(r"Classification after (\d+) Laps? - ([\d.]+) km", joined)
    heading = re.search(
        r"^((?:Practice|Qualifying|Sprint Race|Feature Race)[^\n]*?Classification[^\n]*)$", joined, re.M
    )
    notice = _NOTICE_RE.search(joined)
    holder = _HOLDER_RE.search(joined)
    result: JsonDict = {
        "document_title": title,
        "table_heading": heading.group(1).strip() if heading else None,
        "table_page": table_page,
        "header_columns": columns,
        "layout": "race" if race_layout else ("session" if columns else None),
        "classified_rows_parsed": len(rows),
        "has_best_lap_time_column": (not race_layout) and "TIME" in columns,
        "has_fastest_lap_column": race_layout,
        "has_average_speed_column": "KM/H" in columns,
        "has_time_of_day_column": "TIME OF DAY" in columns,
        "has_sector_columns": bool(re.search(r"\bS[123]\b|SECTOR", header_line)),
        "has_speed_trap_column": bool(re.search(r"TRAP|\bST\b|TOP SPEED", header_line)),
        "header_laps_completed": int(distance.group(1)) if distance else None,
        "header_distance_km": float(distance.group(2)) if distance else None,
        "copyright_notice_restricts_reproduction_and_storage": notice is not None,
        "copyright_holder": f"{holder.group(2)} ({holder.group(1)})" if holder else None,
    }
    if distance:
        result["derived_lap_length_from_header_m"] = round(
            1000.0 * float(distance.group(2)) / int(distance.group(1)), 1
        )
    if not rows:
        return result
    first = rows[0]
    rest = first.group("rest")
    if race_layout:
        fastest = re.search(rf"({_LAP})\s+(\d{{1,3}})\b", rest)
        speed_zone = rest[: fastest.start()] if fastest else rest
        speeds = _THREE_DECIMALS.findall(speed_zone)
        total_s = time_to_seconds(first.group("time"))
        laps = int(first.group("laps"))
        speed = float(speeds[-1]) if speeds else None
        result.update(
            {
                "p1_laps": laps,
                "p1_race_time_s": total_s,
                "p1_average_speed_kmh": speed,
                "p1_fastest_lap_s": time_to_seconds(fastest.group(1)) if fastest else None,
                "p1_fastest_lap_on_lap": int(fastest.group(2)) if fastest else None,
            }
        )
        if total_s and speed and laps:
            result["derived_lap_length_from_speed_m"] = round(speed / 3.6 * total_s / laps, 1)
    else:
        time_of_day = re.search(r"\d{1,2}:\d{2}:\d{2}\s*$", rest)
        speed_zone = rest[: time_of_day.start()] if time_of_day else rest
        speeds = _THREE_DECIMALS.findall(speed_zone)
        best_s = time_to_seconds(first.group("time"))
        speed = float(speeds[-1]) if speeds else None
        result.update(
            {"p1_best_lap_s": best_s, "p1_laps": int(first.group("laps")), "p1_best_lap_average_speed_kmh": speed}
        )
        if best_s and speed:
            result["derived_lap_length_from_speed_m"] = round(speed / 3.6 * best_s, 1)
    return result


def parse_technical_report_text(pages: list[str]) -> JsonDict:
    """Which checks a Technical Delegate report lists (no measured values are published in these reports)."""
    text = re.sub(r"\s+", " ", " ".join(pages))
    return {
        "mentions_skid_plank_thickness_check": bool(re.search(r"skid planks?.{0,60}thickness", text, re.I)),
        "mentions_underfloor_height_check": bool(re.search(r"underfloor height", text, re.I)),
        "mentions_rear_wing_configuration_check": bool(re.search(r"rear wing configuration", text, re.I)),
        "mentions_sensor_declaration_check": bool(re.search(r"sensor declaration", text, re.I)),
        "mentions_cars_weighed": bool(re.search(r"cars were weighed", text, re.I)),
        "mentions_camber_check": bool(re.search(r"camber", text, re.I)),
        "numeric_plank_thickness_published": bool(re.search(r"\b\d\.\d\s*mm\b", text)),
    }


# Document values that are cited per document (derived quantities such as lap lengths are not document values).
CITED_FIELDS: tuple[str, ...] = (
    "table_heading",
    "header_laps_completed",
    "header_distance_km",
    "p1_best_lap_s",
    "p1_laps",
    "p1_best_lap_average_speed_kmh",
    "p1_race_time_s",
    "p1_average_speed_kmh",
    "p1_fastest_lap_s",
    "p1_fastest_lap_on_lap",
    "copyright_holder",
)


def citation_for(parsed: JsonDict, *, title: str, published: str | None, url: str, sha256: str, size: int) -> JsonDict:
    """Per-value citation block: each cited value with the document it comes from (URL, SHA-256, table page)."""
    return {
        "document_title": title,
        "document_published": published,
        "document_url": url,
        "document_sha256": sha256,
        "document_size_bytes": size,
        "table_page": parsed.get("table_page"),
        "values": {k: parsed[k] for k in CITED_FIELDS if parsed.get(k) is not None},
    }


def terms_for_sample(kind: str, parsed: JsonDict | None) -> SourceTerms:
    """Licence-register terms of a stored results document."""
    if kind == "technical_report_last":
        return TERMS_FIA_DOCUMENT
    if parsed and parsed.get("copyright_notice_restricts_reproduction_and_storage"):
        return TERMS_PROMOTER_RESULTS_RESERVED
    return TERMS_PROMOTER_RESULTS


def pdf_pages(path: Path) -> list[str]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


# --------------------------------------------------------------------------------------------------------------------
# Network collection (disabled by decision D4; kept to document how the carried listing was produced)
# --------------------------------------------------------------------------------------------------------------------


def _require_retrieval_allowed() -> None:
    if not RESULTS_RETRIEVAL_ALLOWED:
        raise RuntimeError("scripted results retrieval is disabled (orchestrator decision D4, licence register Q13)")


def probe_series_sites(client: PoliteClient) -> JsonDict:
    """Record what the official series websites expose for the audited seasons (disabled by D4)."""
    _require_retrieval_allowed()
    probes: list[JsonDict] = []
    for series, cfg in SERIES.items():
        site = cfg["site"]
        urls = [
            (f"{site}/robots.txt", "robots.txt"),
            (f"{site}/Results", "legacy results path named in docs/data_sources.md"),
            (f"{site}/en/racing/2024", "season calendar and results 2024"),
            (f"{site}/en/racing/2025", "season calendar and results 2025"),
            (f"{site}/en/racing/2026", "current season calendar (reference for the URL scheme)"),
        ]
        urls += [
            (f"{site}/en/racing/{season}/{VENUES[v]['site_slug']}", f"race page {season} {v}")
            for season in (2024, 2025)
            for v in VENUES
        ]
        for url, purpose in urls:
            result = client.request(url)
            entry: JsonDict = {"series": series, "purpose": purpose, **result.summary()}
            if purpose.startswith("current season") and result.ok:
                body = result.text
                api = re.search(r'core-fom-results.{0,1500}?baseUrl\\+":\\+"(https://[^"\\]+)', body, flags=re.DOTALL)
                entry["results_api_base_url"] = api.group(1) if api else None
                entry["results_api_host_allowlisted"] = bool(api and host_is_allowed(api.group(1).split("/")[2]))
                entry["results_api_requires_key"] = bool(re.search(r'\\+"key\\+":\{', body))
                entry["race_page_links"] = sorted(set(re.findall(r'href="(/en/racing/2026/[a-z\-]+)"', body)))
            probes.append(entry)
        timing = client.request(f"{site}/livetiming/index.html")
        hub = re.search(r"connectionHubUrl\s*=\s*'([^']+)'", timing.text) if timing.ok else None
        probes.append(
            {
                "series": series,
                "purpose": "public live timing page (SignalR stream, live sessions only; stream not requested)",
                **timing.summary(),
                "stream_hub_url": hub.group(1) if hub else None,
            }
        )
    return {"probes": probes}


def collect_listing(client: PoliteClient) -> JsonDict:
    """Walk the FIA decision-document archive per series, season and audited venue (disabled by D4)."""
    _require_retrieval_allowed()
    documents: JsonDict = {}
    for series, cfg in SERIES.items():
        slug = cfg["championship_slug"]
        for season, season_slug in SEASON_SLUGS.items():
            listing = client.request(f"{FIA}/documents/championships/{slug}/season/{season_slug}")
            events = parse_event_options(listing.text) if listing.ok else {}
            season_entry: JsonDict = {"listing": listing.summary(), "event_labels": sorted(events), "venues": {}}
            for label, event_url in sorted(events.items()):
                venue = match_venue(label)
                if venue is None:
                    continue
                page = client.request(event_url)
                rows = parse_document_rows(page.text) if page.ok else []
                kinds: dict[str, int] = {}
                classifications = []
                timing_detail = []
                for row in rows:
                    info = classify_title(row.title)
                    kinds[info["kind"]] = kinds.get(info["kind"], 0) + 1
                    if info["kind"] == "classification":
                        classifications.append({"title": row.title, "published": row.published, "url": row.url, **info})
                    if info["kind"] == "timing_detail":
                        timing_detail.append({"title": row.title, "url": row.url})
                season_entry["venues"][venue] = {
                    "event_label": label,
                    "event_url": event_url,
                    "fetch": page.summary(),
                    "documents_listed": len(rows),
                    "documents_by_kind": dict(sorted(kinds.items())),
                    "classification_documents": classifications,
                    "sessions_with_final_classification": sorted(
                        {c["session"] for c in classifications if c["status"] == "final" and c["session"]}
                    ),
                    "timing_detail_documents": timing_detail,
                    "format": "PDF (FIA stewards cover page + timing table)",
                }
            season_entry["venues_not_listed"] = [v for v in VENUES if v not in season_entry["venues"]]
            documents.setdefault(series, {})[str(season)] = season_entry
    return documents


# --------------------------------------------------------------------------------------------------------------------
# Offline regeneration
# --------------------------------------------------------------------------------------------------------------------


def results_dir() -> Path:
    return data_root() / "raw" / "results"


def listing_rows(fia_documents: JsonDict, series: str, season: int, venue: str) -> list[DocRow]:
    """Classification rows recorded for one series-season-venue by the listing run."""
    entry = fia_documents.get(series, {}).get(str(season), {}).get("venues", {}).get(venue, {})
    return [
        DocRow(title=d["title"], url=d["url"], published=d.get("published"))
        for d in entry.get("classification_documents", [])
    ]


def previous_sample_by_url(previous_samples: list[JsonDict], url: str) -> JsonDict | None:
    for sample in previous_samples:
        recorded = sample.get("document", {}).get("url") or sample.get("download", {}).get("url") or sample.get("url")
        if recorded == url:
            return sample
    return None


def regenerate_sample(
    series: str,
    season: int,
    venue: str,
    kind: str,
    *,
    rows: list[DocRow],
    previous_samples: list[JsonDict],
    parser_sha256: str,
) -> JsonDict:
    """One sample record: pick, parse the stored PDF or carry its citations forward, align the sidecar terms."""
    sample: JsonDict = {"series": series, "season": season, "venue": venue, "kind": kind}
    chosen = pick_sample(rows, kind)
    if chosen is None:  # kinds that are not classifications (TD report): reuse the document sampled in 2026-09-14
        old = next(
            (
                s
                for s in previous_samples
                if (s.get("series"), s.get("season"), s.get("venue"), s.get("kind")) == (series, season, venue, kind)
                and s.get("title")
            ),
            None,
        )
        if old is not None:
            url = old.get("document", {}).get("url") or old.get("download", {}).get("url") or old.get("url")
            chosen = DocRow(title=old["title"], url=url, published=old.get("published"))
    if chosen is None:
        sample["status"] = "not_listed"
        return sample
    sample.update({"title": chosen.title, "published": chosen.published, "url": chosen.url})
    path = results_dir() / series.lower() / str(season) / venue / chosen.file_name
    previous = previous_sample_by_url(previous_samples, chosen.url)
    document: JsonDict = {"path": rel_to_data_root(path), "file_present": path.exists()}
    if path.exists() and verify_sidecar(path):
        pages = pdf_pages(path)
        is_report = kind == "technical_report_last"
        parsed = parse_technical_report_text(pages) if is_report else parse_classification_text(pages)
        terms = terms_for_sample(kind, None if is_report else parsed)
        sha256, size = sha256_file(path), path.stat().st_size
        notes = f"FIA decision document '{chosen.title}' published {chosen.published}; {series} {season} {venue}"
        document.update(
            {
                "sha256": sha256,
                "size_bytes": size,
                "licence": terms.licence,
                "research_only": terms.research_only,
                "sidecar_terms_updated_this_run": ensure_sidecar_terms(path, terms, notes),
                "retention": "remove_under_d4" if terms is TERMS_PROMOTER_RESULTS_RESERVED else "retain",
            }
        )
        sample.update(
            {
                "status": "cited",
                "document": document,
                "page_count": len(pages),
                "parsed": parsed,
                "parse_record": {"parsed_utc": utc_now_iso(), "parser_sha256": parser_sha256, "carried": False},
            }
        )
        if not is_report:
            sample["citations"] = citation_for(
                parsed, title=chosen.title, published=chosen.published, url=chosen.url, sha256=sha256, size=size
            )
        return sample
    if previous is not None and "parsed" in previous:
        old_doc = previous.get("document") or previous.get("download") or {}
        old_record = previous.get("parse_record", {})
        reserved = bool(previous["parsed"].get("copyright_notice_restricts_reproduction_and_storage"))
        if path.exists():
            retention = "sidecar_unverified"
        else:
            retention = "removed_under_d4" if reserved else "missing_from_data_root"
        document.update(
            {"sha256": old_doc.get("sha256"), "size_bytes": old_doc.get("size_bytes"), "retention": retention}
        )
        sample.update(
            {
                "status": "cited",
                "document": document,
                "page_count": previous.get("page_count"),
                "parsed": previous["parsed"],
                "parse_record": {
                    "parsed_utc": old_record.get("parsed_utc"),
                    "parser_sha256": old_record.get("parser_sha256"),
                    "carried": True,
                },
            }
        )
        if "citations" in previous:
            sample["citations"] = previous["citations"]
        return sample
    document["retention"] = "never_stored"
    sample.update(
        {
            "status": "not_retrieved",
            "document": document,
            "reason": "picked after the corrected sample rule; scripted results retrieval is closed (decision D4)",
        }
    )
    return sample


SESSION_GROUPS: dict[str, set[str]] = {
    "practice": {"practice"},
    "qualifying": {"qualifying"},
    "sprint": {"sprint", "race_1"},
    "feature": {"feature", "race_2"},
}


def summarize(section: JsonDict) -> JsonDict:
    samples = section["samples"]
    parsed = [s["parsed"] for s in samples if "parsed" in s and s["kind"] != "technical_report_last"]
    fia_documents = section["fia_documents"]
    timing_docs = sum(
        len(v["timing_detail_documents"])
        for seasons in fia_documents.values()
        for entry in seasons.values()
        for v in entry["venues"].values()
    )
    venues_found = sum(len(entry["venues"]) for seasons in fia_documents.values() for entry in seasons.values())
    coverage: dict[str, int] = dict.fromkeys(SESSION_GROUPS, 0)
    for seasons in fia_documents.values():
        for entry in seasons.values():
            for venue_entry in entry["venues"].values():
                docs = venue_entry["classification_documents"]
                for group, names in SESSION_GROUPS.items():
                    wanted_status = {None} if group == "practice" else {"final", "decision_in_lieu_of_final"}
                    if any(d["session"] in names and d["status"] in wanted_status for d in docs):
                        coverage[group] += 1
    mismatches: list[JsonDict] = []
    corrected = dict(coverage)
    for sample in samples:
        heading = sample.get("parsed", {}).get("table_heading")
        heading_session = session_from_heading(heading)
        raw_session = classify_title(sample.get("title", ""))["session"]
        title_session = next((g for g, names in SESSION_GROUPS.items() if raw_session in names), None)
        if heading and heading_session and title_session and heading_session != title_session:
            mismatches.append(
                {
                    "series": sample["series"],
                    "season": sample["season"],
                    "venue": sample["venue"],
                    "listing_title": sample["title"],
                    "table_heading": heading,
                    "listing_session": title_session,
                    "document_session": heading_session,
                }
            )
            venue_docs = fia_documents[sample["series"]][str(sample["season"])]["venues"][sample["venue"]]
            already = any(
                d["session"] in SESSION_GROUPS[heading_session] and d["status"] == "final"
                for d in venue_docs["classification_documents"]
            )
            if not already and "final" in heading.lower():
                corrected[heading_session] += 1
    documents = [s.get("document", {}) for s in samples]
    return {
        "series_season_venues_expected": len(SERIES) * len(SEASON_SLUGS) * len(VENUES),
        "series_season_venues_found_on_fia_com": venues_found,
        "venue_seasons_with_final_classification_by_session": coverage,
        "listing_title_mismatches": mismatches,
        "venue_seasons_with_final_classification_by_session_after_title_checks": corrected,
        "samples_total": len(samples),
        "samples_cited": sum(1 for s in samples if s.get("status") == "cited"),
        "samples_not_retrieved": [
            f"{s['series']} {s['season']} {s['venue']} {s['kind']}: {s.get('title')}"
            for s in samples
            if s.get("status") == "not_retrieved"
        ],
        "samples_with_copyright_storage_restriction_notice": sum(
            1 for p in parsed if p.get("copyright_notice_restricts_reproduction_and_storage")
        ),
        "sample_files_present": sum(1 for d in documents if d.get("file_present")),
        "reserved_files_still_in_data_root": sum(
            1 for d in documents if d.get("retention") == "remove_under_d4" and d.get("file_present")
        ),
        "reserved_files_removed_from_data_root": sum(1 for d in documents if d.get("retention") == "removed_under_d4"),
        "results_network_requests_this_run": 0,
        "timing_detail_documents_found": timing_docs,
        "samples_with_best_or_fastest_lap": sum(
            1 for p in parsed if p.get("has_best_lap_time_column") or p.get("has_fastest_lap_column")
        ),
        "samples_with_sector_columns": sum(1 for p in parsed if p.get("has_sector_columns")),
        "samples_with_speed_trap_columns": sum(1 for p in parsed if p.get("has_speed_trap_column")),
        "availability": {
            "best_lap_times": "available: FIA final classification PDFs (practice, qualifying, races) on fia.com",
            "race_fastest_lap_and_lap_number": "available: race final classification PDFs on fia.com",
            "average_speed_of_best_lap": "available: KM/H column of practice/qualifying classifications",
            "best_sector_times": "unavailable from allowlisted, script-accessible sources (see series_sites)",
            "speed_traps": "unavailable from allowlisted, script-accessible sources (see series_sites)",
        },
    }


def regenerate(previous: JsonDict) -> JsonDict:
    """Rebuild the results section from the recorded listing and the stored sample PDFs (no network)."""
    if "fia_documents" not in previous or "series_sites" not in previous:
        raise SystemExit("no recorded FIA listing to regenerate from; scripted retrieval is closed (decision D4)")
    parser_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    listing_utc = previous.get("listing_generated_utc") or previous.get("generated_utc")
    section: JsonDict = {
        "generated_utc": utc_now_iso(),
        "mode": "offline regeneration: no network request (orchestrator decision D4, licence register Q13)",
        "listing_generated_utc": listing_utc,
        "listing_note": "series_sites and fia_documents: carried unchanged from the network run at that time",
        "series_sites": previous["series_sites"],
        "fia_documents": previous["fia_documents"],
        "listing_request_log": previous.get("listing_request_log") or previous.get("request_log", []),
        "samples": [],
    }
    previous_samples: list[JsonDict] = previous.get("samples", [])
    for series, season, venue, kinds in SAMPLES:
        rows = listing_rows(previous["fia_documents"], series, season, venue)
        for kind in kinds:
            section["samples"].append(
                regenerate_sample(
                    series,
                    season,
                    venue,
                    kind,
                    rows=rows,
                    previous_samples=previous_samples,
                    parser_sha256=parser_sha256,
                )
            )
    section["summary"] = summarize(section)
    return section


def main() -> None:
    previous = load_report_sections().get("results", {})
    section = regenerate(previous)
    section["source_manifest"] = build_source_manifest(["spikes/audits/audit_results.py"])
    path = update_report("results", section)
    print(f"wrote {path}")
    summary = section["summary"]
    for key in (
        "samples_total",
        "samples_cited",
        "samples_not_retrieved",
        "samples_with_copyright_storage_restriction_notice",
        "sample_files_present",
        "reserved_files_still_in_data_root",
        "reserved_files_removed_from_data_root",
    ):
        print(f"{key}: {summary[key]}")


if __name__ == "__main__":
    main()
