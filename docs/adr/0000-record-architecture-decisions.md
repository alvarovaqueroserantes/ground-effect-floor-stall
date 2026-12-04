# ADR-0000: Record architecture decisions

- **Status:** Accepted (M0)
- **Date:** 2026-09-14
- **Owner:** Orchestrator (`docs/adr/` in the `CLAUDE.md` ownership map)
- **Related:** all ADRs in this directory; `docs/adr/README.md`

## Context

AD-TFS PRISM-ROM is built by many parallel agents over milestones M0-M12 (`docs/roadmap.md`). Several decisions are
irreversible or contested: the streaming filter, the integrator, the floor-state structure, the validation standard,
the environment and licensing boundaries, and the deviation from the `instructions.md` CUDA/AMP wording. `CLAUDE.md`
requires "one ADR per irreversible or contested decision". The roadmap requires a waiver ADR, reviewed by the critics
and shown to the user, when a gate still fails after 3 fix rounds. Future ADRs are already named: an RM4 ADR if the G1
latency spike fails (`docs/validation_gates.md` G1), a synthetic-fallback ADR for AssettoCorsaGym (`docs/architecture.md`
override 4), and a transfer ADR before canonical-body loop evidence may enter the F2/F3 packs (`docs/architecture.md`
§5 item 7).

`docs/architecture.md` §5 numbers its key decisions 1-12, and `docs/equations.md` cites them as "ADR n". Files here use
four-digit ids (`ADR-NNNN`). `docs/adr/README.md` maps the two schemes.

## Decision

1. Each decision is one Markdown file `docs/adr/NNNN-kebab-case-title.md`. Numbers are never reused or renumbered.
2. Every ADR is in English and uses the template below. Target length is 40-120 lines.
3. **Status vocabulary:** `Proposed`, `Accepted (M<n>)`, `Accepted; <named item> pending <milestone or measurement>`,
   `Superseded by ADR-NNNN`, `Deprecated`. An accepted ADR is not rewritten. A change of decision means a new ADR that
   supersedes it; only status lines, cross-links and typos are edited in place. A result that the status names as
   pending (as in ADR-0010) is recorded in a dated `Amendment` section appended to that ADR.
4. **Evidence rule:** numbers in ADRs come only from `docs/knowledge_base.md` fact ids, gate specs
   (`docs/validation_gates.md`), `validation/reports/*.json`, or a named section of a repository document. Planning-phase
   probe timings are quoted with their conditions and are not gate evidence (`docs/architecture.md` "CPU kernel"). KB
   fact verdicts other than confirmed/corrected are flagged; REFUTED facts are never cited; unknowns are stated as
   unknown. Reports and deliverables stay bound by the stricter `CLAUDE.md` rule (validation reports or KB ids only).
5. **Who writes:** the orchestrator writes and merges ADRs. Waiver ADRs also need critic review and user visibility
   (`docs/roadmap.md`, per-milestone loop step 6).
6. **When to write one:** a frozen contract or gate changes; a fallback path is taken (RM4, synthetic T1); evidence
   crosses a registry boundary (dimension-tagged CFD, canonical body to F2/F3); a licence or tool boundary changes; the
   git or push policy changes; a measured result decides an open item (as in ADR-0010).
7. `docs/adr/README.md` is updated in the same change as any new or superseded ADR.

## Template

```markdown
# ADR-NNNN: <decision in one line>

- **Status:** Proposed | Accepted (M<n>) | Superseded by ADR-NNNN | Deprecated
- **Date:** YYYY-MM-DD
- **Owner:** <role>
- **Related:** <ADRs, gates (G#), ablations (B#), contracts>

## Context
<forces, constraints and the problem; cite KB ids and document sections>

## Decision
<what is decided, stated so a builder can implement and a reviewer can test it>

## Consequences
<what becomes easier or harder; invariants and gates this creates; costs and risks accepted>

## Alternatives considered
<each rejected option and why>

## Evidence / KB ids
<KB fact ids with verdict flags where weak; document sections; measured numbers with conditions>

## Revisit trigger
<observable conditions (gate results, new data, user decisions) that reopen the decision>
```

## Consequences

- Reviewers and critics can trace each architectural choice to evidence and to the gates that test it.
- Superseding instead of editing keeps the history needed by the claims critic and the mandate trace.
- The dual numbering (architecture §5 items vs `ADR-NNNN`) is a known source of confusion; the README mapping mitigates it.

## Alternatives considered

- **Decisions only inside `docs/architecture.md`.** Rejected: that file is a verbatim design-panel record plus overrides,
  so later changes would be hard to trace and it cannot carry per-decision status.
- **Free-form notes per milestone.** Rejected: no stable ids to cite from code, gates and reports.

## Evidence / KB ids

- `CLAUDE.md` ("Ownership map", "Forbidden actions"); `docs/roadmap.md` ("Per-milestone loop"); `docs/architecture.md`
  ("Lead-engineer overrides", §5, "CPU kernel"); `docs/validation_gates.md` ("Governance").
- KB verdict tags and the "never rely on REFUTED items" rule: `docs/knowledge_base.md` header.

## Revisit trigger

- The orchestration model changes (for example a remote CI or a shared decision log appears), or the user asks for a
  different decision-record format.
