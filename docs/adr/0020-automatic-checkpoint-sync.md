# ADR-0020: Standing authorization to sync scoped task checkpoints

- **Status:** Accepted (M1, post close-out); partially supersedes ADR-0019
- **Date:** 2026-09-25
- **Owner:** Project owner
- **Related:** Partially supersedes ADR-0019; `CLAUDE.md` "Git rules"; `docs/roadmap.md` "Roadmap"; `.githooks/pre-commit`

## Context

The repository previously allowed pushes but required a new explicit owner request for each push (ADR-0019). That
policy left completed local work unpublished until a separate follow-up request. On 2026-09-25 the owner explicitly
requested that local project work be committed and pushed so the remote remains synchronized, and asked that development
continue under the existing milestone plan.

M1 is not yet complete: the current IMM latency report is `blocked_nonquiet`, no timed phases or valid p99 were produced,
and the G1 audit correctly remains failed on the IMM evidence. Publishing a checkpoint must therefore not imply that a
milestone passed.

## Decision

1. This is a standing, repository-scoped owner authorization to commit and push each coherent, task-scoped checkpoint
   without asking for per-push confirmation. It does not authorize automatic pushes in other repositories.
2. Run relevant local checks before publishing. If a milestone or required evidence is blocked, a checkpoint may still
   be published as `WIP`; its commit message and project status must state the exact blocker and must not claim completion.
3. Stage only changes belonging to the active task. Preserve unrelated local edits; if in-scope and unrelated changes
   cannot be separated safely, stop and report rather than publishing them together.
4. Push the current task branch to its matching `origin` branch. Do not merge feature/worktree branches merely to sync
   them; keep the existing review and milestone integration process.
5. Before every remote GitHub operation, run `ghuse` and verify the profile matches the remote owner (`personal` for
   `alvarovaqueroserantes`). Switch profiles with `ghuse` if necessary and report the switch.
6. Never force-push, bypass hooks, or have a gate push. Do not rewrite already-published history. Use follow-up commits;
   add a milestone-closeout commit after the milestone gate passes.
7. The GitHub Actions workflow remains manual-dispatch only. A push synchronizes Git history but does not launch remote
   CI; the local gate runner remains authoritative.

## Consequences

- The remote contains intermediate work as it is completed, including explicitly labelled WIP checkpoints.
- A pushed checkpoint is visible and difficult to retract; scope review, relevant tests, the account check and existing
  hooks remain mandatory.
- Milestone completion remains gate-driven. Publishing a WIP does not close M1 or authorize moving past a blocked gate.
- The previous ADR-0019 rule requiring a new owner prompt for every push is superseded; its permission to push and its
  account discipline remain in force.

## Alternatives considered

- **Keep asking before every push:** rejected by the owner's explicit standing authorization.
- **Push every file mutation immediately:** rejected; checkpoints must be coherent, scoped and validated, and unrelated
  local changes must remain untouched.
- **Force-update a single milestone squash commit:** rejected for already-published work because rewriting shared history
  conflicts with the no-force-push constraint.

## Evidence / KB ids

- Owner's explicit request on 2026-09-25 to keep the remote synchronized with local project work.
- Commit `0d2f62f` (`wip(m1): harden G1 and adopt cacheable QPC timing`) and its successful push to `origin/main`.
- `validation/reports/g1_audit.json`: G1 remains failed only on the blocked IMM evidence; the report is not a milestone pass.

## Revisit trigger

- The owner asks to revoke or change the standing synchronization authorization, its repository/branch scope, or its
  account requirements.
