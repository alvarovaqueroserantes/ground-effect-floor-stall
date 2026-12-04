# ADR-0019: Push enabled; supersedes ADR-0011's push-disabled guards

- **Status:** Accepted (M1, post close-out); its per-push authorization rule is superseded by ADR-0020 (2026-09-25)
- **Date:** 2026-09-16
- **Owner:** Orchestrator
- **Related:** Supersedes ADR-0011 (local git push disabled); partially superseded by ADR-0020; `CLAUDE.md` "Git rules"; global `~/.claude/CLAUDE.md`
  GitHub-account rules; gate G0; `.githooks/pre-push`; `.claude/settings.json`

## Context

- ADR-0011 disabled push by construction (`core.hooksPath` pre-push abort, push URL `DISABLED_NO_PUSH`, a
  `.claude/settings.json` deny rule) per the approved plan's user decision 2 ("local commits only, never push").
  Its own "Revisit trigger" anticipated exactly this: "the owner explicitly requests a push (then a superseding
  ADR records which account, branch and scope, and how the guards are lifted and restored)".
- On 2026-09-16, after the M1 close-out WIP commit (`f31ff4c`), Alvaro asked twice, explicitly, in chat to push
  the local `main` branch to `origin/main`, then explicitly asked to change the project policy to allow push
  when the assistant declined pending that confirmation.
- A first push attempt failed with "Repository not found" because the active `gh` CLI account was `arx`
  (`alvarovaqueroserantes`), not `personal` (`alvarovaqueroserantes`), the owner of `origin`. This matches the global
  `CLAUDE.md` rule: check `ghuse` before any remote GitHub operation and switch to the profile matching the
  remote owner.

## Decision

1. **Push to `origin` is allowed** for this repository, `github.com/alvarovaqueroserantes/ground-effect-floor-stall-problem-statement`
   (private, personal account). The three ADR-0011 guards are lifted:
   - `remote.origin.pushurl` reset from `DISABLED_NO_PUSH` back to the fetch URL.
   - `.githooks/pre-push` replaced with a no-op (`exit 0`) placeholder; `.githooks/pre-commit`'s lint/size checks
     are unchanged and still run.
   - The `.claude/settings.json` `deny` rule for `git push` / `PowerShell(git push:*)` removed.
2. **Account discipline stays in force** (global `CLAUDE.md`, unchanged by this ADR): before any push, verify the
   active `gh` account with `ghuse` and switch to `personal` if it does not match the remote owner; say so in the
   response. This ADR's push used `ghuse personal` after the account mismatch above.
3. **Push is still deliberate, not automatic.** Global `CLAUDE.md`: "Commits y push solo cuando Alvaro lo pida
   explícitamente." This repository does not push on every local commit; it pushes when asked, and local
   work-in-progress commits (like `f31ff4c`) are pushed as-is, labelled as WIP in their message, distinct from
   the milestone-gated squash commits `CLAUDE.md` still calls for.
4. Force-push (`--force` / `--force-with-lease`) and `--no-verify` remain off-limits unless Alvaro asks for that
   specific operation.
5. **G0 is updated to match**: `push_url_disabled`, `pre_push_hook_aborts` and `claude_deny_push` are replaced by
   `push_url_configured`, `pre_push_hook_passes` and `claude_push_not_denied`, which assert the new state instead
   of the old one. `origin_main_ancestor`, hooks path, local identity and the other G0 checks are unchanged.

## Consequences

- The repository's history is no longer local-only; once pushed, commits (including WIP ones) are visible on
  `origin/main` and, per the general git-history caveat, hard to fully retract.
- `.github/workflows/ci.yml` stays dormant (`CLAUDE.md` "the local gate runner is the CI"); pushing does not by
  itself add remote CI, and this ADR does not enable one.
- A future milestone-gated squash commit (once G1 passes) will itself need an explicit push request, per decision 3.

## Alternatives considered

- Keep push disabled and only hand the owner the manual commands to lift it themselves: rejected once Alvaro
  asked explicitly for a policy change rather than a one-off manual push, per ADR-0000 rule 6 ("the git or push
  policy changes" is a "when to write one" trigger) and ADR-0011's own revisit trigger.
- Auto-push on every future commit: rejected; the global `CLAUDE.md` rule ("solo cuando Alvaro lo pida
  explícitamente") is a standing cross-project rule this ADR does not override.

## Evidence

- This conversation (chat requests to push, then to change policy); `ghuse` output showing the `arx`/`personal`
  mismatch and the switch; `git push` result after the switch (recorded in the commit/session log, not a
  `validation/reports/*.json` file — this is a governance ADR, not a measured gate result).

## Revisit trigger

- The owner asks to disable push again, or to change the account/branch/scope this ADR covers.
