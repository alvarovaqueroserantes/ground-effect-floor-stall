# ADR-0011: Local git history on origin/main with push disabled by construction

- **Status:** Superseded by ADR-0019 (2026-09-16): push is now enabled at the owner's explicit request. The
  ancestry/identity/`pre-commit`-lint parts of this ADR still hold; only the three push-disabling guards changed.
- **Date:** 2026-09-14
- **Owner:** Orchestrator
- **Related:** ADR-0000; ADR-0019 (supersedes the push guards); gates G0, G12; lead-engineer overrides 1, 3 and 5;
  `CLAUDE.md` "Git rules"; `.githooks/`, `.claude/settings.json`, `.gitattributes`, `validation/gates/g0_env.py`

## Context

- `instructions.md` (Environmental Capabilities, item 3) asks for a local repository mapped to a remote GitHub
  repository, with autonomous commits at logical milestones.
- User decision 2 in the approved plan: local commits only, never push. The remote is a private repository whose
  `main` held only `README.md` at bootstrap (`design_panel.md` feasibility judge, "(1) ENVIRONMENT"). Building local
  history on `origin/main` (ancestry checked in G0) keeps any future push a fast-forward.
- Agents run with permission prompts skipped. The critic found that a `pre-push` hook is inert unless
  `core.hooksPath` is set, that `--no-verify` bypasses it, and that a G0 check phrased as "hook blocks push" invites an
  actual push against an authenticated private remote. A Windows checkout could also create CRLF churn, because the
  Git for Windows system config sets `core.autocrlf=true` (`docs/planning/design_panel.md` "Critic" must_fix 4;
  `docs/roadmap.md` "Git bootstrap", verified machine state).
- Override 3 (approved plan §3) requires `instructions.md` and `sources.md` to be committed unchanged. The G0 check
  `inputs_unchanged` compares their SHA-256 with the values pinned in `validation/gates/g0_env.py` (`INPUT_SHA256`),
  and G12 reproduces the non-CFD gates from a clean clone (`docs/validation_gates.md` G12). A read-only byte check at
  M0 found that every line of `instructions.md` ends in CRLF, while `sources.md` and `README.md` are LF only. Under
  `* text=auto eol=lf` alone, git would commit and check out `instructions.md` with LF, so a clean clone would fail
  `inputs_unchanged`. The critic's CRLF remark and the plan's bootstrap step (§6, `README.md -text` if needed)
  considered only `README.md`; `docs/roadmap.md` "Git bootstrap" names `-text` as the way to keep a file byte-identical.
- Multiple GitHub accounts exist on the machine; the global account and identity must not be switched
  (override 1; `CLAUDE.md`).

## Decision

1. **History:** the local `main` starts from `origin/main`. One squash commit to `main` per validated milestone,
   Conventional Commits, in English, ending with the `Co-Authored-By: Claude Opus 5 <user-b64709@example.com>` trailer.
   Builders work in worktrees outside the repository (`..\adtfs-wt\m{N}-{lane}`); worktree branches are transient.
2. **Push is impossible by construction, in four independent layers:**
   - `core.hooksPath=.githooks`, with `.githooks/pre-push` exiting non-zero and naming `CLAUDE.md`;
   - `git remote set-url --push origin DISABLED_NO_PUSH`, so fetch still works and push has no valid URL;
   - a project `.claude/settings.json` deny rule for `git push` in Bash and PowerShell (override 5);
   - `CLAUDE.md` prohibitions: never `git push`, never `--no-verify`, never edit `remote.origin.pushurl`, never change
     `core.hooksPath`.
3. **No gate ever runs `git push`.** The hook is verified by executing it directly and asserting a non-zero exit.
4. **Identity:** a repo-local identity only (override 1); the global gh account and global git identity are never
   switched; fetch credentials are scoped to the single command and never echoed, stored or placed in a URL.
5. **Line endings:** before the first commit, repo-local `core.autocrlf=false` and a `.gitattributes` with
   `* text=auto eol=lf`, CRLF only for `.bat`/`.cmd`, binary patterns, and, after the `*` rule, `instructions.md -text`
   and `sources.md -text`. Git then never converts the user inputs, so every commit and clean checkout keeps them
   byte-identical (override 3). `instructions.md` (CRLF) needs the exception; `sources.md` (LF) carries it as a guard.
   `README.md` is LF in the working tree; it gets `-text` only if the bootstrap `git ls-files --eol README.md` check
   shows a CRLF index eol (`docs/roadmap.md` "Git bootstrap").
6. **CI is local:** `uv run python -m validation.run_gates --milestone N` is the CI. Any `.github/workflows/ci.yml`
   stays dormant because nothing is pushed. `.githooks/pre-commit` refuses data/pickle/media artifacts and files over 5 MB and
   runs ruff on staged Python files.

## Consequences

- G0 acceptance: `git merge-base --is-ancestor origin/main HEAD`; `git config core.hooksPath` equals `.githooks`;
  `git remote -v` shows push URL `DISABLED_NO_PUSH`; running `.githooks/pre-push` directly exits non-zero;
  repo-local `core.autocrlf=false`; `.gitattributes` lists `instructions.md -text` and `sources.md -text` after the
  `*` rule; `git ls-files --eol instructions.md sources.md` shows `attr/-text` for both, with index eol `crlf` for
  `instructions.md` and `lf` for `sources.md`; `inputs_unchanged` passes, also on the G12 clean clone.
- Two G0 spec gaps should be closed before G0 is frozen. (1) The line-ending item of the G0 row in
  `docs/validation_gates.md` reads "`git ls-files --eol` reviewed (repo-local core.autocrlf=false, `.gitattributes`
  present)", and the `line_endings` check in `validation/gates/g0_env.py` only looks for `eol=lf`; neither tests the
  `-text` entries. (2) The approved plan's G0 row also requires the deny rule to be operative, and `docs/roadmap.md`
  asks for M0 verification that it is honoured in the chosen permission mode; the G0 row in `docs/validation_gates.md`
  does not list that check yet.
- The `.gitattributes` written at bootstrap has no `-text` entries yet and must be amended before the first commit.
  An input already staged under the `*` rule must then be re-staged (for example `git add --renormalize`), so the index
  holds its unconverted bytes.
- There is no off-machine copy of the history; loss of the local disk loses unpushed work. This follows from user
  decision 2 and is not mitigated by this ADR.
- Remote CI is unused; all quality evidence comes from local gate JSON reports.
- Parallel agents cannot publish partial work; integration happens only through orchestrator squash merges.

## Alternatives considered

- **Push milestones to the private remote.** Rejected by user decision 2 until the owner explicitly asks.
- **Hook only (no hooksPath, no URL guard).** Rejected: inert or bypassable (critic must-fix 4).
- **Removing the remote entirely.** Not chosen: fetch from `origin/main` is needed for the bootstrap ancestry check and
  keeps a future fast-forward push possible.
- **GitHub Actions as CI.** Rejected: nothing is pushed; the local gate runner replaces it.
- **Normalizing `instructions.md` to LF, or exempting only `README.md` (approved plan §6).** Rejected: override 3
  requires the inputs unchanged, the pinned SHA-256 would no longer match, and `README.md` is already LF.

## Evidence / KB ids

- No KB fact governs this decision; it rests on user decision 2, override 3 and the critic's verification.
- `instructions.md` item 3; `CLAUDE.md` "Git rules" and "Commands"; `docs/architecture.md` overrides 1, 3 and 5, §5
  item 11, "Revision notes" item 4; approved plan §3 and §6 (git bootstrap); `docs/roadmap.md` "Git bootstrap" and M0;
  `docs/validation_gates.md` G0, G12; `docs/planning/design_panel.md` "Critic" must_fix 4; repository files
  `.githooks/pre-push`, `.githooks/pre-commit`, `.claude/settings.json`, `.gitattributes`, `validation/gates/g0_env.py`
  (`INPUT_SHA256`, checks `line_endings` and `inputs_unchanged`).
- Read-only byte check at M0 of `instructions.md` (CRLF on every line), `sources.md` and `README.md` (LF only).

## Revisit trigger

- The owner explicitly requests a push (then a superseding ADR records which account, branch and scope, and how the
  guards are lifted and restored).
- Any guard is found missing or bypassed in a G0 re-run, `inputs_unchanged` fails on a clean clone, or a tool starts
  ignoring the settings deny rule.
