---
name: genie-issue-pr
description: >-
  Prepare Genie GitHub issues and pull requests: enforce issue title prefixes,
  labels, types, <= 80-character title caps, template body structure without
  raw YAML frontmatter, Conventional-Commit PR titles (single scope without
  commas), /kind and /area metadata, issue-linking verbs (Fixes, Addresses,
  Relates), DCO Signed-off-by trailers, <= 72-char commit body lines, and
  repository hygiene gates. Invoke before gh issue create or gh pr create.
allowed-tools: "Read, Write, Bash(gh issue create*), Bash(gh pr create*), Bash(gh issue view*), Bash(gh pr view*), Bash(gh label list*)"
---

# Genie Issue and Pull Request Conventions

Two distinct title grammars govern this repository and must never be mixed:

1. **Issues** use a bracketed kind prefix (`[Bug] `, `[Feat] `, `[Docs] `, `[Cleanup] `, `[Question] `, `[TODO] `) and a title of **at most 80 characters** (prefix included).
2. **Pull requests** use **Conventional Commits** (`feat(<scope>): ...`, `fix(<scope>): ...`, `perf(<scope>): ...`, etc.) with a **single scope without commas**, lowercase description, no trailing period, and a title of **at most 80 characters**.

All issue titles, issue bodies, PR titles, PR bodies, commit messages, and review threads must be written in clear English. Consult [AGENTS.md](../../../AGENTS.md) and [genie-overview](../genie-overview/SKILL.md) to identify owning crates, guides, and specifications before filing.

## 1. GitHub Issue Rules

### Prefix, Label, Type, and Template Mapping

Every Genie issue must use one of these six categories:

| Prefix | Label (`--label`) | Issue Type (`--type`) | Template File (`.github/ISSUE_TEMPLATE/`) | Required Body Sections |
| --- | --- | --- | --- | --- |
| `[Bug] ` | `bug` | `Bug` | `BUG_REPORT.md` | `### Steps to Reproduce`, `### Actual Behavior`, `### Expected Behavior`, `### How this was found`, `### Environment`, `### Additional Context` |
| `[Feat] ` | `enhancement` | `Enhancement` | `ENHANCEMENT.md` | `### Problem / Motivation`, `### Proposed Change`, `### Performance & Compatibility Impact`, `### Alternatives Considered` |
| `[Docs] ` | `documentation` | `Documentation` | `DOCUMENTATION.md` | `### Affected Page(s)`, `### Issue Description`, `### Suggested Improvement` |
| `[Cleanup] ` | `cleanup` | `Task` | `CLEANUP.md` | `### Target Scope`, `### Rationale`, `### Verification Plan` |
| `[Question] ` | `question` | `Question` | `SUPPORT.md` | `### Question`, `### Configuration / Surface`, `### What You Tried` |
| `[TODO] ` | `todo` | `Task` | `TODO.md` | `### Objective`, `### Acceptance Criteria`, `### Owning Crate(s)` |

### Issue Title Cap (`<= 80` Characters)

- Keep the complete issue title **at or under 80 characters**, including the `[Prefix] `.
- State one concise symptom, capability gap, or task outcome without embedding stack traces or multi-clause diagnoses in the title.

### Critical CLI Mechanism: Strip YAML Frontmatter & Avoid `mcp__github__create_issue`

1. **Web-only YAML frontmatter pitfall**:
   - The `---` YAML frontmatter block at the top of `.github/ISSUE_TEMPLATE/*.md` (`name`, `about`, `title`, `labels`, `type`) is parsed and stripped **only** by GitHub's web UI.
   - Passing a raw template directly to `gh issue create --body-file` renders raw YAML frontmatter in the issue body and does **not** apply labels or issue types.
   - **Rule**: Strip the leading `--- ... ---` block when preparing `--body-file`, and pass `--label <label>` and `--type <Type>` explicitly on the CLI.
2. **Prohibition of `mcp__github__create_issue`**:
   - Never use `mcp__github__create_issue` when issue type or template metadata is required, because its schema cannot bind GitHub repository/organization issue types. Always use `gh issue create`.

### Issue Creation Recipe

```bash
# 1. Strip YAML frontmatter from the chosen .github/ISSUE_TEMPLATE/*.md
#    and fill all required ### sections in a temporary body file.
# 2. Pass prefix in --title (<= 80 chars), --label, and --type explicitly:
gh issue create \
  --title "[Bug] Prefix cache fails to reclaim evicted SWA pages on cancel" \
  --label "bug" \
  --type "Bug" \
  --body-file /tmp/genie-issue-body.md
```

## 2. Pull Request Rules

### Conventional Commit Title & Commit Lint Contract (`hack/lint.sh`)

Every PR title and every commit subject checked by `make lint commits <base>` must match:

```text
^(feat|fix|perf|refactor|test|docs|chore|build|ci|revert|style)(\([a-z0-9._/-]+\))?!?: [a-z].*[^.]$
```

- **Total length**: `<= 80` characters (subject starts with a lowercase letter, no trailing period).
- **Single scope (no commas)**: `hack/lint.sh` permits `[a-z0-9._/-]+` inside `(...)` — never use commas like `feat(engine,genie):`. Use a single owning scope (`metal`, `blocks`, `inkling2`, `qwen3_5`, `dflash2`, `ane`, `engine`, `cache`, `spec`, `sampling`, `vision`, `server`, `genie`, `tools`, `docs`, `specs`, `skills`, `ci`) or slash-scoped path (`models/inkling2`).
- **Commit body line width**: Every line in every commit body MUST be **`<= 72` characters** (enforced by `make lint commits`).
- Never put an issue prefix (`[Bug]`, `bug:`) in a PR title.

### Pull Request Body Structure (`.github/PULL_REQUEST_TEMPLATE.md`)

Follow `.github/PULL_REQUEST_TEMPLATE.md` verbatim:

```markdown
#### What type of PR is this?

/kind <bug|cleanup|documentation|feature|performance|design>
/area <metal|models|engine|cache|spec|sampling|vision|server|cli|tools|docs|ci>

## Summary

- Explain why the change is needed, technical approach, and any compatibility or performance impact.
- Keep CPU, GPU, and benchmark evidence distinct and state exact hardware when citing benchmarks.

## Related Issues

Fixes #<issue-number>

## Verification

- [x] `make lint` passed cleanly
- [x] `make test cpu` / `make test` passed cleanly
- [x] `make verify` and `make verify gate` passed cleanly
- [x] `make lint commits <base>` passed cleanly

#### Does this PR introduce a user-facing change?

```release-note
NONE
```
```

### Issue-Linking Verbs (`Fixes` vs. `Addresses` vs. `Relates`)

- `Fixes #<n>` — Fully resolves `#<n>`; **GitHub automatically closes the issue on merge**.
- `Addresses #<n>` — Advances `#<n>` without completing every criterion; **does not auto-close**.
- `Relates #<n>` — Related context or prerequisite; **does not auto-close**.

Never use `Fixes #<n>` (or accidental negation like "does not fix `#n`") on partial work.

## 3. Mandatory DCO Sign-Off, Hygiene, and Verification Gates

Before committing or opening a PR, verify every item below:

1. **Developer Certificate of Origin (`Signed-off-by`)**:
   - Every commit must carry `Signed-off-by: Name <email>` (`git commit -s`).
   - Run `make lint commits origin/main` to enforce Conventional Commits, `<= 72`-char body lines, and DCO trailers automatically.
2. **Repository & Path Hygiene**:
   - **Zero host paths or internal coordination refs**: No `/Users/...`, `.claude/`, IP addresses, local timestamps, or credentials in tracked files, commit messages, or PR descriptions.
   - **Model-agnostic `crates/metal`**: Verify no model brand names leaked into `crates/metal`.
   - **Protected `.github/workflows/`**: Maintain least-privilege `permissions` and safe `pull_request_target` handling.
3. **Verification Gate Checklist**:
   - Run before `gh pr create`:
     ```bash
     make lint && make lint commits origin/main && make test cpu && make test convert && make test harness
     ```
   - On Apple Silicon when touching Metal kernels or GPU runtime paths, also run:
     ```bash
     make verify && make verify gate
     ```
