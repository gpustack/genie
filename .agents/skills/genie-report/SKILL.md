---
name: genie-report
description: >-
  Run the explicitly authorized Genie external evaluation and leaderboard
  reporting workflow: sync current leaderboard evals, plan UMA/disk-safe
  cold-start runs, execute formal replicates without dropping failures, audit
  dry-run bundles for PII and metadata integrity, compare medians against the
  live leaderboard, and gate live uploads and optional README updates on
  explicit operator confirmation.
disable-model-invocation: true
allowed-tools: Bash, Read, Grep, Glob, Edit, Write, AskUserQuestion
---

# Genie External Evaluation & Leaderboard Reporting Runbook

Drive a reproducible, honest Genie external evaluation run from leaderboard sync and hardware-aware planning through cold-start execution, PII/metadata bundle auditing, and explicitly confirmed upload.

## Hard Rules

1. **Explicit-only invocation (`disable-model-invocation: true`, `allow_implicit_invocation: false`)**:
   - Never invoke this workflow implicitly during routine development or benchmarking.
2. **Never cherry-pick, drop, or overwrite failed formal runs**:
   - Record every formal replicate (both pass and fail) in `runs-manifest.json` and include all formal runs in the dry-run bundle and final submission.
3. **Never read, print, prompt for, or store upload tokens**:
   - Instruct the operator to run `darkmux lab submit login` interactively in their own terminal. Never inspect credential files or echo tokens in commands, logs, or artifacts.
4. **Zero PII or local path leaks and strict metadata integrity**:
   - Every dry-run bundle MUST pass `tools/report/report/audit.py`: zero home paths, `.claude/` paths, emails, `Bearer` headers, or token patterns; valid `formatVersion`, `engine="Genie"`, `engineBackend="Metal"`, exact `engineVersion`, 64-hex `weightsHash`, non-empty `quant`, and positive `contextLength`.
   - `not reported` lines may contain at most `kvCacheDtype` (reject missing `weightsHash` or `quant`).
   - Always pass the exact Hugging Face `snapshots/<hash>` directory to `--weights-dir`, never the parent `models--<org>--<repo>` folder.
5. **Separate explicit operator confirmation for every consequential gate**:
   - Obtain explicit approval before launching long formal runs (Phase 2 → Phase 3), before executing live uploads with `--confirm-upload` (Phase 5), and before editing `README.md` (Phase 6).

## Reporting Phases (Phases 0–6)

### Phase 0: Preconditions (Read-Only)

Verify the installed Genie binary, provider CLI health, and clean repository state:

```bash
genie --version
darkmux --version
darkmux lab doctor
make lint dirty
```

If `darkmux lab doctor` reports broken fixtures or missing prerequisites, resolve them before starting formal runs.

### Phase 1: `sync` — Leaderboard & Pinned Commit Audit (Read-Only)

Fetch the target leaderboard page, extract all `current: true` evaluations and pinned commits, and check local eval repository checkouts against the pinned SHAs:

```bash
python3 tools/report/run.py sync \
  --machine apple-m5-max \
  --out <work-dir>/sync.json
```

Review every eval where `checkout_matches` is `false` or `null` and update local fixture checkouts before running formal replicates.

### Phase 2: `plan` — Hardware, Cache & Matrix Approval Gate

Inspect local host UMA, free disk space, exact HF `snapshots/<hash>` weight paths, and Genie-supported checkpoints:

```bash
python3 tools/report/run.py plan \
  --snapshot <work-dir>/sync.json \
  --replicates 3 \
  --cooldown-secs 30 \
  --clear-cache \
  --out <work-dir>/plan.json
```

Present the generated Markdown matrix (models, quant labels, exact snapshot dirs, drafter revisions if any, UMA/disk feasibility, eval subset, and total scheduled runs) to the operator and obtain explicit approval via `AskUserQuestion` before executing Phase 3.

### Phase 3: `run` — Cold-Start Sequential Execution

Preview the exact transition, cache-clear, cooldown, `genie serve`, and `darkmux lab run` sequence first, then execute:

```bash
# 1. Dry-run preview
python3 tools/report/run.py run \
  --plan <work-dir>/plan.json \
  --out <work-dir>/runs-manifest.dry.json \
  --dry-run

# 2. Formal sequential run
python3 tools/report/run.py run \
  --plan <work-dir>/plan.json \
  --out <work-dir>/runs-manifest.json
```

Before each `(model, eval)` transition, `tools/report/run.py run` stops Genie, clears the prefix cache, cools down for `cooldown_secs` (default 30s), launches `genie serve`, waits for `/v1/models`, and captures every replicate run ID (pass and fail). **Never drop, filter, or overwrite failed formal runs.**

### Phase 4: `summarize` — Dry-Run Bundle Audit & Leaderboard Comparison

Generate dry-run bundles, enforce the PII and metadata audit gate, compute median `activeSeconds` and `tokensPerSecond`, and generate `summary.md`, `summary.tsv`, and `upload-commands.sh`:

```bash
python3 tools/report/run.py summarize \
  --manifest <work-dir>/runs-manifest.json \
  --snapshot <work-dir>/sync.json \
  --out-dir <work-dir>/summary
```

Verify that:
- The command exits `0` (`audit: PASS` across all bundles).
- Zero PII/path leaks are reported.
- Every bundle has a 64-hex `weightsHash`, non-empty `quant`, matching `engineVersion`, and at most `kvCacheDtype` in `not reported`.
- Present `summary.md` (pass counts, medians, delta vs prior Genie version, and top leaderboard rows) to the operator.

### Phase 5: `submit` — Explicit Confirmation Gate (Live Upload)

1. Remind the operator to run interactive login personally in their terminal if not already authenticated (never ask for or handle tokens):
   ```bash
   darkmux lab submit login
   ```
2. Run a non-uploading preview first to re-audit every bundle and print exact commands and any drafter disclosures:
   ```bash
   python3 tools/report/run.py submit \
     --manifest <work-dir>/runs-manifest.json \
     --out-dir <work-dir>/submit \
     --dry-run
   ```
3. Obtain explicit operator confirmation in the active turn via `AskUserQuestion` before executing live uploads:
   ```bash
   python3 tools/report/run.py submit \
     --manifest <work-dir>/runs-manifest.json \
     --out-dir <work-dir>/submit \
     --confirm-upload
   ```
4. Capture all published run/eval URLs. If any submitted model used a speculative drafter, include the emitted copy-pasteable disclosure note (drafter repo + exact HF snapshot revision, per `darkmux#3993`) for the operator to post alongside the submission.

### Phase 6: Optional Post-Upload `README.md` Update

ONLY after the operator confirms the live upload succeeded and explicitly requests updating repository prose, propose a concise update under the `Don't Lie with tok/s` section of `README.md` linking to the published leaderboard URLs, keeping all host identifiers, local paths, and timestamps out of committed prose.
