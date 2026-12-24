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
2. **Always upgrade the local evaluation tool and refresh stale fixtures before formal runs**:
   - Before planning or executing formal evaluations, check the installed evaluation CLI version (e.g., `darkmux --version`) against the latest upstream release and push the operator to upgrade locally (e.g., `brew update && brew upgrade kstrat2001/tap/darkmux`) whenever outdated, plus update any eval fixture checkouts whose commit does not match the leaderboard's pinned `commitSha`.
   - Never run formal evaluations on an outdated evaluation CLI unless the operator explicitly approves staying on the older version.
3. **Never cherry-pick, drop, or overwrite failed formal runs**:
   - Record every formal replicate (both pass and fail) in `runs-manifest.json` and include all formal runs in the dry-run bundle and final submission.
4. **Never read, print, prompt for, or store upload tokens**:
   - Instruct the operator to run `darkmux lab submit login` interactively in their own terminal. Never inspect credential files or echo tokens in commands, logs, or artifacts.
5. **Zero PII or local path leaks and strict metadata integrity**:
   - Every dry-run bundle MUST pass `tools/report/report/audit.py`: zero home paths, `.claude/` paths, emails, `Bearer` headers, or token patterns; valid `formatVersion`, `engine="Genie"`, `engineBackend="Metal"`, exact `engineVersion`, 64-hex `weightsHash`, non-empty `quant`, and positive `contextLength`.
   - `not reported` lines may contain at most `kvCacheDtype` (reject missing `weightsHash` or `quant`).
   - Always pass the exact Hugging Face `snapshots/<hash>` directory to `--weights-dir`, never the parent `models--<org>--<repo>` folder.
6. **Separate explicit operator confirmation for every consequential gate**:
   - Obtain explicit approval before launching long formal runs (Phase 2 → Phase 3), before executing live uploads with `--confirm-upload` (Phase 5), and before editing `README.md` (Phase 6).

## Reporting Phases (Phases 0–6)

### Phase 0: Preconditions & Local Eval Tool Upgrade Gate

Before syncing or running anything, check that the local evaluation tool (`darkmux`) and target `genie` binary are up to date, and push the operator to upgrade the local evaluation tool if a newer release is available:

```bash
genie --version
darkmux --version
brew outdated kstrat2001/tap/darkmux || true
```

1. **Upgrade local evaluation tool first**:
   - Compare installed `darkmux --version` against the latest upstream release (also surfaced automatically by Phase 1 `sync` via `environment.darkmux_outdated` / `darkmux_latest_version`).
   - Whenever `darkmux` is outdated (or Homebrew metadata is stale), prompt the operator to upgrade locally before continuing:
     ```bash
     brew update && brew upgrade kstrat2001/tap/darkmux
     darkmux --version
     darkmux lab doctor
     ```
   - Do **not** proceed to formal runs on an outdated evaluation tool unless the operator explicitly confirms pinning to the older version.
2. **Verify Genie & workspace health**:
   ```bash
   darkmux lab doctor
   make lint dirty
   ```
   If `darkmux lab doctor` reports broken fixtures or missing prerequisites, resolve them before starting formal runs.

### Phase 1: `sync` — Leaderboard & Pinned Commit Audit (Read-Only)

Fetch the target leaderboard page, extract all `current: true` evaluations and pinned commits, compare installed `darkmux` against the latest upstream release, and check local eval repository checkouts against the pinned SHAs:

```bash
python3 tools/report/run.py sync \
  --machine apple-m5-max \
  --out <work-dir>/sync.json
```

Check two freshness gates from `sync.json` before moving to Phase 2:
- If `environment.darkmux_outdated` is `true`, stop and push the operator to run `environment.darkmux_upgrade_command` (`brew update && brew upgrade kstrat2001/tap/darkmux`) and re-run `sync`.
- For every eval where `checkout_matches` is `false` or `null`, update local fixture checkouts to the leaderboard's pinned `commitSha` before running formal replicates.

### Phase 2: `plan` — Dynamic Leaderboard Model Discovery, Bring-Up Triage & Approval Gate

Never lock target models to a fixed list. Discover candidate models directly from the synced leaderboard (`sync.json`), optionally filtered to specific rival engines via `--target-engines`:

```bash
python3 tools/report/run.py plan \
  --snapshot <work-dir>/sync.json \
  --replicates 3 \
  --cooldown-secs 30 \
  --clear-cache \
  --out <work-dir>/plan.json
```

Inspect the generated Markdown matrix (`support_status`, `model_type`, local HF `snapshots/<hash>` resolution, UMA/disk feasibility, and leaderboard engines/evals) and triage discovered models with the operator into three buckets:

1. **Ready to align (`ready`)**: Leaderboard models whose architecture Genie already supports, whose checkpoint is cached locally, and that fit host UMA/disk.
2. **Supported architecture, needs checkpoint download or mapping (`needs_download` / `needs_mapping_or_bringup`)**: Leaderboard models whose architecture Genie supports (or can run via an aligned MLX/HF checkpoint / `tools/convert`), where the operator can download the checkpoint or pass explicit `--model <hf-repo>` (plus `--quant` / `--drafter` if desired) to regenerate `plan.json`.
3. **Unsupported architecture — bring-up candidate (`bringup_candidate`)**: Leaderboard models whose `model_type` or format Genie does not yet support. Present these candidates clearly to the operator so they can choose either to:
   - skip them for this reporting cycle, OR
   - pause reporting and invoke `.agents/skills/genie-model-bringup/SKILL.md` to implement Genie support first, then return to evaluate and align on the leaderboard.

Once the operator confirms the chosen model(s), eval subset, drafter (if any), and replicate count via `AskUserQuestion`, regenerate `plan.json` with the selected `--model` (or `--target-engines` / `--evals`) flags before executing Phase 3.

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
