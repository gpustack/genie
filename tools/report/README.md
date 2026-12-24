# External Evaluation & Leaderboard Reporting (`tools/report`)

Pure Python standard-library (`python3 >= 3.11`) toolkit for syncing external evaluation leaderboards, planning UMA- and disk-aware cold-start Genie runs, auditing dry-run submission bundles for privacy and metadata integrity, comparing medians against live leaderboards, and gating live uploads on explicit confirmation.

## Subcommands

Run via `python3 tools/report/run.py [--provider <name>] <subcommand>` (default provider: `darkmux`).

### 1. `sync`

Fetch `current: true` evaluations, pinned commits, and existing leaderboard rows from the target machine page (default: `https://evals.darkmux.com/machines/apple-m5-max`), probe local `darkmux`, `genie`, and fixture checkouts, and compare installed `darkmux --version` against the latest upstream release (printing the upgrade command `brew update && brew upgrade kstrat2001/tap/darkmux` when outdated):

```sh
python3 tools/report/run.py sync \
  --machine apple-m5-max \
  --out <work-dir>/sync.json
```

Use `--snapshot-file <page.html|snapshot.json> --offline` for deterministic offline replay without network or local CLI probes.

### 2. `plan`

Discover candidate models dynamically from the synced leaderboard (`sync.json`), check `config.json` `model_type` against Genie's supported model crates (`crates/models/*/src/config.rs`), inspect host UMA (`sysctl hw.memsize`), free disk space, and exact Hugging Face Hub cache `snapshots/<hash>` directories (refusing parent `models--<org>--<repo>` directories), then emit a machine-readable JSON plan and Markdown feasibility matrix:

```sh
# Dynamic discovery from the synced leaderboard (optionally filter by rival engines):
python3 tools/report/run.py plan \
  --snapshot <work-dir>/sync.json \
  --target-engines splash,tensorfold \
  --replicates 3 \
  --cooldown-secs 30 \
  --clear-cache \
  --out <work-dir>/plan.json
```

No model list is hardcoded: models discovered on the leaderboard are classified as `ready`, `needs_download`, `needs_mapping_or_bringup`, `bringup_candidate` (unsupported architecture that can be implemented via `.agents/skills/genie-model-bringup/SKILL.md` before testing), or `resource_limited`. Pass repeatable `--model <repo-or-snapshot-dir>`, `--quant <label>`, `--drafter <repo-or-snapshot-dir>`, and `--evals <slug1,slug2>` to plan explicit checkpoints.

### 3. `run`

Execute the planned `(model, eval)` matrix sequentially. Before each transition, `run` executes `genie stop`, clears the Genie prefix cache (when `--clear-cache` is enabled), cools down for `cooldown_secs`, starts `genie serve`, waits for `/v1/models` readiness, runs all replicates, records every run ID (both pass and fail), and cleanly stops Genie:

```sh
# Preview exact commands without executing:
python3 tools/report/run.py run \
  --plan <work-dir>/plan.json \
  --out <work-dir>/runs-manifest.json \
  --dry-run

# Execute formal runs:
python3 tools/report/run.py run \
  --plan <work-dir>/plan.json \
  --out <work-dir>/runs-manifest.json
```

### 4. `summarize`

Generate (or load via `--bundles-dir`) dry-run submission bundles per `(model, eval)` group, audit every bundle for PII/path leaks and metadata integrity, compute median `activeSeconds` and `tokensPerSecond` alongside leaderboard deltas, and emit `summary.md`, `summary.tsv`, and `upload-commands.sh`:

```sh
python3 tools/report/run.py summarize \
  --manifest <work-dir>/runs-manifest.json \
  --snapshot <work-dir>/sync.json \
  --out-dir <work-dir>/summary
```

You can also summarize explicit run IDs without a manifest by passing `--run-ids <id1,id2,...> --eval-slug <slug> --model-id <id> --weights-dir <snapshots/hash> --quant <label> --engine-version <ver>`.

Exits non-zero if any bundle contains a leak or fails metadata verification.

### 5. `submit`

Re-runs the dry-run PII and metadata audit gate before any upload. By default, `submit` prints a dry-run preview and refuses live upload unless `--confirm-upload` is explicitly provided:

```sh
# Preview exact upload commands and audit status (no live upload):
python3 tools/report/run.py submit \
  --manifest <work-dir>/runs-manifest.json \
  --out-dir <work-dir>/submit

# Execute live upload only after interactive login and explicit review:
darkmux lab submit login
python3 tools/report/run.py submit \
  --manifest <work-dir>/runs-manifest.json \
  --out-dir <work-dir>/submit \
  --confirm-upload
```

If any model ran with a speculative drafter, `submit` emits a copy-pasteable disclosure note listing the drafter repo and exact Hugging Face snapshot revision.

## Honesty & Privacy Rules

- **Never cherry-pick or omit failed formal runs**: `run` records every replicate (pass and fail) into `runs-manifest.json`.
- **Never handle upload tokens**: `tools/report` never reads, prints, prompts for, or stores authentication tokens. Users run `darkmux lab submit login` interactively in their own terminal.
- **Zero PII or host path leaks**: `report/audit.py` rejects home directory paths, `.claude/` paths, email addresses, `Bearer` headers, and API token/key patterns.
- **Strict metadata integrity**: Every dry-run bundle must contain a valid `formatVersion`, `engine`, `engineBackend`, `engineVersion`, 64-hex `weightsHash`, non-empty `quant`, and positive `contextLength`. Only `kvCacheDtype` is permitted in `not reported` lines.
- **Exact weights snapshot paths**: Always point `--weights-dir` at the concrete `snapshots/<hash>` directory, never the parent `models--<org>--<repo>` cache folder.

## Adding a New Provider

1. Create a module under `tools/report/report/providers/<name>.py` subclassing `ReportProvider` from `report.providers.base` and implementing `sync`, `plan`, `run`, `summarize`, and `submit`.
2. Reuse `report.audit.audit_bundle` and `report.audit.scan_bundle_for_leaks` so every provider enforces the same privacy and metadata gates.
3. Register the provider class in `tools/report/report/providers/__init__.py` via `_PROVIDER_REGISTRY` (or `register_provider`).
4. Add deterministic offline unit tests under `tools/report/tests/` and verify with `make test report`.
