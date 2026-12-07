---
name: genie-code-review
description: >-
  Review Genie pull-request and branch diffs on two independent axes —
  Standards (repository conventions, five Genie engineering axes,
  over-engineering tags) and Spec (acceptance criteria and contract
  completeness) — with OpenCodeReview severity mapping (Critical/High/Medium/Low
  to Blocking/Important/Nit), Jev review-diff screening, and explicit honesty
  and noise rules.
---

# Genie Code Review

Use [AGENTS.md](../../../AGENTS.md), [genie-overview](../genie-overview/SKILL.md), and [`.opencodereview/rule.json`](../../../.opencodereview/rule.json) to locate owning crates, kernel invariants, usage guides (`docs/`), and specifications (`specs/`). This skill defines the review procedure and reporting structure.

Always report findings under two separate top-level sections — **`## Standards`** and **`## Spec`** — and never merge or rerank them together.

## Standards

Evaluate repository conventions, crate/layer boundaries, Metal/UMA safety invariants, naming standards, and code simplicity independently of whether the task prompt asked for them.

## Spec

Evaluate whether the diff completely and accurately implements the approved specification (`specs/*.md`), linked GitHub issue, or PR description, including negative paths, numerical parity bounds, and acceptance criteria.

## 6-Step Deterministic Review Procedure

### 1. Pin the diff, scope, and owning specification

- Inspect `git diff <base>...<head>` (and `git status --short` for untracked files). If the diff is empty, stop and report that no changes exist.
- Load [`AGENTS.md`](../../../AGENTS.md), [`.opencodereview/rule.json`](../../../.opencodereview/rule.json), the relevant `docs/` guide, and the governing specification under `specs/` (or linked issue / PR description).
- When `crates/metal` or `.metal` files changed, also load [`.agents/skills/genie-metal-kernels-overview/SKILL.md`](../genie-metal-kernels-overview/SKILL.md) and its relevant hardware reference under `references/`.
- Trace callers, callees, and public Rust/HTTP/CLI boundaries across affected workspace crates.

### 2. Run Jev `review-diff` fast screen (when available)

- When the `jev` skill and `TYPESAFE_API_KEY` are available, run a fast System-One diff screen against the base branch:
  ```bash
  python3 ~/.agents/skills/jev/scripts/jev_cli.py review-diff --git-diff <base-branch-or-sha>
  ```
- Treat Jev flags as candidate leads: verify every flagged location directly in the source files and only report findings backed by concrete code evidence. Deliberate deeply when Jev's output diverges from your initial read or returns confidence `< 0.80`.

### 3. Inspect the 5 Genie engineering axes

Evaluate every changed file against these five Genie-specific axes:

1. **Crate Boundaries & Two-Tier Metal Blast-Radius Isolation**:
   - Keep scheduling in `crates/engine`, device access and generic shape-parameterized primitives in `crates/metal`, and model-specific adapters/kernels in `crates/models/<model>/`.
   - Flag any model-brand naming (`inkling2*`, `qwen*`, etc.) or chip-brand hardcoding inside `crates/metal` (express hardware eligibility in `.family` sidecars and `machines.table`), and flag any `_m1`–`_m15` suffix used for row/token counts (must use `_r<rows>` such as `_r1`/`_r2`/`_r8`; reserve `_m<tile>` strictly for matrix tiles `>= 16`).
   - Flag any in-place mutation of a tuned `FullResident` or canonical GEMV/GEMM inner loop or dispatch cutoff for one model's unusual shape without shape-/tier-gating and regression evidence.
   - Verify `#![forbid(unsafe_code)]` holds across non-FFI crates and that any `unsafe` block in `crates/metal` or `crates/models/ane` documents explicit safety invariants.
2. **Metal / UMA Memory, Synchronization & I/O Safety**:
   - Check explicit `Encoder::buffer_barrier` (`memoryBarrierWithResources`) before indirect dispatches consuming GPU-written `indirect_args`.
   - Check `MTLIOCommandQueue` / `MTLIOCommandBuffer` safety: canonicalized shard URLs, `add_barrier()` before `signal_event_value`, host `wait_until_completed()` + `MTLIOStatus::Complete` verification before committing dependent GPU miss waves, `objc2::rc::autoreleasepool` scoping on queue creation and batch submission, and `Device::buffer_untracked` for transient staging excluded from `KeepAliveController`.
   - Check epoch-pinned slot eviction and mid-forward error recovery (`release_all_pins` after GPU drain) so NVMe DMA never races in-flight GPU work and errors never leak slot pins.
   - Check threadgroup SRAM occupancy cliffs (`<= 10.6 KiB` for 3-TG/core on Apple9/Apple10) and FP16 saturation guards (`hsat`) against `inf * 0 = NaN`.
3. **Numerical Parity, Rollback & Speculative / Batching Invariants**:
   - Verify continuous batching lane isolation, radix prefix-cache page refcounting, `ShortConv`/SWA/GDN snapshot rollback exactness, and `100.0%` greedy parity across `FullResident` vs `Streamed`, `plain` vs `DFlash2`/`MTP`, and `1×` vs multi-lane batching.
   - Verify `spec::MemoryGate` and `resolve_auto_context` / `resident_weight_bytes()` budget against accurate resident/streamed footprints without false OOM warnings or silent over-allocation.
4. **Wire-Frozen External Contracts & Untrusted Input Safety**:
   - Preserve wire-frozen OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), Hugging Face `config.json` / `generation_config.json`, and CLI/`GENIE_*` flag contracts.
   - Verify untrusted checkpoints, safetensors headers, HTTP payloads (`1 MiB` body cap), and visual headers return typed `Result` errors rather than panicking or performing OOB indexing.
5. **Test, Verification, KB & Spec Hygiene**:
   - Verify numerical tests name both their reference oracle and tolerance, and include negative-control / failure-path coverage.
   - Verify new verified Metal hardware findings or gotchas are back-propagated into `.agents/skills/genie-metal-kernels-overview/`.
   - Verify `specs/*.md` passes `hack/lib/verify-specs.py`, `docs/*.md` matches current source, and zero local paths, host identifiers, credentials, or timestamps appear in committed prose.

### 4. Check hard repository invariants (`.opencodereview/rule.json`)

Cross-check every rule in [`.opencodereview/rule.json`](../../../.opencodereview/rule.json) and [`AGENTS.md`](../../../AGENTS.md):

- Naming standard (`UpperCamelCase` acronyms like `Bf16`/`Moe`/`Kv`/`Gpu`, `<Subject>Error`, `encode_<op>`, canonical `hidden_size`/`out_features`/`in_features`, unit suffixes `*_bytes`/`*_ms`).
- `.github/workflows/` maintains least-privilege `permissions` and safe `pull_request_target` handling.
- Conventional Commits (`make lint commits`), `<= 72`-char body lines, single scope without commas, and DCO `Signed-off-by` trailers.

### 5. Run the over-engineering pass

Sweep changed implementation code separately for unnecessary complexity. Format each simplification as a single line with `file:line`, tag, what to cut, and the direct replacement:

- `delete:` — Dead code, unused options, or speculative scaffolding. Replacement: nothing.
- `reuse:` — Duplicates an existing helper or kernel dispatch in the workspace (name the existing path and symbol).
- `stdlib:` — Re-implements functionality built into Rust `std` (`checked_*`, `saturating_*`, `FileExt::read_exact_at`, etc.).
- `native:` — Re-implements behavior already enforced by `serde`, Metal typed wrappers, or `blocks` primitives.
- `yagni:` — Single-caller abstraction layer, premature trait/generic parameter, or unused knob. Inline until a second caller exists.
- `merge:` — Near-duplicate functions or test helpers that must change in lockstep.
- `shrink:` — Equivalent deterministic logic expressible in fewer, clearer lines.

End the over-engineering pass with `net: -N lines possible`, or `Lean already.` when nothing should be cut. Never flag negative-path tests, safety comments, or required module docs for deletion.

### 6. Aggregate and label under `## Standards` and `## Spec`

Label every finding using the OpenCodeReview severity mapping table below:

| OpenCodeReview Severity | Review Gate Level | Meaning & Examples |
| --- | --- | --- |
| `Critical` | `Blocking` | Memory/UB bug, GPU/DMA data race or `MTLSharedEvent` deadlock, broken `unsafe` invariant, secret leak, `FullResident` hot-path regression, or unsafe `.github/workflows/` permission escalation. |
| `High` | `Blocking` | Material correctness or greedy-parity bug, OOB safetensors/shader indexing, leaked KV pages or MoE slot pins on error, broken wire contract, broken `make lint`/`make verify` gate, or unfulfilled spec acceptance criterion. |
| `Medium` | `Important` | Scoped behavioral edge case, missing negative-path or failure-recovery test, missing Metal KB back-propagation, stale docs, or actionable `reuse:` / `yagni:` / `delete:` finding. |
| `Low` | `Nit` | Minor naming-standard alignment, readability, or `shrink:` improvement that does not affect correctness, safety, or performance. |

Format each finding as:
`- **[<Critical|High|Medium|Low> / <Blocking|Important|Nit>]** \`path/to/file.rs:line\` — <Concrete scenario, root cause, and exact fix>.`

## Honesty Rules

1. **Cite exact `file:line` and concrete failure scenario**: Trace the exact input, tensor shape, or command-buffer sequence that triggers the defect.
2. **Separate verified defects from hypotheses**: Keep CPU, mock, GPU, and benchmark evidence distinct; label unmeasured hardware hypotheses explicitly.
3. **Never rubber-stamp or invent filler findings**: If both `## Standards` and `## Spec` have zero defects after thorough inspection, state `No findings.` under each section and summarize verified gate evidence.
4. **Respect CI vs local hardware boundaries**: Do not fail a PR for skipping GPU-only tests on headless CI when `make test cpu` passes and local Apple Silicon `make verify` / GPU test evidence is documented.

## Named Noise Exclusions (Do Not Flag)

Omit these known false positives unless a diff actively breaks them:

- **Module-local `unsafe` in `crates/metal` and `crates/models/ane`**: Checked Metal buffer pointer/FFI bridges with documented `// SAFETY:` comments are intentionally permitted by crate-level `unsafe_code = "deny"`.
- **Intentional model-specific glue inside `crates/models/<model>/`**: Architecture-peculiar kernels and checkpoint adapters belong in their owning model crate, not `crates/metal`.
- **Wire-frozen external field names**: External OpenAI, Anthropic, and Hugging Face JSON keys preserved via `#[serde(rename = "...")]` must not be renamed.
- **Formatting and clippy lints already enforced by `make lint`**: Do not manually nitpick formatting when `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` pass.
