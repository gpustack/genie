# Spec: Asynchronous Pipeline Scheduling and Cold-Tier Read Prioritization

Status: Shipped
Type: Feature

## Summary

Genie executes autoregressive inference, prefix-cache persistence, multimodal preprocessing, Apple Neural Engine (ANE) FFN co-prefill, and NVMe Engram lookups across Apple Silicon CPU, GPU, ANE, and SSD engines. Previously, asynchronous decode exposed a deprecated `Light` mode alongside `Full` lookahead without a single user-facing opt-out switch across all overlap paths, and heavy SSD cold-tier background writes during long-horizon agent workloads could contend with latency-critical prefix restores or drop writes on tight fixed adopt timeouts.

This specification defines:

1. **Default `Full` 1-step GPU lookahead double-buffered decode** (pruning the obsolete `Light` decode mode) across `qwen3_5` and `inkling2_loop`.
2. **Unified `--no-async-schedule` (`GENIE_NO_ASYNC_SCHEDULE=1`) opt-out** across `genie serve` and `genie generate` for all three architectures (`qwen3_5`, `inkling2_loop`, `hy_v4_flash`), cleanly disabling every CPU/GPU/ANE background overlap path for deterministic A/B benchmarking, profiling, and debugging.
3. **Cold-tier dedicated reader thread and dynamic adopt timeout** in `crates/cache/src/cold.rs`, plus clean `Engine::shutdown()` teardown in `genie serve` so pending SSD writes flush, `v1/TRIAL` is removed, and streamed MoE `expert-hotset.json` persists reliably.

## Motivation

- **Eliminate CPU/GPU bubble overhead on decode while keeping one maintainable async mode.** Maintaining both `Light` and `Full` async decode code paths added branching complexity with no benefit once 1-step GPU lookahead (`Full`) proved bit-identical parity and lower inter-token latency (ITL).
- **Provide one clean diagnostic and determinism switch (`--no-async-schedule`).** Operators benchmarking or debugging numerical/timing issues need a single flag that forces strict synchronous step-by-step execution across every overlap path — including 1-step GPU lookahead, ANE co-prefill, background mid-GDN checkpoint assembly, background visual preprocessing / ViT tower prefetch, `Hy4-flash` background `EngramPrefetcher` workers, and mid-forward non-blocking command-buffer splits.
- **Prevent SSD cold-tier write congestion from stalling TTFT-critical prefix restores.** During long-horizon coding agent replays (128K context, multi-turn branching), queued cold-tier writes previously shared the same worker serialization path as prefix restores and relied on a static adopt timeout. Separating a dedicated read-priority worker thread and sizing `ColdTier::suggested_adopt_timeout` from the deepest matching candidate record's byte size (`adopt_candidate_bytes`) via `300ms + bytes / (500 MiB/s)` clamped to `[500ms, 10s]` (`None` for an instant 0ms miss when no candidate exists), independent of queued write volume, eliminates cold-restore head-of-line blocking.
- **Guarantee clean shutdown on `genie serve` exit.** Previously `serve_async` dropped the HTTP server without explicitly calling `Engine::shutdown()`, risking unjoined engine teardown where `ColdTier::shutdown()` or streamed MoE hotset persistence could be skipped.

### Goals

- Keep `AsyncDecodeMode::Full` (1-step GPU lookahead double-buffered decode) as the sole asynchronous decode mode, enabled by default, with 100.0% greedy token parity against `AsyncDecodeMode::Sync`.
- Wire `--no-async-schedule` (`GENIE_NO_ASYNC_SCHEDULE=1`) end-to-end across `genie serve`, `genie generate`, `EngineOpenOptions`, `QwenResident`, `InklingResident`, and `Hy4FlashResident` / `Hy4FlashModel`.
- Run cold-tier prefix reads on a dedicated reader thread isolated from background write queues, with `ColdTier::suggested_adopt_timeout` scaled from the deepest matching candidate record's byte size (`300ms + bytes / (500 MiB/s)` clamped to `[500ms, 10s]`, or `None` when no candidate exists) independent of queued write volume, while keeping `DEFAULT_QUEUE_BYTES` at `64 MiB` and sizing the three engine residents via `.queue_bytes(disk_quota.max(DEFAULT_QUEUE_BYTES))`.
- Invoke `Engine::shutdown()` unconditionally when `server::serve::serve(...)` exits (`Ok` or `Err`) so `"genie-engine"` joins cleanly before process termination.

### Non-Goals

- Changing Metal GPU kernel math, quantization formats, or KV page layouts.
- Introducing speculative or out-of-order token emission (all outputs remain strictly sequential and token-identical to synchronous execution).
- Replacing `MTLIOCommandQueue` NVMe streaming for MoE weights (which is controlled independently by `--no-expert-streaming` and `GENIE_IO_TRANSPORT`).

## Proposal

1. **Prune `Light` async decode and standardize on `AsyncDecodeMode::{Sync, Full}`** in [crates/engine/src/qwen3_5_resident.rs](../crates/engine/src/qwen3_5_resident.rs) and [crates/engine/src/inkling_resident.rs](../crates/engine/src/inkling_resident.rs).
2. **Thread `disable_async_schedule: bool` through CLI, `EngineOpenOptions`, and all three model runtimes:**
   - `qwen3_5` ([crates/engine/src/qwen3_5_resident.rs](../crates/engine/src/qwen3_5_resident.rs), [crates/genie/src/main.rs](../crates/genie/src/main.rs)): disable 1-step GPU lookahead, disable `AnePrefillLane` co-prefill (reporting `disabled (--no-async-schedule)` in startup telemetry), assemble mid-GDN prefix checkpoints inline without spawning a background thread, and disable background `VisualPreprocessPool` / `genie-vit-enc` / `start_visual_tower` threads.
   - `inkling2_loop` ([crates/engine/src/inkling_resident.rs](../crates/engine/src/inkling_resident.rs), [crates/genie/src/main.rs](../crates/genie/src/main.rs)): disable 1-step GPU lookahead and multi-threaded cold image preprocessing (`generate_inkling2` already executes synchronously step-by-step).
   - `hy_v4_flash` ([crates/models/hy4_flash/src/model.rs](../crates/models/hy4_flash/src/model.rs), [crates/engine/src/hy4_flash_resident.rs](../crates/engine/src/hy4_flash_resident.rs)): pass `disable_async_schedule` into `Hy4OpenOptions` / `Hy4FlashModel::set_disable_async_schedule`, omit background `EngramPrefetcher` worker threads (fetching Engram rows synchronously on demand), and skip mid-forward `enc.flush_nonblocking()` command-buffer splits.
3. **Cold-tier read prioritization & clean server shutdown:**
   - Dedicated cold-tier reader worker + dynamic adopt timeout in [crates/cache/src/cold.rs](../crates/cache/src/cold.rs).
   - Explicit `Engine::shutdown()` via `tokio::task::spawn_blocking` after `server::serve::serve(...)` returns in [crates/genie/src/main.rs](../crates/genie/src/main.rs).

### User Stories

#### Story 1
As a macOS developer serving coding agents, I want Genie to overlap step `N+1` GPU submission, background checkpoint assembly, visual preprocessing, and SSD cold-tier reads by default so TTFT and ITL stay minimal under concurrent load.

#### Story 2
As an engineer profiling kernels or verifying numerical parity, I want `--no-async-schedule` (or `GENIE_NO_ASYNC_SCHEDULE=1`) to force strict synchronous step-by-step execution across every architecture in both `genie serve` and `genie generate`.

#### Story 3
As a user restarting `genie serve` between coding sessions, I want `SIGINT`/`SIGTERM` teardown to join the engine thread cleanly so SSD cold-tier prefix entries and streamed MoE hotsets persist intact without stale trial markers.

### Core Features & Acceptance Criteria

#### 1. `Full` Default Async Decode & Pruning of `Light` Mode
- `AsyncDecodeMode` contains strictly `Sync` and `Full` (no `Light` variant or legacy `GENIE_ASYNC_DECODE` env selector).
- **Acceptance criteria:**
  - Default `EngineOpenOptions::default().disable_async_schedule == false` resolves to `AsyncDecodeMode::Full`.
  - Plain, batched, speculative, and stop-string decode outputs match `AsyncDecodeMode::Sync` 100.0% on both `qwen3_5` and `inkling2_loop`.

#### 2. End-to-End `--no-async-schedule` Gating
- Supported in both `genie serve` and `genie generate` via `--no-async-schedule` and `GENIE_NO_ASYNC_SCHEDULE=1` (CLI overrides env, env overrides default).
- **Acceptance criteria:**
  - `qwen3_5`: disables 1-step GPU lookahead, disables ANE co-prefill, runs mid-GDN checkpoint assembly inline (zero spawned thread), and disables background visual preprocessing / ViT tower threads.
  - `inkling2_loop`: disables 1-step GPU lookahead and multi-threaded cold image preprocessing.
  - `hy_v4_flash`: disables background `EngramPrefetcher` workers (synchronous on-demand `fetch_rows_into`) and skips `enc.flush_nonblocking()` mid-forward command-buffer splits.

#### 3. Cold-Tier Read-Priority Worker & Dynamic Adopt Timeout
- `ColdTier` serves prefix restore reads on a dedicated reader thread so queued writes cannot block TTFT-critical restores, and `ColdTier::suggested_adopt_timeout` scales with the deepest matching candidate record's byte size (`adopt_candidate_bytes`) via `300ms + bytes / (500 MiB/s)` clamped to `[500ms, 10s]` (returning `None` for an instant 0ms miss when no candidate exists), independent of queued write volume; `DEFAULT_QUEUE_BYTES` remains `64 MiB` while the three engine residents size `.queue_bytes(disk_quota.max(DEFAULT_QUEUE_BYTES))`.
- **Acceptance criteria:**
  - Concurrent cold writes never stall cold reads behind pending disk flushes.
  - `genie serve` teardown always invokes `Engine::shutdown()` on both `Ok` and `Err` outcomes before exiting.

### Notes / Constraints / Caveats

- **No new external crates.** All thread coordination uses `std::thread`, `std::sync`, and existing workspace `tokio`.
- **Clean fallback semantics.** When dynamic sampling penalties, speculative verification, streamed MoE, or kernel attribution are active, `Full` decode falls back automatically to synchronous submission for that step without changing output semantics.

### Boundaries

- **Always:**
  - Preserve 100.0% greedy token parity between `Full` and `Sync` modes.
  - Run `Engine::shutdown()` unconditionally on `genie serve` exit so worker threads join cleanly.
- **Ask first:**
  - Before exposing per-subsystem async toggles beyond the single unified `--no-async-schedule` flag.
- **Never:**
  - Never spawn background checkpoint, visual prefetch, or Engram prefetch threads when `disable_async_schedule` is `true`.

### Risks and Mitigations

- **Incomplete `--no-async-schedule` coverage across models or `generate`** → Wire `disable_async_schedule` through `EngineOpenOptions`, `Hy4OpenOptions`, `QwenResident`, `InklingResident`, and the direct `genie generate` `qwen3_5` path, with unit tests covering CLI/env parsing and option propagation.
- **Abrupt `genie serve` exit skipping `ColdTier::shutdown()` or `expert-hotset.json` flush** → Clone `Arc<Engine>` before `server::serve::serve(...)` and call `engine_handle.shutdown()` inside `spawn_blocking` regardless of whether `serve` returned `Ok` or `Err`.
- **Cold-tier read stalls during heavy agent write bursts** → Isolate reads onto a dedicated reader thread, scale `ColdTier::suggested_adopt_timeout` from the deepest matching candidate record's byte size (`adopt_candidate_bytes`, `300ms + bytes / (500 MiB/s)` clamped to `[500ms, 10s]`, `None` when absent) independent of queued write volume, and size engine resident cold queues via `.queue_bytes(disk_quota.max(DEFAULT_QUEUE_BYTES))` while keeping `DEFAULT_QUEUE_BYTES` at `64 MiB`.

## Design Details

### Commands

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p blocks
cargo test -p genie
cargo test -p engine async_decode
python3 hack/lib/verify-specs.py
```

### Project Structure

```text
crates/cache/src/
  cold.rs                  # Dedicated cold reader thread, candidate-sized adopt timeout (DEFAULT_QUEUE_BYTES = 64 MiB)
crates/engine/src/
  config.rs                # `EngineOpenOptions::disable_async_schedule`
  resident.rs              # `AsyncDecodeMode::{Sync, Full}`, inline checkpoint & visual/ANE gating
  inkling_resident.rs      # `AsyncDecodeMode::{Sync, Full}` & single-thread image decode gating
  hy4_flash_resident.rs    # Propagates `disable_async_schedule` into `Hy4OpenOptions`
crates/models/hy4_flash/src/
  model.rs                 # `Hy4OpenOptions::disable_async_schedule`, optional `EngramPrefetcher`, sync CB mode
crates/genie/src/
  main.rs                  # `--no-async-schedule`, `GENIE_NO_ASYNC_SCHEDULE`, clean `Engine::shutdown()` on serve exit
docs/
  serve.md                 # CLI and environment variable reference for `--no-async-schedule`
  bench.md                 # AgentX RAM-only vs RAM + SSD Cold Tier benchmark results
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust naming conventions (`AsyncDecodeMode`, `disable_async_schedule`, `with_disable_async_schedule`, `set_disable_async_schedule`). Keep `crates/metal` model-agnostic and `#![forbid(unsafe_code)]` intact across `crates/engine`, `crates/cache`, and `crates/models/blocks`.

### Implementation Plan

- [x] **T1 · Prune `Light` async decode mode and keep `Full` as default**
      Owns: `crates/engine/src/resident.rs`, `crates/engine/src/inkling_resident.rs`
      Verify: `cargo test -p engine async_decode`
- [x] **T2 · Add unified `--no-async-schedule` (`GENIE_NO_ASYNC_SCHEDULE=1`) across `serve`, `generate`, and all three architectures**
      Owns: `crates/engine/src/config.rs`, `crates/engine/src/resident.rs`, `crates/engine/src/inkling_resident.rs`, `crates/engine/src/hy4_flash_resident.rs`, `crates/models/hy4_flash/src/model.rs`, `crates/genie/src/main.rs`, `docs/serve.md`
      Verify: `cargo test -p genie && cargo test -p engine async_decode`
- [x] **T3 · Cold-tier read-priority worker, dynamic adopt timeout, and clean `genie serve` shutdown**
      Owns: `crates/cache/src/cold.rs`, `crates/genie/src/main.rs`
      Verify: `cargo test -p cache && cargo test -p genie`

### Test Plan

- [x] Unit tests cover CLI and environment-variable precedence for `--no-async-schedule` / `GENIE_NO_ASYNC_SCHEDULE`, `AsyncDecodeMode::from_disable_flag`, and `finish_serve_and_shutdown` invoking shutdown on both `Ok` and `Err` outcomes.
- [x] GPU parity tests (`qwen3_5_async_decode_full_matches_sync_*` and `inkling2_async_decode_full_matches_sync_*`) verify 100.0% token equality between `Full` and `Sync` across plain, batched, speculative, and stop-string decoding.
- [x] Cold-tier tests verify dedicated reader prioritization, dynamic adopt timeout, and clean `ColdTier::shutdown()` removing `v1/TRIAL`.

## Alternatives

1. **Keep `GENIE_ASYNC_DECODE=sync|light|full` alongside separate per-subsystem flags.**
   - *Rejected:* Adds combinatorial testing burden for an obsolete `Light` mode and forces users to set multiple undocumented env vars to get strict synchronous execution.
2. **Share a single cold-tier I/O thread for both reads and writes with priority queue sorting.**
   - *Rejected:* An already-started large disk write still blocks incoming prefix restores until the write syscall completes; a dedicated reader thread avoids head-of-line blocking altogether.

## Open Questions

1. **1-step GPU lookahead for `hy_v4_flash`:** `Hy4FlashResident` currently overlaps Engram NVMe prefetching and mid-forward command-buffer splits; extending 1-step GPU decode lookahead to `hy_v4_flash` can be evaluated in a future performance pass under the same `--no-async-schedule` gate.
