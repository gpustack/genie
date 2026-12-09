# Spec: Dynamic Model Attach, Detach, and On-Demand Wake

Status: Shipped
Type: Feature

## Summary

Genie can boot with no model loaded, accept runtime model attach and detach commands over an owner-only local Unix Domain Socket (UDS), and route OpenAI and Anthropic requests by `model` name. Attached model specs persist across restarts in `sleeping` state, wake on demand when requests arrive, reuse hot resident models without interruption, and keep the most-recently-active model alive until detached or displaced by unified memory (UMA) pressure.

## Motivation

### Goals

- Enable `genie serve` and `genie start` to start empty (zero GPU memory allocated at boot) while keeping `--model` and `--model-hf` startup flags backward compatible.
- Converge every local management operation (`status`, `attach`, `detach`) onto one owner-only (`0600`) local UDS so the inference TCP port never exposes admin controls.
- Route OpenAI (`/v1/models`, `/v1/models/{model_id}`, `/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) requests dynamically by the requested `model` identifier.
- Encourage hot-model reuse: allow multi-model co-residency inside the physical UMA budget, never interrupt active work, queue cold-model wakes with disconnect cancellation and bounded anti-starvation draining, and keep the most-recently-active model alive.
- Target users: local macOS Apple Silicon developers and agent operators who alternate between multiple checkpoints on one machine without restarting `launchd` services.

### Non-Goals

- Exposing remote or TCP-based model management endpoints on the inference port.
- Replacing Genie's per-model L2 continuous-batching / LPM scheduler inside `crates/engine` with a cross-model token-interleaving engine.
- Adding new Cargo crate dependencies or multi-host model orchestration.

## Proposal

Decouple the HTTP server from a single static engine by introducing a model-agnostic `ModelRouter` and an owner-only local UDS control plane. Back both interfaces with a persistent `ModelManager` that stores attached model specs on disk, wakes models lazily on request arrival, coordinates concurrent wakes, protects hot resident models during active work, and reports live attached-model state to `genie ps`.

### User Stories

#### Story 1
As a local macOS developer, I want to run `genie start` or `genie serve` without a model flag, so that Genie listens immediately on login with zero GPU memory used.

#### Story 2
As an operator managing multiple checkpoints, I want to run `genie attach --served-model-name <name> (--model <dir> | --model-hf <repo>)` and `genie detach --served-model-name <name>` over a local-only control channel, so that I can add, replace, or unload models without restarting the service or exposing admin APIs on `0.0.0.0:8000`.

#### Story 3
As an OpenAI or Anthropic client user, I want requests carrying a `model` name to wake that attached model on demand while reusing already-loaded models without interruption, so that multi-turn sessions keep warm weights and KV prefix caches while cold models still wake cleanly once UMA headroom opens.

#### Story 4
As a developer monitoring GPU memory, I want `genie ps` to display every attached model alongside its live state (`loaded`, `loading`, `downloading`, `sleeping`), active requests, context size, and estimated UMA footprint, so that I can see what is resident at a glance.

### Core Features & Acceptance Criteria

1. **Empty-boot serving and backward compatibility**
   - `genie serve` and `genie start` succeed without `--model` or `--model-hf`.
   - When no models are attached, `GET /v1/models` returns HTTP `200` with `"data": []`, `"first_id": null`, and `"last_id": null`.
   - Requests targeting an unattached model return HTTP `404` (`model_not_found`) in OpenAI or Anthropic error format.
   - When `--model` or `--model-hf` is passed at startup, Genie pre-attaches (replacing the same name if present) and preloads that model before serving, preserving existing behavior.

2. **Owner-only local UDS control plane**
   - Genie binds `~/.cache/genie/control.sock` (override via `--control-socket` or `GENIE_CONTROL_SOCKET`) with file mode `0600`.
   - If another live Genie instance owns the socket path, startup fails fast with a clear error. If a stale socket file remains from a crash, Genie removes it before binding.
   - The UDS serves `GET /v1/admin/status`, `POST /v1/admin/models/attach`, and `POST /v1/admin/models/detach`.
   - Graceful shutdown unlinks the socket file.

3. **Attach, duplicate protection, replace, and detach CLI**
   - `genie attach --served-model-name <name> (--model <dir> | --model-hf <repo>) [--preload] [--replace] [--idle-timeout <dur|off>] [--control-socket <path>] [per-model serve flags...]` validates flags and absolutizes local paths before sending to the UDS.
   - Duplicate `--served-model-name` without `--replace` fails with HTTP `409` (`already attached`).
   - `--replace` replaces the specification and cleanly shuts down any previous loaded engine for that name.
   - Without `--preload`, the model registers in `sleeping` state (0 GPU memory). With `--preload`, Genie downloads (if HF) and loads the model immediately.
   - `genie detach --served-model-name <name>` (or positional `genie detach <name>`, or `genie detach --all`) removes one or all specs from memory and disk, and unloads any loaded engines.

4. **Persistent sleeping registry**
   - Attached model specifications persist atomically (temp file plus rename) to `~/.cache/genie/attached-models.json` (override via `--registry` or `GENIE_REGISTRY`).
   - On daemon restart, persisted models load into the registry in `sleeping` state with zero GPU memory allocated.
   - `genie model rm (<name>... | --all)` manages local model weight cleanup, while `genie cache ls` and `genie cache rm (<id|model>... | --all)` inspect and remove SSD cold-tier prefix caches without silently killing running services.

5. **On-demand wake, serialized Metal transitions, two-level token-aware scheduling, and keep-one-alive**
   - Concurrent requests for the same sleeping model coalesce onto one prepare/load cycle and cohort-admit up to `max_concurrency` waiting requests together so Genie's L2 continuous-batching engine fills GPU lanes immediately on wake.
   - A global serialized transition gate allows at most one Metal unload/load transaction at a time and counts all `Loaded | Loading | Unloading` slots atomically inside one lock scope, preventing two heavy models from loading into UMA concurrently.
   - `--max-loaded-models <n|auto>` (env `GENIE_MAX_LOADED_MODELS`) defaults to `1` to keep a single model resident on tight UMA hosts; setting `2` or `auto` enables UMA-budgeted co-residency inside `min(MTLDevice.recommendedMaxWorkingSetSize, 3/4 * hw.memsize)`.
   - Un-drained resident models keep a `5s` post-active idle grace window (`DEFAULT_IDLE_SWITCH_GRACE`) when `active_requests` drops to `0` so multi-turn agent tool-execution gaps stay warm without thrashing SSD weights; models already idle `>= 5s` or drained via Smart Drain yield immediately (`0 ms`). Under concurrent multi-model contention, requests queue per model; resident models amortize round-trip switch cost (`max(2 * T_resident, T_resident + max_waiting_T_switch)`, capped at `60s`) before entering anchor-based Smart Drain (admitting only short piggybacks that fit inside the remaining in-flight anchor duration without interrupting active generations). Unloading spills live hot prefix leaves to SSD cold tier (`hot_resident = false`) so incremental turns are preserved across swaps.
   - At each switch point, cold model queues are elected by a hard starvation guard (`MAX_SKIPPED_EPOCHS = 3` or wait >= `60s` -> FIFO) and a dimensionless score combining prefill/decode work amortization, continuous-batching lane fill, and wait-time aging, with client-disconnect cancellation (`WakeCancelGuard`).
   - Already-loaded uncontended models take a zero-DOM JSON peek (`ModelFieldPeek`) and inline O(1) `try_acquire_loaded` fast path (no `spawn_blocking` hop and no token scan), keeping single-model benchmark latency and throughput unaffected.
   - A background reaper checks every 5 seconds and sleeps only secondary idle models (`loaded_count > 1`) whose `--idle-timeout` (default `10m`, or `off`) has elapsed. The single most-recently-active model always stays alive until detached or displaced.

6. **Dynamic API routing and `genie ps` visibility**
   - OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/models/{model_id}`, and Anthropic `/v1/messages`, `/v1/messages/count_tokens` resolve the requested `model` dynamically.
   - `/v1/messages/count_tokens` checks metadata via `lookup_model` without waking a sleeping model.
   - Every active generation holds an RAII lease until the stream ends or cancels.
   - `genie ps` probes the UDS control socket (400 ms timeout) and renders an adaptive `ATTACHED MODEL` table below the process table.

### Notes / Constraints / Caveats

- Add zero new Cargo dependencies: `crates/server` uses its existing `axum`, `serde`, `serde_json`, `tokio`, and `tokio-util`; the CLI UDS client uses `std::os::unix::net::UnixStream`.
- Keep `unsafe_code` forbidden in `crates/server` and denied in `crates/genie` (zero new `unsafe` blocks).
- Keep `crates/server` strictly model-agnostic and device-agnostic; all Metal, Hugging Face, and UMA estimation logic stays in `crates/genie`.
- Keep external OpenAI, Anthropic, and existing CLI flag contracts wire-compatible.

### Boundaries

- **Always:**
  - Keep management endpoints exclusively on the `0600` local UDS.
  - Hold an active lease for the full lifetime of each HTTP generation so no resident engine is shut down while serving requests.
  - Run `engine.shutdown()` outside manager mutexes on unload, replace, detach, and daemon shutdown so cold-tier prefix caches and MoE hotsets flush cleanly.
  - Run `make lint` against the CI pinned Rust toolchain to match CI clippy parity.
- **Ask first:**
  - Any proposal to expose admin endpoints over TCP or add authentication tokens for remote management.
  - Any proposal to add new crates to `Cargo.toml`.
  - Changing the default `10m` secondary idle timeout or `60s` fairness epoch window.
- **Never:**
  - Evict a model with `active_requests > 0` mid-generation.
  - Sleep the sole active resident model on an idle timeout.
  - Clobber a control socket owned by another live Genie process.

### Risks and Mitigations

- **Live socket clobbering on duplicate start** → Connect-probe existing socket paths before unlinking; fail fast if a live daemon accepts the connection, and unlink only dead sockets.
- **Mid-request engine teardown or use-after-free** → Track every in-flight generation with an RAII `ActiveLease` stored inside `ActiveGuard`; allow eviction only when `active_requests == 0` and execute `shutdown()` outside locks.
- **Concurrent duplicate loads for the same sleeping model** → Transition the slot to `Preparing` under the mutex and block subsequent callers on a `Condvar` until the single load finishes or fails.
- **Hot-model thrashing vs. cold-model starvation** → Defer cold-model election until a slot is free or a resident victim is evictable, keep a `5s` post-active idle grace window for un-drained models while switching immediately (`0 ms`) once idle `>= 5s` or drained, amortize round-trip `T_switch` under busy contention, use anchor-based Smart Drain to avoid extending drain tails, enforce a `MAX_SKIPPED_EPOCHS` starvation guard, and spill hot prefix leaves to SSD cold tier on unload.
- **Corrupted registry file on crash** → Write JSON to a sibling temporary file and atomically replace `attached-models.json` via `fs::rename`.

## Design Details

### Commands

Execution environment: local macOS Apple Silicon host. Use the CI-pinned Rust toolchain for `make lint` and `cargo test`, and `make package install` for local packaging.

```sh
# Format and lint (fmt + clippy + metallib + specs)
cargo fmt --all
make lint

# Server and CLI unit + integration tests
cargo test -p server -p genie

# Package and install local binary
make package install

# Local interactive usage
genie start --port 8000
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie attach --served-model-name inkling --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic --preload
genie ps
genie detach --served-model-name inkling
```

### Project Structure

```text
crates/server/src/
  engine.rs          # ModelEntry, ResolvedModel, ResolveModelError, ModelRouter, SingleModelRouter
  error.rs           # ApiError::overloaded_with_detail for wake/queue refusals
  protocol.rs        # models_list_json for 0, 1, or N attached models
  api.rs             # Shared::with_router, model-name dispatch, WakeCancelGuard, ActiveGuard lease
  serve.rs           # RouterServeConfig, bind_router, serve_router
  control.rs         # Owner-only UDS axum server and stdlib UnixStream ControlClient
  lib.rs             # Exports `pub mod control`
crates/server/tests/
  http_api.rs        # Empty-boot and multi-model OpenAI + Anthropic routing integration test
crates/genie/src/
  registry.rs        # ModelManager, ModelLoader, atomic JSON persistence, reuse queue, UMA LRU, reaper
  main.rs            # Empty-boot serve/start, RealModelLoader, attach/detach/model/cache CLI, help text
  launchd.rs         # Path normalization for --control-socket and --registry
  status.rs          # UDS status probe and adaptive ATTACHED MODEL table in `genie ps`
docs/
  serve.md           # User guide for empty boot, attach/detach, UDS control plane, and ps
```

### Code Style

Follow repository Rust rules in [AGENTS.md](../AGENTS.md): zero `unsafe`, explicit `Result` errors, American English identifiers, and `UpperCamelCase` acronyms (`Uma`, `Uds`, `Kv`). Keep the server-to-manager seam minimal and model-agnostic:

```rust
pub trait ModelRouter: Send + Sync {
    fn list_models(&self) -> Vec<ModelEntry>;
    fn lookup_model(&self, model_id: &str) -> Option<ModelEntry>;
    fn try_acquire_loaded(&self, _model_id: &str) -> Option<Result<ResolvedModel, ResolveModelError>> { None }
    fn acquire_model(
        &self,
        model_id: &str,
        estimate: RequestTokenEstimate,
        cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError>;
}
```

### Implementation Plan

- [x] **T1 · Multi-model `ModelRouter` and HTTP dynamic routing**
      Blocked by: None
      Owns: `crates/server/src/engine.rs`, `crates/server/src/error.rs`, `crates/server/src/protocol.rs`, `crates/server/src/api.rs`, `crates/server/src/serve.rs`, `crates/server/tests/http_api.rs`
      Gate: review
      Acceptance: Empty-boot server returns `200 []` on `/v1/models` and `404 model_not_found` on inference endpoints; OpenAI Chat, OpenAI Responses, Anthropic Messages, and `count_tokens` dispatch by request `model`; client disconnect sets the wake `CancelToken`; `ActiveGuard` holds `ResolvedModel.lease` until generation ends; all 153 existing `server` tests remain green.
      Verify: `PATH="$HOME/.rustup/toolchains/1.99.0-aarch64-apple-darwin/bin:$PATH" cargo test -p server --test http_api --test agent_protocols`

- [x] **T2 · Owner-only UDS control plane server and client**
      Blocked by: None
      Owns: `crates/server/src/control.rs`, `crates/server/src/lib.rs`
      Gate: review
      Acceptance: `bind_control_socket` creates an owner-only (`0600`) UDS, refuses to overwrite a live socket, removes stale sockets, and unlinks on shutdown; `ControlClient` speaks HTTP/1.1 over `std::os::unix::net::UnixStream` for `status`, `attach` (including 409 conflict and `--replace`), and `detach` (including 404) with zero new Cargo dependencies.
      Verify: `PATH="$HOME/.rustup/toolchains/1.99.0-aarch64-apple-darwin/bin:$PATH" cargo test -p server --lib control::tests`

- [x] **T3 · `ModelManager` with persistent registry, two-level token-aware scheduler, UMA LRU, and keep-one-alive**
      Blocked by: T1, T2
      Owns: `crates/genie/src/registry.rs`
      Gate: review
      Acceptance: Attached specs persist atomically to `attached-models.json` and restore in `sleeping` state; concurrent requests to one sleeping model coalesce onto one load and cohort-admit up to `max_concurrency`; un-drained resident models retain a `5s` post-active idle grace window while models already idle `>= 5s` or drained switch with `0 ms` extra wait; busy contention amortizes round-trip `T_switch` (`max(2 * T_resident, T_resident + T_waiting)`, capped at `60s`) before Smart Drain; cold queues elect by starvation guard (`MAX_SKIPPED_EPOCHS = 3`) + dimensionless prefill/decode amortization + batch fill + aging; UMA-tight wakes serialize `shutdown()` (spilling hot prefix leaves to SSD cold tier) before `open()`; secondary idle reaper sleeps only non-primary models when `loaded_count > 1` and keeps active/most-recent models alive.
      Verify: `cargo test -p genie registry::tests`

- [x] **T4 · Empty-boot CLI (`serve`, `start`), `attach`/`detach` commands, and `launchd` normalization**
      Blocked by: T3
      Owns: `crates/genie/src/main.rs`, `crates/genie/src/launchd.rs`
      Acceptance: `genie serve` and `genie start` accept zero model flags while keeping `--model` and `--model-hf` preloading intact; `genie attach` validates and absolutizes local paths before calling UDS; `genie detach` accepts `--served-model-name` or positional `<name>`; `genie cache ls` and `genie cache rm (<id|model>... | --all)` list and remove SSD prefix caches; `genie --help` and scoped subcommand help cover `attach`, `detach`, `model`, and `cache`.
      Verify: `PATH="$HOME/.rustup/toolchains/1.99.0-aarch64-apple-darwin/bin:$PATH" cargo test -p genie -- start_stop_ps_usage hf_flags_parse`

- [x] **T5 · `genie ps` UDS attached-model dashboard**
      Blocked by: T2, T3
      Owns: `crates/genie/src/status.rs`
      Acceptance: `genie ps` probes the UDS control socket with a 400 ms timeout, updates the service row summary (`(empty)`, `<name> [<state>]`, or `<N> attached (<L> loaded)`), and renders a terminal-width-adaptive `ATTACHED MODEL` table (`STATE`, `REQ`, `CTX`, `UMA`, `IDLE`, `SOURCE`) without wrapping at 80 or 120 columns.
      Verify: `PATH="$HOME/.rustup/toolchains/1.99.0-aarch64-apple-darwin/bin:$PATH" cargo test -p genie status::tests`

- [x] **T6 · Documentation, Rust 1.99.0 lint gate, packaging, and live Metal GPU E2E smoke test**
      Blocked by: T4, T5
      Owns: `docs/serve.md`, `specs/2026-12-08-dynamic-model-attach-wake.md`
      Acceptance: `docs/serve.md` documents empty boot, `attach`/`detach`, UDS control plane, and `ps`; `make lint` passes under `Rust 1.99.0` with zero warnings and valid specs; live macOS Metal smoke test verifies empty boot → `attach` (sleeping) → duplicate 409 → OpenAI wake → Anthropic hot reuse → `genie ps` → `detach` (unload) → empty `/v1/models`.
      Verify: `PATH="$HOME/.rustup/toolchains/1.99.0-aarch64-apple-darwin/bin:$PATH" make lint && make package install`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

Update existing `crates/genie/src/main.rs` CLI parser tests where `ServeOptions.model` changes from `ModelSource` to `Option<ModelSource>` and where empty-argument `serve`/`start` previously expected an error.

#### Unit tests

- `crates/server`: `control::tests::uds_control_plane_roundtrips_status_attach_replace_and_detach`, `api::tests::estimate_request_tokens_handles_ascii_cjk_and_budget_fields`, plus all existing unit tests in `crates/server/src/`.
- `crates/genie`: `registry::tests::{lazy_wake_coalesces_concurrent_requests_and_persists_across_restarts, serialized_transition_prevents_concurrent_double_load, work_conserving_idle_switch_has_zero_artificial_delay, smart_drain_piggybacks_short_request_and_holds_long_request, token_aware_queue_election_prefers_higher_batch_work_and_enforces_starvation_guard, cohort_batch_admission_wakes_max_concurrency_siblings_together, hot_model_reuse_queues_cold_wake_until_idle_and_honors_cancel, keep_one_alive_sleeps_only_secondary_idle_models, parse_idle_timeout_and_residency_knobs, detach_waits_for_active_leases_and_serializes_metal_teardown, free_capacity_election_does_not_deadlock_with_oversized_cold_model}`, `status::tests::htop_status_report_renders_meters_and_process_table`, and `tests::start_stop_ps_usage_and_argument_validation`.

#### Integration tests

- `crates/server/tests/http_api.rs`: `empty_boot_and_multi_model_router_dispatches_openai_and_anthropic` covering empty `/v1/models`, 404 before attach, empty/duplicate `"model"` JSON edge cases, dynamic attach of two models, OpenAI Chat routing to model A, Anthropic Messages routing to model B, detach returning 404, and RAII lease release.

#### e2e tests

- Local macOS Apple Silicon end-to-end smoke test against the packaged `genie` binary on an isolated port, control socket, and registry file:
  1. Start empty `genie serve` and verify `GET /v1/models` returns `200 []`.
  2. Attach a cached checkpoint (`gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`) as `qwen4` without `--preload` and verify `state=sleeping`.
  3. Re-attach `qwen4` without `--replace` and verify conflict rejection.
  4. Send OpenAI `/v1/chat/completions` for `qwen4` and verify on-demand Metal wake and valid completion.
  5. Send Anthropic `/v1/messages` for `qwen4` and verify immediate hot-model reuse.
  6. Run `genie ps` in a 140-column PTY and verify the live `ATTACHED MODEL` table.
  7. Run `genie detach --served-model-name qwen4` and verify Metal unload and empty `/v1/models`.

## Alternatives

- **Admin endpoints on the inference TCP port**: Rejected because `genie serve` defaults to `0.0.0.0:8000`; isolating management to a `0600` local UDS avoids network exposure and token plumbing.
- **Immediate HTTP 503 when another model is busy**: Rejected because per-model queueing with disconnect cancellation avoids spurious client errors while amortized epochs, Smart Drain, and a `60s` fairness ceiling prevent both thrashing and starvation.
- **Long fixed switch cooldown (e.g. `30s`)**: Rejected because a blanket cooldown stalls interactive switches even when the resident model has already been idle; a short `5s` post-active idle grace window (bypassed immediately once idle `>= 5s` or after Smart Drain) combined with round-trip `T_switch` busy amortization bridges multi-turn agent tool gaps without penalizing interactive switches.

## Open Questions

None.
