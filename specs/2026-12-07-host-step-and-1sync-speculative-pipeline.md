# Spec: Mid-Graph Metal HostStep, GPU Row-Cache Gather, and 1-Sync Speculative Pipeline

Status: Building
Type: Feature

## Summary

Long-horizon multi-turn serving of `Qwen4-35B-A3B` with `DFlash2` (`128K` context, `c = 2`, `T = 0.6`, SSD cold tier `8 GiB`) currently requires two host-to-GPU command-buffer barriers (`2-sync`) per speculative round because external Per-Layer N-gram Embedding (PLE) row indices are hashed and staged on the CPU between the `Draft` and `Verify` passes. That extra barrier creates a `1.0–1.5 ms` GPU idle bubble per round, drives top-edge GPU History sawtooth on macOS, keeps `PleRowCache` in `512 MiB` of host-dequantized `BF16` RAM, and leaves Genie's `40K c = 2` round latency at `22.1 ms` (`19.25 ms` Verify GPU + `2.48 ms` Draft GPU + CPU/PLE gap) versus `15.33 ms` on the reference `1-sync` engine (`157.4 / 161.9 tok/s` Per-User versus `210.7 / 232.0 tok/s`).

This specification defines a model-agnostic `crates/metal` mid-graph `HostStep` primitive built on `MTLSharedEvent`, generic GPU SplitMix64 n-gram hashing and raw `Q4G64` row-cache gather kernels, a `1-sync` speculative execution pipeline for `qwen4_moe` reusing Genie's existing GPU draft-selection and `SpecTreeRejectMeta` infrastructure, targeted `c = 2` multi-lane Verify/Draft GPU kernel optimizations, and a 256-expert stochastic `VerifyBudget` width planner to push `Qwen4-35B-A3B` AgentX Per-User throughput above the reference engine on both `--profile genie` (`> 210.70 tok/s`) and `--profile splash` (`> 232.02 tok/s`) with zero regression to existing models.

## Motivation

### Goals

- **Provide a reusable, model-agnostic mid-graph `HostStep` primitive in `crates/metal`.** Allow an open Metal `Encoder` to signal a persistent host worker via `MTLSharedEvent`, keep the GPU busy with independent beside dispatches while the host runs a short bounded staging closure, and hardware-wait on completion without draining the command queue. Design audited `Send + Sync` buffer/event handles and RAII drop-join semantics so `qwen4` PLE, `hy4_flash` Engram, and NVMe-streamed MoE (`MoeSlotPool`) can share it safely without `unsafe` in model crates.
- **Move n-gram hashing and quantized external-row dequantization onto the GPU.** Compute SplitMix64 row indices directly from GPU token buffers (`linear` and `tree` layouts), store cached external table rows in GPU-readable 2-buffer SoA raw `Q4G64` `StorageModeShared` buffers (`144.0 MiB` GPU slab ceiling at `2,097,152` rows versus `512 MiB` `BF16` slab, with geometric main-thread pre-growth and `0 B` upfront), and gather-dequantize rows into exact `FP32` on GPU so host staging writes only `u32` slot indices on cache hits and runs bounded `F_NOCACHE pread` strictly on cold misses.
- **Fuse `Qwen4-35B-A3B + DFlash2` decode into a `1-sync` speculative pipeline.** Reuse `Drafter::prepare_batch_tree_scores` / `encode_batch_tree_scores`, `draft_select_tree_gpu` (with linear-chain mode and in-kernel suffix-lookup corroboration emitting the 4608-byte `SpecTreeRejectMeta` ABI), and `Sampler::encode_spec_tree_reject_rows_from_gpu_meta` to execute `Draft -> GPU select/sample -> GPU n-gram hash -> HostStep(Beside Layer 0 or Inline for Layer-0 PLE) -> Verify(Layer 1..39) -> GPU topk32 rejection` with a single host synchronization per speculative round.
- **Close the remaining `c = 2` pure-GPU Verify + Draft kernel delta and wire 256-expert stochastic `VerifyBudget` (`22.1 ms -> <= 14.8–15.5 ms`).** Eliminate code-verified `c = 2` GPU bottlenecks — including `DFlash2` `BF16` `DFLASH_MATMUL_ROW_TILE = 8` double-reads at `rows = 16`, `256`-expert MoE `SK4_M16` low-count overhead, serial per-lane QSA indexer/GQA dispatch across 10 layers, and unwired stochastic `VerifyBudget` (currently greedy-only and hardcoded to `128` experts).
- **Surpass the reference engine on valid `900s` AgentX (`c = 2`, `128K`, `T = 0.6`, SSD `8 GiB`, M5 Max, `submission_valid=true`, `0` errors):**
  - `genie+dflash2` (`--profile genie`): Per-User `> 210.70 tok/s`, TTFT p50 `<= 650 ms`, Cache Hit `>= 94%`, Peak RSS `<= 30 GiB`.
  - `genie+dflash2 (splash config)` (`--profile splash`): Per-User `> 232.02 tok/s`, TTFT p50 `<= 550 ms`, Cache Hit `>= 96%`, Peak RSS `<= 28 GiB`.
  - Standard Text (`16K / c = 1, 2, 4, 8 / T = 0`): zero regression versus `5096a549` (`Decode 8x >= 684 tok/s`, `Cached 2K TTFT <= 37 ms`, `100.0%` greedy match), plus recovering single-lane `Decode 1x >= 190 tok/s` once raw `Q4G64` GPU gather-dequantize restores full `FP32` PLE output precision and removes the `2-sync` bubble.

### Non-Goals

- Migrating `hy4_flash` Engram or `MoeSlotPool` to `HostStep` in this change (keep the `crates/metal` primitive generic and ready, but isolate runtime migration to a follow-up change to contain blast radius).
- Changing wire-frozen CLI flags, HTTP OpenAI/Anthropic schemas, or safetensors checkpoint formats.
- Modifying tuned production paths for `qwen3_5`, `inkling2`, `minicpm5`, or non-causal `dflash2` models.
- Relaxing greedy or stochastic speculative rejection math (approximate or lossy rejection is out of scope).

## Proposal

1. **Generic `crates/metal` `HostStep` runtime and `Encoder` integration.** Introduce a model-agnostic `HostStepRunner` in `crates/metal/src/nn/host_step.rs` built on `MTLSharedEvent` (`wait_until_signaled_value_timeout_ms`, `set_signaled_value`) and existing `Encoder::signal_event` / `Encoder::wait_event` in [crates/metal/src/nn.rs](../crates/metal/src/nn.rs). Provide narrow, audited `Send + Sync` handles (`SharedEventHandle`, `HostBufferView`, `HostBufferMutView`) inside `crates/metal` so `#![forbid(unsafe_code)]` model crates can pass GPU staging views safely. Enforce RAII worker join-on-drop in `HostStepTicket` (preventing worker races on early `?` encode errors after `signal_event`) and unconditional completion signaling with a shared error latch on error/panic/timeout.
2. **Generic GPU n-gram hashing and raw `Q4G64` row-cache gather kernels in `crates/metal`.** Add mechanism-named `ngram_hash_splitmix64_u32` (linear chains, parent-indexed trees, per-lane `prior_tokens`, EOS context reset, per-layer multipliers/prime sizes/offsets) and `row_cache_gather_q4g64_f32` (reading `u32` slot indices from 2-buffer SoA `StorageModeShared` raw `Q4G64` slabs — `64B` packed + `8B` interleaved `(scale_u16, bias_u16)` supporting `BF16` and `F16` scales — with strict `slot_id < allocated_slots` bounds checking emitting `0.0f` on sentinel/OOB so a faulted `HostStep` never triggers a GPU MMU fault).
3. **Raw `Q4G64` GPU-readable `PleRowCache` in `crates/models/qwen4`.** Add `PleMmapTable::read_row_raw_q4g64` (with clean fallback via `is_uniform_q4g64()` for float/non-Q4G64 tables). Re-architect `PleRowCache` onto 2-buffer SoA `StorageModeShared` Metal buffers (`144.0 MiB` GPU slab ceiling at `2,097,152` rows, `<= 198 MiB` GPU slab + slot metadata, `0 B` upfront) grown geometrically via main-thread `ensure_headroom()` strictly **before** CB1 binds the buffers. Pin every hit and miss slot for the active round with epoch-pinning before evicting, handle `max_rows < unique_lookups` (including `max_rows == 0`) via a small non-cached GPU overflow region or host-staged fallback (eliminating CLOCK infinite loops), and replace per-miss `Mutex<Vec<f32>>` allocations in `PlePreadJob` with flat pre-allocated raw-byte staging slices.
4. **`1-sync` speculative pipeline reusing `encode_batch_tree_scores` + `draft_select_tree_gpu` + `SpecTreeRejectMeta`.** Run `LookupIndex::query_lookup_index` on the host before CB0, pick fixed pre-draft `W_i` via a calibrated 256-expert width planner, and encode `Drafter::encode_batch_tree_scores` -> `draft_select_tree_gpu` (adding a `linear_chain` mode flag and in-kernel step-0 lookup corroboration emitting the existing 4608-byte `SpecTreeRejectMeta` layout) -> `ngram_hash_splitmix64_u32` -> `signal_event` -> `HostStepMode::Beside` (overlapped with Layer 0; automatically `Inline` if `ple_layer_ids` includes Layer 0, and multi-PLE aware) -> `wait_event` -> `row_cache_gather_q4g64_f32` -> Layers `1..39` -> `lm_head` -> `Sampler::encode_spec_tree_reject_rows_from_gpu_meta` -> single `commit_and_wait`. Unconditionally advance `ple_state.token_context` on both partial and full acceptance (`accepted_rows == inflight`), pre-size `qwen_capture >= 128` rows, route `pending_commit.rows > block_size` through `DrafterBatchScratch`, thread `EngineOpenOptions::disable_async_schedule` into `Qwen4Resident`, and gate `1-sync` cleanly on `is_greedy() || can_use_gpu_meta_tree_reject()` (`1 <= top_k <= 32`), `rope_delta == 0`, default penalties, and `!split.is_split()` (allowing `1-sync` under `GENIE_TRACE_ATTRIBUTION=forward` / `Split::Off` so `Instrument` tests can assert zero GPU bubble directly).
5. **Targeted `c = 2` pure-GPU Verify & Draft kernel closure (`T6a`) + 256-expert stochastic `VerifyBudget` (`T6b`).** Measure `40K c = 1` vs `c = 2` under both `GENIE_TRACE_ATTRIBUTION=forward` and `kernel` (`T0`), then ship shape- and tier-gated Metal 4 optimizations (`T6a`: `BM = 16` `BF16` MMA/TensorOps tile for `DFlash2` `rows = 9..=16` eliminating duplicate weight reads, multi-lane `DFlash2` commit/attention batching, 256-expert MoE `cnt[e] <= 2` fast path vs `SK4_M16`, multi-lane QSA indexer/GQA batching across 10 layers, and `total_rows > 16` router/cliff control) plus a 256-expert `VerifyCostRegime` wired into both greedy and stochastic `T > 0` lanes with `calibration_tracker` sampled-label collection (`T6b`).

### User Stories

#### Story 1
As a macOS developer running long-horizon `128K` coding agent sessions on `Qwen4-35B-A3B`, I want Genie to deliver higher Per-User throughput than competing engines with flat GPU utilization and minimal CPU overhead, so multi-turn agent workflows finish faster without heating or stalling my workstation.

#### Story 2
As a Genie engine engineer onboarding future architectures with NVMe-backed tables or streamed MoE weights (such as `Hy4-flash` Engram and oversized MoE models), I want a generic `crates/metal` `HostStep` primitive and GPU row-cache gather kernels, so new models can overlap host staging with GPU compute without writing custom synchronization code.

#### Story 3
As a performance and correctness engineer debugging or benchmarking Genie, I want `--no-async-schedule` (`GENIE_NO_ASYNC_SCHEDULE=1`) and split kernel attribution (`GENIE_TRACE_ATTRIBUTION=family|kernel`) to disable `HostStep` cleanly and run strictly synchronous `2-sync` execution with bit-identical greedy output, while `GENIE_TRACE_ATTRIBUTION=forward` (`Split::Off`) keeps `1-sync` measurable via `Instrument`.

### Core Features & Acceptance Criteria

#### 1. Generic `crates/metal` `HostStep` Mid-Graph Synchronization Primitive
- Public, model-agnostic API in `crates/metal/src/nn/host_step.rs` (`HostStepRunner`, `HostStepMode::{Beside, Inline}`, `HostStepTicket`, `SharedEventHandle`, `HostBufferView`, `HostBufferMutView`, `HostStepError` / `GpuError` integration) built on `MTLSharedEvent`, `Encoder::signal_event`, and `Encoder::wait_event`.
- **Acceptance criteria:**
  - Single persistent host thread wakes via kernel-backed `MTLSharedEvent::wait_until_signaled_value_timeout_ms` (zero busy-spin CPU when idle) and joins cleanly on `Drop`.
  - `HostStepTicket` enforces RAII join-on-drop on both `Ok` and early `?` `Err` returns after `signal_event`, guaranteeing zero worker thread race against next-round state or teardown, and forbids awaiting `HostStepTicket` synchronously on the encoding thread before CB1 is committed.
  - GPU device test proves full round-trip: GPU writes buffer A -> `signal_event` -> `HostStep` reads A via `HostBufferView` and writes buffer B via `HostBufferMutView` while GPU executes independent beside work -> `wait_event` -> GPU reads B -> exact numerical parity against CPU reference.
  - Fault-injection tests prove (a) early `?` encode error after `signal_event` drains the worker cleanly without races, and (b) a host closure error, panic, or timeout records the error latch, unconditionally advances the completion event (and monotonic event counter) so the GPU never hits a Metal watchdog, and surfaces `HostStepError` to the Rust caller.
  - When `disable_async_schedule` is enabled, zero `HostStep` worker thread is spawned.

#### 2. Generic GPU SplitMix64 N-Gram Hashing & Raw `Q4G64` Row-Cache Gather
- Model-agnostic kernels in `crates/metal` following canonical mechanism-first naming (strictly zero `_m1.._m15` row-count tokens, zero model brand tokens):
  - `ngram_hash_splitmix64_u32`: supports both linear chains and parent-indexed trees from GPU token buffers, per-lane prior context (`ngram_size - 1` tokens), EOS context reset, per-layer multipliers, and per-head prime vocab sizes/offsets.
  - `row_cache_gather_q4g64_f32`: reads `u32` slot indices into 2-buffer SoA `StorageModeShared` raw `Q4G64` slabs (`packed` `64B`/row + `meta` interleaved `(scale_u16, bias_u16)` `8B`/row, supporting both `BF16` and `F16` scales) and emits exact `FP32` embeddings, with strict `slot_id < allocated_slots` bounds checking (`u32::MAX` sentinel / OOB writes `0.0f` and returns safely).
- **Acceptance criteria:**
  - GPU vs CPU bit-exact parity test for linear, tree, multi-lane, and EOS-boundary n-gram hashing.
  - GPU vs CPU numerical parity test (`<= 1e-5` abs / exact `BF16` & `F16` ULP) for raw `Q4G64` gather-dequantize across cold-miss, cache-hit, and sentinel/OOB slot indices (zero GPU MMU fault).
  - `GATED_HC_KERNELS` and `BLOCK_SPARSE_TENSOR_KERNELS` added to `shipped_kernel_names_forbid_small_m_row_count_tokens` in [crates/metal/src/metallib.rs](../crates/metal/src/metallib.rs), and both kernels registered in `tools/verify` (`make verify` and `make verify negative-control` pass).
  - Qwen4 `PleRowCache` (`2,097,152` rows, `ple_head_dim = 128`) GPU slab ceiling reduced from `512 MiB` (`BF16`) to `144.0 MiB` (`<= 198 MiB` including slot-key/epoch arrays; `0 B` upfront via geometric main-thread `ensure_headroom()`), with clean `is_uniform_q4g64()` fallback for float/non-`Q4G64` tables and deadlock-free handling of `max_rows == 0` and `max_rows < unique_lookups`.

#### 3. Qwen4 `1-Sync` Speculative Pipeline
- Reuses `Drafter::prepare_batch_tree_scores` / `encode_batch_tree_scores`, `draft_select_tree_gpu` (linear-chain mode + in-kernel step-0 lookup corroboration emitting the 4608-byte `SpecTreeRejectMeta` ABI), and `Sampler::encode_spec_tree_reject_rows_from_gpu_meta` to fuse `Draft -> GPU select/sample -> GPU n-gram hash -> HostStep(Beside Layer 0 or Inline) -> wait_event -> row_cache_gather_q4g64_f32 -> Layers 1..39 -> lm_head -> topk32 reject` into one host sync per round.
- **Acceptance criteria:**
  - Steady-state speculative round issues at most one host `waitUntilCompleted` sync per round (`1sync > 0, 2sync == 0` in `GENIE_SPEC_STATS`, and measurable under `GENIE_TRACE_ATTRIBUTION=forward` / `Split::Off`).
  - `ple_state.token_context` advances unconditionally on both partial and full acceptance (`accepted_rows == inflight`), `qwen_capture` is pre-sized `>= 128` rows, `pending_commit.rows > block_size` routes safely through `DrafterBatchScratch` (or `2-sync` fallback on that round), and `ple_layer_ids` containing Layer 0 or multiple PLE layers are handled cleanly.
  - `100.0%` greedy token parity (`T = 0`, compared at matched `total_rows <= 16` or `bf16` activation format) against `--no-async-schedule` (`2-sync` fallback) and exact lossless distribution preservation (`T > 0`) on `c = 1` and `c = 2`.
  - Clean automatic fallback to `2-sync` when `--no-async-schedule`, non-default sampling penalties, `!is_greedy() && !can_use_gpu_meta_tree_reject()` (`top_k == 0` or `top_k > 32`), `rope_delta != 0`, unsynced `spec_lane`, or split attribution (`Split::Family` / `Split::Kernel`) is active.
  - Real-checkpoint accuracy suite passes 100% (`P3` GSM8K `$11`, `P4` executable `merge_intervals`, `P6` `ID=ALPHA-2947-ZETA` on both `bf16` and `int8/auto`, Vision `Red`, `c = 4` isolation with `0` bleed, and `64K` needle `7391-4826`).

#### 4. `c = 2` Pure-GPU Verify & Draft Kernel Closure (`T6a`) + 256-Expert Stochastic `VerifyBudget` (`T6b`)
- Quantified `forward` + `kernel` attribution of `c = 1` (`8 rows`) vs `c = 2` (`10–16 rows`) on Apple M5 Max (`apple10`) (`T0`), followed by shape- and tier-gated Metal 4 optimizations (`T6a`) and 256-expert stochastic `VerifyBudget` + pre-draft width planner calibration (`T6b`).
- **Acceptance criteria:**
  - `40K c = 2` steady-state speculative round wall latency reduced from `22.1 ms` to `<= 15.5 ms` (target `<= 14.8 ms`), with `DFlash2` `c = 2` (`rows = 16`) BF16 projection double-read eliminated (`~2.48 -> <= 1.6 ms`).
  - Valid `900s` AgentX (`c = 2`, `128K`, `T = 0.6`, SSD `8 GiB`, `submission_valid=true`, `0` errors) on Apple M5 Max:
    - `--profile genie`: Per-User `> 210.70 tok/s`, TTFT p50 `<= 650 ms`, Cache Hit `>= 94%`, Peak RSS `<= 30 GiB`.
    - `--profile splash`: Per-User `> 232.02 tok/s`, TTFT p50 `<= 550 ms`, Cache Hit `>= 96%`, Peak RSS `<= 28 GiB`.
  - Standard Text (`16K / c = 1, 2, 4, 8 / T = 0`, `--prefix-cache auto`) shows zero regression against `5096a549` (`Decode 8x >= 684 tok/s`, `Cached 2K TTFT <= 37 ms`, `100.0%` greedy match) and recovers single-lane `Decode 1x >= 190 tok/s`.
  - Zero edits to `crates/models/{qwen3_5,inkling2,minicpm5,hy4_flash}/` or `crates/engine/src/{qwen3_5_resident,inkling_resident,minicpm5_resident}.rs`.
  - All new hardware-verified `[MEASURED]` / `[REFUTED]` findings back-propagated into [.agents/skills/genie-metal-kernels-overview/SKILL.md](../.agents/skills/genie-metal-kernels-overview/SKILL.md) and [.agents/skills/genie-model-bringup/SKILL.md](../.agents/skills/genie-model-bringup/SKILL.md) in the same change.

### Notes / Constraints / Caveats

- **No new external Cargo dependencies.** Build `HostStep` exclusively on `std::thread`, `std::sync`, and the existing `MTLSharedEvent` / `wait_until_signaled_value_timeout_ms` / `Encoder::signal_event` / `Encoder::wait_event` bindings already in [crates/metal/src/nn.rs](../crates/metal/src/nn.rs) and [crates/metal/src/io.rs](../crates/metal/src/io.rs).
- **Two-tier kernel ownership & blast-radius guard.** Keep `crates/metal` strictly model-agnostic and shape-parameterized; never mutate an existing tuned kernel cutoff in place for Qwen4's shapes without verifying canonical shapes across all shipped models under `make verify`.
- **Kernel naming grammar.** Follow `<op>[_<subop>]_[<w_dtype>_][<a_dtype>_][<schedule>][_m<tile>|_r<rows>]` strictly; never introduce `_m1.._m15` row-count tokens (enforced by `shipped_kernel_names_forbid_small_m_row_count_tokens` in [crates/metal/src/metallib.rs](../crates/metal/src/metallib.rs), extended in T2 to include `GATED_HC_KERNELS` and `BLOCK_SPARSE_TENSOR_KERNELS`).
- **`#![forbid(unsafe_code)]` boundary.** Keep `crates/models/qwen4/src/ple.rs` safe Rust; isolate all `Send + Sync` `MTLBuffer` / `MTLSharedEvent` wrappers inside `crates/metal/src/nn/host_step.rs`.
- **GPU exclusivity during profiling.** Run `T0` M5 Max attribution strictly without concurrent GPU `device-tests` or benchmarks.

### Boundaries

- **Always:**
  - Guarantee that `HostStep` joins cleanly on drop (even on early `?` encode errors) and signals its completion event on every exit path (success, error, timeout, or panic unwind), with GPU `allocated_slots` bounds-checking preventing MMU faults.
  - Keep `crates/metal` identifiers model-agnostic and compliant with repository Rust and Metal naming standards.
  - Honor `--no-async-schedule` (`GENIE_NO_ASYNC_SCHEDULE=1`) with bit-identical greedy parity.
  - Run `make lint`, `make test`, `make verify`, `make verify negative-control`, `python3 hack/lib/verify-specs.py`, and real-checkpoint Qwen4 accuracy checks before finalizing.
- **Ask first:**
  - Before changing any CLI flag, HTTP API schema, or safetensors converter output format.
  - Before modifying `qwen3_5`, `inkling2`, `minicpm5`, or `hy4_flash` runtime code.
  - Before adding any new external crate dependency.
- **Never:**
  - Never reallocate a bound `StorageModeShared` `MTLBuffer` inside a `HostStep` closure after CB1 has bound it.
  - Never ship a kernel or heuristic that drops greedy parity below `100.0%` or biases stochastic `T > 0` sampling away from the exact target distribution.
  - Never leave a GPU `wait_event` unbounded when host staging fails or times out.
  - Never regress Standard Text throughput or other model crates while tuning `c = 2` AgentX.

### Risks and Mitigations

- **`Buffer` and `MTLSharedEvent` are `!Send`/`!Sync` while `ple.rs` uses `#![forbid(unsafe_code)]`** → Define audited `SharedEventHandle`, `HostBufferView`, and `HostBufferMutView` wrappers in `crates/metal/src/nn/host_step.rs`, enforcing exclusive CPU/GPU ownership across `signal_event` / `wait_event` by construction.
- **Early `?` error return after `Encoder::signal_event` leaving the `HostStep` worker racing against teardown or the next round** → `HostStepTicket` unconditionally drains/joins its submitted worker job in `Drop` on both `Ok` and `Err` paths before control returns from `execute_forward_graph_with`.
- **GPU MMU page fault if `HostStep` aborts/panics/times out and RAII advances `done_value` while `ple_slot_ids` is incomplete** → Bounds-check `slot_id < allocated_slots` (and reserve `u32::MAX` sentinel) inside `row_cache_gather_q4g64_f32` to output `0.0f` safely, check the `HostStepTicket` error latch immediately after `encoder.finish()` before advancing any session state, and advance the runner's monotonic event counter past `done_value`.
- **Lazy `StorageModeShared` `MTLBuffer` growth invalidating CB1 bindings if performed inside `HostStep`** → Grow raw `Q4G64` cache slabs geometrically (`0 -> 64K -> 256K -> 1M -> 2M` rows) strictly on the main thread via `PleRowCache::ensure_headroom()` before encoding CB1.
- **Intra-round CLOCK eviction overwrite or infinite loop when `max_rows < unique_lookups` (or `max_rows == 0`)** → Pin all hit + miss slots for the active round with epoch-pinning before evicting, and route rounds where `max_rows < unique_lookups` through a dedicated non-cached GPU overflow region (or host-staged fallback).
- **Silent `ple_state.token_context` freeze on full acceptance (`accepted_rows == inflight`) in `1-sync`** → Add `finish_speculative_lane_with_tokens(session, accepted_tokens)` updating `ple_state.token_context` unconditionally on both partial and full acceptance while preserving `conv1d` rollback on partial acceptance.
- **Runtime `GpuError::Encode` when stochastic `top_k == 0` or `top_k > 32`, `rope_delta != 0`, or `pending_commit.rows > block_size`** → Gate `1-sync` explicitly on `is_greedy() || can_use_gpu_meta_tree_reject()`, `rope_delta == 0`, pre-sized `qwen_capture >= 128`, and `DrafterBatchScratch` (or single-round `2-sync` fallback) for `pending_commit.rows > block_size`.
- **256-expert MoE DRAM floor at `total_rows = 16` keeping `c = 2` above `15.5 ms` even with `1-sync`** → Run `T0` attribution first, ship `T6a` pure-GPU `c = 2` kernels (`DFlash2` `m16`, MoE `cnt[e] <= 2` / `SK4_M16`, multi-lane QSA) in parallel with `T5`, and wire a 256-expert stochastic `VerifyBudget` + pre-draft width planner in `T6b`.

## Design Details

### Commands

**Execution environment:** Local Apple M5 Max workstation (`64 GiB` UMA, `40c` GPU, `apple10`, Metal 4, macOS 26.6+, Rust toolchain + `xcrun metal` / `metallib` + `uv` / `agentx-harness`). Run all GPU profiling (`T0`), GPU tests, `make verify`, and benchmarks strictly sequentially on the host GPU with zero concurrent GPU workloads.

```sh
# Build Metal libraries and release binary
make build metallib
cargo build --release -p genie

# Fast workspace checks (CPU-safe)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python3 hack/lib/verify-specs.py

# Focused GPU unit & parity tests (sequential on M5 Max)
cargo test -p metal --features device-tests --lib host_step
cargo test -p metal --lib shipped_kernel_names_forbid_small_m_row_count_tokens
cargo test -p metal --features device-tests --test test_gated_hc_kernels
cargo test -p metal --features device-tests --lib draft_select_tree
cargo test -p dflash2 --lib
cargo test -p qwen4 --features device-tests --lib ple
cargo test -p qwen4 --features device-tests --test parity
cargo test -p engine --lib qwen4_resident

# Full repository verification gates
make test
make verify
make verify negative-control
make lint
make lint commits v0.2.1

# Valid 900s AgentX benchmark (both profiles, sequential, uncontended)
uv run python tools/bench/run.py --model qwen4-35b-a3b --engines genie \
  --speculative-mode on --skip-build --no-update --suites agentx \
  --agentx-duration 900 --agentx-concurrency 2 --context 131072 \
  --profile genie --align-concurrency --force-drafter \
  --genie-prefix-cache-cold --genie-prefix-cache-disk-quota 8g

uv run python tools/bench/run.py --model qwen4-35b-a3b --engines genie \
  --speculative-mode on --skip-build --no-update --suites agentx \
  --agentx-duration 900 --agentx-concurrency 2 --context 131072 \
  --profile splash --align-concurrency --force-drafter \
  --genie-prefix-cache-cold --genie-prefix-cache-disk-quota 8g
```

### Project Structure

```text
crates/metal/
  src/nn/host_step.rs                   # Model-agnostic MTLSharedEvent HostStepRunner, Send handles, RAII guard
  src/nn.rs                             # Encoder::host_step_beside / host_step_inline & re-exports
  src/nn/gated_hc.rs                    # GPU SplitMix64 n-gram hash & raw Q4G64 row-cache gather wrappers
  src/nn/draft_select_tree.rs           # Linear-chain flag + in-kernel lookup corroboration (SpecTreeRejectMeta)
  src/dflash.rs                         # c=2 BM=16 BF16 MMA/TensorOps projection dispatch (T6a)
  src/nn/moe.rs                         # Shape-gated 256-expert c=2 MoE dispatch improvements (T6a)
  src/nn/linear_dispatch.rs             # Shape-gated c=2 linear / lm_head dispatch improvements (T6a)
  src/metallib.rs                       # Register GATED_HC_KERNELS & BLOCK_SPARSE_TENSOR_KERNELS in naming guard
  src/attribution.rs                    # Kernel attribution registration for new Metal kernels
  kernels/nn_gated_hc.metal             # ngram_hash_splitmix64_u32 & row_cache_gather_q4g64_f32 kernels
  kernels/nn_draft_select_tree.metal    # Linear-chain flag & in-kernel lookup corroboration support
  kernels/dflash.metal                  # c=2 BM=16 BF16 drafter matmul & multi-lane commit/attn kernels (T6a)
  kernels/nn_moe_split_tensor.metal     # Shape-gated c=2 MoE verify dispatch improvements (T6a)
  kernels/nn_linear_tensor.metal        # Shape-gated c=2 linear / lm_head dispatch improvements (T6a)
  kernels/nn_block_sparse_tensor.metal  # Multi-lane c=2 QSA block-sparse GQA / indexer kernels (T6a)
  tests/test_gated_hc_kernels.rs        # GPU n-gram hash & raw Q4G64 gather parity + OOB safety tests
crates/models/dflash2/
  src/model.rs                          # Reuse prepare/encode_batch_tree_scores; c=2 BM=16 & multi-lane routing (T6a)
crates/models/qwen4/
  src/weights.rs                        # PleMmapTable::is_uniform_q4g64 & read_row_raw_q4g64
  src/ple.rs                            # 2-buffer SoA Q4G64 PleRowCache, ensure_headroom, epoch-pinned CLOCK
  src/qsa.rs                            # Multi-lane QSA indexer & block-sparse GQA wiring (T6a)
  src/model.rs                          # 1-sync Verify graph, finish_speculative_lane_with_tokens, multi-PLE support
  tests/parity.rs                       # Qwen4 1-sync vs 2-sync greedy/stochastic & full-acceptance parity tests
crates/spec/
  src/                                  # 256-expert top-8 VerifyCostRegime (T6b)
crates/engine/
  src/qwen4_resident.rs                 # disable_async_schedule, 1-sync loop, 256-expert stochastic VerifyBudget (T5/T6b)
tools/verify/
  src/kernels/                          # Submodule verification + negative-control suites for new Metal kernels
.agents/skills/genie-metal-kernels-overview/
  references/                           # Back-propagated [MEASURED]/[REFUTED] Metal 4 & HostStep findings
.agents/skills/genie-model-bringup/
  references/                           # Updated 1-sync HostStep & N-gram external-table bring-up guidance
```

### Code Style

Follow the workspace Rust style, `UpperCamelCase` acronym rules (`Gpu`, `Kv`, `Qsa`, `Gdn`, `Ple`, `Mtl`), `<Subject>Error` naming, and `_r<rows>` Metal kernel naming in [AGENTS.md](../AGENTS.md):

```rust
/// Mid-graph GPU-to-host synchronization schedule for [`Encoder::host_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostStepMode {
    /// Keep the GPU busy executing independent `beside` compute dispatches
    /// while the host closure runs, then hardware-wait before dependent work.
    Beside,
    /// Signal the host worker and immediately hardware-wait for completion.
    Inline,
}
```

### Implementation Plan

- [x] **T0 · Uncontended `c = 1` vs `c = 2` Qwen4 GPU attribution spike (GPU-exclusive)**
      Blocked by: None *(must run solo on M5 Max before starting GPU tests of later tasks)*
      Owns: Read-only profiling run; records measured hotspot breakdown for `T6a` / `T6b`
      Gate: review
      Acceptance: Collect **both** `GENIE_TRACE_ATTRIBUTION=forward` (true unsplit Verify/Draft wall and GPU ms) and `GENIE_TRACE_ATTRIBUTION=kernel` (relative per-kernel GPU breakdown) plus `GENIE_SPEC_STATS=1` on identical `40K` prompts comparing `c = 1` (`8 rows`) vs `c = 2` (`10, 12, 16 rows`) under `--profile genie` and `--profile splash`. Quantify the six code-verified candidates (`DFlash2` `BM = 8` double-read at `rows = 16`, 256-expert MoE DRAM floor / `SK4_M16` `cnt[e] <= 2`, serial per-lane QSA across 10 layers, `total_rows > 16` router/`lm_head` cliff, `DFlash2` multi-lane `encode_commit_batch`, and `gdn_step_deferred_batched8_f32`) accounting for `>= 90%` of the Verify + Draft GPU delta, and lock the `T6a` target list.
      Verify: `GENIE_TRACE_ATTRIBUTION=forward` and `GENIE_TRACE_ATTRIBUTION=kernel` traces against `target/release/genie serve` at `40K` (`c = 1` vs `c = 2`), confirming top-15 kernel deltas sum to the measured Verify + Draft gap.

- [x] **T1 · Generic `crates/metal` `HostStepRunner`, `Send + Sync` handles, and `Encoder` integration**
      Blocked by: T0 *(avoids M5 Max GPU contention with T0)*
      Owns: `crates/metal/src/nn/host_step.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/lib.rs`
      Gate: review
      Acceptance: Implement model-agnostic `HostStepRunner`, `HostStepMode::{Beside, Inline}`, `HostStepTicket`, `HostStepError` / `GpuError`, and narrow audited `Send + Sync` handles (`SharedEventHandle`, `HostBufferView`, `HostBufferMutView`) plus `Encoder::host_step_beside` / `Encoder::host_step_inline` over `MTLSharedEvent` (`wait_until_signaled_value_timeout_ms`, `set_signaled_value`, `Encoder::signal_event`, `Encoder::wait_event`). Single persistent worker thread blocks in kernel sleep when idle, joins cleanly on `Drop`, drains unconditionally inside `HostStepTicket::drop` on both `Ok` and early `?` `Err` returns after `signal_event`, wraps host closures in `catch_unwind` + RAII completion-signal guard (recording an error latch and advancing the monotonic event counter on error/panic/timeout), forbids awaiting `HostStepTicket` synchronously before CB1 commits, and spawns zero thread when disabled.
      Verify: `cargo test -p metal --features device-tests --lib host_step` (covering GPU->Host->Beside->GPU numerical parity, early `?` teardown race test, panic/error/timeout latch non-hang test, and clean `Drop`).

- [x] **T2 · Generic GPU SplitMix64 n-gram hashing, raw `Q4G64` row-cache gather, and naming-guard coverage**
      Blocked by: T1 *(clean `nn.rs` re-export handoff; zero merge conflict)*
      Owns: `crates/metal/kernels/nn_gated_hc.metal`, `crates/metal/src/nn/gated_hc.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `crates/metal/tests/test_gated_hc_kernels.rs`, `tools/verify/src/kernels/gated_hc_suites.rs` (plus wiring in `tools/verify/src/kernels.rs`)
      Acceptance: Add mechanism-named `ngram_hash_splitmix64_u32` (linear + parent-indexed tree + per-lane `prior_tokens` + EOS reset) and `row_cache_gather_q4g64_f32` (2-buffer SoA `64B` packed + `8B` interleaved `(scale_u16, bias_u16)` supporting `BF16` and `F16` scales, outputting exact `FP32`, with `slot_id < allocated_slots` / `u32::MAX` sentinel bounds check writing `0.0f` safely). Add `GATED_HC_KERNELS` and `BLOCK_SPARSE_TENSOR_KERNELS` to `shipped_kernel_names_forbid_small_m_row_count_tokens` in `metallib.rs`. Register both kernels in `tools/verify` positive and negative-control suites.
      Verify: `make build metallib && cargo test -p metal --lib shipped_kernel_names_forbid_small_m_row_count_tokens && cargo test -p metal --features device-tests --test test_gated_hc_kernels && make verify && make verify negative-control`.

- [x] **T3 · GPU-readable 2-buffer SoA raw `Q4G64` `PleRowCache` with `ensure_headroom` and epoch-pinned CLOCK**
      Blocked by: T2
      Owns: `crates/models/qwen4/src/weights.rs`, `crates/models/qwen4/src/ple.rs`, `crates/models/qwen4/src/lib.rs`
      Acceptance: Add `PleMmapTable::is_uniform_q4g64()` and `read_row_raw_q4g64()` (falling back cleanly to existing `read_row_f32` for float / non-`Q4G64` tables). Re-architect `PleRowCache` to store `2,097,152` raw `Q4G64` rows in 2-buffer SoA `StorageModeShared` Metal buffers (`144.0 MiB` GPU slab ceiling, `<= 198 MiB` slab + slot arrays, `0 B` upfront) grown geometrically via main-thread `ensure_headroom(&mut self, device, max_new_rows)` strictly before CB1 binds buffers. Implement epoch-based active-round slot pinning (pinning all hit + miss slots before CLOCK eviction), deadlock-free handling of `max_rows == 0` and `max_rows < unique_lookups` (via dedicated non-cached GPU overflow region or host-staged fallback), and flat pre-allocated raw-byte staging slices in `PlePreadJob` (removing per-miss `Mutex<Vec<f32>>` allocations). Preserve `#![forbid(unsafe_code)]` in `ple.rs`.
      Verify: `cargo test -p qwen4 --features device-tests --lib ple` (covering `BF16` & `F16` scales, `Float` fallback, `max_rows == 0`, `max_rows = 4` with `16` lookups, pinned-slot eviction pressure, and GPU gather vs CPU `FP32` parity).

- [x] **T4 · Extend existing `draft_select_tree_gpu` for linear-chain mode & in-kernel lookup corroboration**
      Blocked by: T1 *(parallel with T2/T3; disjoint `Owns:`)*
      Owns: `crates/metal/kernels/nn_draft_select_tree.metal`, `crates/metal/src/nn/draft_select_tree.rs`
      Gate: review
      Acceptance: Reuse existing `Drafter::prepare_batch_tree_scores` / `encode_batch_tree_scores` (`crates/models/dflash2/src/model.rs`) and extend `draft_select_tree_gpu` with an additive `linear_chain` flag bit in `DraftSelectTreeLaneDesc::flags` plus in-kernel step-0 suffix-lookup corroboration (`match_tokens >= 4` filling `1..W_i` with lossless point-mass `q = delta(ltok)` proposals when corroborated, or falling back in-kernel to DFlash2's sampled/greedy chain across the pre-budgeted `W_i` rows when uncorroborated), emitting `verify_tokens_u32` and the exact existing 4608-byte `SpecTreeRejectMeta` ABI consumed by `Sampler::encode_spec_tree_reject_rows_from_gpu_meta`. Zero changes to existing non-causal `qwen3_5` / `inkling2` behavior.
      Verify: `make build metallib && cargo test -p metal --features device-tests --lib draft_select_tree && cargo test -p dflash2 --lib`.

- [x] **T5 · Qwen4 `1-Sync` speculative pipeline & `--no-async-schedule` plumbing**
      Blocked by: T1, T3, T4
      Owns: `crates/models/qwen4/src/model.rs`, `crates/models/qwen4/tests/parity.rs`, `crates/engine/src/qwen4_resident.rs`
      Gate: review
      Acceptance: Thread `EngineOpenOptions::disable_async_schedule` into `Qwen4Resident`. Pre-size `qwen_capture >= 128` rows and route `pending_commit.rows > block_size` through `DrafterBatchScratch` (or single-round `2-sync` fallback). Run `LookupIndex::query_lookup_index` and `PleRowCache::ensure_headroom()` on the main thread before CB0, then fuse `Drafter::encode_batch_tree_scores -> draft_select_tree_gpu(linear_chain) -> ngram_hash_splitmix64_u32 -> signal_event -> HostStep(Beside Layer 0, or Inline if ple_layer_ids includes Layer 0; multi-PLE aware) -> wait_event -> row_cache_gather_q4g64_f32 -> Layers 1..39 -> lm_head -> encode_spec_tree_reject_rows_from_gpu_meta -> single commit_and_wait`. Add `finish_speculative_lane_with_tokens` advancing `ple_state.token_context` unconditionally on both partial and full acceptance (`accepted_rows == inflight`). Gate `1-sync` cleanly on `!disable_async_schedule`, default penalties, `is_greedy() || can_use_gpu_meta_tree_reject()` (`1 <= top_k <= 32`), `rope_delta == 0`, synced `spec_lane`, and `!split.is_split()` (allowing `1-sync` under `GENIE_TRACE_ATTRIBUTION=forward` / `Split::Off`). Prove `1sync > 0, 2sync == 0` in steady state, `100.0%` greedy parity (matched `total_rows <= 16` or `bf16`), and exact lossless `T > 0` rejection.
      Verify: `cargo test -p qwen4 --features device-tests --test parity && cargo test -p engine --lib qwen4_resident`.

- [ ] **T6a · `c = 2` pure-GPU Verify & Draft Metal 4 kernel closure**
      Blocked by: T0, T2, T4 *(can run in parallel with T3 / T5 once T0, T2, T4 settle)*
      Owns: `crates/metal/kernels/dflash.metal`, `crates/metal/src/dflash.rs`, `crates/models/dflash2/src/model.rs`, `crates/metal/kernels/nn_moe_split_tensor.metal`, `crates/metal/kernels/nn_linear_tensor.metal`, `crates/metal/kernels/nn_block_sparse_tensor.metal`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `crates/models/qwen4/src/qsa.rs`, `tools/verify/src/kernels/**`
      Gate: review
      Acceptance: Implement the shape- and tier-gated Metal 4 optimizations validated by `T0` without mutating canonical cutoffs for other models — prioritizing: (1) `BM = 16` (`m16`) BF16 MMA/TensorOps tile in `DFlash2` for `rows = 9..=16` (eliminating `DFLASH_MATMUL_ROW_TILE = 8` duplicate DRAM reads at `c = 2`, cutting Draft GPU `~2.48 -> <= 1.6 ms`) + multi-lane `DFlash2` commit/attention batching; (2) 256-expert MoE `cnt[e] <= 2` fast path vs `SK4_M16` padding/reduction at `total_rows = 10..=16` (plus `moe_route_topk_plan_tensor_4b_small_f32` `<= 32` if `T0` warrants); and (3) multi-lane batched QSA indexer/GQA dispatch across 10 layers. Register every new kernel in `metallib.rs` naming guard, `attribution.rs`, and `tools/verify` positive + negative-control suites.
      Verify: `make build metallib && cargo test -p metal --lib shipped_kernel_names_forbid_small_m_row_count_tokens && make verify && make verify negative-control` plus `40K c = 2` `GENIE_TRACE_ATTRIBUTION=forward` probe verifying measured Draft + Verify GPU ms drop.

- [ ] **T6b · 256-expert stochastic `VerifyBudget` & `1-sync` pre-draft width planner**
      Blocked by: T5, T6a
      Owns: `crates/spec/src/**`, `crates/engine/src/qwen4_resident.rs`, `crates/models/qwen4/src/model.rs` (only if multi-lane QSA hook needed)
      Gate: review
      Acceptance: Add a measured `256`-expert top-`8` `VerifyCostRegime` in `crates/spec` (replacing the hardcoded `looped_moe_128_top8_tensor` in `qwen4_resident.rs`), wire `verify_budget_pair` and `calibration_tracker.observe_cycle` for **both** greedy and stochastic `T > 0` lanes, and drive fixed pre-draft `W_i` (`W = 4..8` on normal rounds, `W <= 16` when lookup-hinted and net gain beats the `> 16` cliff) so `40K c = 2` steady-state round wall latency drops from `22.1 ms` to `<= 15.5 ms` (target `<= 14.8 ms`) with flat GPU utilization and zero regression to Standard Text (`Decode 8x >= 684 tok/s`, `Decode 1x >= 190 tok/s`, `Cached 2K TTFT <= 37 ms`).
      Verify: `cargo test -p spec && cargo test -p engine --lib qwen4_resident && cargo build --release -p genie` plus `40K c = 2` latency probe (`mean_ms <= 15.5 ms`, `1sync > 0, 2sync == 0`).

- [ ] **T7 · Real-checkpoint accuracy, valid `900s` AgentX, living KB back-propagation, and repo gates**
      Blocked by: T6b
      Owns: `.agents/skills/genie-metal-kernels-overview/**`, `.agents/skills/genie-model-bringup/**`
      Acceptance: Pass all real-checkpoint Qwen4 accuracy gates (`P3` `$11`, `P4` `merge_intervals`, `P6` `ID=ALPHA-2947-ZETA` on `bf16` and `int8/auto`, Vision `Red`, `c = 4` isolation `0` bleed, `64K` needle `7391-4826`, and `100.0%` greedy parity between `1-sync` and `--no-async-schedule`), pass uncontended valid `900s` AgentX on M5 Max beating Splash on both profiles (`--profile genie > 210.70 tok/s`, `--profile splash > 232.02 tok/s`, `0` errors, `submission_valid=true`), confirm Standard Text (`16K / c = 1..8 / T = 0`, `--prefix-cache auto`) has zero regression (`Decode 8x >= 684 tok/s`, `Decode 1x >= 190 tok/s`), confirm zero diffs in `crates/models/{qwen3_5,inkling2,minicpm5,hy4_flash}/` and sibling residents, back-propagate all `[MEASURED]`/`[REFUTED]` findings into repository skills, and pass every repository gate.
      Verify: `make lint && make test && make verify && make verify negative-control && python3 hack/lib/verify-specs.py && make lint commits v0.2.1`.

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Confirm `make verify`, `make verify negative-control`, `cargo test -p qwen4 --features device-tests --test parity`, and `cargo test -p engine --lib qwen4_resident` pass cleanly on `main` before starting T1–T6b.
- Add deterministic test fixtures for raw `Q4G64` `PleMmapTable` segments (synthetic safetensors shards with both `BF16` and `F16` scales/biases) alongside existing `F32` PLE fixtures in `crates/models/qwen4/src/ple.rs`.
- Extend `shipped_kernel_names_forbid_small_m_row_count_tokens` in `crates/metal/src/metallib.rs` to cover `GATED_HC_KERNELS` and `BLOCK_SPARSE_TENSOR_KERNELS`.

#### Unit tests
- `crates/metal`: `2026-12-07` - cover `HostStepRunner` lifecycle, `HostStepMode::{Beside, Inline}`, `SharedEventHandle` / `HostBufferView` / `HostBufferMutView` bounds, early `?` teardown race after `signal_event`, panic/error/timeout RAII signal latch + monotonic counter advancement, zero-thread disabled mode, `ngram_hash_splitmix64_u32` (linear + tree + EOS reset + multi-lane), `row_cache_gather_q4g64_f32` (`BF16` & `F16` scales `<= 1e-5` abs / exact ULP + `u32::MAX`/OOB `allocated_slots` safe zero-fill), `draft_select_tree_gpu` linear-chain mode + in-kernel lookup corroboration emitting valid 4608-byte `SpecTreeRejectMeta`, and `shipped_kernel_names_forbid_small_m_row_count_tokens`.
- `crates/models/dflash2`: `2026-12-07` - cover `encode_batch_tree_scores` paired with linear-chain `draft_select_tree_gpu`, `BM = 16` BF16 projection parity at `rows = 9..=16`, multi-lane commit/attention parity, and non-regression of `qwen3_5` / `inkling2` non-causal paths.
- `crates/models/qwen4`: `2026-12-07` - cover `PleMmapTable::is_uniform_q4g64` and `read_row_raw_q4g64`, 2-buffer SoA `PleRowCache` `ensure_headroom()` geometric growth, `max_rows == 0` and `max_rows = 4` with `16` lookups (no CLOCK deadlock), active-round epoch-pinned slot preservation under pressure, `BF16` & `F16` scale parity + `Float` fallback, GPU gather vs CPU `FP32` reference parity, and `finish_speculative_lane_with_tokens` across both partial and full acceptance (`accepted_rows == inflight`).
- `crates/spec`: `2026-12-07` - cover 256-expert top-8 `VerifyCostRegime` cost monotonicity and width allocation at `c = 1, 2, 4, 8`.
- `crates/engine`: `2026-12-07` - cover `disable_async_schedule` propagation to `Qwen4Resident`, `1-sync` sync-counter telemetry (`1sync > 0, 2sync == 0`), `GENIE_TRACE_ATTRIBUTION=forward` (`Split::Off`) keeping `1-sync` active, automatic `2-sync` fallback on `--no-async-schedule`, non-default penalties, `top_k == 0`, `top_k == 50` (`> 32`), `rope_delta != 0`, and `Split::Family`/`Split::Kernel`, `1-sync` immediately after accepting `> 8` tokens from a `W = 16` lookup round (`pending_commit.rows > block_size`), and stochastic `calibration_tracker.observe_cycle` + `verify_budget_pair` width planning.

#### Integration tests
- `tools/verify` (`make verify` and `make verify negative-control`): register `ngram_hash_splitmix64_u32`, `row_cache_gather_q4g64_f32`, linear-chain `draft_select_tree_gpu`, and all new `T6a` `c = 2` Metal 4 kernel variants with both positive parity and negative-control rejection checks.
- `crates/models/qwen4/tests/parity.rs`: multi-lane (`c = 1, 2, 4`) `1-sync` vs `2-sync` speculative decode parity under greedy (`T = 0`, matched `total_rows <= 16` or `bf16`) and stochastic (`T = 0.6`, seeded) modes, including consecutive rounds across full acceptance (`accepted_rows == inflight`), partial rejection, active PLE cache hits, cold NVMe misses, Layer-0 PLE (`HostStepMode::Inline`), and multi-PLE layer configs.

#### e2e tests
- Real-checkpoint `mlx-community/Qwen4-35B-A3B-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2` HTTP serving checks: `P3` GSM8K (`$11`), `P4` executable `merge_intervals`, `P6` `ID=ALPHA-2947-ZETA` (`--profile genie` and `--profile splash`), Vision `1024x1024` (`Red`), `c = 4` isolation (`0` bleed), `64K` needle (`7391-4826`), and `100.0%` greedy parity between default `1-sync` and `--no-async-schedule` (`2-sync`).
- Full uncontended Apple M5 Max `900s` AgentX (`c = 2`, `128K`, `T = 0.6`, SSD `8 GiB`, `submission_valid = true`, `0` errors) on `--profile genie` (`> 210.70 tok/s`) and `--profile splash` (`> 232.02 tok/s`), plus Standard Text (`16K / c = 1, 2, 4, 8 / T = 0`, `--prefix-cache auto`).

## Alternatives

- **Stay on `2-sync` and only micro-tune kernels:** Leaves the `1.0–1.5 ms` `Draft <-> Verify` CPU/PLE gap, CPU `BF16` dequantization/copy overhead, `512 MiB` `PleRowCache` footprint, and visible GPU History sawtooth permanently unaddressed, and offers no reusable primitive for `hy4_flash` Engram or streamed MoE.
- **Load the full `10.7 GiB` Qwen4 PLE table into UMA GPU memory:** Eliminates `HostStep` for Qwen4 but adds `+10.7 GiB` permanent RSS (breaking the `<= 28–30 GiB` AgentX RSS budget on `64 GiB` Macs and failing entirely on `32–48 GiB` machines) and does not generalize to larger Engram/NVMe tables.
- **Write a brand-new `dflash_sample_chain_gpu` kernel in `dflash.metal` instead of extending `draft_select_tree_gpu`:** Duplicates ~500 lines of Philox/softmax/softcap/suffix-corroboration/`SpecTreeRejectMeta` logic already verified in `crates/metal/kernels/nn_draft_select_tree.metal` and risks ABI drift with `Sampler::encode_spec_tree_reject_rows_from_gpu_meta`.
- **Model-specific `MTLSharedEvent` thread hardcoded inside `crates/models/qwen4`:** Violates the two-tier architecture rule in [AGENTS.md](../AGENTS.md) and forces duplicated event-wait, `Send + Sync` handle, and panic-safety machinery when `hy4_flash` Engram and `MoeSlotPool` adopt mid-graph host staging.

## Open Questions

- None blocking implementation: all `1-sync` dataflow, `SpecTreeRejectMeta` reuse, raw `Q4G64` 2-buffer SoA layout, pre-draft suffix-lookup corroboration, and `c = 2` kernel targets have been resolved against the codebase. Exact prioritization among the `T6a` `c = 2` kernel candidates (MoE `cnt[e] <= 2` vs QSA multi-lane vs `DFlash2` `m16`) will be locked directly from `T0`'s M5 Max `forward` + `kernel` measurements.
