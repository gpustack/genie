# Spec: UMA-Aware MoE Expert Streaming and Residency Pool

Status: Shipped
Type: Feature

## Summary

Genie already uses zero-copy file-backed `mmap` weight loading (`Device::buffer_zero_copy_readonly`) for sparse MoE checkpoints ([crates/models/inkling2/src/model.rs](../crates/models/inkling2/src/model.rs), [crates/metal/src/nn.rs](../crates/metal/src/nn.rs)). However, when a sparse Mixture-of-Experts (MoE) model's routed expert footprint exceeds Apple Silicon's usable Unified Memory Architecture (UMA) working set (`recommendedMaxWorkingSetSize`, ~75% of RAM), Genie still attempts to bind every routed expert as permanently resident, triggering macOS swap/compressor storms or `GpuError::AllocationFailed`.

This specification defines a model-agnostic, UMA-aware **MoE Expert Residency Pool (`MoeSlotPool`)** and **asynchronous NVMe streaming transport (`MetalIoTransport` via `MTLIOCommandQueue` + `PreadTransport` fallback)**. It enables oversized sparse MoE models — including looped MoE checkpoints under constrained 16–32 GiB UMA and 100B–400B sparse MoE models such as `Hy4-flash` (~78 GiB routed experts across 41 × 512 experts, plus NVMe-streamed row tables) on 64 GiB Macs — to run cleanly with **100.0% greedy parity** and **0% regression** on models that already fit in UMA.

## Motivation

Sparse MoE architectures decouple total parameter count from per-token compute: only `top_k` (4–16) of `E` (64–512) routed experts activate per token, yet the full routed-expert tensor body dominates memory:

- On a 64 GiB Apple Silicon Mac (`recommendedMaxWorkingSetSize ≈ 48 GiB`), a ~78 GiB Q4G64 routed-expert body (e.g., 41 layers × 512 experts × ~3.80 MiB/expert) cannot stay fully resident alongside non-expert trunk weights, KV pages, and scratch workspaces.
- On 16–32 GiB Macs, even a ~15 GiB MoE model leaves insufficient UMA headroom when paired with long contexts, continuous batching, radix prefix caching, and speculative drafters.
- Relying on OS `mmap` page faults alone is inadequate: synchronous 16 KiB page faults lack MoE expert-boundary awareness, cannot overlap GPU execution of resident hits with NVMe reads of cold misses, and trigger macOS `vm_page_filecache_min` compressor thrashing.

Three specific runtime gaps remain:

1. **No bounded expert memory tier.** [resolve_auto_context](../crates/genie/src/main.rs) warns when total model bytes exceed UMA headroom, but routed experts have no fixed-capacity GPU residency pool.
2. **Unused layer residency priority metadata.** [LoopSchedule::expert_residency_order](../crates/models/blocks/src/looped.rs) already ranks physical layers by visit frequency (core looped layers above prelude/coda layers), yet no runtime allocator consumes it.
3. **No asynchronous NVMe-to-Metal DMA transport.** `mtl-rs 0.2.2` ([crates/metal/Cargo.toml](../crates/metal/Cargo.toml)) already exposes `MTLIOCommandQueue`, `MTLIOCommandQueueDescriptor`, and `MTLIOFileHandle`, but Genie has no safe wrapper or hit/miss streaming scheduler built on top of it.

### Goals

- **Zero regression on UMA-resident models.** When all model weights, KV pool, workspace, and drafter fit within the usable UMA budget, Genie selects `ExpertResidencyMode::FullResident` and executes the existing zero-indirection fast path with zero extra command buffers, zero slot pool allocations, and `<= 1%` (noise-floor) delta.
- **Run oversized sparse MoE models without OOM or swap collapse.** Keep non-expert trunk weights (embeddings, attention, norms, routers, shared experts) permanently resident, cap routed expert memory to a bounded `MoeSlotPool`, and stream missing experts asynchronously from NVMe.
- **100.0% greedy numerical parity.** Streamed inference matches `FullResident` greedy tokens 100.0% across all supported affine/dense MoE weight formats (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, `F32`) with zero lossy dynamic re-quantization.
- **Overlap NVMe I/O with GPU compute.** Execute resident-hit experts (Wave 0) on GPU while missing experts stream into available pool slots via `MTLIOCommandQueue`, verifying I/O completion cleanly before committing dependent miss waves (with a `F_NOCACHE` POSIX `pread` fallback).
- **Direct standard-safetensors ingestion.** Stream directly from standard Hugging Face / MLX `U32` safetensors shards — including split `gate_proj`/`up_proj`, unaligned offsets (`file_offset % 16 != 0`), and cross-shard layers — without proprietary formats or duplicate on-disk expert copies.
- **Model-agnostic reusable foundation.** Keep `MetalIoTransport` (supporting both per-expert spans and arbitrary row-level NVMe lookup reads for future Engram-style tables), `MoeSlotPool`, wave-scatter/interleave kernels, and eviction policies strictly model-agnostic inside `crates/metal` and `crates/models/blocks` with no 256-expert hard cap.
- **Zero-config opt-out UX.** Activate automatically only when UMA headroom requires it, emit exact residency telemetry in the `StartupEntryLog` block ([startup_log.rs](../crates/engine/src/startup_log.rs)), and provide `--no-expert-streaming` to opt out.

### Non-Goals

- Replacing zero-copy `mmap` loading for full-resident weights (preserved unchanged on `FullResident`).
- Streaming dense (non-MoE) transformer layers, attention weights, embeddings, or norms from NVMe.
- Implementing new model architectures (such as `hy_v4_flash` / Engram / `DFly2` speculative decoding) or lifting the `MAX_MOE_EXPERTS = 256` cap in `moe_route_topk_f32` inside this spec; those belong in the follow-up model-bringup spec that consumes `MoeSlotPool` and `MetalIoTransport` directly.
- Lossy on-the-fly expert compression, expert dropping/tail-skipping, or CPU cold-expert execution (which contends with GPU UMA bandwidth on Apple Silicon).
- Changing on-disk safetensors formats or requiring offline checkpoint re-conversion.

## Proposal

Build the streaming MoE runtime in four layered, model-agnostic building blocks and wire it into `inkling2` first as the end-to-end verification vehicle (prior to plugging in larger MoE architectures):

1. **Automatic UMA Residency Planner (`crates/genie`, `crates/models/blocks`)** — Computes usable UMA headroom once at startup, chooses `FullResident` vs `Streamed`, allocates per-layer slot budgets (weighted by `LoopSchedule::expert_residency_order()` when looped, uniform otherwise), accounts for shared split-interleave staging bytes, and fails fast if non-expert weights plus minimum active `top_k` staging slots cannot fit.
2. **Asynchronous NVMe-to-Metal Transport (`crates/metal/src/io.rs`)** — Safe typed wrapper over `MTLIOCommandQueue` / `MTLIOFileHandle` + `MTLSharedEvent` (`MetalIoTransport`) with a `PreadTransport` fallback (`F_NOCACHE` + `F_RDAHEAD=0` `pread` into `MTLStorageModeShared` pointers) supporting arbitrary unaligned safetensors offsets, cross-shard layers, contiguous expert spans, and generic row-range reads.
3. **Bounded GPU `MoeSlotPool` & Scan-Resistant Cache (`crates/metal/src/nn/moe_pool.rs`, `crates/models/blocks/src/moe_cache.rs`)** — Manages fixed per-layer GPU slot buffers (`[slot_count, ...]`) plus one shared cross-layer split-interleave staging buffer (`~22.8 MiB` for `K_stage = top_k`), S3-FIFO / frequency-weighted Clock eviction protecting hot decode experts from prefill scans, and `MTLSharedEvent`-gated epoch pinning so in-flight GPU work (including looped-core multi-pass re-entry) never races with NVMe writes.
4. **Wave-Split Remapping & Additive Scatter/Interleave Kernels (`crates/metal/kernels/nn_moe_grouped.metal`, `crates/models/inkling2`, `crates/engine`)** — Reuses all tuned `FullResident` `Q4/Q5/Q6/Q8/BF16/F32` MoE GEMV, HMMA GEMM, Metal 4 TensorOps GEMM, and W4A8 GEMM kernels unchanged on `[slot_count, ...]` buffers by remapping logical `topk_ids` into double-buffered `wave_slot_ids` (`SLOT_ABSENT = 0xFFFF_FFFFu` for out-of-wave assignments), bounding partial-wave gather/quantize/F32 dispatches by `wave_assign`, scattering each wave's active `(tok, k)` rows into a canonical `wave_expert_y` via additive `moe_scatter_wave_y_{f32,bf16}`, and running `moe_combine_topk` / `MoeCombineEpilogue::FusedShortConv` (and `sconv_stage`) **once** after the final wave with identity `assign_to_grouped` (`a -> a`).

### User Stories

#### Story 1
As a Mac user with 64 GiB UMA running an oversized sparse MoE checkpoint (~80+ GiB routed experts), I want Genie to automatically keep hot experts in a bounded GPU pool and stream cold experts asynchronously from NVMe, so that the model loads and serves cleanly without OOM or macOS swap storms.

#### Story 2
As a Mac user with 16–32 GiB UMA running `Inkling-2-Mini`, I want Genie to bound routed expert UMA consumption when memory is tight so that KV cache, radix prefix reuse, and DFlash2 speculative decoding can coexist safely without unwiring stalls.

#### Story 3
As a Mac user whose MoE model already fits comfortably in UMA (e.g., 64 GiB M5 Max running 15 GiB `Inkling-2-Mini`), I want Genie to stay on the `FullResident` fast path with zero extra indirection and zero throughput loss.

#### Story 4
As a Genie engine maintainer bringing up future 200B+ MoE models (including models with fused `switch_mlp.gate_up_proj` layouts and NVMe-streamed lookup tables), I want `MetalIoTransport`, `MoeSlotPool`, and wave-scatter/interleave kernels to live in model-agnostic `crates/metal` and `crates/models/blocks`, so new architectures reuse them with zero duplicated Metal code.

### Core Features & Acceptance Criteria

#### 1. Automatic UMA Residency Planner & Startup Telemetry
- Computes `usable_uma_bytes = min(recommendedMaxWorkingSetSize, 0.75 * total_uma_bytes)` minus fixed reservations (non-expert trunk weights, embeddings, routers, shared experts, shared split-interleave staging buffer if needed, admitted speculator, minimum KV pool, workspace, and OS reserve).
- Caps anonymous streamed pool allocations conservatively (default `<= 60%` of host RAM combined across pool + persistent buffers) without triggering macOS compressor thrashing.
- Aligns `resolve_auto_context`, `format_uma_weight_warning`, and `Inkling2Model::resident_weight_bytes()` with streamed residency so oversized models are not wrongly clamped to 1024 context or refused by `spec::MemoryGate`.
- **Acceptance criteria:**
  - `total_expert_bytes <= expert_budget_bytes` selects `ExpertResidencyMode::FullResident`; neither `MoeSlotPool`, staging buffer, nor `MTLIOCommandQueue` is allocated.
  - `total_expert_bytes > expert_budget_bytes` with `expert_budget_bytes >= min_staging_bytes` selects `ExpertResidencyMode::Streamed` and distributes slots per physical layer (visit-weighted via `LoopSchedule::expert_residency_order()` for looped MoE; uniform for non-looped MoE; no 256-expert upper bound in planner/cache).
  - If fixed reservations + minimum `top_k` staging slots exceed `usable_uma_bytes`, startup fails fast before allocating expert buffers with a structured error reporting required vs. available bytes.
  - Supports `--no-expert-streaming` CLI opt-out (`GENIE_NO_EXPERT_STREAMING=1`) to force `FullResident`, plus `GENIE_EXPERT_CACHE_BYTES` synthetic cap override for deterministic parity and stress testing on large-RAM hosts.
  - Emits exact residency status in `StartupEntryLog` ([startup_log.rs](../crates/engine/src/startup_log.rs)): `experts: resident` or `experts: streamed (<resident_gib>/<total_gib> GiB, <pct>% slots)`.

#### 2. Per-Expert On-Disk Byte-Span Index (Fused, Split, Unaligned, Cross-Shard)
- Indexes every routed expert `(layer, expert_id)` from safetensors headers into exact per-tensor `(shard_index, file_offset, byte_len)` spans for packed weights, scales, and biases (storing `shard_index` per tensor because real checkpoints such as `Inkling-2-Mini` `mlx-q4-dynamic` split single layers across two shards and place tensors at unaligned `mod 16 != 0` offsets).
- Supports both:
  1. **Contiguous fused gate+up layouts** (`w13` / `switch_mlp.gate_up_proj` + `down_proj`, direct DMA into `pool.w13[slot]` and `pool.w2[slot]`); and
  2. **Split `gate_proj` / `up_proj` layouts** (`down_proj` DMAs directly into `pool.w2[slot]`; `gate_proj` + `up_proj` DMA into one shared `K_stage`-expert GPU staging buffer and interleave into `pool.w13[slot]` via `moe_interleave_w13_slots`, never allocating full-layer host `interleave_3d_bytes` buffers).
- **Acceptance criteria:**
  - Opening a streamed MoE checkpoint reads only safetensors JSON headers and non-expert weights; cold routed expert bytes are never eagerly copied into RAM during `open()`.
  - Index validation rejects truncated shards, misaligned `U32`/scale element counts, or out-of-range offsets with a structured load error before inference starts.

#### 3. Safe Asynchronous NVMe Transport (`MetalIoTransport` + `PreadTransport`)
- Exposes a model-agnostic `ExpertIoTransport` trait in `crates/metal/src/io.rs` supporting batched `(shard_index, file_offset, byte_len, dst_buffer, dst_offset)` transfers with arbitrary unaligned `file_offset` values.
- Fixes `Encoder::signal_event` in `crates/metal/src/nn.rs` so split command buffers are appended to `self.closed` for status checking and attribution accounting.
- **Acceptance criteria:**
  - `MetalIoTransport` uses `MTLIOCommandQueue` (`MTLIOCommandQueueType::Concurrent`) and `MTLIOFileHandle` to DMA expert slices directly from NVMe shards into GPU slot or staging buffers without CPU bounce copies, supporting `wait_for_event_value` before overwriting evicted slots.
  - `PreadTransport` uses `F_NOCACHE` + `F_RDAHEAD=0` POSIX `pread` into `MTLStorageModeShared` slot pointers (reusing `Buffer::contents_ptr` / `write_range`) for fallback, single-expert split-interleave fallback, and fault-injection testing.
  - Fault-injection tests verify that truncated reads or I/O errors fail cleanly with a structured `IoError` and never deadlock on `MTLSharedEvent` or expose stale slot bytes (host verifies `io_cb.wait_until_completed()` and `MTLIOStatus::Complete` before committing dependent GPU miss waves).
  - The transport API also supports small scattered row-range reads (reusable without redesign by future NVMe-streamed lookup tables such as Engram).

#### 4. Model-Agnostic GPU `MoeSlotPool`, Wave-Scatter, and Split-Interleave Kernels
- Allocates bounded per-layer GPU slot buffers (`[slot_count, ...]` for `w13` and `w2` matching existing `MoeExpertWeights` layouts) plus double-buffered `wave_topk_ids` (`[2]` buffers so Wave 0 GPU execution never races with Wave 1 CPU prep), canonical `wave_expert_y`, and one shared cross-layer split-interleave staging buffer (`K_stage` experts).
- Adds strictly **additive** kernels in [nn_moe_grouped.metal](../crates/metal/kernels/nn_moe_grouped.metal):
  1. `moe_scatter_wave_y_{f32,bf16}`: predicates every assignment `a` on `wave_slot_ids[a] != SLOT_ABSENT`, copying `ws.moe.expert_y[assign_to_grouped[a]]` into canonical `wave_expert_y[a]`.
  2. `moe_interleave_w13_slots`: interleaves staged per-expert `gate` (even rows) and `up` (odd rows) weights, scales, and biases directly into `pool.w13[dst_slot]` on GPU.
- Bounds partial-wave dispatches of `moe_gather_x_half_*`, `encode_bf16_to_i8_g64`, and `moe_grouped_f32_*` by `wave_assign` (active assignment count of that wave) so stale `grouped_tokens[wave_assign..total_assign]` entries are never indexed.
- **Acceptance criteria:**
  - `FullResident` kernels and dispatch paths are untouched (`0%` overhead).
  - On 100%-hit steps (`miss_count == 0`), executes one zero-scatter pass directly on `[slot_count, ...]` buffers with the normal `MoeCombineEpilogue`.
  - On hit+miss steps, submits `MetalIoTransport` miss loads asynchronously while Wave 0 (resident hits) executes on GPU, verifies `io_cb` status `Complete` on host before committing Wave 1 (misses), scatters each wave into `wave_expert_y` matching the exact `expert_y_bf16` flag of the active GEMV/GEMM regime, and runs `moe_combine_topk` / `MoeCombineEpilogue::FusedShortConv` (and `sconv_stage` checkpoint reads) **once** after the final wave using identity `assign_to_grouped`.
  - Forces `mlp_only_needs_f16 = false` in `Streamed` mode whenever any wave may read FP32 `ws.mlp_normed`.
  - On mid-forward errors, drains the GPU and releases all layer slot pins (`release_all_pins_after_drain`) so subsequent requests never wedge; unaccepted speculative draft steps leak zero pinned slots.

#### 5. Scan-Resistant Eviction, Visit-Weighted Budgeting, and Prefill Wave Splitting
- Pure-Rust cache controller in `crates/models/blocks/src/moe_cache.rs` (`#![forbid(unsafe_code)]`) implements scan-resistant eviction (S3-FIFO / frequency-weighted Clock) and tracks per-slot pin epochs tied to monotonic GPU completion fences.
- **Acceptance criteria:**
  - Core looped layers receive strictly higher slot ratios than single-visit prelude/coda layers under constrained budgets (verified by deterministic unit tests against `LoopSchedule::expert_residency_order()`).
  - Pinned slots referenced by an in-flight wave or earlier pass of a looped physical layer (`layers 6..18` re-entered 3 times per forward) are fenced before eviction/overwrite (verified by a stress test with `slot_count == top_k`).
  - Prefill chunks (`M >= 64`) amortize cold fetches so each unique missing expert is read from NVMe **at most once per layer-chunk**.
  - When `unique_experts > layer_slots` during wide prefill or high-concurrency batches, `plan_step_waves` decomposes active experts into bounded sub-waves (`<= layer_slots`), executing resident hits first (Wave 0) and fencing each subsequent wave before recycling slots.

#### 6. End-to-End Parity, Memory-Bound, and Zero-Regression Gates
- **Acceptance criteria:**
  - **100.0% greedy token parity** between `FullResident` and `Streamed` on `Inkling-2-Mini` across synthetic tight caps (`50%`, `25%`, and extreme `slots == top_k` thrash) covering `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, and `F32` expert tensors, `ActivationFormat::Bf16` + `Int8`, multi-turn `ShortConv` checkpoint restore, and `+dflash2` speculative tree verify.
  - **0% regression** (within `+/-1%` run-to-run noise) on `FullResident` `Inkling-2-Mini` M5 Max decode, prefill, multi-turn, and `+dflash2` benchmarks.
  - **Strictly bounded footprint:** Under `GENIE_EXPERT_CACHE_BYTES=<cap>`, total Metal expert pool + staging allocation stays strictly `<= cap` across multi-turn decode and long prefill.
  - **Living Metal KB updated:** Measured `MTLIOCommandQueue` vs `pread` NVMe bandwidth (including unaligned `mod 16 == 9` offsets), overlap efficiency, and wave-split prefill timings are back-propagated into `.agents/skills/genie-metal-kernels-overview/`.

### Notes / Constraints / Caveats

- **No new external crates.** `mtl-rs 0.2.2` ([crates/metal/Cargo.toml](../crates/metal/Cargo.toml)) already exposes `MTLIOCommandQueue`, `MTLIOFileHandle`, and `MTLSharedEvent`; `memmap2` is already in the workspace.
- **Strict crate layering and `unsafe` confinement.** `crates/metal` must NOT depend on `crates/models/blocks`; `crates/models/inkling2` and `crates/models/hy4_flash` compose `blocks::moe_cache` with `metal::io` and `metal::nn::moe_pool`. Workspace crates outside `crates/metal` (and `inkling2/src/mmap.rs` / `hy4_flash/src/mmap.rs`) remain `#![forbid(unsafe_code)]`. `crates/models/blocks` uses the workspace `serde` + `serde_json` dependencies already in `Cargo.lock` solely for `ExpertHotsetProfile` JSON serialization.
- **Automated dynamic `expert-hotset.json` persistence and prewarm.** When a sparse-MoE model runs in `Streamed` mode with a Cold Tier prefix cache enabled (disabled when `FullResident` or `--no-prefix-cache-cold`), `MoeLayerCache` tracks exponentially-decayed online routing scores per expert (`HOTSET_DECAY_INTERVAL_TOKENS = 4096`), and `ExpertHotsetTracker` atomically persists `expert-hotset.json` (temp sibling + `fsync` + `rename`) inside the scoped `cold_root` directory once at least `MIN_EXPERT_HOTSET_TOKENS = 4096` tokens have been routed (throttled by `EXPERT_HOTSET_SAVE_INTERVAL = 600s` during serving, plus a final flush on clean `Engine::shutdown()` / resident `Drop`). On subsequent startups, `ExpertHotsetProfile::load_validated` validates schema version, `weights_digest`, and layer/expert geometry fail-open and prewarms free slots strictly inside the `Probation` zone (`freq = 0`, unpinned, offset-sorted sequential NVMe reads, rollback on layer load error) so hot experts promote on first hit while cold/shifted domains evict immediately.
- **Two-tier blast-radius isolation ([AGENTS.md](../AGENTS.md)).** Keep `crates/metal` strictly model-agnostic (`MoeSlotPool`, `MetalIoTransport`, `moe_scatter_wave_y_*`, `moe_interleave_w13_slots`). Never mutate tuned `FullResident` MoE inner loops.
- **Respect macOS VM pressure.** Add an explicit untracked allocation path (or document persistent tracking cleanly) so the GPU residency keep-alive heartbeat ([keepalive.rs](../crates/metal/src/nn/keepalive.rs)) tracks only persistent slot-pool base buffers and continues backing off under Warn/Critical VM pressure.
- **Relationship to `Hy4-flash` + `DFly2` bringup.** A real 200+ GiB checkpoint such as `Hy4-flash` (`hy_v4_flash`, ~78 GiB fused `switch_mlp` Q4G64 experts + 118 GiB NVMe Engram tables + bundled 5-layer `DFly2` drafter) requires a follow-up model/speculator spec for its transformer/MLA/DSA/Engram/`DFly2` layers and `E = 512` GPU routing; this spec keeps `MoeLayerCache`, `ExpertDiskIndex`, `MoeSlotPool`, and `MetalIoTransport` free of any 256-expert cap so both `inkling2` and `hy_v4_flash` reuse the exact same streaming layer.

### Boundaries

- **Always:**
  - Preserve the zero-overhead `FullResident` path whenever the checkpoint fits within usable UMA.
  - Enforce 100.0% greedy parity between `FullResident` and `Streamed` across all supported precisions and execution paths (`plain`, `+dflash2`, multi-turn `ShortConv` checkpoints).
  - Verify `MTLIOCommandBuffer` `Complete` status before committing dependent GPU waves, and fence every slot eviction on GPU completion so NVMe DMA never races active GPU kernels.
  - Keep `crates/metal` free of model brand names.
- **Ask first:**
  - Before exposing any new public CLI flag beyond `--no-expert-streaming` (keep `GENIE_EXPERT_CACHE_BYTES` env-only unless user-facing tuning is explicitly requested).
  - Before adding an optional pre-interleaved `w13` output mode to `tools/convert` for split `gate`/`up` checkpoints.
  - Before changing `FullResident` default memory heuristics for models that already fit in UMA.
- **Never:**
  - Never degrade UMA-resident `Inkling-2-Mini` decode/prefill throughput.
  - Never silently read stale or partially transferred slot memory on NVMe I/O failure or leave `MTLSharedEvent` waiting on a failed I/O command buffer.
  - Never offload cold MoE experts to CPU compute on Apple Silicon UMA.

### Risks and Mitigations

- **Partial-wave stale `assign_to_grouped` / `grouped_tokens` / `moe_grouped_f32_*` OOB** → Predicate `moe_scatter_wave_y_{f32,bf16}` on `wave_slot_ids[a] != SLOT_ABSENT`, pass `wave_assign` to bound `moe_gather_x_half_*`, `encode_bf16_to_i8_g64`, and `moe_grouped_f32_*`, and run final combine / `FusedShortConv` / `sconv_stage` once on canonical `wave_expert_y` with identity `assign_to_grouped`.
- **Stale `ws.mlp_normed` when `mlp_only_needs_f16 == true`** → Disable `mlp_only_needs_f16` in `Streamed` mode whenever any wave may read FP32 `ws.mlp_normed`.
- **CPU/GPU race on `ws.moe.topk_ids`, dropped errors in `Encoder::signal_event`, or `MTLIO` watchdog deadlock** → Double-buffer `wave_topk_ids`, fix `Encoder::signal_event` to push committed buffers into `self.closed`, verify `io_cb.wait_until_completed()` + `MTLIOStatus::Complete` on host before committing dependent miss waves, and release all pins after drain on mid-forward `Err`.
- **Cross-chip `expert_y` (`FP32` vs `BF16`) mismatch** → Keep all waves of a layer-step in the same GEMV/GEMM regime and match `moe_scatter_wave_y_{f32,bf16}` + `sconv_stage` to that dispatcher's exact `expert_y_bf16` flag.
- **Split `gate_proj`/`up_proj`, unaligned offsets (`mod 16 == 9`), and cross-shard layers** → Store `shard_index` per tensor in `ExpertDiskIndex`, test unaligned `MTLIO` offsets explicitly, share one `K_stage`-expert GPU staging buffer (`~22.8 MiB`) across all layers, and interleave on GPU via `moe_interleave_w13_slots`.
- **Looped-core 3-pass re-entry & wide-prefill `unique_misses > layer_slots`** → Gate slot reuse on `MTLSharedEvent` GPU completion fences across both sub-waves and looped passes (`layers 6..18`), and verify under `slots == top_k` thrash stress.
- **False OOM / context clamping in `resolve_auto_context` and `spec::MemoryGate`** → Report streamed pool + non-expert + staging bytes from `resident_weight_bytes()` and budget context/warnings against resolved streamed residency rather than raw on-disk directory size.

## Design Details

### Commands

```sh
# Format, lint, metallib zero-warning check, and spec validation (local Apple M5 Max)
make lint

# Targeted CPU & Metal unit tests
cargo test -p blocks
cargo test -p metal --lib io::tests
cargo test -p metal --lib moe_pool
cargo test -p inkling2
cargo test -p engine -p genie

# Full workspace build, GPU verification, and negative-control gates
make build
make verify
make verify gate

# Streamed parity & bounded-memory verification on Inkling-2-Mini (M5 Max)
GENIE_EXPERT_CACHE_BYTES=4G target/release/genie generate --model <inkling2-dir> --prompt "Explain Metal simdgroups:" --max-tokens 64

# Zero-regression FullResident benchmark (M5 Max)
python3 tools/bench/run.py --model inkling-2-mini --engines genie --speculative-mode both --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off --genie-kv-format bf16 --genie-activation-format bf16 --no-update --skip-build --align-concurrency --force-drafter
```

### Project Structure

```text
crates/metal/src/
  io.rs                    # Safe MTLIOCommandQueue / MTLIOFileHandle + PreadTransport fallback
  nn.rs                    # `pub mod moe_pool;`, `Encoder::signal_event` closed-CB fix, `buffer_untracked`
  nn/moe_pool.rs           # Model-agnostic MoeSlotPool, shared split staging, wave scatter/interleave wrappers
  nn/loop_ops.rs           # Partial-wave `wave_assign` bounds & streamed helper exports
  nn/moe.rs                # Bounded `wave_assign` gather/quantize/F32 GEMM entrypoints
  metallib.rs              # Register `moe_scatter_wave_y_{f32,bf16}` & `moe_interleave_w13_slots`
  attribution.rs           # Kernel attribution entries for scatter & interleave kernels
crates/metal/kernels/
  nn_moe_grouped.metal     # Additive `moe_scatter_wave_y_{f32,bf16}` & `moe_interleave_w13_slots`
crates/metal/tests/
  test_inkling2_kernels.rs # Updated kernel manifest count + scatter/interleave parity tests
crates/models/blocks/src/
  looped.rs                # Existing LoopSchedule::expert_residency_order()
  moe_cache.rs             # Pure-Rust UMA planner, S3-FIFO/Clock eviction, epoch pinning, & wave planner
crates/models/inkling2/src/
  weights.rs               # Per-expert per-tensor safetensors byte-span index (fused & split, cross-shard)
  model.rs                 # Streamed GpuExpertsBackend wired alongside zero-copy mmap FullResident path
crates/engine/src/
  inkling_resident.rs      # Wires ExpertResidencyPolicy, streamed footprint accounting, & startup telemetry
  resident.rs              # Populates `experts` field on StartupEntryLog for dense models (`None`)
  startup_log.rs           # Emits `experts: resident` or `experts: streamed (...)`
  config.rs                # Carries ExpertResidencyPolicy in EngineConfig
crates/genie/src/
  main.rs                  # UMA planner, `--no-expert-streaming`, `GENIE_EXPERT_CACHE_BYTES`, auto-context fix
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust and Metal conventions (`UpperCamelCase` acronyms: `Moe`, `Uma`, `Io`, `Gpu`; `<Subject>Error` error types; model-agnostic kernel identifiers `<op>_<precision>_<schedule>`).

Core model-agnostic interfaces:

```rust
/// Resolved MoE expert residency strategy selected once from UMA headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertResidencyMode {
    /// All routed experts stay permanently resident in GPU UMA (zero indirection).
    FullResident,
    /// Routed experts share bounded per-layer GPU slot pools streamed from NVMe.
    Streamed {
        resident_bytes: usize,
        total_expert_bytes: usize,
        slot_count: usize,
    },
}

/// One contiguous byte range to transfer from an indexed safetensors shard into a GPU slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardReadSpan {
    pub shard_index: usize,
    pub file_offset: u64,
    pub byte_len: usize,
    pub dst_offset: usize,
}
```

### Implementation Plan

Environment: local Apple M5 Max (`apple10 / metal4`, 64 GiB UMA) for development, kernel verification, and zero-regression benchmarks; remote Apple M2 Ultra (`apple8 / metal3`, 192 GiB UMA) for cross-family verification and oversized model testing.

- [x] **T1 · Pure-Rust UMA residency planner and epoch-pinned MoE slot cache**
      Blocked by: None
      Owns: `crates/models/blocks/src/moe_cache.rs`, `crates/models/blocks/src/lib.rs`
      Acceptance: Implement `ExpertResidencyPolicy`, `ExpertResidencyMode`, `UmaResidencyPlan`, `plan_moe_residency(...)` (using `usable_uma_bytes`, 60% anonymous pool ceiling, shared staging reservation, fail-fast minimum staging check, and `LoopSchedule::expert_residency_order()` visit-weighted layer slot distribution with no 256-expert cap), plus a `#![forbid(unsafe_code)]` scan-resistant `MoeLayerCache` (S3-FIFO / frequency-weighted Clock) with monotonic GPU completion-epoch pinning (`pin_slot`, `advance_completed_epoch`, `release_all_pins`, `plan_step_waves`) that never evicts active hits or in-flight/loop-re-entered slots and decomposes `unique_experts > slot_count` into bounded sub-waves (resident hits first in Wave 0). All deterministic unit tests pass.
      Verify: `cargo test -p blocks`

- [x] **T2 · Safe asynchronous NVMe transport (`MetalIoTransport` and `PreadTransport`) and `signal_event` fix**
      Blocked by: None
      Owns: `crates/metal/src/io.rs`, `crates/metal/src/lib.rs`, `crates/metal/src/nn.rs`
      Gate: review
      Acceptance: Add safe typed `ExpertIoTransport`, `ShardReadSpan`, `IoError`, `MetalIoTransport` (wrapping `mtl-rs` `MTLIOCommandQueue`, `MTLIOFileHandle`, and `MTLSharedEvent` with `wait_for_event_value`, `wait_until_completed`, and strict `MTLIOStatus::Complete` verification), and `PreadTransport` (`F_NOCACHE` + `F_RDAHEAD=0` POSIX `pread` reusing `Buffer::contents_ptr` / `write_range`). Fix `Encoder::signal_event` in `nn.rs` to append split command buffers to `self.closed`, and add `Device::buffer_untracked(bytes)` for transient/staging allocations excluded from `keepalive`. Unit and fault-injection tests pass on real Apple Silicon hardware covering byte-exact transfers, arbitrary unaligned offsets (`mod 16 == 9`), and truncated/error read rejection without `MTLSharedEvent` deadlock.
      Verify: `cargo test -p metal --lib io::tests`

- [x] **T3 · Per-expert per-tensor safetensors byte-span index for fused and split MoE layouts**
      Blocked by: None
      Owns: `crates/models/inkling2/src/weights.rs`
      Acceptance: Add pure `DiskByteSpan` (`shard_index`, `file_offset`, `byte_len`), `ExpertTensorSpans`, and `ExpertDiskIndex` to `Inkling2Weights` (no dependency on `metal::io`), indexing every routed expert `(layer, expert_id)` with per-tensor `shard_index` for `w13` (both fused `[E, 2*I, D]` and split `gate_proj`/`up_proj` `[E, I, D]`, including cross-shard layers and unaligned offsets) and `w2` (`[E, D, I]`) across `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, and `F32`, plus `total_routed_expert_bytes()`, `non_expert_weight_bytes()`, and `max_split_expert_staging_bytes()`. Validate spans against shard file lengths without reading expert payloads; unit tests cover fused, split, cross-shard unaligned offsets, and truncated-span rejection.
      Verify: `cargo test -p inkling2 weights`

- [x] **T4 · Model-agnostic `MoeSlotPool`, wave-scatter, and split-interleave Metal kernels**
      Blocked by: T2
      Owns: `crates/metal/src/nn/moe_pool.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/nn/loop_ops.rs`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `crates/metal/kernels/nn_moe_grouped.metal`, `crates/metal/tests/test_inkling2_kernels.rs`
      Gate: review
      Acceptance: Add strictly additive `moe_scatter_wave_y_{f32,bf16}` (predicated on `wave_slot_ids[a] != SLOT_ABSENT`) and `moe_interleave_w13_slots` kernels in `nn_moe_grouped.metal`, leaving all `FullResident` GEMV/GEMM/router inner loops untouched. Add `wave_assign`-bounded partial-wave entrypoints in `moe.rs` so `moe_gather_x_half_*`, `encode_bf16_to_i8_g64`, and `moe_grouped_f32_*` never index `gp >= wave_assign`. Implement `MoeSlotPool` (per-layer `[slot_count, ...]` buffers, shared `K_stage` staging buffer, double-buffered `wave_topk_ids`, canonical `wave_expert_y`, identity `assign_to_grouped`, and `MTLSharedEvent` fence helpers) with zero `metal -> blocks` dependency. Update kernel manifest assertion in `test_inkling2_kernels.rs`; GPU tests pass vs FP64 CPU oracle across `Q4/Q5/Q6/Q8/BF16/F32`, 0-hit / 100%-hit / partial-wave / split-interleave, and negative control.
      Verify: `cargo test -p metal --lib moe_pool && cargo test -p metal --test test_inkling2_kernels && make lint && make verify`

- [x] **T5 · Wire `Streamed` MoE backend, hit/miss overlap, and wave-split execution in `Inkling2Model`**
      Blocked by: T1, T2, T3, T4
      Owns: `crates/models/inkling2/src/model.rs`, `crates/models/inkling2/src/lib.rs`
      Gate: review
      Acceptance: Re-export `ExpertResidencyMode` and `ExpertResidencyPolicy` from `inkling2`. Extend `Inkling2Model::open_*` to accept `ExpertResidencyPolicy`. When `FullResident` is selected, build the exact existing resident `GpuExpertsBackend::Resident` path with zero slot pool, staging, or `MTLIOCommandQueue` allocations. When `Streamed` is selected, build per-layer `MoeSlotPool` + `MoeLayerCache` + one shared split-interleave staging buffer, force `mlp_only_needs_f16 = false` when needed, execute 100%-hit steps in one zero-scatter pass, overlap Wave 0 GPU hits with async `MetalIoTransport` miss loads (verifying `io_cb` `Complete` before committing Wave 1), fence looped-core 3-pass re-entry and multi-wave slot reuse on `MTLSharedEvent`, run `FusedShortConv` and `sconv_stage` once on canonical `wave_expert_y` with the true `expert_y_bf16` flag, release all pins after drain on mid-forward `Err`, and report accurate streamed footprint in `resident_weight_bytes()`. Tests verify 100.0% greedy parity across `50%`, `25%`, and `slots == top_k`, including `ShortConv` checkpoint staging and mid-forward `IoError` recovery.
      Verify: `cargo test -p inkling2`

- [x] **T6 · Wire UMA planner, CLI opt-out, env cap, auto-context fix, and startup telemetry**
      Blocked by: T5
      Owns: `crates/engine/src/inkling_resident.rs`, `crates/engine/src/resident.rs`, `crates/engine/src/startup_log.rs`, `crates/engine/src/config.rs`, `crates/genie/src/main.rs`
      Acceptance: Add `--no-expert-streaming` CLI flag (`GENIE_NO_EXPERT_STREAMING=1`) and `GENIE_EXPERT_CACHE_BYTES` synthetic cap override in `crates/genie/src/main.rs`, fix `resolve_auto_context` and `format_uma_weight_warning` so oversized streamed MoE models budget against streamed residency instead of raw on-disk directory size, thread `ExpertResidencyPolicy` consistently into both `genie generate` and `genie serve` (`inkling_resident.rs`), and emit `experts: resident` or `experts: streamed (<resident>/<total> GiB, <pct>% slots)` in `StartupEntryLog` (passing `None` from `resident.rs` for dense models). All workspace lint and CPU tests pass.
      Verify: `make lint && cargo test -p engine -p genie`

- [x] **T7 · End-to-end parity, bounded-memory stress, M5 Max zero-regression bench, and Metal KB update**
      Blocked by: T6
      Owns: `.agents/skills/genie-metal-kernels-overview/**`, `specs/2026-11-28-moe-expert-streaming.md`
      Gate: review
      Acceptance: Verify 100.0% greedy parity on real `Inkling-2-Mini` (`FullResident` vs `GENIE_EXPERT_CACHE_BYTES` at `50%`, `25%`, and `slots == top_k` across plain decode, `+dflash2` tree verify, multi-turn prefix cache reuse, and `ActivationFormat::Bf16` + `Int8`), verify Metal expert pool + staging stays strictly `<= cap` and `spec::MemoryGate` admits DFlash2, confirm `<= 1%` delta on `FullResident` M5 Max `Inkling-2-Mini` decode/prefill/`+dflash2` benchmarks, run `make lint && make test && make verify && make verify gate`, and back-propagate verified `MTLIOCommandQueue` vs `pread` (including unaligned `mod 16 == 9` offsets) measurements into `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `make lint && make test && make verify && make verify gate`

### Test Plan

- [x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Baseline `FullResident` Apple M5 Max `Inkling-2-Mini` (`bf16` factory, commit `8d934eef`) metrics recorded before implementation: plain decode `85.50 tok/s`, `+dflash2` `1×` decode `145.84 tok/s`, `2×/4×/8×` `+dflash2` `175.66 / 280.69 / 421.33 tok/s`, cold prefill 2048 `3,353.3 tok/s`.

#### Unit tests
- `crates/models/blocks` (`cargo test -p blocks`): UMA planner boundary cases (`FullResident`, `Streamed`, fail-fast OOM, shared staging accounting, `E = 512`), visit-weighted layer slot distribution vs `LoopSchedule::expert_residency_order()`, S3-FIFO/Clock scan resistance under prefill floods, epoch-pinned eviction refusal (`slots == top_k`, looped-core 3-pass re-entry), and multi-wave decomposition (0-hit, 100%-hit, multi-wave).
- `crates/metal` (`cargo test -p metal --lib`, `cargo test -p metal --test test_inkling2_kernels`): `MetalIoTransport` vs `PreadTransport` byte-exact shard transfers including unaligned `mod 16 == 9` offsets, fault-injection error propagation without `MTLSharedEvent` deadlock, `Encoder::signal_event` error preservation, and `MoeSlotPool` + `moe_scatter_wave_y_{f32,bf16}` + `moe_interleave_w13_slots` GPU parity vs FP64 CPU oracle across `Q4G64/Q5G64/Q6G64/Q8G64/BF16/F32` (with negative control and `wave_assign < total_assign` partial-wave bounds).
- `crates/models/inkling2` (`cargo test -p inkling2`): `ExpertDiskIndex` fused, split `gate_proj`/`up_proj`, unaligned offset, cross-shard layer, and truncated-shard rejection tests; `FullResident` vs `Streamed` equivalence (`50%`, `25%`, `slots == top_k`), intra-chunk `ShortConv` prefix-cache checkpoint staging, and mid-forward `IoError` pin-leak recovery.
- `crates/engine` & `crates/genie` (`cargo test -p engine -p genie`): CLI flag parsing (`--no-expert-streaming`, `GENIE_EXPERT_CACHE_BYTES`), `resolve_auto_context` & `resident_weight_bytes()` + `spec::MemoryGate` accounting under streamed caps, and `StartupEntryLog` formatting for dense, resident-MoE, and streamed-MoE modes.

#### Integration tests
- `make verify && make verify gate`: verify all 15 shipped Metal kernel suites plus negative-control rejection pass with zero regression.
- `Inkling-2-Mini` streamed multi-turn prefix reuse (`ShortConv` checkpoints), 8-lane continuous batching, and branching causal-tree verify (`forward_trees_with`, `+dflash2`) parity and zero-pin-leak tests.

#### e2e tests
- Local M5 Max end-to-end `genie generate` and `genie serve` parity check (`FullResident` vs `GENIE_EXPERT_CACHE_BYTES=4G` and `2G`, plain and `+dflash2`, `bf16` and `int8`) confirming 100.0% greedy token match and strictly bounded Metal expert + staging allocation.
- Local M5 Max `FullResident` `Inkling-2-Mini` HTTP benchmark (`tools/bench/run.py`) confirming `<= 1%` delta vs pre-change baseline across plain decode, `+dflash2`, prefill 2048, and 8x concurrent decode.

## Alternatives

1. **Rely solely on `mmap` + macOS unified virtual memory paging.**
   - *Rejected:* OS page faults happen synchronously at 16 KiB granularity with no knowledge of expert boundaries or layer visit frequency, cannot overlap hit GPU compute with miss I/O, and cause 300–1,100 ms unwiring/compressor stalls under tight UMA.
2. **Offload cold experts to CPU (Accelerate / AMX) instead of streaming to GPU.**
   - *Rejected:* On Apple Silicon UMA, CPU and GPU share one DRAM controller; if weights do not fit in UMA, CPU execution pays the exact same NVMe read cost while contending for DRAM bandwidth and losing GPU fused quantized MoE kernels.
3. **Whole-layer disk streaming (stream all `E` experts of a layer per pass).**
   - *Rejected:* Reads `E / top_k` (`16×–32×`) more bytes from NVMe per decode step than expert-level streaming when only `8–16` of `128–512` experts activate.

## Open Questions

1. **Per-layer fixed slot pools vs. one shared global slot pool:** v1 uses visit-weighted per-layer pools (`expert_residency_order()`) plus one shared cross-layer split-interleave staging buffer (`~22.8 MiB`) to keep Metal buffer indexing simple across heterogeneous layer precisions; revisit a global slot pool only if profiling shows severe cross-layer imbalance.
2. **Unaligned `MTLIOCommandBuffer` offset throughput (`mod 16 == 9`):** Resolved by M5 Max steady-state measurements (`Inkling-2-Mini`, split `gate_proj`/`up_proj`, `file_offset % 16 == 9`): `MetalIoTransport` (`MTLIOCommandQueue`) outperforms `PreadTransport` (`F_NOCACHE`) by `1.21×` (`54%` slots), `1.48×` (`26%` slots), and `1.94×` (`7%`, `slots == top_k`). `PreadTransport` remains selectable via `GENIE_IO_TRANSPORT=pread` as a portable fallback.
3. **Next-layer router lookahead prefetch:** v1 focuses on intra-layer Wave-0 hit / NVMe miss overlap and chunk-amortized prefill streaming; defer speculative next-layer router lookahead until real NVMe overlap traces are collected on M5 Max and M2 Ultra.
4. **Follow-up spec boundary for `Hy4-flash` + `DFly2`:** Track `HYV4FlashForConditionalGeneration` (MLA + SWA-512 + DSA compressed indexer + 4-stream IHC + 118 GiB NVMe Engram + `E = 512` GPU router + bundled 5-layer `DFly2` speculator) in a dedicated follow-up spec built directly on `MoeSlotPool` and `MetalIoTransport`.
