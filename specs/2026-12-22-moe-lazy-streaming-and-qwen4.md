# Spec: Context-First Default-Lazy MoE Streaming and Qwen4 NVMe Tiering

Status: Built
Type: Feature

## Summary

Genie already ships a model-agnostic MoE expert residency pool (`MoeSlotPool`), scan-resistant slot cache (`MoeLayerCache`), and asynchronous NVMe-to-Metal DMA transport (`MetalIoTransport` via `MTLIOCommandQueue` with a `PreadTransport` fallback) across `inkling2_loop`, `hy_v4_flash`, and `clover_moe` ([2026-11-28-moe-expert-streaming.md](2026-11-28-moe-expert-streaming.md)). However, two architectural gaps remain:

1. **Eager-first residency planning starves context and wake latency.** Both [crates/genie/src/planner.rs](../crates/genie/src/planner.rs) and [crates/models/blocks/src/moe_cache.rs](../crates/models/blocks/src/moe_cache.rs) still select eager `ExpertResidencyMode::FullResident` whenever all routed experts fit inside a coarse static heuristic (`full + drafter + 4 GiB <= safe_budget` in `planner.rs`; `total_expert_bytes <= full_expert_budget` in `moe_cache.rs`). On 24–64 GiB Macs, eager binding consumes `15–35 GiB` of wired UMA before context length, KV precision (`BF16` vs `INT8`), prefix-cache budgets, or multi-model co-residency (`--max-loaded-models`) are sized, and incurs multi-second cold-open latency on `G128 -> G64`, `FusedGateUp`, and `PerExpert` checkpoints.
2. **`qwen4_moe` and `minicpm5_moe` lack NVMe expert streaming.** [crates/models/qwen4/src/model.rs](../crates/models/qwen4/src/model.rs) and [crates/models/qwen4/src/weights.rs](../crates/models/qwen4/src/weights.rs) offload PLE n-gram tables (`ple_disk_bytes`) via `mmap`, but always load every routed expert (`40L × 256E ≈ 16.88 GiB` in Q4G64) into resident GPU buffers. Likewise, [crates/models/minicpm5/src/model.rs](../crates/models/minicpm5/src/model.rs) and [crates/models/minicpm5/src/weights.rs](../crates/models/minicpm5/src/weights.rs) already track `non_expert_weight_bytes` / `routed_expert_weight_bytes` and dispatch split `gate`/`up` views (`MoeW13Weights`), yet always upload all routed experts eagerly. Neither `Qwen4-35B-A3B` (`ModelKind::Generation` with `DFlash2`), `Clef-2` (`ModelKind::Decision` in [crates/engine/src/clef_resident.rs](../crates/engine/src/clef_resident.rs)), nor `MiniCPM5-15B-A2.5B` can stream experts under tight UMA or co-reside alongside another model.

This specification establishes **Context-First Default-Lazy MoE Streaming** across all five sparse MoE architectures in Genie (`inkling2_loop`, `hy_v4_flash`, `clover_moe`, `qwen4_moe`, and `minicpm5_moe`), integrates `qwen4_moe` and `minicpm5_moe` onto a zero-staging native split-`w13` `MoeLayerSlotPool` (`SplitAffine` / `SplitBf16` / `SplitF32`), and absorbs the hardware-grounded, **100% lossless** streaming techniques validated against public prior art (`raon-engine`, `https://github.com/krafton-ai/raon-engine`) while categorically rejecting lossy cache-routing distortion and miss dropping.

## Motivation

Sparse MoE checkpoints spend `70%–90%` of their on-disk bytes on routed expert weights, yet activate only `top_k` (`4–16`) of `E` (`64–512`) experts per token. Treating full routed-expert residency as the default prerequisite before sizing context, KV precision, and multi-model slots causes four concrete failures:

- **Context and precision starvation on 16–64 GiB Macs.** Reserving full routed experts first (`~16.9 GiB` on `Qwen4-35B-A3B` Q4G64, `~15 GiB` on `Inkling-2-Mini`) forces the capacity planner to shrink `--context`, downgrade KV cache from `BF16` to `INT8`, reduce concurrency, or evict co-resident models in [ModelManager](../crates/genie/src/registry.rs).
- **Planner/runtime budget divergence and magic constants.** [crates/genie/src/planner.rs](../crates/genie/src/planner.rs) currently computes streamed caps with hardcoded constants (`safe_budget - 4 GiB`, `.min(routed_expert / 2).max(1 GiB)`), whereas [crates/models/blocks/src/moe_cache.rs](../crates/models/blocks/src/moe_cache.rs) and [crates/genie/src/main.rs](../crates/genie/src/main.rs) apply `min(recommendedMaxWorkingSetSize, 3/4 * UMA)` and the `3/5` (`60%`) macOS anonymous VM compressor ceiling. Sizing decisions must share one geometry-derived solver with zero magic ratios.
- **Unnecessary staging copies and sync barriers on split-`gate`/`up` checkpoints.** `Qwen4`'s fastest Metal MoE kernels consume split `gate` (`[slots, I, H]`) and `up` (`[slots, I, H]`) views (`MoeW13Weights::SplitAffine` / `SplitBf16`), and all three Qwen4 safetensors layouts (`SwitchMlp`, `FusedGateUp`, `PerExpert`) store each expert's `gate` and `up` rows contiguously on disk. Routing Qwen4 through the legacy interleaved `MoeSplitStagingBuffer` (`~18–23 MiB`) would add unnecessary `moe_interleave_w13_slots` DRAM round-trips and up to `32` intra-layer `flush_and_wait_encoder` chunk barriers per cold prefill layer (matching a bottleneck already visible in [crates/models/clover/src/model.rs](../crates/models/clover/src/model.rs)).
- **Suboptimal cold-miss and fallback-I/O behavior.** Four lossless mechanisms observed in `raon-engine` (`https://github.com/krafton-ai/raon-engine`) expose measurable gaps in Genie's v1 streamer:
  1. `PreadTransport` ([crates/metal/src/io.rs](../crates/metal/src/io.rs)) issues unaligned `read_exact_at` calls under `F_NOCACHE`; on Apple Silicon macOS (`16 KiB` VM pages), XNU serves unaligned `F_NOCACHE` reads partly through the unified buffer cache (UBC), leaking cold experts into OS page cache.
  2. `MoeLayerCache::plan_step_waves_with_tokens` sorts prefill misses ascending by `expert_id`, leaving high-numbered experts (`160..255`) resident after a cold prefill instead of the experts most recently active at the prompt-to-decode boundary.
  3. Uniform per-layer slot splits waste UMA on layers with concentrated expert routing; non-uniform per-layer allocation in `raon-engine`'s `Qwen4-35B-A3B` benchmarks reduced cache-miss KL sharply across `4–10 GiB` budgets (`-0.217` at `4 GiB`, `-0.085` at `6 GiB`, `-0.040` at `8 GiB`, `-0.017` at `10 GiB`). In Genie's lossless streamer, the same principle translates directly into higher hit rates and lower NVMe traffic with zero quality loss.
  4. Prefill currently starts NVMe reads only after each layer's own router finishes, missing the opportunity to overlap Layer `l`'s grouped GEMM compute with Layer `l + 1` speculative NVMe prefetch.

### Goals

- **Context-first default-lazy residency (`Auto`).** Under default `ExpertResidencyPolicy::Auto`, size `--context`, `kv_format`, `cached_state_format`, `concurrency`, and prefix-cache budgets first using physical geometry bounds (`B_moe_min` and coupon-collector `B_moe_sustain`), then allocate `MoeSlotPool` elastically from remaining safe UMA headroom with **zero** cold expert reads during `open()` (`< 1.0 s` cold wake).
- **Single opt-out CLI contract.** Retain `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) as the sole opt-out flag (`ExpertResidencyPolicy::ForceResident`) and `GENIE_EXPERT_CACHE_BYTES` as the explicit cap override (`ExpertResidencyPolicy::CappedBytes`). Introduce **no** `--no-lazy` flag.
- **Zero-regression steady state on ample UMA.** When single-model post-context safe headroom covers `B_routed` (`slot_count[l] == E_l`), allocate demand-paged anonymous VM (`include_in_residency = false`) in **Identity-Slot Mode (`slot = expert_id`)**, fault experts lazily on first use, and promote each layer **in-place** (`0` copies, `0` reallocations) to the zero-indirection, zero-CPU-sync `FullResident` dispatch path once populated—restoring full single-command-buffer decode and `HostStepRunner` 1-step async GPU lookahead (`<= 1%` noise-floor delta vs `--no-expert-streaming`).
- **Full MoE architecture parity (`qwen4_moe` + `minicpm5_moe` + `Clef-2`).** Stream all three `qwen4_moe` safetensors layouts (`SwitchMlp`, `FusedGateUp`, `PerExpert`, across `Q4/Q5/Q6/Q8` in `G64`/`G128` and `BF16`) and all `minicpm5_moe` layouts (`StackedAffine`, `StackedBf16`, `StackedF32`, `UnstackedBf16`, `UnstackedF32`) directly into a zero-staging native `SplitAffine` / `SplitBf16` / `SplitF32` `MoeLayerSlotPool`, preserving `PLE` mmap offloading, `mHC` 4-stream hyper-connections, `DFlash2` `1sync` linear/tree speculative verify (`M = 2..16`), and `Clef-2` prefill-only `ModelKind::Decision` parity.
- **100.0% lossless exactness across every residency mode and cache cap.** Streamed execution matches `FullResident` (`--no-expert-streaming`) 100.0% on greedy tokens and `Clef-2` decisions down to the extreme `slots == top_k` floor—never dropping missed experts, never biasing router logits, and never leaking cross-request state.
- **Hardware-grounded lossless latency optimizations.** Deliver `os_page_size`-aligned (`16 KiB`) `F_NOCACHE` `PreadTransport` staging, `FinalPrefillChunk` tail-row wave ordering, `ExpertHotsetProfile` v2 concave marginal-miss-bytes slot allocation (with `ExpertHotsetTracker` wired across `qwen4`, `clover`, `minicpm5`, and `inkling2`), `L -> L+1` prefill post-norm/post-mHC router lookahead prefetch (with diagnostic opt-out `GENIE_MOE_PREFILL_LOOKAHEAD=0`), and unified Wave-0 (+ shared expert) || Wave-1 `MTLIO` overlap (upgrading `clover` alongside `qwen4` and `minicpm5`).

### Non-Goals

- **Lossy cache-aware routing (`TURBO_BETA`) or miss dropping (`_turbo_map`).** In `raon-engine` (`https://github.com/krafton-ai/raon-engine`), biasing router logits toward cached experts and dropping missed experts with 1-token lag degrades `Qwen4-35B-A3B` Top-1 agreement to `95.26%` (`KL = 0.0536`) at `8 GiB` (`93.41%` on 4K long prompts; `92.3%` / `KL = 0.161` at `6 GiB`; `88.6%` / `KL = 0.319` at `4 GiB`; further dropping to `94.73%` / `KL = 0.1171` under speculative draft), degrades LiveCodeBench v6 `pass@1` by `-2.1 pp` (`8 GiB`) to `-30.5 pp` (`4 GiB`) and GSM8K by `-9.1 pp` (`4 GiB`), and breaks multi-tenant determinism and prefix-cache equivalence because outputs depend on earlier requests' cache state. Genie categorically rejects lossy routing and miss dropping.
- **2-bit approximate two-stage LM head (`--two-stage-head`).** Requires an offline proprietary 2-bit head checkpoint, is lossy on near-ties, breaks exact full-vocab logprobs/`top_p`, and saves `< 2.5%` on `Qwen4`'s `0.50 ms` `Q4G64` `lm_head` (and `0%` on `Clef-2`, which already uses `encode_lm_head_gather`).
- **Hardcoded model-specific per-layer slot tables (such as `TURBO_CACHE_PLANS`).** Static `(40, 256, 1769472)` tables violate Genie's first-principles generality rule and break across bit widths, capacities, and architectures. Use model-agnostic online `ExpertHotsetProfile` v2 concave water-filling instead.
- **SIMT fused down-projection + reduction (`raon_routed_down_projection_reduce`).** Duplicates expert weight reads across multi-token verify rows (`M = 2..16`) and forfeits Apple10 `matmul2d` TensorOps (`4.2×` slower at `M = 16..32`), while Genie's `M = 1` `BF16` `expert_y` is `32 KiB` (L2-resident) and already fuses combine + residual + RMSNorm.
- **Introducing a new `--no-lazy` CLI flag or changing on-disk safetensors formats.** `--no-expert-streaming` remains the single opt-out switch, and checkpoints remain standard Hugging Face / MLX safetensors.
- **Streaming dense (non-MoE) trunk weights, attention projections, or embeddings from NVMe.** Only routed MoE experts (plus existing disk-backed `PLE` / Engram tables) stream from NVMe.

## Proposal

Deliver the complete rollout in one cohesive, model-agnostic architecture covering all five sparse MoE crates in Genie:

1. **Unified Context-First Default-Lazy Solver (`crates/genie/src/planner.rs`, `crates/genie/src/main.rs`, `crates/genie/src/registry.rs`, `crates/models/blocks/src/moe_cache.rs`):** Replace legacy eager heuristics and magic constants (`4 GiB`, `routed_expert / 2`, `1 GiB` floor) with physical single-wave (`B_moe_min`) and coupon-collector (`B_moe_sustain`) bounds, post-context elastic `MoeSlotPool` sizing under the `60%` anonymous VM ceiling, immediate multi-model co-residency caps for `MaxLoadedModels >= 2`, and Identity-Slot demand-paged in-place `FullResident` promotion when `slot_count[l] == E_l`.
2. **Zero-Staging Native Split-`w13` Pool & Page-Aligned `PreadTransport` (`crates/metal/src/io.rs`, `crates/metal/src/nn/moe_pool.rs`, `crates/metal/src/nn/moe.rs`):** Extend `MoeLayerSlotPool` with demand-paged anonymous VM backing (`include_in_residency = false`) and native `SplitAffine` / `SplitBf16` / `SplitF32` storage (`0` new `.metal` shaders, `0 B` split-interleave staging), and upgrade `PreadTransport` to `os_page_size`-aligned (`16 KiB`) L2-resident `F_NOCACHE` staging with span coalescing and a bounded 4-worker pool.
3. **`qwen4_moe`, `minicpm5_moe` & `clover_moe` Streamed Backends (`crates/models/{qwen4,minicpm5,clover}`, `crates/engine/src/{qwen4,clef,minicpm5,clover}_resident.rs`):**
   - Add `Qwen4Weights::build_expert_disk_index` across `SwitchMlp`, `FusedGateUp`, and `PerExpert` (with lazy on-miss `G128 -> G64` and `F16/F32 -> Bf16` metadata normalization), and wire `Qwen4Model` streamed wave execution with Wave-0 (+ shared expert) || Wave-1 `MTLIO` overlap, 100%-hit `hw_p4_shared_r1` piggybacking, `L -> L+1` prefill post-mHC router lookahead, `DFlash2` `1sync` linear/tree verify, and `Clef-2` `ModelKind::Decision` support.
   - Add `MiniCpm5Weights::build_expert_disk_index` across `StackedAffine`, `StackedBf16`, `StackedF32`, `UnstackedBf16`, and `UnstackedF32` (reusing existing `non_expert_weight_bytes` / `routed_expert_weight_bytes` and `MoeW13Weights` split dispatch), wire `MiniCpm5Model` streamed wave execution + in-place `FullResident` promotion, and add `ModelArchitecture::MiniCpm5Moe` alongside `Qwen4Moe` in `supports_expert_streaming()`.
   - Upgrade `clover`'s streamed path from synchronous `load_batch_sync` to native `SplitAffine` + async Wave-0 || Wave-1 `MTLIO` overlap.
4. **Lossless Cache Policy & `ExpertHotsetTracker` v2 Parity (`crates/models/blocks/src/moe_cache.rs`, `crates/engine/src/*_resident.rs`):** Add `StepPhase::FinalPrefillChunk` tail-row wave ordering (zero extra memory/copies), `ExpertHotsetProfile` v2 concave marginal-miss-bytes `BinaryHeap` water-filling (`v_l * pi_{l, S_l + 1}`), and wire `ExpertHotsetTracker` v2 cold-tier persistence uniformly across `qwen4_resident.rs`, `clover_resident.rs`, `minicpm5_resident.rs`, and `inkling_resident.rs`.

### User Stories

#### Story 1
As a Mac user with 24–32 GiB UMA running `Qwen4-35B-A3B` (`16.88 GiB` Q4G64 routed experts) with long contexts and `DFlash2` speculative decoding, I want Genie to size my context window and `BF16` KV cache first and stream routed experts lazily from NVMe with 100.0% exact token parity, so I do not have to pass manual cache caps or suffer OOM / `INT8` KV downgrades.

#### Story 2
As a Mac user with 64 GiB UMA running `genie serve` with `--max-loaded-models 2` (for example, `Qwen4-35B-A3B` alongside `Clef-2` or a second specialist model), I want default-lazy MoE streaming to open models in under a second with zero cold expert reads and bound each model's expert pool to its co-resident share, so both models stay loaded without evicting each other.

#### Story 3
As a Mac user with ample UMA (`64–192 GiB`) running a single MoE model for sustained throughput, I want default-lazy startup to avoid eager `3.5–7.0 s` weight repacking/wiring while transparently promoting fully populated layers in-place to the zero-indirection `FullResident` fast path (`0.0%` steady-state regression), and I want `--no-expert-streaming` to retain immediate eager `FullResident` behavior when requested.

#### Story 4
As a `Clef-2` (`ModelKind::Decision`) operator running calibrated `Noul` / `Choice` / `Score` workloads over `qwen4_moe`, I want prefill-only MoE streaming to reserve only the minimal single-wave expert floor (`~0.53 GiB`) so maximum UMA goes to `64K` context, 3-track prefix caching (`QSA` + `GDN` + `PLE`), and `MemoryPageStore` with 100.0% deterministic decision parity.

### Core Features & Acceptance Criteria

#### 1. Context-First Default-Lazy Residency Solver & CLI Contract
- **Physical Memory Geometry (Zero Magic Constants):**
  From `HostProfile` ([crates/genie/src/planner.rs](../crates/genie/src/planner.rs)):
  - `B_usable = min(recommendedMaxWorkingSetSize, 3/4 * B_UMA)`
  - `B_safe = B_usable - max(1/10 * B_UMA, 2 GiB) - 512 MiB`
  - `B_anon_ceil = min(B_usable, 3/5 * B_UMA)` (macOS XNU `vm_page_filecache_min` compressor ceiling)
  For each MoE layer `l` with `E_l` total experts, `k_l = top_k_l`, post-normalization GPU slot size `b_l`, and shared split-interleave staging `B_stage` (`0` for `SplitAffine`/`SplitBf16` and fused-interleaved pools):
  - **Single-Wave Execution Floor:** `B_moe_min = B_stage + sum_l(k_l * b_l)`.
  - **Burst-Sustainable Working Set:** `B_moe_sustain = B_stage + sum_l(S_{l,burst}(W_step) * b_l)` where `S_{l,burst}(W) = clamp(ceil(E_l * (1 - (1 - k_l / E_l)^W)), k_l, E_l)` with:
    - `W_step = 1` (`S_l = k_l`) for prefill-only `ModelKind::Decision` (e.g., `Clef-2`: `0.53 GiB`);
    - `W_step = MAX_SPEC_WIDTH` (`16`) for speculative `ModelKind::Generation` (e.g., `Qwen4-35B-A3B` Q4G64: `S_l = 102`, `6.72 GiB`; `Hy4-flash`: `S_l = 204`, `31.0 GiB`);
    - `W_step = concurrency` for `--no-speculative` `ModelKind::Generation`.
  - When a validated `ExpertHotsetProfile` v2 exists locally, replace the uniform coupon-collector prior with the empirical mass knee `S_{l,hotset}` where expected per-token NVMe miss transfer time across layers fits within the single-step UMA compute shadow: `sum_l(v_l * b_l * M_l(S_l) / BW_NVMe) <= (B_trunk + sum_l(v_l * k_l * b_l)) / BW_UMA` (`M_l(S_l) = sum_{r = S_l + 1}^{E_l} pi_{l,(r)}`).
- **Two-Phase Planner (`planner.rs` + `main.rs` unified):**
  - *Phase 1 (Context, Precision, Concurrency):*
    - `ForceResident` (`--no-expert-streaming`): reserve full `B_routed`.
    - `CappedBytes(cap)` (`GENIE_EXPERT_CACHE_BYTES`): reserve `clamp(cap, B_moe_min, B_routed + B_stage)`.
    - `Auto` with explicit `--context <C>`: evaluate `(kv_format, cached_state_format, concurrency)` tiers against `B_trunk + B_moe_min` so explicit user context requests succeed at the highest precision whenever physically feasible.
    - `Auto` with automatic context: search tiers reserving `B_trunk + B_moe_sustain` first to hit `target_context` (`256K` for `Generation`, `64K` for `Decision`). Keep `B_moe_sustain` whenever it yields a viable multi-turn context (`>= 32K`); step the MoE reservation linearly toward `B_moe_min` only when `B_moe_sustain` cannot fit even a minimal session window (`< 16 * PLANNER_CONTEXT_ALIGN`) or exceeds `B_safe`.
  - *Phase 2 (Post-Context Elastic Pool Expansion & Co-Residency Cap):*
    - Compute post-context headroom `B_headroom = min(B_safe, B_anon_ceil).saturating_sub(B_non_moe_total)`.
    - For single-model execution (`MaxLoadedModels::Fixed(1)` or `genie generate`), size pool target to `clamp(B_headroom, B_moe_min, B_routed + B_stage)`.
    - For multi-model co-residency (`MaxLoadedModels::Fixed(N)` with `N >= 2`, or `Auto` with `>= 2` attached models), resolve `N_eff = match max_loaded_models { Fixed(n) => n.max(1), Auto => attached_model_count.max(1) }` and cap default `Auto` expansion to `min(B_routed, max(B_moe_sustain, min(B_safe, B_anon_ceil) / N_eff - B_non_moe_total)).min(B_headroom)` (using `min(B_safe, B_anon_ceil) / N_eff` so `N_eff` co-resident demand-paged models never breach XNU's `60%` anonymous VM compressor ceiling). Align `ModelManagerConfig.uma_budget_bytes` to `host.safe_budget_bytes()`, pass `PrepareContext { max_loaded_models, attached_model_count }` into `ModelLoader::prepare`, thread `auto_expert_pool_cap_bytes: Option<usize>` through `EngineOpenOptions` into `plan_moe_residency`, and report the engine's actual post-open planned footprint in `LoadedModelHandle.estimated_uma_bytes`.
- **Acceptance criteria:**
  - `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) remains the sole opt-out flag (`ExpertResidencyPolicy::ForceResident`); no `--no-lazy` flag exists; combining `--no-expert-streaming` with `GENIE_EXPERT_CACHE_BYTES` continues to fail with a CLI error.
  - `genie plan`, `genie serve`, `genie start`, `genie attach`, and `genie generate` share one solver and report identical context, KV precision, concurrency, and expert-pool bytes for the same `(HostProfile, ModelProfile, PlannerConstraints)` triple.
  - `ModelProfile::from_local_dir` and `from_remote_metadata` populate exact **post-normalization GPU slot bytes** (`G64` `BF16` scales/biases for affine `G64`/`G128`, `BF16` for `BF16`/`F16`, `F32` for `MiniCPM5` `F32`, matching `MoeSlotPrecision::bytes_per_expert()`) for `routed_expert_weight_bytes` and exact `non_expert_weight_bytes` (including `joint_head_weight_bytes` for `Clef-2`, excluding `ple_disk_bytes`) for both `ModelArchitecture::Qwen4Moe` and `ModelArchitecture::MiniCpm5Moe`, while keeping `total_download_bytes` equal to raw on-disk bytes; `supports_expert_streaming()` covers all five MoE architectures (`Inkling2Loop`, `Hy4Flash`, `CloverMoe`, `Qwen4Moe`, `MiniCpm5Moe`).
  - Opening any streamed MoE checkpoint under `Auto` (without an existing `expert-hotset.json`) performs `0` cold routed-expert reads (`transport.total_bytes_read() == 0` and `resident_count() == 0` on all layers).

#### 2. Demand-Paged Identity Pool & In-Place `FullResident` Promotion
- Allocate `MoeLayerSlotPool` buffers via a shared `pub(crate) mod darwin_vm` helper (`darwin_vm::reserve_anonymous` + `Device::buffer_zero_copy_with_residency(..., include_in_residency = false)`, reused by `kv_pool.rs`) so unpopulated slots consume `0` physical UMA pages at `open()`. Update `KeepAliveController::run_tick` (`crates/metal/src/nn/keepalive.rs`) to skip entries with `exclude_from_residency == true` so the 250 ms heartbeat never faults unpopulated anonymous VM, and add `Device::include_residency_buffer(&self, buffer: &Buffer)` to re-include a layer's slot pool buffers once promoted.
- Whenever `slot_count[l] == E_l`, `MoeLayerCache` enters **Identity-Slot Mode (`identity_mode = true`)**: every slot-claiming path (`plan_step_waves_with_phase`, `seed_probation`, lookahead claim, and tail completion) binds `dst_slot = expert_id` and forbids eviction.
- Once `E_l - (resident_count[l] + wave_misses) <= k_l` (at most one `top_k`-sized wave remains missing, preventing `3–5%` rare experts from trapping decode in per-layer router CPU syncs forever), piggyback the remaining `<= k_l` unpopulated experts into that single miss wave's `loads` (`dst_slot = expert_id`).
- Separate **cache slot reservation** (`resident_count == E_l`) from **verified hardware promotion** (`promoted_resident: bool`): Layer `l` flips `promoted_resident = true` **if and only if** (a) any pending `L -> L+1` `prefetch_submission[l]` and the tail miss wave's `io_submission.wait_until_completed()` have both returned `Ok(())` (`MTLIOStatus::Complete`), (b) CPU `G128 -> G64` / `F16/F32 -> Bf16` metadata normalization has finished for every `(eid, dst_slot)` in `wave.loads` (including piggybacked tail experts), and (c) `pool[l].include_in_residency(&device)` has registered the layer's buffers for keep-alive. Then dispatch the exact zero-indirection `FullResident` GPU path directly over `pool.w13_split_view()` / `pool.w13_view()` and `pool.w2_view()` (`0` byte copies, `0` reallocations). Expose `is_fully_promoted_resident(&self) -> bool` on every MoE model and gate unbroken single-encoder decode + `HostStepRunner` 1-step async GPU lookahead dynamically on `is_fully_promoted_resident()`.
- **Acceptance criteria:**
  - Cold `open()` under `Auto` on `Qwen4-35B-A3B` (64 GiB M5 Max) completes in `< 1.0 s` with `0` cold expert bytes read.
  - Transition from `Streamed` -> `promoted_resident` produces 100.0% bit-exact greedy parity across the exact transition token and subsequent tokens.
  - Steady-state decode and prefill throughput after promotion matches `--no-expert-streaming` within `<= 1.0%` (`<= 0.5%` target).

#### 3. Zero-Staging Native Split-`w13` `MoeLayerSlotPool` (`crates/metal`)
- Extend `MoeSlotPrecision` and `MoeLayerSlotPool` ([crates/metal/src/nn/moe_pool.rs](../crates/metal/src/nn/moe_pool.rs)) with `MoeW13Layout::{Interleaved, Split}` and `MoePoolStorage::{SplitAffine, SplitBf16, SplitF32}`, exposing `w13_split_view() -> MoeW13Weights<'_>`, `w13_gate_slot_target(slot)`, `w13_up_slot_target(slot)`, and `include_in_residency(&device)`. Never pad per-slot strides (stacked Metal kernels index `slot * out_features * in_features`); validate in `MoeSlotPrecision::validate()` that every per-slot stride satisfies `.is_multiple_of(16)` and reject non-16B-multiple dense shapes with `Err(GpuError::Encode(_))`.
- Add `encode_moe_indirect_gemv_w13_wave`, `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1` (writing the `top_k + 1` planner words directly into `StorageModeShared` `ws` from CPU so 100%-hit `M == 1` `hw_p4_shared_r1` / `can_piggyback_moe_shared_q4_r1` never overwrites remapped `slot_ids` or reads stale `grouped_weights[top_k]`/`assign_to_grouped[top_k]`), `encode_moe_bucketed_gemm_w13_wave`, `encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave`, and `encode_moe_bucketed_gemm_tensor_w4a8_w13_wave` in [crates/metal/src/nn/moe.rs](../crates/metal/src/nn/moe.rs), plus interior-mutable `Encoder::flush_and_wait(&self) -> Result<(), GpuError>` in [crates/metal/src/nn.rs](../crates/metal/src/nn.rs) (safe inside `&Encoder<'_>` / `host_step_beside` without replacing `Encoder` or breaking `HostStepTicket::finish()`), with **zero new `.metal` shaders**.
- **Acceptance criteria:**
  - `SplitAffine` / `SplitBf16` pools require `shared_staging_bytes == 0`, launch `0` `moe_interleave_w13_slots` dispatches, and issue one `MTLIOCommandQueue` batch per miss wave even when `wave.loads.len() == E_l`.
  - Every `dst_offset` in `MoeLayerSlotPool` satisfies `16`-byte (`uint4` / TensorOps) alignment even when on-disk safetensors `file_offset % 16 != 0`.
  - Single-wave 100%-hit dispatch matches `FullResident` with `max_abs == 0.0` (bit-exact); multi-wave dispatch matches the FP64 CPU reference across `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, and `F32` (`M ∈ {1, 2, 7, 16, 64, 513}`) within `max_abs <= 1e-4` (`FP32` `expert_y`) or `rel_l2 <= 1e-3, cos_sim >= 0.9999` (`BF16` `expert_y`).
  - Passes `MTL_DEBUG_LAYER=1` and `make verify && make verify negative-control moe_matrix && make verify negative-control moe_e512_clamped` (including negative controls on `wave_slot_ids` and `wave_assign` bounds).

#### 4. `qwen4_moe` Streamed Backend (`Qwen4-35B-A3B`, `DFlash2`, `Clef-2`)
- **Disk-Span Index (`crates/models/qwen4/src/weights.rs`):** Add `Qwen4Weights::build_expert_disk_index()` covering `MoeExpertLayout::{SwitchMlp, FusedGateUp, PerExpert}` across `Q4/Q5/Q6/Q8` (`G64` and `G128`, `scale_dtype ∈ {Bf16, F16, F32}`) and `BF16`, validating every span with `checked_add` against canonicalized shard lengths without reading expert payloads.
- **Lazy On-Miss `G128 -> G64` & Metadata Normalization:** Always DMA packed `U32` weight words (`~94–97%` of expert bytes) directly from NVMe into `pool.{gate,up,w2}_packed[slot]`. When `group_size == 64 && scale_dtype == Bf16`, DMA `scales`/`biases` directly as well; when `group_size == 128 || scale_dtype != Bf16`, read only the missed expert's raw `8–32 KiB` metadata via `PreadTransport` and run the exact existing `expand_g128_metadata_to_g64_bf16` / `cast_metadata_to_bf16` into the `StorageModeShared` slot (`< 3 µs` CPU, bit-identical to eager loading).
- **Streamed Execution & Interactions (`crates/models/qwen4/src/model.rs`, `crates/engine/src/{qwen4_resident,clef_resident}.rs`):**
  - `ForceResident` (`--no-expert-streaming`) keeps `Qwen4ExpertsBackend::Resident` untouched (`0.0%` regression).
  - In active `Streamed` mode, force `mlp_hyper_connection` (`HcGpuWeights` / `StagedAct`) to materialize FP32 `self.scratch.mixed` so multi-wave dispatches never read stale `RawBf16`-only activations.
  - On 100%-hit `M == 1 && Q4G64 && moe_inter == shared_inter` steps, invoke `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1` (CPU-populated `slot_ids` + `sigmoid(shared_logit)` at `top_k`, zero `moe_plan_indirect_gemv` launch, zero scatter); on hit+miss steps, respect `is_pread` commit ordering (for `MetalIoTransport`, submit Wave-1 DMA before committing Wave-0 routed hits **plus the entire `shared_expert`**; for `PreadTransport`, commit GPU Wave-0 + shared expert first so synchronous host `pread` overlaps GPU execution and never deadlocks `IoWaitFence`), verify `io_submission.wait_until_completed()` (`MTLIOStatus::Complete`) before encoding Wave 1, scatter into `wave_expert_y`, combine once via `encode_moe_combine_canonical`, and fold via `encode_scalar_sigmoid_gate_add` + `encode_hc_inject_and_rmsnorm`. Wrap streamed forwards in an RAII error-cleanup guard that drains GPU work, awaits any in-flight `pending_prefetch`, releases all layer pins (or poisons stream state if drain fails), and reconciles committed `fused_gdn_conv_flip_layers`.
  - Account `PleGpuSlab` GPU bytes (`DEFAULT_PLE_CACHE_ROWS` or `TIGHT_UMA_PLE_CACHE_ROWS`) inside `fixed_non_expert_bytes`, preserve `schedule_next_chunk_ple_readahead`, update `spec::MemoryGate` to read `model.resident_bytes().gpu_total()`, keep `DFlash2` `1sync` linear/tree verify (`forward_speculative_lanes_1sync_with`, `forward_speculative_lanes_1sync_tree_with`) pinned per wave with `0` leaked pins on rejected branches, and thread `EngineOpenOptions::expert_residency` through `ClefEngine` (`forward_prefill_post_hc_with_checkpoints_and_tail`, `MemoryPageStore`, `Qwen4InLoopCheckpoint`).
- **`minicpm5_moe` Streamed Backend (`crates/models/minicpm5`, `crates/engine/src/minicpm5_resident.rs`):**
  - Add `MiniCpm5Weights::build_expert_disk_index()` across `ExpertLinear3d::{StackedAffine, StackedBf16, StackedF32, UnstackedBf16, UnstackedF32}` reusing existing `non_expert_weight_bytes` / `routed_expert_weight_bytes`.
  - Wire `MoeSlotPool` (`SplitAffine`/`SplitBf16`/`SplitF32`), `MoeLayerCache` (with Identity-Slot in-place `FullResident` promotion), Wave-0 (+ shared expert) || Wave-1 `MTLIO` overlap, 100%-hit `can_piggyback_moe_shared_q4_r1` fast path, `L -> L+1` prefill lookahead, and `ExpertHotsetTracker` v2 in `minicpm5_resident.rs`.
- **Acceptance criteria:**
  - 100.0% greedy token parity between `FullResident` and `Streamed` on `Qwen4-35B-A3B` across `SwitchMlp`, `FusedGateUp`, `PerExpert`, and `G128 -> G64`, and on `MiniCPM5-15B-A2.5B` across stacked/unstacked affine/BF16/F32 layouts, at `100%` (including promotion transition), `50%`, `25%`, and `slots == top_k` caps, across `Bf16` and `Auto`/`Int8` activations, `+dflash2` linear/tree verify, and `Qwen4ChunkedSnapshot` / `ColdTier` prefix restore.
  - 100.0% `Clef-2` decision parity (`Noul`, `Choice`, `Score`, multimodal `GpuVisionSpan`, 3-track prefix cache reuse) with raw logits `max_abs <= 1e-4` and probabilities `max_abs <= 1e-5`.
  - Under `GENIE_EXPERT_CACHE_BYTES=<cap>`, `pool.resident_bytes() + stream_ws.resident_bytes() <= cap` holds before, during, and after `2048`-token prefill + `64`-token speculative decode, with `0` pinned slots after rejected drafts or mid-forward `IoError` recovery.

#### 5. Lossless `raon-engine` Absorption: Page-Aligned `PreadTransport`, Tail-Row Wave Ordering, Hotset v2 Water-Filling, and Prefill Lookahead
- **OS-Page-Aligned `F_NOCACHE` `PreadTransport` (`crates/metal/src/io.rs`):**
  - Query `page_size = darwin_vm::os_page_size()` via `sysconf(_SC_PAGESIZE)` at open (never hardcode `16384`).
  - Enforce pairwise destination disjointness (`(dst_addr, dst_addr + byte_len)`) in `validate_batch_ops` (returning `Err(IoError::InvalidConfig(_))` on any overlapping buffer or sub-slice destination before worker fan-out).
  - Take the zero-copy direct `pread` path only when `file_offset % page_size == 0 && dst_addr % page_size == 0 && byte_len % page_size == 0`; route unaligned spans and non-page-multiple `.safetensors` EOF tails through per-worker exclusively owned `512 KiB` (`32 × page_size`, `4 × 512 KiB = 2 MiB` total) `darwin_vm::reserve_anonymous` L2-resident scratch buffers across a bounded 4-thread `PreadWorkerPool` (looping `FileExt::read_at` to `aligned_end.min(file_len) - aligned_start`, coalescing adjacent/overlapping pages sorted by `(shard_index, file_offset)`, passing raw `(dst_addr, len)` with `catch_unwind`, and unconditionally joining all batch workers before returning).
- **Zero-Copy `FinalPrefillChunk` Tail-Row Wave Ordering (`crates/models/blocks/src/moe_cache.rs`):**
  - Add `StepPhase::{DecodeOrVerify, IntermediatePrefillScan, FinalPrefillChunk}` to `MoeLayerCache::plan_step_waves_with_phase`. Keep `is_scan = true` on both prefill phases so `SlotTier::Protected` decode experts are never evicted.
  - On `FinalPrefillChunk`, compute the geometry-derived tail window `W_tail = min(num_tokens, max(1, floor(U_prob / k_l)))` (where `U_prob = slot_count - protected_count`) and order misses ascending by `(used_in_last_W_tail_rows, chunk_occurrence_count, last_token_pos)` so prompt-tail and high-frequency experts land in the final sub-wave and stay resident in `Probation` for decode Token 1 with `0` extra NVMe reads and `0` extra memory.
- **Concave Marginal-Miss-Bytes Slot Allocation (`ExpertHotsetProfile` v2):**
  - Bump `EXPERT_HOTSET_VERSION = 2` (backward-compatible with `v1`), persisting `sorted_mass: Vec<f32>` (full `E_l`-length sorted activation probabilities `pi_{l,(r)}` from `MoeLayerCache::expert_scores`) in `LayerHotset`.
  - Implement `distribute_layer_slots_with_hotset` using a `BinaryHeap` max-heap over marginal NVMe savings per UMA byte `g_l(S_l) = v_l * pi_{l,(S_l + 1)}` (`O(L + S_total log L)`). Degrades identically to visit-weighted proportional water-filling when no v2 profile is present.
- **`L -> L+1` Prefill Post-Norm / Post-mHC Router Lookahead & Retired-Slot Overlap:**
  - Allocate dedicated untracked lookahead scratch buffers in `MoeStreamWorkspace` (`lookahead_logits`, `lookahead_topk_ids`, `lookahead_topk_weights`) so Layer `l`'s live `topk_ids`, `topk_weights`, and staged FP16/MXU activations are never clobbered.
  - During streamed prefill chunks (`batch > MAX_MOE_INDIRECT_GEMV_TOKENS`, `!is_pread`, `!caches[next_pool_idx].is_fully_resident()`, `next_pool_idx != curr_pool_idx`, and `GENIE_MOE_PREFILL_LOOKAHEAD != 0`), resolve `(next_model_layer, next_pool_idx)` from the real layer schedule (`schedule.physical_layer(visit_idx + 1)` on `Inkling2`, next `Moe` layer past `first_k_dense_replace` on `MiniCPM5`, `layer_idx + 1` on `Qwen4`/`Clover`), and encode one lightweight `[T, E_{next}]` projection from Layer `l`'s already-normalized `ws.mixed` / `ws.mlp_normed` using the target layer's exact `(router_weight, router_bias / e_score_correction_bias, scoring_kind, norm_topk_prob)` inside Layer `l`'s router flush (`0` extra GPU syncs).
  - Advance `caches[next_pool_idx].advance_completed_epoch(pool.fence().completed_epoch())` right after Layer `l`'s router flush, cap prefetch depth by the hardware compute-to-NVMe shadow `K_prefetch = min(U_unpinned_prob, floor(t_gpu_ewma * BW_NVMe / b_{next}))`, and claim only free/unpinned `Probation` (`freq = 0`) slots via `MoeLayerCache::claim_lookahead_probation` stamping `last_touch = 0` (so false-positive predictions are reclaimed first while true hits refresh `last_touch` in `touch_hit`). Issue one async `MetalIoTransport::submit_batch` while Layer `l`'s grouped GEMM runs; unconditionally drain `pending_prefetch` both at entry to `next_pool_idx` and in the mid-forward error/drop cleanup path, rolling back `caches[next_pool_idx]` metadata on `IoError`.
  - Pass `IoWaitFence` directly to `MetalIoTransport::submit_batch` for multi-wave hardware-fenced pipelining, and upgrade `clover` ([crates/models/clover/src/model.rs](../crates/models/clover/src/model.rs)) from blocking `load_batch_sync` to async Wave-0 || Wave-1 overlap.
- **Acceptance criteria:**
  - `PreadTransport` passes unaligned boundary tests (`file_offset = page_size - 7`, `byte_len = 2 * page_size + 19`, non-page-multiple EOF tail, truncated shard negative control) and holds post-warmup `phys_footprint` growth within `<= 64 MiB` across `>= 4×` pool capacity of cold expert streaming (zero linear UBC accumulation).
  - `ExpertHotsetProfile` v2 rejects mismatched `weights_digest`, `NaN`/negative/`inf` `sorted_mass`, out-of-range `expert_id`, duplicate layers, and `> 64 MiB` files fail-open (returning `None`, zero panics).
  - `FinalPrefillChunk` unit tests verify tail-row experts remain resident after multi-wave cold prefill without evicting `Protected` slots; `L -> L+1` lookahead fault-injection tests verify clean metadata rollback and `0` leaked pins on `IoError`.
  - Living Metal KB ([moe_grouped_gemm_and_tiering.md](../.agents/skills/genie-metal-kernels-overview/references/common/moe_grouped_gemm_and_tiering.md)) is updated with `[MEASURED]` Apple10 (M5 Max) and Apple8 (M2 Ultra) tables and explicit `## Gotchas & Refutations` entries for rejected lossy/SIMT techniques.

### Notes / Constraints / Caveats

- **No new external crates.** All VM (`darwin_vm::os_page_size`, `reserve_anonymous`), Metal I/O (`MTLIOCommandQueue`, `MTLIOFileHandle`, `MTLSharedEvent`), and JSON hotset serialization dependencies already exist in the workspace.
- **Strict crate layering and `unsafe` confinement.** `crates/metal` must never depend on `crates/models/blocks`. `crates/models/blocks`, `crates/models/qwen4` (outside `mmap.rs`), `crates/engine`, and `crates/genie` remain `#![forbid(unsafe_code)]`.
- **Two-tier blast-radius isolation ([AGENTS.md](../AGENTS.md)).** Keep `MoeLayerSlotPool` (`SplitAffine`/`SplitBf16`), `PreadTransport` page alignment, and `encode_moe_*_w13_wave` strictly shape-generic and model-agnostic inside `crates/metal`, with zero edits to tuned `FullResident` inner loops. Keep Qwen4-specific `G128 -> G64` normalization, `mHC` FP32 `mixed` handling, `PLE` accounting, and `DFlash2`/`Clef-2` glue inside `crates/models/qwen4` and `crates/engine`.
- **Lockstep `supports_expert_streaming()` gating.** Only add a `ModelArchitecture` variant (e.g., `MiniCpm5Moe` in Phase 2) to `ModelArchitecture::supports_expert_streaming()` in the same change that wires its `MoeSlotPool` runtime backend so `genie plan` and runtime `open()` never disagree.
- **Keep-alive interaction.** Demand-paged `MoeLayerSlotPool` buffers created with `include_in_residency = false` must be skipped by `KeepAliveController::run_tick` (`crates/metal/src/nn/keepalive.rs`) as well as the unattached `MTLResidencySet` loop so unpopulated slots are never eagerly faulted; upon verified in-place promotion to `FullResident`, call `Device::include_residency_buffer` on Layer `l`'s pool buffers so promoted weights remain wired across idle gaps.

### Boundaries

- **Always:**
  - Enforce 100.0% lossless exact routing and greedy/decision parity across all residency modes, precisions, and cache sizes (`FullResident`, promoted Identity-Slot, `50%`, `25%`, and `slots == top_k`).
  - Keep `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) as the sole opt-out flag (`ForceResident`) and preserve `GENIE_EXPERT_CACHE_BYTES` (`CappedBytes`).
  - Verify `io_submission.wait_until_completed()` (`MTLIOStatus::Complete`) on host before committing any GPU wave reading those slots, and drain + release all layer pins on mid-forward `Err`.
  - Keep `crates/metal` model-agnostic and free of model brand names or magic ratio constants.
- **Ask first:**
  - Before adding any new public CLI flag or renaming `--no-expert-streaming`.
  - Before changing the `3/5` (`60%`) macOS anonymous VM compressor ceiling or `B_os` reserve formula in `HostProfile`.
- **Never:**
  - Never introduce lossy router logit bonuses (`TURBO_BETA`), miss-dropping (`_turbo_map`), 1-token stale expert publication, or approximate 2-bit output heads.
  - Never eagerly read cold routed-expert bytes from NVMe during `open()` under default `Auto` residency.
  - Never regress `--no-expert-streaming` `FullResident` throughput beyond the `<= 1.0%` noise floor.

### Risks and Mitigations

- **Default 250 ms `KeepAliveController::run_tick` eagerly faulting unpopulated anonymous VM (and unwired post-promotion pools)** → Filter `exclude_from_residency` inside `keepalive::run_tick`, add `Device::include_residency_buffer`, and invoke `pool[l].include_in_residency(&device)` at verified `FullResident` promotion.
- **100%-hit `M == 1` shared-expert piggyback overwriting remapped `slot_ids` or reading stale `grouped_weights[top_k]`** → Use `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1` writing exact `top_k + 1` planner metadata into `StorageModeShared` `ws` from CPU (skipping `moe_plan_indirect_gemv` GPU launch, 0 new `.metal` shaders).
- **Dead-tail trap, async DMA race, or `seed_probation` permutation corruption in Identity-Slot Mode** → Enforce `dst_slot == expert_id` across every slot-claiming path (`seed_probation`, lookahead, tail completion); trigger single-wave tail completion when `E_l - (resident_count + wave_misses) <= k_l`; flip `promoted_resident = true` only after `wait_until_completed() == Ok(())` + CPU `G128 -> G64` normalization for all piggybacked experts + `include_in_residency`; gate 1-step async GPU lookahead dynamically on `is_fully_promoted_resident()`.
- **4-worker `PreadTransport` slice aliasing UB, concurrent scratch races, or non-page-multiple EOF `UnexpectedEof`** → Validate pairwise destination disjointness in `validate_batch_ops`, give each of the 4 persistent workers an exclusively owned `512 KiB` `reserve_anonymous` scratch buffer with unconditional batch join + `catch_unwind`, loop `read_at` to `aligned_end.min(file_len) - aligned_start`, and keep `is_pread` GPU-commit-first ordering.
- **Mid-forward `IoError` breaking `Qwen4` `HostStepTicket::finish()` or desynchronizing `gdn.conv_slot`** → Add interior-mutable `Encoder::flush_and_wait(&self)` (preserving `host_step_committed`), open non-promoted encoders with `device.encode_plain()`, and wrap streamed forwards in an RAII cleanup guard draining GPU + `pending_prefetch` + releasing all pins.
- **Stale `RawBf16` activation in Qwen4 `mHC` during multi-wave execution** → Force `mlp_hyper_connection` to materialize FP32 `self.scratch.mixed` whenever `!layer.is_promoted_resident()`, matching the proven `mlp_only_needs_f16 = false` invariant in `inkling2`.
- **`G128 -> G64` metadata mismatch or planner/runtime byte divergence on Qwen4/MiniCPM5 checkpoints** → Compute `ModelProfile` `routed_expert_weight_bytes` using post-normalization `G64` `BF16` GPU slot geometry matching `MoeSlotPrecision::bytes_per_expert()`; stream packed `U32` words directly via `MTLIOCommandQueue` and expand only the missed expert's `8–32 KiB` raw scales/biases lazily on CPU (`0` startup scan, bit-identical metadata).
- **`L -> L+1` lookahead clobbering live `topk_weights`, mispredicting across `first_k_dense_replace`/`LoopSchedule`, or starving on stale `completed_epoch`** → Use dedicated `MoeStreamWorkspace` lookahead buffers, match target layer's exact router scoring/bias & schedule index, advance `caches[next_pool_idx].completed_epoch` before claiming `Probation` (`freq = 0`, `last_touch = 0`) slots, and unconditionally drain `pending_prefetch` on error.
- **Multi-model `ModelManager` dropping co-residency caps before `open()` or breaching `60%` anonymous VM ceiling** → Pass `PrepareContext { max_loaded_models, attached_model_count }` to `ModelLoader::prepare`, compute `min(B_safe, B_anon_ceil) / N_eff`, propagate `EngineOpenOptions::auto_expert_pool_cap_bytes` into `plan_moe_residency`, and align `ModelManagerConfig.uma_budget_bytes` to `host.safe_budget_bytes()`.

## Design Details

### Commands

**Execution environment:** Local Apple Silicon macOS host (primary target: Apple10 M5 Max, 64 GiB UMA, Metal 4) for Rust compilation, `MTL_DEBUG_LAYER=1` validation, `make verify`, real-checkpoint parity, `phys_footprint` UBC leak gates, and throughput benchmarks; optional remote Apple8 M2 Ultra (192 GiB UMA, Metal 3) over SSH for cross-family verification and large-UMA benchmarks.

```sh
# Workspace formatting, clippy, metallib zero-warning check, and spec linter
make lint
python3 hack/lib/verify-specs.py

# Frontier 1 — Pure-Rust planner/cache and Metal IO / demand-paged SplitAffine pool
cargo test -p blocks
MTL_DEBUG_LAYER=1 cargo test -p metal --lib io::tests
MTL_DEBUG_LAYER=1 cargo test -p metal --lib moe_pool
cargo test -p metal --test test_inkling2_kernels

# Frontier 2 — Streamed MoE model backends (Qwen4, MiniCPM5, Clover, Inkling2, Hy4-Flash)
MTL_DEBUG_LAYER=1 cargo test -p qwen4
MTL_DEBUG_LAYER=1 cargo test -p minicpm5
MTL_DEBUG_LAYER=1 cargo test -p clover
MTL_DEBUG_LAYER=1 cargo test -p inkling2
MTL_DEBUG_LAYER=1 cargo test -p hy4_flash

# Frontier 3 — Engine residents, hotset v2, unified planner, co-residency, and CLI
cargo test -p engine
cargo test -p genie

# Full workspace tests, release build, and shipped Metal kernel + negative-control gates
make test
make build
make verify
make verify negative-control moe_matrix
make verify negative-control moe_e512_clamped
make verify roofline
make verify roofline-negative-control

# Qwen4-35B-A3B default-lazy vs --no-expert-streaming parity & bounded-cap stress
target/release/genie plan --model <qwen4-dir>
target/release/genie generate --model <qwen4-dir> --prompt "Explain Metal 4 TensorOps:" --max-tokens 64
GENIE_EXPERT_CACHE_BYTES=1G target/release/genie generate --model <qwen4-dir> --prompt "Explain Metal 4 TensorOps:" --max-tokens 64
GENIE_IO_TRANSPORT=pread GENIE_EXPERT_CACHE_BYTES=1G target/release/genie generate --model <qwen4-dir> --prompt "Explain Metal 4 TensorOps:" --max-tokens 64
target/release/genie generate --no-expert-streaming --model <qwen4-dir> --prompt "Explain Metal 4 TensorOps:" --max-tokens 64

# Zero-regression FullResident & promoted Identity-Slot benchmarks (Apple10 M5 Max / Apple8 M2 Ultra)
python3 tools/bench/run.py --model qwen4-35b-a3b --engines genie --speculative-mode both --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off --genie-kv-format bf16 --no-update --skip-build --align-concurrency --force-drafter
```

### Project Structure

```text
crates/models/blocks/src/
  moe_cache.rs                     # Context-first bounds (B_moe_min, B_moe_sustain), Identity-Slot mode + tail completion,
                                   # StepPhase::FinalPrefillChunk tail-row wave ordering, ExpertHotsetProfile v2 concave water-filling
crates/metal/src/
  io.rs                            # os_page_size-aligned F_NOCACHE PreadTransport staging, span coalescing, 4-worker pool, bytes_read telemetry
  kv_pool.rs                       # Shared darwin_vm::os_page_size / reserve_anonymous demand-paged helpers (reused by moe_pool & io)
  nn/moe_pool.rs                   # Demand-paged MoeLayerSlotPool (include_in_residency = false), MoePoolStorage::{SplitAffine, SplitBf16}
  nn/moe.rs                        # encode_moe_indirect_gemv_w13_wave & encode_moe_bucketed_gemm_w13_wave (0 new .metal shaders)
crates/models/qwen4/src/
  weights.rs                       # Qwen4Weights::build_expert_disk_index (SwitchMlp, FusedGateUp, PerExpert), lazy G128->G64 metadata
  model.rs                         # Streamed Qwen4ExpertsBackend, in-place FullResident promotion, Wave-0+shared || Wave-1 MTLIO,
                                   # L->L+1 prefill lookahead, mHC FP32 mixed invariant, DFlash2 & Clef-2 compatibility
crates/models/qwen4/tests/
  parity.rs                        # FullResident vs Streamed (100% promoted, 50%, 25%, slots == top_k), G128->G64, DFlash2 parity
crates/models/clover/src/
  model.rs                         # Upgrade synchronous load_batch_sync path to SplitAffine + async Wave-0 || Wave-1 MTLIO overlap
crates/models/minicpm5/src/
  weights.rs, model.rs             # SplitAffine/SplitBf16/SplitF32 MoeSlotPool + MoeLayerCache + in-place FullResident promotion
crates/engine/src/
  qwen4_resident.rs                # Wire ExpertResidencyPolicy, MemoryGate gpu_total(), StartupEntryLog, ExpertHotsetTracker v2
  clef_resident.rs                 # Thread EngineOpenOptions::expert_residency into ClefEngine + Decision parity
  clover_resident.rs               # Wire ExpertHotsetTracker v2 cold-tier persistence parity
  minicpm5_resident.rs             # Wire ExpertResidencyPolicy, StartupEntryLog, ExpertHotsetTracker v2
  tests/clef_decision.rs           # Clef-2 streamed vs FullResident decision & 3-track prefix-cache parity tests
crates/genie/src/
  planner.rs                       # Unified Context-First Default-Lazy solver, Qwen4Moe weight split & supports_expert_streaming()
  main.rs                          # Align resolve_auto_context / effective_moe_weight_bytes with planner.rs; keep --no-expert-streaming
  registry.rs                      # ModelManager co-residency expert-pool cap for MaxLoadedModels >= 2
.agents/skills/genie-metal-kernels-overview/references/common/
  moe_grouped_gemm_and_tiering.md  # Back-propagate [MEASURED] Apple10 & Apple8 SplitAffine, PreadTransport, lookahead, hotset v2 & refutations
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust and Metal conventions (`UpperCamelCase` acronyms: `Moe`, `Uma`, `Io`, `Gpu`, `Ple`, `Mhc`; `<Subject>Error` error types; model-agnostic `crates/metal` types and kernel helpers; compiler-derived `size_of::<T>()` layouts).

Core model-agnostic additions:

```rust
/// Execution phase supplied to [`MoeLayerCache::plan_step_waves_with_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPhase {
    /// Decode or speculative verify step: promotes hits into `Protected` tier.
    DecodeOrVerify,
    /// Non-final prefill chunk (or prefill-only `ModelKind::Decision`): scan-resistant,
    /// never promotes out of `Probation`.
    IntermediatePrefillScan,
    /// Final prefill chunk before generation: scan-resistant against `Protected`,
    /// orders misses so prompt-tail experts execute last and remain resident for Token 1.
    FinalPrefillChunk,
}

/// Physical storage layout for per-layer `w13` expert slots in [`MoeLayerSlotPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeW13Layout {
    /// Row-interleaved `[slots, 2 * intermediate_size, hidden_size]` (`inkling2`, `hy4_flash`).
    Interleaved,
    /// Separate contiguous `gate` and `up` `[slots, intermediate_size, hidden_size]` buffers
    /// (`qwen4`, `clover`, `minicpm5`, zero split-interleave staging).
    Split,
}
```

### Implementation Plan

Five execution frontiers with strictly disjoint `Owns:` globs inside every concurrent frontier (`Frontier 1: T1 || T2` -> `Frontier 2: T3 || T4 || T5` -> `Frontier 3: T6` -> `Frontier 4: T7` -> `Frontier 5: T8`). Every task keeps `cargo clippy --workspace --all-targets -- -D warnings` green and leaves existing `FullResident` fast paths intact.

#### Frontier 1 — Pure-Rust Policy & Metal Runtime Foundations (`T1 || T2`)

- [x] **T1 · Pure-Rust Context-First Policy, Identity-Slot Promotion, Tail-Row Ordering & Hotset v2**
      Blocked by: None
      Owns: `crates/models/blocks/**`
      Gate: review
      Acceptance: Extend `crates/models/blocks/src/moe_cache.rs` (keeping `#![forbid(unsafe_code)]`) with geometry-derived physical bounds helpers (`B_moe_min`, coupon-collector `B_moe_sustain` for `W_step` across `Decision` / speculative / non-speculative generation, empirical hotset mass-knee override, `60%` `B_anon_ceil`, and `min(B_safe, B_anon_ceil) / N_eff` multi-model co-residency cap inputs) and update `UmaResidencyInputs` (including `auto_expert_pool_cap_bytes: Option<usize>`) / `plan_moe_residency` so `ExpertResidencyPolicy::Auto` sizes default-lazy `Streamed` pools from post-context safe headroom with zero magic ratios while `ForceResident` retains `FullResident`. Add Identity-Slot Mode (`identity_mode = slot_count == num_experts`, enforcing `dst_slot = expert_id` across `plan_step_waves_with_phase`, `seed_probation`, lookahead claim, and tail completion; eviction disabled; single-wave tail completion when `num_experts - (resident_count + wave_misses) <= top_k`; rollback helper for unverified loads on `IoError`) to `MoeLayerCache`. Add `claim_lookahead_probation(&mut self, expert_ids: &[u32], limit: usize)` claiming only free/unpinned `Probation` (`freq = 0`) slots with `last_touch = 0` plus rollback state. Add `StepPhase::{DecodeOrVerify, IntermediatePrefillScan, FinalPrefillChunk}` and `MoeLayerCache::plan_step_waves_with_phase` with zero-copy tail-row wave ordering (`W_tail = min(num_tokens, max(1, floor(U_prob / top_k)))`) preserving `Protected` scan resistance. Bump `EXPERT_HOTSET_VERSION = 2` (dropping `Eq` while keeping `PartialEq` + `#[serde(default)]` for v1 JSON backward compatibility), persist `sorted_mass: Vec<f32>` in `LayerHotset`, implement `distribute_layer_slots_with_hotset` using a `BinaryHeap` concave marginal-miss-bytes (`v_l * pi_{l,(S_l + 1)}`) water-filling allocator, and enforce fail-open validation rejecting `NaN`/negative/`inf`/unsorted `sorted_mass`, digest/geometry mismatch, duplicate layers, out-of-range `expert_id`, and `> 64 MiB` files. Export all new public symbols cleanly from `crates/models/blocks/src/lib.rs` with deterministic unit tests covering every boundary, Identity-Slot `seed_probation` invariant, lookahead `last_touch = 0` eviction, and negative control.
      Verify: `cargo test -p blocks`

- [x] **T2 · OS-Page-Aligned `PreadTransport`, Demand-Paged Split-`w13` `MoeLayerSlotPool`, Keep-Alive Fix & Wave Dispatch**
      Blocked by: None
      Owns: `crates/metal/**`
      Gate: review
      Acceptance: Lift `darwin_vm` (`os_page_size` via `sysconf(_SC_PAGESIZE)`, `reserve_anonymous`, `unmap_anonymous`, `allocate_demand_paged_buffer`) into a shared `pub(crate)` module reused by `kv_pool.rs`, `io.rs`, and `nn/moe_pool.rs`. Fix `KeepAliveController::run_tick` (`crates/metal/src/nn/keepalive.rs`) to skip entries with `exclude_from_residency == true`, and add `Device::include_residency_buffer(&self, buffer: &Buffer)` so promoted pools re-enter keep-alive and `MTLResidencySet`. Add interior-mutable `Encoder::flush_and_wait(&self) -> Result<(), GpuError>` in `crates/metal/src/nn.rs` (safe inside `host_step_beside` without breaking `HostStepTicket::finish()`). Upgrade `PreadTransport` (`crates/metal/src/io.rs`) with pairwise destination-disjointness validation in `validate_batch_ops`, per-worker exclusively owned `512 KiB` (`32 × os_page_size()`) `reserve_anonymous` scratch across a bounded 4-worker `PreadWorkerPool` (unconditional batch join + `catch_unwind`), zero-copy only when `(file_offset, dst_addr, byte_len)` are all `page_size`-aligned, EOF-clamped `FileExt::read_at` loop for non-page-multiple tails, `(shard_index, file_offset)` page coalescing, and `total_bytes_read(&self) -> u64` telemetry across `ExpertIoTransport`. Back `MoeLayerSlotPool` (`crates/metal/src/nn/moe_pool.rs`) with demand-paged anonymous VM (`include_in_residency = false`), add `MoeW13Layout::{Interleaved, Split}`, `MoePoolStorage::{SplitAffine, SplitBf16, SplitF32}` (`shared_staging_bytes == 0`, strict `16`-byte stride validation without padding in `MoeSlotPrecision::validate()`), `include_in_residency(&device)`, and dedicated `MoeStreamWorkspace` lookahead scratch (`lookahead_logits`, `lookahead_topk_ids`, `lookahead_topk_weights`). Add `encode_moe_indirect_gemv_w13_wave`, `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1`, `encode_moe_bucketed_gemm_w13_wave`, `encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave`, and `encode_moe_bucketed_gemm_tensor_w4a8_w13_wave` in `crates/metal/src/nn/moe.rs` with **zero new `.metal` shaders** and zero edits to tuned `FullResident` inner loops. Pass `MTL_DEBUG_LAYER=1` tests covering `KeepAliveController` zero-fault demand-paged VM + `include_residency_buffer`, `MetalIoTransport` into unfaulted demand-paged VM, `PreadTransport` overlapping-destination rejection + 4-thread concurrent unaligned/EOF stress, `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1` poisoned-workspace parity, 16B dense stride rejection, single-wave bit-exact (`max_abs == 0.0`) and multi-wave FP64-reference parity across `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`/`BF16`/`F32` (`IndirectGemv`, `TensorF16`, `TensorW4A8`, `BucketedHmma`), and negative controls on `wave_slot_ids` / `wave_assign` bounds.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p metal --lib keepalive && MTL_DEBUG_LAYER=1 cargo test -p metal --lib io::tests && MTL_DEBUG_LAYER=1 cargo test -p metal --lib moe_pool && cargo test -p metal --test test_inkling2_kernels`

#### Frontier 2 — Parallel Model Backends (`T3 || T4 || T5`)

- [x] **T3 · `qwen4_moe` Disk-Span Index, Streamed Execution, In-Place Promotion & `L -> L+1` Prefill Lookahead**
      Blocked by: T1, T2
      Owns: `crates/models/qwen4/**`
      Gate: review
      Acceptance: Add `Qwen4Weights::build_expert_disk_index()` in `crates/models/qwen4/src/weights.rs` covering `MoeExpertLayout::{SwitchMlp, FusedGateUp, PerExpert}` across `Q4`/`Q5`/`Q6`/`Q8` (`G64` and `G128`, `scale_dtype ∈ {Bf16, F16, F32}`) and `BF16`, validating every span with `checked_add` against canonicalized shard lengths without reading expert payloads, and exposing exact post-normalization GPU slot `routed_expert_weight_bytes` and `non_expert_weight_bytes` (excluding `ple_disk_bytes`). Implement lazy on-miss `G128 -> G64` and `F16/F32 -> Bf16` metadata normalization (direct `MTLIOCommandQueue` DMA for packed `U32` words + `PreadTransport` raw `8–32 KiB` metadata expanded via `expand_g128_metadata_to_g64_bf16` / `cast_metadata_to_bf16`, applied to all piggybacked tail experts too). Wire `Qwen4RuntimeOptions::{expert_residency, auto_expert_pool_cap_bytes}` in `crates/models/qwen4/src/model.rs`: `ForceResident` leaves `Qwen4ExpertsBackend::Resident` untouched; `Auto` opens with `0` cold expert reads into a demand-paged native `SplitAffine`/`SplitBf16` `MoeSlotPool` + `MoeLayerCache` (`FinalPrefillChunk`, Identity-Slot tail completion + verified in-place `FullResident` promotion calling `include_in_residency`, and `is_fully_promoted_resident()`). Enforce `mHC` FP32 `self.scratch.mixed` materialization whenever `!promoted_resident`; account `PleGpuSlab` GPU bytes inside `fixed_non_expert_bytes` and preserve `schedule_next_chunk_ple_readahead`; execute 100%-hit `M == 1 && Q4G64 && moe_inter == shared_inter` via `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1`, and hit+miss steps using `Encoder::flush_and_wait` + `is_pread`-aware Wave-0 (+ shared expert) || Wave-1 `MTLIO` overlap (verifying `io_submission.wait_until_completed()` before Wave 1, single `encode_moe_combine_canonical` -> `encode_scalar_sigmoid_gate_add` -> `encode_hc_inject_and_rmsnorm`) with an RAII error-cleanup guard draining GPU, `pending_prefetch`, pins, and `fused_gdn_conv_flip_layers`. Add `L -> L+1` prefill post-mHC router lookahead using dedicated `MoeStreamWorkspace` scratch (`!is_pread`, `advance_completed_epoch`, `claim_lookahead_probation` `last_touch = 0`, `GENIE_MOE_PREFILL_LOOKAHEAD=0` opt-out, clean rollback on `IoError`), keep `DFlash2` `1sync` linear/tree verify (`forward_speculative_lanes_1sync_with`, `forward_speculative_lanes_1sync_tree_with`) and `Clef-2` `forward_prefill_post_hc_with_checkpoints_and_tail` pin-safe across rejections and errors, and expose `residency_plan()`, `is_fully_promoted_resident()`, `export_expert_hotset()`, and `prewarm_expert_hotset()`. Add synthetic GPU parity and fault-injection tests in `crates/models/qwen4/tests/parity.rs` covering all three layouts, `G128 -> G64` rare piggybacked tail promotion, `100%` promotion transition, `50%`, `25%`, `slots == top_k`, `Bf16`/`Int8` activations, `DFlash2` linear/tree, `Qwen4ChunkedSnapshot`, and Layer-5 `HostStepTicket` + `IoError` rollback.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p qwen4`

- [x] **T4 · `minicpm5_moe` Streamed Backend & In-Place Promotion**
      Blocked by: T1, T2
      Owns: `crates/models/minicpm5/**`
      Acceptance: Add `MiniCpm5Weights::build_expert_disk_index()` in `crates/models/minicpm5/src/weights.rs` across all five `ExpertLinear3d` variants (`StackedAffine`, `StackedBf16`, `StackedF32`, `UnstackedBf16`, `UnstackedF32`, with lazy on-miss `expand_affine_meta_to_g64_bf16` when `group_size == 128 || scale_dtype != Bf16`) reusing existing `non_expert_weight_bytes` / `routed_expert_weight_bytes` and validating every span with `checked_add` without reading payloads. Wire `MiniCpm5OpenOptions::expert_residency` in `crates/models/minicpm5/src/model.rs` onto native `SplitAffine`/`SplitBf16`/`SplitF32` `MoeSlotPool` + `MoeLayerCache` (`FinalPrefillChunk`, Identity-Slot tail completion + in-place `FullResident` promotion), keeping `ForceResident` zero-indirection and `Auto` cold-open at `0` expert bytes read. Execute 100%-hit `M == 1` steps through the existing `can_piggyback_moe_shared_q4_r1` fast path, overlap Wave-0 (+ shared expert) || Wave-1 `MTLIO` DMA (`io_submission.wait_until_completed()` before Wave 1), add `L -> L+1` prefill router lookahead (`GENIE_MOE_PREFILL_LOOKAHEAD=0` opt-out, `Probation` `freq = 0` slots only, clean rollback on `IoError`), report accurate streamed footprint in `resident_weight_bytes()`, and expose `residency_plan()`, `export_expert_hotset()`, and `prewarm_expert_hotset()`. Add GPU unit/parity tests verifying 100.0% greedy match across stacked/unstacked affine/`BF16`/`F32` layouts at `100%` (including promotion transition), `50%`, `25%`, and `slots == top_k`, plus mid-forward `IoError` pin cleanup.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p minicpm5`

- [x] **T5 · `clover_moe`, `inkling2_loop` & `hy4_flash` Alignment to Default-Lazy, `SplitAffine` & Async Overlap**
      Blocked by: T1, T2
      Owns: `crates/models/clover/**`, `crates/models/inkling2/**`, `crates/models/hy4_flash/**`
      Acceptance: Upgrade `crates/models/clover/src/{weights.rs,model.rs}` from blocking `load_batch_sync` + interleaved `MoeSplitStagingBuffer` to demand-paged native `SplitAffine` `MoeSlotPool` (`shared_staging_bytes == 0`), async Wave-0 (+ shared expert) || Wave-1 `MTLIO` overlap with direct `IoWaitFence` pipelining, `StepPhase::FinalPrefillChunk`, `L -> L+1` prefill lookahead (`GENIE_MOE_PREFILL_LOOKAHEAD=0` opt-out), Identity-Slot in-place `FullResident` promotion, and `export_expert_hotset()` / `prewarm_expert_hotset()` v2. Align `crates/models/inkling2/**` and `crates/models/hy4_flash/**` with Context-First default-lazy `UmaResidencyInputs` (`0` cold reads at `open()` without a persisted hotset), `StepPhase::FinalPrefillChunk`, Identity-Slot in-place `FullResident` promotion (restoring single-encoder decode + 1-step async GPU lookahead once all layers promote), direct `IoWaitFence` submission, and `ExpertHotsetProfile` v2 (`sorted_mass` concave slot distribution). Existing and new parity tests pass across all three crates (`100%` promoted, `50%`, `25%`, `slots == top_k`, and `IoError` rollback).
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p clover && MTL_DEBUG_LAYER=1 cargo test -p inkling2 && MTL_DEBUG_LAYER=1 cargo test -p hy4_flash`

#### Frontier 3 — Engine Residents & `ExpertHotsetTracker` v2 (`T6`)

- [x] **T6 · Engine Residents (`qwen4`, `clef`, `minicpm5`, `clover`, `inkling2`, `hy4_flash`) & `ExpertHotsetTracker` v2**
      Blocked by: T3, T4, T5
      Owns: `crates/engine/**`
      Acceptance: Thread `EngineOpenOptions::{expert_residency, auto_expert_pool_cap_bytes}` (`crates/engine/src/config.rs`) into `Qwen4ResidentEngine` (`crates/engine/src/qwen4_resident.rs`), `ClefEngine` (`crates/engine/src/clef_resident.rs`), `MiniCpm5ResidentEngine` (`crates/engine/src/minicpm5_resident.rs`), `CloverResidentEngine`, `InklingResidentEngine`, and `Hy4FlashResidentEngine`. Gate 1-step async GPU decode lookahead dynamically on `model.is_fully_promoted_resident()` so promoted Identity-Slot pools re-enable full async lookahead without risking CPU/GPU workspace races while unpromoted. Update `spec::MemoryGate` in `qwen4_resident.rs` to read live `model.resident_bytes().gpu_total()` so streamed `Qwen4-35B-A3B` admits `DFlash2` cleanly without false OOM refusals, and report accurate `ExpertResidencySummary::from_residency_plan(...)` in `StartupEntryLog` across `qwen4`, `clef`, and `minicpm5`. Wire `ExpertHotsetTracker` v2 cold-tier load/prewarm and periodic + shutdown atomic saves uniformly across `qwen4_resident.rs`, `clover_resident.rs`, `minicpm5_resident.rs`, `inkling_resident.rs`, and `hy4_flash_resident.rs` (keeping `expert_hotset = None` under `ForceResident` or when `cold_dir` is disabled). Add integration tests in `crates/engine/tests/clef_decision.rs` verifying 100.0% `Clef-2` `Decision` parity (`Noul`, `Choice`, `Score`, multimodal `GpuVisionSpan`, 3-track prefix cache reuse, `MemoryPageStore`, raw logits `max_abs <= 1e-4`, probabilities `max_abs <= 1e-5`) under streamed caps, and add `Qwen4` `DFlash2` `1sync` linear/tree streamed parity + hotset gating tests in `crates/engine/src/qwen4_resident.rs`.
      Verify: `cargo test -p engine`

#### Frontier 4 — Unified Context-First Planner, Co-Residency Cap & CLI (`T7`)

- [x] **T7 · Unified Context-First Default-Lazy Planner, Co-Residency Cap & CLI Wiring**
      Blocked by: T3, T4, T5, T6
      Owns: `crates/genie/**`, `docs/serve.md`, `README.md`
      Gate: review
      Acceptance: Add direct `blocks` dependency in `crates/genie/Cargo.toml` and unify `crates/genie/src/planner.rs` and `crates/genie/src/main.rs` (`resolve_auto_context`, `effective_moe_weight_bytes`) on one Context-First Default-Lazy two-phase solver using physical bounds (`B_moe_min`, coupon-collector `B_moe_sustain`, hotset v2 mass-knee, `60%` `B_anon_ceil`, `min(B_safe, B_anon_ceil) / N_eff` co-residency cap) with zero legacy hardcoded constants (`4 GiB`, `routed_expert / 2`, `1 GiB` floor). Add `ModelArchitecture::Qwen4Moe` and `ModelArchitecture::MiniCpm5Moe` to `ModelArchitecture::supports_expert_streaming()` and populate exact post-normalization GPU slot `routed_expert_weight_bytes` (matching `MoeSlotPrecision::bytes_per_expert()` for `G64`/`G128`/`F32` metadata) and `non_expert_weight_bytes` (including `joint_head_weight_bytes` for `Clef-2`, excluding `ple_disk_bytes`) in both `ModelProfile::from_local_dir` and `ModelProfile::from_remote_metadata` for `Qwen4Moe` and `MiniCpm5Moe`. Pass `PrepareContext { max_loaded_models, attached_model_count }` into `ModelLoader::prepare` (`crates/genie/src/registry.rs`), align `ModelManagerConfig.uma_budget_bytes` to `host.safe_budget_bytes()`, forward `RuntimePlan::expert_pool_budget_bytes` via `EngineOpenOptions::auto_expert_pool_cap_bytes` (from T6), and report the engine's actual post-open planned footprint in `LoadedModelHandle.estimated_uma_bytes`. Keep `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) as the sole opt-out flag (`ForceResident`) and preserve the `--no-expert-streaming` + `GENIE_EXPERT_CACHE_BYTES` CLI conflict error with no `--no-lazy` flag. Verify `genie plan`, `serve`, `start`, `attach`, and `generate` agree identically on `(context, kv_format, cached_state_format, concurrency, expert_pool_bytes)` (including `0`-byte delta on `Q4G128` `F32`-scale local vs remote fixtures). Update `docs/serve.md` and `README.md` with Context-First Default-Lazy sizing, `Qwen4`/`MiniCPM5` streaming, multi-model co-residency behavior, and `GENIE_MOE_PREFILL_LOOKAHEAD=0`.
      Verify: `cargo test -p genie`

#### Frontier 5 — Hardware Verification, UBC Leak / Fault-Injection Gates & Living Metal KB (`T8`)

- [x] **T8 · Hardware Verification, `slots == top_k` / UBC Leak / Fault-Injection Gates & Living KB Back-Propagation**
      Blocked by: T6, T7
      Owns: `tools/verify/**`, `.agents/skills/genie-metal-kernels-overview/**`, `specs/2026-12-22-moe-lazy-streaming-and-qwen4.md`
      Acceptance: Extend `tools/verify/src/kernels.rs` (under `moe_matrix` or an additive MoE streaming verify sub-check) to validate native `SplitAffine`/`SplitBf16` partial-wave `MoeLayerSlotPool` dispatch and negative-control rejection (`wave_slot_ids` / `wave_assign` perturbation). Pass full workspace gates (`make lint`, `make test`, `make build`, `make verify`, `make verify negative-control moe_matrix`, `make verify negative-control moe_e512_clamped`, `make verify roofline`, `make verify roofline-negative-control`, and `python3 hack/lib/verify-specs.py`). Execute real-checkpoint hardware validation on Apple10 M5 Max (and Apple8 M2 Ultra where available): (1) cold `open()` under default `Auto` in `< 1.0 s` with `0` cold routed-expert bytes read; (2) 100.0% greedy token parity on `Qwen4-35B-A3B` (`+dflash2` linear/tree, `bf16` & `int8`) and `MiniCPM5-15B-A2.5B`, and 100.0% decision parity on `Clef-2`, across `FullResident` vs `Auto` promoted, `50%`, `25%`, and `slots == top_k`; (3) `task_vm_info` `phys_footprint` UBC leak test holding post-warmup growth `<= 64 MiB` across `>= 4×` pool capacity of cold `PreadTransport` streaming; (4) `--max-loaded-models 2` co-residency verification without eviction cascade; and (5) `tools/bench/run.py` zero-regression benchmark confirming promoted Identity-Slot steady state and `--no-expert-streaming` remain within `<= 1.0%` (`<= 0.5%` target). Back-propagate `[MEASURED]` Apple10/Apple8 tables (native `SplitAffine` pool, page-aligned `PreadTransport` vs `MTLIOCommandQueue`, `L -> L+1` lookahead, `FinalPrefillChunk`, Hotset v2) and `## Gotchas & Refutations` (rejected lossy routing/miss-dropping, 2-bit head, static slot plans, SIMT down+reduce, with re-evaluation triggers) into `.agents/skills/genie-metal-kernels-overview/references/common/moe_grouped_gemm_and_tiering.md`, and mark completed checkboxes in `specs/2026-12-22-moe-lazy-streaming-and-qwen4.md`.
      Verify: `make lint && make test && make build && make verify && make verify negative-control moe_matrix && make verify negative-control moe_e512_clamped`

### Test Plan

- [x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Record pre-change baseline `FullResident` Apple10 M5 Max metrics via `tools/bench/run.py` on `Qwen4-35B-A3B` (`bf16`, plain + `+dflash2` at `c = 1, 2, 4, 8`, prefill 2048) and `Clef-2` (`Decision` latency and golden decision fixtures) before landing T3–T7 so zero-regression deltas (`<= 1.0%`) are measured against an exact baseline.
- Confirm `make verify`, `make verify negative-control moe_matrix`, and `make verify negative-control moe_e512_clamped` pass on the baseline checkout (`9276675c`) before editing `crates/metal/**`.

#### Unit tests
- `crates/models/blocks` (`cargo test -p blocks`): Context-First physical bounds (`B_moe_min`, coupon-collector `B_moe_sustain` for `W_step ∈ {1, concurrency, MAX_SPEC_WIDTH}`, hotset mass-knee override, `60%` `B_anon_ceil`, multi-model `N >= 2` co-residency cap); Identity-Slot Mode (`slot_count == E_l`, eviction disabled, `E_l - resident_count <= k_l` tail completion, `is_fully_resident()`); `StepPhase::FinalPrefillChunk` tail-row wave ordering verifying prompt-tail experts stay resident in `Probation` without evicting `Protected` decode slots; `ExpertHotsetProfile` v2 (`sorted_mass`, v1 backward compatibility, `distribute_layer_slots_with_hotset` `BinaryHeap` concave water-filling vs uniform fallback) and fail-open negative controls (`NaN`/negative/`inf`, mismatched `weights_digest`, duplicate layers, out-of-range `expert_id`, `> 64 MiB` file).
- `crates/metal` (`MTL_DEBUG_LAYER=1 cargo test -p metal --lib io::tests && MTL_DEBUG_LAYER=1 cargo test -p metal --lib moe_pool && cargo test -p metal --test test_inkling2_kernels`): `PreadTransport` `os_page_size()` alignment (`file_offset = page_size - 7`, `byte_len = 2 * page_size + 19`, non-page-multiple EOF tail, coalesced adjacent/overlapping spans, 4-worker pool concurrency, truncated shard negative control) and `total_bytes_read()` telemetry; demand-paged `MoeLayerSlotPool` (`include_in_residency = false`, `shared_staging_bytes == 0`, `16`-byte aligned `dst_offset` on `file_offset % 16 != 0`); `SplitAffine`/`SplitBf16`/`SplitF32` single-wave bit-exact (`max_abs == 0.0`) and multi-wave FP64 CPU-oracle parity across `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`/`BF16`/`F32` (`M ∈ {1, 2, 7, 16, 64, 513}`) within `max_abs <= 1e-4` (`FP32`) / `rel_l2 <= 1e-3, cos_sim >= 0.9999` (`BF16`) plus `wave_slot_ids` / `wave_assign` negative controls.
- `crates/models/qwen4` (`MTL_DEBUG_LAYER=1 cargo test -p qwen4`): `Qwen4Weights::build_expert_disk_index` across `SwitchMlp`, `FusedGateUp`, `PerExpert` (`Q4`/`Q5`/`Q6`/`Q8` `G64`/`G128`, `scale_dtype ∈ {Bf16, F16, F32}`, `BF16`, cross-shard unaligned offsets, `checked_add` truncated-shard rejection, `0` expert bytes read at `open()`); lazy `G128 -> G64` and `F16/F32 -> Bf16` metadata bit-identity vs eager load; `mHC` FP32 `self.scratch.mixed` invariant; 100%-hit `hw_p4_shared_r1` and Wave-0+shared || Wave-1 `MTLIO` parity; Identity-Slot promotion transition bit-exact parity; `L -> L+1` prefill lookahead (enabled vs `GENIE_MOE_PREFILL_LOOKAHEAD=0`, `Protected` preservation, `IoError` rollback); `slots == top_k`, `25%`, `50%` caps and mid-forward `IoError` zero-pin-leak recovery.
- `crates/models/minicpm5` (`MTL_DEBUG_LAYER=1 cargo test -p minicpm5`): `MiniCpm5Weights::build_expert_disk_index` across all five `ExpertLinear3d` layouts (`StackedAffine`, `StackedBf16`, `StackedF32`, `UnstackedBf16`, `UnstackedF32`) and truncated-shard rejection; `SplitAffine`/`SplitBf16`/`SplitF32` streamed vs `FullResident` parity (`100%` promoted, `50%`, `25%`, `slots == top_k`), 100%-hit `can_piggyback_moe_shared_q4_r1` fast path, `L -> L+1` lookahead, and `IoError` pin cleanup.
- `crates/models/clover`, `crates/models/inkling2`, `crates/models/hy4_flash` (`MTL_DEBUG_LAYER=1 cargo test -p clover -p inkling2 -p hy4_flash`): `clover` native `SplitAffine` (`0` staging bytes) + async Wave-0 || Wave-1 `MTLIO` parity replacing `load_batch_sync`; `StepPhase::FinalPrefillChunk`, Identity-Slot promotion transition, `IoWaitFence` pipelining, and `ExpertHotsetProfile` v2 parity across all three crates.
- `crates/engine` (`cargo test -p engine`): `EngineOpenOptions::expert_residency` propagation into `qwen4_resident`, `clef_resident`, and `minicpm5_resident`; `spec::MemoryGate` using `model.resident_bytes().gpu_total()`; `StartupEntryLog` formatting (`resident` vs `streamed`); `ExpertHotsetTracker` v2 atomic save, fail-open load, and `ForceResident` / `cold_dir = None` gating across all five MoE residents.
- `crates/genie` (`cargo test -p genie`): Context-First Default-Lazy two-phase solver across 16/24/32/64/192 GiB `HostProfile` fixtures (`Qwen4Moe`, `MiniCpm5Moe`, `CloverMoe`, `Inkling2Loop`, `Hy4Flash`, `Clef-2`); exact `ModelProfile::from_local_dir` and `from_remote_metadata` weight splits for `Qwen4Moe` (`+joint_head`, `-ple_disk`) and `MiniCpm5Moe`; identical output across `planner.rs` and `main.rs`; `ModelManager` `MaxLoadedModels::Fixed(2)` / `Auto` co-residency cap enforcement; `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) and `GENIE_EXPERT_CACHE_BYTES` conflict rejection; absence of `--no-lazy`.

#### Integration tests
- Shipped Metal kernel verification & negative-control suites (`make verify && make verify negative-control moe_matrix && make verify negative-control moe_e512_clamped && make verify roofline && make verify roofline-negative-control`): prove all shipped Metal kernels plus split-`w13` partial-wave `MoeLayerSlotPool` dispatch pass and perturbed negative controls are rejected.
- `Qwen4` speculative & prefix-cache integration (`crates/models/qwen4/tests/parity.rs`, `crates/engine/src/qwen4_resident.rs`): verify `DFlash2` `1sync` linear and branching-tree verify (`M = 2..16`), `Qwen4ChunkedSnapshot` / `ColdTier` prefix restore, `PleGpuSlab` + `schedule_next_chunk_ple_readahead`, and `0` leaked slot pins after rejected drafts or mid-forward `IoError`.
- `Clef-2` decision integration (`crates/engine/tests/clef_decision.rs`): verify streamed vs `FullResident` `Noul`, `Choice`, and `Score` decisions (including multimodal `GpuVisionSpan`, 3-track `QSA` + `GDN` + `PLE` prefix reuse, and `MemoryPageStore`) match 100.0% on decisions with raw logits `max_abs <= 1e-4` and probabilities `max_abs <= 1e-5`.
- Multi-model `ModelManager` co-residency integration (`crates/genie/src/registry.rs`): load two MoE entries under `--max-loaded-models 2` and verify Phase-2 co-residency caps keep both models resident without triggering an eviction cascade.
- Fault-injection integration (`crates/metal/src/io.rs`, `crates/models/{qwen4,minicpm5,clover}/src/model.rs`): inject truncated-shard / `MTLIOStatus::Error` during Wave 1 and `L -> L+1` lookahead prefetch, verifying zero `MTLSharedEvent` watchdog deadlocks, clean `caches[l + 1]` metadata rollback, and `pinned_slot_count() == 0` after error return.

#### e2e tests
- **Cold wake & zero-read gate (Apple10 M5 Max):** Open `Qwen4-35B-A3B` Q4G64 under default `Auto` (without `expert-hotset.json`) and confirm `< 1.0 s` open latency, `transport.total_bytes_read() == 0`, and `resident_count() == 0` across all 40 layers.
- **100.0% exactness & `slots == top_k` stress (Apple10 M5 Max & Apple8 M2 Ultra):** Run `genie generate` and `genie serve` on real `Qwen4-35B-A3B` (`+dflash2`, `bf16` and `int8`), `Clef-2`, and `MiniCPM5-15B-A2.5B` comparing `--no-expert-streaming` (`FullResident`) against default `Auto` (including Identity-Slot -> `FullResident` promotion transition), `50%`, `25%`, and `GENIE_EXPERT_CACHE_BYTES` at the `slots == top_k` floor; assert 100.0% greedy token / decision identity and `pool.resident_bytes() + stream_ws.resident_bytes() <= cap` across `2048`-token prefill + `64`-token speculative decode.
- **OS UBC page-cache leak gate (Apple10 M5 Max):** Stream `>= 4×` pool capacity of cold experts under `GENIE_IO_TRANSPORT=pread` and sample macOS `task_vm_info` `phys_footprint`; assert post-warmup growth remains `<= 64 MiB` (zero linear UBC accumulation).
- **Zero-regression throughput benchmark (Apple10 M5 Max & Apple8 M2 Ultra):** Run `tools/bench/run.py --model qwen4-35b-a3b --engines genie --speculative-mode both --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off --genie-kv-format bf16 --no-update --skip-build --align-concurrency --force-drafter` comparing `--no-expert-streaming` and promoted Identity-Slot steady state against the pre-change baseline, confirming `<= 1.0%` delta (`<= 0.5%` target).

## Alternatives

1. **Keep eager `FullResident` as default and require users to opt into `--lazy-experts` or manual `GENIE_EXPERT_CACHE_BYTES`.**
   - *Rejected:* Forces every 24–32 GiB Mac and every multi-model `genie serve` user to hit OOM warnings, context truncation, or manual env tuning before getting usable context windows, and still pays `3.5–7.0 s` eager open/repack latency on `64+ GiB` hosts. Demand-paged Identity-Slot Mode with in-place `FullResident` promotion delivers fast `< 1.0 s` wake AND `0.0%` steady-state regression on ample UMA while keeping `--no-expert-streaming` for users who explicitly want eager startup.
2. **Add a separate `--no-lazy` flag alongside `--no-expert-streaming`.**
   - *Rejected:* Splits one physical decision (eager `FullResident` vs demand-paged `Streamed`) across two overlapping flags, complicates shell completions and `GENIE_EXPERT_CACHE_BYTES` conflict checks, and adds surface area without distinct semantics.
3. **Reuse interleaved `MoeSplitStagingBuffer` + `moe_interleave_w13_slots` for `qwen4_moe` instead of native `SplitAffine` / `SplitBf16` slot pools.**
   - *Rejected:* `Qwen4`'s fastest Metal kernels already operate on split `MoeW13Weights::{SplitAffine, SplitBf16}`, and all three Qwen4 safetensors layouts store `gate` and `up` contiguously per expert. Interleaving would waste `~18–23 MiB` of staging RAM, double DRAM write traffic (`2.25 MiB/miss`), add up to `32` intra-layer `flush_and_wait_encoder` barriers on cold prefill, and forfeit `hw_p4_shared_r1` and `only_m16 + SK4_M16` fast paths.
4. **Adopt `raon-engine`'s lossy `TURBO_BETA` cache-biased routing + `_turbo_map` miss dropping for decode speed.**
   - *Rejected:* Breaks Genie's 100.0% exactness, determinism, and prefix-cache invariants (dropping `Qwen4-35B-A3B` Top-1 agreement to `95.26%` at `8 GiB` and LiveCodeBench v6 `pass@1` by `-2.1` to `-30.5 pp`, while mutating outputs across tenants based on prior cache contents).
5. **Allocate `MoeLayerSlotPool` eagerly in `MTLResidencySet` when `slot_count == E_l` instead of demand-paged anonymous VM (`include_in_residency = false`).**
   - *Rejected:* Forces XNU to wire `100%` of `B_routed` on the very first command-buffer commit even for short 1-turn prompts that touch only `35%–45%` of experts, defeating lazy memory savings on shared workstations.

## Open Questions

None. All architectural scope decisions are locked:

1. **`minicpm5_moe` streaming:** Included in the unified rollout alongside `qwen4_moe` (reusing `SplitAffine`/`SplitBf16`/`SplitF32` `MoeLayerSlotPool` and existing `MiniCpm5Weights` weight accounting).
2. **`--max-loaded-models` (`N >= 2`) planning policy:** `plan_runtime` retains full single-model optimal planning (no static `1 / N` halving that would degrade single-model context or prevent Identity-Slot promotion when paired with lightweight models such as ASR). `ModelManager` keeps models co-resident whenever their combined `estimated_uma_bytes <= safe_budget_bytes()` (e.g. a 35B MoE + small ASR model, or two MoE models with explicit `GENIE_EXPERT_CACHE_BYTES` caps) and cleanly evicts idle models on demand when waking another large model exceeds safe UMA. The pure-Rust `post_context_auto_pool_budget_bytes(..., co_resident_models)` helper remains available in `blocks::moe_cache`.
3. **`L -> L+1` prefill router lookahead:** Implemented across all five MoE architectures behind `GENIE_MOE_PREFILL_LOOKAHEAD=1` (switched to opt-in after controlled Apple M5 Max warm-SSD A/B measurements showed `-6.3%` to `-28.0%` prefill regression across `4G`–`Auto` tiers; documented in the living Metal KB).
4. **`ExpertHotsetTracker` v2 persistence:** Wired uniformly across `qwen4_resident.rs`, `clover_resident.rs`, `minicpm5_resident.rs`, and `inkling_resident.rs` in the same rollout.
