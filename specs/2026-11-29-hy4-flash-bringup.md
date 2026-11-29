# Spec: Hy4-Flash (`hy_v4_flash`) Full Multimodal and DFly2 Bring-Up

Status: Shipped
Type: Feature

## Summary

Add native Apple Silicon (Rust + Metal) inference support for the `hy_v4_flash` multimodal sparse-MoE architecture, its external NVMe Engram tables, its SigLIP2-400M + Perceive vision tower, and its bundled `hy_v4_flash_dfly` (`DFly2`) speculative drafter across Apple8 (M2 Ultra) and Apple10+ (M5 Max). The runtime loads MLX-quantized checkpoints via zero-copy `mmap`, streams the ~118 GiB external `engram-store.json` BF16 tables on demand from NVMe (CPU hash/LRU/prefetch + GPU projection/gating), runs the ~77.8 GiB 512-expert `Q4G64` LatentMoE either fully resident (on 192 GiB UMA hosts) or streamed through `MoeSlotPool` + `MetalIoTransport` (on 64–128 GiB UMA hosts), and feeds all bring-up lessons back into Genie's living skills.

## Motivation

### Goals

- Target users: Apple Silicon developers running `genie generate` and `genie serve` on Apple8 (M2 Ultra, 192 GiB UMA) and Apple10+ (M5 Max, 64–128 GiB UMA), plus Genie maintainers onboarding future sparse-MoE and MLA architectures.
- Load `hy_v4_flash` MLX checkpoints (`Q8G64` trunk + `Q4G64` 512-expert `switch_mlp` + `F32` iHC/router/sinks + 0.61 GiB SigLIP2-400M vision tower + 0.47 GiB `dfly/` + 118 GiB `engram-store.json`) via zero-copy `mmap` with strict upfront validation.
- Build strictly model-agnostic Metal primitives (`crates/metal`) and reusable CPU references/planners (`crates/models/blocks`) for Absorbed MLA, trailing interleaved RoPE/3D MRoPE, Compressed IndexPool (DSA), 4-stream iHC, Engram apply, and 512-expert `ClampedSwiGlu` MoE across Apple8 (`genie.metallib`) and Apple10+ (`genie-tensor.metallib`), with zero regressions to shipped `qwen3_5` and `inkling2` kernels.
- Achieve `100.0%` greedy token agreement (`temp = 0`) against an independent FP64/Python reference across `M = 1` decode, batched prefill, DSA sparse regime (`> 2048` tokens), prefix-cache replay, `MoeSlotPool` streamed MoE, vision inputs, and `DFly2` speculative decoding.
- Reach competitive Apple8 (M2 Ultra) throughput and memory footprint (`<= 90 GiB` resident UMA, zero JIT first-token stall, plain decode `>= 26 tok/s`, `DFly2` coding decode `>= 50 tok/s`) and compare directly against existing Apple Silicon runtimes.
- Practice and refine `.agents/skills/genie-model-bringup/` and `.agents/skills/genie-metal-kernels-overview/` based on verified issues encountered during bring-up.

### Non-Goals

- Loading `.strata` `S2_K..S8_K` superblock files or mandatory offline re-packing of Engram tables into a proprietary Q8 format.
- Adding `tools/convert` BF16-to-MLX conversion manifests for `hy_v4_flash` in this spec (tracked as a follow-up once the runtime lands).
- Adding macOS `launchd` background daemon management (`genie serve -d` / `genie stop`), which runs in a separate spec after this bring-up ships.
- Mutating existing tuned `qwen3_5` or `inkling2` Metal kernels or dispatch cutoffs in place.

## Proposal

Deliver end-to-end `hy_v4_flash` multimodal and `DFly2` inference in Genie while keeping `crates/metal` and `crates/models/blocks` model-agnostic and isolating `hy_v4_flash` orchestration inside `crates/models/hy4_flash`. Keep Engram lookups split cleanly across CPU (token mapping, deterministic N-gram hashing, bounded host-RAM LRU cache, parallel `F_NOCACHE` `pread` from `engrams/*.safetensors`) and GPU (per-head RMSNorm, 5 `Q8G64` projections, and 4-stream iHC residual gating). Reuse `MoeSlotPool`, `MetalIoTransport`, `crates/spec`, and `crates/vision` alongside a dedicated host-RAM `Hy4PrefixCache` for compressed MLA/SWA/DSA checkpoints.

### User Stories

#### Story 1
As an Apple Silicon developer on a 192 GiB M2 Ultra, I want to run `genie generate` and `genie serve` on a `hy_v4_flash` MLX checkpoint with its bundled `dfly/` drafter, so that the 118 GiB Engram tables stream transparently from SSD while the ~86 GiB model + drafter run with 100% greedy parity, zero JIT warm-up stall, and competitive throughput.

#### Story 2
As an Apple Silicon developer on a 64–128 GiB M5 Max, I want the same `hy_v4_flash` checkpoint to engage `MoeSlotPool` + `MetalIoTransport` expert streaming automatically when experts exceed usable UMA, so that I can run the model without macOS swap storms or allocation failures while preserving greedy parity.

#### Story 3
As a multimodal user of `genie generate` and OpenAI/Anthropic `genie serve` endpoints, I want to pass images to `hy_v4_flash` through its SigLIP2-400M + Perceive vision tower with 3D MRoPE and Engram image-token masking, so that image-text prompts work natively in the same single binary.

#### Story 4
As a Genie maintainer, I want Absorbed MLA, trailing interleaved RoPE/3D MRoPE, Compressed IndexPool (DSA), 4-stream iHC, and 512-expert `ClampedSwiGlu` MoE implemented as model-agnostic primitives with verified CPU/GPU parity gates, and I want bring-up gaps fed back into `genie-model-bringup` and `genie-metal-kernels-overview`, so that future model onboardings are faster and safer.

### Core Features & Acceptance Criteria

1. **Zero-Copy Loader & Schema Validation**:
   - Opens `hy_v4_flash` checkpoints (`config.json`, `generation_config.json`, `dfly/config.json`, `engram-store.json`, `tokenizer.json`, `chat_template.jinja`) via page-aligned `mmap` (`Q8G64`, `Q4G64`, `BF16`, `F32`, `I32`).
   - Fails fast with typed errors on missing tensors, shape mismatches, invalid `swa_pattern`/`engram_layer_ids`, or unsupported quantization modes.
   - Reports separate `non_expert_weight_bytes`, `total_routed_expert_bytes`, `vision_weight_bytes`, and `engram_disk_bytes` so UMA auto-context and `UmaResidencyPlan` exclude NVMe-streamed Engram tables from GPU resident memory.
2. **Model-Agnostic Metal & Block Primitives**:
   - `crates/metal` exposes model-agnostic `mla_*`, `dsa_idx_*`, `ihc_*`, `ngram_gate_*`, and additive `512`-expert + `ClampedSwiGlu` MoE kernels with `.tensor` sidecars isolating Apple10 Metal 4 `mpp::tensor_ops::matmul2d` from Apple8 `genie.metallib`.
   - Every new kernel passes isolated GPU parity against FP64/FP32 CPU references on aligned, tail, and edge shapes plus negative controls under `make verify && make verify gate`, with zero metallib warnings and zero regressions on `qwen3_5` / `inkling2`.
3. **Hybrid Engram Streaming (CPU Lookup + GPU Apply)**:
   - CPU side performs `engram_lookup_table` compression, deterministic N-gram rolling XOR hashing (including tree-aware parent hashing for speculative verify), bounded host-RAM Clock LRU caching, and async `F_NOCACHE` `pread` directly from `engrams/*.safetensors` BF16 slices without mapping the 118 GiB tables into UMA.
   - GPU side executes per-head RMSNorm (`eps = 1.1920929e-7`), 5 `Q8G64` projections, and sqrt-sign gated residual injection across all 4 iHC streams (zeroed cleanly on vision/OOV tokens).
4. **Exact Forward, Prefill, Prefix Cache, Streaming MoE & Serving**:
   - Layer-by-layer hidden states (`cos_sim >= 0.9999`), exact top-16 router expert IDs, and `100.0%` greedy token agreement on `M = 1`, batched prefill, DSA sparse mode (`> 2048` tokens), prefix-cache replay, and `MoeSlotPool` streaming caps (`50%`, `25%`, `slots == top_k`).
   - Integrated into `crates/engine` continuous batching, `genie generate`, and `genie serve` (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages).
5. **Vision Tower (`SigLIP2-400M` + `Perceive`)**:
   - Runs 27-layer ViT (`hidden = 1152`, `intermediate = 4304`, `16` heads, `head_dim = 72`, bilinear `position_embedding`, LayerNorm, GELU, mixed `Q8G64`/`BF16` weights), RMSNorm + 2×2 spatial-merge `perceive` MLP + `image_newline`, injects visual embeddings into all 4 iHC streams, masks Engram at image tokens, and applies 3D `(t, h, w)` interleaved MRoPE to Q, K, and IndexPool.
   - Passes isolated vision parity and multimodal end-to-end tests on `genie generate` and `genie serve`.
6. **`DFly2` Speculative Decoding & Living Skill Refinement**:
   - Auto-discovers `<model>/dfly/` fail-open (`--no-speculative` disables; `GENIE_SPEC_FORCE=1` overrides UMA gate), implements slot-0 `mtp_fusion` (`h0 += gate * eh_proj(...)`), 5-layer MLA reusing target KV + captured IndexPool key lists (`[25, 29, 33, 37, 41]`), `rv = 256` candidate shortlist, autoregressive `hidden_correction`, optional `confidence_head`, Tree-8 verify, and KV/IndexPool compaction with `100.0%` greedy parity across single-stream and concurrent lanes.
   - Updates `.agents/skills/genie-model-bringup/` and `.agents/skills/genie-metal-kernels-overview/` with all newly verified Apple8/Apple10 and workflow lessons.

### Notes / Constraints / Caveats

- **Dual-tier metallib split**: Place Apple10 Metal 4 `mpp::tensor_ops::matmul2d` kernels in `*.tensor`-marked files (`genie-tensor.metallib`) and Apple8/universal kernels in unmarked files (`genie.metallib`) so M2 Ultra loads with zero missing-symbol errors.
- **Interleaved trailing RoPE**: Apply consecutive pairs `(2i, 2i+1)` on trailing `64` dims (`192..255` Q, `512..575` K, `64..127` IndexPool), distinct from `qwen3_5`'s leading half-split RoPE.
- **FP32 precision invariants**: Keep the 4-stream iHC residual `[T, 4, 3072]`, iHC weights/mixes, MoE router + `e_score_correction_bias`, `learnable_sink_param`, and Engram RMSNorm (`eps = 1.1920929e-7`) in FP32.
- **Optional `confidence_head`**: Observed `dfly/model.safetensors` omits `confidence_head`; `Dfly2Drafter` treats it as optional.
- **Observed `mtp_fusion.gate` stats**: Values in `dfly/model.safetensors` span `[-0.236, +0.233]` (mean `-0.0006`), matching direct residual gating `h0 += gate * eh_proj(...)` without sigmoid; confirm numerically during Phase 3 DFly2 parity.
- **Engram storage interface**: Keep `EngramStore` row reads behind a clean trait/struct so direct BF16 safetensors reads ship now and optional quantized Engram formats remain additive later.

### Boundaries

- **Always:** Keep `crates/metal` and `crates/models/blocks` model-agnostic (no `hy4_*` names). Enforce `#![forbid(unsafe_code)]` outside vetted `mmap.rs`. Run `make lint`, `make test`, `make verify`, and `make verify gate` before landing. Record hardware-verified Metal findings in `.agents/skills/genie-metal-kernels-overview/`.
- **Ask first:** Changing shared workspace dependencies, altering `crates/engine`'s device-free public API boundary, or adding a new offline binary checkpoint format.
- **Never:** Modify tuned `qwen3_5` or `inkling2` kernels/cutoffs in place, map the ~118 GiB Engram tables resident into GPU/UMA memory, edit external reference repositories, or commit host-specific paths/credentials/IPs.

### Risks and Mitigations

- **512-expert MoE threadgroup memory overflow on Apple8/Apple10** → Add separate `num_experts > 256` histogram/scan/dispatch kernels gated on expert count, leaving existing `<= 256` Inkling2 kernels untouched.
- **Apple8 (M2 Ultra) register spills in Absorbed MLA (`d_qk = 576, d_v = 512`)** → Use `BM = 16` heads × `BN = 64` keys `simdgroup_half8x8` tiling with deferred-sink FP32 online softmax on Apple8 and split-K Metal 4 `matmul2d` (`nn_mla_tensor.metal`) on Apple10+.
- **Engram SSD random-read latency stalling decode** → Front raw BF16 `engrams/*.safetensors` with `F_NOCACHE` `pread`, bounded host-RAM Clock LRU, and async double-buffered prefetch started before layer 0 completes.
- **Rejected `DFly2` verify branches corrupting target MLA KV or IndexPool `pooled` groups** → Stage speculative `pooled` updates in scratch buffers and compact only accepted tree paths inside `commit_tree_path`.
- **Vision tower mixed precision (`Q8G64` + `BF16` for non-64-aligned `4304` down-proj) and 3D MRoPE mismatch** → Verify vision tower outputs layer-by-layer against an independent Python reference and test 3D MRoPE + Engram image-token zeroing explicitly.

## Design Details

### Commands

- **Local build & Apple10 test environment**: Apple M5 Max (Metal 4, `make build metallib`, `make lint`, `make test`, `make verify && make verify gate`, Apple10 kernel parity, and streamed `MoeSlotPool` verification).
- **Remote Apple8 verification environment**: `<apple8-ssh-host>` (Apple M2 Ultra, 192 GiB UMA, hosting `<hy4-flash-dir>` with `dfly/` and `engrams/`) for full-resident `M = 1` layer-by-layer parity, prefill/DSA/vision/`DFly2` 100% greedy parity, and throughput/RSS benchmarks.

```sh
# Checkpoint & speculator recon
python3 .agents/skills/genie-model-bringup/scripts/inspect_hf_model.py <hy4-flash-dir>

# Rebuild embedded Metal libraries (required after any .metal/.family/.tensor change)
make build metallib

# Spec, lint, unit, and verification gates
python3 hack/lib/verify-specs.py
make lint
make test
make verify && make verify gate

# Focused per-crate test commands
cargo test -p blocks
cargo test -p metal --lib moe
cargo test -p metal --test test_mla_dsa_kernels
cargo test -p hy4_flash
cargo test -p inkling2
```

### Project Structure

```text
crates/
├── metal/
│   ├── kernels/
│   │   ├── nn_mla.metal              # Apple8/universal Absorbed MLA + trailing interleaved RoPE/MRoPE
│   │   ├── nn_mla_tensor.metal       # Apple10+ Metal 4 matmul2d MLA (.tensor sidecar)
│   │   ├── nn_dsa_indexer.metal      # Compressed IndexPool (pool, score, radix top-k)
│   │   ├── nn_ihc_engram.metal       # 4-stream iHC + Engram per-head norm & gated residual apply
│   │   └── nn_moe_grouped.metal      # Additive 512-expert + ClampedSwiGlu variants
│   ├── src/nn/{mla,dsa,ihc_engram,moe,moe_pool,loop_ops,relpos_prefill}.rs
│   └── tests/test_mla_dsa_kernels.rs
├── models/
│   ├── blocks/src/{ihc,engram,moe,moe_cache}.rs
│   └── hy4_flash/
│       ├── Cargo.toml
│       └── src/{lib,config,mmap,weights,engram,chat,vision,model,dfly2}.rs
├── engine/src/{hy4_flash_resident,startup_log,thinking}.rs
├── spec/src/verify_budget.rs
├── genie/src/{main,adapter}.rs
└── server/src/
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md): `UpperCamelCase` acronyms (`Mla`, `Dsa`, `Ihc`, `Moe`, `Dfly2`), `*_KERNEL` manifest constants (no raw kernel string literals at dispatch sites), `#![forbid(unsafe_code)]` outside `mmap.rs`, and model-agnostic naming in `crates/metal`:

```rust
pub const MLA_ATTEND_CAUSAL_KERNEL: &str = "mla_attend_causal_f16";

pub fn encode_mla_attend_causal(
    encoder: &Encoder<'_>,
    shape: MlaAttendShape,
    q_absorbed: &Buffer,
    kv_cache: &Buffer,
    sink_weights: &Buffer,
    out_ctx: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, q_absorbed);
    encoder.bind(1, kv_cache);
    encoder.bind(2, sink_weights);
    encoder.bind(3, out_ctx);
    encoder.dispatch_threadgroups(MLA_ATTEND_CAUSAL_KERNEL, shape.grid_x(), shape.grid_y(), 256)
}
```

### Implementation Plan

- [x] **T1 · Reusable `ihc`/`engram` Blocks & 512-Expert Clamped-SwiGLU MoE Primitives**
      Blocked by: None
      Owns: `crates/models/blocks/src/{ihc,engram,lib,moe_cache}.rs`, `crates/metal/kernels/nn_moe_grouped.metal`, `crates/metal/kernels/nn_linear_tensor.metal`, `crates/metal/src/nn/{loop_ops,moe,moe_pool,relpos_prefill,linear_dispatch}.rs`
      Gate: review
      Acceptance: Model-agnostic 4-stream iHC CPU reference, deterministic Engram N-gram hash + tree-aware parent hash + bounded Clock LRU + CPU reference, and additive `num_experts <= 512` (`top_k <= 16`) + `MoeActivationKind::ClampedSwiGlu { limit }` kernels across Apple8 & Apple10 with zero regression on existing `<= 256`-expert Inkling2 dispatch paths.
      Verify: `make build metallib && cargo test -p blocks && cargo test -p metal --lib moe && cargo test -p inkling2 && make verify`

- [x] **T2 · Model-Agnostic Absorbed MLA, Trailing Interleaved RoPE/3D MRoPE, DSA IndexPool & iHC/Engram Metal Kernels**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_mla.{metal,family}`, `crates/metal/kernels/nn_mla_tensor.{metal,family,tensor}`, `crates/metal/kernels/nn_dsa_indexer.{metal,family}`, `crates/metal/kernels/nn_ihc_engram.{metal,family}`, `crates/metal/src/nn/{mla,dsa,ihc_engram}.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/metallib.rs`, `crates/metal/tests/test_mla_dsa_kernels.rs`
      Gate: review
      Acceptance: Zero-warning `genie.metallib` (Apple8) + `genie-tensor.metallib` (Apple10+); isolated GPU parity vs FP64/FP32 CPU references for causal/SWA-ring/sparse/Tree-8 MLA with deferred learnable sink, trailing interleaved RoPE/3D MRoPE, Compressed IndexPool (`idx_store`, `idx_pool`, `idx_q_rope`, `idx_score`, 4-pass radix `idx_select`, `idx_compact_kv_ivg`), iHC 4-stream, and Engram apply, plus negative controls rejecting corrupted inputs.
      Verify: `make build metallib && cargo clippy -p metal --all-targets -- -D warnings && cargo test -p metal --test test_mla_dsa_kernels && make verify`

- [x] **T3 · `crates/models/hy4_flash` Scaffold, Config/DFly/Engram/Vision Parsers, Zero-Copy Loader, NVMe Engram Reader & Chat Framing**
      Blocked by: None
      Owns: `Cargo.toml`, `crates/models/hy4_flash/Cargo.toml`, `crates/models/hy4_flash/src/{lib,config,mmap,weights,engram,chat}.rs`
      Acceptance: Strict parsing of `hy_v4_flash` `config.json`, `generation_config.json`, `dfly/config.json`, `engram-store.json`, and `vision_config`; zero-copy `mmap` loader (`#![forbid(unsafe_code)]` outside `mmap.rs`) supporting `Q8G64`/`Q4G64`/`BF16`/`F32`/`I32` with separate `non_expert`, `routed_expert`, `vision`, and `engram_disk` byte accounting; `F_NOCACHE` `pread` Engram row reader + Clock LRU + prefetch; `chat_template.jinja` framing + failure-path unit tests.
      Verify: `cargo clippy -p hy4_flash --all-targets -- -D warnings && cargo test -p hy4_flash`

- [x] **T4 · `Hy4FlashModel` Core Runtime (`M=1` Parity → Prefill → Prefix Cache → `MoeSlotPool` Streaming) & Engine/CLI/Server Wiring**
      Blocked by: T1, T2, T3
      Owns: `crates/models/hy4_flash/src/model.rs`, `crates/engine/src/{hy4_flash_resident,engine,lib,startup_log,thinking}.rs`, `crates/genie/src/{main,adapter}.rs`, `crates/server/src/**`
      Gate: review
      Acceptance: Layer-by-layer parity (`cos_sim >= 0.9999`, exact top-16 router IDs) and `100.0%` greedy token agreement on `<apple8-ssh-host>` (`<hy4-flash-dir>`) across `M = 1`, batched prefill, DSA sparse mode (`> 2048` tokens), prefix-cache replay, and M5 Max `MoeSlotPool` streaming (`50%`, `25%`, `slots == top_k`); working `genie generate` + OpenAI/Anthropic `genie serve`; measured Apple8 plain throughput (`>= 26 tok/s`, `<= 90 GiB` RSS).
      Verify: `make lint && cargo test -p hy4_flash -p engine -p genie -p server` plus Apple8 parity and plain decode benchmark run.

- [x] **T5 · SigLIP2-400M + Perceive Vision Tower & Isolated Visual Parity**
      Blocked by: T2, T3
      Owns: `crates/models/hy4_flash/src/vision.rs`, `crates/models/hy4_flash/tests/vision_parity.rs`
      Acceptance: 27-layer SigLIP2-400M ViT (`hidden = 1152`, `intermediate = 4304`, `16` heads, `head_dim = 72`, LayerNorm, GELU, bilinear `position_embedding`, mixed `Q8G64`/`BF16`) + RMSNorm + 2x2 spatial-merge `perceive` MLP + `image_newline`, plus 3D `(t, h, w)` MRoPE position builder and image-token Engram mask helper; passes isolated parity vs Python/FP64 reference and negative controls.
      Verify: `cargo clippy -p hy4_flash --all-targets -- -D warnings && cargo test -p hy4_flash --test vision_parity`

- [x] **T6 · Multimodal Vision Wiring + `DFly2` Speculative Drafter & Tree-8 Verify**
      Blocked by: T4, T5
      Owns: `crates/models/hy4_flash/src/{dfly2,model,lib}.rs`, `crates/spec/src/verify_budget.rs`, `crates/engine/src/hy4_flash_resident.rs`, `crates/genie/src/{main,adapter}.rs`
      Gate: review
      Acceptance: Injects `vision.rs` embeddings into 4-stream iHC with 3D MRoPE + Engram image masking in `genie generate`/`serve`; implements `DFly2` fail-open discovery (`<model>/dfly/`), slot-0 `mtp_fusion`, 5-layer MLA reusing target KV + IndexPool key lists (`[25, 29, 33, 37, 41]`), `rv = 256` shortlist, autoregressive `hidden_correction`, optional `confidence_head`, Tree-8 verify & KV/IndexPool compaction, and `SparseMoe(512, 16)` verify budget; `100.0%` greedy parity on Apple8 single-stream & concurrent `DFly2` plus multimodal smoke test; measured Apple8 `DFly2` throughput (`>= 50 tok/s`).
      Verify: `make lint && cargo test -p spec -p hy4_flash -p engine -p genie` plus Apple8 multimodal and `DFly2` parity/benchmark run.

- [x] **T7 · `tools/verify` & `tools/bench` Gates, Zero-Regression Audit & Living Skill Back-Propagation**
      Blocked by: T6
      Owns: `tools/verify/**`, `tools/bench/**`, `.agents/skills/genie-model-bringup/**`, `.agents/skills/genie-metal-kernels-overview/**`, `specs/2026-11-29-hy4-flash-bringup.md`
      Acceptance: Dedicated `tools/verify` suites (`mla_absorbed`, `dsa_indexer`, `ihc_engram`, `moe_e512_clamped`) + negative controls; `tools/bench` catalog entry (`hy4-flash`, plain + bundled `DFly2` under `dfly/`) with recorded Apple8/Apple10 results and zero regression on `Inkling-2-Mini` and `Qwen3.5` (`Qwen3.8-27B`); updated `.agents/skills/genie-model-bringup/` (`.tensor` sidecar split, `make build metallib` workflow, `relpos_prefill`/`nn_linear_tensor` touchpoints, Engram/split-halves/`required_*_kernels()`/optional `confidence_head`+`mtp_fusion.gate` recon, `/my-spec -> /my-plan -> /my-crew` workflow) and `.agents/skills/genie-metal-kernels-overview/` living KB.
      Verify: `make lint && make test && make verify && make verify gate && make test harness`

### Test Plan

- [x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Rebuild and verify static Metal libraries (`make build metallib`) after merging Wave 1 (T1 + T2) so both `genie.metallib` (Apple8) and `genie-tensor.metallib` (Apple10+) compile with zero warnings and pass `make lint`.
- Keep existing `qwen3_5` and `inkling2` unit, verify, and benchmark tests green across every wave as regression guards.

#### Unit tests
- `blocks`: `ihc` (`hc_pre_post_head_match_independent_f64_reference`, `hc_expand_streams_and_zero_scale_identity`, `ihc_rejects_invalid_configs_and_shapes`), `engram` (`multipliers_match_numpy_pcg64_reference_bit_for_bit`, `rolling_xor_hash_pad_dead_and_image_mask`, `tree_hash_matches_linear_sequence_on_every_branch`, `clock_lru_respects_bounds_second_chance_and_zero_capacity`, `engram_apply_matches_independent_f64_oracle_and_masks_invalid_tokens`, `engram_rejects_invalid_inputs_and_tree_cycles`), and `moe_cache` (`residency_and_cache_support_512_experts_topk16_full_and_streamed`, `cache_scan_resistance_protects_hot_decode_experts_from_prefill_flood`, `cache_multi_wave_prefill_and_slot_count_eq_topk_thrash`).
- `metal`: `moe_512_experts_router_and_clamped_swiglu_gemv_gemm_tensor_parity` (512-expert `ClampedSwiGlu` MoE, `M = 1..64`) and `test_mla_dsa_kernels.rs` (Absorbed MLA causal/SWA-ring/sparse/Tree-8 + deferred sink, trailing interleaved RoPE/3D MRoPE, Compressed IndexPool `idx_store`/`idx_pool`/`idx_q_rope`/`idx_score`/`idx_select`, iHC, Engram apply) vs FP64/FP32 CPU references + negative controls.
- `hy4_flash`: `parses_real_hy4_config_generation_dfly_and_engram_store`, `rejects_malformed_configs_and_manifests`, `maps_sharded_hy4_checkpoint_with_vision_engram_and_byte_accounting`, `maps_dfly2_weights_with_optional_confidence_head`, `dequantizes_q4_bf16_and_q8_f32_and_rejects_corrupt_modules`, `pread_reads_exact_192_byte_rows_and_rejects_oob`, `rejects_truncated_engram_file_and_supports_async_prefetch`, `tokenizes_hy4_special_tokens_and_multistep_pretokenizer`, `renders_hy4_jinja_chat_template_and_expands_images`, and `tests/vision_parity.rs` (`bilinear_position_embedding_skips_cls_row_and_matches_pytorch_formula`, `mlx_nhwc_and_hf_nchw_vision_weights_produce_identical_reference_outputs`, `gpu_vision_encoder_matches_fp64_reference_mixed_q8_bf16_non_square`, `engram_vision_mask_zeros_all_image_and_video_special_tokens`).
- `spec`: `sparse_moe_512_top16_cost_curve_is_monotonic_and_sizes_apple8_and_apple10_budgets`.
- `tools/verify`: `kernels::w4a8_verify_tests::{mla_absorbed_gate_passes_clean_and_rejects_perturbed_output, dsa_indexer_gate_passes_clean_and_rejects_perturbed_output, ihc_engram_gate_passes_clean_and_rejects_perturbed_output, moe_e512_clamped_gate_passes_clean_and_rejects_unclamped_swiglu}` and `test_tool_entries::{the_kernels_list_prints_all_nineteen_suites, the_kernels_entry_passes_on_real_gpu, the_kernels_negative_control_is_rejected}`.
- `tools/bench`: `test_bench::test_hy4_flash_catalog_entry_and_bundled_dfly2_planning` (`make test harness`).

#### Integration tests
- `hy4_flash` / `engine` / `genie` / `server`: `hy4_flash::model::tests::{gpu_parity_m1_prefill_dsa_sparse_prefix_cache_multilane_and_streamed_moe, dfly2_chain_tree8_and_multi_lane_verify_lossless_parity_gpu, multimodal_4stream_ihc_mrope_and_engram_masking_gpu}`, `hy4_flash::dfly2::tests::{verify_greedy_walks_branched_tree_and_stops_at_eos, discover_dfly2_dir_is_fail_open_on_absent_and_invalid}`, `hy4_flash_resident::tests::{detects_hy4_flash_config_directory, maps_openai_and_native_hy4_reasoning_efforts, truncate_draft_tree_preserves_valid_prefix_and_branch_flag, lower_hy4_message_rejects_frame_sequence_and_missing_vision_config}`, and `genie::tests::{hy4_auto_context_excludes_nvme_engrams_and_uses_dsa_kv_rate, discover_model_speculator_probes_hy4_dfly_and_honors_no_speculative}` (`make test`).

#### e2e tests
- Local Apple10 (`Apple M5 Max`, 64 GiB UMA, macOS 26.6.2):
  - `make verify && make verify gate`: `19/19` kernel suites passed (`0` failed, `0` skipped), including `mla_absorbed` (`112` cases), `dsa_indexer` (`37` cases), `ihc_engram` (`8` cases), and `moe_e512_clamped` (`14` cases), plus negative-control rejections across `genie-verify` (`8/8` unit, `14/14` integration) and S11 gate smoke checks.
  - `make test harness` (`24/24` benchmark harness tests passed), `hy4-flash` dry-run planning (`--no-speculative` + bundled `dfly/`), and Apple M5 Max zero-regression runs (`prefill,decode`, `--reps 2`, `ctx=8192`): `Inkling-2-Mini` baseline `84.01 tok/s` decode (`3376.1`/`3363.2 tok/s` prefill 512/2048, `15.80 GiB` RSS, `100.0%` greedy parity) and `+dflash2` `134.58 tok/s` (`1.60×`, `15.95 GiB` RSS, `100.0%` greedy parity); `Qwen3.8-27B` (`qwen3_5`) baseline `29.79 tok/s` decode (`880.5`/`903.5 tok/s` prefill 512/2048, `100.0%` greedy parity).
  - `make test` (`cargo test --workspace --no-fail-fast` across `121` test targets): `2495` passed, `37` ignored, `2` pre-existing `engine` speculative tolerance failures outside T7 scope (`crates/engine/tests/multi_lane_speculative.rs:737` `got 0.39782453 vs want 0.40296543` and `crates/engine/tests/speculative_batch_switch.rs:730` `conv mismatch vs step() at 509: got -0.514817 vs want -0.50955933`).
- Remote Apple8 (`Apple M2 Ultra`, 192 GiB UMA) on `inferencerlabs/Hy4-flash-MLX-Q4s` (84.84 GiB GPU weights + 0.47 GiB `dfly/` + 118 GiB NVMe Engram):
  - Layer-by-layer parity (42 layers vs MLX reference): `min_engram_cos = 1.000000`, `min_mlp_cos = 0.999994`, 41-layer 512E top-16 router match `656/656` (`100.0%`).
  - Plain decode & prefill: `M=1` short-context decode `26.72 -> 26.91 tok/s` (`37.16 ms/tok` post Split-K iHC), sparse `pos = 2587` (`> 2048` DSA) `26.45 tok/s`, 2048-token prefill `403.4 tok/s`, prefix-cache TTFT speedup `14.08×` (`389.1 ms` vs `5476.7 ms`), RSS `85.98–86.45 GiB` (`0` swaps); `genie serve --no-speculative` (`ctx = 8192`) 500-tok coding `23.32 tok/s` (`no_think`) / `24.87 tok/s` (`think`), RSS `86.01 GiB`.
  - `DFly2` Tree-8 (`genie serve`):
    - Initial T7 bring-up (`ctx = 8192`, 500-tok coding): `42.74 tok/s` post-TTFT (`40.95 tok/s` wall, `tau = 4.71`, `avg_verify_ms = 102.46 ms`, `100.0%` greedy parity), RSS `86.47 GiB`.
    - Post-optimization Apple8 verify (`q8_matmul_skinny_f16_*`, `moe_gemv_w2_q4_qw_bf16_r8`, `mla_vup_gate_q8_mma`, `QD=16` `EngramPreadPool` + `flush_nonblocking`, `256 MiB` split-W13 staging, 100%-hit zero-scatter fast path, `hy4_prefill_chunk_rows` `2048` for streamed MoE, `Hy4PrefixCache` ancestor superseding): short-context verify wall `54.4–73.6 ms` (`<= 80 ms` target met), `Plain` serve `29.23 tok/s`, and 8-turn AgentX coding sessions (`ctx = 16384`) at **`63.11 tok/s`** (`FullResident + DFly2`, `86.94 GiB` RSS, beating the `>= 50 tok/s` target), **`37.52 tok/s`** (`48G` streamed + `DFly2`, `0` decode staging drains), **`24.53 tok/s`** (`32G` streamed + `DFly2`, `19.20 GB/s` NVMe), and `2.79×` faster `c = 2` prefill scan I/O (`120.9 s -> 43.3 s`, `-98.8%` staging drains).
  - Multimodal E2E (`genie generate --image`, 224×224 -> 256×256 grid): accurate visual grounding with `DFly2` active (`tau = 3.83`), peak RSS `87.33 GiB`.
  - Cross-runtime baseline: raw Python MLX `18.43 tok/s` plain / `7.19 tok/s` sparse; Inferencer M3 Ultra `~26.5 tok/s` plain (`~85.8 GiB`) / `~58 tok/s` DFly (`~86.2 GiB`).

## Alternatives

1. **Decompress `kv_b_proj` into full-head GQA KV caches**: Rejected because storing `32`–`64` heads × `256` dims per layer inflates KV memory by 28×–56× and breaks `DFly2` target KV reuse.
2. **Force offline Q8 re-packing of the 118 GiB Engram tables**: Rejected because direct BF16 `pread` + bounded Clock LRU avoids duplicating disk space and introducing a proprietary format; quantized Engram readers remain an additive option behind the same `EngramStore` interface.
3. **Reuse `crates/models/dflash2` for `DFly2`**: Rejected because `DFlash2` relies on conv-grouped hidden taps, an independent draft KV cache, and a selector codebook, whereas `DFly2` uses slot-0 `mtp_fusion`, target MLA KV + IndexPool reuse, and autoregressive `hidden_correction`.

## Open Questions

None.
