# Spec: DeepSeek-V4.1-Flash DSpark Speculative Decoding (`v1.1`) and GGUF `MXFP4`

Status: Shipped
Type: Feature

## Summary

Add native Apple Silicon Metal support for **DSpark** speculative decoding (`dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`, `general.architecture = "dflash"`) and **GGUF interleaved 17-byte `MXFP4` (`GGML_TYPE_MXFP4 = 39`)** MoE weights in Genie's `DeepSeek-V4.1-Flash-1214` GGUF runtime. This milestone (`v1.1`) extends `crates/metal` with strictly model-agnostic GGUF `MXFP4` MoE kernels (Metal 3.1 indirect GEMV `_r16` and grouped HMMA `bk32_constlut_m64` for Apple7–Apple11, plus Apple10+ Metal 4 `4 KiB` `matmul2d` grouped MoE) and additive non-causal block-uniform SWA attention (`mode == 3`), implements the 3-layer DSpark drafter (`mtp.0..2` with single-pass lagged mHC, SWA-128 + DeRoPE, `E=128 top-3 MXFP4` MoE, chained Markov head, and pre-norm confidence head sharing the target's `token_embd` and `output.weight`), and integrates lossless speculative decoding (reusing `sampling::verify_match` for both `temp == 0` and `temp > 0`) into `deepseek_v4_flash_resident`, `genie plan`, `genie generate`, and `genie serve` without regressing prefix caching, SSD ColdTier, `MoeSlotPool` streaming, or `mmproj` vision.

## Motivation

### Goals

- Accelerate `DeepSeek-V4.1-Flash-1214` single-stream and concurrent decode on Apple Silicon (targeting both Apple8 M2 Ultra and Apple10 M5 Max) using the official `7.92 GiB` `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` drafter from [`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF).
- Support zero-copy `MAP_PRIVATE` GGUF `MXFP4` (`32` elements / `17 B` split-half interleaved blocks) directly on Metal 3.1 and Apple10+ Metal 4 without offline repacking or UMA double-residency.
- Match upstream `llama.cpp` (`src/models/dspark.cpp`, `src/models/dflash.cpp`, `src/models/deepseek41.cpp`, `src/llama-kv-cache.cpp`, `common/speculative.cpp`, `ggml-metal/kernels/dequantize.h`) forward semantics across context feature injection, 3-layer single-pass lagged mHC + non-causal `block_uniform` SWA-128 attention + DeRoPE + `E=128 top-3 MXFP4` MoE + `BF16` shared expert, chained `markov_w1/w2`, and pre-norm `conf_proj` early stopping.
- Guarantee mathematically lossless speculative verification across both deterministic greedy (`temp == 0`) and stochastic (`temp > 0`, arbitrary `top_k`/`top_p`/`min_p`/penalties) decoding via `sampling::verify_match`, with exact rollback of target state (including per-layer `ratio = 2` odd-token `carry_kv`/`carry_score`) across partial acceptance and intra-block early termination (EOS, stop strings, `max_tokens`, context limit, and `ThinkingStepOutcome::TriggerClose`).
- Preserve multi-turn RAM + SSD ColdTier prefix caching by extending `DeepSeekV4PrefixSnapshot` (`DSV4SNAP` v2, backward-compatible with v1 without invalidating existing ColdTier namespaces) to carry an optional fingerprint-verified `384 KiB` DSpark 3-layer SWA ring.
- Auto-discover compatible `dspark*.gguf` sidecars alongside backbone shards via existing `--speculative*` / `--draft-model` / `--no-speculative` CLI flags (extended to accept `.gguf` paths) and account for drafter UMA bytes in `genie plan`, `MoeSlotPool` residency planning, and `StartupEntryLog`.

### Non-Goals

- Dense linear `GgmlWeightFormat::Mxfp4` kernels (DSpark stores all 9 `MXFP4` tensors exclusively as 3D routed MoE expert stacks; dense projections are `BF16` and `F32`).
- Enabling `MXFP4` routed experts on the `deepseek41` backbone or `MoeSlotPool` streamed backbone loader (backbone remains `IQ1`/`IQ2`; `GgmlMoeFormat::Mxfp4` in `crates/metal` is model-agnostic and consumed by `dspark.rs` in `v1.1`).
- Non-DeepSeek-V4.1 DSpark / DFlash backbones (such as Mistral Large 4 DSpark, Inkling2 `f_rnn` / `joint_proj` DSpark, MiniCPM5 DSpark, or `d2t` reduced-vocab DFlash).
- Direct Hugging Face Hub single-file GGUF downloading (`--speculative-hf` remains safetensors-only and rejects GGUF-only drafter repos with an actionable error).
- Multi-branch speculative tree search (`DSpark` produces a sequential Markov-chained block of up to `block_size = 5` draft tokens).

## Proposal

### User Stories

#### Story 1
As a Genie user running `DeepSeek-V4.1-Flash-1214` GGUF checkpoints on Apple Silicon, I want Genie to auto-discover a sibling `dspark-*.gguf` sidecar (or load an explicit `--speculative <path.gguf>` / `--draft-model <path.gguf>`, with `--no-speculative` opt-out), so that decode throughput increases transparently with zero manual conversion or extra UMA duplication.

#### Story 2
As a service operator serving both deterministic (`temperature = 0`) and stochastic (`temperature > 0`) requests over OpenAI and Anthropic endpoints, I want DSpark speculation to preserve lossless target distributions, same-seed reproducibility, continuous batching (`c = 1..=8`), `mmproj` vision, `MoeSlotPool` NVMe streaming, `reasoning_effort` thinking budgets, and RAM + SSD ColdTier prefix cache reuse across multi-turn conversations.

#### Story 3
As a Genie developer and performance engineer, I want model-agnostic GGUF `MXFP4` MoE kernels (Metal 3.1 + Apple10 Metal 4), deterministic `tools/verify` suites with negative controls, and a synthetic 6-layer backbone + 3-layer DSpark GPU parity and rollback oracle harness under `MTL_DEBUG_LAYER=1`, so that every numerical and state-rollback invariant is verified locally on Apple M5 Max before live validation on Apple M2 Ultra.

### Core Features & Acceptance Criteria

1. **Model-Agnostic GGUF Interleaved `MXFP4` (`GGML_TYPE_MXFP4 = 39`) MoE Kernels (`crates/metal`)**
   - Extend `GgmlMoeFormat` in [`crates/metal/src/nn/moe.rs`](../crates/metal/src/nn/moe.rs) with `GgmlMoeFormat::Mxfp4` and per-format contract methods:
     - `block_elems(self) -> usize`: `256` for `Iq1S..Iq2S`, `32` for `Mxfp4`.
     - `block_bytes(self) -> usize`: `{50, 56, 66, 74, 82}` for `Iq1S..Iq2S`, `17` for `Mxfp4`.
     - `min_alignment(self) -> usize`: `2` for `Iq1S..Iq2S` (preserving the exact existing 2-byte validation contract for IQ formats without relaxation), `1` for `Mxfp4` (allowing arbitrary `K % 32 == 0` including odd block counts such as `K = 96 -> 51 B` and non-256-multiples such as `K = 2080 -> 1,105 B`).
     - Update `GgmlMoeFormat::row_stride_bytes` and `GgmlMoeWeightSlice::validate` to query `self.format.block_elems()` and `self.format.min_alignment()`.
   - Implement exact GGML `block_mxfp4` split-half nibble unpacking matching upstream `ggml-metal`:
     - Block layout (`17 B` / `32` elements): `byte 0 = uint8_t e` (OCP E8M0 unsigned exponent, bias `127`), `bytes 1..17 = uint8_t qs[16]`.
     - Split-half nibble mapping: `qs[j] & 0x0F -> elem j` (`0..15`), `qs[j] >> 4 -> elem j + 16` (`16..31`).
     - OCP E2M1 LUT (`kvalues_mxfp4_f`): `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]`.
     - E8M0 scale semantics aligned with `ggml-metal`: for `1 <= e <= 254`, `scale = 2^(e - 127) = as_type<float>(uint(e) << 23u)`; for `e == 0`, `2^-127` evaluated via `#pragma clang fp reassociate(off) contract(off)` as `(val * as_type<float>(0x00800000u)) * 0.5f` so non-zero products avoid premature FTZ collapse; for `e == 255`, `+Inf` (`0x7F800000u`) matching `ggml-metal/kernels/common.h:e8m0_to_fp32` (and GGUF drafter load-time / reference validation explicitly checks the same contract).
   - Implement **dedicated `BK = 32` single-block `MXFP4` traversal paths** (separate from the 256-element super-block IQ loops; no super-block header hoisting) using strictly 1-byte-safe `device const uchar*` / `packed_uchar4` loads and 64-bit `ulong` byte offsets (`base_byte_offset + ulong(eid) * expert_stride_bytes + ulong(row) * ulong(row_stride_bytes)`):
     - Metal 3.1 (`nn_ggml_moe.metal`, `genie.metallib`): `ggml_moe_gemv_gate_up_mxfp4_f32_r16`, `ggml_moe_gemv_down_mxfp4_f32_r16` (`M <= 16`, FP32 activations/accumulation, `PreClampedSwiGlu`), and `ggml_moe_grouped_gate_up_mxfp4_f16_bk32_constlut_m64`, `ggml_moe_grouped_down_mxfp4_f16_bk32_constlut_m64` (`M > 16`, `<= 5,760 B` static TG SRAM).
     - Apple10+ Metal 4 (`nn_ggml_moe_tensor.metal`, `genie-tensor.metallib`): `ggml_moe_grouped_gate_up_mxfp4_f16_tensor_m64`, `ggml_moe_grouped_down_mxfp4_f16_tensor_m64` (`4 KiB` `w_tile`, `execution_simdgroups<4>` / `128`-thread dispatch, `dextents` activation DMA blocking `0x7E00` NaN tail rows).
     - FP16 staging range handling in both grouped HMMA and Metal 4 `matmul2d`: normal exponents `e ∈ [115, 138]` dequantize directly and losslessly into `half w_tile` (`E2M1 × 2^(e-127)` fits in FP16 with zero rounding error); extreme exponents (`e < 115 || e > 138`) zero-mask their `w_tile` block and accumulate via a cold FP32 epilogue (matching `nn_mxfp4_tensor.metal`: zero fast-path overhead, full-range FP32 accuracy).
   - Register all 6 kernels in `crates/metal/src/metallib.rs` (kept cleanly distinct from MLX `MXFP4_KERNELS`), `crates/metal/src/attribution.rs` (`KernelFamily::Matmul`), and `tools/verify` (`ggml_moe_iq_and_router` or dedicated `ggml_moe_mxfp4` suite) with FP64 reference parity, odd-stride + non-256-multiple `K` + extreme-`e` + `0x7E00` NaN tail isolation + `> 4 GiB` `u64` offset coverage, and `--negative-control` rejection.

2. **Additive Non-Causal Block-Uniform SWA Attention (`crates/metal`)**
   - Extend `HybridKvAttnParams` / `hybrid_kv_attn_{f16,f32}` in [`crates/metal/kernels/nn_mla.metal`](../crates/metal/kernels/nn_mla.metal) and [`crates/metal/src/nn/mla.rs`](../crates/metal/src/nn/mla.rs) with `mode == 3` (`HybridKvAttnMode::BlockUniformSwa`, no redundant flag bit; also document bit 1 = `splitk_decode` in `HybridKvAttnParams`), reusing `comp_kv` as the contiguous temporary `[tokens, head_dim]` block-KV buffer.
   - Upstream exact visibility set verified from `llama.cpp` (`src/models/dspark.cpp:41,766`, `src/llama-kv-cache.cpp:1901,1997`, `src/llama-hparams.h:589`): `n_swa = sliding_window + 1 = 129`, `block_uniform = true`, non-causal — every query `t ∈ 0..tokens` uses anchor position `p1 = p0` and attends over the exact union of:
     1. Main-track SWA ring positions `[max(0, p0 - sliding_window), p0)` (`<= sliding_window` keys, slot `pos % raw_ring_capacity`), and
     2. All `tokens` temporary block keys `[0..tokens)` (contiguous in `block_kv`), plus per-head FP32 `attn_sinks`, without mutating the main-track SWA ring.
   - Force `splitk_decode = false` in Rust when `mode == 3` so `tokens ∈ {1, 2, 5}` all take the 4-SG path cleanly with zero regression to existing `mode ∈ {0, 1, 2}` causal paths.
   - Validate in Rust encode wrapper: reject `positions.is_some()` on `mode == 3`, require `raw_ring_capacity >= sliding_window`, and require `block_kv` length `>= tokens * head_dim`.

3. **GGUF Sidecar Discovery & DSpark Drafter Model (`crates/models/blocks`, `crates/models/deepseek_v4_flash`)**
   - Update [`crates/models/blocks/src/gguf.rs`](../crates/models/blocks/src/gguf.rs):
     - Add `GgufFile::is_speculator_draft()` (`general.architecture == "dflash"`) and `is_dspark_filename_hint(name)` (`dspark*` / `dflash*`) so `discover_gguf_shards` skips draft sidecars (preventing `AmbiguousBackbone` when backbone and `dspark-*.gguf` share one directory) and ignores unreadable/truncated draft sidecars during backbone discovery.
     - Add header-validated `discover_compatible_dspark(...)`: scan the backbone directory first; scan the immediate parent directory **only** if the backbone directory contains zero compatible candidates; if multiple distinct compatible candidates exist in the selected tier, refuse auto-selection (fail-open with an `INFO` log advising explicit `--speculative <path.gguf>`). Validate `general.architecture == "dflash"`, `dflash.hyper_connection.single_pass == true`, `dflash.embedding_length == backbone.hidden_size`, `dflash.target_layers` within `0..backbone.num_layers`, `dflash.attention.compress_ratios` all `0`, `dflash.expert_gating_func == 4`, and supported dtypes (`{MXFP4, BF16, F32}`).
   - Add `dspark.rs` inside `crates/models/deepseek_v4_flash/`:
     - Parse & validate all `dflash.*` GGUF metadata and 78 tensors via single whole-shard `MAP_PRIVATE` zero-copy `mmap` (`<= MTLDevice.maxBufferLength`), sharing the loaded target `DeepSeekV4FlashModel`'s `token_embd` and `output.weight`.
     - **Target tap contract** (verified against `llama.cpp` `src/models/deepseek41.cpp:1142-1159`): target backbone captures `0.25 * sum_{s=0..3} inp_4s` (4-stream arithmetic mean) AFTER `build_engram` and BEFORE `hc_attn_pre` (layer `il` input, matching [`model.rs:2108-2111`](../crates/models/deepseek_v4_flash/src/model.rs#L2108-L2111)) for each `il ∈ target_layers` (`[37, 38, 39]`), concatenated in `target_layers` order (`[n_tokens, 3 * 5120]`). Multimodal image positions have sequential 1D positions in `deepseek41` and are injected normally into the SWA ring.
     - **Context injection (`inject_target_features`)**: `main_x = RMSNorm(fc.weight @ concat_taps, enc.output_norm.weight, 1e-20)` -> for each draft layer `il ∈ 0..3`, `kv = RoPE_trailing(RMSNorm(wkv @ main_x, attn_kv_a_norm, 1e-20), pos, rotary_dim=64, freq_base=10000.0, plain_no_yarn)` -> store FP16 into 3-layer `DsparkDraftState` SWA ring (skipping tokens older than `sliding_window` during long-prompt prefill via SWA Bounded Replay).
     - **Noise-block forward (`draft_block`)**: embed `[id_last, mask_token_id × (B - 1)]` via shared `token_embd` -> broadcast 4-stream -> 3 layers of `single_pass` lagged mHC (L0 attn identity stream 0; FFN uses `attn_mix.pre`; `il > 0` attn uses `prev_ffn_pre`; final collapse uses last FFN's `pre`, no `hc_head`) + `wq_a`/`q_a_norm`/`wq_b`/RoPE + `wkv`/`kv_a_norm`/RoPE + non-causal `mode == 3` `block_uniform` SWA + block-KV attention with `attn_sinks` + inverse trailing RoPE (`DeRoPE`) + grouped `wo_a` + `wo_b` + `SqrtSoftplus` top-3 `MXFP4` MoE (`PreClampedSwiGlu(10.0)`) + `BF16` shared expert -> retain un-normed collapsed `cur` for `conf_proj` -> `output_norm` -> shared `lm_head` -> GPU chained Markov loop (`i = 0..B`, starting from `prev = id_last`, since `sample_from_anchor = true`): `w1_prev = markov_w1[prev]`, `bias = markov_w2 @ w1_prev`, `logits_i = base_logits[i] + bias` (applying coherent `mask_eos_on_ignore_eos` banned token mask when active), `conf_i = sigmoid(conf_proj @ [cur[i]; w1_prev])`, `next_prev = argmax(logits_i)`, truncating proposals at first `i` where `conf_i < conf_threshold` (`conf_threshold > 0.0`).
     - Provide `DsparkDraftState::capture_swa_snapshot(drafter_fingerprint)` / `restore_swa_snapshot(&snap, expected_fingerprint)` (`3 * 128 * 512 * 2 B = 384 KiB`), failing open (resetting empty ring) on fingerprint or geometry mismatch.

4. **Target Backbone Verify Rollback & Prefix Snapshot v2 (`crates/models/deepseek_v4_flash`)**
   - Add `DeepSeekV4FlashState` speculative verify checkpoint & rollback:
     - Verified cache invariants: (a) SWA ring capacity is `sliding_window + headroom(128)` with `tokens <= swa_max_chunk_tokens`, so verify tokens never alias live SWA slots and need no rewind; (b) `comp_kv` and `ik_cache` rows beyond `comp_len` are overwritten before attention on the next step; (c) `L20` has no persistent block summary beyond `comp_kv`/`ik_cache`; (d) `engram_history` lives on host and replays from the pre-verify snapshot plus actually committed tokens.
     - **Per-layer `ratio = 2` carry preservation**: because `scratch.comp_raw` and `scratch.comp_gate_logits` are reused across `L2`, `L8`, `L14`, and `L20`, when `verify_rollback_enabled` is active on a verify forward (`M <= block_size + 1 <= 6`), copy each `ratio = 2` layer's `(carry_kv, carry_score)` before compression AND copy its `M` verify rows of `(comp_raw, comp_gate_logits)` into a small per-lane rollback buffer (`3 layers × 6 rows × 2 × 512 × 4 B = 72 KiB/lane`) inside the same command buffer immediately after computing them.
     - Expose `rollback_verify_to(committed_tokens: usize, committed_ids: &[u32])` for ANY committed count `0 <= committed_tokens <= M` (covering both partial acceptance `a + 1` AND intra-block early termination `< a + 1`): restores `seq_len = seq_before + committed_tokens`, `comp_len = seq_len / ratio`, `has_carry = (seq_len % 2 == 1)`, replays `engram_history` from pre-verify + `committed_ids`, and when `has_carry` is true restores exact GPU `(carry_kv, carry_score)` (from pre-verify carry if `committed_tokens == 0`, or from row `committed_tokens - 1` of the saved per-layer verify `(comp_raw, comp_gate_logits)`!).
   - Extend `DeepSeekV4PrefixSnapshot` (`DSV4SNAP` version `2`):
     - Retain `layout_tag` (`dsv4snap=v1`) so existing ColdTier namespaces remain valid; new binaries decode both `version == 1` (`dspark_swa: None`) and `version == 2` (`dspark_swa: Option<DsparkSwaSnapshot>` carrying `drafter_fingerprint`, `num_layers`, `sliding_window`, `head_dim`, `valid_tokens`, `swa_kv_bytes`).
     - Include `DsparkSwaSnapshot` bytes (`384 KiB`) in `DeepSeekV4PrefixSnapshot::payload_bytes()` for accurate hot prefix cache accounting.
     - Exclude `is_speculator_draft()` (`general.architecture == "dflash"`) files from `derive_deepseek_v4_weights_key` so adding a sibling `dspark-*.gguf` never invalidates existing ColdTier entries.

5. **Resident Engine Speculative Loop, CLI, Planner & Server Integration (`crates/engine`, `crates/genie`)**
   - **CLI & Planner (`crates/genie/src/{main.rs,planner.rs}`)**:
     - Allow `--speculative <path>` and `--draft-model <path>` to accept either a safetensors drafter directory OR a `.gguf` drafter file across `generate`, `serve`, `start`, `attach`, and `plan`; reject `--speculative-hf` when targeting a GGUF-only drafter with an actionable error.
     - Wire header-verified DSpark auto-discovery into `planner.rs` and `deepseek_v4_flash_resident.rs`, accounting for `dspark_weight_bytes` (`7.92 GiB` on real weights) in `genie plan`, `fixed_non_expert_reserve_bytes`, `compute_unified_uma_budgets`, and `StartupEntryLog` (`SpeculativeSummary`).
     - **Physical UMA auto-admission gate**: auto-admit DSpark iff reserving `dspark_weight_bytes` keeps the backbone either `FullResident` OR `MoeSlotPool` with `>= 1` verify-batch routed expert working set (`GENIE_SPEC_FORCE=1` bypasses); otherwise fail open to `SpeculativeSummary::Off { reason }`. Explicit `--speculative <path.gguf>` fails fast if incompatible or unreadable.
   - **Batched Speculative Decode Loop (`crates/engine/src/deepseek_v4_flash_resident.rs`)**:
     - Enable backbone `tap_layers = dspark_cfg.target_layers` (`[37, 38, 39]`) when DSpark is active; zero overhead (`tap_layers = []`) when disabled or absent.
     - **Physical multi-lane verify budget**: cap total batched verify tokens per round across concurrent lanes (`c = 1..=8`) to `Σ(k_i + 1) <= 16`, staying strictly inside `ggml_moe_gemv_*_r16`'s FP32 GEMV tile width (avoiding unintended crossover to FP16 grouped HMMA or streamed `StepPhase` switching). Before drafting each lane, also clamp `k_i <= min(n_max, max_context - seq_len - 1, remaining_max_tokens - 1)` reusing `spec::block_loop::check_context_fit`.
     - **Explicit 2-submit per-round execution plan**:
       1. *Submit 1 (Target Verify)*: run one batched `DeepSeekV4FlashModel::forward_batch(..., DeepSeekV4LogitMode::AllTokens)` over `[id_last, draft_0..draft_{k-1}]` for all active lanes (with `verify_rollback_enabled` capturing `ratio = 2` carries and `tap_buffers` capturing `[37, 38, 39]`), reading back target logits.
       2. *Host Verification (`sampling::verify_match`)*: verify every active lane losslessly using `sampling::verify_match` (draw-and-match): row `i` runs the lane's exact target sampler at `(seed, base_step + i)` with an accepted-token counts overlay for penalties, full `temperature` / `top_k` / `top_p` / `min_p` transforms, and coherent `mask_eos_on_ignore_eos`. Handle intra-block termination (EOS, stop strings, `max_tokens`, context limit, `ThinkingStepOutcome::TriggerClose`), determining each lane's exact `committed_count <= a + 1` and `next_token`.
       3. *Submit 2 (Rollback + Inject + Draft)*: in a single GPU submission (before the next target forward overwrites `tap_buffers`), execute per-lane `rollback_verify_to(committed_count, committed_ids)`, inject ONLY the `committed_count` accepted target taps from GPU scratch into `lane.dspark_state` (including baseline-fallback lanes so their SWA ring never develops holes), and run batched `draft_block` + GPU argmax Markov chain for all continuing eligible lanes. Capture any prefix snapshots strictly **after** rollback.
     - When restoring a `DSV4SNAP` v1 snapshot (or a v2 snapshot whose drafter fingerprint mismatches), initialize `lane.dspark_state` with an empty SWA ring (`valid_tokens = 0`) so it warms cleanly as tokens are generated without failing the cache hit.

6. **Verification, Documentation & Living Metal KB**
   - Add synthetic 6-layer `deepseek41` + 3-layer DSpark GPU parity, rollback-snapshot oracle, prefix cache v1/v2, `MoeSlotPool` streaming, and multimodal tests in `crates/models/deepseek_v4_flash/tests/synthetic_6l.rs` under `MTL_DEBUG_LAYER=1`.
   - Define greedy lossless verification honestly: require every emitted token to equal the exact `argmax` of that verify forward's target logits (self-consistency), require `100.0%` token-for-token parity vs baseline decode on synthetic fixtures with non-trivial logit margin, and on real weights report first-divergence position and logit margin if cross-batch reduction orders (`tokens <= 2` split-K vs `tokens > 2` 4-SG) flip near-tied logits.
   - Update `.agents/skills/genie-metal-kernels-overview/` (`references/common/ggml_quant_and_nvme_io.md`, `references/apple10/metal4_ggml_matmul2d.md`, `SKILL.md`) with verified GGML `MXFP4` kernel specs and Apple M5 Max microbenchmarks.
   - Update `docs/serve.md` and CLI `--help` text for GGUF DSpark auto-discovery and `--speculative <path.gguf>`.

### Notes / Constraints / Caveats

- **GGML `block_mxfp4` vs MLX OCP `MXFP4`**: Never reuse MLX `nn_mxfp4.metal` nibble indexing directly on GGML `block_mxfp4` buffers. GGML packs `1 B e + 16 B qs` interleaved per 32-element block with **split-half** nibbles (`lo -> 0..15`, `hi -> 16..31`), whereas MLX separates `U32` data + `U8` scales with **even/odd** nibble order (`lo -> 2j`, `hi -> 2j+1`).
- **Pre-norm confidence head input**: `conf_proj` (`[5376, 1]`) MUST read `[cur; markov_w1[prev]]` where `cur` is the **un-normed** collapsed hidden state before `output_norm` (matching `src/models/dspark.cpp:860`).
- **Per-layer verify `comp_raw` capture**: `scratch.comp_raw` and `scratch.comp_gate_logits` are shared across `L2/L8/L14/L20`; saving per-layer verify rows inside the forward command buffer immediately after each `ratio = 2` layer's projection prevents cross-layer clobbering during rollback.
- **Engram NVMe verify cost**: verifying `k` draft tokens triggers Engram table lookups for all `k + 1` tokens in the verify batch; capping total verify tokens to `Σ(k_i + 1) <= 16` bounds speculative Engram read amplification as well as keeping MoE inside `_r16`.
- **Zero-copy `MAP_PRIVATE` preservation**: Map `dspark-*.gguf` once as a page-aligned zero-copy Metal buffer without transcoding `MXFP4` weights into separated MLX buffers.
- **Metal constant-buffer ABI**: All new Metal parameter structs must use `metal_params!` with 1:1 `#[repr(C)]` layouts (`<= 128 B`) and pass `MTL_DEBUG_LAYER=1`.

### Boundaries

- **Always:**
  - Keep `crates/metal` strictly model-agnostic (zero model brand names, zero `_m1.._m15` row-count suffixes; use `_r<rows>` for row counts and `_m<tile>` only for tiles `>= 16`).
  - Keep `unsafe` strictly confined to existing vetted FFI/mmap modules; keep `#![forbid(unsafe_code)]` everywhere else.
  - Run `export PATH="$HOME/.cargo/bin:$PATH"` so `rust-toolchain.toml` (`1.99.0`) matches CI.
  - Keep committed prose, specs, commits, and PR descriptions free of host paths, private IPs, credentials, and local timestamps.
- **Ask first:**
  - Before making any additional public `crates/metal` API changes beyond approved `GgmlMoeFormat::{Mxfp4, block_elems, min_alignment}` and `HybridKvAttnMode::BlockUniformSwa`, or adding any external Cargo dependency.
  - Before writing files to, downloading weights on, or launching long-running benchmarks on the remote Apple M2 Ultra host.
- **Never:**
  - Move `main` directly or modify unrelated worktrees.
  - Relax existing 2-byte alignment or 256-element validation checks for GGML `IQ1`/`IQ2` formats, or regress existing Metal 3.1 / Metal 4 GGML or MLA paths.
  - Tune speculative thresholds with unmeasured magic constants.

### Risks and Mitigations

- **GGML `MXFP4` split-half nibble, odd-stride, or extreme-`e` mismatch** → Dedicated `BK = 32` single-block Metal paths with 1-byte-safe loads and cold FP32 extreme-`e` epilogue, validated against an exact FP64 CPU reference across `K % 256 != 0` (`K = 96`, `K = 2080`), `e ∈ {0, 114, 115, 138, 139, 254, 255}`, `0x7E00` NaN tail rows, and `> 4 GiB` offsets in unit tests and `make verify` + `--negative-control`.
- **Silent drift on `ratio = 2` compressed KV carry or intra-block early stop rollback** → Save per-layer `(comp_raw, comp_gate_logits)` inside the verify command buffer and assert bit-exact snapshot equality (active SWA ring + `comp_kv` + `ik_cache` + `carry_kv`/`carry_score` + `engram_history`) against baseline execution across even/odd `seq_len`, `a ∈ 0..=k`, EOS, stop strings, `max_tokens`, `TriggerClose`, and context limit.
- **Stochastic sampling bias or seed drift** → Reuse `sampling::verify_match` (draw-and-match) with `(seed, base_step + i)` and accepted-token penalty overlays; verify same-seed baseline match on synthetic fixtures and distribution sanity across `top_k`/`top_p`/`min_p`/penalties.
- **ColdTier cache invalidation when adding a sibling `dspark-*.gguf`** → Exclude `dflash` sidecars from `derive_deepseek_v4_weights_key` and keep `layout_tag` unchanged (`dsv4snap=v1`) while storing drafter fingerprint inside `DSV4SNAP` v2.
- **Multi-lane `c >= 3` MoE cliff or UMA pool starvation** → Enforce physical `Σ(k_i + 1) <= 16` verify token cap and physical UMA auto-admission gate protecting `MoeSlotPool` working set.

## Design Details

### Commands

```sh
export PATH="$HOME/.cargo/bin:$PATH"
make build metallib
make lint
make lint commits origin/main
make test cpu && make test convert && make test harness
make verify
make verify negative-control
MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_moe -- --test-threads=1
MTL_DEBUG_LAYER=1 cargo test -p metal --test test_hybrid_kv_dsa_mhc_engram -- --test-threads=1
MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test synthetic_6l --test vision_parity -- --test-threads=1
cargo test -p engine --features device-tests --lib deepseek_v4_flash -- --test-threads=1
```

### Project Structure

```text
crates/metal/
  kernels/nn_ggml_moe.metal             # Dedicated BK=32 GGML MXFP4 GEMV _r16 + grouped HMMA bk32_constlut_m64
  kernels/nn_ggml_moe_tensor.metal      # Dedicated BK=32 Apple10 Metal 4 4 KiB matmul2d GGML MXFP4 grouped MoE
  kernels/nn_mla.metal                  # Additive mode == 3 non-causal block-uniform SWA + block-KV attention
  src/nn/moe.rs                         # GgmlMoeFormat::{Mxfp4, block_elems, min_alignment} + dispatch entries
  src/nn/mla.rs                         # HybridKvAttnMode::BlockUniformSwa (splitk_decode forced false) + validator
  src/metallib.rs                       # Register 6 GGML MXFP4 MoE functions in GGML_MOE*_KERNELS
  src/attribution.rs                    # Classify 6 GGML MXFP4 MoE kernels under KernelFamily::Matmul
  tests/test_ggml_moe.rs                # Dual FP16/FP64 parity, K%256!=0, extreme-e, IQ odd-stride negative control, 0x7E00, >4 GiB
  tests/test_hybrid_kv_dsa_mhc_engram.rs# mode == 3 block-uniform SWA parity + mode 0/1/2 golden bit-identical check
tools/verify/
  src/ggml_moe.rs                       # Add GGML MXFP4 GEMV + grouped HMMA + Metal 4 TensorOps cases & negative control
crates/models/blocks/
  src/gguf.rs                           # is_speculator_draft(), skip dflash in discover_gguf_shards, discover_compatible_dspark()
crates/models/deepseek_v4_flash/
  src/dspark.rs                         # DsparkConfig, DsparkWeights, DsparkDraftState, DsparkDrafter (inject + draft_block + Markov/conf)
  src/cache.rs                          # VerifyRollbackState (per-layer ratio=2 carry), DSV4SNAP v1/v2 with DsparkSwaSnapshot
  src/model.rs                          # Verify rollback capture hooks + shared token_embd/lm_head accessors + GPU tap buffer access
  src/lib.rs                            # Public re-exports for DSpark drafter and discovery helpers
  tests/synthetic_6l.rs                 # Synthetic 6L backbone + 3L DSpark GPU parity, byte-exact rollback oracle, v1/v2 snapshots, streaming, multimodal
crates/engine/
  src/deepseek_v4_flash_resident.rs     # DSpark lifecycle, UMA gate, weights_key exclusion, 2-submit verify_match loop, ColdTier v1/v2
crates/genie/
  src/planner.rs                        # GGUF DSpark auto-discovery & UMA capacity planning
  src/main.rs                           # Accept .gguf in --speculative / --draft-model, reject GGUF --speculative-hf
docs/
  serve.md                              # Document GGUF DSpark auto-discovery and --speculative <path.gguf> usage
.agents/skills/genie-metal-kernels-overview/
  references/common/ggml_quant_and_nvme_io.md
  references/apple10/metal4_ggml_matmul2d.md
  SKILL.md
```

### Code Style

Follow Genie's Rust naming conventions (`UpperCamelCase` acronyms like `Mxfp4`, `Ggml`, `Swa`, `Kv`, `Mhc`), `#![forbid(unsafe_code)]`, `metal_params!` 1:1 `#[repr(C)]` constant buffers, and 1-byte-safe `device const uchar*` + `ulong` offsets for `17 B` GGML `MXFP4` blocks:

```metal
// Exact GGML block_mxfp4 (17 B / 32 elements, split-half nibbles):
// byte 0 = E8M0 exponent e; bytes 1..17 = qs[16] where lo -> elem j, hi -> elem j + 16.
// Aligned with ggml-metal/kernels/common.h:e8m0_to_fp32 (e==0 FTZ-safe 2^-127, e==255 +Inf).
GGML_MOE_INLINE float ggml_mxfp4_apply_scale_f32(float val, uchar e) {
    #pragma clang fp reassociate(off) contract(off)
    if (e == 0u) {
        return (val * as_type<float>(0x00800000u)) * 0.5f;
    }
    return val * as_type<float>(uint(e) << 23u);
}
```

### Implementation Plan

- [x] **Task 1 — `crates/metal` GGML `MXFP4` MoE kernels (Metal 3.1 + Metal 4) & `nn_mla` `mode == 3` block-uniform SWA**:
  - Extend `GgmlMoeFormat` with `Mxfp4`, `block_elems()`, and `min_alignment()` (`IQ1/IQ2 = 256/2 B`, `Mxfp4 = 32/1 B`); update `validate` and `row_stride_bytes`.
  - Add dedicated `BK = 32` single-block `MXFP4` kernels in `nn_ggml_moe.metal` (4 Metal 3.1 kernels) and `nn_ggml_moe_tensor.metal` (2 Apple10 Metal 4 `4 KiB` `matmul2d` kernels, cold FP32 extreme-`e` epilogue), register in `metallib.rs` and `attribution.rs`.
  - Add `mode == 3` (`HybridKvAttnMode::BlockUniformSwa`, `splitk_decode = false`) to `nn_mla.metal` and `crates/metal/src/nn/mla.rs`.
  - Rebuild metallibs (`make build metallib`) and add GPU tests in `crates/metal/tests/test_ggml_moe.rs`, `crates/metal/tests/test_hybrid_kv_dsa_mhc_engram.rs`, and `tools/verify`.
- [x] **Task 2 — `crates/models/blocks` GGUF DSpark discovery & backbone disambiguation**:
  - Add `GgufFile::is_speculator_draft()`, `is_dspark_filename_hint()`, filter `dflash` sidecars out of `discover_gguf_shards`, and implement two-tier (`same dir -> parent dir`, ambiguity-refusing) header-verified `discover_compatible_dspark(...)` with unit tests.
- [x] **Task 3 — `crates/models/deepseek_v4_flash` DSpark drafter (`dspark.rs`), per-layer carry rollback & snapshot v2**:
  - Implement `DsparkConfig`, `DsparkWeights` (zero-copy `MAP_PRIVATE` shard mapping), `DsparkDraftState`, and `DsparkDrafter` (`inject_target_features`, `draft_block`, `single_pass` lagged mHC, `mode == 3` `SWA-128` + DeRoPE, `MXFP4` MoE + `BF16` shared, GPU chained `markov_w1/w2`, pre-norm `conf_proj`).
  - Add `DeepSeekV4FlashModel` shared `token_embd`/`lm_head` accessors, GPU `tap_buffers` handoff, per-layer verify `ratio = 2` `(comp_raw, comp_gate_logits)` capture + `rollback_verify_to(committed_count, committed_ids)`, and `DSV4SNAP` v1/v2 with fingerprint-validated `DsparkSwaSnapshot`.
  - Add synthetic 6-layer backbone + 3-layer DSpark GPU parity, bit-exact rollback-snapshot oracle, v1/v2 prefix cache, streaming, and multimodal tests in `tests/synthetic_6l.rs`.
- [x] **Task 4 — `crates/engine` & `crates/genie` resident integration, CLI, planner & server**:
  - Update `--speculative` / `--draft-model` validation to accept `.gguf` files (and reject GGUF `--speculative-hf`), exclude `dflash` sidecars from `derive_deepseek_v4_weights_key`, wire physical UMA auto-admission gate, `genie plan` capacity accounting, and `StartupEntryLog`.
  - Implement 2-submit batched DSpark speculative decode loop in `deepseek_v4_flash_resident.rs` with `Σ(k_i + 1) <= 16` budget, `spec::block_loop::check_context_fit`, `sampling::verify_match` (greedy + stochastic + penalties + `mask_eos_on_ignore_eos`), intra-block early-stop rollback (`EOS` / stop string / `max_tokens` / `TriggerClose` / context limit), baseline-lane tap continuity, and ColdTier v1/v2.
  - Add engine-level device and CPU tests for `deepseek_v4_flash_resident` speculative parity, stochastic distribution sanity, and multi-turn prefix reuse.
- [x] **Task 5 — Living Metal KB back-propagation, docs alignment & full verification gates**:
  - Update `.agents/skills/genie-metal-kernels-overview/` with GGML `MXFP4` kernel specs and measured Apple M5 Max microbenchmarks.
  - Update `docs/serve.md` and CLI `--help` documentation.
  - Run `make build metallib`, `make lint`, `make lint commits origin/main`, `make test cpu/convert/harness`, `make verify`, `make verify negative-control`, and `MTL_DEBUG_LAYER=1` GPU suites.

### Test Plan

1. **Metal Kernel Correctness (`crates/metal` + `tools/verify`)**:
   - `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_moe -- --test-threads=1`:
     - FP64 reference parity for `GgmlMoeFormat::Mxfp4` GEMV (`M = 1, 5, 10, 16`), Metal 3.1 grouped HMMA (`M = 20, 64`), and Apple10 Metal 4 `matmul2d` (`M = 20, 64`).
     - Non-256-multiple and odd-stride `K` (`K = 96 -> 51 B`, `K = 2080 -> 1,105 B`) across all 3 kernel families, plus `% 16 == 8` (`K = 2304 -> 1,224 B`).
     - Extreme E8M0 exponents (`e ∈ {0, 114, 115, 138, 139, 254, 255}`) verifying FTZ-safe `e == 0`, cold FP32 epilogue on HMMA/TensorOps, and `ggml-metal`-aligned `e == 255`.
     - Negative control confirming `GgmlMoeWeightSlice::validate` still rejects odd offsets/strides for `IQ1`/`IQ2` formats.
     - `0x7E00` NaN tail-row isolation, `static_tg_mem <= 5,760 B` (Metal 3.1) / `4,096 B` (Metal 4), `max_threads_per_threadgroup >= 128` (dispatched width), and live `> 4 GiB` `u64` byte offset test.
   - `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_hybrid_kv_dsa_mhc_engram -- --test-threads=1`:
     - Exact FP64 parity for `mode == 3` (`tokens ∈ {1, 2, 5}` and batched `c × 5`) across `p0 = 0`, `p0 < sliding_window`, `p0 == sliding_window`, ring capacity `== sliding_window` vs `> sliding_window`, and ring wrap-around (`p0 > ring_cap`), verifying main-track ring immutability.
     - Negative control: passing `positions.is_some()` with `mode == 3` returns `GpuError::Encode`.
     - Bit-identical golden regression check verifying `mode ∈ {0, 1, 2}` outputs are unchanged.
   - `make verify && make verify negative-control`: verify all GGML `MXFP4` suites pass and deliberately perturbed outputs are rejected.
2. **GGUF Discovery, CLI & Snapshot Codec (`crates/models/blocks`, `crates/models/deepseek_v4_flash`, `crates/genie`)**:
   - Unit tests verifying `discover_gguf_shards` skips `dspark-*.gguf` alongside multi-shard backbones, `ple`, and `mmproj`, and ignores unreadable/truncated `dspark-*.gguf` files.
   - Unit tests verifying `discover_compatible_dspark`: same-dir precedence over parent dir, parent-dir fallback, ambiguity refusal on multiple candidates (including HF `snapshots/<rev>/` symlink layouts), and header rejection of mismatched `hidden_size` / `single_pass == false` / out-of-range `target_layers`.
   - Unit tests verifying `derive_deepseek_v4_weights_key` is invariant to adding/removing a sibling `dflash` sidecar.
   - Unit tests verifying `--speculative` / `--draft-model` accept both `.gguf` files and safetensors dirs, `--speculative-hf` rejects GGUF-only repos, and `genie plan` UMA gating disables auto-DSpark with a clear reason when `MoeSlotPool` would shrink below one verify working set.
   - Unit tests verifying `DSV4SNAP` v1 decode in new binaries (`dspark_swa: None`), v2 round-trip with `DsparkSwaSnapshot`, fail-open ring discard on drafter fingerprint mismatch, `payload_bytes()` accounting, and corrupt-payload rejection.
3. **Synthetic 6L Backbone + 3L DSpark End-to-End GPU Parity & Rollback Oracle (`crates/models/deepseek_v4_flash/tests/synthetic_6l.rs`)**:
   - Under `MTL_DEBUG_LAYER=1`: compare target tap extraction (4-stream mean after Engram, before `hc_attn_pre`, `[4, 5]` concatenation order) + DSpark `inject_target_features` + 3-layer `draft_block` (`single_pass` mHC, `mode == 3` SWA + DeRoPE, `MXFP4` MoE, `BF16` shared, chained `markov_w1/w2`, pre-norm `conf_proj`) against an independent FP64 CPU oracle (`cos_sim >= 0.9995`).
   - **Strong rollback oracle**: assert bit-exact snapshot equality (active SWA ring, `comp_kv`, `ik_cache`, `carry_kv`, `carry_score`, `engram_history`) between speculative verify + rollback and unspeculated baseline execution across:
     - even and odd starting `seq_len` × forced `a ∈ {0, 1, 2, 3, 4, 5}` (including `a == k`);
     - intra-block EOS, stop string, `max_tokens`, `ThinkingStepOutcome::TriggerClose`, and context limit;
     - concurrent `c = 2..4` lanes with heterogeneous acceptance counts and mid-round lane exit;
     - `DSV4SNAP` v1/v2 ColdTier save/restore, `MoeSlotPool` `RawSplit` streaming, and multimodal image prompts.
4. **Engine Resident Parity & Stochastic Sampling (`crates/engine`)**:
   - `cargo test -p engine --features device-tests --lib deepseek_v4_flash -- --test-threads=1`:
     - Greedy (`temp == 0`) 100.0% token-for-token parity vs baseline on synthetic fixtures.
     - Stochastic (`temp > 0`) draw-and-match same-seed baseline match on synthetic fixtures with non-trivial margin, plus small-vocab distribution sanity (`top_k`, `top_p`, `min_p`, repetition/frequency/presence penalties, and `mask_eos_on_ignore_eos`).
5. **Remote Apple M2 Ultra Live Validation (User-Approved Follow-Up)**:
   - After local gates pass and upon user confirmation, run live parity (reporting self-consistency and first-divergence position/margin vs baseline) and throughput checks against the real `DeepSeek-V4.1-Flash-1214-IQ1_M` + `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` weights on Apple M2 Ultra (`Apple8`, `192 GiB` UMA).

## Alternatives

- **Transcode GGML `MXFP4` to MLX separated `U32 + U8` at load time**: Rejected because it breaks zero-copy `MAP_PRIVATE` GGUF residency, adds `7.92 GiB` transient/resident UMA pressure during startup, and duplicates logic handled cleanly by dedicated `BK = 32` byte-addressed kernels in `nn_ggml_moe.metal` and `nn_ggml_moe_tensor.metal`.
- **Add dense `GgmlWeightFormat::Mxfp4` linear kernels in the same PR**: Deferred because DSpark has zero dense `MXFP4` matrices; keeping `crates/metal` strictly to exercised MoE kernels avoids untested dead code while preserving an additive path for future dense `MXFP4` GGUF models.
- **Custom rejection sampling instead of `sampling::verify_match`**: Rejected for `v1.1` default because DSpark's Markov head is a deterministic greedy chain (`one-hot` proposal distribution), where `sampling::verify_match` (draw-and-match) achieves the exact same mathematically lossless acceptance rate `p(x)` while preserving same-seed reproducibility, full penalty support via counts overlays, and zero `crates/sampling` API churn.
- **Bump ColdTier `layout_tag` to `dsv4snap=v2`**: Rejected because bumping the namespace tag invalidates all existing on-disk ColdTier caches for users who enable or disable DSpark; keeping `dsv4snap=v1` while decoding both v1 and v2 (with embedded drafter fingerprint) preserves existing caches cleanly.

## Open Questions

None. All upstream `dspark` / `dflash` / `deepseek41` formulas, GGML `block_mxfp4` bit layouts and `ggml-metal` E8M0 semantics, `crates/metal` per-format alignment APIs, `sampling::verify_match` verification semantics, intra-block early-stop rollback, and `DSV4SNAP` v1/v2 compatibility decisions are resolved.
