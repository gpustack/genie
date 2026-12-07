# Spec: Qwen4-35B-A3B (`qwen4_moe`) Bring-Up

Status: Building
Type: Feature
Date: 2026-12-05

## Summary

Onboard the `Qwen4-35B-A3B` (`model_type: "qwen4_moe"`, `text_config.model_type: "qwen4_moe_text"`, `architectures: ["Qwen4MoeForConditionalGeneration"]`) multimodal hybrid-attention sparse-MoE architecture into Genie on Apple Silicon.

The model combines:
- 40 decoder layers arranged as 10 repeats of `[linear_attention, linear_attention, linear_attention, full_attention]` (`full_attention_interval = 4`, `hidden_size = 2048`, `vocab_size = 248320`, `max_position_embeddings = 1048576`, `rms_norm_eps = 1e-6`, `tie_word_embeddings = false`).
- 4-stream Gated Residual Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`) around every attention and MoE block, plus a final `hyper_connection_mixer` before `lm_head` (no standalone final `norm`).
- Layer-1 Per-Layer N-gram Embedding (`PLE`, 1-indexed `ple_layer_ids = [2]`, 0-indexed layer `1`, `ngram_size = 3`, `heads_per_ngram = 8`, `16` total heads, `ple_embed_dim = 2048`, `ple_conv_kernel_size = 4`, `dilation = 3`, `ngram_vocab_size_base = 10_000_000`) backed by lazy mmap/pread row lookup so the multi-gigabyte tables stay off GPU VRAM.
- 30 Gated DeltaNet (`GDN`) linear-attention layers (`16` key heads × `128`, `32` value heads × `128`, `conv_kernel_dim = 4`, FP32 state, sigmoid output gate).
- 10 Qwen Sparse Attention (`QSA`) full-attention layers (`16` query heads, `2` KV heads, `head_dim = 256`, `partial_rotary_factor = 0.25`, interleaved 3D MRoPE `[11, 11, 10]`, `rope_theta = 10_000_000`, sigmoid output gate) paired with a 4-token compressed block indexer (`indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`, `512` top blocks) that runs dense causal attention when `complete_blocks <= 512` and block-sparse attention plus the incomplete tail when `complete_blocks > 512`.
- 256-expert top-8 softmax-normalized SwiGLU MoE (`moe_intermediate_size = 512`) plus a sigmoid-gated shared expert (`shared_expert_intermediate_size = 512`) on every layer.
- A 27-layer ViT vision tower (`qwen4_moe_vision`, `hidden_size = 1152`, `intermediate_size = 4304`, `16` heads, `patch_size = 16`, `spatial_merge_size = 2`, `temporal_patch_size = 2`, `out_hidden_size = 2048`, `num_position_embeddings = 2304`).
- Native multi-token prediction (`mtp.*`) head (`1` QSA + 256-expert MoE + HC layer) staged cleanly for Phase 2.

## Motivation

`Qwen4-35B-A3B` is a flagship 35B-total / 3B-active multimodal MoE architecture with 1M context, native reasoning effort levels (`off`, `low`, `high`, `xhigh`), and XML tool calling. Supporting it natively in Genie extends Genie's Apple Silicon coverage to 4-stream gated hyper-connections, dilated-conv PLE n-gram tables, and compressed block-sparse attention while reusing Genie's existing `Q4/Q5/Q6/Q8G64` + `BF16` linear dispatch, GDN kernels, 256-expert grouped MoE kernels, ViT vision kernels, radix prefix cache, and SSD cold tier.

### Goals

1. **Phase 1 (this implementation)**:
   - Implement model-agnostic Metal 3.1 operator primitives in `crates/metal` (`grouped_rmsnorm_f32`, gated hyper-connection mix/inject ops, signed-sqrt broadcast gate, dilated causal depthwise Conv1d + SiLU, scalar-gated residual add, and block-sparse GQA attention) with zero changes to existing tuned kernels or dispatch cutoffs.
   - Implement `crates/models/qwen4/` supporting `group_size = 64` native affine quantized (`Q4/Q5/Q6/Q8G64`), loader-side `G128 -> G64` 2x metadata expansion (`Q4/Q5/Q6/Q8G128` weights reuse byte-identical packed `U32` buffers while `scales`/`biases` broadcast 2x along the K-group axis and cast `F32`/`F16` -> `BF16` as needed, requiring zero new G128 Metal kernels), and unquantized `BF16` checkpoints across all observed key layouts (`model.*`, `model.language_model.*`, `language_model.model.*`, folded vs separate `block_inject_weight`, `switch_mlp` vs `experts.gate_up_proj`, and per-head, sharded-flat, or single-flat PLE tables in `BF16` or `Q4/Q5/Q6/Q8` with `group_size` in `{32, 64, 128}`).
   - Provide lazy mmap/pread PLE row lookup with a bounded LRU cache so PLE tables never inflate GPU resident memory or `probe_auto_context_input`.
   - Prove deterministic CPU FP64/FP32 oracle vs Metal GPU parity across 4-stream HC, Layer-1 PLE, GDN, QSA dense (`<= budget`) and sparse (`> budget`), 256-expert MoE + `shared_expert_gate`, 27-layer ViT vision, and multi-step decode + prefix-cache checkpoint restore.
   - Wire `qwen4_moe` / `qwen4_moe_text` end-to-end into `crates/engine` (`qwen4_resident.rs` with RAM prefix cache + `ColdTier` SSD backing and `reasoning_effort` support), `crates/server` (`QwenXml` parser), and `crates/genie` (auto-detection and UMA auto-context).
2. **Phase 2 (staged follow-up)**:
   - Native `mtp.*` 1-layer speculative drafter (`mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.hyper_connection_mixer`, `mtp.layers.0.*`) with QSA indexer cache rollback and lossless verification.
   - `tools/convert` `qwen4_moe` pure-G64 dynamic quantization manifest (`manifest_qwen4.toml`), `mtp.*` preservation, and optional externalized PLE storage.

### Non-Goals

- Downloading multi-tens-of-gigabytes real Hugging Face checkpoints automatically inside unit tests or CI.
- Mutating existing tuned `crates/metal` kernels or dispatch cutoffs for `qwen3_5`, `inkling2`, or `hy4_flash`.
- Adding native `G128` Metal linear kernels (covered losslessly at load time via `G128 -> G64` 2x scale/bias broadcast) or GPU linear `G32` kernels (`group_size = 32` is supported for host mmap-backed PLE n-gram tables).
- Adding Python bindings or external runtime dependencies.

### User Stories

- As a macOS developer running a 4-bit or mixed-precision `group_size = 64` `Qwen4-35B-A3B` checkpoint, I can run `genie generate` and `genie serve` with OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages protocols without manual architecture flags.
- As an agentic coding user, I can select `reasoning_effort` (`off`, `low`, `high`, `xhigh`) and parse `<think>...</think>` plus `<tool_call><function=...>` responses reliably across multi-turn sessions with prefix caching and SSD cold-tier restore.
- As a multimodal user, I can pass images to `Qwen4-35B-A3B` and receive 3D MRoPE-aligned visual embeddings injected into the 4-stream residual trunk.

## Proposal

### Core Features & Acceptance Criteria

1. **Exact 4-Stream Gated Residual Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`)**:
   - Token embeddings (and merged vision embeddings) expand from `[T, H]` to `[T, hc_count, H]` by repeating each row `hc_count` times.
   - Each `attn_hyper_connection` and `mlp_hyper_connection` computes:
     - `normed = grouped_rms_norm(hyper_in, 1 + hc_norm.weight, group_size = H, eps = 1e-6)`
     - `lo = silu((normed @ W_down^T) / hc_count)`
     - `up_gate = sigmoid(lo @ W_up^T)` reshaped to `[T, hc_count, H]`
     - `mixed = mean_{s=0..hc-1}(up_gate[:, s, :] * normed[:, s, :])`
     - `inject_w = 2 * sigmoid((normed @ W_inject^T) / hc_count)` (`[T, hc_count]`)
     - After the attention or MoE branch outputs `branch [T, H]`: `hyper_out[:, s, :] = hyper_in[:, s, :] + branch * inject_w[:, s]`
   - Both separate (`input_mix_weight_down [R, hc*H]` + `block_inject_weight [hc, hc*H]`) and folded (`input_mix_weight_down [R + hc, hc*H]`, rows `0..R` for `down` and rows `R..R+hc` for `inject`) checkpoints load identically.
   - Final `hyper_connection_mixer` applies the same `hc_mix` without `block_inject_weight` directly into `lm_head`.

2. **Exact Layer-1 Per-Layer N-gram Embedding (`PLE`)**:
   - Active on 0-indexed layer `layer_id - 1` for each `layer_id` in `ple_layer_ids` (`[2]` -> layer `1`, which must be `linear_attention`).
   - Deterministic hash constants (overridable by checkpoint `layer_multipliers`, `ngram_heads_offsets`, and `ngram_heads_vocab_sizes` tensors when present):
     - `half_bound = max(1, (i64::MAX / vocab_size) / 2)`, `base = seed + 10007 * ple_layer_index`
     - `multiplier[i] = 2 * (splitmix64(base + 0x9E3779B97F4A7C15 * (i + 1)) % half_bound) + 1` for `i in 0..ngram_size`
     - `head_vocab_sizes[h]` = `(ple_layer_index * ngram_heads + h + 1)`-th prime strictly greater than `ngram_vocab_size_base - 1`.
   - Context window of `ngram_size - 1` prior tokens initialized to `eos_token_id`; any `eos_token_id` in the history resets all earlier context slots to `eos_token_id` (a token equal to `eos_token_id` does not mask itself).
   - For `n in 2..=ngram_size`, `mixed_n = XOR_{j=0..n-1}(ctx[j] * multiplier[j])`, and for `g in 0..heads_per_ngram`, `row = (mixed_n % head_vocab_sizes[h]) + head_offsets[h]`.
   - Row lookup reads only the `16` needed rows per token from mmap-backed files (supporting per-head quantized/BF16 tensors `ngram_embedding.{0..15}`, sharded flat tensors `ngram_embedding.shard_{0..127}` / `.shards.{0..127}`, and single flat tensors) through a bounded host LRU cache.
   - PLE residual block:
     - `keys = grouped_rms_norm(key_proj(emb), 1 + norm_key)` (`[T, hc, H]`)
     - `queries = grouped_rms_norm(hyper_in, 1 + norm_query)` (`[T, hc, H]`)
     - `raw_gate = sum_d(keys * queries) / sqrt(H)` (`[T, hc, 1]`)
     - `gate = sigmoid(sign(raw_gate) * sqrt(max(|raw_gate|, 1e-6)))`
     - `gated = gate * value_proj(emb)` broadcast across streams (`[T, hc*H]`)
     - `normed_c = grouped_rms_norm(gated, 1 + norm_conv)`
     - `conv_out = silu(dilated_causal_conv1d(normed_c, conv1d.weight, dilation = ngram_size, kernel_size = ple_conv_kernel_size))` using a rolling `[ (K - 1) * dilation, hc * H ]` (`[9, 8192]`) FP32 state buffer
     - `hyper_out = hyper_in + gated + conv_out`

3. **Exact GDN (`linear_attention`) & QSA (`full_attention`) Hybrid Layers**:
   - GDN matches Genie's existing FP32 Gated DeltaNet kernels (`conv1d_silu`, `gdn_gates`, `normalize_qk` with `1e-6` epsilon and `head_k_dim^-0.5` query scale, `gdn_step`), with one architectural difference: output norm uses `output_gate_type = "sigmoid"` (`rmsnorm(out, norm.weight, eps) * sigmoid(z)`, one-centered `norm.weight`) rather than `silu(z)`.
   - QSA projects `[q | gate]` (`q_proj`), `k_proj`, `v_proj`, applies zero-centered `q_norm` & `k_norm` (`1 + w`), interleaved 3D MRoPE (`rotary_dim = 64`, `mrope_section = [11, 11, 10]`, `rope_theta = 1e7`), and updates the KV cache plus the indexer raw-key cache.
   - Indexer (`index_qk_proj` -> `q_idx [T, 4, 128]`, `k_raw [T, 128]`):
     - Applies zero-centered `q_layernorm` + interleaved MRoPE (`rotary_dim = 64`) to `q_idx`.
     - Pools each complete 4-token block `b` by FP32 mean of `k_raw[4b..4b+4]`, applies zero-centered `k_layernorm`, and applies interleaved MRoPE at block-start position `pos[4b]`.
     - When `complete_blocks <= block_topk` (`512`, i.e., `visible_tokens < 2052`), executes dense causal GQA attention.
     - When `complete_blocks > block_topk`, scores blocks in FP32 as `sum_{h=0..3} max(dot(q_idx[h], k_pool[b]), 0) / sqrt(128)`, selects top-`512` valid blocks (`b < query_end / 4`), and executes `block_sparse_gqa_f32` over those `512` blocks plus the incomplete causal tail `[ (query_end / 4) * 4 .. query_end )`.
     - Output is gated by `sigmoid(gate)` before `o_proj`.

4. **256-Expert MoE + Sigmoid-Gated Shared Expert**:
   - Softmax top-8 router with `norm_topk_prob = true`, standard SwiGLU routed experts (`switch_mlp` or `experts.gate_up_proj` + `experts.down_proj`), plus shared expert SwiGLU scaled by `sigmoid(shared_expert_gate(mixed))`.

5. **27-Layer ViT Vision Encoder**:
   - `patch_embed` (supporting NCHW & NHWC 5D/2D layouts), 48×48 bilinear `pos_embed` interpolation, 27 transformer blocks (`LayerNorm`, fused `qkv`, 2D axial RoPE `theta = 10000`, segmented full attention, `gelu_pytorch_tanh` MLP), and 2×2 spatial `merger` (`LayerNorm`, concat `4608`, `fc1` + `gelu_exact`, `fc2` -> `out_hidden_size = 2048`).

6. **Prefix Cache, SSD Cold Tier, Chat Framing & CLI/Engine/Server Wiring**:
   - `Qwen4Checkpoint` snapshots all QSA KV caches + raw/pooled indexer states, GDN conv1d & recurrent states, and Layer-1 PLE token context & dilated conv1d states, with a versioned, bounds-checked `to_bytes` / `from_bytes` codec for `cache::cold::ColdTier`.
   - Chat template renders `reasoning_effort` (`off`, `low`, `high`, `xhigh`), `enable_thinking`, `preserve_thinking`, `<think>...</think>`, `<tool_call><function=...>`, and `<|vision_start|><|image_pad|><|vision_end|>`.
   - `is_qwen4_directory` routes `qwen4_moe` / `qwen4_moe_text` directories in `crates/engine` and `crates/genie`, excluding offloaded mmap PLE bytes from GPU auto-context budgeting.

### Notes / Constraints / Caveats

- `crates/metal` must stay strictly model-agnostic: zero model brand names, zero edits to existing `.metal` kernels or `machines.table` cutoffs.
- `unsafe_code` stays forbidden everywhere except `crates/models/qwen4/src/mmap.rs` (wrapping `memmap2` read-only file mapping).
- `Qwen/Qwen4-35B-A3B` official checkpoints place BPE compatibility files under `tokenizer-compat/tokenizer.json`; `crates/models/qwen4/src/chat.rs` checks root `tokenizer.json` first and falls back to `tokenizer-compat/tokenizer.json`.
- Real checkpoint (>5 GiB) downloads are gated behind explicit operator confirmation; all unit and GPU parity tests run on deterministic synthetic fixtures.

## Design Details

### Boundaries

- `crates/metal/kernels/nn_gated_hc.{metal,family}` + `crates/metal/src/nn/gated_hc.rs`: strictly generic Metal 3.1 kernels and encoder helpers (`grouped_rmsnorm_f32`, `hc_silu_scale_f32`, `hc_gated_mix_f32`, `hc_inject_scale_add_f32`, `gated_broadcast_mul_f32`, `dilated_conv1d_silu_add_f32`, `block_sparse_gqa_f32`, `scalar_sigmoid_gate_add_f32`).
- `crates/models/qwen4/`: owns `config.rs`, `mmap.rs`, `weights.rs`, `ple.rs`, `hc.rs`, `qsa.rs`, `vision.rs`, `chat.rs`, and `model.rs`.
- `crates/engine/src/qwen4_resident.rs` (+ `engine.rs`, `lib.rs`, `thinking.rs`): owns resident scheduling, RAM + SSD cold-tier `Qwen4PrefixCache`, reasoning-effort mapping, and vision preprocessing integration.
- `crates/genie/src/{main,adapter}.rs`: owns CLI auto-detection, UMA auto-context calculation, and `OutputFormat::QwenXml` selection.
- `tools/verify/`: registers the `gated_hc_block_sparse` GPU verification suite and negative controls covering every new Metal kernel.

### Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Folded vs separate HC `block_inject_weight` row ordering mismatch | Corrupts residual stream across all 40 layers | Verified rows `[0..hc_lowrank]` = `down`, `[hc_lowrank..hc_lowrank+hc_count]` = `inject`; test both checkpoint layouts against identical FP64 reference. |
| PLE n-gram hash mismatch or EOS window leak | Wrong Layer-1 residual injection | Implement exact SplitMix64 + nth-prime + EOS reset + optional checkpoint tensor verification; test against independent oracle. |
| PLE multi-GB tables inflating RSS or UMA auto-context | OOM on 36–64 GiB Macs | Lazy mmap row reader with bounded LRU cache; track `ple_disk_bytes` separately from `gpu_weight_bytes`. |
| QSA indexer RoPE dimension or block-boundary bug | Wrong top-k blocks selected past 2048 tokens | Reuse QSA `rotary_dim = 64` interleaved MRoPE `[11, 11, 10]` on `indexer_head_dim = 128`; test exact dense/sparse transition around `indexer_budget` with CPU-vs-GPU parity. |
| Blast radius to shipped models (`qwen3_5`, `inkling2`, `hy4_flash`) | Performance or correctness regression | Add new kernels only in a new `nn_gated_hc.metal` file; zero edits to existing `.metal` files or dispatch cutoffs; verify with `make verify` and workspace tests. |

### Commands

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
make lint
make lint commits main
make test cpu
make test convert
cargo test -p metal --test test_gated_hc_kernels
cargo test -p qwen4
cargo test -p engine qwen4
cargo test -p genie qwen4
make verify
make verify negative-control
```

### Project Structure

```text
crates/metal/
  kernels/
    nn_gated_hc.metal          # Generic gated HC, dilated Conv1d, block-sparse GQA kernels
    nn_gated_hc.family         # Eligible Apple Silicon GPU families (apple7..apple11, mac2)
  src/nn/
    gated_hc.rs                # Rust encoder wrappers & *_KERNEL manifest constants
  tests/
    test_gated_hc_kernels.rs   # GPU vs FP64 CPU parity + negative control tests

crates/models/qwen4/
  Cargo.toml
  src/
    lib.rs
    config.rs                  # qwen4_moe / qwen4_moe_text / qwen4_moe_vision / generation_config
    mmap.rs                    # Isolated read-only mmap wrapper (only module allowing unsafe)
    weights.rs                 # Zero-copy safetensors loader (all key prefixes, HC/MoE/PLE variants)
    ple.rs                     # SplitMix64 n-gram hasher + mmap lazy PLE row store + CPU oracle
    hc.rs                      # 4-stream GatedResidual CPU FP64 oracle & helpers
    qsa.rs                     # QSA compressed block indexer & sparse attention CPU FP64 oracle
    vision.rs                  # 27-layer ViT + 2x2 merger (GPU + CPU FP64 oracle)
    chat.rs                    # BPE tokenizer + Qwen4 Jinja template (reasoning_effort + tool XML)
    model.rs                   # Qwen4Model GPU forward, hybrid cache, Qwen4Checkpoint & codec
  tests/
    parity.rs                  # End-to-end deterministic CPU vs Metal GPU parity tests

crates/engine/src/
  qwen4_resident.rs            # Resident loop, Qwen4PrefixCache + ColdTier, vision & thinking hooks

tools/verify/src/
  kernels/                     # gated_hc_block_sparse verification suite + negative controls
```

### Code Style

Follow `AGENTS.md` naming conventions: capitalize only the first letter of acronyms (`Qsa`, `Ple`, `Gdn`, `Moe`, `Hc`, `Kv`, `Bf16`, `F32`, `Gpu`, `Cpu`), use `<Subject>Error` for error enums, define `*_KERNEL: &str` constants for every Metal dispatch, keep `crates/metal` strictly model-agnostic, and enforce `#![forbid(unsafe_code)]` outside `crates/models/qwen4/src/mmap.rs`.

### Implementation Plan

- [x] **T1 · Bring-Up Specification (`specs/2026-12-05-qwen4-bringup.md`)**
      Owns: `specs/2026-12-05-qwen4-bringup.md`
      Acceptance: Passes `python3 hack/lib/verify-specs.py` with exact math, boundaries, and Phase 1 / Phase 2 staging.
      Verify: `python3 hack/lib/verify-specs.py specs/2026-12-05-qwen4-bringup.md`

- [ ] **T2 · Model-Agnostic Metal Kernels & `tools/verify` Coverage**
      Blocked by: T1
      Owns: `crates/metal/kernels/nn_gated_hc.{metal,family}`, `crates/metal/src/nn/gated_hc.rs`, `crates/metal/src/nn.rs`, `crates/metal/tests/test_gated_hc_kernels.rs`, `tools/verify/**`
      Acceptance: Zero-warning `genie.metallib` compile; GPU vs FP64 CPU parity + negative control tests for all 8 kernels; `make verify` & `make verify negative-control` green with zero edits to existing `.metal` files.
      Verify: `cargo test -p metal --test test_gated_hc_kernels && make verify && make verify negative-control`

- [ ] **T3 · `crates/models/qwen4` Config, Zero-Copy Weights, Mmap PLE, HC, QSA, Vision & Chat**
      Blocked by: T1
      Owns: `Cargo.toml`, `crates/models/qwen4/Cargo.toml`, `crates/models/qwen4/src/{lib,config,mmap,weights,ple,hc,qsa,vision,chat}.rs`
      Acceptance: Parses all `qwen4_moe` checkpoint variants; rejects malformed configs/weights; passes CPU unit tests for PLE hashing & mmap lookup, 4-stream HC, QSA dense/sparse indexing, ViT vision, and Qwen4 chat/reasoning rendering.
      Verify: `cargo test -p qwen4 --no-default-features`

- [ ] **T4 · `Qwen4Model` GPU Forward Runtime, Hybrid Cache, Checkpointing & Full CPU-vs-GPU Parity**
      Blocked by: T2, T3
      Owns: `crates/models/qwen4/src/model.rs`, `crates/models/qwen4/tests/parity.rs`
      Acceptance: Deterministic CPU FP64/FP32 oracle vs Metal GPU parity across 4-stream HC, Layer-1 PLE lookup+conv1d+gating, GDN, QSA dense (`<= budget`) & sparse (`> budget`), 256-expert MoE + `shared_expert_gate`, ViT vision embedding, and multi-step decode + KV/GDN/PLE prefix-cache snapshot/restore.
      Verify: `cargo test -p qwen4`

- [ ] **T5 · Engine Resident, Prefix Cache + Cold Tier, and CLI/Server Wiring**
      Blocked by: T4
      Owns: `crates/engine/src/{qwen4_resident,engine,lib,thinking}.rs`, `crates/engine/Cargo.toml`, `crates/genie/src/{main,adapter}.rs`, `crates/genie/Cargo.toml`
      Acceptance: Auto-detects `qwen4_moe` / `qwen4_moe_text`, excludes offloaded PLE bytes from GPU auto-context, wires `Qwen4PrefixCache` + `ColdTier` SSD backing, supports `reasoning_effort` (`off/low/high/xhigh`), and passes full workspace lint and test gates.
      Verify: `make lint && make test cpu && make test convert && cargo test -p engine qwen4 && cargo test -p genie qwen4`

- [ ] **T6 (Phase 2) · Native `mtp.*` Speculative Drafter & `tools/convert` `qwen4_moe` Support**
      Blocked by: T5
      Owns: `crates/models/qwen4/src/mtp.rs`, `tools/convert/{manifest_qwen4.toml,convert/**,tests/**}`
      Acceptance: Standalone/inline `mtp.*` drafter with QSA rollback and lossless greedy parity; `tools/convert` pure-G64 dynamic quantization preserving `mtp.*` and externalized/per-head PLE tables.

### Test Plan

- [x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Unit tests
- `metal`: `test_gated_hc_kernels.rs` covering `grouped_rmsnorm_f32`, `hc_silu_scale_f32`, `hc_gated_mix_f32`, `hc_inject_scale_add_f32`, `gated_broadcast_mul_f32`, `dilated_conv1d_silu_add_f32`, `block_sparse_gqa_f32` (both partial and full sparse regimes with tail), and `scalar_sigmoid_gate_add_f32` vs FP64 CPU references plus negative controls.
- `qwen4` (CPU, `--no-default-features`): config parsing & malformed-config rejection, zero-copy loader across `model.*`/`model.language_model.*`/`language_model.model.*` prefixes, folded vs separate HC, `switch_mlp` vs `experts.gate_up_proj`, all 3 PLE layouts, SplitMix64 + nth-prime + EOS reset + mmap LRU lookup, HC FP64 oracle, QSA dense/sparse FP64 oracle, ViT bilinear pos-embed + 2D RoPE + merger oracle, and chat template `reasoning_effort` (`off/low/high/xhigh`) + tool XML rendering.
- `engine` / `genie`: `is_qwen4_directory`, `reasoning_effort` mapping, `Qwen4PrefixCache` RAM + `ColdTier` SSD round-trip + corrupt-record fail-open, and `probe_auto_context_input` excluding offloaded PLE bytes.

#### Integration tests
- `qwen4/tests/parity.rs` (Metal GPU vs FP64/FP32 CPU reference with explicit tolerances):
  - 4-stream HC mix & combine (both folded and separate weights)
  - Layer-1 PLE n-gram lookup + signed-sqrt gating + dilated causal Conv1d (multi-step state continuity)
  - GDN linear attention with sigmoid output gate (prefill + multi-step decode)
  - QSA full attention + compressed block indexer in both dense (`seq_len <= indexer_budget`) and sparse (`seq_len > indexer_budget`) regimes
  - 256-expert MoE (Q4/Q5/Q8G64 + BF16) + `shared_expert_gate`
  - 27-layer ViT vision embedding + 3D MRoPE injection
  - Full multi-layer model decode + `Qwen4Checkpoint` snapshot/restore + `to_bytes`/`from_bytes` codec parity (cold prefill vs restored prefix replay)

#### Verification gates
- `make verify` & `make verify negative-control` (including the new `gated_hc_block_sparse` suite)
- `make lint` (`cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, metallib check, `verify-specs.py`)
- `make lint commits main`
- `make test cpu` and `make test convert`

## Alternatives

1. **Run HC/PLE/QSA-sparse glue on CPU with per-layer GPU syncs**: Rejected because 80+ GPU-to-CPU command-buffer barriers per token would severely degrade decode throughput; 8 small Metal 3.1 kernels in a standalone `nn_gated_hc.metal` file keep decode single-command-buffer with zero blast radius to existing shaders.
2. **Eagerly upload PLE n-gram tables into GPU VRAM**: Rejected because even 4-bit PLE tables consume >10 GiB (and BF16 >40 GiB) while each token reads only 16 rows (~2 KiB); lazy mmap lookup with a bounded host LRU keeps RSS bounded and preserves UMA headroom for KV cache.
3. **Reuse `blocks::ihc` (`hy4_flash` unweighted RMSNorm iHC) directly for Qwen4**: Rejected because Qwen4's Gated Residual Hyper-Connections differ mathematically (grouped zero-centered RMSNorm `1 + w`, SiLU low-rank down/up projections, sigmoid stream gating, `2 * sigmoid(inject / hc_count)` residual injection, no per-stream cross-mixing matrix); implementing `crates/models/qwen4/src/hc.rs` keeps both architectures exact and simple.

## Open Questions

1. **Live checkpoint verification**: After Phase 1 synthetic CPU-vs-GPU parity is green, coordinate downloading a real `group_size = 64` checkpoint (`unsloth/Qwen4-35B-A3B-MLX-4bit` or `mlx-community/Qwen4-35B-A3B-4bit`) for live end-to-end greedy token parity and throughput benchmarking on Apple8 and Apple10.
2. **Phase 2 `tools/convert` PLE externalization**: Decide whether `tools/convert` should emit per-head `Q4G64` inline PLE tables (matching community G64 MLX checkpoints) or an externalized manifest alongside `mtp.*`.
