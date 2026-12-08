# Spec: MiniCPM5-15B-A2.5B (`minicpm5_moe`) Bring-Up and Converter Support

Status: Shipped
Type: Feature

## Summary

Add native Apple Silicon (Rust + Metal) inference support and `tools/convert` BF16-to-quantized conversion support for the `minicpm5_moe` (`MiniCPM5MoEForCausalLM`) sparse-MoE architecture (`openbmb/MiniCPM5-15B-A2.5B`). The runtime reuses Genie's existing model-agnostic `crates/metal` linear, gated-attention, RoPE, paged-KV, and split-gate/up grouped-MoE primitives with zero edits to tuned Metal shaders, loads both native `group_size = 64` (`BF16` scales/biases) and `group_size = 128` (`F32`/`BF16` scales/biases, via loader-side 2x metadata broadcast + `F32 -> BF16` cast with zero packed-weight repacking), wires `<think>` reasoning and XML `<function>/<param>` tool calling across `crates/engine`, `crates/server`, and `crates/genie`, and adds `tools/convert` support for stacking unstacked per-expert HF weights (`experts.{0..159}.{gate,up,down}_proj.weight`) into 3D `switch_mlp.{gate,up,down}_proj` tensors at Genie's canonical `group_size = 64` with `BF16` scales and biases.

## Motivation

### Goals

- Support `openbmb/MiniCPM5-15B-A2.5B` (`model_type: "minicpm5_moe"`, `architectures: ["MiniCPM5MoEForCausalLM"]`) natively in `genie generate`, `genie serve`, and `genie info`.
- Achieve exact mathematical parity (`100.0%` greedy token agreement against an independent FP64/FP32 CPU reference) across Layer 0 dense SwiGLU, Layers 1–27 sparse MoE (`160` routed experts, `top_k = 16`, sigmoid router + `e_score_correction_bias` + `norm_topk_prob` + `routed_scaling_factor = 3.66` + `1` shared expert), GQA (`32` Q heads, `2` KV heads, `head_dim = 128`) with per-head gated attention (`use_gated_attention = true`), full-head half-split RoPE (`rope_theta = 5_000_000`), multi-step decode, batched prefill, and paged KV prefix-cache reuse.
- Support Genie's canonical `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64` (`BF16` scales/biases), official `group_size = 128` checkpoints (`openbmb/MiniCPM5-15B-A2.5B-MLX`, `bits = 4`, `group_size = 128`, `F32` scales/biases) via loader-side 2x K-group metadata broadcast + `F32 -> BF16` cast with zero packed-weight repacking, and `BF16` / `F32` checkpoints via zero-copy `mmap`, including both stacked `switch_mlp.{gate,up,down}_proj` tensors and unstacked BF16 `experts.{0..E-1}.{gate,up,down}_proj.weight` checkpoints.
- Enforce a strict fail-fast rejection contract for unsupported quantization geometries (`group_size` outside `{64, 128}`, unsupported bit widths, or unsupported scale/bias dtypes such as `F16`).
- Add full `tools/convert` support for `minicpm5_moe` (`manifest_minicpm5.toml`, streaming expert stacking, `q4`/`q4-dynamic`..`q8-dynamic` mixed-precision presets, profile emission, and offline validation).
- Keep all existing tuned `crates/metal` kernels untouched so `qwen3_5`, `inkling2`, and `hy4_flash` have zero regression risk.

### Non-Goals

- Dedicated native Metal `group_size = 128` shaders (`group_size = 128` checkpoints execute directly on Genie's existing `G64` kernels via loader-side 2x metadata broadcast with zero packed-weight repacking; users seeking native `G64` mixed precision convert BF16 via `tools/convert`).
- Bringing up the `openbmb/MiniCPM5-15B-A2.5B-DSpark` (`Qwen3DSparkModel`, 5-layer, `block_size = 7`, confidence + Markov head) speculative drafter in Phase 1 (documented below as Phase 2 follow-up).
- Multimodal vision inputs (`minicpm5_moe` is a text-only causal language model).
- Mutating existing tuned `crates/metal` shaders or dispatch cutoffs in place.

## Proposal

Implement `crates/models/minicpm5` as a clean, isolated model crate (`#![forbid(unsafe_code)]` outside minimal vetted `mmap.rs`) composed strictly on top of existing `crates/metal`, `crates/cache`, and `crates/models/blocks` primitives. Wire it into `crates/engine` (`minicpm5_resident.rs` + `thinking.rs`), `crates/server` (`parsers/minicpm5_xml.rs`), and `crates/genie` (`adapter.rs` + `main.rs`), and extend `tools/convert` with `manifest_minicpm5.toml` and streaming per-layer expert stacking into 3D `switch_mlp` tensors.

### User Stories

#### Story 1
As an Apple Silicon developer, I want to convert `openbmb/MiniCPM5-15B-A2.5B` with `tools/convert` (`--preset q4-dynamic`) into a Genie `G64` checkpoint with stacked `switch_mlp` experts, so that it runs at full Metal 4 / Apple Silicon bandwidth efficiency without holding 28 GiB of BF16 weights.

#### Story 2
As an API user of `genie serve`, I want MiniCPM5's `<think>...</think>` reasoning blocks and `<function name="..."><param name="...">...</param></function>` (including `<![CDATA[...]]>`) tool calls parsed natively across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages, so that multi-turn agentic workflows and prefix caching work out of the box.

#### Story 3
As a Genie maintainer, I want `minicpm5_moe` to reuse Genie's existing `nn_moe_grouped`, `linear_dispatch`, `nn_attn_paged`, and `KvPagePool` primitives without editing any `.metal` shader, so that existing shipped models suffer zero blast radius.

### Core Features & Acceptance Criteria

1. **Architecture Contract (`minicpm5_moe` / `MiniCPM5MoEForCausalLM`)**:
   - Reference geometry (`openbmb/MiniCPM5-15B-A2.5B`):
     - `hidden_size = 2048`, `num_hidden_layers = 28`, `first_k_dense_replace = 1`
     - Layer `0`: dense SwiGLU MLP (`intermediate_size = 8192`)
     - Layers `1..27`: sparse MoE (`n_routed_experts = 160`, `num_experts_per_tok = 16`, `moe_intermediate_size = 512`, `n_shared_experts = 1`, `routed_scaling_factor = 3.66`, `norm_topk_prob = true`, `n_group = 1`, `topk_group = 1`)
     - Attention (all 28 layers): GQA `num_attention_heads = 32`, `num_key_value_heads = 2`, `head_dim = 128`, `use_gated_attention = true`, `attention_bias = false`, `mlp_bias = false`
     - RoPE: non-traditional half-split (`i` paired with `i + head_dim / 2`), full `rotary_dim = head_dim = 128`, `rope_theta = 5_000_000`, `rope_scaling = null` (or `rope_type = "default"`)
     - Norms: standard RMSNorm (`w * x / sqrt(mean(x^2) + eps)`, no `+1` offset), `rms_norm_eps = 1e-6`, no QK-norm
     - Vocabulary: `vocab_size = 130560`, `max_position_embeddings = 524288`, `tie_word_embeddings = false`
     - Special tokens: `bos_token_id = 0` (`<s>`), `eos_token_id = [1, 130073]` (`</s>`, `<|im_end|>`), `pad_token_id = 1`, `<|im_start|> = 130072`, `<think> = 8`, `</think> = 9`
   - Gated attention math: `q_proj(x)` produces `[T, num_attention_heads, 2 * head_dim]` where each head stores `[Q_h (head_dim), Gate_h (head_dim)]`. `Q` and `K` receive RoPE, scaled dot-product GQA computes `attn_out`, then `attn_out * sigmoid(Gate)` feeds `o_proj`.
   - MoE routing math:
     - `logits = x_f32 @ gate.weight_f32.T`
     - `scores = sigmoid(logits)`
     - `ranking = scores + e_score_correction_bias` (optional grouped top-k mask when `topk_group < n_group`)
     - Select `top_k` largest indices from `ranking` (ties broken by lower expert ID)
     - Gather `weights = scores[indices]` (raw `scores`, not `ranking`)
     - If `norm_topk_prob`, divide `weights` by `sum(weights) + 1e-20`
     - Multiply by `routed_scaling_factor`, sum expert SwiGLU outputs, and add `shared_experts(x)` when `n_shared_experts > 0`.

2. **Weight Formats, Loader-Side `G128 -> G64` Expansion & Rejection Contract**:
   - Zero-copy `mmap` loading (`Device::buffer_zero_copy_readonly`) for single-file (`model.safetensors`) and sharded (`model.safetensors.index.json`) checkpoints.
   - Supported quantized formats:
     - Native affine `group_size = 64` with `BF16` `scales` and `biases` at `4`, `5`, `6`, or `8` bits (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`) mapped zero-copy end-to-end.
     - Affine `group_size = 128` and/or `F32` `scales` and `biases` (such as `openbmb/MiniCPM5-15B-A2.5B-MLX`): packed `U32` weights remain **byte-identical and zero-copy `mmap`** (zero repacking), while `scales` and `biases` are broadcast 2x along the K-group axis (`1` group of `128` == `2` identical consecutive groups of `64`) and cast `F32 -> BF16` at load time (`0%` extra bytes for `G128 F32 -> G64 BF16`), reusing all existing `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64` + `W4A8` + Grouped MoE Metal kernels with zero new `G128` shaders.
     - Dense `BF16` and `F32` weights.
   - Routed expert layout:
     - Stacked 3D `model.layers.{i}.mlp.switch_mlp.{gate_proj,up_proj,down_proj}` (`weight` + optional `scales`/`biases`) loaded zero-copy into `MoeW13Weights::SplitAffine` / `SplitBf16` / `SplitF32`.
     - Unstacked HF `model.layers.{i}.mlp.experts.{0..E-1}.{gate_proj,up_proj,down_proj}.weight` (`BF16` / `F32`) stacked cleanly into contiguous 3D GPU buffers at load time so raw HF BF16 checkpoints also work directly.
   - Explicit fail-fast rejection contract:
     - Checkpoints declaring `quantization.group_size` outside `{64, 128}` (such as `group_size = 32`), unsupported bit widths, or unsupported `scales`/`biases` dtypes (such as `F16`) are rejected immediately during config/weight loading with a typed `MiniCpm5ConfigError` / `MiniCpm5WeightsError`.

3. **KV Cache, Prefix Cache, SSD `ColdTier` & Continuous Batching**:
   - Uses Genie's standard `KvPagePool` (`page_size = 32`, `num_layers = 28`, `num_kv_heads = 2`, `head_dim = 128`, `Bf16` default with optional `Int8` / `Fp32` via `--kv-format`).
   - Compact KV footprint: `28 * 2 * 2 * 128 * 2 = 28,672 bytes/token` (`~27.3 MiB` per 1K tokens in `Bf16`; `~14.0 MiB` per 1K tokens in `Int8`).
   - Full `cache::PrefixCache` radix tree sharing immutable `Arc<PhysicalPage>` pages zero-copy, paired with SSD `ColdTier` persistence and restart recovery (`NamespaceDigest`-scoped directory, non-blocking `PendingColdAdopt` when decode lanes are active, and bounded shutdown flush).
   - Staged `reclaim_hot_headroom` and `reclaim_for_pool_headroom` preserve reverse-attached intermediate checkpoints and concurrent sibling branches diverging beyond `2,048` tokens from a shared trunk, while spilling evicted conversations to `ColdTier` before freeing RAM and refusing destructive eviction when an oversized entry exceeds `hot_bytes`.
   - Multi-lane continuous batching (`c = 2..=8`) in `MiniCpm5Resident`:
     - Batched variable-length short prefill (`forward_prefill_batch`, `SHORT_BATCH_PREFILL_MAX_ROWS = 128`) and batched decode (`forward_decode_batch`, sharing all linear projections, Layer 0 dense SwiGLU, Layers 1–27 grouped MoE GEMV, fused `encode_rope_qkv_paged_batch_tree`, and `lm_head` across concurrent lanes).
     - Bounded-overtake SRPT prefill selection (`MAX_PREFILL_OVERTAKES = 4`), short-tail decode protection (`SHORT_TAIL_DECODE_MAX_ROUNDS = 10`), and `TimeDebtController` chunked prefill/decode interleaving (`MINICPM5_MIN_CONTENDED_CHUNK_ROWS = 128`).
   - Activation format throughput knobs (`--activation-format bf16|auto|int8|fp32`): exact `Bf16` default, while `Auto`/`Int8` unlock Apple10 MXU W4A8 linear dispatch (`LinearParams::with_w4a8`) and W4A8 grouped MoE prefill (`encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue`) alongside Metal 4 TensorOps split-KV paged prefill attention (`encode_attention_prefill_tensor_paged_split`) where eligible.

4. **Chat Template, `<think>` Reasoning & XML Tool-Call Parser**:
   - Renders `chat_template.jinja` via `minijinja` (with built-in fallback matching the official `openbmb/MiniCPM5-15B-A2.5B` template): leading `<s>`, `<|im_start|>{role}\n...<|im_end|>\n`, generation prompt `<|im_start|>assistant\n<think>\n` (or `<|im_start|>assistant\n<think>\n\n</think>\n\n` when `enable_thinking = false`), and `<tool_response>` wrapping for `role == "tool"`.
   - `crates/engine/src/thinking.rs` adds `ThinkingBoundary::from_minicpm5` for `<think>` / `</think>` token tracking and thinking-budget closure.
   - `crates/server/src/parsers/minicpm5_xml.rs` adds `OutputFormat::MiniCpm5Xml` parsing `<think>...</think>` reasoning and `<function name="..."><param name="...">...</param></function>` tool calls with `<![CDATA[...]]>` literal protection and XML entity decoding in both streaming and non-streaming modes.

5. **`tools/convert` Support (`minicpm5_moe`)**:
   - Committed `tools/convert/manifest_minicpm5.toml` classifying:
     - `moe_expert_projection`: `model.layers.*.mlp.switch_mlp.{gate_proj,up_proj,down_proj}.weight`
     - `dense_mlp_projection`: `model.layers.*.mlp.{gate_proj,up_proj,down_proj}.weight`
     - `shared_expert_projection`: `model.layers.*.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight`
     - `attention_projection`: `model.layers.*.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`
     - `embedding_and_head`: `model.embed_tokens.weight`, `lm_head.weight`
     - `preserve`: `model.norm.weight`, `model.layers.*.input_layernorm.weight`, `model.layers.*.post_attention_layernorm.weight`, `model.layers.*.mlp.gate.weight`, `model.layers.*.mlp.gate.e_score_correction_bias`
   - Presets:
     - `q4`: all quantized classes at `Q4G64`; `preserve` stays BF16/F32.
     - `q4-dynamic`: routed MoE experts at `Q4G64`; Layer 0 dense MLP, attention projections, and shared experts promoted to `Q6G64` (`Q8G64` for `q5-dynamic`/`q6-dynamic`); `embed_tokens` and `lm_head` preserved in `BF16`; norms, router `gate.weight`, and `e_score_correction_bias` preserved in `BF16`/`F32`.
     - `q5`, `q5-dynamic`, `q6`, `q6-dynamic`, `q8`, `q8-dynamic` supported consistently.
   - Streaming expert stacking in `drive.py`: detects unstacked `model.layers.{i}.mlp.experts.{0..E-1}.{gate_proj,up_proj,down_proj}.weight`, stacks one `(layer, proj)` group at a time into a contiguous 3D `[E, out_features, in_features]` tensor (`~320 MiB` peak buffer for `160 x 512 x 2048` BF16), quantizes directly to `Q4/Q5/Q6/Q8 G64` (or emits BF16 when demoted), and writes `model.layers.{i}.mlp.switch_mlp.{proj}.{weight,scales,biases}`.

6. **DSpark Speculative Drafter Follow-Up (Phase 2 Boundary)**:
   - `openbmb/MiniCPM5-15B-A2.5B-DSpark` (`0.80 GiB`, 5-layer `Qwen3DSparkModel`, `block_size = 7`, `target_layer_ids = [1, 7, 13, 19, 25]`, `enable_confidence_head = true`, `markov_rank = 256`, `mask_token_id = 5`) requires target hidden-state capture hooks plus a new confidence + Markov-head block-diffusion drafter crate.
   - Phase 1 ships full base model inference and conversion; Phase 2 will add DSpark drafter loading, hidden-state tap capture, and tree/block verification behind the unified `--speculative*` CLI surface.

### Notes / Constraints / Caveats

- **No `+1` RMSNorm offset**: Unlike `qwen3_5`, `minicpm5_moe` stores standard RMSNorm weights (`w`, not `w - 1`). Load weights directly as `f32` without adding `1.0`.
- **Zero `.metal` shader edits**: All operators reuse existing generic kernels in `crates/metal` (`encode_rmsnorm`, `encode_linear`, `encode_embed_gather`, `encode_split_qgate`, `encode_rope_q`, `encode_rope_k_paged`, `encode_cache_write_v_paged`, `encode_rope_qkv_paged_batch_tree`, `encode_attention_paged`, `encode_attention_split_online_paged`, `encode_attention_prefill_mma_paged`, `encode_attention_prefill_tensor_paged`, `encode_attention_prefill_tensor_paged_split`, `encode_mul_sigmoid`, `encode_swiglu_mul`, `encode_add`, `encode_moe_route_and_indirect_gemv_w13_with_epilogue`, `encode_moe_route_topk`, `encode_moe_bucketed_gemm_w13_with_epilogue`, `encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_epilogue`, `encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue`).
- **Grouped top-k routing (`topk_group < n_group`)**: MiniCPM5-15B-A2.5B sets `n_group = 1, topk_group = 1` (standard ungrouped sigmoid + bias top-16), which runs directly on GPU. When a custom config sets `1 <= topk_group < n_group`, the CPU reference implements grouped routing and the GPU path validates or routes cleanly without silently ignoring group bounds.
- **Zero-copy `unsafe` isolation**: Keep `unsafe` confined solely to `crates/models/minicpm5/src/mmap.rs`; every other module enforces `#![forbid(unsafe_code)]`.

### Boundaries

- **Always:** Follow `AGENTS.md` naming conventions (`MiniCpm5*`, `<Subject>Error`, no `UPPER2+` acronyms), keep `crates/metal` model-agnostic, keep commits clean Conventional Commits with `Signed-off-by:` trailers and `<= 72`-char body lines.
- **Ask first:** Downloading multi-GB checkpoints (>5 GiB), modifying shared `crates/metal` tuned kernels in place, or adding native `group_size = 128` kernels.
- **Never:** Modify tuned `qwen3_5`, `inkling2`, or `hy4_flash` kernels in place, push to remote, or commit host-specific paths or external engine names.

### Risks and Mitigations

- **High GQA ratio (`32:2 = 16:1`) in paged attention** -> Verified `attention_paged`, `attention_split_online_paged`, `attention_prefill_mma_paged`, and `attention_prefill_tensor_paged` all compute `kvh = h / (qheads / kheads)` for arbitrary ratios with `head_dim = 128`; test explicitly in GPU parity suite.
- **Split `switch_mlp` (`gate_proj` + `up_proj`) shard byte alignment** -> Use `MoeW13Weights::SplitAffine` / `SplitBf16` / `SplitF32`, which route through Genie's byte-addressed split MoE kernels (`supports_split_moe()`).
- **13,269-tensor unstacked HF checkpoint memory blowup during conversion** -> Group expert tensors by `(layer, proj)` in `drive.py` and stream-read/stack/quantize one projection (`160` experts = `~320 MiB` BF16) at a time.
- **CDATA & nested `</function>` inside XML tool parameters** -> Implement CDATA-aware tag scanning in `crates/server/src/parsers/minicpm5_xml.rs` and test split-chunk streaming boundaries.

## Design Details

### Commands

```sh
# Validate spec, formatting, clippy, and metallib
make lint

# Device-free workspace tests
make test cpu

# Real Apple Silicon GPU parity tests for minicpm5
cargo test -p minicpm5

# Converter unit tests (including minicpm5_moe stacking & manifests)
make test convert

# Metal kernel verification (regression guard)
make verify

# Commit style & DCO check
make lint commits main
```

### Project Structure

```text
crates/
├── models/
│   └── minicpm5/
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs
│           ├── config.rs
│           ├── mmap.rs
│           ├── weights.rs
│           ├── chat.rs
│           ├── reference.rs
│           └── model.rs
├── engine/src/
│   ├── minicpm5_resident.rs
│   ├── engine.rs
│   ├── lib.rs
│   └── thinking.rs
├── server/src/parsers/
│   ├── mod.rs
│   └── minicpm5_xml.rs
└── genie/src/
    ├── adapter.rs
    └── main.rs
tools/
└── convert/
    ├── manifest_minicpm5.toml
    ├── convert/
    │   ├── profile.py
    │   ├── manifest.py
    │   ├── drive.py
    │   └── validate.py
    └── tests/unit/
        └── test_minicpm5.py
specs/
└── 2026-12-05-minicpm5-bringup.md
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md): `UpperCamelCase` acronyms (`MiniCpm5Config`, `MiniCpm5WeightsError`, `KvFormat`, `MoeActivationKind`), `#![forbid(unsafe_code)]` outside `mmap.rs`, and explicit error enums (`<Subject>Error`).

### Implementation Plan

- [x] **T1 · Bring-Up Specification (`specs/2026-12-05-minicpm5-bringup.md`)**
      Verify: `python3 hack/lib/verify-specs.py`
- [x] **T2 · Model Crate (`crates/models/minicpm5`) — Config, Weights (G64 + G128->G64 Expansion + Unstacked Experts), Chat, FP64/FP32 Reference & Metal GPU Runtime**
      Verify: `cargo test -p minicpm5 && cargo test -p minicpm5 --no-default-features`
- [x] **T3 · Engine, Server (`MiniCpm5Xml` Parser) & CLI Wiring**
      Verify: `cargo test -p server -p engine -p genie`
- [x] **T4 · Converter Support (`tools/convert` Manifest, Expert Stacking & Offline Unit Tests)**
      Verify: `make test convert`
- [x] **T5 · Full Workspace Gates (`make lint`, `make test cpu`, `make test convert`, `make verify`, `make lint commits main`)**
      Verify: All commands pass with zero warnings/errors.

### Test Plan

- [x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- No Metal shader edits are required; `make verify` serves as a zero-regression verification gate.

#### Unit tests
- `minicpm5::config`: valid full, `G64`, and `G128` configs, default special tokens, rejection of malformed configs, unsupported `hidden_act`, unsupported `rope_scaling`, and unsupported `group_size` (e.g., `32`).
- `minicpm5::weights`: zero-copy `mmap` loading of stacked `Q4G64`/`Q8G64`/`BF16` checkpoints, loader-side `G128 F32 -> G64 BF16` 2x metadata broadcast with exact F32 vs BF16-cast dequant error checks across `Q4`/`Q5`/`Q6`/`Q8`, unstacked HF `experts.{0..E-1}` BF16 stacking, rejection of `group_size = 32` and `F16` scales/biases, and separate `non_expert_weight_bytes` / `routed_expert_weight_bytes` accounting.
- `minicpm5::chat`: Jinja template rendering (system/user/assistant/tool, `enable_thinking = true/false`, tool definitions, XML `<function>/<param>` with `<![CDATA[...]]>`).
- `minicpm5::reference` & `minicpm5::model`: deterministic CPU FP64/FP32 reference vs Metal GPU forward parity (`Q4G64`, `Q8G64`, `BF16` unstacked, and `Q4G128 F32` loader-expanded) covering Layer 0 dense SwiGLU, MoE sigmoid router + `e_score_correction_bias` + `routed_scaling_factor` + shared expert, gated attention Q+gate split + sigmoid gate, RoPE, multi-step decode, batched prefill (`M > 16`), paged KV prefix-cache reuse, and multi-lane (`c = 2`, `c = 4`) heterogeneous-length batched prefill + batched decode parity across `Fp32`/`Bf16`/`Int8` KV and `Fp32`/`Bf16`/`Auto`/`Int8` W4A8 activation formats.
- `server::parsers::minicpm5_xml`: streaming (1-char and arbitrary chunk boundaries) and non-streaming parsing of `<think>...</think>`, multiple `<function>` calls, `<![CDATA[...]]>` containing `</param>`/`</function>`, XML entities, malformed calls, and unknown tool rejection.
- `engine::minicpm5_resident` & `engine::thinking`: directory detection, `<think>`/`</think>` boundary handling, bounded-overtake SRPT and short-tail decode hold policy tests, `PrefixCache` + `ColdTier` hot/cold spillover and restart reload, reverse-attached checkpoint preservation, shared-trunk diverging branch protection, oversized-entry non-destructive budget guard, concurrent `c = 4` `Int8` KV + `Auto` W4A8 continuous batching, and `run_group` batched decode forward-count verification.
- `tools/convert/tests/unit/test_minicpm5.py`: config gating, `manifest_minicpm5.toml` classification, `q4`/`q4-dynamic`/`q8-dynamic` precision plans, streaming stacking of unstacked `experts.{0..E-1}` into 3D `switch_mlp`, BF16 & Q4G64 quantization parity, `build_profile`, and `validate_output`.

#### Integration tests
- `genie`: `is_minicpm5_model` detection, `probe_auto_context_input` KV rate calculation (`28 * 2 * 2 * 128` per token), and `ResidentEngine` output-format selection (`OutputFormat::MiniCpm5Xml`).

#### e2e tests
- End-to-end synthetic `MiniCPM5MoEForCausalLM` conversion via `tools/convert` -> loading and multi-turn generation + prefix-cache replay in `minicpm5` Metal GPU runtime. (Live `openbmb/MiniCPM5-15B-A2.5B` 27.96 GiB checkpoint smoke test is deferred pending explicit coordinator approval for multi-GB download.)

## Alternatives

1. **Add dedicated Metal `group_size = 128` and `F32` scale/bias shaders to `crates/metal`**: Rejected because 1 affine group of 128 equals 2 consecutive identical groups of 64 with byte-identical packed `U32` weights; loader-side 2x metadata broadcast + `F32 -> BF16` cast runs `group_size = 128` checkpoints directly on Genie's existing tuned `G64` + `W4A8` + Grouped MoE kernels at zero extra memory (`2 x BF16 == 1 x F32`) and zero shader blast radius, while `tools/convert` produces native `G64` mixed-precision checkpoints from BF16.
2. **Pre-interleave `gate_proj` and `up_proj` into `w13` during conversion**: Rejected because `crates/metal` already provides zero-copy `MoeW13Weights::SplitAffine` / `SplitBf16` kernels matching the canonical `switch_mlp.{gate_proj,up_proj,down_proj}` layout.

## Open Questions

None.
