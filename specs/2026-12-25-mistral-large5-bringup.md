# Spec: mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) Bring-Up

Status: Shipped
Type: Feature

## Summary

Onboard [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`mistral_large5`, 95.2B total / 6.7B active sparse LatentMoE multimodal reasoning model with a 1M context window, 3-stream wide residual, Gated DeltaProduct linear attention, NoPE sparse MQA with DSA indexing, 512-expert clamped `squared_relu` shortcut MoE, native 3-token MoE-MTP, and 30-layer Pixtral vision encoder) into Genie on Apple Silicon (Apple8, Apple9, and Apple10+). This feature adds model-agnostic native OCP `MXFP4` (`mode = "mxfp4"`, `bits = 4`, `group_size = 32`) Metal 3 and Metal 4 linear and `MoeSlotPool` kernels in `crates/metal`, adds a `#![forbid(unsafe_code)]` `crates/models/mistral_large5` runtime with Context-First Default-Lazy MoE streaming, lazy-loaded Pixtral vision (`0` UMA overhead for text-only traffic), Mistral `[THINK]` / `[TOOL_CALLS]` / `reasoning_effort` framing across OpenAI and Anthropic endpoints, and both native 3-token MTP and [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) speculative decoding. It also extends `tools/convert` to fold Mistral Megatron `params.json` + `tekken.json` checkpoints into canonical HF/MLX `mistral_large5` `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` packages (preserving native MXFP4 routed experts losslessly alongside BF16 vision and MTP weights) on an Apple M2 Ultra conversion host with staged private Hugging Face uploads, validates `4bit-dynamic` on Apple M5 Max via Genie's native `hf-hub`/Xet downloader against coding anti-collapse suites and perplexity (`livecodebench`, `humaneval`, `seceval`, `mmmu-pro`, `genie eval-ppl`), benchmarks and optimizes AgentX 128K throughput head-to-head against [`inferrax`](https://github.com/erfanzar/inferrax), and gates public release and [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) collection registration on verified `4bit-dynamic` quality.

## Motivation

[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Ecosystem Open-Weight License, commit `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, `58.98 GiB` across 4 safetensors shards, `60,861` tensors) is jointly pretrained by Mistral AI and NVIDIA through the Nemotron Coalition for high-volume agentic coding, tool automation, defensive security analysis, and 1M-context multimodal workflows.

Phase 0 remote inspection of `params.json`, `consolidated.safetensors.index.json`, shard headers, and the MLX reference layout [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) (commit `61c1d01de54b593656b7120aadff1bf0b321c20f`) established the exact architecture contract:

- **Hybrid 72-sublayer Megatron trunk folded to 40 canonical HF/MLX `mistral_large5` layers (`vocab_size = 262144`, `hidden_size = 3072`, `max_position_embeddings = 1048576`, `tie_word_embeddings = false`, `rms_norm_eps = 1e-5`, `unemb_logits_in_fp32 = true`):**
  - `hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"` (`32` GDP linear-attention sublayers `M`, `8` sparse MQA full-attention sublayers `*`, `28` LatentMoE sublayers `E`, `4` dense FFN sublayers `-`).
  - **Gated DeltaProduct (GDP) linear attention (32 layers):** `24` QK heads, `24` V heads, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4` (separate Q, K, V causal depthwise convolutions), `num_householder = 3` (rank-3 Householder state update per token), softplus decay (`A_log`, `dt_bias`), and Mamba2-style output gate (`wo_gate` + `o_norm`).
  - **NoPE Sparse-MQA + DSA Indexer (8 layers):** `num_attention_heads = 16`, `num_key_value_heads = 1` (pure MQA), `head_dim = v_head_dim = 256`, `nope = "nope"` (no positional encoding), and DeepSeek-style Sparse Attention indexer (`index_topk = 2048`, `index_n_heads = 4`, `index_head_dim = 128`, `rope_head_dim = 0`, `indexer_norm_eps = 1e-6`, `fp8_indexer = true`, `fp8_kv_cache = true`). With `1` KV head across `8` layers, 128K-context KV storage is only `~1.0 GiB` in `BF16` or `~0.5 GiB` in `Int8`.
  - **3-stream wide residual:** `num_residual_streams = 3`, `write_init_scale = 0.01`, `retention = {init: 0.999, max_forget: 0.1}`, with per-sublayer `reader.read_logit`, `writer.write_logit`, and `writer.discount.retention_logit`, plus final `wide_residual_readout.read_logit`.
  - **512-expert LatentMoE + Clamped `squared_relu` + Shortcut MoE (28 MoE layers + 4 dense FFN layers):** `n_routed_experts = 512`, `num_experts_per_tok = 10`, `moe_latent_size = 768` (`routed_expert_down_proj`, `routed_expert_norm`, `routed_expert_up_proj`), `moe_intermediate_size = 4096`, `n_shared_experts = 1` (`intermediate_size = 12288`), `shortcut_moe_pos1 = true`, `scoring_func = "sigmoid"`, `norm_topk_prob = true`, `use_load_balancing_bias = true`, `router_bias_space = "score"`, `routed_scaling_factor = 3.16`, and 2-matrix `squared_relu` (`w1`, `w2`, no `w3` gate) clamped by `activation_tanh_clamp_scale = 16.0`.
  - **Native 3-token MTP head (`num_nextn_predict_layers = 1`, `depth = 3`):** 1 full Sparse-MQA + 512-expert LatentMoE layer with `shortcut_moe = true`, `nope = "nope"`, and `dsa.topk = 2048` (`~1.69 GiB` in MXFP4 + BF16/Q8).
  - **Pixtral vision encoder (`vision_config.model_type = "pixtral"`, `~1.67B` params, `~3.11 GiB` BF16):** 30 layers, `hidden_size = 2048`, `intermediate_size = 6144`, `num_attention_heads = 16`, `head_dim = 128`, `patch_size = 14`, `max_image_size = 1540`, `spatial_merge_size = 2`, 2D RoPE (`rope_theta = 10000.0`), `SiLU` MLP, `pre_mm_projector_norm`, and `patch_merge` projector with `GELU(tanh)` (`adapter_bias = false`). Special tokens: `image_token_index = 10` (`[IMG]`), `image_break_token_id = 12`, `image_end_token_id = 13`.
  - **Tokenizer, chat framing, and alignment:** Tekken `n4-v6` (`262,144` vocab, `bos_token_id = 1`, `eos_token_id = 2`, `pad_token_id = 11`). Chat framing uses `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]{"reasoning_effort": "low|high|max"}[/MODEL_SETTINGS]` (default `high`; `none`/`minimal` map to `low`), `[INST]...[/INST]`, `[THINK]...[/THINK]`, `[TOOL_CALLS]<name>[ARGS]<json>`, and `[TOOL_RESULTS]...[/TOOL_RESULTS]`. Recommended stochastic sampling: `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`. Upstream shard 3 has unaligned `data_base % 16 == 8`; text norms are one-centered while vision `attention_norm` weights are near zero-centered (`mean = +0.0483`), requiring explicit per-family norm inspection and verification.
  - **Source precision and MXFP4 preservation:** All 512 routed experts across the 28 MoE layers and 1 MTP layer (`93.3%` of model parameters, `46.22 GiB`) ship natively in OCP `MXFP4` (`U8` packed E2M1 nibbles + per-32 `U8` `UE8M0` scales). Non-expert dense/attention layers ship in `BF16` with block-32 `F32` `qscale_weight` metadata (FP8-rounded in official serving); GDP linear layers ship in `BF16`.
  - **Community DFlash2 drafter ([`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), commit `58774b4a72a121a0ed1dfdb33de1504649b11a3f`, `1.843 GB` BF16, `81` tensors):** 5-layer `DFlash2DraftModel` (`4` sliding-window `4096` layers + `1` full NoPE layer), `hidden_size = 3072`, `intermediate_size = 12288`, `24` Q heads / `8` KV heads / `head_dim = 128`, `block_size = 16`, `mask_token_id = 999`, `conv_kernel_size = 4`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, `target_layer_ids = [0, 10, 19, 29, 39]`, `tap_mode = "block_readout"`.

Upstream official model-card benchmarks establish clear strengths and limitations:

| Benchmark | Mistral 5 Nano Preview (95.2B / 6.7B) | Inkling 2 Small (594B / 17B) | Qwen3.8-Flash-Next (125B / 6B) | Qwen4-35B-A3B (35B / 3B) | GLM-5.3-Flash (320B / 18B) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AA Intelligence Index v5.0.2** | **35.6** | 30.7 | 28.2 | 24.7 | – |
| AutomationBench-AA | **70.2** | 45.6 | 55.9 | 57.9 | – |
| Terminal-Bench 4.1 (II v5) | **32.8** | 13.6 | 24.2 | 21.2 | – |
| FrontierCode 2.0-AA | **28.2** | 25.4 | 27.1 | 16.1 | – |
| CritPt v2 Hard | **40.0** | 35.0 | 24.5 | 13.5 | – |
| AA-Omniscience Accuracy / Non-hallucination | 19.7 / **82.4** | **33.8** / 73.3 | 23.5 / 53.2 | 18.9 / 79.6 | – |
| HLE-Diamond | 24.6 | **28.7** | 16.3 | 11.1 | – |
| **AA Coding Agent Index v2.1** (Mistral Vibe) | 31.1 | – | – | – | **36.8** |
| FrontierCode 2.0 (Coding Agent) | **19.2** | – | – | – | 18.8 |
| **AA Cyber Index v1** (Defensive Security) | **64.4** | – | – | – | 49.9 |
| CWE-Bench / DeepsecBench F2 / CyberGym-E2E | **68.3 / 41.6 / 83.2** | – | – | – | 55.8 / 19.9 / 74.0 |

Known model limitations to preserve in documentation and evaluation:
- **Closed-book factual breadth:** Low `AA-Omniscience` accuracy (`19.7`) reflects conservative abstention (`82.4` non-hallucination).
- **Large multi-file repo Q&A and academic reasoning:** Trails 320B–594B models on `SWE-Atlas-QnA-AA` (`48.4` vs `57.3`), `HLE-Diamond`, and `GDP.pdf`.
- **Reasoning-loop and low-bit repetition risk:** `max` reasoning effort can emit 15K–30K thinking tokens and can enter repetitive reasoning or tool-call loops under aggressive quantization or very long multi-turn contexts.
- **Offensive cyber:** High refusal rates (`97.7%–100%`) make the model unsuitable for offensive security workloads.
- **Total weight footprint on Apple Silicon:** Full residency (`~50–55 GiB`) exceeds 32–48 GiB Macs and triggers macOS swap (`+5.20 GiB` in eager Apple MLX) even on a 64 GiB M5 Max. Lazy MoE streaming is mandatory for usable 32–64 GiB operation.

Strategic and research value for Genie:
1. Introduces reusable **OCP `MXFP4` Metal 3 and Metal 4 kernels** (avoiding lossy `MXFP4 -> BF16 -> Q4G64` double quantization on `93.3%` of parameters and unlocking direct compatibility with future OCP MXFP4 checkpoints and `oQ4e-mtp`).
2. Generalizes Genie's rank-1 Gated DeltaNet (`nn_gdn.metal`) to rank-`H` **Gated DeltaProduct (`H = 3`)** linear attention.
3. Validates Genie's **Context-First Default-Lazy MoE Streaming** ([2026-12-22-moe-lazy-streaming-and-qwen4.md](2026-12-22-moe-lazy-streaming-and-qwen4.md)), **DSA sparse attention** ([dsa.rs](../crates/metal/src/nn/dsa.rs)), and **SSD Cold Tier prefix caching** on a 95B/7B model at 128K AgentX context head-to-head against [`inferrax`](https://github.com/erfanzar/inferrax) (which reports `160.1–175.0 tok/s` warm decode in `23.2–25.0 GiB` RSS on a 64 GiB M5 Max using text-only SLRU expert caching and native MTP, without vision or SSD cold-tier prefix caching).
4. Evaluates **native 3-token MoE-MTP** versus **Tree-DFlash2 (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`)** on identical Apple Silicon hardware.

Codebase inspection identified seven concrete gaps in Genie today:
1. **No native `MXFP4` Metal runtime or `MoeSlotPool` support:** [source_formats.py](../tools/convert/convert/source_formats.py) decodes `MXFP4` only offline in Python; [linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs), [moe.rs](../crates/metal/src/nn/moe.rs), [moe_pool.rs](../crates/metal/src/nn/moe_pool.rs), and [metallib.rs](../crates/metal/src/metallib.rs) support affine `Q4`/`Q5`/`Q6`/`Q8`, `BF16`, and `F32`, not `mode = "mxfp4"` (`bits = 4`, `group_size = 32`).
2. **No rank-`H` Gated DeltaProduct (GDP), 3-stream wide residual, clamped `squared_relu` 2-matrix MoE, or NoPE 16:1 Sparse-MQA kernels:** Existing `nn_gdn`, `nn_ihc_engram`, `nn_moe_grouped`, and `nn_dsa_indexer` primitives cover rank-1 GDN, 4-stream iHC, 3-matrix SwiGLU/ClampedSwiGlu MoE, and MLA-coupled DSA, leaving model-agnostic generalizations to add without regressing shipped models.
3. **No `mistral_large5` model crate or Pixtral 30-layer vision runtime:** Genie lacks `crates/models/mistral_large5` for 40-layer hybrid GDP/Sparse-MQA/LatentMoE execution, lazy Pixtral ViT (`2D RoPE` + `patch_merge` `GELU(tanh)`), native 3-token MoE-MTP, and DFlash2 `block_readout` tap capture.
4. **No Mistral `[THINK]` / `[TOOL_CALLS]<name>[ARGS]<json>` / `[MODEL_SETTINGS]` parser and framing:** [thinking.rs](../crates/engine/src/thinking.rs) and [parsers/mod.rs](../crates/server/src/parsers/mod.rs) do not parse Mistral 5's bracketed reasoning/tool tokens or map `reasoning_effort` (`low|high|max`) into `[MODEL_SETTINGS]`.
5. **No `mistral_large5` resident engine, SSD Cold Tier state codec, or `genie plan` entry:** `crates/engine`, [planner.rs](../crates/genie/src/planner.rs), [startup_log.rs](../crates/engine/src/startup_log.rs), and [main.rs](../crates/genie/src/main.rs) do not recognize `model_type = "mistral_large5"` or serialize/restore GDP + sparse-MQA + DSA indexer prefix states across UMA and SSD Cold Tier.
6. **No `mistral_large5` converter adapter (`params.json` + `tekken.json` -> canonical MLX `mistral_large5` + lossless MXFP4 passthrough):** [cli.py](../tools/convert/cli.py) cannot fold Megatron 72-sublayer checkpoints, synthesize portable `tokenizer.json` + `chat_template.jinja` from `tekken.json`, or emit mixed `mode = "mxfp4"` + `mode = "affine"` dynamic checkpoints.
7. **No `inferrax` benchmark engine arm or `nemochonk-nano-95b` catalog entry in `tools/bench`:** [engines.py](../tools/bench/bench/engines.py) and [run.py](../tools/bench/run.py) do not yet include `inferrax` or `mistral_large5` performance/coding/vision/AgentX arms.

### Goals

1. **Model-agnostic OCP `MXFP4` and operator primitives in `crates/metal`:** Add universal Metal 3 (`genie.metallib`) and Apple10+ Metal 4 (`genie-tensor.metallib`) `MXFP4` linear and grouped 512-expert MoE kernels, extend `MoeSlotPool` and `PreadTransport` to stream `MXFP4` and affine experts with `0` double-residency, add rank-`H` Gated DeltaProduct (`H = 3`), 3-stream wide residual, clamped `squared_relu` 2-matrix MoE, and NoPE Sparse-MQA + DSA indexer (`topk = 2048`) primitives, and register all new kernels in [attribution.rs](../crates/metal/src/attribution.rs) and [kernels.rs](../tools/verify/src/kernels.rs) (`make verify` + negative controls) with `0%` regression on shipped models.
2. **Exact `mistral_large5` text, lazy Pixtral vision, and dual-speculator runtime (`crates/models/mistral_large5`):** Implement a `#![forbid(unsafe_code)]` runtime supporting canonical HF/MLX `mistral_large5` checkpoints (`MXFP4` + `Q4`/`Q5`/`Q6`/`Q8` affine + `BF16`, including direct loading of `gpustack` packages and community `oQ4e-mtp`), Context-First Default-Lazy MoE streaming (`< 1.0 s` cold wake, `0` cold expert reads), lazy-loaded 30-layer Pixtral vision (`ensure_vision_encoder`, `0 B` UMA when text-only), native 3-token MoE-MTP, and `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`block_readout` taps `[0, 10, 19, 29, 39]`), achieving `100.0%` greedy token parity and Layer-by-Layer / full-vocab logit parity against an independent reference across text, `> 2048` DSA-crossing prompts, prefix-cache replay, vision, MTP, and DFlash2.
3. **Production serving, prefix caching, and native HF Hub download:** Wire `mistral_large5` into `genie serve`, `genie generate`, `genie plan`, `genie eval-ppl`, `genie attach`, and `genie detach`, downloading private and public repositories via Genie's native `hf-hub`/Xet path ([hub.rs](../crates/genie/src/hub.rs)) with `HF_TOKEN`. Serve OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) endpoints with continuous batching, `reasoning_effort` (`low`/`high`/`max`), `[THINK]` separation, `[TOOL_CALLS]` parsing, `image_url` inputs, and UMA + SSD Cold Tier prefix caching up to 1M context.
4. **M2 Ultra conversion, staged private upload, and M5 Max anti-collapse verification:** Extend `tools/convert` to convert `mistralai/NemoChonk-Nano-95B-A7B-Preview` (preserving native MXFP4 routed experts losslessly, quantizing non-expert trunk dynamically across `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` with `--preserve-sensitive` / `--method awq` fallback if needed, retaining BF16 vision and MTP weights, synthesizing portable `tokenizer.json` + `chat_template.jinja`, and optionally bundling `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`) on an Apple M2 Ultra conversion host, upload `4bit-dynamic` initially as a **private** Hugging Face repository via `HF_TOKEN`, pull it on Apple M5 Max via Genie's `hf-hub`/Xet downloader, and verify coding quality, multimodal sanity, collapse counts, and teacher-forced perplexity (`livecodebench`, `humaneval`, `seceval`, `mmmu-pro`, `genie eval-ppl`) against `8bit-dynamic` and `oQ4e-mtp` over paired `item_id` intersections.
5. **AgentX performance optimization vs `inferrax`, gated publication, and living KB update:** Profile Genie on M5 Max via `GENIE_TRACE_ATTRIBUTION`, maximize single-stream and concurrent performance across lazy MoE streaming, native MTP, and DFlash2 without magic constants, benchmark AgentX 128K head-to-head against [`inferrax`](https://github.com/erfanzar/inferrax) on identical weights, back-propagate verified Metal findings to [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md), and only after `4bit-dynamic` passes anti-collapse and perplexity gates flip `4bit-dynamic` to public, upload `5bit-dynamic` and `8bit-dynamic`, and register all three repositories in [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

### Non-Goals

- Loading raw un-converted Mistral Megatron `params.json` + `tekken.json` checkpoints directly inside the Rust runtime (`tools/convert` performs the one-time offline fold into canonical HF/MLX `mistral_large5`).
- Re-quantizing native MXFP4 routed experts upward to `5bit`/`8bit` affine in standard dynamic presets (doing so doubles disk and NVMe streaming I/O with zero information gain; affine expert loading remains supported for third-party checkpoints only).
- Adding lossy cache-biased MoE routing, missed-expert dropping, or 2-bit approximate LM heads.
- Adding model-branded CLI flags (such as `--mistral5-*` or `--nemochonk-*`) or new HTTP API endpoints.
- Supporting audio or video inputs for NemoChonk-Nano (upstream modality is text + image in, text out).
- Embedding closed Artificial Analysis harnesses (`FrontierCode 2.0-AA`, `SWE-Atlas-QnA-AA`, `CWE-Bench-AA`) or Docker-based `Terminal-Bench` into `tools/bench`.
- Publishing any quantized repository publicly or modifying [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) before `4bit-dynamic` passes M5 Max anti-collapse and perplexity gates.
- Committing weights, datasets, credentials, hostnames, IP addresses, local filesystem paths, or local reports into Git.

## Proposal

Execute the bring-up strictly through the 8-phase [genie-model-bringup](../.agents/skills/genie-model-bringup/SKILL.md) workflow while maintaining strict two-tier kernel ownership:

1. **Model-agnostic Metal primitives (`crates/metal`):** Add dual-tier `MXFP4` (`genie.metallib` Metal 3 + `genie-tensor.metallib` Apple10+ Metal 4) linear and grouped 512-expert MoE kernels, `MoePoolStorage::Mxfp4` inside [moe_pool.rs](../crates/metal/src/nn/moe_pool.rs), rank-`H` Gated DeltaProduct (`nn_gdp.metal`), 3-stream wide-residual combine/readout, clamped `squared_relu` 2-matrix MoE activation (`MoeActivationKind::ClampedSquaredRelu`), and NoPE 16:1 Sparse-MQA + DSA indexer kernels (`nn_dsa_indexer` generalization). Keep all names strictly operator-based with zero model brand identifiers.
2. **Model runtime (`crates/models/mistral_large5`):** Implement a `#![forbid(unsafe_code)]` crate covering `config.rs`, alignment-safe `weights.rs` (zero-copy `mmap` when 16B-aligned, `PreadTransport` aligned fallback with `genie: warning:` and zero double-residency when unaligned, lazy `ExpertDiskIndex` for Context-First Default-Lazy MoE streaming), `model.rs` (exact `M = 1` FP32-state oracle path first, then chunked prefill, paged MQA KV + DSA indexer + GDP state checkpoints, native 3-token MoE-MTP, and DFlash2 `block_readout` taps), and lazy `vision.rs` (30-layer Pixtral ViT with 2D RoPE and `patch_merge` `GELU(tanh)`).
3. **Engine, Prefix Cache, Server, and CLI (`crates/engine`, `crates/cache`, `crates/vision`, `crates/server`, `crates/genie`):** Add `MistralLarge5Resident` with continuous batching, EWMA chunked prefill, UMA + SSD Cold Tier prefix caching (`NamespaceDigest`-scoped codec for 8 MQA KV layers, DSA indexer keys, and 32 GDP recurrent states), `ExpertHotsetTracker` v2 persistence, `[THINK]` / `[TOOL_CALLS]` / `[MODEL_SETTINGS]` parsing, `genie plan` geometry budgeting, and unified `--speculative*` selection between native MTP and bundled DFlash2.
4. **Converter, Benchmark, and Staged Publication (`tools/convert`, `tools/bench`, `docs/`):** Add `manifest_mistral_large5.toml` and `tools/convert/convert/models/mistral_large5.py` supporting Megatron-to-MLX folding, `tekken.json` -> `tokenizer.json` synthesis, lossless MXFP4 routed-expert passthrough, dynamic non-expert trunk quantization (`4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic`, `--preserve-sensitive`, `--method awq`), DFlash2 bundling, and validation-gated staged private/public HF Hub upload. Add `inferrax` engine support and `nemochonk-nano-95b` catalog entries to `tools/bench` for coding anti-collapse eval (`livecodebench`, `humaneval`, `seceval`, `mmmu-pro`), `genie eval-ppl`, and AgentX 128K comparison.

### User Stories

#### Story 1
As a model maintainer, I want `tools/convert` on an Apple M2 Ultra conversion host to fold `mistralai/NemoChonk-Nano-95B-A7B-Preview` into validated canonical HF/MLX `mistral_large5` `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints (preserving native MXFP4 routed experts, BF16 Pixtral vision, native MTP, and optional DFlash2 drafter) and upload them initially as private Hugging Face repositories via `HF_TOKEN`, so that unverified weights are never exposed publicly.

#### Story 2
As a Genie developer, I want to download the private `4bit-dynamic` repository onto Apple M5 Max through Genie's native `hf-hub`/Xet downloader and evaluate coding accuracy, multimodal sanity, collapse counters, and teacher-forced perplexity (`livecodebench`, `humaneval`, `seceval`, `mmmu-pro`, `genie eval-ppl`) against `8bit-dynamic` and `oQ4e-mtp`, so that I confirm expected perplexity and zero quantization collapse before publication.

#### Story 3
As a Genie end user on a 32–64 GiB Mac, I want `genie serve`, `genie generate`, and `genie plan` to run `NemoChonk-Nano-95B-A7B-Preview` with Context-First Default-Lazy MoE streaming (`< 1.0 s` wake, `0` swap), lazy Pixtral vision (`0` UMA cost for text-only traffic), `reasoning_effort`, `[THINK]` separation, `[TOOL_CALLS]` parsing, and UMA + SSD prefix caching across OpenAI and Anthropic endpoints, so that long-horizon coding and vision workflows work reliably out of the box.

#### Story 4
As a performance engineer, I want to maximize `NemoChonk-Nano-95B-A7B-Preview` throughput on Apple M5 Max using native MXFP4 Metal 4 kernels, lazy MoE streaming, native 3-token MTP, and `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, compare AgentX 128K performance head-to-head against `inferrax`, and record verified Metal findings back into `genie-metal-kernels-overview`, so that Genie reaches peak hardware efficiency without magic-constant overfitting.

#### Story 5
As a model publisher, I want to flip `4bit-dynamic` to public, upload `5bit-dynamic` and `8bit-dynamic`, and register all three repositories in [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) only after `4bit-dynamic` clears every correctness, coding, and perplexity gate, so that community releases meet Genie quality standards.

### Core Features & Acceptance Criteria

1. **Model-Agnostic OCP `MXFP4` and Operator Primitives (`crates/metal`, `tools/verify`)**
   - Add dual-tier `MXFP4` (`E2M1` nibbles + per-32 `UE8M0` `u8` scales, `WeightFormat::Mxfp4`) linear and grouped 512-expert MoE kernels: pure Metal 3 in `crates/metal/kernels/*.metal` (`genie.metallib`, Apple7–Apple11) and Apple10+ Metal 4 `mpp::tensor_ops` in `*_tensor.metal` paired with `*_tensor.family` and `*_tensor.tensor` (`genie-tensor.metallib`).
   - Add `MoeW13Layout::Single` and `MoeSlotPrecision::Mxfp4` (`MoePoolStorage::Mxfp4`) to [moe_pool.rs](../crates/metal/src/nn/moe_pool.rs) with `0 B` `w3`/`biases`, `16`-byte aligned slot offsets (`dst_offset % 16 == 0`, validating `out_features * (in_features / 32) % 16 == 0`), demand-paged anonymous VM backing (`include_in_residency = false`), in-place `FullResident` promotion, and `0 B` staging overhead.
   - Add model-agnostic rank-`H` Gated DeltaProduct (`H = 3`, separate Q/K/V depthwise conv1d `kernel = 4` + non-commutative 3-step Householder recurrence + Mamba2 output gate), 3-stream wide residual (`reader`/`writer`/`retention`), `MoeActivationKind::ClampedSquaredRelu` (`w1`/`w2` 2-matrix MoE with `tanh_clamp_scale`, passing `moe_latent_size = 768` to `MoePlanParams.hidden_size`), unpooled token-level (`block_size = 1`, `rope_head_dim = 0`, `index_n_heads = 4`) micro-batched (`16..=64` query rows) DSA indexer + `page_table`-aware `dsa_mqa_paged_hd256_{bf16,int8}` on `KvPagePool`, and `dflash.metal` GQA `repeat = 3` Split-KV + per-layer NoPE support.
   - Register every new kernel in `is_tensor_kernel_name` (`crates/metal/src/nn.rs`), `is_in_metallib_registry` ([linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs)), [metallib.rs](../crates/metal/src/metallib.rs) (forbidden-`_m1.._m15` checks), `wrapper_fallbacks`, [attribution.rs](../crates/metal/src/attribution.rs) (under its true `KernelFamily`, with unit tests), and [kernels.rs](../tools/verify/src/kernels.rs) (advancing suites `37 -> 39`) so non-TensorOps Apple8/Apple9 hosts skip `TENSOR_METALLIB` cleanly without `GpuError::MissingKernel`.
   - **Acceptance criteria:** `make build metallib` succeeds with `0` compiler warnings; `make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` passes on every new kernel (including negative controls that perturb `UE8M0` scales, Householder step order, DSA top-k indices, and `tanh_clamp_scale`, which MUST fail); `MTL_DEBUG_LAYER=1` reports zero validation errors; existing shipped model kernel microbenchmarks stay within `<= 1.0%` noise floor.

2. **Exact `mistral_large5` Runtime, Lazy Pixtral Vision, and Phase 3 Oracle Parity (`crates/models/mistral_large5`)**
   - Enforce `#![forbid(unsafe_code)]` across `crates/models/mistral_large5`, reusing `metal::io::PreadTransport` ([io.rs](../crates/metal/src/io.rs)) for unaligned safetensors shards (`data_base % 16 != 0`) with a `genie: warning:` log and zero double-residency, verified by a synthetic `data_base % 16 == 8` regression test.
   - Parse canonical HF/MLX `mistral_large5` `config.json` and `generation_config.json`, validating 40 layers, `layer_types` (32 `linear_attention`, 8 `full_attention`), `ffn_layer_types` (28 `moe`, 4 `dense`, 8 `none`), `index_topk = 2048`, `num_residual_streams = 3`, `linear_num_householder = 3`, `n_routed_experts = 512`, `num_experts_per_tok = 10`, `moe_latent_size = 768`, `activation_tanh_clamp_scale = 16.0`, `mtp_config`, and `vision_config` (`pixtral`, 30 layers).
   - Load mixed `MXFP4` (both canonical MLX `U32` `[..., in / 8]` and `U8` `[..., in / 2]`) + affine `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64` + `BF16`/`F32` weights seamlessly (including direct loading of `gpustack` packages and community `oQ4e-mtp`), detect per-family norm centering via [blocks/src/lib.rs](../crates/models/blocks/src/lib.rs) (explicitly handling text one-centered norms vs Pixtral vision norms), and never silently drop dynamic mixed-precision tensors onto unannotated slow paths (annotate any remaining fallback with `// SLOW PATH (...):`).
   - Integrate Context-First Default-Lazy MoE Streaming ([2026-12-22-moe-lazy-streaming-and-qwen4.md](2026-12-22-moe-lazy-streaming-and-qwen4.md)) over the 28 trunk MoE layers with `0` cold routed-expert reads at `open()` (`< 1.0 s` wake), `ExpertHotsetTracker` v2 persistence, and `100.0%` lossless parity across all cache caps down to `slots == top_k` (`10`) and across `Streamed -> FullResident` promotion.
   - Implement lazy-loaded 30-layer Pixtral ViT (`ensure_vision_encoder(&mut self)`, mirroring [hy4_flash/src/model.rs](../crates/models/hy4_flash/src/model.rs) and reusing `BIDIR_ATTN_{TENSOR,MMA}_D128_BF16_KERNEL`) with downscale-only longest-edge `1540` resize snapped to `28 px` (`crates/vision`), OpenCLIP RGB normalization, 2D axial RoPE, `spatial_merge_size = 2`, `pre_mm_projector_norm`, `patch_merge` `GELU(tanh)`, and exact `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` token injection; consume `0 B` vision UMA during text-only serving.
   - **Acceptance criteria:** Phase 3 `M = 1` FP32-residual forward pass matches an independent Python `mlx`/`transformers` reference layer-by-layer and achieves `100.0%` greedy token parity (`temp = 0`) across short, `> 2048` DSA-crossing, multi-turn, and multimodal image prompts before batched/fused optimizations are enabled; streamed execution matches `--no-expert-streaming` (`FullResident`) `100.0%` on greedy tokens.

3. **Dual Speculative Decoding: Native 3-Token MoE-MTP and DFlash2 (`crates/models/mistral_large5`, `crates/models/dflash2`, `crates/spec`, `crates/engine`)**
   - Implement native 3-token MoE-MTP (`mtp_layers.0`, Sparse-MQA + 512E LatentMoE + DSA `topk = 2048`, `depth = 3`, loaded only when native MTP is active) with exact state rollback/compaction on rejection for both GDP recurrent states and MQA/DSA caches.
   - Support [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) via `crates/models/dflash2` (`layer_types` mixed `4×sliding_attention (4096) + 1×full_attention` with active-`max_context`-bounded/paged Layer 4 KV and variable-length snapshots, `no_rope_layers: [4]` skipping RoPE strictly on Layer 4, GQA `24/8` `repeat = 3` Split-KV attention, `tap_mode = "block_readout"` on `[0, 10, 19, 29, 39]`, `block_size = 16`, `mask_token_id = 999`, `CandidateSelector` Tree-DFlash2, `conv_kernel_size = 4`, `conv_group_size = 16`, untied target `lm_head` reuse, and fail-closed config validation in [dflash2/src/config.rs](../crates/models/dflash2/src/config.rs)).
   - Route both drafters exclusively through unified `--speculative*` flags and `discover_model_speculator` (`<model>/speculator/` -> `speculative_config.model` -> `<model>/dflash2/` -> native `mtp` fallback), with `genie plan` accurately budgeting active drafter UMA vs `LookupIndex` fallback and `required_mistral_large5_kernels()` covering both target and drafter formats.
   - **Acceptance criteria:** `100.0%` greedy token parity between baseline decode, native 3-token MTP, and DFlash2 across single-stream and concurrent (`c = 2, 4`) lanes (including `> 4,500`-token context verifying Layer 4 NoPE full attention); zero leaked/corrupted GDP or DSA state on partial draft rejection.

4. **Paged Prefix Cache, SSD Cold Tier, Continuous Batching, and Multi-Protocol Server (`crates/engine`, `crates/cache`, `crates/server`, `crates/genie`)**
   - Back the 8 full-attention Sparse-MQA layers with demand-paged `KvPagePool` (`Bf16` default, optional `Int8`) plus DSA indexer key storage, capture compact checkpoints for the 32 GDP recurrent states and separate Q/K/V conv1d lags at periodic aligned strides and turn/LCP boundaries, and persist active `mtp_layers.0` 9th MQA/DSA prefix caches + trailing `pending_hidden` alongside DFlash2 variable-length snapshots (3-stream wide residual is purely intra-token and carries `0 B` cross-token state).
   - Wire SSD Cold Tier (`cache::cold::ColdTier`) using content-addressed page chunks (keeping per-record manifests well below `ColdTier::DEFAULT_QUEUE_BYTES = 64 MiB` even at 128K–1M context) with a versioned, bounds-checked `to_bytes`/`from_bytes` state codec scoped by `NamespaceDigest`, honoring `--no-prefix-cache-cold`, `--prefix-cache-disk-quota`, geometry-derived hot-budget sizing (`KV + DSA indexer + GDP + drafter` bounded by `uma_remaining / 4`), clean `Drop` flush, and `PrefixCacheSummary.cold_tier`.
   - Support Mistral 5 chat framing (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]{"reasoning_effort": "low|high|max"}`, `[INST]`, `[IMG]`), streaming `[THINK]...[/THINK]` separation ([thinking.rs](../crates/engine/src/thinking.rs), handling `reasoning_effort = "low"` non-thinking starts), and JSON-native `[TOOL_CALLS]<name>[ARGS]<json>` parsing ([parsers/mod.rs](../crates/server/src/parsers/mod.rs), extending `ParsedCall` with pre-typed JSON arguments so XML `typed_value` heuristics never coerce JSON strings like `"123"`/`"true"` on unoffered or `anyOf` tools) across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages, plus `genie serve`, `genie generate`, `genie plan` (transparently accounting for `28` trunk MoE layers and lazy `3.11 GiB` vision reserve vs text-only footprint), `genie eval-ppl`, and native `hf-hub`/Xet private/public downloads (`HF_TOKEN`).
   - **Acceptance criteria:** `100.0%` greedy parity between cold prefill, hot prefix-cache replay, and SSD Cold Tier restore (including `>= 8,192`-token payloads exceeding `64 MiB` total state with active Native MTP, corrupt-record fail-open, and restart recovery tests); `genie plan` matches runtime UMA sizing identically; all OpenAI and Anthropic SSE streaming, tool-call, reasoning-effort, and `image_url` integration tests pass.

5. **Converter Adapter, Portable Tokenizer Packaging, and Staged Hub Upload (`tools/convert`)**
   - Extend `drive.py` (`consolidated.safetensors.index.json`), `profile.py` (`params.json` + `tekken.json`), and `validate.py` (mixed `affine` `G64` + `mxfp4` `G32` `U8` `.scales` without `.biases`), and add `tools/convert/manifest_mistral_large5.toml` and `tools/convert/convert/models/mistral_large5.py` to convert [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) into canonical HF/MLX `mistral_large5` (`config.json`, 40 folded layers, `switch_mlp`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `preprocessor_config.json`, `processor_config.json`).
   - Preserve native OCP `MXFP4` routed experts (`switch_mlp.{w1,w2}` across all 28 MoE layers + 1 MTP layer) losslessly as canonical MLX `U32` `[512, out, in / 8]` + `U8` `[512, out, in / 32]` (`mode = "mxfp4", bits = 4, group_size = 32`, rejecting `UE8M0 == 0xFF`, streamed per expert without double-quantization); preserve BF16 Pixtral vision tower and sensitive routers/norms/wide-residual weights in `BF16`; apply FP8 source rounding where upstream `qscale_weight` specifies block-32 FP8 serving semantics; quantize non-expert trunk projections by preset (`q4-dynamic`, `q5-dynamic`, `q8-dynamic`) with `--preserve-sensitive <gates|sensitive|trunk|non-expert>` and `--method awq` support if anti-collapse recovery is required.
   - Synthesize a portable Hugging Face `tokenizer.json` (preserving all `1,000` Tekken `n4-v6` special slots `0..999`, including `mask_token_id = 999`, and the `+1000` BPE rank offset) and pure-Jinja2 `chat_template.jinja` from `tekken.json` (`0` mismatches verified against Mistral's reference Tekken tokenizer and `AutoTokenizer.from_pretrained(..., trust_remote_code=False)`).
   - Support `--speculator` bundling for `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, `--source-repo` / `--speculator-source-repo` model-card provenance (`base_model`, `base_model_relation: quantized`, license `mistral-5-ecosystem-open-weight-license`), `tools/convert validate` (`0` findings), and staged `--private` Hub upload via `HF_TOKEN` into `gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-{4,5,8}bit-dynamic` with collection sync to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).
   - **Acceptance criteria:** Unit tests run offline with stdlib-only synthetic fixtures (`0` failures); live conversion on the Apple M2 Ultra host passes `tools/convert validate` with `0` findings and `0` tokenizer mismatches; `4bit-dynamic` uploads cleanly as a private HF repository via `HF_TOKEN`.

6. **M5 Max Anti-Collapse Coding Evaluation, AgentX Optimization vs `inferrax`, and Gated Publication (`tools/bench`, `docs/`, Living KB)**
   - Pull the private `4bit-dynamic` checkpoint onto Apple M5 Max (64 GiB) exclusively through Genie's native `hf-hub`/Xet downloader (`HF_TOKEN`).
   - Run time-bounded, seed-pinned accuracy and anti-collapse evaluations (`livecodebench`, `humaneval`, `seceval`, `mmmu-pro`) and teacher-forced perplexity (`genie eval-ppl` on deterministic code and prose corpora), comparing `4bit-dynamic` against `8bit-dynamic` and `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` over exact paired `item_id` intersections while recording `repetition_collapse_count`, `truncated_thinking_count`, and `empty_answer_count`.
   - If `4bit-dynamic` shows measurable coding degradation (`> 2.0 pp` paired drop on `livecodebench` or `humaneval`), abnormal perplexity inflation (`> +3%` relative PPL vs `8bit-dynamic` / `oQ4e-mtp`), or elevated repetition collapse, run `--preserve-sensitive` (`gates` / `trunk`) or `--method awq` A/B recovery on the non-expert trunk before release.
   - Add an `inferrax` engine driver and `nemochonk-nano-95b` catalog entries to `tools/bench`; profile Genie with `GENIE_TRACE_ATTRIBUTION` across `c = 1`, `c = 4`, and `>= 1K` prefill on Apple M5 Max (and Apple M2 Ultra where available); optimize verified hardware bottlenecks (bandwidth, occupancy, fusion, sync elimination, native MTP vs DFlash2); run head-to-head **AgentX 128K** (`c = 2`, aligned sampling, identical weights) and core microbenchmarks against `inferrax`.
   - Update all touched documentation ([tools/convert/README.md](../tools/convert/README.md), [docs/convert.md](../docs/convert.md), [tools/bench/README.md](../tools/bench/README.md), [docs/bench.md](../docs/bench.md), [docs/serve.md](../docs/serve.md), and generated checkpoint `README.md`) and back-propagate every hardware-verified Metal finding into [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).
   - **Acceptance criteria:** `4bit-dynamic` passes paired coding accuracy, `mmmu-pro` sanity, collapse-rate, and perplexity gates on M5 Max; AgentX 128K comparison against `inferrax` completes with zero error requests and reproducible `summary.md` / `results.json`; only after gates pass, `4bit-dynamic` is flipped to public, `5bit-dynamic` and `8bit-dynamic` are uploaded, and all three repositories are registered in [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

### Notes / Constraints / Caveats

- **Two-tier kernel ownership:** Keep `crates/metal` strictly model-agnostic (naming kernels by mechanism, precision, and schedule, e.g., `mxfp4_*`, `gdp_*`, `wide_residual_*`, `dsa_mqa_*`, never `mistral5_*` or `nemochonk_*`). Keep architecture-specific orchestration and glue inside `crates/models/mistral_large5/`.
- **First-principles performance rule:** Every dispatch cutoff, tile width, hot-cache budget, and speculative verify width must derive from physical hardware or tensor geometry (`M_ridge`, TG SRAM occupancy, `16 B` alignment, exact KV/GDP/DSA/expert byte sizes)—never magic-constant tuning fitted to one trace.
- **No `_m1`–`_m15` kernel suffixes:** Always use `_r<rows>` for small row/token counts and reserve `_m<tile>` strictly for matrix tile sizes `>= 16`.
- **Compiler-derived constant buffers:** Mirror every Metal `struct` 1:1 with `#[repr(C)]` Rust structs sized via `std::mem::size_of::<T>()` and verify under `MTL_DEBUG_LAYER=1`.
- **Multi-agent & tooling conventions during build:** Prefer Serena MCP symbol navigation and editing for cross-file codebase changes; follow [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md) for all kernel engineering and back-propagate verified findings in the same change; run `make build metallib` centrally after parallel Metal waves merge.
- **License notice:** Upstream weights and derived checkpoints remain governed by the **Mistral 5 Ecosystem Open-Weight License** (`LICENSE.md` must be preserved verbatim in every converted repository and referenced in generated `README.md` cards).

### Boundaries

- **Always:**
  - Verify `100.0%` `M = 1` greedy oracle parity (Phase 3) before adding batched, fused, or speculative optimizations.
  - Preserve `LICENSE.md`, `base_model`, `base_model_relation: quantized`, and clickable HF links in every converted repository.
  - Validate every converted checkpoint with `tools/convert validate` (`0` findings) before uploading or benchmarking.
  - Upload newly converted checkpoints as **private** first via `HF_TOKEN` and pull via Genie's native `hf-hub`/Xet downloader on M5 Max before public release.
  - Run `make build metallib`, `make lint`, `make test`, `make verify`, `make verify negative-control`, `make verify roofline`, and `make verify roofline-negative-control` before shipping.
- **Ask first:**
  - Before flipping `4bit-dynamic` from private to public or publishing `5bit-dynamic` / `8bit-dynamic` into [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) if any coding, perplexity, or collapse metric sits in a borderline range.
  - Before adding any new third-party Rust crate or changing workspace lint policy.
  - Before modifying an existing tuned `crates/metal` kernel dispatch threshold that affects shipped models.
- **Never:**
  - Mutate a tuned `crates/metal` kernel in place for one model shape without shape-/tier-gating and regression checks across existing models.
  - Introduce model-branded names inside `crates/metal` or model-branded CLI flags in `crates/genie`.
  - Use lossy MoE cache-aware routing or miss dropping.
  - Commit credentials (`HF_TOKEN`), hostnames, IP addresses, local user paths, weights, datasets, or local benchmark artifacts to Git.

### Risks and Mitigations

- **Risk:** Upstream `qscale_weight` FP8 semantics on non-expert `BF16` tensors could introduce subtle numerical drift if ignored during conversion (`oQ4e-mtp` documented a `0.20 -> 0.14` multilingual KLD improvement after matching official FP8 rounding). **→ Mitigation:** Verify exact weight scaling/rounding against upstream Mistral reference forward pass in Phase 0/3 before finalizing `tools/convert` quantization.
- **Risk:** `tekken.json` (`n4-v6`, `262,144` vocab) uses custom special-token reservations and regex pre-tokenization that could diverge when synthesized into HF `tokenizer.json`. **→ Mitigation:** Add a deterministic round-trip tokenizer parity gate (`0` token ID mismatches across English, CJK, code, tool JSON, and special control tokens) against Mistral's reference Tekken tokenizer and `AutoTokenizer(trust_remote_code=False)`.
- **Risk:** Rank-3 Gated DeltaProduct (`H = 3` Householder steps) and `512`-expert `MXFP4` MoE streaming on 64 GiB M5 Max could face GPU/CPU sync stalls or NVMe bandwidth pressure during 128K AgentX replay. **→ Mitigation:** Keep full-encoder execution for resident/promoted layers, use `MTLIOCommandQueue` Wave-0 || Wave-1 overlap and `ExpertHotsetProfile` v2 water-filling, and profile with `GENIE_TRACE_ATTRIBUTION` to eliminate sync and bandwidth bottlenecks systematically.
- **Risk:** `4bit-dynamic` non-expert trunk quantization could trigger reasoning-loop repetition collapse on `livecodebench` or `humaneval` even with lossless `MXFP4` experts. **→ Mitigation:** Gate public release on paired `livecodebench`/`humaneval`/`seceval` + `genie eval-ppl` + collapse counters vs `8bit-dynamic`/`oQ4e-mtp`, with `--preserve-sensitive` (`gates`/`trunk`) and `--method awq` fallback ready.
- **Risk:** Pixtral 30-layer ViT (`3.11 GiB`) could eat UMA needed for 128K AgentX coding sessions if loaded eagerly. **→ Mitigation:** Use lazy on-demand `ensure_vision_encoder(&mut self)` so text-only workloads allocate `0 B` of vision weights.
- **Risk:** Unaligned safetensors shard headers (`data_base % 16 == 8` observed on upstream shard 3) could cause Metal buffer alignment faults or `2x` UMA double-residency. **→ Mitigation:** Enforce the alignment check + `PreadTransport` aligned fallback with `genie: warning:` and include a synthetic `data_base % 16 == 8` regression test under `MTL_DEBUG_LAYER=1`.
- **Risk:** Unregistered Apple10 Metal 4 `*_tensor*` kernels break `Device::open` on Apple8 (`M2 Ultra`) / Apple9 with `GpuError::MissingKernel`, and 1M-context DSA scoring or `> 64 MiB` `ColdTier` records could exhaust scratch memory or silently drop cold checkpoints. **→ Mitigation:** Register every Metal 4 symbol across all four metallib/attribution registries (verified by Apple8 fallback unit tests), tile DSA query scoring in `16..=64`-row micro-batches, and store KV/DSA `ColdTier` payloads as content-addressed page chunks below `DEFAULT_QUEUE_BYTES`.
- **Risk:** `DFlash2` Layer 4 (`full_attention`, `no_rope_layers: [4]`, GQA `24/8` `repeat = 3`) could corrupt outputs past `4,096` tokens or fall back to a 1-warp scalar loop. **→ Mitigation:** Add `layer_types` + `no_rope_layers` + active-`max_context`-bounded Layer 4 KV in `crates/models/dflash2` and `repeat = 3` Split-KV + per-layer NoPE in `dflash.metal`, tested at `> 4,500` tokens.
- **Risk:** `--method awq` delegates calibration to `mlx_lm`, which may lag on `mistral_large5` on the conversion host. **→ Mitigation:** Keep stdlib-only `--preserve-sensitive <gates|sensitive|trunk|non-expert>` always available for non-expert trunk recovery and check `mlx_lm` support on the M2 Ultra host before invoking AWQ.

## Design Details

### Commands

**Environments (verified reachable):**
- **Local build & test host (Apple M5 Max, 40-core GPU, 64 GiB UMA, Metal 4):** Runs `make`, `cargo`, `uv`, `genie`, `tools/verify`, `tools/bench`, and `inferrax` locally (`HF_TOKEN` configured).
- **Remote conversion host (`$GENIE_M2U_HOST`, Apple M2 Ultra, 192 GiB UMA, 630 GiB free disk, SSH with `uv`):** Runs isolated Python 3.12 (`uv`) + `mlx` + `huggingface-hub` conversion and staged private Hub uploads during Phase B.
- **Execution phase gate:** Complete all Phase A code implementation and offline/synthetic gates (`T1`–`T8`) first with zero weight downloads; begin Phase B weight downloads, conversion, and live evaluation (`T9`–`T11`) only after user notification.

```sh
# Phase A — Local Apple M5 Max build, lint, test, and Metal verification (zero weight downloads)
make build metallib
make lint
make test
make test convert
make test harness
make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control

# Phase B — Remote Apple M2 Ultra ($GENIE_M2U_HOST) conversion & staged private upload (after user notification)
# Run inside a `uv`-managed Python 3.12 venv with `mlx` and `huggingface-hub` installed.
python3 -m tools.convert convert \
  --source mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --source-repo mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --speculator TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 \
  --speculator-source-repo TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 \
  --preset q4-dynamic \
  --out ./out/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic
python3 -m tools.convert validate ./out/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic
python3 -m tools.convert upload \
  ./out/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic \
  --upload-repo gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic \
  --upload-private

# Phase B — Local Apple M5 Max native hf-hub/Xet download & coding/PPL anti-collapse eval
genie plan --model-hf gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic
genie eval-ppl \
  --model-hf gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic \
  --corpus ./eval-corpus.txt \
  --kv-format bf16
python3 tools/bench/run.py \
  --model nemochonk-nano-95b \
  --mlx-variant 4bit-dynamic \
  --engines genie \
  --suites livecodebench,humaneval,seceval,mmmu-pro \
  --eval-max-items 50 \
  --eval-reasoning-effort high \
  --eval-seed 42

# Phase B — Local Apple M5 Max head-to-head AgentX 128K comparison vs inferrax
python3 tools/bench/run.py \
  --model nemochonk-nano-95b \
  --mlx-variant 4bit-dynamic \
  --engines genie,inferrax \
  --speculative-mode both \
  --suites prefill,decode,cached,concurrent,agentx \
  --context 131072 \
  --agentx \
  --agentx-concurrency 2
```

### Project Structure

```text
crates/
├── metal/
│   ├── kernels/
│   │   ├── nn_mxfp4.metal                      # Universal Metal 3 OCP MXFP4 linear & grouped MoE kernels
│   │   ├── nn_mxfp4_tensor.{metal,family,tensor} # Apple10+ Metal 4 TensorOps MXFP4 kernels
│   │   ├── nn_gdp.metal                        # Rank-H Gated DeltaProduct + conv1d + Mamba2 gate kernels
│   │   ├── nn_wide_residual.metal              # N-stream wide-residual reader/writer/retention kernels
│   │   ├── nn_moe_grouped.metal                # Additive ClampedSquaredRelu 2-matrix MoE support
│   │   └── nn_dsa_indexer.metal                # Additive NoPE 16:1 Sparse-MQA DSA support
│   └── src/nn/
│       ├── mxfp4.rs                            # Host dispatch wrappers & #[repr(C)] params for MXFP4
│       ├── gdp.rs                              # Host dispatch wrappers for rank-H GDP
│       ├── moe_pool.rs                         # Extended MoeW13Layout::Single & MoeSlotPrecision::Mxfp4
│       └── linear_dispatch.rs                  # Extended WeightFormat::Mxfp4 routing
├── models/
│   ├── mistral_large5/                         # New #![forbid(unsafe_code)] crate
│   │   ├── Cargo.toml
│   │   ├── src/
│   │   │   ├── lib.rs
│   │   │   ├── config.rs                       # HF/MLX mistral_large5 + MTP + Pixtral config validation
│   │   │   ├── weights.rs                      # Alignment-safe mmap/PreadTransport + lazy ExpertDiskIndex
│   │   │   ├── model.rs                        # 40L hybrid GDP/Sparse-MQA/LatentMoE + native MTP + DFlash2 taps
│   │   │   └── vision.rs                       # Lazy-loaded 30L Pixtral ViT + 2D RoPE + patch_merge
│   │   └── tests/
│   │       └── parity.rs                       # Alignment, norm-centering, oracle, streaming, vision & spec parity
│   └── dflash2/                                # Extended block_readout tap mode & fail-closed config checks
├── engine/src/
│   ├── mistral_large5_resident.rs              # Continuous batching, UMA+SSD Cold Tier prefix cache, spec loop
│   ├── thinking.rs                             # [THINK]...[/THINK] & reasoning_effort state machine
│   └── startup_log.rs                          # Unified startup telemetry entry
├── server/src/parsers/
│   └── mistral_tools.rs                        # [TOOL_CALLS]<name>[ARGS]<json> streaming parser
├── genie/src/
│   ├── main.rs                                 # Model detection & CLI wiring (no model-branded flags)
│   └── planner.rs                              # Exact mistral_large5 geometry & lazy MoE budget solver
tools/
├── convert/
│   ├── manifest_mistral_large5.toml            # Dynamic precision & MXFP4 passthrough manifest
│   └── convert/models/mistral_large5.py        # Megatron->MLX fold, tekken->tokenizer.json, MXFP4 passthrough
├── verify/src/kernels/                         # Deterministic MXFP4/GDP/DSA/ClampedSquaredRelu verify suites
└── bench/bench/
    ├── engines.py                              # inferrax engine harness integration
    └── config.py                               # nemochonk-nano-95b catalog entries
```

### Code Style

Follow Genie's Rust naming standard (`UpperCamelCase` acronyms like `Mxfp4`, `Gdp`, `Dsa`, `Mqa`, `Mtp`, `Kv`, `Uma`; `snake_case` getters without `get_`; `supports_*` capability predicates; `#[repr(C)]` Metal constant buffers sized with `std::mem::size_of::<T>()`), `#![forbid(unsafe_code)]` outside vetted `crates/metal` boundaries, and `Result<_, <Subject>Error>` fallible APIs. Reference pattern from [hy4_flash/src/config.rs](../crates/models/hy4_flash/src/config.rs):

```rust
#![forbid(unsafe_code)]

use std::fmt;
use std::path::PathBuf;

pub const MODEL_TYPE: &str = "mistral_large5";
pub const MXFP4_QUANT_MODE: &str = "mxfp4";
pub const MXFP4_GROUP_SIZE: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MistralLarge5ConfigError {
    Io { path: PathBuf, reason: String },
    Json { path: PathBuf, reason: String },
    MissingField { field: String },
    Invalid { field: String, reason: String },
}

impl fmt::Display for MistralLarge5ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(formatter, "cannot read {}: {reason}", path.display()),
            Self::Json { path, reason } => write!(formatter, "invalid JSON in {}: {reason}", path.display()),
            Self::MissingField { field } => write!(formatter, "missing required config field `{field}`"),
            Self::Invalid { field, reason } => write!(formatter, "invalid `{field}`: {reason}"),
        }
    }
}
```

### Implementation Plan

Execution is split into two phases separated by an explicit **User Weight-Download Gate**:
- **Phase A — Code-First Implementation & Offline/Synthetic Gates (zero weight downloads):**
  - Wave 0 (parallel, disjoint `Owns:`): `T1`, `T2`, `T3`, `T4`, `T5`
  - Wave 1 (parallel, disjoint `Owns:`): `T6`, `T7`
  - Wave 2 (integration & full offline gate): `T8`
- **Phase B — User-Triggered Weight Download, Conversion, Live Eval & Publication (starts only after user notification):**
  - Wave 3: `T9` (M2 Ultra conversion & private upload)
  - Wave 4: `T10` (M5 Max native `hf-hub`/Xet pull, coding/PPL anti-collapse gate, profiling/optimization vs `inferrax` on AgentX, living KB update)
  - Wave 5: `T11` (gated public release, `gpustack/genie` registration, docs alignment)

Recommended multi-agent role mapping: `gemini-4-carbon (medium/high)` for architecture/kernel steering and verification reviews (`T1`, `T6`, `T10` bottlenecks); `gemini-4-neon (medium/high)` for complex multi-file Rust/Metal and engine integration (`T1`, `T6`, `T7`, `T8`, `T10`); `gemini-4-hydrogen (high/xhigh)` for concurrent subsystem implementation, converter/bench adapters, and test suites (`T2`, `T3`, `T4`, `T5`, `T9`, `T11`). Prefer Serena MCP for symbol navigation and edits; run `make build metallib` centrally after Metal changes merge.

- [x] **T1 · Model-agnostic OCP `MXFP4`, rank-3 GDP, 3-stream wide residual, `Single`-matrix `ClampedSquaredRelu` MoE, token-level NoPE DSA + paged MQA, DFlash2 GQA-3/NoPE kernels & `tools/verify`**
      Blocked by: None
      Owns: `crates/metal/**`, `tools/verify/**`
      Gate: review
      Acceptance: Add dual-tier OCP `MXFP4` (`E2M1` + per-32 `UE8M0` `u8`, `WeightFormat::Mxfp4`) linear and grouped 512-expert MoE kernels (`nn_mxfp4.metal` in `genie.metallib`; `nn_mxfp4_tensor.{metal,family,tensor}` in `genie-tensor.metallib`), `MoeW13Layout::Single` + `MoeSlotPrecision::Mxfp4` (enforcing `out_features * (in_features / 32) % 16 == 0`, `0 B` `w3`/`biases`, demand-paged anonymous VM + in-place promotion), `MoeActivationKind::ClampedSquaredRelu` (`w1`/`w2` 2-matrix MoE with `tanh_clamp_scale`), rank-`H` Gated DeltaProduct (`nn_gdp.metal`: separate Q/K/V depthwise conv1d `kernel = 4`, non-commutative `H = 3` Householder decode/WY-prefill/deferred-tree-verify, Mamba2 output gate), 3-stream wide residual (`nn_wide_residual.metal`), unpooled token-level (`block_size = 1`, `rope_head_dim = 0`, `index_n_heads = 4`) micro-batched (`16..=64` query rows) DSA indexer + `page_table`-aware `dsa_mqa_paged_hd256_{bf16,int8}` on `KvPagePool`, and `dflash.metal` GQA `repeat = 3` Split-KV + per-layer NoPE support. Register every new symbol in `is_tensor_kernel_name` (`nn.rs`), `is_in_metallib_registry` (`linear_dispatch.rs`), `metallib.rs` forbidden-`_m1.._m15` checks, `wrapper_fallbacks`, `attribution.rs` (`KernelFamily::classify`), and `tools/verify` (`mxfp4_linear_moe`, `gdp_wide_residual_dsa_mqa`, advancing suites `37 -> 39`) with FP64 references and negative controls.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`

- [x] **T2 · Pixtral downscale-only vision processor parameterization (`crates/vision`)**
      Blocked by: None
      Owns: `crates/vision/**`
      Gate: review
      Acceptance: Extend `VisionProcessorConfig` in `#![forbid(unsafe_code)]` `crates/vision` to support Pixtral's downscale-only longest-edge resize (`max_image_size = 1540`, `patch_size = 14`, `spatial_merge_size = 2`, snapping to `28 px` without Qwen's `65_536` minimum-pixel upscale floor), OpenCLIP RGB normalization, 2D axial patch `(row, col)` grid output, and exact `H_merged * W_merged` `[IMG]` (`10`) + `(H_merged - 1)` `[IMG_BREAK]` (`12`) + `1` `[IMG_END]` (`13`) token-layout planning while preserving 100% backwards compatibility with existing Qwen and Muse Glimmer configs.
      Verify: `cargo test -p vision`

- [x] **T3 · Mistral `[THINK]` / JSON-native `[TOOL_CALLS]<name>[ARGS]<json>` parser & `OutputFormat::MistralLarge5` (`crates/server`)**
      Blocked by: None
      Owns: `crates/server/**`
      Gate: review
      Acceptance: Add `OutputFormat::MistralLarge5` (`reasoning_effort` accepting `low`/`high`/`max` with `none`/`minimal` mapped to `low`, default `high`, plus Anthropic `output_config.effort` mapping) and `crates/server/src/parsers/mistral_tools.rs`. Extend `ParsedCall` in `crates/server/src/parsers/mod.rs` to carry pre-typed JSON object arguments so JSON-native tool calls bypass XML `typed_value` re-parsing (preventing `"123"`/`"true"`/`"null"` string corruption on unoffered or `anyOf` tools). Handle byte-split-safe streaming over balanced `{...}` JSON objects (ignoring braces inside strings), back-to-back parallel `[TOOL_CALLS]` without closing tags, and truncation at `max_tokens` (`FinishReason::Length`, `0` fabricated calls).
      Verify: `cargo test -p server`

- [x] **T4 · Converter `mistral_large5` adapter, Megatron-to-MLX fold, `tekken.json` -> `tokenizer.json`, lossless `MXFP4` passthrough & `validate.py` (`tools/convert`)**
      Blocked by: None
      Owns: `tools/convert/**`
      Gate: review
      Acceptance: Extend `drive.py` (`consolidated.safetensors.index.json`), `profile.py` (`params.json` + `tekken.json`), and `validate.py` (validating mixed `affine` `G64` + `mxfp4` `G32` `U8` `.scales` without `.biases`) and add `tools/convert/manifest_mistral_large5.toml` + `tools/convert/convert/models/mistral_large5.py`. Streamingly fold 72 Megatron sublayers into 40 canonical HF/MLX `mistral_large5` layers (`switch_mlp.{w1,w2}` stacked as canonical MLX `U32 [512, out, in / 8]` + `U8 [512, out, in / 32]` with `UE8M0 != 0xFF` validation and zero double-quantization), apply upstream `qscale_weight` FP8 rounding semantics on trunk weights, preserve `BF16` Pixtral vision tower + sensitive norms/routers/wide-residual weights, quantize non-expert trunk across `q4-dynamic`/`q5-dynamic`/`q8-dynamic` with `--preserve-sensitive` and `--method awq` hooks, synthesize portable `tokenizer.json` (preserving all `1,000` Tekken special slots `0..999` including `mask_token_id = 999` and `+1000` BPE offset) + `chat_template.jinja`, and support `--speculator` bundling (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`) and staged `--private` Hub upload + `gpustack/genie` collection sync. Add offline stdlib-only unit and negative-control tests.
      Verify: `make test convert`

- [x] **T5 · Benchmark harness `inferrax` engine driver & `nemochonk-nano-95b` catalog entries (`tools/bench`)**
      Blocked by: None
      Owns: `tools/bench/**`
      Acceptance: Register `inferrax` in `tools/bench/bench/engines.py` (supporting `--engine-bin inferrax=<path>` or source build, `--quant`, `--expert-cache-mib`, `--lookahead`, `--max-model-len`, `--cc`, OpenAI SSE readiness probe, and peak RSS accounting) and add `nemochonk-nano-95b` to `tools/bench/bench/config.py` covering `4bit-dynamic`/`5bit-dynamic`/`8bit-dynamic` (`gpustack` + `oQ4e-mtp` reference), native MTP + DFlash2 arms, `livecodebench`/`humaneval`/`seceval`/`mmmu-pro` anti-collapse suites, and AgentX 128K comparison against `inferrax`.
      Verify: `make test harness`

- [x] **T6 · `crates/models/mistral_large5` runtime: config, aligned loader, 40L GDP/Sparse-MQA/LatentMoE, lazy 30L Pixtral ViT, native 3-token MTP, & synthetic/oracle parity**
      Blocked by: T1, T2
      Owns: `crates/models/mistral_large5/**`, `Cargo.toml`, `Cargo.lock`
      Gate: review
      Acceptance: Create `#![forbid(unsafe_code)]` workspace crate `crates/models/mistral_large5` (`config.rs`, `weights.rs`, `chat.rs`, `model.rs`, `vision.rs`, `tests/parity.rs`). Support canonical HF/MLX `mistral_large5` (`U32` and `U8` `MXFP4`, affine `Q4`/`Q5`/`Q6`/`Q8`, `BF16`/`F32`), alignment-safe `mmap` vs `PreadTransport` fallback (`genie: warning:`, zero double-residency, tested on synthetic `data_base % 16 == 8`), per-family `blocks::NormWeightCentering` (text vs Pixtral vision), Context-First Default-Lazy MoE streaming over the 28 trunk MoE layers (`0` cold expert reads at `open()`, `< 1.0 s` wake, `slots == top_k = 10` lossless parity, `Streamed -> FullResident` promotion), exact `M = 1` FP32-state forward pass + chunked prefill + paged MQA KV/DSA (`> 2048` boundary), lazy-loaded 30-layer Pixtral ViT (`ensure_vision_encoder(&mut self)`, reusing `BIDIR_ATTN_{TENSOR,MMA}_D128_BF16_KERNEL`, `0 B` UMA when text-only), native 3-token MoE-MTP (`mtp_layers.0` loaded only when native MTP is active, with exact GDP + MQA/DSA rollback), DFlash2 `block_readout` taps `[0, 10, 19, 29, 39]`, teacher-forced NLL helper for `genie eval-ppl`, and `// SLOW PATH (...):` annotations on any non-fast branch.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p mistral_large5`

- [x] **T7 · `crates/models/dflash2` mixed `layer_types`, `no_rope_layers`, `tap_mode = "block_readout"`, and active-context Layer 4 KV**
      Blocked by: T1
      Owns: `crates/models/dflash2/**`
      Gate: review
      Acceptance: Parse and validate `layer_types` (`sliding_attention` + `full_attention`), `no_rope_layers` (out-of-range rejected fail-closed), and `tap_mode` (`"block_readout"` vs default; unknown values rejected fail-closed) in `crates/models/dflash2/src/config.rs`. Skip RoPE strictly on `no_rope_layers` across `encode_attention`, batched tree scoring, and context KV commits (preventing `_pair` fusion across mixed RoPE/NoPE layers); back `full_attention` draft layers with active-`max_context`-bounded/paged KV storage and variable-length `DrafterContextSnapshot` serialization (no 4096-token truncation at `> 4K` context); route `24/8` (`repeat = 3`) through T1's Split-KV draft attention; verify synthetic `> 4,500`-token parity and fail-closed config negative controls.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p dflash2`

- [x] **T8 · `MistralLarge5Resident`, chunked UMA + SSD `ColdTier` prefix cache, dual-speculator loop, `genie plan` & CLI wiring (End of Phase A Code-First Gate)**
      Blocked by: T3, T6, T7
      Owns: `crates/engine/**`, `crates/genie/**`
      Gate: review
      Acceptance: Implement `crates/engine/src/mistral_large5_resident.rs` with continuous batching (`1..=8`), EWMA chunked prefill, `RadixCache` + versioned content-addressed page-chunked SSD `ColdTier` (persisting 8 trunk MQA/DSA layers + 32 GDP states + active `mtp_layers.0` 9th MQA/DSA cache & `pending_hidden` + DFlash2 variable-length snapshots without breaching `ColdTier::DEFAULT_QUEUE_BYTES = 64 MiB`), `ExpertHotsetTracker` v2 scoped to the 28 trunk MoE layers, Mistral `[THINK]...[/THINK]` handling in `thinking.rs` (including `reasoning_effort = "low"` non-thinking start), unified `--speculative*` discovery & multi-lane verification (`native MTP` and `DFlash2` with `100.0%` greedy parity), and `StartupEntryLog`. Wire `crates/genie` auto-detection, `ModelArchitecture::MistralLarge5` in `planner.rs` (exact `MXFP4` single-matrix expert geometry + transparent lazy `3.11 GiB` vision reserve vs text-only budget), `genie serve`/`generate`/`plan`/`eval-ppl`/`attach`, and native `hf-hub`/Xet private/public download. Complete full Phase A offline/synthetic verification gate with zero weight downloads.
      Verify: `make build metallib && make lint && make test && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`

- [ ] **T9 · [User-Triggered Gate] M2 Ultra (`$GENIE_M2U_HOST`) conversion (`4bit`/`5bit`/`8bit-dynamic` + DFlash2) and staged private HF upload**
      Blocked by: T4, T8
      Owns: `external-m2u-artifacts`
      Gate: review
      Acceptance: Starts only after user notification to begin weight downloads. On `$GENIE_M2U_HOST` (Apple M2 Ultra, 192 GiB UMA, via `uv` Python 3.12 + `mlx` + `huggingface-hub`), resolve Open Questions 1–2 (`qscale_weight` FP8 rounding & Pixtral vision norm centering) against the live upstream checkpoint, convert `mistralai/NemoChonk-Nano-95B-A7B-Preview` (plus `--speculator TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` evaluation copy) into `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` preserving lossless `MXFP4` experts, pass `tools/convert validate` (`0` findings) and `0`-mismatch Tekken round-trip checks on all three, and upload `4bit-dynamic` initially as a private repository (`gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic`) via `HF_TOKEN` while staging `5bit-dynamic` and `8bit-dynamic` on M2U.
      Verify: `python3 -m tools.convert validate --out <dir>` exits `0` (`0` findings) for all three presets and HF Hub API confirms private `4bit-dynamic` repository availability.

- [ ] **T10 · [User-Triggered Gate] M5 Max native `hf-hub`/Xet download, live Phase 3 oracle & coding anti-collapse gate, profiling/optimization vs `inferrax` on AgentX, and living KB update**
      Blocked by: T5, T8, T9
      Owns: `crates/metal/**`, `crates/models/mistral_large5/**`, `crates/models/dflash2/**`, `crates/engine/**`, `.agents/skills/genie-metal-kernels-overview/**`
      Gate: review
      Acceptance: On Apple M5 Max (64 GiB), pull private `gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic` through Genie's native `hf-hub`/Xet downloader (`HF_TOKEN`). Confirm live Phase 3 `100.0%` greedy parity (text, `> 2048` DSA, prefix cache, vision, native MTP, DFlash2). Run paired `livecodebench`, `humaneval`, `seceval`, `mmmu-pro`, and `genie eval-ppl` against `8bit-dynamic` and `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (triggering `--preserve-sensitive` / `--method awq` recovery on M2U if coding drop `> 2.0 pp`, relative PPL `> +3%`, or elevated repetition collapse). Profile via `GENIE_TRACE_ATTRIBUTION` (`c = 1`, `c = 4`, `>= 1K` prefill), optimize verified Metal/scheduling bottlenecks (comparing native MTP vs DFlash2 to resolve Open Question 3), run head-to-head AgentX 128K (`c = 2`) against `inferrax` on identical weights, and back-propagate all hardware-verified Metal findings into `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `make build metallib && make lint && make test && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` plus archived paired eval & AgentX summaries in `$BENCH_HOME/results/`.

- [ ] **T11 · [User-Triggered Gate] Gated public HF release (`4bit`/`5bit`/`8bit-dynamic` -> `gpustack/genie`) and documentation alignment**
      Blocked by: T10
      Owns: `docs/**`, `tools/convert/README.md`, `tools/bench/README.md`
      Gate: review
      Acceptance: Only after T10 passes every coding, perplexity, and anti-collapse gate (and user confirms any borderline metric), flip `gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic` to public, upload `5bit-dynamic` and `8bit-dynamic`, register all three repositories in `https://huggingface.co/collections/gpustack/genie`, audit generated checkpoint `README.md` cards (`LICENSE.md`, `base_model`, zero host paths/secrets), and update `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, and `tools/bench/README.md`.
      Verify: `make ci && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` and HF Hub API check on `gpustack/genie`.

### Test Plan
[ ] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Confirm baseline `make lint`, `make test cpu`, `make test convert`, `make test harness`, and all `37` existing `make verify` + `make verify negative-control` + `make verify roofline` + `make verify roofline-negative-control` suites pass on `HEAD` before modifying `crates/metal`, `crates/models/dflash2`, `crates/vision`, `crates/server`, `tools/convert`, or `tools/bench`.
- Confirm existing `qwen4`, `hy4_flash`, `clover`, `minicpm5`, and `inkling2` MoE streaming unit tests pass before extending `MoeW13Layout` and `MoeSlotPrecision` in `crates/metal/src/nn/moe_pool.rs`.
- Confirm existing `dflash2` (`Qwen3.8`, `Qwen4`, `Muse-Glimmer`) config and attention tests pass before adding `layer_types`, `no_rope_layers`, `tap_mode`, and GQA `repeat = 3`.
- Confirm existing `crates/server/src/parsers` (`qwen_xml`, `hy4_opensource`, `minicpm5_xml`, `muse_glimmer_atem`) tests pass before extending `ParsedCall` with pre-typed JSON arguments.

#### Unit tests
- `crates/metal` & `tools/verify`: `2026-12-25` - 100% of newly added kernels covered by FP64/FP32 CPU references + `--negative-control` under `MTL_DEBUG_LAYER=1`:
  - `MXFP4` (`E2M1 × UE8M0`) across `e = 0` (`2^-127`), `e = 127` (`1.0`), `e = 254` (`2^127`), signed zeros (`0x0`, `0x8`), unaligned `M ∈ {1, 2, 7, 14, 23, 65}` & tail `N`, `0x7E00` NaN-poisoned padded activation rows, and `< 104` VGPR occupancy on Apple10; negative controls perturbing `UE8M0` by `+1` or swapping E2M1 nibbles MUST fail.
  - `MoeLayerSlotPool` `Single` + `Mxfp4` (`0 B` `w3`/`biases`, `dst_offset % 16 == 0`, rejecting `out * (in / 32) % 16 != 0`) and `ClampedSquaredRelu` (`tanh_clamp_scale = 16.0` vs negative control `8.0`).
  - Dual-tier registry test confirming every `*_tensor*` symbol is registered in `is_tensor_kernel_name`, `is_in_metallib_registry`, `metallib.rs` forbidden-`_m1.._m15` checks, and `KernelFamily::classify`, plus Apple8 non-TensorOps `Device::open` simulation (`0` `MissingKernel` errors).
  - Rank-3 GDP (`H = 3`) non-commutative `h = 0 -> 1 -> 2` ordering, separate Q/K/V conv1d (`kernel = 4`), Mamba2 output gate, and WY chunk prefill (`M = 65`); negative controls reversing Householder order or duplicating `g_t` decay MUST fail.
  - 3-stream wide residual (`reader`/`writer`/`retention`), token-level NoPE DSA (`index_n_heads = 4`, `rope_head_dim = 0`, `topk = 2048` across `2040 -> 2100`), micro-batched scoring scratch cap, `dsa_mqa_paged_hd256_{bf16,int8}` on `KvPagePool`, and `dflash.metal` GQA `repeat = 3` Split-KV + NoPE; negative controls perturbing a top-`k` index or injecting non-zero RoPE MUST fail.
- `crates/models/mistral_large5`: `2026-12-25` - target >= 85% line coverage on `config.rs`, `weights.rs`, `chat.rs`, `model.rs`, `vision.rs`:
  - 40-layer hybrid schedule validation and mutated-config rejection; `U32` and `U8` `MXFP4` + affine `Q4..Q8` + `BF16` mixed loader; synthetic `data_base % 16 == 8` shard under `MTL_DEBUG_LAYER=1` (`PreadTransport` fallback, `genie: warning:`, `0 B` whole-shard mmap double-residency); per-family `NormWeightCentering` (one-centered text vs near-zero Pixtral vision); `0` cold expert reads at `open()`; `slots == top_k = 10` streaming parity and `Streamed -> FullResident` transition bit-exactness; `0 B` vision UMA during text-only runs and exact Pixtral `ensure_vision_encoder` embedding parity.
- `crates/models/dflash2`: `2026-12-25` - target >= 85% line coverage on new `layer_types`, `no_rope_layers`, `tap_mode = "block_readout"`, and full-attention Layer 4 KV:
  - Fail-closed rejection of unknown `tap_mode` or out-of-range `no_rope_layers`; `> 4,500`-token synthetic test confirming Layers `0..3` wrap at `4,096` with RoPE while Layer `4` retains pre-`4096` tokens with zero RoPE and `24/8` (`repeat = 3`) matches FP64 reference.
- `crates/vision`: `2026-12-25` - target >= 90% line coverage on Pixtral `VisionProcessorConfig`:
  - Downscale-only longest-edge `1540` resize without `65_536` upscale floor, `28 px` snap, OpenCLIP normalization, and exact `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` layout; unchanged Qwen / Muse Glimmer regression tests.
- `crates/server`: `2026-12-25` - target >= 90% line coverage on `mistral_tools.rs` and `OutputFormat::MistralLarge5`:
  - 1-byte-at-a-time SSE split across `[THINK]...[/THINK][TOOL_CALLS]fn1[ARGS]{"id":"123","flag":"true","nested":{"a":"}"}}[TOOL_CALLS]fn2[ARGS]{"n":42}` for both schema-declared and unoffered (`schema == None`) tools across OpenAI and Anthropic endpoints, verifying `"123"`/`"true"` remain JSON strings and truncated JSON at `max_tokens` returns `FinishReason::Length` with `0` fabricated calls; `reasoning_effort` normalization and rejection of invalid levels.
- `crates/engine` & `crates/genie`: `2026-12-25` - target >= 85% line coverage on `mistral_large5_resident.rs`, `thinking.rs`, and `planner.rs`:
  - `MistralLarge5` `planner.rs` geometry matching runtime (`28` trunk MoE `ExpertHotsetProfile` v2 + lazy `3.11 GiB` vision reserve); `[THINK]` start/close under `low`/`high`/`max`; GDP + MQA/DSA + `mtp_layers.0` rollback on partial draft rejection (`1/3` MTP, `2/16` Tree-DFlash2); chunked `ColdTier` serialization/restore exceeding `64 MiB` (`>= 8,192` tokens) + corrupt-CRC32C fail-open + restart recovery.
- `tools/convert` & `tools/bench`: `2026-12-25` - offline stdlib-only unit tests:
  - Synthetic 72-sublayer `params.json` + `consolidated.safetensors.index.json` + `tekken.json` (`1,000` special slots incl. `999` + `qscale_weight` + `U8` MXFP4 experts) -> 40-layer canonical MLX `U32` MXFP4 output passing `tools/convert validate` (`0` findings), corrupted-output & `UE8M0 == 0xFF` negative controls, and Tekken round-trip parity; `inferrax` dry-run command generation and `nemochonk-nano-95b` catalog tests.

#### Integration tests
- Synthetic multi-layer forward & streaming parity (`crates/models/mistral_large5/tests/parity.rs`): `M = 1` vs chunked prefill (`M = 64`), `2040 -> 2100` DSA sparse-transition parity, `FullResident` vs `slots == 10` streamed MoE parity, native 3-token MTP & DFlash2 speculative verify/rollback `100.0%` greedy parity across `c = 1, 2, 4`, and lazy Pixtral vision `image_url` injection parity.
- Prefix-cache & SSD `ColdTier` integration (`crates/engine/tests/cold_tier_mistral_large5.rs`): `0%`/`50%`/`80%` multi-turn prefix reuse, hot eviction -> cold restore on `>= 8,192`-token payloads (`> 64 MiB` total state, verified chunked below `DEFAULT_QUEUE_BYTES`) with active Native MTP (`mtp_layers.0` 9th MQA/DSA + `pending_hidden` restored cleanly) and active DFlash2, plus `--no-prefix-cache-cold` zero-disk check and corrupt-record fail-open.
- Live Phase 3 oracle parity (Phase B, after user notification): layer-by-layer hidden states and full 262,144-way logits against upstream `mlx`/`transformers` reference on short, `> 2048` DSA-crossing, multi-turn, and multimodal image prompts (`100.0%` greedy token agreement).

#### e2e tests
- **Phase A (Offline / Synthetic, before weight downloads):** Full workspace `make build metallib && make lint && make test && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` on Apple M5 Max.
- **Phase B (Live Hardware, after user triggers weight downloads):**
  - M2 Ultra (`$GENIE_M2U_HOST`): end-to-end conversion (`q4-dynamic`, `q5-dynamic`, `q8-dynamic`), `tools/convert validate` (`0` findings), Tekken `AutoTokenizer(trust_remote_code=False)` (`0` mismatches), and private `4bit-dynamic` upload via `HF_TOKEN`.
  - M5 Max (64 GiB): native `hf-hub`/Xet private download (`genie plan`, `genie serve`, `genie eval-ppl`), OpenAI + Anthropic SSE streaming with `reasoning_effort`, `[THINK]`, `[TOOL_CALLS]`, and `image_url`.
  - M5 Max Anti-Collapse & Perplexity Gate: paired `item_id` comparison of `4bit-dynamic` vs `8bit-dynamic` and `oQ4e-mtp` on `livecodebench`, `humaneval`, `seceval`, `mmmu-pro`, and `genie eval-ppl` (`repetition_collapse_count`, `truncated_thinking_count`).
  - M5 Max Head-to-Head AgentX 128K Benchmark: `genie` (lazy MoE streaming + native MTP and DFlash2) vs `inferrax` on identical weights (`c = 2`, aligned sampling, Peak RSS & zero error requests).

## Alternatives

1. **Keep raw Mistral Megatron `params.json` + `tekken.json` layout in converted checkpoints and runtime:** Rejected. `inferrax`, `mlx-lm`/`omlx`, and external Hugging Face tools cannot load raw Megatron `params.json` + 72-sublayer checkpoints directly, breaking apples-to-apples benchmarking and forcing Genie to maintain a second non-standard config and tokenizer parser. Folding once in `tools/convert` into canonical HF/MLX `mistral_large5` minimizes long-term maintenance cost.
2. **Re-quantize native MXFP4 routed experts into MLX affine `Q4G64` / `Q5G64` / `Q8G64` instead of adding native `MXFP4` Metal kernels:** Rejected. Re-quantizing E2M1 group-32 experts onto a uniform integer group-64 grid introduces avoidable double-quantization error in `4bit-dynamic`, while up-quantizing 4-bit experts to `5bit`/`8bit` inflates disk and NVMe streaming traffic from `46.2 GiB` to `57–92 GiB` with zero extra information. Native OCP `MXFP4` kernels in `crates/metal` preserve `93.3%` of parameters losslessly and serve all future OCP MXFP4 architectures.
3. **Defer Pixtral 30-layer vision encoder to a follow-up spec:** Rejected by user decision. Preserving vision weights and wiring lazy-loaded `ensure_vision_encoder` in this bring-up delivers complete multimodal parity (`image-text-to-text`, `mmmu-pro`, `vision`) immediately while retaining `0 B` vision UMA overhead for text-only coding and AgentX workloads.
4. **Support only native 3-token MTP and skip `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`:** Rejected. Both drafters reuse existing Genie speculative infrastructure, and benchmarking native MoE-MTP against block-diffusion Tree-DFlash2 on identical hardware reveals which yields higher throughput on coding and AgentX workloads.

## Open Questions

1. **Exact upstream `qscale_weight` FP8 rounding formula on non-expert `BF16` weights:** Confirm during Phase 0/3 oracle verification whether every `qscale_weight`-paired `BF16` tensor in `mistralai/NemoChonk-Nano-95B-A7B-Preview` requires FP8 E4M3 block-32 rounding before affine trunk quantization to match official vLLM reference logits.
2. **Exact Pixtral vision norm centering in folded MLX layout:** Phase 0 sampling showed `vision_encoder.transformer.layers.<L>.attention_norm.weight` has `mean = +0.0483`; confirm against upstream Mistral vision reference whether Pixtral norms are unshifted `w` (small learned scales) or zero-centered `(1 + w)` before implementing `vision.rs`.
3. **Default speculative drafter priority when both native `mtp` and bundled `speculator/` DFlash2 are present:** Benchmark native 3-token MTP vs `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` on coding and AgentX workloads on M5 Max before fixing the default auto-selection precedence and deciding whether to bundle DFlash2 inside the published `gpustack` repos or keep it as an optional `--speculator` repo.
4. **Target collection inclusion for `5bit-dynamic` / `8bit-dynamic` trunk recipe:** Confirm final non-expert trunk bit allocation for `4bit-dynamic` vs `5bit-dynamic` vs `8bit-dynamic` (all keeping lossless `MXFP4` routed experts) based on M5 Max paired coding and perplexity A/B results before public release.
