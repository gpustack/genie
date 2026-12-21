# Spec: meta-models/Muse-Glimmer-1.5-30B Bring-Up

Status: Shipped
Type: Feature

## Summary

Onboard [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`muse_glimmer`, 29.6B dense multimodal transformer with a 52-layer text backbone, 1.8B ViT-G/14 perception encoder, 1M+ context window, and official 5-layer DFlash-2 drafter) into Genie on Apple Silicon (Apple8, Apple9, and Apple10+). This feature adds a `#![forbid(unsafe_code)]` `crates/models/muse_glimmer` runtime supporting raw BF16 and Genie MLX dynamic checkpoints (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`) with a split KV design (13 global NoPE layers on `crates/metal`'s `KvPagePool` and 39 local SWA-2048 layers on per-sequence ring buffers), full text, image, `frame_sequence`, and inline MP4/QuickTime `video_url` inputs via an isolated out-of-process `crates/video` macOS AVFoundation decoder, recipient-channel reasoning (`to=self`/`to=user`) and `<atem:...>` XML tool-call parsing across existing OpenAI and Anthropic endpoints, generalized Apple9+ ANE FFN co-prefill hosted through `crates/metal`, and DFlash-2 speculative decoding. It also extends `tools/convert` to quantize `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints (bundling `meta-models/Muse-Glimmer-1.5-30B-assistant`) on an Apple M2 Ultra build host with staged private Hugging Face uploads, extends `tools/bench` with commit-pinned `livecodebench` and `mmmu-pro` suites plus teacher-forced perplexity (`genie eval-ppl`) alongside `humaneval`, `math500`, and `agentx` for anti-collapse validation and head-to-head `splash` comparison on Apple M5 Max, and gates public release and [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) collection registration on verified `4bit-dynamic` coding quality and perplexity.

## Motivation

[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0, commit `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, `55.49 GiB` BF16 across 12 shards) is Meta Superintelligence Labs' dense multimodal model built for local agentic coding and long-horizon tool use on Apple Silicon.

Phase 0 header, tokenizer, chat-template, and weight inspection established the exact checkpoint contract:

- **Text backbone (`muse_glimmer_text`, 52 layers, `vocab_size = 202048`, `max_position_embeddings = 1048576`):**
  - `hidden_size = 6656`, `intermediate_size = 19968` (SwiGLU), `num_attention_heads = 32`, `num_key_value_heads = 2` (16:1 GQA), `head_dim = 128`, `tie_word_embeddings = false`, `bos_token_id = 200000`, `eos_token_id = [200001, 200008]` (`200001 = <|end_of_text|>`, `200008 = <|eot|>`; `200007 = <|eom|>` ends an internal message and is NOT an EOS token), `pad_token_id = 200018`.
  - Repeating 3:1 attention schedule: 39 local sliding-window layers (`sliding_window = 2048`, RoPE `theta = 500000.0`) and 13 global full-attention layers (`layer_rope_theta = 0`, NoPE).
  - Gated attention via separate `self_attn.gate_proj` (`[4096, 6656]`), weightless per-head FP32 Q/K RMSNorm (`eps = 1e-5`) before NeoX RoPE with `qk_scale_factor = 3.87` applied to Q only (`K` scale `1.0`), weightless FP32 input token RMSNorm before Layer 0 (applied to both text token rows and injected vision embeddings), four zero-centered `(1 + w)` sandwich RMSNorms per layer (`input_layernorm` and `pre_feedforward_layernorm` with `rms_norm_eps = 1e-5`; `post_attention_layernorm` and `post_feedforward_layernorm` with `post_norm_eps = 1e-8`), standard unshifted final `model.language_model.norm.weight` (`w * rms_norm(x)`), `output_multiplier = 0.19611613513818404` (`1 / sqrt(26)`), and `final_logit_softcapping = 20.0` applied as `20.0 * tanh((output_multiplier * logits) / 20.0)`.
  - Unaligned raw safetensors shards (`data_base % 16 == 8` on shards `00002` and `00003`) and zero-centered per-layer sandwich RMSNorm weights (`(1 + w) * rms_norm(x)` on the 4 layer norms; final `model.language_model.norm.weight` is unshifted `w`).
- **Perception encoder (`muse_glimmer_vision`, ~1.8B params, 50 layers, 809 vision tensors):**
  - ViT-G/14 (`hidden_size = 1536`, `intermediate_size = 8960`, `num_attention_heads = 16`, `patch_size = 14`, `patch_temporal = 2`, `merge_size = 2`, `pos_emb_height = 32`, `pos_emb_width = 32`, `use_ij_pos_encoding = true`, `video_compression_ratio = 4`, `image_token_id = 200092` = `<|patch|>`, `video_token_id = 200091` = `<|video|>`, repeating 3:1 `window_attention` / `full_attention` with Layer 49 `full_attention`), followed by `vision_adapter` (`projector_hidden_size = 4096`, `gelu`) and `vision_projection`.
  - Video processor parameters: `2.0 fps`, `max_frames = 600`, `frame_tokens = 256` (after 2×2 spatial merge and 2×2 `video_compression_ratio = 4` pooling), `patch_temporal = 2`.
- **Official DFlash-2 drafter ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), `5.16 GiB` BF16, 1 shard):**
  - `architectures = ["DFlash2DraftModel"]`, 5 sliding-window layers (`sliding_window = 2048`), `hidden_size = 6656`, `intermediate_size = 19968`, `num_attention_heads = 32`, `num_key_value_heads = 8`, `head_dim = 128`, `block_size = 16`, `mask_token_id = 201818`, `target_layer_ids = [1, 13, 25, 37, 49]`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`, unaligned shard header (`data_base % 16 == 8`), raw stored embeddings (`draftEmbeddingNorm = false`), and un-softcapped draft head (`draftSoftcap = false`).
- **Chat, reasoning, and tool-calling contract:**
  - `reasoning_effort` accepts `low`, `medium`, `high`, or `xhigh` (default `xhigh`), injecting the prompt-side instruction `Reasoning strength: <8 | 32 | 256 | 512>.` into the system block rather than hard-truncating output tokens.
  - Assistant turns emit multi-segment recipient blocks: `<|start|>assistant to=self<|message|>...<|eom|>` (reasoning), `to=commentary<|message|>...<|eom|>`, `to=<tool_name><|message|><atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls><|eom|>` (tool calls), and `to=user<|message|>...<|eot|>` (turn-ending content).
  - Recommended sampling defaults: `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`.

Upstream benchmarks from the official model card (evaluated at `xhigh`) define clear strengths and limits:

| Benchmark | Muse Glimmer 1.5 | Qwen4-35B-A3B | Qwen3.8-27B | Inkling 2 Mini |
| --- | ---: | ---: | ---: | ---: |
| Artificial Analysis Intelligence Index v5.0.2 | **34** | 25 | 20 | 20 |
| Output Tokens per Task (AA, lower is more concise) | **66.2K** | 205.1K | 110.0K | 151.8K |
| DeepSWE v1.1 (`mini_swe_agent_v2`) | **74.1** | 63.0 | 49.1 | 48.2 |
| Terminal-Bench 4.1 (AA) | **34.9** | 21.2 | 5.6 | 5.6 |
| FrontierCode-AA 2.0 (AA) | **26.2** | 16.1 | 14.9 | 15.1 |
| AutomationBench / ALE v1.1 / DeepSearchQA | **65.0 / 39.7 / 90.7** | 57.9 / 28.9 / 88.6 | 48.2 / 24.8 / 85.2 | 41.8 / 20.7 / 87.2 |
| OSWorld v2.1 / MMMU Pro / VideoMME v2 | **32.1 / 80 / 66.0** | 17.2 / 76 / 62.8 | 22.4 / 76 / 61.1 | 10.0 / 75 / 56.6 |
| Screenspot Pro (Original / With Python) | 72.6 / 83.9 | 70.0 / 71.4 | 60.2 / 43.3 | **76.5 / 87.7** |
| HLE Diamond / AA-Omniscience v1.1 | **24.7** / -5.9 | 11.1 / **2.0** | 15.3 / -6.0 | 15.2 / -9.0 |
| Siren AgentDojo attack pass@5 (↓) / benign pass@5 | **1.3** / 95.9 | 6.5 / 95.6 | 4.6 / **96.8** | 5.0 / 92.4 |

Known model limitations to preserve in documentation and tests:
- **No audio support:** Muse Glimmer 1.5 is not an ASR model; audio input and output are unsupported.
- **Closed-book factual calibration:** Negative AA-Omniscience (`-5.9`) indicates higher guessing propensity without retrieval tools.
- **Fine-grained GUI grounding:** Screenspot Pro trails Inkling 2 Mini.
- **Memory footprint:** Full multimodal `4bit-dynamic` (~16–18 GiB text + ~3.6 GiB BF16 vision + ~5.16 GiB BF16 drafter = ~25–27 GiB weights before KV) fits 64 GB Macs comfortably; 36 GB Macs require text-only or drafter-off operation, and 16 GB Macs cannot fit the model.

Strategic and research value for Genie on Apple Silicon:
1. Delivers the highest-scoring Apache-2.0 30B local coding and multimodal agent model in Genie.
2. Tests dense 30B + short reasoning traces + DFlash-2 + Apple9+ ANE FFN co-prefill head-to-head against `splash` (whose 1.9.0 release reports `142 tok/s` single-stream coding decode and `1,181 tok/s` 3,919-token prefill on a 32-core M5 Max with INT4 GGUF + DFlash-2) on AgentX 128K replay.
3. Exercises split KV storage (only 13 global NoPE layers paged in `KvPagePool` plus 39 local SWA-2048 ring layers: ~13.3 GB BF16 or ~6.7 GB Int8 at 1M context, plus ~80 MiB SWA ring per active sequence) across UMA and SSD Cold Tier prefix caching.
4. Evaluates PTQ MLX dynamic quantization (`4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic`, with AWQ / `--preserve-sensitive` fallback if required) against coding collapse and teacher-forced perplexity stability.

Codebase inspection identified seven concrete gaps in Genie today:
1. **No `muse_glimmer` model crate or split-KV runtime:** Genie has no config, alignment-safe loader, 52-layer text forward pass (weightless token norm, four layer RMSNorms with `post_norm_eps = 1e-8`, normless `qk_scale_factor = 3.87`, gated attention, `output_multiplier`, softcap), or 50-layer ViT-G/14 perception encoder. Furthermore, [kv_pool.rs](../crates/metal/src/kv_pool.rs) allocates all attention layers interleaved per 32-token page slot with causal masking only, so Muse Glimmer must split 13 global NoPE layers onto `KvPagePool` and 39 local SWA-2048 layers onto per-sequence ring buffers.
2. **No parameterized vision processor or out-of-process MP4/QuickTime `video_url` decoding:** [crates/vision](../crates/vision/src/lib.rs) hard-codes Qwen processor constants and inherits `unsafe_code = "forbid"` ([crates/vision/Cargo.toml](../crates/vision/Cargo.toml)); [protocol.rs](../crates/server/src/protocol.rs) rejects MP4/MOV `video_url` parts, global HTTP body limit defaults to `1 MiB`, remote visual fetch caps at `20 MiB`, and private-URL SSRF blocking defaults to `false`.
3. **No recipient-channel thinking parser or `<atem:...>` tool-call parser:** [thinking.rs](../crates/engine/src/thinking.rs) models fixed open/close tokens rather than multi-segment `to=self`/`to=commentary`/`to=<tool>`/`to=user` headers, and [parsers/mod.rs](../crates/server/src/parsers/mod.rs) lacks `OutputFormat::MuseGlimmer` and `<atem:function_calls>` parsing.
4. **ANE FFN co-prefill is coupled to `qwen3_5` and all-Q4 checkpoints:** [ane/src/prefill.rs](../crates/models/ane/src/prefill.rs) imports `qwen3_5::ane_ffn::AneFfnExecutor` ([qwen3_5/src/ane_ffn.rs](../crates/models/qwen3_5/src/ane_ffn.rs)) and concrete `qwen3_5::model::Model`, cannot move into zero-Metal [blocks/Cargo.toml](../crates/models/blocks/Cargo.toml), lacks post-FFN norm join ordering, and marks the whole model `PureGpu` if any layer's FFN is non-Q4G64.
5. **DFlash-2 config fails open on unknown scoring keys:** [dflash2/src/config.rs](../crates/models/dflash2/src/config.rs) silently ignores top-level scoring fields (`output_multiplier`, `final_logit_softcapping`) rather than failing closed when mismatched.
6. **No `muse_glimmer` converter manifest or adapter:** [tools/convert/cli.py](../tools/convert/cli.py) lacks a manifest for BF16 `muse_glimmer` dynamic quantization, BF16 vision preservation, and `Muse-Glimmer-1.5-30B-assistant` bundling.
7. **Missing `livecodebench`, `mmmu-pro`, teacher-forced perplexity, and `muse-glimmer-1.5-30b` catalog in `tools/bench`:** [eval_suite.py](../tools/bench/bench/eval_suite.py) lacks `livecodebench`, `mmmu-pro`, explicit collapse counters, and a perplexity harness; [engines.py](../tools/bench/bench/engines.py) and `config.py` lack `muse-glimmer-1.5-30b` `genie` vs `splash` arms.

### Goals

1. **Exact `muse_glimmer` runtime on Apple8, Apple9, and Apple10+ Metal:** Load raw BF16 [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and Genie MLX dynamic checkpoints (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`) in `#![forbid(unsafe_code)]` `crates/models/muse_glimmer`, handle unaligned safetensors shards (`data_base % 16 != 0`) via [io.rs](../crates/metal/src/io.rs) (`PreadTransport`) aligned fallback without double-residency, detect zero-centered vs pre-sanitized RMSNorm layouts via [blocks/src/lib.rs](../crates/models/blocks/src/lib.rs), use split KV (13 global NoPE layers on `KvPagePool` + 39 local SWA-2048 layers on per-sequence rings), and achieve both `100.0%` greedy token parity and full 202,048-way post-multiplier + post-softcap logit `max-abs`/KL parity against the upstream PyTorch reference.
2. **Full multimodal support aligned with Splash 1.9.0:** Implement the 50-layer ViT-G/14 perception encoder (`muse_glimmer_vision`) and adapter/projection (passing injected vision embeddings through the weightless token norm before Layer 0), parameterize `crates/vision` with `VisionProcessorConfig`, add isolated `#![deny(unsafe_code)]` crate `crates/video` (compiling a macOS Objective-C `AVAssetReader` shim via `clang` + `ar` with zero new third-party Rust crates and zero external `ffmpeg` binary) executed out-of-process via `genie __decode-video` with decompression-bomb pre-checks and wall-clock timeouts, and support `image_url`, `frame_sequence`, and `64 MiB` inline/remote MP4/QuickTime `video_url` inputs with route-scoped `96 MiB` body limits and default SSRF blocking.
3. **Production multi-protocol serving and native Hub download:** Serve `muse_glimmer` across `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/messages/count_tokens`, plus `genie serve`, `genie generate`, `genie plan`, `genie eval-ppl`, `genie attach`, and `genie detach`. Download private and public Hugging Face repositories through Genie's native `hf-hub`/Xet path ([hub.rs](../crates/genie/src/hub.rs)) using `HF_TOKEN`. Support `reasoning_effort` (`low`/`medium`/`high`/`xhigh` prompt-side `Reasoning strength: {8,32,256,512}`), multi-segment `to=self`/`to=commentary`/`to=<tool>`/`to=user` parsing, `<atem:...>` tool calls, continuous batching, and UMA + SSD Cold Tier prefix caching (persisting 13 global paged KV layers plus periodic/turn-boundary SWA-2048 ring snapshots) up to 1M context.
4. **Maximum availability and performance vs `splash` on AgentX:** Wire `meta-models/Muse-Glimmer-1.5-30B-assistant` through `crates/models/dflash2` (`TargetVocabInner::Metal`, `draftEmbeddingNorm = false`, `draftSoftcap = false`, fail-closed config validation) and unified `--speculative*` discovery, generalize Apple9+ ANE FFN co-prefill via `AneFfnHost` in [ane_ffn.rs](../crates/metal/src/ane_ffn.rs) with per-layer Q4G64 eligibility and post-FFN norm join ordering, profile bottlenecks via `GENIE_TRACE_ATTRIBUTION`, optimize verified Metal 3/4 hotspots without magic constants, benchmark against `splash` on AgentX (both same-weight MLX comparison and Splash factory-default `INT4-Q4_K` reference), and back-propagate verified Metal findings to [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).
5. **M2 Ultra quantization, M5 Max anti-collapse verification, and staged Hub publication:**
   - Extend `tools/convert` to produce validated (`0` findings) `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` MLX checkpoints (preserving BF16 vision tower and keeping FFN `Q4G64` in `q4-dynamic` for ANE eligibility, bundling `meta-models/Muse-Glimmer-1.5-30B-assistant` under `<out>/speculator/`, with `--method awq` / `--preserve-sensitive` recovery if needed) on an Apple M2 Ultra host, uploading `4bit-dynamic` initially as a **private** Hugging Face repository via `HF_TOKEN`.
   - Extend `tools/bench` with commit-pinned, SHA-256-verified `livecodebench` (`livecodebench/code_generation_lite`, commit `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`) and `mmmu-pro` (`MMMU/MMMU_Pro`, commit `0d7426df4ccb3d8704a992fe6850abee7c262127`) alongside `humaneval`, `math500`, `<atem:...>` tool-call checks, `genie eval-ppl` perplexity checks, collapse counters, and `agentx`.
   - Pull the private `4bit-dynamic` checkpoint onto Apple M5 Max (64 GiB) through Genie's `hf-hub`/Xet path, verify coding accuracy, perplexity, repetition collapse, and truncation against `8bit-dynamic` over paired `item_id` intersections, and only after verification passes flip `4bit-dynamic` to public, upload `5bit-dynamic` and `8bit-dynamic`, and add all three repositories to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

### Non-Goals

- Adding native Rust/Metal `fractional_q4` (`group_size = 256`) or NVFP4 (`1x16`) runtime kernels for Meta's pre-quantized `-INT4` / `-NVFP4` checkpoints.
- Supporting audio input/output or ASR endpoints for Muse Glimmer 1.5.
- Embedding Docker-based agent evaluation harnesses (`DeepSWE v1.1`, `Terminal-Bench 4.1`, `OSWorld`) into `tools/bench`.
- Requiring an external `ffmpeg` binary at runtime for video decoding.
- Adding model-branded CLI flags (such as `--muse-glimmer-*`) or new HTTP API endpoints.
- Fine-tuning or altering upstream model weights beyond `tools/convert` quantization and sanitization.
- Publishing any quantized repository publicly or mutating [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) before `4bit-dynamic` passes M5 Max anti-collapse and perplexity checks.
- Committing weights, datasets, tokens, hostnames, IP addresses, user home paths, or local reports into Git.

## Proposal

Execute the bring-up strictly through the 8-phase [genie-model-bringup](../.agents/skills/genie-model-bringup/SKILL.md) runbook. Reuse `crates/metal` linear dispatch (`Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`/`BF16`), `KvPagePool` (for the 13 global NoPE layers), `PreadTransport`, `crates/models/dflash2`, `crates/cache` (`RadixCache`, SSD `ColdTier`), `crates/vision`, and `crates/spec`. Add only model-agnostic, shape-parameterized Metal primitives where gaps exist, keeping Metal 3 shaders in `genie.metallib` and Apple10+ Metal 4 `mpp::tensor_ops` shaders isolated in `genie-tensor.metallib` (with matching `.family`, `.tensor`, and `machines.table` entries). Move the shared dense ANE seam (`AneFfnExecutor` + `AneFfnHost`) into `crates/metal/src/ane_ffn.rs` so `crates/models/blocks` stays pure `#![forbid(unsafe_code)]` with zero Metal dependencies. Isolate `muse_glimmer` orchestration and ViT-G/14 vision execution in `#![forbid(unsafe_code)]` `crates/models/muse_glimmer`, `<atem:...>` / recipient-channel parsing in `crates/server/src/parsers/muse_glimmer_atem.rs`, and macOS `AVFoundation` MP4/QuickTime decoding in an isolated `#![deny(unsafe_code)]` `crates/video` crate invoked out-of-process via `genie __decode-video`.

### User Stories

#### Story 1
As a Genie user, I want to pull and run `meta-models/Muse-Glimmer-1.5-30B` (raw BF16 or Genie MLX dynamic checkpoints) through `genie serve`, `genie generate`, and `genie plan` via Genie's native `hf-hub`/Xet downloader, so that I get exact local inference with zero manual setup.

#### Story 2
As a Claude Code, Codex, or Pi user, I want `Muse-Glimmer-1.5-30B` to work across Genie's existing OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints with `reasoning_effort`, multi-segment `to=self`/`to=user` thinking separation, `<atem:...>` tool-call parsing, and image/`frame_sequence`/MP4-MOV `video_url` inputs, so that agentic and multimodal workflows run without client changes.

#### Story 3
As a model maintainer, I want `tools/convert` to quantize `Muse-Glimmer-1.5-30B` (with bundled DFlash-2 drafter and BF16 vision tower) on an Apple M2 Ultra host into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints and upload them initially as private Hugging Face repositories via `HF_TOKEN`, so that unverified weights are never exposed publicly.

#### Story 4
As a quality engineer, I want to download the private `4bit-dynamic` checkpoint on Apple M5 Max via Genie's `hf-hub`/Xet path and evaluate it on coding and official model-card suites (`humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `<atem:...>` tool calls, and `genie eval-ppl` perplexity/collapse checks vs `8bit-dynamic`), so that `4bit-dynamic` becomes public and `5bit-dynamic`/`8bit-dynamic` are uploaded into `gpustack/genie` only after confirming zero collapse and expected perplexity.

#### Story 5
As a performance engineer, I want Genie to combine DFlash-2 speculative decoding, Metal 3/4 optimizations, Apple9+ ANE FFN co-prefill, continuous batching, and UMA + SSD prefix caching to maximize `Muse-Glimmer-1.5-30B` availability and speed, and compare it directly against `splash` on AgentX, so that Genie is competitive on long-horizon coding workloads and back-propagates verified Metal findings.

### Core Features & Acceptance Criteria

1. **Text Backbone Config, Alignment-Safe Weight Loader, Split KV, and Phase 3 Logit/KL Parity (`crates/models/muse_glimmer`)**
   - Keep `crates/models/muse_glimmer` strictly `#![forbid(unsafe_code)]`, reusing `metal::io::PreadTransport` ([io.rs](../crates/metal/src/io.rs)) for unaligned safetensors shards (`data_base % 16 != 0`) with a `genie: warning:` log and zero double-residency; include a synthetic `data_base % 16 == 8` regression test under `MTL_DEBUG_LAYER=1`.
   - Parse `config.json` (`model_type = "muse_glimmer"`, `text_config.model_type = "muse_glimmer_text"`) and `generation_config.json`, validating 52 layers, exact 3:1 `layer_types` and `layer_rope_theta` (13 zero-theta global layers, 39 `500000.0` local SWA-2048 layers), `qk_scale_factor`, `output_multiplier`, `final_logit_softcapping > 0`, `rms_norm_eps`, `post_norm_eps`, and EOS `[200001, 200008]` (confirming `<|eom|>` `200007` is not EOS).
   - Support raw BF16 and MLX dynamic checkpoints (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, `F32`) across both upstream (`model.language_model.*`, `lm_head`) and MLX (`language_model.model.*`, `language_model.lm_head`) prefixes, with structural `blocks::NormWeightCentering` detection ([blocks/src/lib.rs](../crates/models/blocks/src/lib.rs)) and load-time sanity warnings (leaving the weightless token norm unshifted).
   - Back the 13 global NoPE layers with `crates/metal`'s `KvPagePool` (`page_size = 32`, `Bf16`/`Int8`) and the 39 local SWA-2048 layers with per-sequence ring buffers (`ring_capacity = 2048 + max_batch_tokens`).
   - Execute FP32 residual stream, weightless input token RMSNorm, four FP32 layer RMSNorms (`1e-5` / `1e-8`), weightless per-head FP32 Q/K RMSNorm (`eps = 1e-5`) with Q-only `qk_scale_factor = 3.87`, gated attention (`self_attn.gate_proj`), unshifted final `model.language_model.norm.weight`, `output_multiplier`, and `final_logit_softcapping = 20.0`.
   - Pass Phase 3 parity against the upstream PyTorch oracle: layer-tap hidden states, full 202,048-way post-multiplier + post-softcap logit `max-abs` and KL divergence, `100.0%` greedy parity across short, `> 2048` SWA-crossing, and multi-turn prompts, plus a negative control that drops or swaps `output_multiplier` / `final_logit_softcapping` and MUST fail.

2. **50-Layer ViT-G/14 Vision Tower, Parameterized `crates/vision`, and Sandboxed MP4/QuickTime `video_url` (`crates/models/muse_glimmer`, `crates/vision`, `crates/video`, `crates/server`)**
   - Parameterize `crates/vision` with `VisionProcessorConfig` (keeping Qwen defaults unchanged while supporting Muse Glimmer's `patch_size = 14`, `merge_size = 2`, `patch_temporal = 2`, `video_compression_ratio = 4`, `max_image_tokens = 4096`, `fps = 2.0`, `max_frames = 600`, `frame_tokens = 256`) while keeping `crates/vision` `#![forbid(unsafe_code)]`.
   - Load BF16 `model.vision_tower.*`, `model.vision_adapter.*`, and `model.vision_projection.weight` (with optional `model.` prefix) and execute the 50-layer 3:1 window/full ViT-G/14 tower on Metal, passing injected vision embeddings through the weightless token RMSNorm before Layer 0 and verifying projector output numerical parity against upstream.
   - Add isolated `#![deny(unsafe_code)]` workspace crate `crates/video` compiling an Objective-C `AVAssetReader` shim via `clang` + `ar` in `build.rs` (zero new third-party Rust crates, linking macOS `AVFoundation`/`CoreMedia`/`CoreVideo`/`Foundation`, zero `ffmpeg` binary), invoked out-of-process through `genie __decode-video` with a wall-clock timeout, `64 MiB` compressed input cap, container metadata pre-check refusing decompression bombs (`duration * fps * pixels`) before decode, sampling-at-decode (`2.0 fps`), and a per-request decoded-byte budget.
   - Accept `image_url`, `frame_sequence`, and inline/remote MP4/QuickTime `video_url` across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages with a route-scoped `96 MiB` request body limit on video-bearing requests (preserving the global `1 MiB` limit), `64 MiB` remote video cap, default SSRF private-URL blocking, and clean `400` / `413` / `415` error codes. Fall back cleanly to text-only with a warning if a checkpoint omits the vision tower or carries unsupported quantized vision weights.

3. **DFlash-2 Speculative Decoding and Generalized Apple9+ ANE FFN Co-Prefill (`crates/metal`, `crates/models/ane`, `crates/models/dflash2`)**
   - Load `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash2DraftModel`, `block_size = 16`, `mask_token_id = 201818`, `target_layer_ids = [1, 13, 25, 37, 49]`, `num_target_layers = 52`, `sliding_window = 2048`, `data_base % 16 == 8` aligned fallback) via `TargetVocabInner::Metal` (`draftEmbeddingNorm = false`, `draftSoftcap = false`, zero dependency on `muse_glimmer`) and unified `--speculative*` discovery (`<model>/speculator/`, `speculative_config.model`, `<model>/dflash2/`). Make `dflash2::config` fail closed when unsupported or mismatched scoring keys are present.
   - Register both target and drafter formats in `required_muse_glimmer_kernels()`, preserve drafter capture across `max_tokens == 1` warmups, verify clean SWA ring + global KV rollback on rejected drafts, and achieve `100.0%` greedy parity against baseline decode.
   - Move `AneFfnExecutor`, `QuantizedTriple`, `AneFfnLayerWeights`, and generic `AneFfnHost` into [ane_ffn.rs](../crates/metal/src/ane_ffn.rs) (`crates/metal`) and generalize [ane/src/prefill.rs](../crates/models/ane/src/prefill.rs) over `AneFfnHost` with per-layer Q4G64 eligibility (`PureGpu` with reason when ineligible), explicit post-FFN norm join ordering (separate FFN output buffer -> ANE join -> `post_feedforward_layernorm` `1e-8` -> FP32 residual add), SWA-ring-safe idempotent failure re-run, `--no-ane-accelerate` opt-out, and zero regression on `qwen3_5`.

4. **Chat Template, Recipient-Channel Thinking, `<atem:...>` Tool Calling, Split-KV Prefix Caching, and Server/CLI Integration (`crates/engine`, `crates/server`, `crates/genie`)**
   - Render Muse Glimmer 1.5 chat prompts matching `chat_template.jinja` escaping (`<|`, `<image>`, `<video>`), `Reasoning strength: {8, 32, 256, 512}.` from `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`), deferred/full tool schema rendering, and `<|patch|>`/`<|video|>` placeholders.
   - Add `OutputFormat::MuseGlimmer` ([parsers/mod.rs](../crates/server/src/parsers/mod.rs), including Anthropic `output_config.effort` mapping) and `crates/server/src/parsers/muse_glimmer_atem.rs` implementing a byte-split-safe streaming state machine for multi-segment `to=self<|message|>...<|eom|>`, `to=commentary`, `to=<tool>`, `to=user<|message|>...<|eot|>`, and `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` XML parsing (including unclosed tags at EOS and injection-escape tests).
   - Implement `MuseGlimmerResident` with continuous batching (`1..=8`), EWMA chunked prefill, `RadixCache` + versioned SSD `ColdTier` persisting the 13 global paged KV layers plus periodic/turn-boundary SWA-2048 ring snapshots (documenting and testing partial-hit replay older than 2048 tokens), optional `thinking_budget` closure (`<|eom|><|start|>assistant to=user<|message|>`), and `100.0%` greedy parity across cold prefill, hot prefix hit, and ColdTier restore.
   - Verify native `hf-hub`/Xet download ([hub.rs](../crates/genie/src/hub.rs)) of private and public repositories via `HF_TOKEN`, `genie plan` RAM breakdown vs measured Peak RSS, `genie __decode-video` helper mode, and `genie eval-ppl` teacher-forced perplexity command.

5. **Metal 3/4 Kernel Hygiene, Attribution, Verification, and Living KB (`crates/metal`, `tools/verify`)**
   - Keep `crates/metal` strictly model-agnostic and shape-parameterized; never mutate tuned shipped kernels in place.
   - Keep pure Metal 3 shaders in `*.metal` (`genie.metallib`) and Apple10+ Metal 4 `mpp::tensor_ops` shaders isolated in `*_tensor.metal` + `*_tensor.tensor` + `*_tensor.family` (`genie-tensor.metallib`; omit non-`RouteFamily` `.tensor` stems from `machines.table` per `crates/metal/src/routing.rs`), verified by `make build metallib`.
   - Register every new or dispatched kernel in [metallib.rs](../crates/metal/src/metallib.rs), [nn.rs](../crates/metal/src/nn.rs) (`wrapper_fallbacks`), and [attribution.rs](../crates/metal/src/attribution.rs).
   - Add deterministic `tools/verify` suites (vs FP64/FP32 reference) and `--negative-control` tests; pass `make verify`, `make verify negative-control`, `make verify roofline`, and `make verify roofline-negative-control`.
   - Profile `c = 1`, `c = 4`, and `>= 1K` prefill via `GENIE_TRACE_ATTRIBUTION=kernel:<path>` and back-propagate every verified Apple Silicon finding into [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).

6. **Converter, Coding/Official Evals, Perplexity Gate, AgentX vs `splash`, and Gated Publication (`tools/convert`, `tools/bench`)**
   - Add `tools/convert/manifest_muse_glimmer.toml` and `tools/convert/convert/models/muse_glimmer.py` supporting `q4-dynamic`, `q5-dynamic`, `q6-dynamic`, and `q8-dynamic` from BF16, preserving BF16 vision tower + norms + sensitive layers, keeping FFN `Q4G64` in `q4-dynamic` for ANE eligibility, bundling `meta-models/Muse-Glimmer-1.5-30B-assistant` under `<out>/speculator/` via `--speculator`, and supporting `--method awq` and `--preserve-sensitive <gates|sensitive|trunk>`. Pass `tools/convert validate --out <dir>` with `0` findings (with a negative-control test on corrupted output).
   - Quantize `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` on the Apple M2 Ultra build host (via SSH `$GENIE_M2U_HOST`); upload `4bit-dynamic` first as a **private** Hugging Face repository via `HF_TOKEN`.
   - Add commit-pinned, SHA-256-verified `livecodebench` (with security-reviewed stdin pipe inside `_build_macos_sandbox_profile` + rlimits) and `mmmu-pro` suites, explicit `repetition_collapse_count` and `truncated_thinking_count` metrics, `<atem:...>` tool-call checks, a `genie eval-ppl` perplexity runner (with negative control on perturbed weights), and a `muse-glimmer-1.5-30b` catalog entry (`genie` and `splash` arms) to `tools/bench`.
   - On Apple M5 Max (64 GiB), pull the private `4bit-dynamic` repository through Genie's `hf-hub`/Xet downloader and evaluate `humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `<atem:...>` tool calls, and perplexity/collapse metrics against `8bit-dynamic` (paired `item_id` intersections).
   - Run `agentx` (128K, `c = 2`, aligned sampling and concurrency) on Apple M5 Max comparing `genie` (+ DFlash-2 + ANE) against `splash` (both same-weight MLX `4bit-dynamic` and Splash factory-default `INT4-Q4_K` reference).
   - Only after `4bit-dynamic` passes anti-collapse, coding accuracy, and expected perplexity checks: flip `4bit-dynamic` to public, upload `5bit-dynamic` and `8bit-dynamic`, register all three in [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie), and update `tools/convert/README.md`, `tools/bench/README.md`, `docs/convert.md`, `docs/bench.md`, and `docs/serve.md`.

### Notes / Constraints / Caveats

- **Execution environment (confirmed):** All Rust builds, Metal metallib builds, `make verify`, M5 Max anti-collapse/perplexity evals, and `splash` AgentX comparisons run locally on Apple M5 Max (64 GiB). BF16 -> MLX `4/5/8bit-dynamic` quantization and initial private Hub uploads run on the remote Apple M2 Ultra build host over SSH (`$GENIE_M2U_HOST`, reached when online/awake during T9).
- **Approved framework linkage and workspace crate:** `crates/video` is an authorized workspace crate (`#![deny(unsafe_code)]`) compiling an Objective-C `AVAssetReader` shim via `clang` + `ar` in `build.rs` (mirroring [crates/genie/build.rs](../crates/genie/build.rs)), linking macOS `AVFoundation`, `CoreMedia`, `CoreVideo`, and `Foundation` with zero new third-party Rust crates, executed out-of-process via `genie __decode-video`, paired with a route-scoped `96 MiB` video request body cap.
- **Language and workspace invariants:** Single self-contained Rust binary with embedded metallibs; no Python bindings or external library targets; `#![forbid(unsafe_code)]` across workspace crates (`crates/models/muse_glimmer`, `crates/models/blocks`, `crates/vision`, etc.) except minimal audited FFI boundaries (`crates/metal`, `crates/models/ane`, `crates/video`, `crates/genie/src/oslog.rs`).
- **Compiler-derived Metal layouts:** Every Metal constant-buffer struct MUST mirror a `#[repr(C)]` Rust struct sized with `std::mem::size_of::<T>()` and validated under `MTL_DEBUG_LAYER=1`.
- **Naming standard:** Follow Genie's `UpperCamelCase` acronym rules (`Bf16`, `Kv`, `Swa`, `Ane`, `Vlm`), zero model-brand names in `crates/metal`, and `_r<rows>` (never `_m1`–`_m15`) for small row counts.
- **No magic-constant tuning:** Every dispatch cutoff, tile size, or memory budget must derive from hardware geometry, UMA headroom, or measured Roofline boundaries.
- **Zero-copy alignment guardrail:** Raw `meta-models/Muse-Glimmer-1.5-30B` shards `00002`/`00003` and `Muse-Glimmer-1.5-30B-assistant` have `data_base % 16 == 8`; never assume 16-byte safetensors alignment.
- **Dense 30B memory budget:** Full multimodal `4bit-dynamic` + BF16 vision + BF16 drafter (~25–27 GiB weights before KV) fits 64 GB Macs comfortably; 36 GB Macs require text-only or drafter-off operation; `8bit-dynamic` (~34–36 GiB + vision + drafter) targets 64 GB+ Macs and M2 Ultra.

### Boundaries

- **Always:**
  - Confirm Phase 3 layer-tap hidden-state and full 202,048-way post-multiplier + post-softcap logit/KL parity (plus `100.0%` greedy parity) before adding batched, fused, ANE, or speculative optimizations.
  - Keep `tools/convert validate --out <dir>` at `0` findings before any benchmark or Hub upload.
  - Upload `4bit-dynamic` as **private** first until M5 Max coding, perplexity, and anti-collapse gates pass.
  - Test `4bit-dynamic` on M5 Max via Genie's native `hf-hub`/Xet download path.
  - Keep CPU, mock, GPU, and benchmark evidence distinct, and back-propagate verified Metal findings to [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).
  - Run `make lint`, `make test`, `make build metallib`, and `make verify` (+ negative controls and roofline gates) before shipping.
- **Ask first:**
  - Before making any private Hugging Face repository public, uploading final `5bit-dynamic`/`8bit-dynamic` public repos, or modifying [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) if `4bit-dynamic` shows unexpected coding degradation or requires switching quantization recipe (`--method awq` or `--preserve-sensitive`).
  - Before adding any third-party Rust crate beyond the authorized macOS system framework linkage in `crates/video`.
  - Before changing any shipped model's Metal dispatch threshold or workspace Cargo lint policy.
- **Never:**
  - Mutate an existing tuned Metal kernel in place in a way that regresses shipped models.
  - Commit model weights, datasets, `HF_TOKEN`, IP addresses, hostnames, user home paths, or local benchmark scratch files into Git.
  - Require an external `ffmpeg` binary at runtime.
  - Silently ignore unaligned shards, missing tensors, unknown drafter scoring keys, or NaN/Inf logits.

### Risks and Mitigations

- **Interleaved `KvPagePool` blowing up 1M KV memory (53 GB vs 13.3 GB) →** Split KV storage: page only the 13 global NoPE layers in `crates/metal`'s `KvPagePool` and keep the 39 local SWA-2048 layers in per-sequence ring buffers (`ring_capacity = 2048 + max_batch_tokens`), persisting SWA snapshots at periodic and turn boundaries in `RadixCache` / SSD `ColdTier`.
- **Greedy-only parity hiding missing or misordered `output_multiplier` / `final_logit_softcapping = 20.0` →** Require full 202,048-way logit `max-abs` and KL parity against PyTorch reference plus a negative control that drops or swaps multiplier/softcap and MUST fail.
- **PTQ `4bit-dynamic` coding or `<atem:...>` collapse compared to Meta's QAD `INT4` →** Measure paired `humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `<atem:...>` compliance, `repetition_collapse_count`, `truncated_thinking_count`, and `genie eval-ppl` perplexity against `8bit-dynamic` while private; apply `--method awq` and/or `--preserve-sensitive` and re-test before public release.
- **FP32 vs BF16 numerical drift from double post-norms (`1e-8`), weightless token norm, and `qk_scale_factor = 3.87` →** Keep the residual stream and all RMSNorm reductions in FP32 and verify zero-row/padded-row `1e-8` stability with an FP16-accumulator negative control.
- **Unaligned safetensors headers (`data_base % 16 == 8`) causing Metal validation failures or 2× UMA double-residency →** Enforce per-shard alignment checks with `metal::io::PreadTransport` aligned fallback, drop temporary mappings immediately, test synthetic `data_base % 16 == 8` shards, and verify under `MTL_DEBUG_LAYER=1`.
- **Malformed MP4/MOV `video_url` inputs, decompression bombs, or SSRF →** Decode out-of-process in `genie __decode-video` (`crates/video`) with wall-clock timeout, `64 MiB` input cap, route-scoped `96 MiB` HTTP body cap (preserving global `1 MiB`), metadata `duration * fps * pixels` pre-check before decode, sampling-at-decode (`2.0 fps`), and default SSRF private-URL blocking.
- **ANE FFN generalization regressing `qwen3_5` or breaking SWA ring idempotency on lane failure →** Host `AneFfnExecutor`/`AneFfnHost` in `crates/metal/src/ane_ffn.rs`, enforce separate FFN output buffer -> ANE join -> `post_feedforward_layernorm` -> residual add, size SWA rings to `window + block_rows` (or snapshot), and run the `qwen3_5` prefill parity regression suite.
- **Unfair `genie` vs `splash` AgentX comparison →** Benchmark both symmetric same-weight MLX `4bit-dynamic` arms and Splash's factory-default `INT4-Q4_K` arm with identical AgentX seed, sampling parameters, context cap, and concurrency.

## Design Details

### Commands

**Environment:** Local Apple M5 Max (`64 GiB`, macOS, `cargo`, `python3`) runs all builds, tests, `make verify`, M5 Max evaluations, and `splash` AgentX comparisons. Remote Apple M2 Ultra (`$GENIE_M2U_HOST` via SSH) runs `tools/convert` quantization and staged private uploads for T9.

```sh
# Zero-download upstream recon (local M5 Max)
python3 .agents/skills/genie-model-bringup/scripts/inspect_hf_model.py meta-models/Muse-Glimmer-1.5-30B
python3 .agents/skills/genie-model-bringup/scripts/inspect_hf_model.py meta-models/Muse-Glimmer-1.5-30B-assistant

# Build, lint, test, and Metal verification gates (local M5 Max)
make build metallib
make lint
make test
make test cpu
make test convert
make test harness
make verify
make verify negative-control
make verify roofline
make verify roofline-negative-control
make ci

# M2 Ultra quantization, validation, and staged private upload (remote SSH $GENIE_M2U_HOST)
python3 -m tools.convert convert \
  --source meta-models/Muse-Glimmer-1.5-30B \
  --speculator meta-models/Muse-Glimmer-1.5-30B-assistant \
  --preset q4-dynamic \
  --out <out-4bit-dynamic>
python3 -m tools.convert validate --out <out-4bit-dynamic>
python3 -m tools.convert upload \
  --out <out-4bit-dynamic> \
  --upload-repo gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic \
  --private

# M5 Max native hf-hub/Xet plan, perplexity, and serve (local M5 Max, HF_TOKEN set)
genie plan gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic
genie eval-ppl gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic --corpus <pinned-corpus>
genie serve gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic

# M5 Max anti-collapse evals and AgentX vs splash benchmark (local M5 Max)
python3 tools/bench/run.py \
  --models muse-glimmer-1.5-30b \
  --engines genie \
  --suites humaneval,livecodebench,mmmu-pro,math500 \
  --eval-seed 42
python3 tools/bench/run.py \
  --models muse-glimmer-1.5-30b \
  --engines genie,splash \
  --suites prefill,decode,cached,concurrent,vision,agentx \
  --speculative-mode both
```

### Project Structure

```text
crates/
├── metal/               # Model-agnostic Metal 3/4 kernels, KvPagePool, PreadTransport, AneFfnExecutor/AneFfnHost, attribution
├── vision/              # #![forbid(unsafe_code)] VisionProcessorConfig + image/frame planning
├── video/               # Isolated #![deny(unsafe_code)] macOS AVAssetReader ObjC shim (clang+ar, zero extra crates)
├── models/
│   ├── blocks/          # Pure safe Rust NormWeightCentering, SWA helpers (zero Metal dependency)
│   ├── ane/             # Generalized Apple9+ ANE FFN co-prefill over metal::ane_ffn::AneFfnHost
│   ├── dflash2/         # DFlash-2 drafter runtime (aligned load, TargetVocabInner::Metal, fail-closed config)
│   └── muse_glimmer/    # #![forbid(unsafe_code)] config, aligned loader, 52L text + split KV, 50L ViT-G/14, chat framing
├── engine/              # MuseGlimmerResident continuous batching, split-KV prefix cache + ColdTier SWA snapshots, DFlash-2 loop
├── server/              # OutputFormat::MuseGlimmer, muse_glimmer_atem.rs parser, route-scoped 96 MiB video_url ingress
└── genie/               # Auto-detection, hf-hub/Xet download, plan/serve/generate/eval-ppl/__decode-video wiring
tools/
├── convert/             # manifest_muse_glimmer.toml + convert/models/muse_glimmer.py + validation tests
├── verify/              # Deterministic Metal kernel correctness & negative-control suites
└── bench/               # livecodebench + mmmu-pro suites, collapse/perplexity checks, muse-glimmer-1.5-30b & splash AgentX arms
docs/                    # Aligned serve.md, convert.md, bench.md, and tool READMEs
```

### Code Style

Follow Genie's naming standard (`UpperCamelCase` acronyms, `#![forbid(unsafe_code)]` outside vetted boundaries, `Result<T, <Subject>Error>`), reuse `blocks::NormWeightCentering` and `blocks::norm_weight_centering_warning` from [blocks/src/lib.rs](../crates/models/blocks/src/lib.rs) directly, and keep the ANE FFN seam in `crates/metal` matching [qwen3_5/src/ane_ffn.rs](../crates/models/qwen3_5/src/ane_ffn.rs):

```rust
pub trait AneFfnHost {
    fn hidden_size(&self) -> usize;
    fn intermediate_size(&self) -> usize;
    fn num_layers(&self) -> usize;
    fn ane_ffn_weights(&self) -> Vec<Option<AneFfnLayerWeights>>;
}
```

### Implementation Plan

Task DAG (Wave 0: `T1`, `T2`, `T4`, `T5` parallel; Wave 1: `T3`, `T6`, `T7`, `T9` parallel as blockers clear; Wave 2: `T8`; Wave 3: `T10` -> `T11`):

- [x] **T1 · Model-agnostic Metal primitives, ANE seam extraction, and `tools/verify` suites**
      Blocked by: None
      Owns: `crates/metal/**`, `crates/models/ane/**`, `crates/models/qwen3_5/src/ane_ffn.rs`, `crates/models/qwen3_5/src/model.rs`, `tools/verify/**`
      Gate: review
      Acceptance: Move `AneFfnExecutor`, `QuantizedTriple`, `AneFfnLayerWeights`, and generic `AneFfnHost` into `crates/metal/src/ane_ffn.rs` (keeping `crates/models/blocks` zero-Metal and `#![forbid(unsafe_code)]`); relax `crates/models/ane/src/mil_text.rs::shape_of` hidden alignment to `512` (`<= 8192`) for `hidden_size = 6656`; generalize `crates/models/ane/src/prefill.rs` over `AneFfnHost` with compact-ordinal double-buffering, per-layer Q4G64 eligibility (`PureGpu` with reason when ineligible), and post-FFN norm join ordering (separate FFN output buffer -> ANE join -> post-FFN norm -> residual add) while keeping `qwen3_5` prefill parity and startup self-check unchanged. Add additive, shape-parameterized Metal 3 (`genie.metallib`) and Apple10+ Metal 4 (`*_tensor.metal` + `.tensor` + `.family`, leaving `machines.table` unchanged) primitives for weightless FP32 RMSNorm, fused post-norm residual-add + next-norm (`eps = 1e-8`), weightless per-head FP32 Q/K RMSNorm + Q-only `qk_scale_factor` + NeoX RoPE/NoPE, SWA ring-KV attention (Metal 3 + Apple10+ Metal 4 TensorOps), and `logit_scale_softcap_{f32,vec4_f32}`; register all kernels in `metallib.rs`, `nn.rs` (`wrapper_fallbacks`), and `attribution.rs`; add deterministic `tools/verify` (`sandwich_norm_swa_attn`, updating suite count `36 -> 37`) + `--negative-control` suites.
      Verify: `make build metallib && cargo test -p metal -p ane -p qwen3_5 && make verify && make verify negative-control`

- [x] **T2 · Vision processor parameterization and isolated out-of-process MP4/QuickTime decoder (`crates/vision`, `crates/video`)**
      Blocked by: None
      Owns: `crates/vision/**`, `crates/video/**`, `Cargo.toml`, `Cargo.lock`
      Gate: review
      Acceptance: Add `VisionProcessorConfig` to `crates/vision` preserving Qwen defaults and supporting Muse Glimmer parameters (`patch_size = 14`, `merge_size = 2`, `patch_temporal = 2`, `video_compression_ratio = 4`, `max_image_tokens = 4096`, `fps = 2.0`, `max_frames = 600`, `frame_tokens = 256`) while keeping `crates/vision` `#![forbid(unsafe_code)]`. Add isolated `#![deny(unsafe_code)]` workspace crate `crates/video` compiling an Objective-C `AVAssetReader` shim via `clang` + `ar` in `build.rs` (zero new third-party Rust crates, linking macOS `AVFoundation`/`CoreMedia`/`CoreVideo`/`Foundation`, zero `ffmpeg` binary) invoked out-of-process with wall-clock timeout, `64 MiB` input cap, container metadata pre-check refusing decompression bombs (`duration * fps * pixels`) before decode, sampling-at-decode (`2.0 fps`), and per-request decoded-byte budget.
      Verify: `cargo test -p vision -p video`

- [x] **T3 · `<atem:...>` & recipient-channel output parser, `OutputFormat::MuseGlimmer`, and video HTTP ingress (`crates/server`)**
      Blocked by: T2
      Owns: `crates/server/**`
      Gate: review
      Acceptance: Add `OutputFormat::MuseGlimmer` (`low`/`medium`/`high`/`xhigh` + Anthropic `output_config.effort` mapping) and `crates/server/src/parsers/muse_glimmer_atem.rs` implementing a byte-split-safe streaming state machine for multi-segment `to=self<|message|>...<|eom|>`, `to=commentary`, `to=<tool>`, `to=user<|message|>...<|eot|>`, and `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` XML parsing (including unclosed tags at EOS and injection-escape tests). Wire MP4/QuickTime `video_url` (data URI + bounded remote fetch with `64 MiB` cap and SSRF private-URL blocking enabled by default) across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages with a route-scoped `96 MiB` body limit on video-bearing requests (preserving global `1 MiB` limit) and `400`/`413`/`415` error mapping.
      Verify: `cargo test -p server`

- [x] **T4 · Converter manifest, Muse Glimmer adapter, and validation suite (`tools/convert`)**
      Blocked by: None
      Owns: `tools/convert/**`
      Acceptance: Add `tools/convert/manifest_muse_glimmer.toml` and `tools/convert/convert/models/muse_glimmer.py` for BF16 `muse_glimmer` (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`), preserving BF16 vision tower (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.weight`), norms, and sensitive layers, keeping FFN weights `Q4G64` in `q4-dynamic` for ANE eligibility, supporting `--method awq` and `--preserve-sensitive <gates|sensitive|trunk>`, and bundling `meta-models/Muse-Glimmer-1.5-30B-assistant` via `--speculator` (`<out>/speculator/`). Add unit tests and a negative-control validation test confirming `validate --out <dir>` reports `0` findings on valid outputs and non-zero on corrupted outputs.
      Verify: `make test convert`

- [x] **T5 · Benchmark harness extensions: `livecodebench`, `mmmu-pro`, collapse/perplexity checks, and `splash` AgentX catalog (`tools/bench`)**
      Blocked by: None
      Owns: `tools/bench/**`
      Gate: review
      Acceptance: Add commit-pinned, SHA-256-verified `livecodebench` (`livecodebench/code_generation_lite` @ `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, with security-reviewed stdin pipe inside `_build_macos_sandbox_profile` + rlimits blocking network and file writes) and `mmmu-pro` (`MMMU/MMMU_Pro` @ `0d7426df4ccb3d8704a992fe6850abee7c262127`). Emit explicit `repetition_collapse_count`, `truncated_thinking_count`, `<atem:...>` tool-call compliance metrics, and a teacher-forced perplexity runner (with negative control rejecting perturbed weights). Register `muse-glimmer-1.5-30b` with `genie` and `splash` arms (same-weight MLX `4bit-dynamic` and Splash factory-default `INT4-Q4_K` on `agentx`).
      Verify: `make test harness`

- [x] **T6 · `crates/models/muse_glimmer` text + ViT-G/14 runtime, split KV, aligned loader, and Phase 3 oracle parity (PoC)**
      Blocked by: T1, T2
      Owns: `crates/models/muse_glimmer/**`, `Cargo.toml`
      Gate: review
      Acceptance: Implement `#![forbid(unsafe_code)]` crate `crates/models/muse_glimmer` (`config.rs`, `weights.rs` reusing `metal::io::PreadTransport` for unaligned `data_base % 16 == 8` fallback with zero double-residency, `blocks::NormWeightCentering` detection, `chat.rs` matching `chat_template.jinja` escaping + `Reasoning strength: {8,32,256,512}.` + `<|patch|>`/`<|video|>` placeholders, `model.rs` 52-layer FP32-residual forward pass with split KV — 13 global NoPE layers on `KvPagePool` + 39 local SWA-2048 layers on per-sequence ring — weightless token norm over text+vision rows, four layer norms, `qk_scale_factor = 3.87`, gated attention, `output_multiplier`, `final_logit_softcapping = 20.0`, `AneFfnHost`, teacher-forced NLL helper, and `vision.rs` 50-layer ViT-G/14 + adapter/projection). Pass synthetic `data_base % 16 == 8` test under `MTL_DEBUG_LAYER=1`, SWA boundary tests (2047/2048/2049), vision embedding parity, and Phase 3 layer-tap hidden-state + 202,048-way post-multiplier/post-softcap logit `max-abs` & KL parity vs PyTorch oracle (plus negative control dropping or swapping multiplier/softcap).
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p muse_glimmer`

- [x] **T7 · DFlash-2 fail-closed config and `MetalVocabularyRef` verification (`crates/models/dflash2`)**
      Blocked by: T1
      Owns: `crates/models/dflash2/**`
      Gate: review
      Acceptance: Verify `crates/models/dflash2` loads `meta-models/Muse-Glimmer-1.5-30B-assistant` (`target_layer_ids = [1, 13, 25, 37, 49]`, `num_target_layers = 52`, `sliding_window = 2048`, `block_size = 16`, `mask_token_id = 201818`, `data_base % 16 == 8` aligned fallback) via `TargetVocabInner::Metal` with zero dependency on `muse_glimmer` (`draftEmbeddingNorm = false`, `draftSoftcap = false`). Make `RawConfig`/`RawDflashConfig` fail closed when unsupported or mismatched scoring keys are present, and add draft-logit parity tests against upstream `DFlash2DraftModel`.
      Verify: `cargo test -p dflash2`

- [x] **T8 · `MuseGlimmerResident`, split-KV prefix cache + ColdTier SWA snapshots, DFlash-2 loop, and CLI/server wiring (`crates/engine`, `crates/genie`)**
      Blocked by: T3, T6, T7
      Owns: `crates/engine/**`, `crates/genie/**`
      Gate: review
      Acceptance: Implement `crates/engine/src/muse_glimmer_resident.rs` with continuous batching (`1..=8`), EWMA chunked prefill, `RadixCache` + versioned SSD `ColdTier` persisting 13 global paged KV layers plus periodic/turn-boundary SWA-2048 ring snapshots (with tested behavior on arbitrary branch points > 2048), optional `thinking_budget` closure (`<|eom|><|start|>assistant to=user<|message|>`), DFlash-2 multi-lane verification & SWA ring rollback (`max_tokens == 1` warmup capture preserved), and Apple9+ ANE FFN co-prefill with idempotent failure re-run. Wire `crates/genie` auto-detection, `OutputFormat::MuseGlimmer`, native `hf-hub`/Xet private/public download, accurate `genie plan` RAM breakdown (honest 36 GB vs 64 GB feasibility), `genie __decode-video` sandboxed helper entrypoint, and `genie eval-ppl` teacher-forced perplexity command.
      Verify: `cargo test -p engine -p genie && make lint && make test cpu`

- [x] **T9 · M2 Ultra quantization (`4bit`/`5bit`/`8bit-dynamic`) and staged private HF upload**
      Blocked by: T4
      Owns: `external-m2u-artifacts`
      Gate: review
      Acceptance: On the Apple M2 Ultra build host (`$GENIE_M2U_HOST`), convert `meta-models/Muse-Glimmer-1.5-30B` + `--speculator meta-models/Muse-Glimmer-1.5-30B-assistant` into `q4-dynamic`, `q5-dynamic`, and `q8-dynamic`; pass `tools/convert validate --out <dir>` with `0` findings on all three; upload `4bit-dynamic` as a private Hugging Face repository (`--upload-repo gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic --private`) via `HF_TOKEN` and stage `5bit-dynamic`/`8bit-dynamic` for post-gate publication.
      Verify: `python3 -m tools.convert validate --out <dir>` exits `0` (`0` findings) for all three variants and HF Hub API confirms private `4bit-dynamic` repository availability.

- [x] **T10 · M5 Max native `hf-hub`/Xet validation, anti-collapse/perplexity gate, Metal optimization, and `splash` AgentX comparison**
      Blocked by: T5, T8, T9
      Owns: `crates/metal/**`, `crates/models/muse_glimmer/**`, `crates/engine/**`, `.agents/skills/genie-metal-kernels-overview/**`
      Gate: review
      Acceptance: On Apple M5 Max (64 GiB), pull private `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` through Genie's `hf-hub`/Xet downloader (`HF_TOKEN`) and verify `genie plan` vs measured Peak RSS. Evaluate `humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `<atem:...>` tool calls, and `genie eval-ppl` perplexity + collapse counters against `8bit-dynamic` over paired `item_id` intersections (re-quantizing on M2U with `--method awq` / `--preserve-sensitive` if collapse or unexpected degradation occurs). Profile `c = 1`, `c = 4`, and `>= 1K` prefill via `GENIE_TRACE_ATTRIBUTION`, land hardware-grounded optimizations without regressing shipped models, benchmark `agentx` (128K, `c = 2`) head-to-head against `splash` (same MLX weights and factory-default `INT4-Q4_K`), and back-propagate verified Metal findings into `.agents/skills/genie-metal-kernels-overview/`.
      Result: Verified on Apple M5 Max (`64 GiB`, `40` cores, macOS 26.6.2) and Apple M2 Ultra (`192 GiB`) using `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` + bundled `BF16` DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`) vs `splash` (`1.9.0`, `f3e5792c`). Perplexity (`genie eval-ppl`, `2,047` tok, `bf16` KV): `BF16` `2.1213` (`mean_nll = 0.7520`), `8bit-dynamic` `2.1213` (`+0.004%`), `5bit-dynamic` `2.1175` (`-0.175%`), `4bit-dynamic` `2.1415` (M2U) / `2.1412` (M5 Max, `+0.94%` vs `BF16`, `0.013%` cross-chip delta; `int8` KV `2.1415`, `+0.014%`). Anti-collapse gate (`medium`, seed `42`, `32` items/suite, `1.13 GiB` Peak RSS): `humaneval` `96.88%` (`31/32`), `math500` `90.62%` (`29/32`, `0` collapse, `0` trunc), `mmmu-pro` `83.33%` (`25/30`, `0` collapse, live 50L ViT-G/14), `livecodebench` `50.00%` (`14/28`, `0` collapse), plus live 30B `<atem:...>` tool-calling compliance `4/4` (`100.0%`, `0` leaked tags, clean `to=self` reasoning isolation). AgentX (`128K`, `c = 2`, `300s` probe): `genie+dflash2 (splash config)` `69.24 tok/s` (`2.55×`), `37.17 tok/s` output (`2.38×`), `16` completed (`0` err), `8.71 GiB` Peak RSS; `genie+dflash2` factory `71.01 tok/s` (`2.15×`), `29.18 tok/s` output (`1.04×`), `15` completed (`0` err), `10.91 GiB` Peak RSS vs `splash+df2` `27.10` / `33.06 tok/s`. Standard Text (`8K`, `T = 0`, `100.0%` greedy parity vs Splash `5.0%` / `4.2%`): `5.43 s` E2E, `68.05` / `117.65` (`2.68×`) / `161.15` (`2.19×`) tok/s (`1×` / `2×` / `4×`), Vision Cold `1×` TTFT `3,054 ms` / `3,566 ms` vs Splash `4,609 ms` / `4,620 ms`, Peak RSS `4.67–5.39 GiB` vs `6.87–6.89 GiB`.
      Verify: `make build metallib && make lint && make test && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` plus archived paired eval & AgentX summaries in `$BENCH_HOME/results/`.

- [x] **T11 · Gated public Hub release (`4bit`/`5bit`/`8bit-dynamic` + `gpustack/genie`) and documentation alignment**
      Blocked by: T10
      Owns: `docs/**`, `tools/convert/README.md`, `tools/bench/README.md`
      Gate: review
      Acceptance: After T10 clears all coding, perplexity, and anti-collapse gates, switch `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` to public, upload `5bit-dynamic` and `8bit-dynamic`, register all three in `gpustack/genie`, verify generated checkpoint `README.md` contains zero host paths or secrets, and update `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, and `tools/bench/README.md`.
      Result: Switched `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` (`b66421b90edc`, 25 files) to public, uploaded `gpustack/Muse-Glimmer-1.5-30B-MLX-5bit-dynamic` (`f6c06eaf809e`, 25 files) and `gpustack/Muse-Glimmer-1.5-30B-MLX-8bit-dynamic` (`a69d1f833104`, 25 files) publicly, and registered all three in `gpustack/genie` (36 collection items verified live). Updated SVG diagrams (`bench-muse-glimmer-1.5-30b.svg`, `bench-agentx.svg`), `tools/bench/reproduce.sh`, `docs/bench.md`, `docs/serve.md`, `docs/convert.md`, `tools/convert/README.md`, `tools/bench/README.md`, and `README.md`.
      Verify: `make ci && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` and HF Hub collection check on `gpustack/genie`.

### Test Plan
[ ] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Confirm existing `qwen3_5` ANE prefill parity and startup self-check tests pass before extracting `AneFfnHost` into `crates/metal/src/ane_ffn.rs`.
- Confirm existing `crates/vision` Qwen pixel-budget and `frame_sequence` tests pass before introducing `VisionProcessorConfig`.
- Confirm existing `crates/server` `1 MiB` body-limit, `image_url`, `frame_sequence`, and `parsers` tests pass before adding route-scoped video limits and `OutputFormat::MuseGlimmer`.
- Confirm baseline `make verify`, `make verify negative-control`, `make verify roofline`, and `make verify roofline-negative-control` pass on the base commit before adding Metal shaders.

#### Unit tests
- `crates/models/muse_glimmer`: `2026-12-20` - target >= 85% line coverage on config/loader/chat/framing (52-layer 3:1 schedule validation and mutated-config rejection; `qk_scale_factor` vs FP64 oracle; `eps = 1e-8` zero/padded-row stability + FP16-accumulator negative control; zero-centered vs one-centered `NormWeightCentering` with unshifted weightless token norm; `gate_proj` layout; dual tensor-prefix mapping; synthetic `data_base % 16 == 8` shard under `MTL_DEBUG_LAYER=1` with zero double-residency; 32×32 `ij` position interpolation; odd-frame `patch_temporal = 2` padding and `video_compression_ratio = 4` token counts).
- `crates/metal` & `tools/verify`: `2026-12-20` - 100% of newly registered kernels covered by GPU correctness vs FP64/FP32 reference + `--negative-control` (weightless FP32 RMSNorm, fused post-norm residual-add + next-norm, normless QK scale, `hd128` windowed/NoPE attention, `logit_softcap_f32`).
- `crates/models/ane` & `crates/models/qwen3_5`: `2026-12-20` - per-layer Q4G64 eligibility, mixed-precision `PureGpu` reporting with reason, ANE-on vs ANE-off post-FFN norm parity, mid-block lane-failure idempotent re-run over SWA ring, and unchanged `qwen3_5` regression suite.
- `crates/models/dflash2`: `2026-12-20` - 52-target-layer `[1,13,25,37,49]` config parsing, fail-closed rejection of unknown/mismatched scoring keys, synthetic `data_base % 16 == 8` drafter shard load, and `TargetVocabInner::Metal` (`draftEmbeddingNorm = false`, `draftSoftcap = false`).
- `crates/vision` & `crates/video`: `2026-12-20` - `VisionProcessorConfig` Qwen backwards compatibility and Muse Glimmer token caps; `crates/video` `64 MiB` input cap, truncated `moov` / corrupt NAL / zero-duration clip `400` rejection, tiny-byte huge-duration decompression-bomb pre-check refusal, and wall-clock timeout killing the helper process.
- `crates/server`: `2026-12-20` - byte-split-safe streaming tests across every offset of `to=self<|message|>`, `<|eom|>`, and `<atem:...>`; unclosed tags at EOS; nested/invalid parameter JSON; prompt-injection escape for user/tool messages containing control headers; `reasoning_effort` rejection outside `low`/`medium`/`high`/`xhigh`; route-scoped `96 MiB` video body cap vs `1 MiB` non-video cap; `400`/`413`/`415` error codes and default SSRF private-URL refusal.
- `tools/convert` & `tools/bench`: `2026-12-20` - dynamic preset BF16 preservation (vision/norms/sensitive layers) + Q4G64 FFN check; `validate --out` `0`-finding pass and corrupted-output negative control; `livecodebench` and `mmmu-pro` SHA-256 mismatch refusal; `livecodebench` stdin `sandbox-exec` blocking network/file writes; perplexity harness negative control rejecting perturbed weights.

#### Integration tests
- Phase 3 text parity: layer-tap hidden states and full 202,048-way post-multiplier + post-softcap logit `max-abs` and KL divergence vs upstream PyTorch oracle on short, `> 2048` SWA-crossing, and multi-turn prompts, plus a negative control dropping or swapping `output_multiplier` / `final_logit_softcapping`.
- Split-KV and prefix-cache parity: SWA-2048 boundary accuracy (positions 2047, 2048, 2049, chunk-straddling), Int8 vs BF16 KV on normless K, `100.0%` greedy parity across cold prefill, hot prefix hit, SSD `ColdTier` restore, prefix hit at a radix branch point older than 2048 tokens, and continuous batch `1` vs `8`.
- Speculative decoding parity: DFlash-2 draft-logit parity vs upstream `DFlash2DraftModel`, `100.0%` greedy token parity between speculative and baseline decode, SWA ring rollback across wrap boundaries, and `max_tokens == 1` warmup capture persistence.
- Vision integration parity: projector output embeddings (and post-weightless-token-norm inputs to Layer 0) vs upstream processor and vision tower on odd aspect ratios and multi-frame clips.

#### e2e tests
- Native private download & planning on M5 Max: `genie plan` RAM breakdown vs measured Peak RSS across variants, and `genie serve` pulling private `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` via `hf-hub`/Xet with `HF_TOKEN`.
- Multi-protocol serving: end-to-end OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages` with `image_url`, `frame_sequence`, inline MP4/MOV `video_url`, `reasoning_effort`, streaming reasoning separation, and `<atem:...>` tool calls.
- Anti-collapse & perplexity quality gate on M5 Max: paired `item_id` comparison of `4bit-dynamic` vs `8bit-dynamic` across `humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `<atem:...>` schema compliance, `repetition_collapse_count`, `truncated_thinking_count`, and `genie eval-ppl`.
- Cross-engine AgentX benchmark on M5 Max: `agentx` (128K, `c = 2`, aligned sampling and concurrency) comparing `genie` (+ DFlash-2 + ANE) against `splash` on both symmetric MLX `4bit-dynamic` weights and Splash's factory-default `INT4-Q4_K` arm.

## Alternatives

- **Text-only bring-up or `frame_sequence`-only vision (rejected):** Skipping the ViT-G/14 tower would waste 3.6 GiB of checkpoint weights or require a breaking re-upload later; omitting native MP4/MOV `video_url` decoding would leave a feature gap relative to `splash` 1.9.0.
- **Placing `AneFfnExecutor` / `AneFfnHost` inside `crates/models/blocks` (rejected):** `AneFfnExecutor` depends on `metal::nn::{Buffer, Encoder}`, whereas `crates/models/blocks` is pure safe Rust with zero Metal dependencies; placing the seam in `crates/metal/src/ane_ffn.rs` preserves clean crate boundaries.
- **In-process `AVFoundation` decoding inside `crates/vision` (rejected):** `crates/vision` enforces `#![forbid(unsafe_code)]`, and in-process media decoding exposes the inference server process to malformed-bitstream crashes and memory spikes; isolating Objective-C `AVAssetReader` in `crates/video` behind an out-of-process `genie __decode-video` helper with timeouts keeps `crates/vision` pure and contains media faults.
- **Native Rust/Metal `fractional_q4` (`group_size = 256`) runtime support (rejected):** Adds a single-model bespoke quantization format across Metal decode/prefill/verify kernels and `tools/verify`, increasing long-term maintenance cost while duplicating Genie's standard MLX `Q{4,5,6,8}G64` ecosystem.
- **Converter-side `fractional_q4` decoding as an extra source format (deferred):** Lightweight (~80 lines in Python) and keeps `crates/metal` untouched, but adds an extra weight source to validate; kept as a fallback only if BF16-sourced `4bit-dynamic` with AWQ and `--preserve-sensitive` cannot match expected coding quality.
- **Integrating Docker-based `DeepSWE` / `Terminal-Bench` into `tools/bench` (rejected):** Introduces Docker daemon dependencies and container drift incompatible with Genie's self-contained benchmark harness.

## Open Questions

- Should the public Hugging Face repository names under `gpustack` follow `gpustack/Muse-Glimmer-1.5-30B-MLX-{4,5,8}bit-dynamic` (matching `gpustack/Qwen4-35B-A3B-MLX-{4,5,8}bit-dynamic` in [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie))?
- What exact coding-accuracy and perplexity gate thresholds (for example maximum paired `livecodebench` / `humaneval` drop vs `8bit-dynamic` and maximum perplexity increase on `genie eval-ppl`) should trigger `--method awq` or `--preserve-sensitive` before making `4bit-dynamic` public?
