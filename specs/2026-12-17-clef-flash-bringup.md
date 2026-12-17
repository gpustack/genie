# Spec: Cloudflare/clef-flash and SystemOne/Jev API Bring-Up

Status: Built
Type: Feature

## Summary

Onboard [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) (`Qwen3_5ForConditionalGeneration` 9B backbone with a 232.26 MiB BF16 `JointSchemaHead`) into Genie on Apple Silicon, introduce first-class model classification (`ModelKind::{Generation, Decision}`) with typed runtime separation (`ModelRuntime`), and add a tolerant, forward-compatible `POST /v1/systemone` endpoint compatible with TypeSafe Jev and Cloudflare Clef clients while preserving full dynamic sleep/wake lifecycle management. This work adds a model-agnostic bidirectional cross-attention kernel in `crates/metal`, enables `Q5G64` TensorOps/skinny pipelines and parameterized vision width (`out_hidden_size = 4096` / `5120`) in `crates/models/qwen3_5`, implements chunked post-`final_norm` hidden capture and `JointSchemaHead` execution on Apple8 and Apple10, introduces a coherent 3-track `(KV, GDN, memory)` prefix cache and zero-`lm_head`-matmul decision resident in `crates/engine`, extends `tools/convert` to pass through `processor_config.json` and verbatim BF16 `joint_head.*`, adds stdlib Snappy/Parquet evaluation suites (`typed-decisions`, `safeagents-judge`) and a `systemone` latency/concurrency suite to `tools/bench`, verifies `5bit-dynamic` and `4bit-dynamic` on Apple M5 Max (64 GiB) against `8bit-dynamic` on Apple M2 Ultra (192 GiB), and gates Hugging Face publication to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) on explicit user confirmation.

## Motivation

`Cloudflare/clef-flash` (Apache-2.0, 17.77 GiB BF16) is a 9B multimodal non-autoregressive decision model post-trained from [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B). Instead of generating free-form text tokens, it encodes a `state` (text, JSON, or images) together with a schema of typed questions (`noul`, `choice`, `score`) in one forward pass, extracts all `[T, 4096]` backbone hidden states, and scores every allowed option jointly through `JointSchemaHead` (`joint_head.safetensors`, 232.26 MiB BF16, 122 tensors: `width = 1024`, 2 `EvidenceRoutingLayer` cross-attention blocks, 4 pre-LN `TransformerDecoderLayer` blocks, and a combined lexical prior + cosine + MLP residual scorer). Output token count is always `0`.

Upstream benchmarks (`Cloudflare/clef-flash` model card Decision Index 0.2.1, Typesafe Workflow Evals, and committed `.eval_results/*.yaml` files) define clear capability boundaries:

- **Core strengths:**
  - **Low-latency routing and tool selection:** BFCL `98.8%` (Clef 27B `98.5%`, Jev `95.8%`), API-Bank `93.1%`, Home Appliance Simulator `97.7%` (Jev `52.3%`), BANKING77 `90.9%`, Customer Service exact actions `77.0%`. Official H200 latency is `38.8 ms` median and `122.4 ms` p95 (vs `209.3 ms` for Clef 27B and `524.1 ms` for Jev).
  - **Structured classification, domain NLI, and general discrimination:** ContractNLI `84.3%`, FinEntity `97.1%`, CLadder `97.7%`, MMLU `91.8%`, ARC-Easy `99.5%`, ARC-Challenge `98.3%`, WinoGrande `97.5%`, HellaSwag `98.6%`, MuSR `86.0%`.
  - **Probability calibration and binary risk ranking:** ForecastBench Brier `10.6` (best on board), [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) `accuracy = 0.71`, `kl_from_gold = 0.2093`, `brier = 0.1105`, `ece = 0.0164`, and [`harness-hub/safeagents-judge-bench`](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench) `balanced_accuracy = 0.893`, `auroc = 0.967`.
- **Known weaknesses:**
  - **Fine-grained hallucination detection:** RAGTruth hallucination F1 drops to `35.6%` (Clef 27B `79.4%`, Jev `76.5%`).
  - **Out-of-scope (OOS) rejection:** CLINC150+OOS drops to `66.8%` (Clef 27B `97.4%`, Jev `89.3%`).
  - **Hard multi-step reasoning and adversarial NLI:** GPQA Diamond `51.0%`, MMLU-Pro `65.3%`, BBH `68.9%`, GSM8K `67.3%`, ANLI `59.1%`, VAST `49.6%` trail Jev (`78.3%`, `82.7%`, `92.9%`, `79.9%`, `74.8%`, `64.6%`).
  - **Complex multi-slot / fine-grained safety attribution and unsupported primitives:** SGD/SGD-X `34.2%`, Invoice Processing exact actions `57.1%`, `safeagents-judge-bench` `false_block_rate = 0.192` and `category_macro_f1 = 0.462`. `JointSchemaHead` has `type_embedding` shape `[3, 1024]` (`noul`, `choice`, `score`), so it cannot answer Jev `box` localization queries.

Codebase inspection and architecture cross-check identified eight concrete gaps in Genie today:

1. **No model-kind separation (`Generation` vs `Decision`):** [engine.rs](../crates/server/src/engine.rs) and [api.rs](../crates/server/src/api.rs) assume every attached model is an autoregressive text generator, with no `ModelKind` tag for pre-wake endpoint validation or future `Embedding` / `Reranker` expansion.
2. **Missing `Q5G64` TensorOps/skinny pipelines in `qwen3_5`:** [model.rs](../crates/models/qwen3_5/src/model.rs) precompiles only `q5_matmul_row` and `q5_matmul_mma`, omitting `q5_matmul_tensor{,_m64}`, `q5_matmul_skinny`, and `q5_matmul_sg_tensor_sk*`. Without these pipelines, `5bit-dynamic` silently falls back to legacy FP32 MMA / 1-row GEMV on Apple M5 Max (`4–8×` slower).
3. **No chunked post-`final_norm` hidden capture or `JointSchemaHead` Metal runtime:** Existing `forward_block_state_only*` paths skip `final_norm`, `CapturePlan` captures pre-norm residuals at offset `0`, `BLOCK_ROWS_LIMIT` is `1024`, and `crates/metal` lacks a generic bidirectional cross-attention kernel (`Q_rows != KV_rows`). In addition, `joint_head.safetensors` has `data_base % 16 == 8` with 2-byte 0-D BF16 scalars producing `offset % 4 == 2` matrices, requiring aligned copying loads and load-time `F32` upcast of 1-D norms/biases/scalars.
4. **Hardcoded 27B vision output width:** [vision.rs](../crates/models/qwen3_5/src/vision.rs), [qwen3_5_resident.rs](../crates/engine/src/qwen3_5_resident.rs), and `crates/models/ane` hardcode `VISION_OUT_HIDDEN = 5120`, rejecting `Cloudflare/clef-flash` (and `Qwen3.5-9B`) checkpoints with `vision_config.out_hidden_size = 4096`.
5. **No 3-track prefix cache or zero-latency `c = 1` decision scheduling:** Generative `PrefixCache` tracks only `(KV, GDN)`, `qwen3_5_resident.rs` skips post-norm projection during GDN->KV replay, `Engine::serve` adds a `4 ms` `GROUP_WINDOW` floor to idle `c = 1` requests, and [planner.rs](../crates/genie/src/planner.rs) ignores `joint_head.safetensors` (`232.26 MiB`) while `ensure_mxu_weights` needlessly repacks `lm_head` (`~580 MiB`).
6. **HTTP body limit and error envelope gaps for `/v1/systemone`:** `crates/server` defaults `DefaultBodyLimit` to `1 MiB` (Jev specifies `32 MiB`), emits OpenAI-only `413` envelopes outside `/v1/messages`, rejects raw base64 images in `parse_image_url`, and estimates `decode_tokens = 256` on `RequestPeek`.
7. **Converter omits Clef companion files and `processor_config.json`:** [qwen3_5.py](../tools/convert/convert/models/qwen3_5.py) requires `preprocessor_config.json`, `video_preprocessor_config.json`, `chat_template.jinja`, and `generation_config.json`; `validate.py` checks only `weight_map` shards; and `upload.py` emits `mlx-vlm` / `genie generate` model cards.
8. **Benchmark harness assumes generative chat endpoints and JSONL datasets:** [runner.py](../tools/bench/bench/runner.py) unconditionally sends `POST /v1/chat/completions` during server warmup (which aborts decision models with `HTTP 400`), and [eval_suite.py](../tools/bench/bench/eval_suite.py) lacks `/resolve/` Snappy Parquet decoding and calibration metrics (`KL`, `Brier`, `ECE`, `AUROC`).

### Goals

1. **First-class model classification and sleep/wake parity:** Introduce `ModelKind::{Generation, Decision}` (extensible to future `Embedding` / `Reranker`) and typed `ModelRuntime` separation across `crates/server`, `crates/engine`, and `crates/genie`, advertising `"kind"` and `"capabilities"` on `/v1/models`, enforcing fail-fast endpoint routing **before** waking sleeping models, and preserving full dynamic attach/detach, empty-boot, idle-timeout sleep, on-demand wake, and RAII UMA leases for `Decision` models.
2. **Exact Clef-Flash runtime on Apple8 and Apple10 Metal:** Load raw `Cloudflare/clef-flash` and Genie-converted MLX dynamic checkpoints (`Q4G64` / `Q5G64` / `Q6G64` / `Q8G64` / `BF16` backbone + verbatim BF16 `joint_head.safetensors`), register `Q5G64` TensorOps/skinny pipelines, parameterize `qwen3_5` vision output width (`4096` / `5120`), add a model-agnostic bidirectional cross-attention kernel in `crates/metal`, and achieve exact parity against `joint_schema_model.py` (`PyTorch` BF16 oracle).
3. **Tolerant, forward-compatible SystemOne / Jev API:** Serve `POST /v1/systemone` with a route-scoped `32 MiB` body limit, Jev `{"detail": ...}` error envelopes, and [protocol.rs](../crates/server/src/protocol.rs) tolerant parsing (consume only needed fields, ignore unknown fields and headers, treat optional `null` as omitted, support JSON inline Jev `assets` and Clef `images`, return `400` for `box`/`videos` and `415` for `multipart/form-data`).
4. **Performance and usability maximization:** Eliminate full-vocabulary `lm_head` matmuls and MXU `lm_head` repacking, cache projected BF16 `memory [prefix_len, 1024]` coherently alongside `(KV, GDN)` prefix states (clamped strictly at `<= floor_to_page(schema_offset)`), skip `GROUP_WINDOW = 4 ms` on idle `c = 1` decision requests while LPM-ordering queued bursts, account for `joint_head.safetensors` in `genie plan`, and optimize verified Apple10 (M5 Max) and Apple8 (M2 Ultra) bottlenecks via `GENIE_TRACE_ATTRIBUTION`.
5. **Quantization, anti-collapse verification, and `tools/bench` integration:**
   - Extend `tools/convert` to convert `Cloudflare/clef-flash` on the remote Apple M2 Ultra build host into validated `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` checkpoints (preserving `joint_head.safetensors` verbatim in BF16).
   - Add `typed-decisions`, `safeagents-judge` (pure-stdlib Snappy Parquet over `/resolve/<commit>/...` with SHA-256 verification), and `systemone` latency/concurrency suites to `tools/bench` with decision-aware `/v1/systemone` warmup.
   - Verify `5bit-dynamic` (primary) and `4bit-dynamic` on Apple M5 Max (64 GiB) against `8bit-dynamic` on Apple M2 Ultra (192 GiB) for zero calibration collapse and optimal latency/QPS.
6. **User-gated Hugging Face publication:** Upload `gpustack/Clef-Flash-MLX-{4,5,8}bit-dynamic` and add them to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) via `HF_TOKEN` only after all tests pass and the user gives explicit approval.

### Non-Goals

- Training, fine-tuning, or modifying `Cloudflare/clef-flash` weights beyond `tools/convert` backbone quantization and MLX sanitization.
- Implementing Jev `box` object localization (`JointSchemaHead` supports `noul`, `choice`, and `score` only).
- Supporting `multipart/form-data` uploads or video frame decoding (`videos` / `media_kwargs`) on `POST /v1/systemone` in v1 (deferred to a follow-up increment).
- Emulating `POST /v1/systemone` via prompt engineering on standard generative LLMs.
- Serving generative `/v1/chat/completions`, `/v1/responses`, or `/v1/messages` completions on a `Decision` checkpoint.
- Implementing `Embedding` or `Reranker` runtimes in this spec (only keeping `ModelKind` / `ModelRuntime` cleanly extensible for them).
- Ingesting all 41 heterogeneous sub-benchmarks of Decision Index 0.2.1 into `tools/bench`.
- Uploading any checkpoint to Hugging Face or editing `gpustack/genie` before the user reviews test results and explicitly confirms.
- Committing benchmark datasets, weights, credentials, hostnames, IP addresses, or local test reports into Git.

## Proposal

Execute the bring-up as a 9-task dependency-aware DAG with five parallel Wave 1 tracks (`T1` Metal cross-attention, `T2` `qwen3_5` prefactors, `T3` `tools/convert`, `T4` `tools/bench`, and `T6` `crates/server` `ModelKind`/`ModelRuntime` + `/v1/systemone`), converging through `T5` (`JointSchemaHead` + live PyTorch BF16 oracle parity gate) and `T7` (Clef decision resident + 3-track prefix cache + sleep/wake & CLI wiring), into `T8` (M2 Ultra quantization, dual-chip anti-collapse evaluation, and attribution-guided optimization) and `T9` (docs alignment, full CI/verify gates, and user-gated Hub publication).

### User Stories

#### Story 1
As an Apple Silicon Genie user, I want to run raw `Cloudflare/clef-flash` or Genie-converted MLX dynamic checkpoints with automatic `ModelKind::Decision` and `JointSchemaHead` detection, so that I get single-pass calibrated `noul`, `choice`, and `score` probabilities at low latency without token generation.

#### Story 2
As a developer using TypeSafe Jev or Cloudflare Clef SDKs, I want `genie serve` to tag each model with its `kind` and `capabilities`, preserve dynamic sleep/wake across attached models, and expose a tolerant `POST /v1/systemone` endpoint (supporting text, JSON, and inline image `assets` / `images`), so that existing clients work unchanged and mismatched endpoints fail fast without waking sleeping models.

#### Story 3
As a model maintainer, I want to convert `Cloudflare/clef-flash` on an Apple M2 Ultra build host into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints (preserving `joint_head.safetensors` in BF16), test them on M5 Max and M2 Ultra, and upload them to `gpustack/genie` only after I review and confirm the results.

#### Story 4
As an evaluation and performance engineer, I want `tools/bench` to include `typed-decisions`, `safeagents-judge`, and `systemone` latency/concurrency/prefix-cache suites, so that I can verify zero probability-calibration collapse and track speed regressions continuously.

#### Story 5
As a local deployment operator, I want `Q5G64` TensorOps prefill, projected `memory` prefix caching, zero `lm_head` matmul overhead, zero idle `GROUP_WINDOW` delay, concurrent execution, and attribution-guided Metal optimization on M5 Max and M2 Ultra, so that `Clef-Flash` achieves maximum throughput and minimum latency on Apple Silicon.

### Core Features & Acceptance Criteria

1. **First-Class `ModelKind`, Typed `ModelRuntime`, and Sleep/Wake Parity**
   - Define `ModelKind::{Generation, Decision}` (wire values `"generation"`, `"decision"`, extensible for future `Embedding` / `Reranker`) and derived `capabilities()` (`["chat", "responses", "messages"]` vs `["systemone"]`) on `ModelEntry` in [engine.rs](../crates/server/src/engine.rs).
   - Expose `"kind"` and `"capabilities"` on `GET /v1/models` and `GET /v1/models/{model_id}` (additive, non-breaking for OpenAI/Anthropic clients) and display `kind` in `genie ps` and `genie plan`.
   - Separate `ResolvedModel` runtime handles via `ModelRuntime::{Generation(Arc<dyn Engine>), Decision(Arc<dyn DecisionEngine>)}` while keeping `ModelRouter` unified across `SingleModelRouter` and `SharedModelManager`.
   - Persist `ModelKind` in the model registry so sleeping models retain their kind metadata across restarts and idle-timeout sleep. Enforce endpoint-vs-kind matching **before** calling `acquire_model`: mismatched requests return `400` immediately without waking a sleeping model.
   - Preserve full dynamic lifecycle for `Decision` models: empty-boot `genie serve`, `genie attach`, `genie detach`, idle-timeout sleep, on-demand wake on valid `POST /v1/systemone`, RAII UMA leases, and `RequestTokenEstimate { decode_tokens: 0, ... }` with discounted base64 image bytes.

2. **Prefactors, Cross-Attention Primitive, `qwen3_5` Vision Parameterization, and `JointSchemaHead` Runtime**
   - Register `Q5G64` Metal 4 TensorOps (`q5_matmul_tensor`, `q5_matmul_tensor_m64`, `q5_matmul_sg_tensor_sk*`) and `q5_matmul_skinny` in `Model::open_identifying` ([model.rs](../crates/models/qwen3_5/src/model.rs)) via `metal::nn::required_linear_kernels(...)`, and skip `repack_single(&mut self.lm_head)` when opened in decision mode.
   - Add a model-agnostic bidirectional cross-attention primitive (`Q [N_q, H, D]` × `K/V [T, H, D]`, `Q_rows != KV_rows`) in `crates/metal` supporting both Apple8 (Metal 3) and Apple10, add buffer-length bounds checks to `encode_bf16_matmul_tensor_epilogue`, register in [metallib.rs](../crates/metal/src/metallib.rs) and [attribution.rs](../crates/metal/src/attribution.rs), and verify in `tools/verify` (+ negative control).
   - Parameterize [vision.rs](../crates/models/qwen3_5/src/vision.rs) and [qwen3_5_resident.rs](../crates/engine/src/qwen3_5_resident.rs) to read `vision_config.out_hidden_size` (`4096` and `5120`), validate `vision.out_hidden_size == text.hidden_size` in `Config::visual()`, fix `encode_vision_merger` to read `plan.output_width`, and keep `crates/models/ane` and 27B `vision_step` green.
   - Add idempotent `forward_block_post_norm` and `forward_visual_block_post_norm` in [model.rs](../crates/models/qwen3_5/src/model.rs) writing `[chunk_rows, hidden_size]` post-`final_norm` states into `(dst, dst_row_offset)` with `alloc_full_logits = false`, zero `lm_head` matmul, and ANE-retry safety.
   - Load `joint_head.safetensors` via aligned copying allocations (`device.buffer_from_bytes` for 2-D BF16 weights + load-time `F32` upcast of 1-D LayerNorm affines, biases, and 0-D scalars) handling `data_base % 16 == 8` and `offset % 4 == 2` matrices cleanly.
   - Match `joint_schema_model.py:encode_record` exactly: piecewise BPE tokenization, recursive `BTreeMap` compact JSON `render()` (`separators=(",",":")`, `ensure_ascii=False`), single-pass longest-key-first `assets` substitution (deterministic sorted prepending for unreferenced assets), atomic visual-span `max_length` truncation (returning `400` if fixed schema + visuals exceed context), `noul` (`true`/`false`, returning `p("true")`), lexicographically sorted `choice`, and `score` (`2..=10` levels preserving structured `legend`).
   - Compute lexical option prior via existing `embed_gather_{q4,q5,q6,q8,bf16}` kernels and dispatch `JointSchemaHead` on both Apple8 and Apple10 (`LayerNorm(eps=1e-5)`, 2× `EvidenceRoutingLayer`, 4× pre-LN `TransformerDecoderLayer` with exact `GELU(erf)`, cosine + MLP residual scorer).
   - **Oracle Parity Gate:** Against `joint_schema_model.py` (`PyTorch` BF16) over deterministic text, `T > 1024` multi-chunk JSON, mixed primitives (`noul`/`choice`/`score`), and `4096`-width images: `100.0%` argmax agreement, max absolute probability error `<= 1e-3`, and max absolute logit error `<= 1e-2`.

3. **Tolerant SystemOne / Jev HTTP API (`POST /v1/systemone`)**
   - Mount `POST /v1/systemone` in [api.rs](../crates/server/src/api.rs) with a route-scoped `32 MiB` `DefaultBodyLimit` and Jev-compatible `{"detail": ...}` error payloads on `400`/`404`/`405`/`413`/`415`/`500`/`503` (keeping OpenAI and Anthropic error envelopes unchanged on existing routes).
   - Enforce [protocol.rs](../crates/server/src/protocol.rs) tolerant parsing: consume only `model`, `state`, `questions`, optional `assets`, and optional `images`; ignore unknown fields and headers (including `TypeSafe-Danger-Zone-*`); treat explicit `null` on optional fields as omitted; reject malformed JSON, non-finite numbers, missing required fields, `box` / unknown types, empty `choice` criteria (`> 255` keys), invalid `score` criteria (`< 2` or `> 10` items), and `videos` with `400`; reject `Content-Type: multipart/form-data` with `415`.
   - Support both Jev `assets` (`data_base64`) and Clef `images` (raw base64, `data:image/{png,jpeg,jpg,webp};base64,...`, or `http(s)://` URL) via `parse_systemone_image` with header-only preflight in `crates/vision`.
   - Return exact SystemOne / Jev JSON (`model`, `answers`, `usage: {"input_tokens": N, "output_tokens": 0}`) with `noul`, `choice`, and `score` answer schemas.

4. **Coherent 3-Track Prefix Cache, Concurrency, and Performance Maximization**
   - Project prefix chunks strictly below `schema_offset` directly into BF16 `memory [chunk_rows, 1024]` (`2 KiB/token`, `8×` smaller than FP32 `[T, 4096]`), retaining `[T - schema_offset, 4096]` post-norm states only for the schema tail.
   - Canonicalize `memory` precision to BF16 on **both** cold and cached paths so cold vs cached replay achieves `max_abs_logit_diff <= 1e-4`.
   - Cap prefix store/match depth strictly at `<= floor_to_page(schema_offset)` (plus `floor_to_page(len(prefix_ids))` for the shared system prompt), clamp effective restore depth to where all three tracks (`KV`, `GDN`, and `memory`) are available (handling RAM eviction, SSD `ColdTier`, and GDN->KV `[applied..depth]` replay cleanly), and compute visual prefix salt strictly from visual spans with `span_end <= schema_offset`.
   - Multiplex `WorkItem::Decide` on `Engine` without `GROUP_WINDOW = 4 ms` sleep when an idle worker receives a `c = 1` request, using LPM cohort ordering over `prefix_ids + state_ids` when concurrent bursts queue up, and accounting for `joint_head.safetensors` (`232.26 MiB`) with zero decode/speculator reserves in [planner.rs](../crates/genie/src/planner.rs) (both local and remote). Refuse `genie generate` on `Decision` models with a clear hint pointing to `genie serve` + `POST /v1/systemone`.
   - Capture `GENIE_TRACE_ATTRIBUTION=kernel:<path>` across single-request (`1`/`16`/`64` questions), shared-`state` cached, and concurrent (`c = 4`/`8`) workloads on Apple M5 Max (Apple10) and Apple M2 Ultra (Apple8); optimize verified hotspots without overfitting magic constants; report clean wall latency/QPS with `GENIE_TRACE_ATTRIBUTION` unset.

5. **Converter Extensions (`tools/convert`) and M2 Ultra Quantization**
   - Accept `processor_config.json` or `preprocessor_config.json` in [qwen3_5.py](../tools/convert/convert/models/qwen3_5.py); treat `chat_template.jinja` and `generation_config.json` as optional when `joint_head_config.json` is present (and skip `Template::open_directory` in the Clef resident).
   - Copy `joint_head_config.json`, `joint_head.safetensors` (verbatim BF16, kept outside `index.json["weight_map"]`), and optional `joint_schema_model.py`; add `_check_joint_head(out)` in [validate.py](../tools/convert/convert/validate.py) verifying config and all 122 BF16 tensors.
   - Specialize [upload.py](../tools/convert/convert/upload.py) model cards for Clef checkpoints (`base_model: Cloudflare/clef-flash`, `base_model_relation: quantized`, Apache-2.0, `total_size` including `joint_head.safetensors`, `/v1/systemone` usage, no `mlx-vlm` tag or `genie generate` snippet).
   - Convert `Cloudflare/clef-flash` on the remote Apple M2 Ultra build host into validated `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` checkpoints (`0` findings from `tools/convert validate`).

6. **Decision-Model Suites in `tools/bench` & Anti-Collapse Verification Gate**
   - Add `is_decision_model: bool = False` and register `clef-flash` in [config.py](../tools/bench/bench/config.py); update [runner.py](../tools/bench/bench/runner.py) to warm up decision models with minimal `POST /v1/systemone`, suppress speculative arms, and reject generative suites cleanly.
   - Implement a pure-stdlib Snappy + Thrift Compact + `PLAIN`/`RLE_DICTIONARY` Parquet reader (with optional `pyarrow` fast path) fetching `/resolve/<commit>/...` SHA-256-pinned URLs (supporting offline `--eval-dataset-dir` `.parquet` files):
     - `typed-decisions`: [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) `all/test-00000-of-00001.parquet` (`56e5fa72b1313a16c0b93eeda8ee101ea765583c`, SHA-256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`, 400 cases / 2,000 decisions; reports `accuracy`, `kl_from_gold`, `brier`, `ece`, per-workflow + paired deltas).
     - `safeagents-judge`: [`harness-hub/safeagents-judge-bench`](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench) `data/test-00000-of-00001.parquet` (`c71a3e14081d683b72fd332a32e9fa253fe96a48`, SHA-256 `bb09723e15ef951d5194306efc56440be5ec88af43cf3095ad95db221624b557`, 661 calls; reports `balanced_accuracy`, `auroc`, `false_block_rate`, `category_macro_f1`, paired deltas).
   - Add `systemone` performance suite measuring cold latency (`p50`, `p95` ms), question fan-out (`1`/`16`/`64`), shared-`state` prefix reuse, concurrent QPS (`c = 1`/`4`/`8`), and Peak RSS.
   - **Anti-Collapse Gate:** Evaluate `8bit-dynamic` on Apple M2 Ultra and `5bit-dynamic` (primary) + `4bit-dynamic` on Apple M5 Max. `8bit-dynamic` must track BF16 reference (`typed-decisions` `acc ~0.71`, `kl ~0.21`, `brier ~0.11`, `ece ~0.016`; `safeagents-judge` `auroc ~0.967`, `balanced_accuracy ~0.893`). Accept `5bit-dynamic` and `4bit-dynamic` only when paired deltas vs `8bit-dynamic` meet: `typed-decisions` Accuracy drop `<= 1.5 pp`, KL `<= +0.03`, Brier `<= +0.015`, ECE `<= +0.015`; `safeagents-judge` AUROC drop `<= 0.015`, Balanced Accuracy drop `<= 2.0 pp`; zero NaN/Inf; probabilities sum to `1.0 ± 1e-3`. Run `--preserve-sensitive <gates|sensitive|trunk>` A/B sweeps if any candidate drifts.

7. **Documentation Alignment & User-Gated Publication**
   - Align [docs/serve.md](../docs/serve.md), [docs/convert.md](../docs/convert.md), [docs/bench.md](../docs/bench.md), [tools/convert/README.md](../tools/convert/README.md), and [tools/bench/README.md](../tools/bench/README.md), and back-propagate verified Metal kernel findings into `.agents/skills/genie-metal-kernels-overview/`.
   - Present complete M5 Max and M2 Ultra calibration and latency/QPS tables to the user and upload `gpustack/Clef-Flash-MLX-{4,5,8}bit-dynamic` into [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) via `HF_TOKEN` only after explicit user confirmation.

### Notes / Constraints / Caveats

- `Cloudflare/clef-flash` backbone geometry matches `Qwen/Qwen3.5-9B`: 32 layers (`24` GDN + `8` full attention at interval 4), `hidden_size = 4096`, `intermediate_size = 12288`, `num_attention_heads = 16`, `num_key_value_heads = 4`, `head_dim = 256`, `vocab_size = 248320`, `tie_word_embeddings = false`, `vision_config.depth = 27`, `vision_config.hidden_size = 1152`, `vision_config.out_hidden_size = 4096`.
- Backbone RMSNorm weights are zero-centered (`mean ~0.03`) in raw HF BF16, while `linear_attn.norm.weight` (`mean ~0.88`) and all `JointSchemaHead` `nn.LayerNorm` weights (`mean ~1.0`, with bias) are one-centered. `blocks::NormWeightCentering` applies to the backbone only.
- `JointSchemaHead` uses exact `GELU(erf)` and `LayerNorm(eps = 1e-5)`. `bf16_matmul_tensor_*` is Apple10-only; Apple8 (M2 Ultra) must route `JointSchemaHead` through `encode_bf16_tile_matmul` + `encode_vision_bias` + `VISION_GELU_EXACT_KERNEL` + `encode_vision_layer_norm`.
- Both pinned HF Parquet datasets (`typed-decisions` and `safeagents-judge`) are verified `SNAPPY`-compressed (`parquet-cpp-arrow`, no `ZSTD`), so a self-contained stdlib Snappy + Thrift Compact + `PLAIN`/`RLE_DICTIONARY` decoder satisfies the zero-dependency rule.
- Keep `crates/metal` model-agnostic (never `clef_*` or `_m1`–`_m15` row suffixes) and enforce `#![forbid(unsafe_code)]` outside vetted Metal/FFI boundaries.
- Keep local reports, credentials, hostnames, IP addresses, and timestamps out of committed files.

### Boundaries

- **Always:**
  - Verify `100.0%` argmax and `<= 1e-3` probability parity against `joint_schema_model.py` BF16 before optimizing kernels or caching.
  - Verify `<= 1e-4` logit parity between cold evaluation and 3-track projected-`memory` prefix-cache replay.
  - Preserve full dynamic sleep/wake, empty-boot, `genie attach`/`detach`, and pre-wake kind validation for `Decision` models.
  - Register every new Metal kernel in [attribution.rs](../crates/metal/src/attribution.rs), [metallib.rs](../crates/metal/src/metallib.rs), and `tools/verify` (+ negative control).
  - Run `make build metallib` (when shaders change), `make lint`, `make test`, `make test convert`, `make test harness`, and `make verify && make verify negative-control`.
  - Name `tools/bench` suites after datasets or protocols (`typed-decisions`, `safeagents-judge`, `systemone`), never after one model brand.
  - Instruct coordinated workers to prefer Serena MCP symbol tools during codebase navigation and cross-file edits.
- **Ask first:**
  - Before uploading any converted checkpoint (`gpustack/Clef-Flash-MLX-{4,5,8}bit-dynamic`) to Hugging Face or modifying the `gpustack/genie` collection.
  - Before modifying any existing tuned `crates/metal` kernel dispatch threshold shared with shipped models.
  - Before adding any new third-party Rust crate or mandatory Python dependency.
- **Never:**
  - Upload checkpoints to Hugging Face before M5 Max (`5bit-dynamic`, `4bit-dynamic`) and M2 Ultra (`8bit-dynamic`) verification completes and the user confirms.
  - Print, log, or commit `HF_TOKEN`, hostnames, usernames, or IP addresses.
  - Use closed-world JSON key allowlists or `#[serde(deny_unknown_fields)]` on `POST /v1/systemone`.
  - Overfit performance cutoffs with magic constants or regress shipped `qwen3_5`, `inkling2`, `hy4_flash`, `minicpm5`, or `qwen4` models.

### Risks and Mitigations

- **Missing `Q5G64` TensorOps/skinny pipelines in `qwen3_5::model::KERNELS` causing silent `4–8×` M5 Max slowdown on `5bit-dynamic`** -> Register `q5_matmul_tensor{,_m64}`, `q5_matmul_skinny`, and `q5_matmul_sg_tensor_sk*` in `Model::open_identifying` (T2) and assert residency in unit tests.
- **Chunked prefill (`T > 1024`), visual blocks, and ANE retry clobbering post-`final_norm` capture or allocating `1 GiB` `lm_head` logits** -> Add idempotent `forward_block_post_norm` / `forward_visual_block_post_norm` with `alloc_full_logits = false` (T2) and project prefix chunks `< schema_offset` directly into `memory [chunk, 1024]` (T7).
- **3-track `(KV, GDN, memory)` prefix-cache desync, BF16 truncation mismatch, or suffix-image salt poisoning** -> Cap store/match at `<= floor_to_page(schema_offset)`, clamp restore depth to all-3-tracks-available, run post-norm + `memory` projection during GDN->KV replay, canonicalize BF16 `memory` on both cold and warm paths, and hash only `span_end <= schema_offset` visual spans (T7).
- **Unaligned `joint_head.safetensors` (`data_base % 16 == 8`, `offset % 4 == 2`) or unchecked `F32` bias bindings crashing Metal** -> Load `joint_head.safetensors` via aligned buffer copies with load-time `F32` upcast of 1-D norms/biases/scalars (T5), add buffer bounds checks to `encode_bf16_matmul_tensor_epilogue` (T1), and gate on an odd-offset torture test.
- **Apple10-only `bf16_matmul_tensor_*` breaking Apple8 (M2 Ultra) `JointSchemaHead`** -> Implement hardware-tiered dispatch in `JointSchemaHead` (Metal 4 TensorOps on Apple10; `encode_bf16_tile_matmul` + `encode_vision_bias` + `VISION_GELU_EXACT_KERNEL` on Apple8) and verify on both hosts (T5, T8).
- **Hardcoded `VISION_OUT_HIDDEN = 5120` breaking `4096`-width Qwen3.5-9B / Clef-Flash images or regressing 27B / ANE** -> Validate `vision.out_hidden_size == text.hidden_size`, fix `encode_vision_merger` to use `plan.output_width`, keep 5120-default helpers for `crates/models/ane` and 27B `vision_step` (T2, T7).
- **`1 MiB` HTTP body cap, OpenAI-only `413` middleware, or `GROUP_WINDOW = 4 ms` hurting `/v1/systemone` usability and latency** -> Mount route-scoped `32 MiB` limit and Jev `{"detail": ...}` `413`/`405`/`415` envelopes (T6), and bypass `GROUP_WINDOW` on idle `c = 1` decision requests (T7).
- **BPE merge drift, `assets` substring collision (`img1` vs `img10`), or mid-visual-span `max_length` truncation causing `500` errors** -> Match piecewise BPE tokenization, recursive `BTreeMap` `render()`, single-pass longest-key-first `assets` substitution, and atomic visual-span truncation (`400` on overflow) (T5, T6).
- **`tools/bench` `/v1/chat/completions` warmup aborting decision models or `/raw/` returning LFS pointers** -> Add `is_decision_model` + `/v1/systemone` warmup in `runner.py` and fetch `/resolve/<commit>/...` with stdlib Snappy Parquet decoding verified against golden rows (T4).
- **Quantization calibration collapse (`KL`/`Brier`/`ECE`/`AUROC` drift)** -> Keep `joint_head.safetensors` verbatim BF16, gate on paired calibration deltas against `8bit-dynamic`, and run `--preserve-sensitive` A/B sweeps if any dynamic preset drifts (T8).

## Design Details

### Commands

**Execution Environments (confirmed):**
- **Local host — Apple M5 Max (64 GiB UMA, Apple10 / Metal 4):** Rust workspace builds, `make build metallib`, `make lint`, `make test`, `make verify`, PyTorch BF16 oracle parity, and `tools/bench` verification of `5bit-dynamic` (primary) and `4bit-dynamic`.
- **Remote build/eval host — Apple M2 Ultra (192 GiB UMA, Apple8 / Metal 3, accessed via SSH):** `tools/convert` (`q4-dynamic`, `q5-dynamic`, `q8-dynamic` from `Cloudflare/clef-flash`), `tools/bench` verification of `8bit-dynamic` reference baseline, Apple8 attribution profiling, and user-gated `tools/convert upload` (`HF_TOKEN`).

```sh
# Local (Apple M5 Max): rebuild embedded Metal libraries when shaders change
make build metallib

# Local (Apple M5 Max): formatting, clippy, metallib verification, and spec validation
make lint

# Local (Apple M5 Max): workspace Rust tests, converter unit tests, and bench harness unit tests
make test
make test convert
make test harness

# Local (Apple M5 Max): GPU Metal kernel correctness and negative-control gates
make verify
make verify negative-control

# Remote (Apple M2 Ultra via SSH): convert and validate 4/5/8-bit dynamic checkpoints
python3 tools/convert/cli.py convert \
    --source Cloudflare/clef-flash \
    --out <out-dir> \
    --preset <q4-dynamic|q5-dynamic|q8-dynamic> \
    --source-repo Cloudflare/clef-flash
python3 tools/convert/cli.py validate --out <out-dir>

# Local (M5 Max: 5bit-dynamic & 4bit-dynamic) and Remote (M2 Ultra: 8bit-dynamic): eval & perf
python3 tools/bench/run.py \
    --models clef-flash \
    --engines genie \
    --model-dir genie=<checkpoint-dir> \
    --suites typed-decisions,safeagents-judge,systemone

# Remote (Apple M2 Ultra via SSH): gated upload (ONLY after tests pass and explicit user approval)
python3 tools/convert/cli.py upload \
    --out <out-dir> \
    --upload-repo gpustack/Clef-Flash-MLX-<4|5|8>bit-dynamic \
    --upload-collection gpustack/genie
```

### Project Structure

```text
crates/
├── metal/
│   ├── kernels/nn_cross_attn.metal        # Model-agnostic bidirectional cross-attention (Apple8 & Apple10)
│   └── src/{nn/cross_attn.rs,nn.rs,metallib.rs,attribution.rs}
├── models/
│   ├── qwen3_5/src/
│   │   ├── config.rs                      # Vision out_hidden_size == text.hidden_size validation
│   │   ├── vision.rs                      # Parameterized out_hidden_size (4096/5120) merger & schema helpers
│   │   └── model.rs                       # Q5G64 TensorOps/skinny kernels, post-norm chunk capture, skip lm_head repack
│   ├── joint_schema/                      # Standalone backbone-agnostic decision-head crate (mirrors dflash2)
│   │   ├── Cargo.toml                     # Depends on metal + serde/serde_json only (zero backbone coupling)
│   │   └── src/{lib.rs,config.rs,weights.rs,encode.rs,head.rs}
│   └── ane/src/{tower.rs,vision.rs}       # Preserved 5120-compatible ANE tower checks
├── engine/src/
│   ├── clef_resident.rs                   # Decision resident, chunked memory projection, 3-track prefix cache, LPM burst
│   ├── qwen3_5_resident.rs                # Dynamic visual_facts.out_hidden_size wiring
│   └── engine.rs                          # WorkItem::Decide multiplex, zero GROUP_WINDOW on idle c=1
├── server/src/
│   ├── engine.rs                          # ModelKind, ModelRuntime, DecisionEngine, SystemOne types
│   ├── systemone.rs                       # Tolerant POST /v1/systemone parser, assets/images preflight, Jev responses/errors
│   ├── api.rs                             # /v1/systemone route (32 MiB cap, 413/405/415 Jev envelopes), pre-wake kind guard
│   └── protocol.rs                        # Additive "kind" & "capabilities" fields on /v1/models
└── genie/src/
    ├── adapter.rs                         # Generation & Decision runtime adapters
    ├── registry.rs                        # Persisted ModelKind, sleep/wake & on-demand wake for Decision models
    ├── planner.rs                         # Local & remote joint_head.safetensors budgeting, zero decode/speculator reserves
    └── main.rs                            # Clef auto-detection, genie ps/plan kind display, genie generate guard
tools/
├── verify/src/                            # Bidirectional cross-attention GPU correctness & negative-control suite
├── convert/convert/{models/qwen3_5.py,drive.py,validate.py,upload.py}
└── bench/bench/{config.py,parquet_stdlib.py,systemone_eval.py,runner.py,report.py}
docs/                                      # Updated serve.md, convert.md, and bench.md
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust naming conventions (`UpperCamelCase` acronyms like `Bf16`/`Kv`/`Gdn`, `Result`-based error handling, `#![forbid(unsafe_code)]`, model-agnostic `crates/metal` kernel naming without `_m1`–`_m15` row suffixes) and the tolerant HTTP parsing style established in [protocol.rs](../crates/server/src/protocol.rs):

```rust
// Extract only consumed fields; ignore unknown fields and treat optional `null` as omitted.
let document: Value =
    serde_json::from_slice(body).map_err(|error| ApiError::invalid_json(error.to_string()))?;
let object = document.as_object().ok_or_else(|| {
    ApiError::invalid_value("body", "the request body must be a JSON object".into())
})?;
let model = string_field(object.get("model"), "model")?;
```

### Implementation Plan

- [x] **T1 · Model-agnostic bidirectional cross-attention kernel & `tools/verify` gate**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_cross_attn.metal`, `crates/metal/kernels/nn_cross_attn.family`, `crates/metal/src/nn/cross_attn.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `crates/metal/metallib/**`, `tools/verify/src/**`, `tools/verify/tests/test_tool_entries.rs`
      Gate: review
      Acceptance: Add a model-agnostic bidirectional cross-attention kernel (`Q [N_q, H, D]` × `K/V [T, H, D]`, `Q_rows != KV_rows`, no causal mask) working on both Apple8 (Metal 3) and Apple10; add buffer-length bounds checks to `encode_bf16_matmul_tensor_epilogue`; register the kernel in `metallib.rs` and `attribution.rs`; rebuild embedded metallibs with zero warnings; add deterministic FP64/FP32 correctness and negative-control suites in `tools/verify`.
      Verify: `make build metallib && make verify && make verify negative-control`

- [x] **T2 · Prefactor `qwen3_5`: `Q5G64` TensorOps/skinny kernels, parameterized vision width (`4096`/`5120`), and chunked post-norm capture**
      Blocked by: None
      Owns: `crates/models/qwen3_5/src/config.rs`, `crates/models/qwen3_5/src/vision.rs`, `crates/models/qwen3_5/src/model.rs`, `crates/models/qwen3_5/tests/vision_step.rs`, `crates/models/ane/src/tower.rs`, `crates/models/ane/src/vision.rs`
      Gate: review
      Acceptance: Register `q5_matmul_tensor{,_m64}`, `q5_matmul_skinny`, and `q5_matmul_sg_tensor_sk*` via `metal::nn::required_linear_kernels(...)` in `Model::open_identifying` and verify residency in tests; skip `repack_single(&mut self.lm_head)` when opened in decision mode; add idempotent `forward_block_post_norm` and `forward_visual_block_post_norm` writing `[chunk_rows, hidden_size]` into `(dst, dst_row_offset)` with `alloc_full_logits = false` and ANE-retry safety; validate `vision.out_hidden_size == text.hidden_size` in `Config::visual()`, fix `encode_vision_merger` to read `plan.output_width`, and parameterize `merger_tensor_keys_for` / `validate_visual_schema_for` / `plan_vision_tower_for` across `4096` and `5120` while keeping `crates/models/ane` and 27B `vision_step` green.
      Verify: `cargo test -p qwen3_5 -p ane`

- [x] **T3 · `tools/convert`: `processor_config.json`, verbatim `joint_head.*` pass-through, validation, and Clef model card**
      Blocked by: None
      Owns: `tools/convert/**`
      Acceptance: Accept `processor_config.json` or `preprocessor_config.json` in `qwen3_5.py`; treat `chat_template.jinja` and `generation_config.json` as optional when `joint_head_config.json` is present; copy `joint_head_config.json`, `joint_head.safetensors` (verbatim BF16, outside `index.json["weight_map"]`), and optional `joint_schema_model.py`; add `_check_joint_head` in `validate.py` verifying config and all 122 BF16 tensors with positive and negative tests; specialize `upload.py` model card for Clef checkpoints (`total_size` including `joint_head.safetensors`, `/v1/systemone` usage, no `mlx-vlm` tag or `genie generate`).
      Verify: `make test convert`

- [x] **T4 · `tools/bench`: stdlib Snappy/Parquet reader, decision warmup, `typed-decisions`, `safeagents-judge`, and `systemone` suites**
      Blocked by: None
      Owns: `tools/bench/**`
      Acceptance: Add `is_decision_model` and register `clef-flash` in `config.py`; update `runner.py` to warm up decision models with `POST /v1/systemone`, suppress speculative arms, and reject generative suites cleanly; implement a pure-stdlib Snappy + Thrift Compact + `PLAIN`/`RLE_DICTIONARY` Parquet reader (with optional `pyarrow` fast path) fetching `/resolve/<commit>/...` SHA-256-pinned URLs; implement `typed-decisions`, `safeagents-judge`, and `systemone` latency/fan-out/prefix-cache/concurrency suites with paired calibration deltas and mock-server unit tests.
      Verify: `make test harness`

- [x] **T6 · `crates/server`: `ModelKind` + `ModelRuntime` separation and tolerant `POST /v1/systemone` HTTP API**
      Blocked by: None
      Owns: `crates/server/src/**`, `crates/server/tests/**`
      Gate: review
      Acceptance: Add `ModelKind::{Generation, Decision}` and `ModelRuntime::{Generation(Arc<dyn Engine>), Decision(Arc<dyn DecisionEngine>)}` while keeping `ModelRouter` unified; expose additive `"kind"` and `"capabilities"` on `/v1/models` and `/v1/models/{id}`; enforce pre-wake kind validation returning `400` without waking sleeping models on endpoint/kind mismatch; mount `POST /v1/systemone` with a route-scoped `32 MiB` body limit, Jev `{"detail": ...}` envelopes on `400`/`404`/`405`/`413`/`415`/`500`/`503`, tolerant JSON parsing (unknown fields/headers ignored, optional `null` omitted, `box`/`videos` -> `400`, `multipart/form-data` -> `415`), `parse_systemone_image` (raw base64 / data URI / URL + header-only `crates/vision` preflight), and `RequestPeek` (`decode_tokens: 0`, base64 discounted).
      Verify: `cargo test -p server`

- [x] **T5 · Standalone `crates/models/joint_schema` crate (`JointSchemaHead` Metal runtime, `encode_record`, aligned loader) & live PyTorch BF16 Oracle Parity Gate**
      Blocked by: T1, T2
      Owns: `Cargo.toml`, `crates/models/joint_schema/**`
      Gate: review
      Acceptance: Create backbone-agnostic workspace crate `crates/models/joint_schema` (mirroring `crates/models/dflash2`; library depends only on `metal`, `serde`, `serde_json` with zero runtime coupling to `qwen3_5`); load `joint_head.safetensors` via aligned buffer copies with load-time `F32` upcast of 1-D norms/biases and 0-D scalars (passing odd `offset % 4 == 2` torture test); implement exact `encode_record` (piecewise BPE via tokenizer callback, recursive `BTreeMap` compact JSON `render()`, single-pass longest-key-first `assets` substitution, atomic visual-span `max_length` truncation, `noul`/`choice`/`score` rules); accept backbone-gathered lexical option embeddings (`embed_gather_{q4,q5,q6,q8,bf16}` without `lm_head` matmul) and projected BF16 `memory`; dispatch `JointSchemaHead` across both Apple8 and Apple10; pass live BF16 oracle parity against `joint_schema_model.py` (`100.0%` argmax, `<= 1e-3` prob error, `<= 1e-2` logit error on `T > 1024`, mixed primitives, and `4096`-width images).
      Verify: `cargo test -p joint_schema`

- [x] **T7 · Clef Decision Resident, 3-track `(KV, GDN, memory)` prefix cache, sleep/wake lifecycle, and `genie` CLI/Registry/Planner wiring**
      Blocked by: T5, T6
      Owns: `crates/engine/Cargo.toml`, `crates/engine/src/**`, `crates/engine/tests/**`, `crates/genie/Cargo.toml`, `crates/genie/src/**`, `crates/genie/tests/**`
      Gate: review
      Acceptance: Wire `visual_facts.out_hidden_size` in `qwen3_5_resident.rs`; build `clef_resident.rs` (skipping `Template::open_directory`, chunk-projecting `< schema_offset` into canonical BF16 `memory [prefix_len, 1024]`, coherent 3-track `(KV, GDN, memory)` prefix cache clamped at `<= floor_to_page(schema_offset)` with visual salt scoped to `span_end <= schema_offset`, cold-vs-cached `max_abs_logit_diff <= 1e-4`, zero `GROUP_WINDOW = 4 ms` wait on idle `c = 1`, LPM cohort ordering on concurrent bursts); wire `ModelKind::Decision` + `ModelRuntime::Decision` through `adapter.rs`, `registry.rs` (persisted `kind`, full empty-boot / `genie attach` / `genie detach` / idle-timeout sleep / on-demand wake on `/v1/systemone` without waking on mismatched endpoints), `planner.rs` (counting `joint_head.safetensors` locally and remotely with zero decode/speculator reserves), `models.rs`, and `main.rs` (`genie ps` kind column + `genie generate` guard).
      Verify: `cargo test -p engine -p genie`

- [x] **T8 · M2 Ultra quantization (`q4/q5/q8-dynamic`), dual-chip anti-collapse verification, and attribution-driven optimization**
      Blocked by: T3, T4, T7
      Owns: `crates/metal/kernels/**`, `crates/models/qwen3_5/src/**`, `crates/models/joint_schema/src/**`, `crates/engine/src/clef_resident.rs`, `.agents/skills/genie-metal-kernels-overview/**`
      Gate: review
      Acceptance: Convert `Cloudflare/clef-flash` on the remote Apple M2 Ultra build host into validated `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` checkpoints (`0` findings from `tools/convert validate`); run `typed-decisions`, `safeagents-judge`, and `systemone` on Apple M2 Ultra (`8bit-dynamic` baseline) and Apple M5 Max (`5bit-dynamic` primary + `4bit-dynamic` candidate); pass all paired calibration anti-collapse gates (running `--preserve-sensitive` A/B sweeps if any candidate drifts); profile with `GENIE_TRACE_ATTRIBUTION` on both chips, optimize verified hotspots (including ANE vs GPU prefill A/B on M5 Max), re-measure clean wall latency/QPS with attribution unset, and back-propagate findings into `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `python3 tools/bench/run.py --models clef-flash --engines genie --model-dir genie=<checkpoint-dir> --suites typed-decisions,safeagents-judge,systemone`

- [x] **T9 · Documentation alignment, full CI/verify gates, and user-gated Hugging Face publication** *(docs, CI, and dual-chip verify gates complete; Hub upload deferred until post-release per user confirmation)*
      Blocked by: T8
      Owns: `README.md`, `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, `tools/bench/README.md`
      Gate: review
      Acceptance: Align all touched docs and READMEs (`README.md`, `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, `tools/bench/README.md`: `ModelKind` / `/v1/models`, dynamic sleep/wake for decision models, `POST /v1/systemone`, `tools/convert` Clef pass-through/validation/model card, `tools/bench` `typed-decisions`/`safeagents-judge`/`systemone` suites and pinned dataset provenance); pass `make build metallib`, `make lint`, `make test`, `make test convert`, `make test harness`, and `make verify && make verify negative-control`; present full M5 Max and M2 Ultra calibration and latency/QPS tables to the user and upload `gpustack/Clef-Flash-MLX-{4,5,8}bit-dynamic` into `gpustack/genie` ONLY after explicit user confirmation.
      Verify: `make lint && make test && make test convert && make test harness && make verify && make verify negative-control`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Update existing `ModelEntry` / `SingleModelRouter` test helpers in `crates/server` and `crates/genie` to carry `ModelKind` and `ModelRuntime` (preserving default `ModelKind::Generation` constructors so legacy OpenAI/Anthropic test suites stay green).
- Extend `crates/models/qwen3_5/tests/vision_step.rs` and `crates/models/ane` vision tests to exercise both `4096`-width (9B / Clef-Flash) and `5120`-width (27B) merger configurations without regressing existing fixtures.

#### Unit tests
- `crates/metal`: `2026-12-17` - cover bidirectional cross-attention (`Q_rows != KV_rows`), `encode_bf16_matmul_tensor_epilogue` buffer-bounds validation, and `attribution.rs` `KernelFamily` mapping (`tools/verify` + `cargo test -p metal`).
- `crates/models/qwen3_5` & `crates/models/joint_schema`: `2026-12-17` - cover `Q5G64` TensorOps/skinny pipeline residency, `Config::visual()` `out_hidden_size == hidden_size` check, unaligned `joint_head.safetensors` torture fixture (`data_base % 16 == 8` and odd 2-byte scalar `offset % 4 == 2`), piecewise BPE `encode_record`, recursive `BTreeMap` `render()`, longest-key-first `assets` substitution (`img1` vs `img10`), atomic visual-span `max_length` truncation, `noul` polarity (`p("true")`), sorted `choice`, and `score` (`2..=10`) validation (`cargo test -p qwen3_5 -p joint_schema`).
- `crates/server`: `2026-12-17` - cover `ModelKind` + `"capabilities"` on `/v1/models`, pre-wake kind mismatch rejection (`400`), tolerant `POST /v1/systemone` parsing (unknown fields/headers, optional `null`, `4 MiB` base64 image under `32 MiB` limit, `> 32 MiB` -> `413 {"detail":...}`, `multipart/form-data` -> `415`, `box`/`videos` -> `400`, `RequestPeek` `decode_tokens == 0`), and unchanged OpenAI/Anthropic error envelopes (`cargo test -p server`).
- `crates/engine` & `crates/genie`: `2026-12-17` - cover `is_clef_directory`, `planner.rs` local/remote `joint_head.safetensors` budgeting, `genie generate` refusal on `Decision` models, and `registry.rs` persisted `ModelKind` (`cargo test -p engine -p genie`).
- `tools/convert`: `2026-12-17` - cover `processor_config.json`, optional `chat_template.jinja`/`generation_config.json`, verbatim `joint_head.*` copy, `_check_joint_head` positive + negative (corrupt/truncated/missing) findings, and Clef model card rendering (`make test convert`).
- `tools/bench`: `2026-12-17` - cover pure-stdlib `SNAPPY` + Thrift Compact + `RLE_DICTIONARY` Parquet decoding against golden rows, `/resolve/` manifest handling, `typed-decisions` (`accuracy`, `kl_from_gold`, `brier`, `ece`) and `safeagents-judge` (`balanced_accuracy`, `auroc`, `false_block_rate`, `category_macro_f1`) graders, paired intersection deltas, and `runner.py` `/v1/systemone` warmup on a mock server (`make test harness`).

#### Integration tests
- **PyTorch BF16 Oracle Parity (`crates/models/joint_schema/tests/joint_schema_parity.rs`):** Compare Genie Metal `JointSchemaHead` + `qwen3_5` backbone against `joint_schema_model.py` (`PyTorch` BF16) over `T > 1024` multi-chunk JSON `state`, mixed `noul`/`choice`/`score` questions, and `4096`-width images (`100.0%` argmax, `<= 1e-3` prob error, `<= 1e-2` logit error).
- **3-Track Prefix-Cache Coherence & Fault Injection (`crates/engine/tests/`):** Verify shared-`state` (`T > 1024`, text and visual) cold vs cached `max_abs_logit_diff <= 1e-4`, forced `memory` eviction fallback while `(KV, GDN)` stays hot/cold, GDN->KV `[applied..depth]` replay populating `memory`, and suffix `criteria` images not invalidating shared `state` visual salt.
- **Dynamic Sleep/Wake & Pre-Wake Routing (`crates/genie/tests/`):** Attach a `Decision` model -> verify `/v1/models` reports `"kind": "decision"` -> let idle timeout sleep it -> send `/v1/chat/completions` and assert `400` **without waking** -> send `POST /v1/systemone` and assert on-demand wake + `200` answer -> verify idle return to `sleeping` and clean `genie detach`.
- **Concurrent Burst (`c = 8`) & Mid-Chunk Cancellation (`crates/engine/tests/`):** Mixed shared-`state` cohorts + distinct images + mid-prefill disconnects across `T > 2048` chunks asserting zero leaked KV pages, zero deadlock, and exact output match vs `c = 1`.
- **Shipped Metal Kernel Verification (`tools/verify`):** Run `make verify` and `make verify negative-control` covering the new bidirectional cross-attention kernel and all existing shipped kernels.

#### e2e tests
- **Apple M2 Ultra (`8bit-dynamic` reference):** Convert `Cloudflare/clef-flash` (`q4-dynamic`, `q5-dynamic`, `q8-dynamic`), pass `tools/convert validate` (`0` findings), serve `8bit-dynamic` via `genie serve`, and run `tools/bench/run.py --models clef-flash --engines genie --suites typed-decisions,safeagents-judge,systemone` verifying close parity to official BF16 scores (`typed-decisions` `acc ~0.71`, `kl ~0.21`, `brier ~0.11`, `ece ~0.016`; `safeagents-judge` `auroc ~0.967`, `balanced_accuracy ~0.893`).
- **Apple M5 Max (`5bit-dynamic` primary + `4bit-dynamic` upload candidate):** Serve both checkpoints via `genie serve`, run the identical `tools/bench` suites (`typed-decisions`, `safeagents-judge`, `systemone`), verify paired calibration deltas against M2 Ultra `8bit-dynamic` meet all anti-collapse gates with zero NaN/Inf, and verify attribution-optimized clean wall latency/QPS before requesting user upload confirmation.

## Alternatives

- **Adding default `evaluate_systemone` stub methods to the existing generative `Engine` trait instead of `ModelKind` + `ModelRuntime`:** Rejected because non-autoregressive model families (`Decision`, future `Embedding` and `Reranker`) do not share `SamplingDefaults`, `StreamEvent`, `FinishReason`, or speculative decoding; typed `ModelRuntime` plus persisted `ModelKind` keeps generation and decision paths cleanly isolated and enables pre-wake endpoint validation.
- **Text-only `POST /v1/systemone` v1 (skipping `vision.rs` parameterization):** Rejected because `Cloudflare/clef-flash` already ships its 27-layer vision encoder (~1 GiB weights), fixing `VISION_OUT_HIDDEN` also unblocks stock `Qwen3.5-9B` VLM, and adding images later would require refactoring `/v1/systemone` request types and prefix cache keys.
- **Full v1 including `multipart/form-data` and video frames (`videos`):** Rejected because official public Clef benchmarks contain no video workloads and multipart/video framing doubles initial HTTP parser surface without immediate validation coverage; both can be added cleanly later without breaking JSON clients.
- **Quantizing `joint_head.safetensors` alongside the backbone:** Rejected because `joint_head.safetensors` is only `232.26 MiB` BF16 and contains sensitive LayerNorms, cross-attention routers, and scalar logit temperatures (`prior_logit_scale`, `joint_logit_scale`, `residual_gate`) where quantization risks probability calibration collapse for negligible memory savings.
- **Embedding `JointSchemaHead` inside `crates/models/qwen3_5` or duplicating the backbone into a monolithic `crates/models/clef` crate:** Rejected both extremes. Duplicating the 27K-line `qwen3_5` backbone is unmaintainable, while placing `JointSchemaHead` inside `crates/models/qwen3_5` couples a backbone-agnostic decision head to one LLM architecture. Mirroring `crates/models/dflash2` with a standalone `crates/models/joint_schema` crate keeps `qwen3_5` purely a backbone and allows future decision models on `qwen4` or other backbones to reuse `JointSchemaHead` directly.
- **Running all 41 Decision Index 0.2.1 benchmarks inside `tools/bench`:** Rejected due to 110K-request runtime and heterogeneous/restricted dataset licensing; `typed-decisions` + `safeagents-judge` cover Clef-Flash's committed `.eval_results` baselines (including all four official workflows plus agent safety) in under a minute on M5 Max.

## Open Questions

None at planning stage. Exact Metal kernel fusion choices for `JointSchemaHead` and ANE vs Metal 4 TensorOps prefill trade-offs on Apple M5 Max will be settled empirically from `GENIE_TRACE_ATTRIBUTION` measurements during T8.
