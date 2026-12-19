# Spec: Cloudflare/clef-2 Decision Model Bring-Up

Status: Shipped
Type: Feature

## Summary

Onboard [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) (`Qwen4MoeForConditionalGeneration` 35B-A3B MoE backbone with a 41 GiB PLE N-gram table, 27-layer ViT, and 218.36 MiB BF16 `JointSchemaHead`) into Genie on Apple Silicon by reusing `crates/models/qwen4`, `crates/models/joint_schema`, and the existing `POST /v1/systemone` API. This change adds decision-mode execution and post-hyper-connection hidden capture to `crates/models/qwen4`, decouples `JointHeadArena` sequence vs query scratch memory for 64K–128K contexts, generalizes `ClefEngine` in `crates/engine` to dispatch both Qwen3.5 and Qwen4 decision backbones with a coherent 4-track `(QSA KV+Indexer, GDN, PLE, BF16 memory)` prefix cache and GPU visual caching, adds a configurable `--max-images` (`GENIE_MAX_IMAGES`, default `16`) knob synchronized across `crates/vision`, `crates/server`, `crates/engine`, and `--context`, passes optional `max_length` / `max_state_tokens` on `POST /v1/systemone`, extends `tools/convert` for Qwen4 Clef checkpoints and staged private-first Hub publication, adds ZSTD Parquet decoding and the four official `typesafeAI/evalsafe-*` WorkflowEvals datasets to `tools/bench`, and validates `4bit-dynamic` on Apple M5 Max (downloaded from Hugging Face Hub) and `5bit-dynamic` on Apple M2 Ultra against `8bit-dynamic` before public release into [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

## Motivation

`Cloudflare/clef-2` (Apache-2.0, 106.05 GiB BF16) is Cloudflare's second-generation multimodal non-autoregressive decision model post-trained from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). It takes a `state` (text, JSON, or images) and a schema of typed questions (`noul`, `choice`, `score`) and returns calibrated option probabilities in one forward pass (`output_tokens = 0`).

Measured upstream benchmarks (`Cloudflare/clef-2` model card and the independent [Decision Index v0.3](https://huggingface.co/spaces/multimodalart/jev-decision-index) evaluation of revision `0fe0dd3`) show a large capability jump over [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) (already onboarded in [2026-12-17-clef-flash-bringup.md](2026-12-17-clef-flash-bringup.md)):

- **Overall decision quality and calibration:** Decision Index v0.3 public balanced skill rises from `56.15` (`clef-flash`, rank `#197`) and `61.71` (`clef` 27B, rank `#138`) to `76.80` (`clef-2`, rank `#5`). Private held-out score rises from `44.43` to `61.73` (`same_skills: 58.98`, `new_domains: 51.65`). Calibration over `n = 34,411` items improves accuracy from `75.63%` to `85.47%` and cuts Brier score by 36% (`0.3333` to `0.2124`, `ECE = 0.0317`).
- **Closure of `clef-flash` weaknesses:** CLINC150+OOS rises from `66.8%` to `99.0%`, RAGTruth hallucination F1 from `35.6%` to `77.3%`, PhishNChips from `75.0%` to `99.8%`, When2Call from `65.6%` to `96.7%`, MMLU-Pro from `65.3%` to `91.0%`, BBH from `68.9%` to `95.7%`, GPQA Diamond from `51.0%` to `71.9%`, Invoice Processing exact actions from `57.1%` to `72.2%`, and Security Incidents exact actions from `61.7%` to `71.7%`.
- **Known weaknesses to monitor:** Aspect-based sentiment (`ACOS 30.4%`), multi-slot dialogue tracking (`SGD/SGD-X 44.7%`), chess reasoning (`ChessBench 26.1%`), adversarial NLI (`ANLI 70.1%`, `VAST 70.5%`), fine-grained retrieval reranking (`ToolRet 65.3%`, `BRIGHT 47.2%`), and `RAGTruth 77.3%` still trail the top specialist models. `JointSchemaHead` retains `type_embedding [3, 1024]`, so Jev `box` localization remains unsupported, and the model card explicitly notes that replay scores do not measure multimodal quality.
- **Architectural and research value on Apple Silicon:** Because `Qwen4-35B-A3B` activates only ~3B parameters per token (256 experts, top-8, 30 GDN + 10 block-sparse QSA layers with `indexer_budget = 2048`), `clef-2` lets Genie study (1) probability-calibration stability of quantized sparse MoE + PLE N-gram tables under `4bit-dynamic` and `5bit-dynamic`, (2) prefill-only MoE + PLE GPU-slab + block-sparse QSA latency ceilings where prefill equals total request time, and (3) 16K–64K long-context and multi-image decision scaling on Apple10 and Apple8 UMA.

Codebase audit shows >80% reuse across `crates/models/qwen4`, `crates/models/joint_schema`, `crates/server/src/systemone.rs`, and `crates/genie/src/planner.rs`, with seven concrete gaps to close:

1. **`Qwen4Model` lacks decision-mode execution:** [model.rs](../crates/models/qwen4/src/model.rs) always MXU/planar-repacks `lm_head`, exposes no `encode_lm_head_gather`, and lacks a public post-`hyper_connection_mixer` full-sequence hidden capture path with a fused tail closure (skipping `lm_head` matmul).
2. **`ClefEngine` is hardcoded to `qwen3_5`:** [clef_resident.rs](../crates/engine/src/clef_resident.rs) embeds `qwen3_5::Model` and Qwen3.5 `PrefixCache`, and cannot dispatch a Qwen4 backbone or synchronize `Qwen4PrefixCache` (`QSA KV+Indexer`, `GDN`, `PLE`) with BF16 `MemoryPageStore`.
3. **Qwen4 vision hot path allocates per call and round-trips to host:** [vision.rs](../crates/models/qwen4/src/vision.rs) allocates Metal scratch buffers per call and returns `Vec<f32>` on CPU instead of reusing a GPU scratch arena and `VisualEngineCache`.
4. **Hardcoded image and token caps plus `JointHeadArena` scratch cliff at long context:** [limits.rs](../crates/vision/src/limits.rs), [positions.rs](../crates/vision/src/positions.rs), and [api.rs](../crates/server/src/api.rs) hardcode `MAX_IMAGES = 16`, `MAX_MERGED_TOKENS = 8192`, and `MAX_SYSTEMONE_URL_IMAGES = 16`; [head.rs](../crates/models/joint_schema/src/head.rs) sizes FFN scratch (`4096` wide) by `total_seq_len` (`~4.5 GiB` wasted at `T = 65,536`); and [main.rs](../crates/genie/src/main.rs) omits `joint_head.safetensors` bytes in Qwen4 auto-context probing.
5. **Optional `max_length` / `max_state_tokens` ignored on `POST /v1/systemone`:** [systemone.rs](../crates/server/src/systemone.rs) ignores per-request `max_length` and `max_state_tokens` instead of clamping and forwarding them to `encode_record`.
6. **Qwen4 converter omits Clef companion files:** [qwen4.py](../tools/convert/convert/models/qwen4.py) does not implement `runtime_files_for_source` to copy `joint_head_config.json`, verbatim BF16 `joint_head.safetensors`, and `joint_schema_model.py`, and [validate.py](../tools/convert/convert/validate.py) skips `processor_config.json` validation outside `qwen3_5`.
7. **Benchmark harness lacks WorkflowEvals and ZSTD Parquet decoding:** [parquet_stdlib.py](../tools/bench/bench/parquet_stdlib.py) supports only `UNCOMPRESSED` and `SNAPPY`, whereas the four official `typesafeAI/evalsafe-*` Parquet datasets use `ZSTD` (`codec = 6`), and [config.py](../tools/bench/bench/config.py) / [systemone_eval.py](../tools/bench/bench/systemone_eval.py) do not yet register `clef-2`, `workflow-evals`, or long-context/multi-image SystemOne benchmarks.

### Goals

1. **Exact `Cloudflare/clef-2` runtime on Apple8 and Apple10 Metal:** Load raw `Cloudflare/clef-2` and Genie-converted MLX dynamic checkpoints (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16` backbone + verbatim BF16 `joint_head.safetensors`, `hidden_size = 2048`), reuse `crates/models/joint_schema`, and pass exact parity against `Cloudflare/clef-2`'s `joint_schema_model.py` (`PyTorch` BF16 oracle).
2. **Zero new HTTP endpoints, full SystemOne compatibility, and configurable `--max-images`:** Serve `clef-2` on the existing `POST /v1/systemone` and `GET /v1/models` surfaces with full sleep/wake parity. Add `--max-images <N>` (`GENIE_MAX_IMAGES`, default `16`) synchronized across `crates/vision`, `crates/server`, `crates/engine`, and `--context`, decouple `JointHeadArena` scratch rows for 64K–128K contexts, and forward optional `max_length` / `max_state_tokens` clamped to `--context`.
3. **Maximum throughput and minimum latency on Apple Silicon:** Eliminate `lm_head` repacking and `lm_head` matmuls in decision mode, synchronize a 4-track `(QSA KV+Indexer, GDN, PLE, BF16 memory)` prefix cache with SSD ColdTier support, keep PLE in `PleGpuSlab` whenever UMA headroom permits, reuse GPU vision scratch/cache buffers, and optimize verified Apple10 (M5 Max) and Apple8 (M2 Ultra) bottlenecks via `GENIE_TRACE_ATTRIBUTION`.
4. **Converter support and staged private-first Hub workflow:** Extend `tools/convert` for Qwen4 Clef checkpoints; convert and validate `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` on the remote Apple M2 Ultra build host; upload `4bit-dynamic` first as a **private** repository (`gpustack/Clef-2-MLX-4bit-dynamic`) via `HF_TOKEN`; download `4bit-dynamic` on Apple M5 Max from Hugging Face Hub (no LAN copy) for testing while M2 Ultra tests `5bit-dynamic` against `8bit-dynamic`; after both hosts confirm zero collapse and optimal speed (or after any `--preserve-sensitive` fix and re-upload), upload the remaining variants, switch verified repos to **public**, and add them to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).
5. **Official WorkflowEvals + calibration + performance verification in `tools/bench`:** Add zero-third-party-dependency ZSTD Parquet support to [parquet_stdlib.py](../tools/bench/bench/parquet_stdlib.py), add the `workflow-evals` suite covering all four official `typesafeAI/evalsafe-*` datasets (705 cases), register `clef-2`, and extend `systemone` with long-context (`8K`/`16K`/`32K`) and multi-image measurements.

### Non-Goals

- Adding any new HTTP endpoint beyond existing `POST /v1/systemone` and `GET /v1/models`.
- Training, fine-tuning, or modifying `Cloudflare/clef-2` weights beyond `tools/convert` backbone quantization and MLX sanitization.
- Implementing Jev `box` localization (`JointSchemaHead` supports `noul`, `choice`, and `score` only).
- Supporting `videos`, `media_kwargs`, or `multipart/form-data` on `POST /v1/systemone` in this increment (existing `400` / `415` behavior stays unchanged).
- Ingesting all 41 heterogeneous Decision Index sub-benchmarks (`110,201` requests) into `tools/bench`.
- Copying quantized `4bit-dynamic` weights over LAN/SCP to Apple M5 Max for testing (M5 Max must download from Hugging Face Hub).
- Publishing any repository as `public` or modifying the `gpustack/genie` collection before dual-host anti-collapse and speed verification passes.
- Committing weights, datasets, credentials, hostnames, IP addresses, or local test reports into Git.

## Proposal

Reuse Genie's existing `qwen4` backbone, `joint_schema` decision head, and `POST /v1/systemone` server surface to bring up `Cloudflare/clef-2` without creating redundant protocols or duplicating Metal kernels. Execute the work through the 8-phase `genie-model-bringup` workflow and `/my-crew` multi-agent orchestration (`gemini-4-carbon` for architecture/algorithm/bottleneck direction, `gemini-4-neon` for complex cross-file Rust engineering and review, `gemini-4-helium` for parallel coding/tooling/testing, with Serena MCP symbol tools prioritized for code navigation and cross-file edits).

### User Stories

#### Story 1
As an Apple Silicon Genie user, I want to load raw `Cloudflare/clef-2` or Genie-converted MLX dynamic checkpoints with automatic `ModelKind::Decision` detection and `Qwen4` + `JointSchemaHead` execution, so that I obtain single-pass calibrated `noul`, `choice`, and `score` probabilities at low latency.

#### Story 2
As a TypeSafe Jev or Cloudflare Clef client developer, I want `clef-2` to run on the existing `POST /v1/systemone` and `GET /v1/models` APIs with full sleep/wake support, optional `max_length` / `max_state_tokens`, and a server-side `--max-images` parameter (default `16`, configurable to `32` or more aligned with `--context`), so that existing clients work unchanged and multi-image workloads scale cleanly.

#### Story 3
As a model maintainer, I want to convert and validate `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints on the remote Apple M2 Ultra build host, upload `4bit-dynamic` first as `private`, test `4bit-dynamic` on Apple M5 Max via Hugging Face Hub download and `5bit-dynamic` on M2 Ultra against `8bit-dynamic`, and then upload remaining variants, publish them as `public`, and add them to `gpustack/genie` once both hosts confirm zero collapse and optimal speed.

#### Story 4
As an evaluation and performance engineer, I want `tools/bench` to evaluate `clef-2` on all four official `typesafeAI/evalsafe-*` WorkflowEvals datasets alongside `typed-decisions`, `safeagents-judge`, and long-context/multi-image `systemone` suites, so that calibration quality and speed are verified against `Cloudflare/clef-2`'s published evaluation suites.

#### Story 5
As a local deployment operator, I want `clef-2` to skip `lm_head` repacking and matmuls, cache `(QSA KV+Indexer, GDN, PLE, BF16 memory)` coherently across turns, keep PLE in `PleGpuSlab` when UMA permits, reuse GPU vision buffers, and incorporate attribution-verified Apple10 and Apple8 optimizations, so that `clef-2` achieves maximum speed and minimum memory overhead.

### Core Features & Acceptance Criteria

1. **`Qwen4Model` Decision-Mode Execution & Post-HC Hidden Capture**
   - Add `with_skip_lm_head_repack(bool)` to `Qwen4RuntimeOptions` in [model.rs](../crates/models/qwen4/src/model.rs); when enabled, skip MXU and planar repacking of `self.lm_head` while keeping `lm_head` directly readable by `encode_embed_gather`.
   - Expose `encode_lm_head_gather` on `Qwen4Model` supporting `Bf16` and affine `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64` weights (matching `joint_schema_model.py`'s `self.language_model.get_output_embeddings().weight`).
   - Add a public post-`hyper_connection_mixer` chunked prefill method (`forward_prefill_post_hc_with_tail`) that runs all 40 layers + final MixOnly `hyper_connection_mixer` into a caller-supplied `[chunk_rows, 2048]` FP32 destination view, skips `lm_head` matmul completely, and invokes a caller tail closure on the same Metal encoder (for fused BF16 `memory` projection and optional `Qwen4GpuStateCapture`).
   - Reuse [vision.rs](../crates/models/qwen4/src/vision.rs) with a reusable GPU `VisionScratchArena` and `VisualEngineCache` integration so visual features stay on GPU and avoid per-request scratch allocation and host `Vec<f32>` round-trips.
   - **Oracle Parity Gate:** Against `Cloudflare/clef-2`'s `joint_schema_model.py` (`PyTorch` BF16) over deterministic text, `T > 1024` multi-chunk JSON, mixed primitives (`noul`/`choice`/`score`), and `qwen4_moe_vision` images (`out_hidden_size = 2048`): `100.0%` argmax agreement, max absolute probability error `<= 1e-3`, and max absolute logit error `<= 1e-2`.

2. **Configurable `--max-images`, Context Alignment, and `JointHeadArena` Decoupling**
   - Add `--max-images <N>` (env `GENIE_MAX_IMAGES`, positive integer, default `16`) to `genie serve` (and `genie attach` where applicable) in [main.rs](../crates/genie/src/main.rs).
   - Keep `vision::limits::MAX_IMAGES = 16` and `MAX_MERGED_TOKENS = 8192` as defaults in [limits.rs](../crates/vision/src/limits.rs), and add `RequestLimits { max_images: u64, max_merged_tokens: u64 }`, `plan_request_with_limits`, and `build_position_table_with_max_tokens` in [lib.rs](../crates/vision/src/lib.rs) and [positions.rs](../crates/vision/src/positions.rs).
   - Compute context-aligned `max_merged_tokens` from geometry and `--context`: when `max_images == 16`, keep default `MAX_MERGED_TOKENS = 8192` bounded by `--context`; when configured above `16` (e.g. `--max-images 32`), allow up to `min(max_images * max_tokens_per_image, context)` merged visual tokens while keeping per-image `MAX_PLANNED_AREA = 1_048_576` intact.
   - Wire `max_images` into `server::Limits` ([lib.rs](../crates/server/src/lib.rs), replacing hardcoded `MAX_SYSTEMONE_URL_IMAGES = 16` in [api.rs](../crates/server/src/api.rs)) and `EngineConfig` ([config.rs](../crates/engine/src/config.rs)).
   - Decouple `JointHeadArena::ensure` in [head.rs](../crates/models/joint_schema/src/head.rs) into sequence dimension `kv_rows = total_seq_len` (for `[T, 1024]` cross-attention K/V, with chunked `memory_norm` + K/V projection) and query/option dimension `query_rows = max(num_questions, total_options)` (for `4096`-wide FFN scratch), reducing `T = 65,536` `HeadScratch` from `4,610 MiB` (`4.50 GiB`) to `<= 560 MiB` (`512 MiB` exact FP32 K+V + `<= 48 MiB` query/chunk scratch, `0 ULP` parity change).
   - Include `joint_head_weights_size_bytes` in Qwen4 `probe_auto_context_input` in [main.rs](../crates/genie/src/main.rs) so auto-context accounts for `joint_head.safetensors` (`218.36 MiB`).

3. **Backbone-Agnostic `ClefEngine`, 4-Track Prefix Cache, and SystemOne Field Pass-Through**
   - Generalize `ClefEngine` in [clef_resident.rs](../crates/engine/src/clef_resident.rs) to dispatch both `qwen3_5` (`clef-flash`) and `qwen4_moe` (`clef-2`) automatically when `joint_head_config.json` + `joint_head.safetensors` are present, preserving full sleep/wake, empty-boot, `genie attach`/`detach`, `genie plan`, and `genie generate` refusal.
   - Pair `Qwen4PrefixCache` (`QSA KV+Indexer`, `GDN`, `PLE`, plus SSD `ColdTier`) with page-aligned BF16 `MemoryPageStore` clamped strictly at `<= floor_to_page(schema_offset)`, canonicalizing BF16 `memory` on both cold and cached paths so cold vs cached replay achieves `max_abs_logit_diff <= 1e-4`.
   - Retain zero `GROUP_WINDOW` delay on idle `c = 1` requests and LPM burst ordering over `input_ids[..schema_offset]`, and keep PLE in `PleGpuSlab` whenever post-weight + KV UMA headroom permits.
   - Parse optional positive `max_length` and non-negative `max_state_tokens` in [systemone.rs](../crates/server/src/systemone.rs) (`null` treated as omitted; `<= 0` for `max_length` or `< 0` for `max_state_tokens` returns HTTP `400`), clamp effective `max_length` to `min(request.max_length, server_context)`, and forward both to `encode_record`. Keep `POST /v1/systemone` wire responses, `{"detail": ...}` error envelopes, `videos -> 400`, and `multipart/form-data -> 415` unchanged.

4. **Converter Extensions (`tools/convert`) & Staged Dual-Host Quantization/Upload**
   - Extract shared Clef helpers (`JOINT_HEAD_CONFIG_NAME`, `JOINT_HEAD_WEIGHTS_NAME`, `is_clef_checkpoint`, `expected_joint_head_tensor_shapes`) from [qwen3_5.py](../tools/convert/convert/models/qwen3_5.py) and implement `runtime_files_for_source` in [qwen4.py](../tools/convert/convert/models/qwen4.py) so Qwen4 Clef conversions copy `joint_head_config.json`, verbatim BF16 `joint_head.safetensors` (outside `weight_map`), and `joint_schema_model.py`, while synthesizing portable `tokenizer.json` from `tiktoken.model`.
   - Generalize `processor_config.json` validation in [validate.py](../tools/convert/convert/validate.py) so Qwen4 Clef checkpoints pass `tools/convert validate` with `0` findings (including all 122 BF16 `joint_head` tensors verified against `hidden_size = 2048`), and update default Clef model card naming in [upload.py](../tools/convert/convert/upload.py) to derive from the target repo name instead of hardcoding `clef-flash`.
   - Convert and validate `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` on the remote Apple M2 Ultra build host.
   - Execute the staged Hub workflow via `HF_TOKEN`:
     1. Upload `gpustack/Clef-2-MLX-4bit-dynamic` first with `--private`.
     2. Download `gpustack/Clef-2-MLX-4bit-dynamic` on local Apple M5 Max directly from Hugging Face Hub (no LAN transfer).
     3. Run dual-host anti-collapse and speed tests (`4bit-dynamic` on M5 Max; `5bit-dynamic` and `8bit-dynamic` baseline on M2 Ultra). If any dynamic preset drifts, run `--preserve-sensitive <gates|sensitive|trunk>` A/B sweeps and fix/re-upload `4bit-dynamic` as needed.
     4. After both hosts pass, upload `gpustack/Clef-2-MLX-5bit-dynamic` and `gpustack/Clef-2-MLX-8bit-dynamic`, switch `4bit-dynamic` and verified variants to `public`, and add them to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

5. **`tools/bench` ZSTD Parquet, Official `workflow-evals` Suite, and Anti-Collapse / Speed Gates**
   - Add zero-third-party-dependency `CODEC_ZSTD = 6` decompression to [parquet_stdlib.py](../tools/bench/bench/parquet_stdlib.py) (using `compression.zstd` when available on Python 3.14+, `libzstd` via `ctypes` or `zstd -dc` subprocess fallback, and optional `pyarrow`/`zstandard` fast paths) with positive and corrupt-frame unit tests.
   - Register `clef-2` (`is_decision_model=True`, `has_gdn_cached_state=True`) in [config.py](../tools/bench/bench/config.py) and add the `workflow-evals` suite in [eval_suite.py](../tools/bench/bench/eval_suite.py) and [systemone_eval.py](../tools/bench/bench/systemone_eval.py) pinned to exact Hugging Face commits and SHA-256 digests (`data/questions.parquet`, grouped by `(case_id, node_id)` over `POST /v1/systemone` to score consensus decision accuracy plus `KL`/`Brier`/`ECE` calibration across all 13,105 workflow decisions / 705 cases, supplemented in live verification by optional upstream `WorkflowEvals` CLI action-set replay):
     - `typesafeAI/evalsafe-invoice-processing` (`6beeb2d2acd65c086c835022f5f4d7434114cafc`, 150 cases / 6,874 questions; official Clef-2 action reference `72.2%` exact / `86.7%` primary).
     - `typesafeAI/evalsafe-customer-service` (`b1342f5a704587dbc465867c38c2694348ff86e4`, 204 cases / 3,287 questions; official Clef-2 action reference `74.5%` exact).
     - `typesafeAI/evalsafe-security-incidents` (`fbe1ea5c69cf494157fd23f2002a0d9d9a418443`, 240 cases / 1,820 questions; official Clef-2 action reference `71.7%` exact).
     - `typesafeAI/evalsafe-agent-trace-observability` (`8635540973910a92465fe2bc53e195375aa6e1a8`, 111 cases / 1,124 questions; official Clef-2 action reference `75.2%` primary).
   - Extend `systemone` in [systemone_eval.py](../tools/bench/bench/systemone_eval.py) to measure long-context (`8K`, `16K`, `32K`) prefix/cold latency and multi-image (`--max-images 32` smoke/throughput) alongside existing fan-out (`1`/`16`/`64`), prefix-cache speedup, concurrent QPS (`c = 1`/`4`/`8`), and Peak RSS.
   - **Anti-Collapse Gate:** Compare M5 Max (`4bit-dynamic`) and M2 Ultra (`5bit-dynamic`) on paired `item_id` intersections against M2 Ultra `8bit-dynamic` (which must track `Cloudflare/clef-2`'s published WorkflowEvals scores):
     - `workflow-evals`: per-workflow consensus accuracy drop `<= 2.0 pp`, macro average drop `<= 1.5 pp`, KL increase `<= +0.03`, Brier increase `<= +0.015`, ECE increase `<= +0.015` (and per-workflow exact/primary action drop `<= 2.0 pp` when running upstream `WorkflowEvals` CLI replay).
     - `typed-decisions`: accuracy drop `<= 1.5 pp`, KL increase `<= +0.03`, Brier increase `<= +0.015`, ECE increase `<= +0.015`.
     - `safeagents-judge`: AUROC drop `<= 0.015`, balanced accuracy drop `<= 2.0 pp`.
     - Zero NaN/Inf logits or probabilities; option probabilities sum to `1.0 ± 1e-3`.
   - **Attribution & Performance Gate:** Profile `GENIE_TRACE_ATTRIBUTION=kernel:<path>` on Apple M5 Max (`4bit-dynamic`) and Apple M2 Ultra (`5bit-dynamic`) across single-request, 64-question fan-out, long-context, cached, and `c = 4`/`8` concurrent workloads; optimize verified hotspots without magic constants; report clean wall latency/QPS with `GENIE_TRACE_ATTRIBUTION` unset.

6. **Documentation Alignment & Living KB**
   - Update [docs/serve.md](../docs/serve.md), [docs/convert.md](../docs/convert.md), [docs/bench.md](../docs/bench.md), [tools/convert/README.md](../tools/convert/README.md), and [tools/bench/README.md](../tools/bench/README.md) with `clef-2`, `--max-images` (`GENIE_MAX_IMAGES`), optional `max_length`/`max_state_tokens`, `workflow-evals`, and ZSTD Parquet details.
   - Register any new or updated Metal kernels in [attribution.rs](../crates/metal/src/attribution.rs), [metallib.rs](../crates/metal/src/metallib.rs), and `tools/verify` (+ negative control), and back-propagate verified Apple8/Apple10 findings into `.agents/skills/genie-metal-kernels-overview/`.

### Notes / Constraints / Caveats

- `Cloudflare/clef-2` checkpoint facts verified by zero-download inspection:
  - Total HF repo size: `106.05 GiB` (`50` files: `33` backbone shards `113.65 GB`, `128` PLE N-gram shards in shards `01–11`, `333` `model.visual.*` tensors, `31` `mtp.*` tensors dropped during conversion, plus `joint_head.safetensors` `218.36 MB`).
  - `text_config`: `model_type = qwen4_moe_text`, `40` layers (`30` GDN + `10` QSA at interval 4), `hidden_size = 2048`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`, `num_experts = 256`, `num_experts_per_tok = 8`, `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`, `indexer_budget = 2048`, `indexer_compress_ratio = 4`, `hc_count = 4`, `hc_lowrank = 256`, `ple_layer_ids = [2]` (`layers.1.ple`), `vocab_size = 248320`, `tie_word_embeddings = false`, `max_position_embeddings = 1048576`.
  - `vision_config`: `model_type = qwen4_moe_vision`, `depth = 27`, `hidden_size = 1152`, `intermediate_size = 4304`, `out_hidden_size = 2048`, `patch_size = 16`, `spatial_merge_size = 2`, `temporal_patch_size = 2`, `hidden_act = gelu_pytorch_tanh`.
  - `joint_head_config.json`: `hidden_size = 2048`, `width = 1024`, `routing_layers = 2`, `layers = 4`, `heads = 16`, `feedforward = 4096`, `dropout = 0.1`. `joint_head.safetensors` has `122` BF16 tensors with `data_base = 12344` (`data_base % 16 == 8`), requiring aligned copy loading (already handled by `crates/models/joint_schema`).
  - Norm centering sampled from raw HF BF16: backbone `hc_norm` (`mean = -0.09`), `q_norm` (`mean = +0.30`), and `indexer.q_layernorm` (`mean = +0.14`) are zero-centered (`1 + w` in raw HF, folded to `+1.0` during MLX conversion); `linear_attn.norm` (`mean = +0.95`) and all `joint_head` `LayerNorm` weights (`mean = +1.00`) are one-centered.
  - Tokenizer: native Qwen4 `tiktoken.model` + `tokenizer_config.json`; `joint_schema_model.py` uses `tokenize_segment(placeholders, allow_special=True)` and the exact same prompt template and `JointSchemaHead` math as `clef-flash`.
- `Qwen4-35B-A3B` KV footprint is `20 KiB/token` in BF16 (`10` QSA layers × `2` KV heads × `256` head_dim × `2` × `2 B`), so `64K` context needs only `1.28 GiB` KV and `128K` needs `2.56 GiB` KV. Combined with decoupled `JointHeadArena` scratch, `--context = 65536..=131072` fits comfortably alongside `--max-images 32` on both 64 GiB M5 Max (`4bit-dynamic`) and 192 GiB M2 Ultra (`5bit-dynamic`).
- All four `typesafeAI/evalsafe-*` Parquet files are verified `ZSTD`-compressed (`codec = 6`), so `parquet_stdlib.py` must support ZSTD without adding mandatory third-party Python packages.
- Execution roles under `/my-crew` (`agy` agents with `--model <model> --effort <effort>`):
  - `gemini-4-carbon` (`medium`, `high` for extreme bottlenecks): top-level architecture, safety/parity verification design, core Metal/algorithm bottleneck direction.
  - `gemini-4-neon` (`medium`/`high`, `xhigh` fallback): complex multi-file Rust engineering, deep debugging, multi-task decomposition and review.
  - `gemini-4-helium` (`low`/`medium` for extraction/search, `high` for coding/tests, `xhigh` when implementing carbon designs): parallel coding, converter/bench tooling, integration tests.
  - All coordinated agents inspecting, refactoring, or editing code across files must be instructed to prioritize Serena MCP symbol tools.

### Boundaries

- **Always:**
  - Verify `100.0%` argmax and `<= 1e-3` probability parity against `Cloudflare/clef-2`'s `joint_schema_model.py` BF16 before optimizing kernels or prefix caching.
  - Verify `<= 1e-4` logit parity between cold evaluation and 4-track `(QSA KV+Indexer, GDN, PLE, BF16 memory)` prefix-cache replay.
  - Keep `--max-images` default at `16` so existing behavior and tests remain backward-compatible, while ensuring raising `--max-images` (e.g. `32`) synchronizes `crates/vision`, `crates/server`, `crates/engine`, and `--context`.
  - Keep `4bit-dynamic` upload strictly `private` until M5 Max (downloaded from Hugging Face Hub) and M2 Ultra (`5bit-dynamic` vs `8bit-dynamic`) both pass anti-collapse and speed gates.
  - Register every new or modified Metal kernel in [attribution.rs](../crates/metal/src/attribution.rs), [metallib.rs](../crates/metal/src/metallib.rs), and `tools/verify` (+ negative control), and run `make lint`, `make test`, `make test convert`, `make test harness`, and `make verify && make verify negative-control`.
  - Instruct `/my-crew` agents to prefer Serena MCP symbol tools for repository navigation and cross-file edits.
- **Ask first:**
  - Before changing any existing tuned `crates/metal` kernel dispatch cutoff shared with shipped models.
  - Before adding any third-party Rust crate or mandatory Python package.
  - Before switching `gpustack/Clef-2-MLX-*` repositories to `public` or modifying `gpustack/genie` if any anti-collapse metric exceeds tolerance.
- **Never:**
  - Transfer `4bit-dynamic` weights to M5 Max over LAN/SCP for the M5 verification test (must download from Hugging Face Hub).
  - Publish unverified checkpoints as `public` or add unverified checkpoints to `gpustack/genie`.
  - Print, log, or commit `HF_TOKEN`, usernames, hostnames, or IP addresses.
  - Introduce model-brand names (`clef2_*`) or `_m1`–`_m15` row suffixes into `crates/metal`, or overfit performance with magic constants.
  - Break shipped `qwen3_5`, `clef-flash`, `qwen4`, `inkling2`, `hy4_flash`, `minicpm5`, or `clover` models.

### Risks and Mitigations

- **Quantized MoE + PLE calibration drift (`ECE`/`Brier`/`KL` or WorkflowEvals drop) in `4bit-dynamic` or `5bit-dynamic`** -> Keep `joint_head.safetensors` verbatim BF16, gate `4bit-dynamic` in a `private` Hub repo first, evaluate paired deltas against M2 Ultra `8bit-dynamic`, and run `--preserve-sensitive <gates|sensitive|trunk>` A/B sweeps before public release.
- **`lm_head` MXU/planar repacking breaking `encode_lm_head_gather` or wasting UMA in decision mode** -> Add `Qwen4RuntimeOptions::with_skip_lm_head_repack(true)` so `lm_head` stays in native layout and `encode_embed_gather` reads it directly with zero extra memory.
- **4-track `(QSA KV+Indexer, GDN, PLE, BF16 memory)` prefix-cache desync on multi-chunk or evicted states** -> Cap store/match depth strictly at `<= floor_to_page(schema_offset)`, clamp restore depth to the minimum depth present across all four tracks, canonicalize BF16 `memory` on cold and warm paths, and gate on `max_abs_logit_diff <= 1e-4`.
- **`--max-images 32` hitting static `MAX_MERGED_TOKENS = 8192` or `JointHeadArena` allocating `~2 GiB` scratch at `64K` context** -> Thread configurable `RequestLimits` aligned with `--context` across `vision`/`server`/`engine`, and split `JointHeadArena` into `memory_rows = T` vs `query_rows = max(num_questions, total_options)`.
- **PLE NVMe `pread` stalling short prefill-only decision requests** -> Build/reuse `PackedPleTable` and prefer `PleGpuSlab` whenever post-weight UMA headroom permits, falling back to async cross-chunk prefetch + `HostStepGpuMode::Awake` only when UMA is constrained.
- **ZSTD Parquet failure on `typesafeAI/evalsafe-*` datasets in stdlib-only Python 3.11 environments** -> Implement `CODEC_ZSTD = 6` in [parquet_stdlib.py](../tools/bench/bench/parquet_stdlib.py) via `compression.zstd` / `ctypes` `libzstd` / `zstd -dc` subprocess fallback (with optional `pyarrow`/`zstandard` fast paths) and add deterministic unit tests.
- **Qwen4 `tiktoken.model` tokenization mismatch on special control tokens (`<|im_start|>`, `<think>`, `<|image_pad|>`)** -> Verify piecewise `Qwen4Tokenizer::encode` byte-for-byte against `Cloudflare/clef-2`'s `tokenization_qwen4.py` and `encode_record` on both raw `tiktoken.model` and synthesized `tokenizer.json`.

## Design Details

### Commands

**Execution Environments (confirmed read-only):**
- **Local host — Apple M5 Max (64 GiB UMA, Apple10 / Metal 4, Python 3.11 + Homebrew `zstd`/`libzstd`):** Rust builds, `make build metallib`, `make lint`, `make test`, `make verify`, live BF16 oracle parity, Hugging Face Hub download and verification of `4bit-dynamic` (`gpustack/Clef-2-MLX-4bit-dynamic`), and Apple10 attribution profiling.
- **Remote build/eval host — Apple M2 Ultra (192 GiB UMA, Apple8 / Metal 3, accessed via SSH with `export PATH="/opt/homebrew/bin:$PATH"`, Python 3.15 with stdlib `compression.zstd` + Homebrew `zstd`):** `tools/convert` (`q4-dynamic`, `q5-dynamic`, `q8-dynamic` from `Cloudflare/clef-2`), staged Hub upload (`HF_TOKEN`), `8bit-dynamic` baseline and `5bit-dynamic` verification, and Apple8 attribution profiling.

```sh
# Local (Apple M5 Max): rebuild embedded Metal libraries when shaders change
make build metallib

# Local (Apple M5 Max): formatting, clippy, metallib verification, and spec validation
make lint

# Local (Apple M5 Max): workspace Rust tests, converter tests, and bench harness tests
make test
make test convert
make test harness

# Local (Apple M5 Max): GPU Metal kernel correctness and negative-control gates
make verify
make verify negative-control

# Remote (Apple M2 Ultra via SSH; prefix PATH for Homebrew Python 3.15 + zstd): convert and validate
export PATH="/opt/homebrew/bin:$PATH"
python3 tools/convert/cli.py convert \
    --source Cloudflare/clef-2 \
    --out <out-dir> \
    --preset <q4-dynamic|q5-dynamic|q8-dynamic> \
    --source-repo Cloudflare/clef-2
python3 tools/convert/cli.py validate --out <out-dir>

# Remote (Apple M2 Ultra via SSH): Stage 1 private upload of 4bit-dynamic for M5 Hub download
python3 tools/convert/cli.py upload \
    --out <out-dir-q4> \
    --upload-repo gpustack/Clef-2-MLX-4bit-dynamic \
    --private

# Local (M5 Max: 4bit-dynamic downloaded from HF Hub) and Remote (M2 Ultra: 8bit-dynamic & 5bit-dynamic)
python3 tools/bench/run.py \
    --models clef-2 \
    --engines genie \
    --model-dir genie=<checkpoint-dir> \
    --suites workflow-evals,typed-decisions,safeagents-judge,systemone

# Remote (Apple M2 Ultra via SSH): Stage 2 public release into gpustack/genie after dual-host pass
python3 tools/convert/cli.py upload \
    --out <out-dir> \
    --upload-repo gpustack/Clef-2-MLX-<4|5|8>bit-dynamic \
    --upload-collection gpustack/genie
```

### Project Structure

```text
crates/
├── vision/src/
│   ├── limits.rs                          # RequestLimits (default MAX_IMAGES=16), context-aligned max_merged_tokens
│   ├── positions.rs                       # build_position_table_with_max_tokens
│   └── lib.rs                             # plan_request_with_limits
├── models/
│   ├── joint_schema/src/
│   │   ├── config.rs                      # Backbone-agnostic JointHeadConfig (hidden_size=2048/4096)
│   │   └── head.rs                        # Decoupled JointHeadArena (memory_rows vs query_rows)
│   └── qwen4/src/
│       ├── model.rs                       # skip_lm_head_repack, encode_lm_head_gather, forward_prefill_post_hc_with_tail
│       └── vision.rs                      # Reusable GPU VisionScratchArena & GPU-resident feature output
├── engine/src/
│   ├── config.rs                          # EngineConfig::max_images (default 16)
│   ├── clef_resident.rs                   # Backbone dispatch (qwen3_5 & qwen4_moe), 4-track Qwen4+memory prefix cache
│   └── qwen4_resident.rs                  # Shared Qwen4 prefix-cache / PLE-slab / visual-cache helpers
├── server/src/
│   ├── lib.rs                             # Limits::max_images (default 16)
│   ├── engine.rs                          # SystemOneRequest optional max_length & max_state_tokens
│   ├── systemone.rs                       # Parse & validate optional max_length / max_state_tokens
│   └── api.rs                             # Dynamic URL image limit from Limits::max_images
└── genie/src/
    ├── main.rs                            # --max-images / GENIE_MAX_IMAGES, Qwen4 decision auto-context joint_head bytes
    └── adapter.rs                         # Forward max_length / max_state_tokens to DecisionRequest
tools/
├── convert/convert/
│   ├── models/{__init__.py,qwen3_5.py,qwen4.py}  # Shared Clef helpers & Qwen4 runtime_files_for_source
│   ├── validate.py                        # Generalized processor_config.json & 122-tensor joint_head checks
│   └── upload.py                          # Repo-derived Clef model card defaults
└── bench/bench/
    ├── parquet_stdlib.py                  # Zero-dep CODEC_ZSTD=6 Parquet reader
    ├── config.py                          # Register clef-2 & workflow-evals suite
    ├── eval_suite.py                      # Pinned typesafeAI/evalsafe-* dataset manifests (SHA-256)
    └── systemone_eval.py                  # workflow-evals scorer + long-context & multi-image systemone perf
docs/                                      # Updated serve.md, convert.md, and bench.md
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust conventions (`UpperCamelCase` acronyms such as `Bf16`, `Kv`, `Gdn`, `Qsa`, `Ple`, `Hc`, `Result`-based error handling, `#![forbid(unsafe_code)]` outside vetted Metal/mmap boundaries, and model-agnostic `crates/metal` kernel names without `_m1`–`_m15` row suffixes). Keep request limits explicit and geometry-derived:

```rust
/// Request-level visual bounds derived from `--max-images` and `--context`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestLimits {
    pub max_images: u64,
    pub max_merged_tokens: u64,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            max_images: MAX_IMAGES,
            max_merged_tokens: MAX_MERGED_TOKENS,
        }
    }
}
```

### Implementation Plan

> All coordinated workers executing tasks below under `/my-crew` (`agy --model <model> --effort <effort>`) MUST prioritize Serena MCP symbol tools for repository navigation, symbol lookup, and cross-file edits.

- [x] **T1 · Configurable `RequestLimits` (`crates/vision`) & decoupled `HeadScratch` (`crates/models/joint_schema`)**
      Blocked by: None
      Owns: `crates/vision/src/**`, `crates/vision/tests/**`, `crates/models/joint_schema/src/**`, `crates/models/joint_schema/tests/**`
      Agent: `gemini-4-neon` (`high`)
      Gate: review
      Acceptance: Add `RequestLimits { max_images, max_merged_tokens }` (defaulting to `MAX_IMAGES = 16`, `MAX_MERGED_TOKENS = 8192`), `plan_request_with_limits`, and `build_position_table_with_max_tokens` in `crates/vision` while keeping existing `plan_request` and `build_position_table` defaults unchanged; decouple `HeadScratch::ensure_grow` in `crates/models/joint_schema/src/head.rs` into sequence dimension `kv_rows = total_seq_len` (with chunked `memory_norm` + K/V projection and exact FP32 `encode_cross_attn_f32`) and query/option dimension `query_rows = max(num_questions, total_options)` so `T = 65,536` `HeadScratch` drops from `4,610 MiB` to `<= 560 MiB` (`512 MiB` FP32 K+V + `<= 48 MiB` non-KV scratch, `0 ULP` parity change); add unit tests covering `max_images = 32` aligned with `64K` context and `T = 65,536` arena sizing.
      Verify: `cargo test -p vision -p joint_schema`

- [x] **T2 · `Qwen4Model` decision mode (`skip_lm_head_repack`, `encode_lm_head_gather`, post-HC capture) & reusable GPU vision arena**
      Blocked by: None
      Owns: `crates/models/qwen4/src/**`, `crates/models/qwen4/tests/**`
      Agent: `gemini-4-carbon` (`medium`, direction) + `gemini-4-neon` (`high`, implementation)
      Gate: review
      Acceptance: Add `Qwen4RuntimeOptions::with_skip_lm_head_repack(bool)` skipping MXU/planar `lm_head` repacking when enabled; expose `Qwen4Model::encode_lm_head_gather` across `Bf16`/`Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`; add `Qwen4Model::forward_prefill_post_hc_with_tail` writing `[chunk_rows, hidden_size]` FP32 from final MixOnly `hyper_connection_mixer` into a caller destination view with zero `lm_head` matmul and invoking a caller tail closure on the same encoder; add reusable GPU `Qwen4VisionScratchArena` + GPU-buffer output path in `crates/models/qwen4/src/vision.rs`; add unit and parity tests confirming exact equivalence with full forward hidden states and zero `lm_head` repacking.
      Verify: `cargo test -p qwen4`

- [x] **T3 · `crates/server`: dynamic `Limits::max_images` & optional `max_length` / `max_state_tokens` on `POST /v1/systemone`**
      Blocked by: None
      Owns: `crates/server/src/**`, `crates/server/tests/**`
      Agent: `gemini-4-helium` (`high`)
      Gate: review
      Acceptance: Add `Limits::max_images: usize` (default `16`) and replace hardcoded `MAX_SYSTEMONE_URL_IMAGES = 16` in `crates/server/src/api.rs` with `shared.limits().max_images`; parse optional `max_length` (positive integer) and `max_state_tokens` (non-negative integer) in `crates/server/src/systemone.rs` (treating `null` as omitted, returning HTTP `400` on invalid values, keeping unknown-field tolerance, `videos -> 400`, and `multipart/form-data -> 415` unchanged); thread both fields through `SystemOneRequest` in `crates/server/src/engine.rs` with full unit and integration test coverage.
      Verify: `cargo test -p server`

- [x] **T4 · `tools/convert`: shared Clef helpers, Qwen4 `runtime_files_for_source`, generalized `processor_config.json` validation & model cards**
      Blocked by: None
      Owns: `tools/convert/**`
      Agent: `gemini-4-helium` (`high`)
      Acceptance: Hoist shared Clef helpers (`JOINT_HEAD_CONFIG_NAME`, `JOINT_HEAD_WEIGHTS_NAME`, `is_clef_checkpoint`, `expected_joint_head_tensor_shapes`) to `tools/convert/convert/models/__init__.py`; implement `runtime_files_for_source` in `tools/convert/convert/models/qwen4.py` to copy `joint_head_config.json`, verbatim BF16 `joint_head.safetensors` (outside `weight_map`), and optional `joint_schema_model.py` alongside `tiktoken.model -> tokenizer.json` synthesis; generalize `processor_config.json` checks in `tools/convert/convert/validate.py` for Qwen4 Clef checkpoints; derive default Clef model-card sample name from target repo in `tools/convert/convert/upload.py`; add positive and negative unit tests in `tools/convert/tests/unit/`.
      Verify: `make test convert`

- [x] **T5 · `tools/bench`: zero-dep ZSTD Parquet (`CODEC_ZSTD = 6`), `clef-2` catalog, `workflow-evals` suite, and long-context / multi-image `systemone` perf**
      Blocked by: None
      Owns: `tools/bench/**`
      Agent: `gemini-4-helium` (`high`)
      Acceptance: Add zero-third-party-dependency `CODEC_ZSTD = 6` decompression (`compression.zstd` -> `zstandard` -> `ctypes` `libzstd` -> `zstd -dc` subprocess fallback) to `tools/bench/bench/parquet_stdlib.py` with positive and corrupt-frame tests; register `clef-2` (`is_decision_model=True`, `has_gdn_cached_state=True`) in `tools/bench/bench/config.py`; add pinned SHA-256 manifests for all four `typesafeAI/evalsafe-*` `data/questions.parquet` files in `tools/bench/bench/eval_suite.py`; implement the `workflow-evals` scorer (grouped by `(case_id, node_id)` over `POST /v1/systemone`, reporting consensus accuracy + `KL`/`Brier`/`ECE` + paired deltas) and extend `systemone` in `tools/bench/bench/systemone_eval.py` with `8K`/`16K`/`32K` long-context and multi-image (`--max-images 32`) latency benchmarks; add mock-server unit tests in `tools/bench/tests/test_decision_bench.py`.
      Verify: `make test harness`

- [x] **T6 · Backbone-agnostic `ClefEngine` (`qwen3_5` + `qwen4_moe`), 4-track prefix cache, `PleGpuSlab`, and `genie` `--max-images` / auto-context wiring**
      Blocked by: T1, T2, T3
      Owns: `crates/engine/Cargo.toml`, `crates/engine/src/**`, `crates/engine/tests/**`, `crates/genie/src/**`, `crates/genie/tests/**`
      Agent: `gemini-4-neon` (`high`)
      Gate: review
      Acceptance: Generalize `ClefEngine` in `crates/engine/src/clef_resident.rs` to dispatch both `qwen3_5` and `qwen4_moe` decision checkpoints automatically while preserving full sleep/wake, empty-boot, `genie attach`/`detach`, `genie plan`, and `genie generate` refusal; pair `Qwen4PrefixCache` (`QSA KV+Indexer`, `GDN`, `PLE`, SSD `ColdTier`) with page-aligned BF16 `MemoryPageStore` clamped at `<= floor_to_page(schema_offset)` (`cold vs cached max_abs_logit_diff <= 1e-4`); prefer `PleGpuSlab` when UMA headroom permits and reuse `Qwen4VisionScratchArena` + `VisualEngineCache`; add `EngineConfig::max_images` (default `16`) and wire `--max-images <N>` (`GENIE_MAX_IMAGES`) in `crates/genie/src/main.rs` synchronizing `server::Limits`, `EngineConfig`, and context-aligned `RequestLimits`; include `joint_head_weights_size_bytes` in Qwen4 `probe_auto_context_input`; forward clamped `max_length` / `max_state_tokens` through `crates/genie/src/adapter.rs` to `DecisionRequest`.
      Verify: `cargo test -p engine -p genie`

- [x] **T7 · Remote Apple M2 Ultra conversion (`4bit`/`5bit`/`8bit-dynamic`), validation, and Stage 1 `--private` upload of `4bit-dynamic`**
      Blocked by: T4
      Owns: None (remote build artifacts and private HF repo only; zero repository file edits)
      Agent: `gemini-4-helium` (`medium`)
      Gate: review
      Acceptance: On the remote Apple M2 Ultra build host (`PATH="/opt/homebrew/bin:$PATH"`), convert `Cloudflare/clef-2` into `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` checkpoints via `tools/convert/cli.py convert`, pass `tools/convert/cli.py validate` with `0` findings on all three outputs, and upload `q4-dynamic` first to `gpustack/Clef-2-MLX-4bit-dynamic` with `--private` using `HF_TOKEN`.
      Verify: `tools/convert/cli.py validate` returns `0` findings for `q4-dynamic`, `q5-dynamic`, and `q8-dynamic`, and HF Hub API confirms `gpustack/Clef-2-MLX-4bit-dynamic` exists as `private`.

- [x] **T8 · Live BF16 Oracle Parity Gate, dual-host anti-collapse evaluation (M5 Hub-downloaded `4bit-dynamic` + M2U `5bit-dynamic` vs `8bit-dynamic`), and attribution-guided optimization**
      Blocked by: T5, T6, T7
      Owns: `crates/metal/**`, `crates/models/qwen4/src/**`, `crates/engine/src/**`, `tools/verify/**` (scoped strictly to verified attribution hotspots, if any)
      Agent: `gemini-4-carbon` (`high`, bottleneck/kernel direction) + `gemini-4-neon` (`high`, verification & optimization)
      Gate: review
      Acceptance: Verify live BF16 parity against `Cloudflare/clef-2`'s `joint_schema_model.py` (`100.0%` argmax, `<= 1e-3` prob error, `<= 1e-2` logit error on text, `T > 1024`, mixed primitives, and images) and cold vs 4-track cached parity (`<= 1e-4`); download `gpustack/Clef-2-MLX-4bit-dynamic` directly from Hugging Face Hub on local Apple M5 Max (no LAN copy); run `workflow-evals`, `typed-decisions`, `safeagents-judge`, and `systemone` (including `8K`/`16K`/`32K` and `--max-images 32`) on M5 Max (`4bit-dynamic`) and M2 Ultra (`8bit-dynamic` baseline + `5bit-dynamic`), plus optional upstream `WorkflowEvals` CLI action-set check; confirm all anti-collapse gates pass (running `--preserve-sensitive` A/B sweeps and updating `4bit-dynamic` if any preset drifts); capture `GENIE_TRACE_ATTRIBUTION=kernel:<path>` on Apple10 and Apple8, land verified root-cause optimizations (registering any new/changed kernels in `attribution.rs`, `metallib.rs`, and `tools/verify`), and record clean wall latency/QPS.
      Verify: `make build metallib && make verify && make verify negative-control` (when shaders change) + clean `tools/bench/run.py --models clef-2 --engines genie --suites workflow-evals,typed-decisions,safeagents-judge,systemone` results on both hosts meeting all anti-collapse tolerances.

- [x] **T9 · Documentation alignment, Living Metal KB back-propagation, full CI gates, and Stage 2 public Hub release into `gpustack/genie`**
      Blocked by: T8
      Owns: `docs/**`, `tools/convert/README.md`, `tools/bench/README.md`, `.agents/skills/genie-metal-kernels-overview/**`, `specs/2026-12-19-clef-2-bringup.md`
      Agent: `gemini-4-helium` (`high`, docs & checks) + coordinator (`gemini-4-neon`, Stage 2 publication)
      Gate: review
      Acceptance: Update `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, and `tools/bench/README.md` with `clef-2`, `--max-images` (`GENIE_MAX_IMAGES`), optional `max_length`/`max_state_tokens`, `workflow-evals`, and ZSTD Parquet coverage; back-propagate verified Apple8/Apple10 findings into `.agents/skills/genie-metal-kernels-overview/`; pass full `make lint`, `make test`, `make test convert`, `make test harness`, and `make verify && make verify negative-control`; upload verified `gpustack/Clef-2-MLX-5bit-dynamic` and `gpustack/Clef-2-MLX-8bit-dynamic`, switch `gpustack/Clef-2-MLX-4bit-dynamic` (and verified variants) to `public`, and add them to `gpustack/genie` collection via `HF_TOKEN`.
      Verify: `make lint && make test && make test convert && make test harness && make verify && make verify negative-control` + HF Hub public & `gpustack/genie` collection check.

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

- Keep existing `crates/vision` (`MAX_IMAGES = 16`, `MAX_MERGED_TOKENS = 8192`), `crates/server` (`POST /v1/systemone`), `crates/models/joint_schema` (`joint_schema_parity`), `crates/models/qwen4`, `crates/engine` (`clef_decision`), `tools/convert` (`make test convert`), and `tools/bench` (`make test harness`) suites green before and after every wave.
- Confirm local Apple M5 Max (`64 GiB`, Apple10) and remote Apple M2 Ultra (`192 GiB`, Apple8, `PATH="/opt/homebrew/bin:$PATH"`) environments remain reachable with `HF_TOKEN` configured for private-first Hub download tests.

#### Unit tests

- `crates/vision`: `2026-12-19` - `>= 90%` on touched limit/position modules (`RequestLimits` default `16`/`8192`, `--max-images 32` aligned with `64K`/`128K` context, per-image `MAX_PLANNED_AREA` rejection, `build_position_table_with_max_tokens` boundary and overflow errors).
- `crates/models/joint_schema`: `2026-12-19` - `>= 90%` on touched arena/config paths (`JointHeadConfig` `hidden_size = 2048` + `dropout: 0.1`, decoupled `HeadScratch` `kv_rows = 65536` vs `query_rows = 64` memory bound `<= 560 MiB` total and `<= 48 MiB` non-KV scratch, odd `offset % 4 == 2` aligned loading).
- `crates/models/qwen4`: `2026-12-19` - `>= 85%` on touched decision/vision paths (`skip_lm_head_repack`, `encode_lm_head_gather` across `Bf16`/`Q4`/`Q5`/`Q6`/`Q8`, `forward_prefill_post_hc_with_tail` exact equivalence vs full forward hidden states, `Qwen4VisionScratchArena` reuse across multiple calls).
- `crates/server`: `2026-12-19` - `>= 90%` on touched SystemOne/API paths (`Limits::max_images` enforcement at `16` and `32`, optional `max_length` / `max_state_tokens` valid/null/invalid `400` cases, unchanged `videos -> 400` and `multipart -> 415`).
- `crates/genie`: `2026-12-19` - `>= 85%` on CLI/planner paths (`--max-images` / `GENIE_MAX_IMAGES` parsing and rejection of `0`/non-numeric values, Qwen4 decision `probe_auto_context_input` accounting for `joint_head.safetensors` while excluding `ple_disk_bytes`).
- `tools/convert`: `2026-12-19` - `>= 90%` on touched Qwen4 Clef adapter/validator/uploader paths (verbatim `joint_head.*` copy, zero `weight_map` leak, `processor_config.json` positive/negative checks, `tiktoken.model -> tokenizer.json` synthesis, repo-derived Clef card naming, `--private` upload args).
- `tools/bench`: `2026-12-19` - `>= 90%` on touched Parquet/SystemOne modules (`CODEC_ZSTD = 6` round-trip and corrupt-frame rejection, `workflow-evals` `(case_id, node_id)` grouping + accuracy/`KL`/`Brier`/`ECE` scoring + paired deltas, mock-server `clef-2` warmup and long-context/multi-image `systemone` runs).

#### Integration tests

- `crates/engine/tests/clef_decision.rs` (extended for synthetic Qwen4 MoE + `JointSchemaHead` fixture, `--features device-tests`):
  - Cold vs 4-track `(QSA KV+Indexer, GDN, PLE, BF16 memory)` cached replay parity (`max_abs_logit_diff <= 1e-4`), including forced BF16 `memory` eviction and SSD `ColdTier` restore without hot `memory`.
  - Suffix visual spans past `schema_offset` not invalidating prefix visual salt; multi-image `--max-images 32` request admission and context-clamped `max_length` / `max_state_tokens` truncation.
  - Concurrent `c = 8` LPM burst and mid-chunk cancellation with zero cache/page leaks; pre-wake `ModelKind::Decision` validation and sleep/wake lifecycle parity.
  - Regression guard verifying shipped `clef-flash` (`qwen3_5`) and generative `qwen4` paths remain 100% green.
- `tools/verify`: `make verify && make verify negative-control` passing on any added or updated Metal kernels.

#### e2e tests

- **Live BF16 Oracle Parity Gate (M5 Max / M2 Ultra):** Compare Genie against `Cloudflare/clef-2`'s `joint_schema_model.py` (`PyTorch` BF16) over deterministic text, `T > 1024` multi-chunk JSON, mixed `noul`/`choice`/`score` schemas, and `qwen4_moe_vision` images (`100.0%` argmax, max prob diff `<= 1e-3`, max logit diff `<= 1e-2`).
- **Staged Hub Download & Dual-Host Anti-Collapse Gate:**
  - M2 Ultra converts & validates `4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic` (`0` findings) and uploads `gpustack/Clef-2-MLX-4bit-dynamic` as `private`.
  - M5 Max downloads `gpustack/Clef-2-MLX-4bit-dynamic` strictly from Hugging Face Hub (no LAN copy) and runs `workflow-evals` (all four `typesafeAI/evalsafe-*` datasets), `typed-decisions`, `safeagents-judge`, and `systemone` (`8K`/`16K`/`32K`, `--max-images 32`, `c = 1`/`4`/`8`).
  - M2 Ultra runs the identical suites on `8bit-dynamic` (reference baseline) and `5bit-dynamic`, verifying all paired delta thresholds and zero NaN/Inf before Stage 2 public release into `gpustack/genie`.

## Alternatives

- **Hardcode `MAX_IMAGES = 32` globally instead of adding `--max-images`:** Rejected because a hardcoded jump changes default request memory bounds for existing deployments and still breaks when future multimodal models support more than 32 images. A `--max-images` (`GENIE_MAX_IMAGES`) parameter keeps default `16` safe while letting operators scale to `32+` aligned with `--context`.
- **Upload all three quantized checkpoints publicly right after conversion before dual-host testing:** Rejected because unverified MoE/PLE `4bit-dynamic` weights risk exposing calibration collapse to public `gpustack/genie` users. Uploading `4bit-dynamic` first as `private` lets M5 Max verify end-to-end Hugging Face Hub download and anti-collapse metrics before public release.
- **Evaluate `clef-2` only on existing `typed-decisions` + `safeagents-judge` without `typesafeAI/evalsafe-*`, or ingest all 41 Decision Index datasets:** Evaluating without `workflow-evals` fails to verify against `Cloudflare/clef-2`'s published model-card benchmarks; ingesting all 41 heterogeneous Decision Index datasets (`110,201` requests) creates high maintenance overhead. Combining all four official `workflow-evals` datasets (`705` cases) with `typed-decisions`, `safeagents-judge`, and `systemone` gives direct model-card traceability plus probability-calibration and speed coverage.
- **Create a separate `POST /v1/clef2` endpoint:** Rejected because `Cloudflare/clef-2`'s `joint_schema_model.py` uses the exact same `POST /v1/systemone` request/response schema as `clef-flash` and TypeSafe Jev.

## Open Questions

None at the specification stage. Exact Metal kernel optimization targets for Qwen4 prefill, `PleGpuSlab` vs async NVMe thresholds on 64 GiB M5 Max, and any `--preserve-sensitive` tier required for `4bit-dynamic` or `5bit-dynamic` will be settled empirically from `GENIE_TRACE_ATTRIBUTION` and dual-host evaluation measurements during build execution.
