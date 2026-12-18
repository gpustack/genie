# Spec: Diffuspace/Clover-35B-A3B-Preview Bring-Up

Status: Shipped
Type: Feature

## Summary

Onboard [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) (`clover_moe`, 35B total / 3B active text-only block-diffusion MoE) into Genie on Apple Silicon. This work reuses Genie's hybrid Gated DeltaNet (GDN), paged full-attention, and 256-expert grouped MoE infrastructure while adding three model-agnostic Metal primitives: bidirectional block short-convolution (`bd_gdn_conv1d`), bidirectional GDN local-memory preview (`bd_gdn_local_memory`), and block-level MoE coreset routing (`moe_block_coreset`). In `genie serve` and `genie generate`, Clover runs through existing OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) endpoints with autoregressive (`width = 1`) and self-speculative (`width = 16`, supporting both exact lossless and entropy-based acceptance) decoding, response-only penalties, continuous batching, and UMA + SSD prefix caching. It also extends `tools/convert` for `4bit-dynamic` / `5bit-dynamic` / `8bit-dynamic` quantization on an Apple M2 Ultra build host, adds Clover's official benchmark datasets (`gpqa-diamond` and `zebralogic` alongside existing `math500`, `humaneval`, and `agentx`) plus a `dllm.cpp` Metal comparison arm to `tools/bench`, verifies zero quality collapse across Apple M5 Max and Apple M2 Ultra, and gates Hugging Face publication to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) on explicit user confirmation.

## Motivation

[`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) (Apache-2.0, `64.58 GiB` BF16, [`arXiv:2611.24636`](https://arxiv.org/abs/2611.24636)) adapts the `Qwen3.6-35B-A3B` hybrid GDN / full-attention MoE backbone (`40` layers = `10 × (3 BD-GDN + 1 Full Attn)`, `hidden_size = 2048`, `256` routed experts top-8 + `1` shared expert, `head_dim = 256`, `kv_heads = 2`, `vocab_size = 248320`, `131,072` context) into a block-diffusion language model. It delivers strong agentic coding and structured reasoning without requiring a separate speculative drafter or external SSD lookup table.

Upstream benchmarks ([`arXiv:2611.24636`](https://arxiv.org/abs/2611.24636) Tables 1–4, evaluated under entropy-based self-speculative decoding) establish clear capability boundaries:

- **Core strengths:**
  - **Agentic coding and tool use:** SWE-bench Verified `73.6%`, Terminal-Bench 2.1 `51.7%`, SWE-Pro `46.5%`, BFCL-v4 `67.9%`, τ³ Overall `65.3%`, GDPval-AA v2 `1091` Elo. These scores outperform `Qwen3.6-35B-A3B` and match Genie's `Qwen4-35B-A3B` (`73.4%` SWE-bench Verified) at a smaller 4-bit footprint (`~20–22 GiB` vs `~30 GiB + 10.7 GiB PLE + 0.75 GiB DFlash2`).
  - **General reasoning and long context:** GPQA Diamond `83.8%`, MMLU-Pro `84.8%`, MATH-500 `96.2%` (`96.8–97.6%` at INT4), ZebraLogic `95.8%`, IFBench `72.3%`, and AA-LCR `72.0%`.
  - **Self-speculative throughput:** Commits `5.0–8.2` tokens per verification round on daily chat and agent replay, beating `Qwen3.6-35B-A3B + DFlash2` on H200 agent replay (`556.6` vs `396.7 tok/s`) without an external draft model.
- **Known weaknesses:**
  - **Hard academic knowledge and competition math:** HLE text-only (`12.8%`) and AIME 2026 (`83.3%`) trail `Qwen3.6-35B-A3B` (`21.2%`, `90.4%`).
  - **Repetition drift on long generations:** Long diffusion outputs can repeat without Clover's response-only penalties (`presence_penalty = 0.9`, `repetition_penalty = 1.05`, `dllm_length_penalty = 10.0`, `dllm_think_end_bias = 10.0`).
  - **Full-model draft cost on low-parallelism tasks:** Because drafting runs the 35B-A3B trunk, single-batch `MATH-500` throughput on H200 trails `DFlash2` (`465.2` vs `604.3 tok/s`).
  - **Text-only preview release:** Vision inputs and the upcoming `Clover-Decision` checkpoint are not included in this release.

Strategic value for Genie on Apple Silicon:
1. Introduces Genie's first diffusion language model and self-speculative decoding runtime on Metal.
2. Tests block-level MoE coreset routing (`moe_block_coreset_top_p = 0.9`) directly against Apple Silicon UMA memory bandwidth limits during 16-token block drafting.
3. Benchmarks Genie's continuous-batching, Metal 4 TensorOps, and prefix-cached runtime head-to-head against [`DiffuSpace/dllm.cpp`](https://github.com/DiffuSpace/dllm.cpp) Metal (which is limited to `concurrency = 1` and `temperature = 0` in self-speculative mode) and Genie's `Qwen4-35B-A3B + DFlash2`.
4. Establishes the exact `BD-GDN` preview primitives needed if `Clover-Decision` later joins `POST /v1/systemone`.

Codebase inspection identified six concrete gaps in Genie today:
1. **No `clover_moe` crate or config/weight loader:** `crates/models/qwen3_5` handles dense `qwen3_5` only, and `crates/models/qwen4` targets `qwen4_moe` (mHC + PLE + block-sparse QSA). In addition, `Diffuspace/Clover-35B-A3B-Preview` has unaligned shards (`data_base % 16 == 8` on `bd_gdn_conv_right_weight.safetensors` and `model-00001-of-00026.safetensors`), requiring aligned memory-load fallback.
2. **Missing `BD-GDN` preview and block coreset Metal kernels:** [nn_gdn.metal](../crates/metal/kernels/nn_gdn.metal) supports causal GDN only, and [nn_moe_grouped.metal](../crates/metal/kernels/nn_moe_grouped.metal) lacks block-level cumulative routing-mass coreset masking (`top_p = 0.9`).
3. **No self-speculative draft/verify/rollback loop:** Existing `crates/spec` and `crates/engine` speculative loops assume an external drafter (`DFlash2` / `DFly2`) rather than same-weight masked-block preview followed by causal verification, entropy acceptance (`p(d) >= min(0.9, 0.6 * exp(-H))`), and recurrent + paged-KV rollback.
4. **No Clover response-only penalty state:** Existing `crates/sampling` lacks Clover's committed-response-only penalty snapshot (applied at `temperature = 0` as well as `T > 0`) and linear ramp biases for `</think>` (`start = 4096, window = 4096, bias = 10.0`) and stop tokens (`start = 8192, window = 8192, bias = 10.0`).
5. **No `clover_moe` converter manifest or adapter:** [tools/convert/cli.py](../tools/convert/cli.py) has no manifest preserving Clover's `conv_right_weight`, `bd_softmax_*` scalars, and sensitive trunk projections across `q4-dynamic` / `q5-dynamic` / `q8-dynamic`.
6. **Missing Clover official eval suites and `dllm.cpp` arm in `tools/bench`:** [eval_suite.py](../tools/bench/bench/eval_suite.py) includes `math500` and `humaneval` but lacks `gpqa-diamond` and `zebralogic`, and [engines.py](../tools/bench/bench/engines.py) lacks a `dllm.cpp` Metal engine arm.

### Goals

1. **Exact `clover_moe` runtime on Apple8 and Apple10 Metal:** Load raw BF16 [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) and Genie-converted MLX dynamic checkpoints (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`), handle misaligned safetensors shards (`data_base % 16 != 0`) safely via aligned copy fallback, detect zero-centered vs pre-sanitized RMSNorm weights automatically, and achieve `100.0%` greedy token parity against the upstream PyTorch reference in both `AR` (`width = 1`) and `Self-Speculative (exact, e = 8)` modes.
2. **Model-agnostic diffusion Metal primitives with blast-radius isolation:** Add `bd_gdn_conv1d`, `bd_gdn_local_memory`, and `moe_block_coreset` to `crates/metal` without regressing shipped models, register all kernels in [metallib.rs](../crates/metal/src/metallib.rs) and [attribution.rs](../crates/metal/src/attribution.rs), and cover every new kernel with deterministic `make verify` + `--negative-control` suites.
3. **Production serving with zero new HTTP endpoints:** Serve `clover_moe` as `ModelKind::Generation` across `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/messages/count_tokens` (including thinking mode, tool calling, SSE streaming, continuous batching, UMA + SSD cold-tier prefix caching, NVMe MoE streaming when UMA is tight, and `genie plan` / `genie attach` / `genie detach`).
4. **High-speed self-speculative decoding and performance maximization:** Implement `AR` (`width = 1`) and `Self-Speculative` (`width = 16`, `coreset top_p = 0.9`, both `exact` and `entropy` acceptance with `e = 8` default verifier experts and optional `e = 6` fast knob) with GPU-resident token selection, clean GDN/KV checkpoint rollback, Clover response-only penalties, and attribution-guided Apple8/Apple10 Metal optimization (`GENIE_TRACE_ATTRIBUTION`).
5. **Quantization and dual-host anti-collapse verification:**
   - Extend `tools/convert` to quantize `Diffuspace/Clover-35B-A3B-Preview` on an Apple M2 Ultra high-UMA host into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints (`0` validation findings).
   - Add commit-pinned, SHA-256-verified `gpqa-diamond` and `zebralogic` eval suites (alongside existing `math500`, `humaneval`, and `agentx`) and a `dllm.cpp` Metal comparison arm to `tools/bench`.
   - Verify `4bit-dynamic` and `5bit-dynamic` on Apple M5 Max and `5bit-dynamic` and `8bit-dynamic` on Apple M2 Ultra against `8bit-dynamic` using paired `item_id` deltas, checking zero quality collapse, zero repetition-collapse spikes, and optimal decode throughput.
6. **User-gated Hugging Face publication:** Upload validated `gpustack/Clover-35B-A3B-Preview-MLX-{4,5,8}bit-dynamic` checkpoints and register them in [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) via `HF_TOKEN` only after all tests pass and the user gives explicit confirmation.

### Non-Goals

- Serving iterative out-of-order `LowConfidence` (`block_size = 32`) block denoising in `genie serve`'s continuous-batching scheduler (keep only a lightweight unit/parity test path to cross-check HF `modeling_clover_moe.py`).
- Adding new HTTP API endpoints or breaking existing OpenAI / Anthropic request or response contracts.
- Onboarding `Zyphra/ZAYA1.5-8B-Diffusion` in this spec (tracked separately if requested later).
- Implementing `Clover-Decision` joint `POST /v1/systemone` execution before DiffuSpace releases its checkpoint weights.
- Implementing vision inputs (`Clover-35B-A3B-Preview` is text-only).
- Baking Docker-based external agent harnesses (`SWE-bench Verified`, `Terminal-Bench 2.1`, `IFBench`, `LiveCodeBench v6`) into `tools/bench`.
- Training, fine-tuning, or modifying upstream Clover weights beyond `tools/convert` quantization and MLX sanitization.
- Uploading any checkpoint to Hugging Face or editing [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) before testing completes and the user confirms.
- Committing weights, datasets, credentials, hostnames, IP addresses, or local test reports into Git.

## Proposal

Deliver the bring-up through Genie's 8-phase model bring-up runbook: reuse `crates/metal` linear, paged-attention, GDN, and grouped-MoE primitives; add model-agnostic `BD-GDN` preview and block-coreset kernels in `crates/metal`; implement a dedicated `crates/models/clover` crate with clean causal/preview execution, aligned shard loading, and response-only penalties; wire a continuous-batching `CloverResident` with self-speculative decoding, GPU rollback, and UMA + SSD prefix caching into `crates/engine`, `crates/server`, and `crates/genie`; extend `tools/convert`, `tools/verify`, and `tools/bench`; and run M2 Ultra quantization plus dual-host M5 Max / M2 Ultra anti-collapse and speed validation before requesting upload approval.

### User Stories

#### Story 1
As a Genie user, I want to run `Diffuspace/Clover-35B-A3B-Preview` (raw BF16 or MLX dynamic checkpoints) with `genie serve`, `genie generate`, and `genie plan` at lossless `AR` and exact self-speculative parity, so that I can use a block-diffusion LLM locally with zero manual setup.

#### Story 2
As a Claude Code, Codex, or Pi user, I want Clover to work through Genie's existing `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` endpoints with thinking mode, tool calls, and smooth SSE streaming, so that no client changes or new API endpoints are required.

#### Story 3
As a local Apple Silicon user, I want Genie to combine Metal 3/4 `BD-GDN` kernels, block coreset MoE routing, GPU self-speculative verification and rollback, continuous batching, and UMA + SSD prefix caching, so that Clover reaches maximum throughput on M5 Max and M2 Ultra and competes directly against `dllm.cpp` Metal and `Qwen4-35B-A3B + DFlash2`.

#### Story 4
As a model maintainer, I want `tools/convert` to quantize Clover on an Apple M2 Ultra host into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints, and `tools/bench` to evaluate `4bit`/`5bit` on M5 Max and `5bit`/`8bit` on M2 Ultra across Clover's official datasets (`math500`, `gpqa-diamond`, `zebralogic`, plus `humaneval` and `agentx`), so that I can confirm zero quality collapse and optimal speed.

#### Story 5
As a repository maintainer, I want Hugging Face upload and [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) collection registration via `HF_TOKEN` to wait until all dual-host tests pass and I explicitly confirm publication, so that unverified or collapsed checkpoints are never published.

### Core Features & Acceptance Criteria

1. **Clover Configuration, Alignment-Safe Weight Loader, and Norm Detection (`crates/models/clover`)**
   - Parse `config.json` (`model_type = "clover_moe"`, `architectures = ["CloverMoeModelLM"]`) and `generation_config.json` with strict bounds checks (`block_size` divides `32`, `0 <= threshold <= 1`, valid `moe_block_coreset_top_p`, finite non-negative penalty ramps, valid `mask_token_id` and `dllm_think_end_token_id`).
   - Support mixed-precision checkpoints (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, `F32`) and handle unaligned safetensors shards (`data_base % 16 != 0`, observed on raw Clover shards) via `F_NOCACHE` `pread` aligned memory-load fallback with a `genie: warning:` log and zero double-residency. Include a synthetic `data_base % 16 == 8` regression test.
   - Detect zero-centered `(1 + w)` vs pre-sanitized one-centered `w` RMSNorm conventions structurally (preserving non-zero-centered GDN output `norm.weight`) with load-time mean sanity warnings and tests covering both layouts.
   - Keep `crates/models/clover` `#![forbid(unsafe_code)]` outside a minimal vetted `mmap` helper if needed.

2. **Model-Agnostic Diffusion Primitives in `crates/metal` and `tools/verify`**
   - Implement three shape-parameterized Metal primitives following Genie's naming grammar (zero model brand names in `crates/metal`):
     - Bidirectional depthwise block short-convolution (`causal` left kernel width `W = 4` + independent right kernel width `W - 1 = 3` restricted to valid in-block successors + `SiLU`, read-only over committed conv history).
     - Bidirectional GDN block-local softmax preview (`L2`-normalized `Q/K`, `scale * (S_b q_hat)` history readout competing in one softmax with `N_b` local values via per-head `logit_scale`, `history_bias`, and `history_c * log(N_b / 32.0)`, read-only over committed FP32 SSM state `S_b`).
     - Block-level MoE coreset masking (aggregate per-token top-`k` softmax probabilities across valid block tokens, retain minimal expert prefix covering cumulative mass `top_p`, mask excluded router logits to `-inf` before final top-`k` selection).
   - Keep Metal 3 shaders in `genie.metallib` and any Apple10+ Metal 4 `mpp::tensor_ops` shaders isolated in `*_tensor.metal` + `*_tensor.tensor` (`genie-tensor.metallib`), verified with `make build metallib`.
   - Register every new kernel in [metallib.rs](../crates/metal/src/metallib.rs), [nn.rs](../crates/metal/src/nn.rs) (`wrapper_fallbacks`), and [attribution.rs](../crates/metal/src/attribution.rs).
   - Add deterministic GPU correctness tests vs FP64/FP32 CPU references and `--negative-control` tests in `tools/verify`; confirm zero regressions on existing `make verify` suites.

3. **Exact Forward Parity, Self-Speculative Decoding, and Response-Only Penalties**
   - **Phase 3 Parity Gate:** Achieve `100.0%` greedy token agreement (`temperature = 0`, penalties off and penalties on) against the upstream PyTorch `modeling_clover_moe.py` oracle on short, multi-turn, and thinking prompts for `AR` (`width = 1`), single-step `BD-GDN` preview + `coreset` hidden states, and a lightweight test-only `LowConfidence` verification check.
   - **Self-Speculative Loop (`width = 16` default: 1 pending token + 15 mask proposals):**
     - **Draft pass (`preview = true`):** Run `BD-GDN` preview + non-causal block full-attention + `coreset (top_p = 0.9)` without mutating clean GDN/conv/KV state.
     - **Verify pass (`preview = false`):** Run causal GDN + causal full-attention over `[pending, d_1..d_{w-1}]` using `e = 8` verifier experts by default (with an explicit opt-in override for `e = 6` performance exploration).
     - **Acceptance policies:** Support `entropy` acceptance (`p(d) >= min(0.9, 0.6 * exp(-H))`, default for `genie serve` to match Clover's official benchmark recipe) and `exact` acceptance (`d == argmax p` for greedy or standard lossless speculative rejection sampling for `T > 0`). Verify `100.0%` greedy parity between `AR` and `Self-Speculative (exact, e = 8)` across single-stream and concurrent lanes.
     - **Clean rollback:** Retain committed KV pages, GDN recurrent state, and conv lag state exactly through the accepted prefix (`0..=k`), discarding rejected suffix states cleanly with zero state leak.
   - **Clover Response-Only Penalties:** Maintain per-request committed response token counts (never counting prompt tokens, uncommitted block tokens, or rejected drafts). Apply `frequency_penalty`, `presence_penalty`, `repetition_penalty`, `dllm_length_penalty` (linear ramp over `start/window`), and `dllm_think_end_bias` (linear ramp targeting `</think>`, suppressed once `</think>` is committed or thinking is disabled) in exact upstream FP32 order at both `temperature = 0` and `temperature > 0`.

4. **Continuous Batching, Prefix Cache + SSD Cold Tier, Streaming MoE, and Existing HTTP API Compatibility**
   - Wire `CloverResident` into `crates/engine` with `ModelKind::Generation`, EWMA chunked prefill, LPM scheduling, continuous batching (`--concurrency 1..=8`), `KvPagePool` (`bf16` default, `int8` optional), GDN/conv periodic + turn-boundary checkpoints, and default-on SSD `ColdTier` (`NamespaceDigest`-scoped, `--no-prefix-cache-cold`, `--prefix-cache-disk-quota`, clean `Drop` flush, hot-eviction + restart parity).
   - Wire UMA-aware `genie plan`, `genie serve`, `genie start`, `genie attach`, `genie detach`, `genie generate`, and automatic NVMe MoE expert streaming when routed expert bytes exceed UMA headroom.
   - Expose Clover through existing `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/messages/count_tokens` with Qwen3.5/3.6-derived `<think>` thinking and tool-call parsing. Map self-speculative controls (`--no-speculative` for `AR`, `--speculative-max-proposals` / width, acceptance policy, verifier expert count, and penalty ramps) to CLI flags, `GENIE_*` env vars, and `generation_config.json` defaults without adding new HTTP routes.

5. **Converter (`tools/convert`) and Dual-Host Quantization Pipeline**
   - Add `tools/convert/manifest_clover.toml` and `clover_moe` adapter supporting `q4-dynamic`, `q5-dynamic`, `q6-dynamic`, and `q8-dynamic` plus `--preserve-sensitive <gates|sensitive|trunk|non-expert>`.
   - Preserve `conv_right_weight`, `bd_softmax_logit_scale`, `bd_softmax_history_bias`, `bd_softmax_history_c`, router gates, shared expert gates, and norms in full precision (`BF16`/`F32`).
   - Emit clean standalone `tokenizer.json` + `chat_template.jinja` + `generation_config.json` + portable `README.md` (`base_model: Diffuspace/Clover-35B-A3B-Preview`, `base_model_relation: quantized`, Apache-2.0, zero host paths or secrets) and pass `tools/convert validate` with `0` findings.
   - Quantize `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` on the Apple M2 Ultra build host.

6. **Clover Official Eval Suites, `dllm.cpp` Comparison, Attribution Optimization, and User-Gated Upload**
   - Add commit-pinned, SHA-256-verified `gpqa-diamond` and `zebralogic` eval suites to [eval_suite.py](../tools/bench/bench/eval_suite.py) (alongside existing `math500`, `humaneval`, and `agentx`) and register `clover-35b-a3b` in [config.py](../tools/bench/bench/config.py).
   - Add a `dllm.cpp` Metal engine arm to `tools/bench` for fair head-to-head decode/prefill/TTFT comparison on Apple Silicon.
   - Run `GENIE_TRACE_ATTRIBUTION=kernel:<path>` on both Apple M5 Max (Apple10) and Apple M2 Ultra (Apple8) across `c = 1` self-speculative decode, `c = 4` concurrent decode, and `>= 1K` prefill; eliminate verified `SLOW PATH` / bandwidth / dispatch bottlenecks using hardware-derived sizing (no magic-constant tuning).
   - **Anti-Collapse Gate:** Evaluate `4bit-dynamic` and `5bit-dynamic` on Apple M5 Max and `5bit-dynamic` and `8bit-dynamic` on Apple M2 Ultra across `math500`, `gpqa-diamond`, `zebralogic`, and `humaneval`. Compare paired `item_id` accuracy deltas, `repetition_collapse_count`, and `truncated_thinking_count` against M2 Ultra `8bit-dynamic`. If `4bit-dynamic` or `5bit-dynamic` shows degradation or repetition collapse, run `--preserve-sensitive` A/B sweeps until quality stabilizes.
   - **User-Gated Publication:** Present full dual-host quality and speed reports to the user and wait for explicit approval before uploading checkpoints to Hugging Face and adding them to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) via `HF_TOKEN`.

### Notes / Constraints / Caveats

- **Architecture reuse and blast-radius isolation:** Keep `crates/metal` strictly model-agnostic and shape-parameterized; never mutate tuned dispatch cutoffs for shipped models (`qwen3_5`, `qwen4`, `inkling2`, `hy4_flash`, `minicpm5`, `clef-flash`). Isolate Clover-specific config, weights, penalties, and loop orchestration inside `crates/models/clover`.
- **Compiler-derived Metal parameter layouts:** Mirror every Metal constant-buffer struct with a 1:1 `#[repr(C)]` Rust struct sized via `std::mem::size_of::<T>()` and verify new bindings under `MTL_DEBUG_LAYER=1`.
- **Naming conventions:** Follow `AGENTS.md` naming rules across all Rust identifiers and Metal kernels (`_r<rows>` for row counts `1..15`, `_m<tile>` only for matrix tiles `>= 16`; no model brand names in `crates/metal`).
- **Entropy vs exact disclosure:** Always label `entropy` vs `exact` acceptance, `e = 8` vs `e = 6` verifier experts, and penalty settings explicitly in benchmark tables and reports.
- **No magic-constant tuning:** Every threshold, batch cutoff, or coreset/verify knob must map to Clover's documented mathematical contract or measured hardware Roofline geometry.
- **Documentation alignment:** Update [docs/serve.md](../docs/serve.md), [docs/convert.md](../docs/convert.md), [docs/bench.md](../docs/bench.md), `tools/convert/README.md`, `tools/bench/README.md`, and `.agents/skills/genie-metal-kernels-overview/` in the same change as code edits.

### Boundaries

- **Always:**
  - Verify `100.0%` greedy `M = 1` (`AR`) and `Self-Speculative (exact, e = 8)` parity before optimizing or fusing kernels.
  - Run `make build metallib`, `make lint`, `make test`, and `make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` before shipping.
  - Keep CPU, mock, GPU, and benchmark evidence strictly distinct, and verify `tools/convert validate` returns `0` findings before benchmarking or uploading.
  - Use paired `item_id` deltas against M2 Ultra `8bit-dynamic` to gate quantized checkpoints.
- **Ask first:**
  - Before uploading any quantized checkpoint to Hugging Face Hub or modifying [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).
  - Before changing any default serving policy away from `Self-Speculative (entropy, width = 16, e = 8, coreset top_p = 0.9)` (for example, lowering default verifier experts to `e = 6` if speed vs accuracy trade-offs warrant review).
  - Before adding new workspace dependencies or altering existing shipped models' dispatch tables.
- **Never:**
  - Upload checkpoints, publish model cards, or edit Hugging Face collections before dual-host testing finishes and the user approves.
  - Commit model weights, datasets, `HF_TOKEN`, hostnames, IP addresses, usernames, timestamps, or local scratch paths into Git.
  - Silently fall back to unoptimized scalar paths on `Q5G64` / `Q6G64` / `Q8G64` dynamic checkpoints without explicit `// SLOW PATH (...):` annotations and attribution audits.
  - Expose unverified `LowConfidence` out-of-order streaming inside `genie serve`'s production scheduler in v1.

### Risks and Mitigations

- **High UMA MoE bandwidth during 16-token block draft/verify →** Implement GPU-native `moe_block_coreset` (`top_p = 0.9`), reuse grouped MoE bucketed GEMM (`nn_moe_grouped` + Metal 4 TensorOps), stream-repack `Q5`/`Q6`/`Q8` weights cleanly, and profile draft vs verify bandwidth split via `GENIE_TRACE_ATTRIBUTION` on both M5 Max and M2 Ultra.
- **Misapplied `1/sqrt(d_k)` scaling in `BD-GDN` local preview softmax →** Apply `1/sqrt(d_k)` strictly to the historical readout `r_j = S_b q_hat / sqrt(d_k)` while scaling intra-block logits solely by learned `logit_scale[h]`; lock behavior with `tools/verify` FP64 checks (T1) and layer-by-layer PyTorch parity (T5).
- **Quantization-induced repetition collapse or accuracy drop at 4-bit/5-bit →** Keep `conv_right_weight`, `bd_softmax_*`, router gates, shared-expert gates, and norms in full precision; evaluate `math500`, `gpqa-diamond`, `zebralogic`, and `humaneval` against M2 Ultra `8bit-dynamic`; apply `--preserve-sensitive` A/B sweeps if any collapse appears.
- **Misaligned safetensors shards causing zero-copy Metal failures or double-residency →** Detect per-shard and per-tensor alignment at load time, fall back cleanly to `F_NOCACHE` `pread` aligned Metal allocations, drop temporary mappings, and lock behavior with a synthetic `data_base % 16 == 8` test.
- **GDN / conv / KV rollback bugs or redundant 60 MiB state copies between verify and next draft →** Keep `BD-GDN` preview strictly read-only over committed states, run causal verify via `gdn_step_tree_deferred_w16` without mutating clean state, commit only the accepted contiguous `0..=k` prefix at the start of the next draft command buffer (and flush before turn end or prefix-cache snapshots), reuse `attention_paged_tree` (`anc_masks = 0xFFFF` for preview, causal mask for verify) + `kv_compact_tree_paged` for KV rollback, never persist unverified draft pages to `RadixCache` / `ColdTier`, and assert `100.0%` greedy parity between cold `AR`, exact self-speculative, and prefix-cache replay.
- **Upstream `-Preview` format drift →** Keep Clover-specific config and weight layout parsing isolated in `crates/models/clover`, with strict schema validation and clear error messages on unexpected tensor shapes or missing parameters.

## Design Details

### Commands

**Execution Environments (confirmed):**
- **Local host — Apple M5 Max (64 GiB UMA, macOS 26.6+, Apple10 / Metal 4):** Rust workspace builds, `make build metallib`, `make lint`, `make test`, `make verify`, PyTorch BF16 oracle parity, `GENIE_TRACE_ATTRIBUTION` Apple10 profiling, and `tools/bench` verification of `4bit-dynamic` and `5bit-dynamic` (plus `dllm.cpp` Metal comparison).
- **Remote build/eval host — Apple M2 Ultra (192 GiB UMA, macOS 27+, Apple8 / Metal 3, accessed via SSH):** `tools/convert` (`4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic` from `Diffuspace/Clover-35B-A3B-Preview`), `tools/bench` verification of `5bit-dynamic` and the `8bit-dynamic` reference baseline, Apple8 attribution profiling, and user-gated `tools/convert upload` (`HF_TOKEN`).

```sh
# Local (Apple M5 Max): rebuild dual-tier Metal libraries and validate function manifests
make build metallib

# Local (Apple M5 Max): formatting, clippy, metallib freshness, and spec gates
make lint
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python3 hack/lib/verify-specs.py

# Local (Apple M5 Max): workspace Rust, converter, harness, and Metal GPU verification gates
make test
make test convert
make test harness
make verify
make verify negative-control
make verify roofline
make verify roofline-negative-control

# Remote (Apple M2 Ultra via SSH): quantize and validate 4/5/8-bit dynamic checkpoints
python3 tools/convert/cli.py convert \
  --source Diffuspace/Clover-35B-A3B-Preview \
  --source-repo Diffuspace/Clover-35B-A3B-Preview \
  --preset <q4-dynamic|q5-dynamic|q8-dynamic> \
  --out <out-dir>
python3 tools/convert/cli.py validate --out <out-dir>

# Local (M5 Max: 4bit/5bit) and Remote (M2 Ultra: 5bit/8bit): serve, eval, and dllm.cpp comparison
genie plan --model <checkpoint-dir>
genie serve --model <checkpoint-dir> --port 8000
python3 tools/bench/run.py \
  --model clover-35b-a3b \
  --engines genie,dllm.cpp \
  --model-dir genie=<checkpoint-dir> \
  --suites prefill,decode,cached,concurrent,multiturn,math500,gpqa-diamond,zebralogic,humaneval

# Remote (Apple M2 Ultra via SSH): upload ONLY after dual-host tests pass and explicit user approval
python3 tools/convert/cli.py upload \
  --out <out-dir> \
  --upload-repo gpustack/Clover-35B-A3B-Preview-MLX-<4|5|8>bit-dynamic \
  --upload-collection gpustack/genie
```

### Project Structure

```text
crates/
├── metal/
│   ├── kernels/
│   │   ├── nn_gdn.metal                # Extend with model-agnostic BD-GDN conv + local-memory preview kernels
│   │   ├── nn_moe_grouped.metal        # Extend with model-agnostic block coreset routing mask kernel
│   │   └── ...                         # Dual-tier *_tensor.{metal,family,tensor} for Apple10+ TensorOps if needed
│   └── src/
│       ├── metallib.rs                 # Register new Metal 3 / Metal 4 kernel symbols
│       ├── attribution.rs              # Register new kernels under true KernelFamily
│       └── nn.rs                       # Encoder wrappers & wrapper_fallbacks
├── models/
│   └── clover/                         # New model crate (#![forbid(unsafe_code)] outside vetted mmap helper)
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs
│           ├── config.rs               # CloverMoeConfig, generation_config & penalty validation
│           ├── weights.rs              # Mixed-precision & alignment-safe safetensors loader
│           ├── penalty.rs              # CloverPenaltyState (response-only penalties + length/think-end ramps)
│           ├── model.rs                # Causal AR, BD-GDN preview, coreset MoE, self-speculative verify/rollback
│           └── prefix.rs               # Prefix cache checkpoint & SSD ColdTier codec
├── engine/
│   └── src/
│       ├── clover_resident.rs          # Continuous batching, self-speculative loop, LPM & ColdTier wiring
│       └── startup_log.rs              # Unified startup telemetry
├── server/
│   └── src/                            # Reuse existing OpenAI/Anthropic endpoints & Qwen3.5/3.6 chat/tool parsers
└── genie/
    └── src/
        ├── main.rs                     # clover_moe auto-detection & CLI/env self-speculative flags
        └── planner.rs                  # UMA planning & MoE streaming budget for clover_moe
tools/
├── verify/src/                         # Deterministic Metal verification + negative controls for new primitives
├── convert/
│   ├── manifest_clover.toml            # Dynamic quantization rules preserving BD-GDN & sensitive weights
│   └── convert/models/clover.py        # Clover converter adapter & validator hooks
└── bench/bench/
    ├── config.py                       # clover-35b-a3b model catalog entry
    ├── engines.py                      # dllm.cpp Metal engine arm
    └── eval_suite.py                   # Commit-pinned SHA-256 gpqa-diamond & zebralogic suites
```

### Code Style

Follow `AGENTS.md` Rust and Metal conventions: `#![forbid(unsafe_code)]` by default, typed `<Subject>Error` enums, American English identifiers, no `UPPER2+` acronyms, compiler-derived `#[repr(C)]` Metal constant structs, and strict schema validation at module boundaries. Example from [crates/models/qwen4/src/config.rs](../crates/models/qwen4/src/config.rs):

```rust
#![forbid(unsafe_code)]

/// Validation and parsing errors for Qwen4 configuration files.
#[derive(Debug)]
pub enum Qwen4ConfigError {
    /// Failed reading a configuration file from disk.
    Io {
        path: String,
        source: std::io::Error,
    },
    /// Failed deserializing configuration JSON.
    Parse { path: String, reason: String },
    /// Required configuration field was absent or null.
    MissingField { field: String },
    /// Field value violated an architectural or numerical invariant.
    Invalid { field: String, reason: String },
}
```

### Implementation Plan

- [x] **T1 · Model-agnostic `BD-GDN` preview, `moe_block_coreset`, and Clover GPU verify/penalty Metal primitives + `tools/verify` gate**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_gdn.metal`, `crates/metal/kernels/nn_moe_grouped.metal`, `crates/metal/kernels/sampling.metal`, `crates/metal/src/nn.rs`, `crates/metal/src/nn/bd_gdn.rs`, `crates/metal/src/nn/response_verify.rs`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `tools/verify/src/**`, `tools/verify/tests/test_tool_entries.rs`
      Gate: review
      Acceptance: Add `bd_gdn_conv1d_silu_f32` (causal width-4 + right width-3 + SiLU, read-only over conv history), `bd_gdn_local_memory_f32` (`scale * S_b q_hat` history bucket competing with `logit_scale * (q_hat . k_hat)` local softmax + `history_bias + history_c * log(N_b / 32)`), `moe_block_coreset_mask_f32` (cumulative top-k routing-mass `top_p` coreset mask feeding existing `nn_moe_grouped` unchanged), and width-16 GPU response-penalty / entropy-acceptance (`p(d) >= min(0.9, 0.6 * exp(-H))`) helpers; register all symbols in `metallib.rs`, `nn.rs` (`wrapper_fallbacks`), and `attribution.rs`; rebuild dual-tier metallibs with zero warnings; add FP64/FP32 correctness + `--negative-control` suites in `tools/verify` (including `attention_paged_tree` / `attention_multirow_paged_tree` bidirectional `anc_masks = 0xFFFF` parity).
      Verify: `make build metallib && cargo test -p metal && make verify && make verify negative-control`

- [x] **T2 · `tools/convert`: `clover_moe` manifest, adapter, split-halves/norm handling, validator, and model card**
      Blocked by: None
      Owns: `tools/convert/**`
      Acceptance: Add `tools/convert/manifest_clover.toml` and `tools/convert/convert/models/clover.py` supporting `q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`, and `--preserve-sensitive <gates|sensitive|trunk|non-expert>`; preserve `conv_right_weight`, `bd_softmax_*`, router gates, shared-expert gates, and norms in full precision; handle split-halves `[256, 2*I, H]` `experts.gate_up_proj` and zero-centered RMSNorm sanitization cleanly; add positive/negative `validate.py` checks (`0` findings on valid output) and portable Clover model card rendering (`base_model: Diffuspace/Clover-35B-A3B-Preview`, `base_model_relation: quantized`, Apache-2.0, zero host paths/secrets).
      Verify: `make test convert`

- [x] **T3 · `tools/bench`: `clover-35b-a3b` catalog, `gpqa-diamond` & `zebralogic` Parquet eval suites, and `dllm.cpp` Metal arm**
      Blocked by: None
      Owns: `tools/bench/**`
      Acceptance: Register `clover-35b-a3b` in `config.py`; add commit-pinned, SHA-256-verified `gpqa-diamond` (`fingertap/GPQA-Diamond`) and `zebralogic` (`WildEval/ZebraLogic` `grid_mode` with gold solutions) via `parquet_stdlib.py` with paired `item_id` deltas, `repetition_collapse`, and `truncated_thinking` tracking; add a `dllm.cpp` Metal engine arm in `engines.py` / `runner.py` with explicit decoding-policy labeling (`entropy` vs `exact`, `e = 8` vs `e = 6`, penalties); add unit tests for graders, manifest loading, and mock server flows.
      Verify: `make test harness`

- [x] **T4 · Standalone `crates/models/clover` config, alignment-safe weight loader, norm detector, and `CloverPenaltyState`**
      Blocked by: None
      Owns: `Cargo.toml`, `crates/models/clover/Cargo.toml`, `crates/models/clover/src/lib.rs`, `crates/models/clover/src/config.rs`, `crates/models/clover/src/mmap.rs`, `crates/models/clover/src/weights.rs`, `crates/models/clover/src/penalty.rs`, `crates/models/clover/tests/config_weights_penalty.rs`
      Acceptance: Create workspace crate `crates/models/clover` (`#![forbid(unsafe_code)]` outside minimal vetted `mmap.rs`); parse and strictly validate `config.json` (`clover_moe`) and `generation_config.json`; implement mixed-precision (`Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`/`BF16`/`F32`) and alignment-safe safetensors loader with `F_NOCACHE` `pread` aligned fallback + `genie: warning:` on `data_base % 16 != 0` (covered by synthetic `mod 16 == 8` test, zero double-residency); detect zero-centered `(1 + w)` vs one-centered RMSNorms structurally (preserving non-zero-centered GDN output `norm.weight`) with mean sanity warnings; implement `CloverPenaltyState` matching upstream `sampling_clover_moe.py` FP32 order verbatim.
      Verify: `cargo test -p clover --test config_weights_penalty`

- [x] **T5 · `crates/models/clover` forward pass (`AR`, `BD-GDN` preview, `Self-Speculative` verify/rollback, prefix codec) & PyTorch Oracle Parity Gate**
      Blocked by: T1, T4
      Owns: `crates/models/clover/src/model.rs`, `crates/models/clover/src/prefix.rs`, `crates/models/clover/src/reference.rs`, `crates/models/clover/tests/parity.rs`
      Gate: review
      Acceptance: Implement exact `M = 1` causal `AR`, chunked prefill (`LogitMode::LastRowPerLane`, WY GDN prefill, grouped MoE bucketed GEMM), `BD-GDN` preview (`preview = true`, `attention_paged_tree` with `anc_masks = 0xFFFF`, `moe_block_coreset`), causal verify (`width = 16`, `gdn_step_tree_deferred_w16`, causal `attention_paged_tree`, contiguous `0..=k` deferred commit at next draft start with flush before checkpointing), `exact` & `entropy` acceptance (`e = 8` default + opt-in `e = 6`), NVMe `MoeSlotPool` streaming, and versioned `prefix.rs` codec. Pass PyTorch `modeling_clover_moe.py` parity gate (`100.0%` greedy `AR`, single-step `BD-GDN` + `coreset` hidden-state parity, test-only `LowConfidence` verification check, and `100.0%` greedy match across `AR`, `Self-Speculative (exact, e = 8)`, chunked prefill, streamed MoE, and prefix-cache replay).
      Verify: `cargo test -p clover`

- [x] **T6 · `CloverResident` continuous batching, UMA + SSD Cold Tier prefix cache, existing HTTP API wiring, and `genie` CLI/Planner integration**
      Blocked by: T5
      Owns: `Cargo.lock`, `crates/engine/Cargo.toml`, `crates/engine/src/clover_resident.rs`, `crates/engine/src/config.rs`, `crates/engine/src/engine.rs`, `crates/engine/src/lib.rs`, `crates/engine/src/startup_log.rs`, `crates/engine/tests/clover_engine.rs`, `crates/genie/Cargo.toml`, `crates/genie/src/adapter.rs`, `crates/genie/src/hub.rs`, `crates/genie/src/main.rs`, `crates/genie/src/models.rs`, `crates/genie/src/planner.rs`, `crates/genie/tests/clover_cli.rs`
      Gate: review
      Acceptance: Implement `CloverResident` (`ModelKind::Generation`, EWMA chunked prefill, LPM scheduling, `--concurrency 1..=8` continuous batching with self-speculative multi-lane verify, `KvPagePool` `bf16`/`int8`, periodic + turn-boundary GDN/conv checkpoints, default-on `NamespaceDigest`-scoped SSD `ColdTier` with clean `Drop` flush, hot-eviction restore parity, corrupt-record fail-open, and restart recovery); reuse existing OpenAI/Anthropic endpoints and `OutputFormat::QwenXml` `<think>` / `<tool_call>` parsers with zero new HTTP routes; wire `clover_moe` auto-detection, UMA-aware `genie plan`, `serve`/`start`/`attach`/`detach`/`generate`, and self-speculative CLI/env controls.
      Verify: `cargo test -p engine -p server -p genie`

- [x] **T7 · M2 Ultra quantization (`4bit`/`5bit`/`8bit-dynamic`), dual-host anti-collapse eval (`M5 Max` & `M2 Ultra`), and `GENIE_TRACE_ATTRIBUTION` optimization**
      Blocked by: T2, T3, T6
      Owns: `crates/metal/kernels/**`, `crates/models/clover/src/**`, `crates/engine/src/clover_resident.rs`, `.agents/skills/genie-metal-kernels-overview/**`
      Gate: review
      Acceptance: Quantize `Diffuspace/Clover-35B-A3B-Preview` on Apple M2 Ultra into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints (`0` validation findings); evaluate `math500`, `gpqa-diamond`, `zebralogic`, and `humaneval` on Apple M5 Max (`4bit`, `5bit`) and Apple M2 Ultra (`5bit`, `8bit` baseline) with paired `item_id` deltas, `repetition_collapse_count`, and `truncated_thinking_count` (running `--preserve-sensitive` A/B sweeps if collapse appears); profile with `GENIE_TRACE_ATTRIBUTION=kernel:<path>` across `c = 1` self-speculative decode, `c = 4` concurrent decode, and `>= 1K` prefill on both chips, optimize verified bottlenecks without magic-constant tuning, benchmark head-to-head against `dllm.cpp` Metal and `Qwen4-35B-A3B + DFlash2`, and back-propagate verified findings into `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `make build metallib && make verify && make verify negative-control && python3 tools/bench/run.py --model clover-35b-a3b --engines genie,dllm.cpp --suites prefill,decode,cached,concurrent,multiturn,math500,gpqa-diamond,zebralogic,humaneval`

- [x] **T8 · Documentation alignment, full CI/verify gates, and user-gated Hugging Face publication**
      Blocked by: T7
      Owns: `README.md`, `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, `tools/bench/README.md`
      Gate: review
      Acceptance: Update all touched docs (`README.md`, `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, `tools/bench/README.md`) to reflect Clover support, flags, converter manifests, SHA-256 dataset provenance, `dllm.cpp` arm, and dual-host benchmark tables; pass all lint, test, metallib, and verify gates; present final M5 Max and M2 Ultra quality/speed reports to the user and upload `gpustack/Clover-35B-A3B-Preview-MLX-{4,5,8}bit-dynamic` into `gpustack/genie` ONLY after explicit user confirmation.
      Verify: `make lint && make test && make test convert && make test harness && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`

### Test Plan
[ ] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Extend `crates/metal` `attention_paged_tree` and `attention_multirow_paged_tree` unit tests to cover full bidirectional block visibility (`anc_masks = 0xFFFF`, `width <= 16`, `head_dim = 256`) alongside existing causal tree masks.
- Verify existing `crates/engine` and `crates/genie` architecture-detection and `ModelArchitecture` planner helper tests accept `CloverMoe` without breaking shipped models.

#### Unit tests
- `crates/metal`: `2026-12-18` - cover `bd_gdn_conv1d_silu_f32` (causal + right-context conv, padding/tail boundaries), `bd_gdn_local_memory_f32` (`1/sqrt(d_k)` history readout vs `logit_scale` local softmax + `log(N_b / 32)` calibration), `moe_block_coreset_mask_f32` (`top_p = 0.9` mass prefix + tie handling + rank-0 retention), width-16 GPU response-penalty / entropy-acceptance kernels, and `attribution.rs` `KernelFamily` coverage (`cargo test -p metal`).
- `crates/models/clover`: `2026-12-18` - cover `CloverMoeConfig` and `generation_config.json` bounds validation, misaligned safetensors fixture (`data_base % 16 == 8` aligned fallback + warning + zero double-residency), zero-centered vs pre-sanitized one-centered RMSNorm detection (preserving non-zero-centered GDN output `norm.weight`), and `CloverPenaltyState` exact FP32 penalty order + linear `dllm_length_penalty` / `dllm_think_end_bias` ramps (`cargo test -p clover --test config_weights_penalty`).
- `crates/engine` & `crates/genie`: `2026-12-18` - cover `is_clover_directory`, `planner.rs` local and remote UMA + MoE streaming budgets, CLI/env self-speculative flag validation (`--no-speculative`, acceptance policy, verifier expert budget), and `OutputFormat::QwenXml` framing (`cargo test -p engine -p genie`).
- `tools/convert`: `2026-12-18` - cover `manifest_clover.toml` precision rules (`q4`/`q5`/`q6`/`q8-dynamic` + `--preserve-sensitive`), `experts.gate_up_proj` split-halves handling, positive and negative `validate.py` checks, and portable Clover model card rendering (`make test convert`).
- `tools/bench`: `2026-12-18` - cover `gpqa-diamond` (`fingertap/GPQA-Diamond`) and `zebralogic` (`WildEval/ZebraLogic` `grid_mode`) Parquet parsing and deterministic graders, paired `item_id` delta / collapse metrics, and `dllm.cpp` Metal engine arm command/mock-server tests (`make test harness`).

#### Integration tests
- **PyTorch BF16 Oracle Parity (`crates/models/clover/tests/parity.rs`):** Compare Genie Metal `clover` against upstream PyTorch `modeling_clover_moe.py` over short, multi-turn, and thinking prompts (`100.0%` greedy `AR` token match, single-step `BD-GDN` preview + `coreset` hidden-state parity, and lightweight test-only `LowConfidence` verification).
- **Self-Speculative Parity & Rollback (`crates/models/clover/tests/parity.rs`, `crates/engine/tests/clover_engine.rs`):** Verify `100.0%` greedy token agreement between `AR` (`width = 1`) and `Self-Speculative (exact, e = 8, width = 16)` across single-stream (`c = 1`) and concurrent (`c = 2/4`) lanes, verifying zero leaked KV pages, GDN states, or rejected penalty counts.
- **Prefix Cache, SSD Cold Tier, and Streamed MoE Parity (`crates/engine/tests/clover_engine.rs`):** Verify `100.0%` greedy parity across cold prefill, hot radix prefix replay, SSD `ColdTier` hot-eviction restore + corrupt-record fail-open + restart recovery, and `FullResident` vs tight `GENIE_EXPERT_CACHE_BYTES` streamed MoE execution.
- **Existing HTTP Protocol Compatibility (`crates/server`, `crates/genie/tests/clover_cli.rs`):** Verify `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/messages/count_tokens` streaming `<think>` reasoning and `<tool_call>` XML parsing on Clover with zero new HTTP routes.
- **Shipped Metal Kernel Verification (`tools/verify`):** Run `make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` covering all new and existing GPU suites.

#### e2e tests
- **Apple M2 Ultra (`5bit-dynamic` & `8bit-dynamic` reference):** Convert `Diffuspace/Clover-35B-A3B-Preview` into `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints, pass `tools/convert validate` (`0` findings), serve `8bit-dynamic` and `5bit-dynamic` via `genie serve`, and run `tools/bench/run.py --model clover-35b-a3b --engines genie,dllm.cpp --suites prefill,decode,cached,concurrent,multiturn,math500,gpqa-diamond,zebralogic,humaneval` establishing the `8bit-dynamic` quality anchor and Apple8 speed profile.
- **Apple M5 Max (`4bit-dynamic` & `5bit-dynamic` candidates):** Serve both checkpoints via `genie serve`, run the identical `tools/bench` quality and speed suites plus `agentx` (`128K`, `c = 2`) and `dllm.cpp` Metal comparison, verify paired `item_id` deltas and collapse counters against M2 Ultra `8bit-dynamic`, confirm attribution-optimized throughput, and request explicit user confirmation before any Hugging Face Hub upload.

## Alternatives

1. **Onboard `Zyphra/ZAYA1.5-8B-Diffusion` first instead of `Diffuspace/Clover-35B-A3B-Preview`:** Rejected for this spec. ZAYA1.5's single-forward shared-canvas diffusion + rank-256 Markov head is mathematically lossless and compact (`~5–6 GiB` at 4-bit), but it trails Clover and Genie's existing models on agentic coding (`61.1%` SWE-bench Verified, `27.7%` Terminal-Bench 2.1) and long-context reasoning (`57.7%` AA-LCR), requires an almost entirely bespoke kernel set (CCA dual conv + delayed-V, cross-layer EDA router + skip expert), and has no published technical report yet.
2. **Ship iterative `LowConfidence` (`block_size = 32`) inside `genie serve`'s continuous-batching scheduler:** Rejected for v1. Out-of-order unmasking within 32-token blocks adds streaming jitter, requires an extra causal replay pass per block, lacks autoregressive verification, and duplicates request lifecycle state in `crates/engine`. Retaining a lightweight unit/parity test path against HF `modeling_clover_moe.py` verifies exact `BD-GDN` behavior without burdening production serving.
3. **Restrict v1 to strictly lossless `exact` self-speculation (omit `entropy` acceptance):** Rejected. While `exact` mode is essential as a lossless verification gate, Clover's official benchmark scores and `5–8 tok/round` throughput rely on entropy-based acceptance (`p(d) >= min(0.9, 0.6 * exp(-H))`). Supporting both modes with explicit labeling satisfies both lossless parity and apples-to-apples speed comparison.
4. **Default to `e = 6` verifier experts (matching `dllm.cpp --spec-type self` server defaults):** Rejected as the default. Clover's technical report Table 4 measures a `1.6 pp` MATH-500 accuracy drop from `e = 8` (`97.6%`) to `e = 6` (`96.0%`). Defaulting to `e = 8` preserves model quality while exposing `e = 6` as an opt-in exploration knob.

## Open Questions

1. **Single-encoder multi-lane self-speculation batching bound:** During T6/T7 implementation and attribution profiling, measure the optimal concurrent lane cap for simultaneous `16`-token `BD-GDN` preview + causal verify batches on M5 Max vs M2 Ultra before UMA bandwidth saturates.
2. **Optimal `--preserve-sensitive` tier for `4bit-dynamic` and `5bit-dynamic`:** Determine empirically during M5 Max / M2 Ultra anti-collapse sweeps whether default `q4-dynamic` / `q5-dynamic` preserves `math500` / `gpqa-diamond` / `zebralogic` scores within tolerance of `8bit-dynamic`, or whether promoting `gates` or `trunk` is required.
3. **Optional `e = 6` verifier speedup vs quality trade-off on Apple Silicon:** Measure whether `e = 6` delivers a meaningful Roofline gain on M5 Max / M2 Ultra relative to `e = 8` once `moe_block_coreset` (`top_p = 0.9`) is active.
