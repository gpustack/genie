# Spec: Genie Apple Silicon Inference Engine

Status: Shipped
Type: Feature

## Summary

Genie is a single-binary Rust and Metal inference engine for Apple Silicon on macOS.
It compiles and embeds all Metal kernel libraries at build time, requires no Python runtime, and serves hybrid Gated DeltaNet (`Qwen3.5`, `Qwen3.8`, native `uzu` RHT checkpoints) and sparse looped MoE (`Inkling-2-Mini` / `inkling2_loop`) text and multimodal models behind OpenAI and Anthropic HTTP APIs.
This specification consolidates Genie's shipped runtime, mixed-precision affine quantization (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, plus `uzu` Block-32 FWHT/RHT), multi-lane DFlash2 tree speculative decoding and native Qwen3.5 `mtp.*` self-speculation, iteration-level continuous batching with adaptive prefill scheduling, zero-copy radix prefix caching with exact and block-32 `int8` dormant GDN checkpoints, model conversion with offline AWQ calibration and Hugging Face Hub upload, and automated kernel verification.

## Motivation

Local coding agents on Apple Silicon need fast single-stream generation, high concurrent throughput across parallel subagents, instant multi-turn prefix reuse, and exact numerical stability.
Existing engines force trade-offs between Python runtime dependencies, static pre-allocated KV memory, single-request locks, or loss of hybrid Gated DeltaNet (GDN) and looped-MoE prefix reuse.
Genie solves these constraints in one self-contained Rust executable tuned for Apple Silicon unified memory across M1 through M5.

### Goals

- Ship one standalone macOS arm64 executable (`genie`) with `genie serve`, `genie generate`, and `genie --version`, packaged as both a standalone tarball and `@gpustack/genie` npm release.
- Load `mlx-community`, `trymirai` (`uzu` Block-32 RHT), and Genie-converted affine safetensors directly across `qwen3_5` and `inkling2_loop` architectures with per-module mixed precision (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, and unquantized `BF16`) and zero-copy `mmap` GPU buffer views on aligned shards.
- Deliver zero-config coding-agent serving: UMA-aware 1024-aligned `--context auto`, default-on zero-copy radix prefix caching, uncapped `--concurrency >= 1` (factory default `8`) iteration-level continuous batching with EWMA dynamic chunked prefill, balanced tail splitting, SRPT with 2 s aging, `<model>/speculator/` fail-open auto-discovery, and automatic native `mtp.*` self-speculation fallback.
- Preserve numerical stability: keep the residual stream, RMSNorm reductions, and live GPU GDN recurrent states in `fp32`, while defaulting prefill activations and full-attention KV pages to `bf16` (`int8` W4A8 / MXU activations, `int8` KV, block-32 `int8` cached GDN states, and `fp32` fallbacks selectable).
- Support native OpenAI Chat Completions, Anthropic Messages, and stateless OpenAI Responses APIs on one port with SSE keep-alive, tool calls, generic thinking controls and budget closure (`thinking_budget`, `preserve_thinking`, Anthropic `clear_thinking_20251015`), and multimodal vision inputs (including HTTP(S) visual URLs).
- Accelerate both single-stream and concurrent decode through multi-lane DFlash2 tree speculative decoding (`DFlash2-BF16`, `DFlash2-FP8`, and bundled `uzu` 4-bit Weaver single-stream drafters) with Roofline-probed `spec_max_lanes`, online sparse-MoE verify budgets, GPU GDN deferred commit, 2-sync-per-round pipelining, drafter prefix reuse, and automatic handover to continuous batching above `spec_max_lanes`.
- Auto-calibrate the Apple9+ (M3/M4/M5 and newer) Neural Engine prefill lane at startup on dense `Q4G64` FFN models (enabling only when Roofline net gain meets the `5%` threshold and UMA headroom holds; `--no-ane-accelerate` disables it), keeping Apple7/Apple8 and sparse-MoE models on pure GPU with unified structured startup logs.
- Provide a standalone Python 3.11+ stdlib-default converter (`tools/convert`) supporting mixed-precision presets (`q4`, `q4-dynamic`, `q5`, `q5-dynamic`, `q6`, `q6-dynamic`, `q8`, `q8-dynamic`), repeatable `--rule` overrides, offline AWQ calibration with cached open-source datasets, automatic `mtp.*` retention (`--no-mtp` opt-out), `--speculator` bundling, and validate-gated Hugging Face Hub upload.
- Enforce automated correctness and performance gates through `make lint`, `make test`, `make verify` (15 shipped Metal kernel suites plus operator validation gate), `make package`, and `make bench`.

### Non-Goals

- Support Linux, Windows, Intel Macs, CUDA, or Vulkan.
- Ship Python bindings, C/C++ shared libraries, or external library crates.
- Introduce GGUF model parsing into the runtime or converter.
- Downgrade live GPU GDN recurrence or the residual stream below `fp32`.
- Add speculative `W8(Q8G64)A8` kernels without a Roofline-justified gain.

## Proposal

Genie separates HTTP protocol translation (`crates/server`), iteration-level scheduling and prefix reuse (`crates/engine`, `crates/cache`), sampling (`crates/sampling`), speculative orchestration (`crates/spec`), multimodal vision planning (`crates/vision`), model execution (`crates/models/*`), and Metal GPU kernels (`crates/metal`).
All workspace crates remain internal.
Release builds compile Metal sources in [crates/metal/build.rs](../crates/metal/build.rs) and embed the resulting `.metallib` archives directly into `genie`.

### User Stories

#### Story 1

As an Apple Silicon developer running Claude Code or Codex locally, I want to run `genie serve --model <dir>` with no tuning flags, so that I get UMA-sized context, zero-copy multi-turn prefix reuse, 8-way concurrent subagent batching, and automatic DFlash2 speculation out of the box.

#### Story 2

As a user serving post-trained 27B models with sensitive layers, I want to convert BF16 checkpoints into mixed-precision safetensors (`Q4G64` + `Q6G64`/`Q8G64`/`BF16`) with cached open-source AWQ calibration, bundled `speculator/`, and optional Hugging Face upload, so that quality stays high without adopting GGUF.

#### Story 3

As an engine maintainer, I want one-command formatting, clippy, metallib compilation, spec validation, GPU kernel verification (`make verify`), and multi-engine benchmarking (`make bench`), so that every kernel or scheduler change is verified on real Apple Silicon hardware.

### Core Features & Acceptance Criteria

1. **Zero-Config CLI, Auto-Context, Thinking Controls, and Multi-Protocol HTTP Server**
   - `genie --version` prints the binary version and SHA-256 digests of embedded metallibs without opening a GPU.
   - `genie serve` exposes `GET /v1/models`, `GET /v1/models/{model_id}`, `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, and stateless `POST /v1/responses` with 15 s SSE keep-alive, tool calls, reasoning content, multimodal inputs (data URLs and HTTP(S) URLs), and graceful shutdown.
   - Generic thinking controls (`thinking_budget`, `preserve_thinking`, `chat_template_kwargs`, `reasoning.budget_tokens`, Anthropic `thinking.budget_tokens`, and `clear_thinking_20251015`) prune prior assistant reasoning uniformly before scheduling and close active thinking cleanly on budget exhaustion with speculative tail truncation.
   - All three completion endpoints report exact prefix-cache reuse in both JSON and SSE usage payloads: `prompt_tokens_details.cached_tokens` on `/v1/chat/completions`, `input_tokens_details.cached_tokens` on `/v1/responses`, and mutually exclusive `input_tokens`, `cache_creation_input_tokens`, and `cache_read_input_tokens` on `/v1/messages`.
   - Standardized `--no-*` opt-out flags (`--no-prefix-cache`, `--no-ane-accelerate`, `--no-generation-config`, `--no-speculative`, `--no-gpu-keepalive`) pair 1:1 with `GENIE_*` environment variables, alongside direct Hub loading (`--model-hf`, `--speculative-hf`), explicit `--kv-format`, `--activation-format`, `--cached-state-format`, and uncapped `--concurrency >= 1` (default `8`).
   - `--context auto` queries `hw.memsize`, subtracts weights, optional drafter, concurrency-scaled states, scratch, and OS reserve, aligns down to `1024`, and clamps within `[1024, min(max_position_embeddings, 131072)]`. Startup emits one structured summary (`StartupEntryLog`) and clear UMA OOM diagnostics.

2. **Mixed-Precision Affine Weights (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`), `uzu` RHT, `inkling2_loop`, and Zero-Copy `mmap`**
   - `crates/models/qwen3_5` and `crates/models/inkling2` accept Genie `index.json`, MLX `config.json`, and `trymirai` (`uzu`) layouts for `mode = "affine"`, `group_size = 64`, and `bits` in `{4, 5, 6, 8}` plus unquantized `BF16`.
   - Unsupported modes, bit widths outside `{4, 5, 6, 8}`, or group sizes other than `64` fail fast with `WeightsError::UnsupportedQuantization`.
   - `crates/metal` implements MLX bit-exact `Q4`/`Q5`/`Q6`/`Q8`/`BF16` linear, embedding, MoE grouped, causal shortconv, relative-position paged attention (`BF16`/`INT8`), loop-controller, GDN WY-chunk/scan, block-32 `int8` state codec, and Apple10 MXU W4A8 kernels, organized via `linear_dispatch` and `.family` sidecars.
   - Both `qwen3_5` and `inkling2` bind aligned safetensors shards through `Arc<MmapMut>` + `Device::buffer_zero_copy` + `Device::buffer_view`, falling back cleanly to host-copied buffers on unaligned or runtime-interleaved tensors.

3. **Hardware-Routed Metal & Auto-Calibrated Apple9+ ANE Execution**
   - `crates/metal/kernels/machines.table` routes Apple8 (M2 Ultra) and Apple10 (M5 Max) decode, small-M `q4_matmul_skinny_f16`, Apple8 software-pipelined half-MMA prefill, and Apple10 Metal 4 TensorOps (`Q4F16` fused bridges, `W4A8` MXU repacked matmuls, `BF16` tensor/MMA matmuls, fused MoE Combine+ShortConv, 3-way loop controllers, single-wave `only_m16` MoE bucketing, and FlashAttention-2 vision attention).
   - Apple9+ (M3/M4/M5 and newer) runs cached Roofline ANE prefill calibration at startup on dense `Q4G64` FFN models, enabling ANE only when net speedup meets `5%` and UMA headroom holds (`--no-ane-accelerate` disables it); Apple7/Apple8, RHT `uzu`, and sparse-MoE models run pure GPU.
   - `--activation-format` defaults to `bf16` (`int8` / `auto` / `fp32` selectable), and `--cached-state-format` defaults to `exact` (`int8` selectable for block-32 compressed dormant GDN snapshots), keeping live GDN recurrence and residual streams in `fp32`.

4. **Continuous Batching, Adaptive Prefill Scheduling, and Zero-Copy Radix Prefix Cache**
   - Iteration-level continuous batching serves up to `--concurrency >= 1` (default `8`) active or prefilling requests across both `QwenResident` and `InklingResident`, recycling slots and `KvPagePool` pages immediately with zero leaks.
   - `scheduler_policy` drives EWMA `ms/row` dynamic interleaved chunk limits (120 ms decode-gap target), balanced uncontended tail splitting, and SRPT prefill ordering with 2 s aging and checkpoint-leader precedence (both visual and text LCP leaders publish shared checkpoints before waiting siblings start).
   - `KvPagePool` allocates 32-token pages on demand in `bf16` (default), `int8`, or `fp32`, including dual global/SWA local pools for `inkling2_loop`.
   - `crates/cache` stays `#![forbid(unsafe_code)]`. Hot RadixCache hits share physical KV pages zero-copy with COW on divergence, store `exact` (`bf16`) or block-32 `int8` dormant GDN snapshots (plus Inkling2 ShortConv checkpoints) at turn boundaries and LCP anchors, apply LPM scheduling, support optional SSD cold storage, and shed cached pages under macOS VM pressure.

5. **Multi-Lane DFlash2 Tree Speculation & Native Qwen3.5 MTP Self-Speculation**
   - Auto-discovers `<model>/speculator/config.json` (fail-open unless `--no-speculative`), loads explicit `--speculative <dir>` (fail-fast), and automatically falls back to embedded `mtp.*` 1-layer self-speculation (`K = 3` GPU-chained drafts) on Qwen3.5/3.8 checkpoints when no external drafter is present.
   - Supports `DFlash2-BF16` (online selective `Q4G64 + BF16` quantization), `DFlash2-FP8`, and bundled `uzu` 4-bit Weaver single-stream drafters (`spec_max_lanes = 1`).
   - Runs equal-width best-first tree verification on single-stream and multi-lane batches up to hardware-probed `spec_max_lanes` (with online `spec::VerifyBudget` on sparse MoE), handing over cleanly to continuous batching above `spec_max_lanes`.

6. **Model Conversion, Offline AWQ Calibration, and Hub Upload (`tools/convert`)**
   - Supports VLM and text-only `qwen3_5` and `inkling2_loop` checkpoints from local directories or lazy Hugging Face repo IDs, retaining `mtp.*` weights by default (`--no-mtp` opt-out) and emitting pure-MLX model cards.
   - Default `--method rtn` runs with Python 3.11+ stdlib only and matches `mlx.core.quantize` within `0` BF16 ULP for `bits` in `{4, 5, 6, 8}`.
   - Provides `--preset {q4,q4-dynamic,q5,q5-dynamic,q6,q6-dynamic,q8,q8-dynamic}`, repeatable `--rule <glob>:<4|5|6|8|bf16>`, `--method awq` with cached calibration presets and wrapped-norm hook support, `--speculator` bundling, and validate-gated `--upload-repo <owner/name>` with `--hf-token` redaction.

7. **Shipped Kernel Verification & Cross-Engine Benchmarking**
   - `make verify` (`genie-verify kernels`) validates all 15 shipped Metal kernel families (`q4_decode_pair`, `apple8_mlp`, `q4_decode_m2_m3`, `q4_matmul_skinny`, `q4_matmul_mma_half`, `bf16_activations`, `attention_prefill_mma_paged`, `gdn_deferred`, `gdn_wy_chunk`, `dflash`, `rmsnorm`, `q5_affine`, `q6_q8_affine`, `linear_matrix`, `moe_matrix`) against CPU references, plus `make verify gate` for negative-control rejection.
   - `tools/bench` shares a unified model-first cache (`models/<model>/{mlx,mlx-q4-dynamic,gguf,uzu,genie,dflash2-bf16,dflash2-fp8,dflash2-gguf}/`) with `--clean-models` and records exact arm-alignment provenance across text, multi-turn, concurrent, speculative, and vision suites.

### Notes / Constraints / Caveats

- Workspace lint policy sets `unsafe_code = "forbid"` and `unused_must_use = "deny"` in [Cargo.toml](../Cargo.toml). Only `crates/metal`, `crates/models/ane`, and the isolated copy-on-write `mmap` loaders in `crates/models/qwen3_5` and `crates/models/inkling2` (`unsafe_code = "deny"` with scoped `#[allow(unsafe_code)]`) use checked `unsafe` blocks.
- Source builds require macOS on Apple Silicon with the Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`). Prebuilt binaries embed all compiled metallibs and require no toolchain at runtime.
- Verified Apple M2 Ultra (192 GiB UMA, 76 GPU cores) and Apple M5 Max (64 GiB UMA, 40 GPU cores, Metal 4 TensorOps) reference metrics across `Qwen3.8-27B` and `Inkling-2-Mini` are maintained in [docs/bench.md](../docs/bench.md).

### Boundaries

- **Always:** Keep scheduling in `crates/engine`, device access in `crates/metal`, and model logic in `crates/models/*`. Run `make lint`, `make test`, and `make verify` before merging. Use Conventional Commits with 72-character body lines and `git commit -s`.
- **Ask first:** Changing public CLI flag contracts, HTTP request allowlists, workspace lint policy, or default KV/activation precision.
- **Never:** Add Python bindings, GGUF support, or external library targets; bypass kernel or converter validation gates; commit local reports, credentials, tokens, or host-specific paths; add `unsafe` to `crates/cache`, `crates/engine`, `crates/server`, or `crates/vision`.

### Risks and Mitigations

- **Mixed-precision seam mismatch between converter and runtime** → Pin bit-exact MLX `U32` packing (`bits` in `{4, 5, 6, 8}`, `group_size = 64`), validate packed dimensions on load, and verify both `tools/convert` against `mlx` (`0` BF16 ULP) and `q5_affine`/`q6_q8_affine`/`linear_matrix`/`moe_matrix` GPU kernels against CPU `f64` references.
- **Numerical drift under `bf16`/`int8` prefill activations or FP16-operand skinny QMM** → Keep residual stream, RMSNorm reductions, group scale/bias math, and active GDN recurrence in `fp32`; verify `100.0%` greedy parity on M2 Ultra and M5 Max and pass all 15 `make verify` suites.
- **Swap stalls on memory-constrained Macs** → Reserve OS and scratch headroom in `--context auto`, compress dormant GDN snapshots to `bf16` or block-32 `int8`, emit clear UMA OOM warnings, and shed cached prefix pages under `kern.memorystatus_vm_pressure_level` warnings.
- **Broken or leaking Hub uploads from `tools/convert`** → Validate `--upload-repo` before conversion, run `validate_output` before uploading, and redact `--hf-token` across logs, errors, and generated files.

## Design Details

### Commands

```sh
make lint          # cargo fmt, clippy -D warnings, metallib compile, and specs check
make test          # Rust workspace tests, converter unit tests, and bench harness tests
make verify        # Verify all 15 shipped Metal kernel families on local Apple Silicon GPU
make build         # Build optimized target/release/genie with embedded metallibs
make package       # Build standalone release tarball and @gpustack/genie npm tarball
make bench         # Run cross-engine Apple Silicon benchmark suite
make ci            # Full local CI gate
```

### Project Structure

- `crates/genie/` — CLI binary entry point, flag/env parsing, UMA auto-context, and speculator discovery.
- `crates/server/` — OpenAI Chat Completions, Anthropic Messages, and OpenAI Responses HTTP server, thinking controls, and HTTP(S) visual URL fetching.
- `crates/engine/` — Iteration-level continuous batching, `scheduler_policy` (EWMA chunking, balanced splitting, SRPT + aging), LPM scheduling, unified startup logs, and memory-pressure guard across `QwenResident` and `InklingResident`.
- `crates/cache/` — `#![forbid(unsafe_code)]` RadixCache, COW page tracking, and SSD cold tier.
- `crates/metal/` — Build-time metallib compilation, Metal 4 runtime, chip routing, `KvPagePool`, GPU kernels (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`, MXU W4A8, GDN, paged MMA/relpos attention, MoE, ShortConv, loop controllers, DFlash2, vision), and kernel verification suites.
- `crates/models/` — `blocks` (model-agnostic loop/MoE/SWA/ShortConv/RelPos primitives), `qwen3_5` (mixed-precision, `uzu` RHT, native `mtp.*`, zero-copy `mmap`), `inkling2` (looped sparse MoE + ViT + Stage A `mmap` zero-copy), `dflash2` (`BF16`/`FP8`/`uzu` Weaver speculator), and `ane` (Apple9+ Roofline-calibrated prefill lane).
- `crates/sampling/` — GPU/CPU logit transforms, penalties, and batched greedy argmax.
- `crates/spec/` — Speculative decoding controller, tree verification, and online `VerifyBudget`.
- `crates/vision/` — Multimodal image/video planning, caching, and mRoPE integration.
- `tools/convert/` — Mixed-precision safetensors converter, cached AWQ calibration, MTP retention, speculator bundling, validator, and HF Hub uploader.
- `tools/verify/` — `genie-verify` CLI for kernel, operator, replay, and shadow gates.
- `tools/bench/` — Cross-engine HTTP benchmark suite and unified model-first cache manager.
- `docs/` — [Serving Guide](../docs/serve.md), [Conversion Guide](../docs/convert.md), and [Benchmarking Guide](../docs/bench.md).

### Code Style

Follow [AGENTS.md](../AGENTS.md) and the Rust Style Guide.
Keep interfaces narrow, prefer borrowing, return `Result` for expected failures, and isolate Metal FFI inside `crates/metal`.

```rust
pub enum QuantBits {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl QuantBits {
    pub const fn words_per_group(self) -> usize {
        match self {
            Self::Q4 => 8,
            Self::Q5 => 10,
            Self::Q6 => 12,
            Self::Q8 => 16,
        }
    }
}
```

### Implementation Plan

- [x] **Core Runtime & Metal Engine**: Single-binary CLI, build-time embedded metallibs, chip routing (`machines.table`), paged `KvPagePool` (`bf16`/`int8`/`fp32`), zero-copy `mmap` weights (`qwen3_5` and `inkling2`), and multimodal vision (with HTTP(S) URL loading).
- [x] **Apple8 & Apple10 Kernel Suite**: Factored decode/MLP, `q4_decode_m2_m3`, pre-packed FP16 `simdgroup_half8x8` `q4_matmul_skinny`, short-KV paged attention, 9.5 KiB software-pipelined half-MMA prefill, tiled MMA paged prefill attention, Metal 4 TensorOps (`Q4F16` fused bridges, `W4A8` MXU, `BF16` tensor/MMA), GDN WY-chunk/scan, block-32 `int8` state codec, and looped-MoE fused Combine+ShortConv / 3-way loop controllers / FlashAttention-2 ViT.
- [x] **Continuous Batching, Adaptive Scheduling & Prefix Reuse**: Uncapped `--concurrency >= 1` (default `8`), `scheduler_policy` (EWMA chunking, balanced tail splitting, SRPT + 2 s aging), LPM scheduling, zero-copy RadixCache, `exact` (`bf16`) and block-32 `int8` dormant GDN checkpoints, visual & text LCP leader publishing, SSD cold tier, macOS VM pressure guard, and cross-protocol cache usage telemetry.
- [x] **Agent APIs, Thinking Controls & Multi-Lane Speculation**: `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`, generic thinking budget & closure controls, `<model>/speculator/` auto-discovery, `DFlash2-BF16`/`FP8`/`uzu` Weaver drafters, native Qwen3.5 `mtp.*` self-speculation fallback, multi-lane equal-width best-first tree verification with online `VerifyBudget`, and Roofline-probed `spec_max_lanes`.
- [x] **Mixed-Precision (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`) & Multi-Architecture (`qwen3_5` + `inkling2_loop`)**: MLX bit-exact `Q4`/`Q5`/`Q6`/`Q8` and `uzu` RHT kernels, `crates/models/blocks` shared primitives, `inkling2_loop` dual-pool KV + ViT + Stage A `mmap` zero-copy, and Apple9+ Roofline-calibrated ANE prefill with unified `StartupEntryLog`.
- [x] **Converter, Packaging & Verification Tooling**: `tools/convert` presets (`q4`, `q4-dynamic`, `q5`, `q5-dynamic`, `q6`, `q6-dynamic`, `q8`, `q8-dynamic`), `--rule`, offline AWQ with wrapped-norm hooks, MTP retention, `--speculator` bundling, validate-gated `--upload-repo`, 15-suite `make verify` + `make verify gate`, `@gpustack/genie` npm packaging, and model-first `tools/bench`.

### Test Plan

- **Lint & Spec Gate**: `make lint` (`cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, zero-warning metallib compile, and `hack/lib/verify-specs.py`) plus `make lint commits <base>`.
- **Converter & Harness Unit Tests**: `make test convert` (`tools/convert/tests/unit`, stdlib-only) and `make test harness` (`23` tests).
- **Rust & GPU Unit/Integration Tests**: `cargo test` across `metal`, `blocks`, `qwen3_5`, `inkling2` (including `zero_copy_mmap_tests` and `test_gpu_vs_reference`), `dflash2`, `ane`, `spec`, `engine`, `cache`, `vision`, `sampling`, `server`, `genie`, and `genie-verify`.
- **Hardware Verification Gate**: `make verify` (`genie-verify kernels`) passing all `15/15` suites (`0` skipped) on both Apple8 (M2 Ultra) and Apple10 (M5 Max), plus `make verify gate` negative-control rejection.
- **Cross-Engine M2 Ultra & M5 Max Benchmark Gate**: `tools/bench/run.py` on `Qwen3.8-27B` and `Inkling-2-Mini` verifying aligned throughput, TTFT, RSS, and `100.0%` greedy parity recorded in [docs/bench.md](../docs/bench.md).

## Alternatives

- **Adopt GGUF for mixed-precision quantization (`Q4_K_M` / `Q5_K_M`)**: Rejected to keep one native safetensors weight pipeline shared directly with `mlx-lm`, `mlx-dspark`, and `splash`, avoiding dual weight loaders and duplicate model caches.
- **Commit prebuilt `.metallib` binaries in git**: Replaced by build-time compilation in [crates/metal/build.rs](../crates/metal/build.rs) with `macos-26` CI runners, eliminating binary churn on kernel edits.
- **Keep seven incremental phase specs under `specs/`**: Consolidated into this single authoritative specification so current contracts, boundaries, and verification criteria live in one place.

## Open Questions

None. All capabilities described in this specification are implemented and verified.
