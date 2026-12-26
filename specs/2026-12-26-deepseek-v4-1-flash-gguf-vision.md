# Spec: DeepSeek-V4.1-Flash GGUF Vision (`v2a` / `mmproj`)

Status: Shipped
Type: Feature

## Summary

Add native Apple Silicon Metal vision support (`deepseek41v` `mmproj` GGUF) for `DeepSeek-V4.1-Flash-1214`. This follow-up (`v2a`) enables single-image and multi-image multimodal inference across `genie serve`, `genie generate`, `genie start`, `genie attach`, and `genie plan`. It supports both `BF16` (`927 MiB`) and `Q8_0` (`494 MiB`) `mmproj` GGUF files, wires `blk.{i}.exp_probs_b_vl.bias` and Engram image masking into the resident LLM runtime, and verifies parity against `llama.cpp` (`llama-mtmd-cli` / `llama-server`) and `mmmu-pro`.

## Motivation

### Goals

- Enable multimodal image understanding for `DeepSeek-V4.1-Flash-1214` across OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and `genie generate`.
- Support both `BF16` and `Q8_0` `mmproj` GGUF checkpoints from [`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF).
- Keep pure-text inference zero-overhead when no compatible `mmproj` is present or when `--no-vision` is passed.
- Achieve verifiable numerical and output parity against `llama.cpp`'s `PROJECTOR_TYPE_DEEPSEEK41V` implementation on Apple Silicon, including `mmmu-pro` evaluation via `tools/bench`.
- Preserve continuous batching, radix prefix caching (RAM + SSD ColdTier), `MoeSlotPool` NVMe streaming, `reasoning_effort`, and DSML tool calling for mixed text and image workloads.

### Non-Goals

- Video or multi-frame sequence inputs (`deepseek41v` upstream projector is image-only).
- Direct Hugging Face Hub single-file or multi-quant GGUF downloading (`--mmproj-hf-file`, `-hf owner/repo:quant`). Track unified GGUF Hub downloading for backbone, PLE, and `mmproj` in a separate spec.
- `mmproj` quantizations other than `BF16` and `Q8_0` (for example `F32`, `F16`, or `IQ*`/`Q4_K` projectors).
- `DeepSeek-V4` (non-4.1 `deepseek4v` N-layout / `IMAGE_PAD`) projector variants.
- `DSpark` (`MXFP4` speculator, tracked as `v1.1`) or Apple10 Metal 4 `matmul2d` GGML kernels (tracked as `v2b`).

## Proposal

Extend Genie's `DeepSeek-V4.1-Flash` GGUF stack with an optional `deepseek41v` visual encoder loaded from a local `mmproj` GGUF file:

1. **Discovery and CLI contract**:
   - Add `--mmproj <path>` (env: `GENIE_MMPROJ`) and `--no-vision` (env: `GENIE_NO_VISION`) across `generate`, `serve`, `start`, `attach`, and `plan`, symmetric with `--ple`.
   - When `--mmproj` is omitted and `--no-vision` is not set, scan the backbone directory and its parent directory for `mmproj*.gguf` files.
   - Inspect each candidate's GGUF header metadata before selection. Retain only candidates where `general.type == "mmproj"`, `clip.projector_type == "deepseek41v"`, `clip.vision.projection_dim == backbone.hidden_size`, and all matrix tensors use supported `{BF16, Q8_0}` formats.
   - When multiple compatible candidates exist, select the highest-precision / largest file (`BF16` before `Q8_0`, breaking ties by file size) and emit an `INFO` log naming the selected file and `--mmproj` override.
   - When no compatible `mmproj` exists, boot cleanly in text-only mode and reject incoming image requests with a clear `400` / CLI error.
   - Update `HfDownloadError::GgufOnlyRepo` download guidance in [`crates/genie/src/hub.rs`](../crates/genie/src/hub.rs) to show optional `--include "mmproj-*.gguf"` and `--mmproj` flags.

2. **Image preprocessing (`deepseek41v` contract)**:
   - Implement exact `plan_grid` and `preprocess` semantics matching upstream `inference/image_processor.py` and `llama.cpp` (`PROJECTOR_TYPE_DEEPSEEK41V`):
     - Read `patch_size` (`14`), `n_merge` (`3`), `image_min_pixels` (`295936`), `image_mean` (`[0.5, 0.5, 0.5]`), and `image_std` (`[0.5, 0.5, 0.5]`) from `mmproj` GGUF metadata, with `max_n_token = 1024`.
     - Upscale small images when `width * height < image_min_pixels`, align `(best_width, best_height)` to `patch_size`, and solve the aspect-preserving resize ratio when `n_llm_h * (n_llm_w + 1) + 2 > max_n_token`.
     - Resize with bicubic interpolation, center-pad onto `(127, 127, 127)` gray canvas (`PIL ImageOps.pad` half-to-even rounding), normalize with `(x / 255 - mean) / std`, and round normalized pixels to BF16 round-to-nearest-even.
   - Enforce `--max-images` (`GENIE_MAX_IMAGES`, default `16`) and safe per-request visual memory limits before encoding.

3. **Metal visual encoder & aligner**:
   - Load all 298 tensors from `mmproj-DeepSeek-V4.1-Flash-1214-{BF16,Q8_0}.gguf` via `blocks::gguf`:
     - Patch embedding (`v.patch_embd.weight [14, 14, 3, 1024]`, `v.patch_embd.bias [1024]`, `F32`).
     - 32 native-resolution ViT blocks (`v.blk.{0..31}`: `RMSNorm` `eps=1e-6`, fused `attn_qkv` + bias, 2D Vision RoPE `theta=10000` with `sections=[16, 16, 0, 0]`, full bidirectional self-attention across image patches, `attn_out` + bias, `RMSNorm`, `SwiGLU` `ffn_gate`/`ffn_up`/`ffn_down` with `intermediate=2816`).
     - Post-norm (`v.post_ln.weight [1024]`, `RMSNorm`).
     - Aligner: zero-padded `3x3` spatial unfold (`9216`), 2-layer exact-ERF GELU MLP (`mm.1` `9216 -> 5120`, `mm.2` `5120 -> 5120`, with bias).
     - Reading-order block assembly with 3 learned `F32` sentinel embeddings (`v.token_embd.img_start`, `v.token_embd.img_end`, `v.image_newline`) producing `n_llm_h * (n_llm_w + 1) + 2` embeddings of width `5120`.
   - Reuse shipped Metal vision and GGML primitives (`vision_axial_rope`, `vision_seg_attention*`, `vision_gelu_exact`, `vision_bf16_matmul_tensor`, `vision_bias`, `rmsnorm`, `swiglu`, and `ggml_linear` `Q8_0`). Keep any new model-specific glue isolated inside `crates/models/deepseek_v4_flash/`.

4. **Multimodal LLM forward, Engram masking, prefix cache, and memory budgeting**:
   - Accept embedding-backed image spans alongside text token spans in `DeepSeekV4FlashModel::forward_batch`.
   - Apply `blk.{i}.exp_probs_b_vl.bias` (already loaded in [`crates/models/deepseek_v4_flash/src/weights.rs`](../crates/models/deepseek_v4_flash/src/weights.rs)) on image-embedding segments and `blk.{i}.exp_probs_b.bias` on text segments.
   - Hash image positions as `DEAD` (`-1`) in Engram n-gram history (`CascadeBlocked` carries across image boundaries into the first 1–3 following text tokens) and pass `engram_keep = 0.0` for image positions (`1.0` for text positions).
   - Keep standard causal attention and monotonic 1D positions across text and image blocks (matching `deepseek41v`).
   - Account for resident `mmproj` weight bytes (`~927 MiB` BF16 / `~494 MiB` Q8_0) in `plan`, startup banner, `MoeSlotPool` UMA budgeting, and `MemoryGuard`.
   - Key multimodal prompts in the radix prefix cache (RAM + ColdTier) using content-addressed image digests (`SHA-256` of raw image bytes + grid geometry) so repeated multi-turn image prompts hit cache without re-encoding or cross-image collisions.

### User Stories

#### Story 1
As a Genie user, I want to send single-image and multi-image prompts to `DeepSeek-V4.1-Flash-1214` over OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and `genie generate`, so that multimodal requests work with streaming, `reasoning_effort`, DSML tool calls, and prefix caching.

#### Story 2
As an Apple Silicon user on a 64 GiB or 192 GiB Mac, I want Genie to support both `BF16` and `Q8_0` `mmproj` GGUF files via `--mmproj` or header-verified auto-discovery, so that I get highest-precision vision automatically when available, can opt into `Q8_0` to save ~433 MiB UMA, and pay zero vision memory overhead in text-only mode.

#### Story 3
As a Genie developer, I want deterministic CPU/GPU unit parity, synthetic multimodal fixtures, and live M2 Ultra validation against `llama.cpp` plus `mmmu-pro`, so that visual preprocessing, ViT/Aligner outputs, and multimodal generation accuracy are verified end to end.

#### Story 4
As a service operator, I want multimodal requests to coexist with text-only requests under continuous batching, SSD ColdTier prefix caching, `MoeSlotPool` NVMe streaming, and `--max-images` limits, so that mixed production workloads remain stable without OOM.

### Core Features & Acceptance Criteria

1. **`mmproj` GGUF Discovery, Validation & CLI Surface**
   - `--mmproj <path>` (`GENIE_MMPROJ`) and `--no-vision` (`GENIE_NO_VISION`) work consistently across `generate`, `serve`, `start`, `attach`, and `plan`, and reject conflicting or missing explicit paths with actionable errors.
   - Auto-discovery filters `mmproj*.gguf` candidates by GGUF header (`general.type == "mmproj"`, `clip.projector_type == "deepseek41v"`, `projection_dim == hidden_size`, supported `{BF16, Q8_0}` tensors), picks highest precision / largest size when multiple compatible files exist, logs the auto-selected path at `INFO`, and ignores incompatible projectors.
   - Running without a compatible `mmproj` or with `--no-vision` incurs zero vision UMA allocation and rejects image inputs with HTTP `400` / CLI error.

2. **`deepseek41v` Image Preprocessor**
   - `plan_grid` and `preprocess` match `llama.cpp`'s `mtmd_image_preprocessor_deepseek41v` on exact grid dimensions, token count `n_llm_h * (n_llm_w + 1) + 2`, bicubic resize + centered gray-127 pad, normalization, and BF16 RNE rounding across portrait, landscape, tiny (`< min_pixels`), and ultra-wide/tall extreme aspect ratios.
   - Images exceeding `--max-images` or invalid/corrupt payloads fail fast before GPU allocation.

3. **Metal Vision Encoder & Aligner (`BF16` + `Q8_0`)**
   - Both `BF16` and `Q8_0` `mmproj` GGUF weights load via `blocks::gguf` with zero panics on malformed headers, missing tensors, or unsupported dtypes.
   - Full forward pass (patch embed -> 32 ViT blocks with 2D RoPE + RMSNorm + SwiGLU -> `post_ln` -> `3x3` unfold -> 2-layer exact-ERF GELU MLP -> reading-order sentinel assembly) matches an independent FP64 CPU reference on synthetic fixtures under `MTL_DEBUG_LAYER=1` (`cos_sim >= 0.999` for `BF16`, `>= 0.995` for `Q8_0`).

4. **Multimodal LLM Integration (`deepseek41` Backbone)**
   - Mixed text + multi-image prompts encode `<｜deepseek_image｜>` placeholders into exact image embedding spans without mutating prose containing user text.
   - Image spans route with `blk.{i}.exp_probs_b_vl.bias` when present; text spans continue using `blk.{i}.exp_probs_b.bias`.
   - Image positions hash as `DEAD` (`-1`) in Engram n-gram state (cascading across up to `ngram_size - 1` subsequent text tokens) and apply `engram_keep = 0.0`.
   - Continuous batching (`c >= 2` mixed text + image lanes), RAM + ColdTier prefix cache reuse across multi-turn image conversations, and `MoeSlotPool` NVMe streaming produce 100% greedy parity against uncached `c = 1` resident multimodal execution.

5. **Real Checkpoint & Benchmark Validation**
   - `tools/bench` supports `mmproj_file` preparation and `--mmproj` launch flags for `deepseek-v4.1-flash-iq1m` and `deepseek-v4.1-flash-iq2xxs`.
   - Live M2 Ultra validation passes multimodal logit/greedy parity checks against `llama.cpp` (`llama-mtmd-cli` / `llama-server`) for both `BF16` and `Q8_0` `mmproj`, plus a live `mmmu-pro` evaluation smoke/slice run.

### Notes / Constraints / Caveats

- **Reuse existing Metal kernels first**: [`crates/metal/kernels/nn_vision.metal`](../crates/metal/kernels/nn_vision.metal) already implements `vision_axial_rope` (`head_dim = 64` splits `half_width = 32` into `16` row + `16` col frequencies, matching `GGML_ROPE_TYPE_VISION` `sections = [16, 16, 0, 0]`), `vision_seg_attention*`, `vision_gelu_exact`, `vision_bf16_matmul_tensor`, and `vision_bias`. Keep `crates/metal` strictly model-agnostic.
- **Router bias boundary**: Splitting text and image runs into distinct forward segments (matching `llama.cpp`'s `mtmd` chunking) lets `exp_probs_b_vl` apply cleanly to image segments and `exp_probs_b` to text segments with zero router kernel ABI churn.
- **UMA accounting**: Include `mmproj` resident weight bytes plus transient ViT scratch in `DeepSeekV4FlashConfig` / `planner.rs` so `MoeSlotPool` budget calculations stay inside macOS's 60% anonymous VM ceiling on 64 GiB systems.
- **Wire-frozen API boundaries**: Preserve existing OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages multimodal JSON schemas verbatim.

### Boundaries

- **Always:**
  - Validate `mmproj` GGUF headers and tensor shapes/dtypes at load time before GPU dispatch.
  - Run `MTL_DEBUG_LAYER=1` on new Metal tests and `make lint`, `make test`, `make verify` before shipping.
  - Keep `crates/metal` free of model brand names (`deepseek*` / `dsv4*`).
- **Ask first:**
  - Before downloading real `mmproj` weights onto a remote Apple M2 Ultra test host.
  - Before adding any new workspace Cargo dependency or modifying wire-frozen API schemas.
- **Never:**
  - Blindly select an `mmproj*.gguf` by file size without verifying GGUF header compatibility (`clip.projector_type == "deepseek41v"` and `projection_dim == hidden_size`).
  - Silently ignore an explicitly passed `--mmproj <path>` that is missing, corrupt, or incompatible.
  - Break text-only `DeepSeek-V4.1-Flash` latency, parity, or memory footprint when vision is unused.

### Risks and Mitigations

- **Preprocessing drift vs PIL `ImageOps.pad` bicubic** -> Implement exact half-to-even rounding and PIL-compatible bicubic kernel weights, and lock parity against `llama.cpp` / Python PIL reference tensors on edge aspect ratios.
- **Engram n-gram boundary mismatch after images** -> Test mixed `[text, image_block, text]` sequences directly against `llama.cpp`'s `engram_hash` (`DSV41_ENGRAM_DEAD` propagation for `s = 1..3` after an image).
- **Prefix cache false hits between different images of identical dimensions** -> Mix per-image `SHA-256` content digests and grid geometry into prefix cache keys and add negative-control tests with two same-size images.
- **64 GiB UMA pressure with `mmproj` + `MoeSlotPool`** -> Account for `mmproj` bytes in planner/pool headroom, free or cap transient ViT scratch after encoding, and verify `Q8_0` `mmproj` + `GENIE_EXPERT_CACHE_BYTES=30GiB` stays within safe `phys_footprint`.

## Design Details

### Commands

- **Local build & test environment**: macOS Apple Silicon (Apple M5 Max) in this repository checkout. Use it for compilation, lint, unit tests, synthetic Metal GPU tests (`MTL_DEBUG_LAYER=1`), `make verify`, and `make test harness`.
- **Remote hardware validation environment**: Remote Apple M2 Ultra test host over SSH. Use it for live `mmproj-{BF16,Q8_0}.gguf` parity against `llama.cpp`, 64 GiB simulated UMA (`GENIE_EXPERT_CACHE_BYTES=30GiB`), and `mmmu-pro` evaluation after explicit user approval to download real `mmproj` weights.

```sh
# Workspace formatting, lint, and commit checks (local)
make lint
make lint commits origin/main

# Targeted Rust unit and Metal device tests (local)
cargo test -p blocks --lib
cargo test -p vision --lib
MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test vision_parity
MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test synthetic_6l
cargo test -p engine --features device-tests --lib deepseek_v4_flash
cargo test -p server --lib deepseek_v4
cargo test -p genie --bin genie gguf

# Shipped Metal kernel verification and negative controls (local)
make verify
make verify negative-control

# Benchmark harness tests (local)
make test harness
```

### Project Structure

- `crates/models/blocks/src/gguf.rs` — GGUF v3 header/tensor parsing and `mmproj` metadata inspection helpers.
- `crates/models/deepseek_v4_flash/src/` — `deepseek41v` `mmproj` config, image preprocessor (`plan_grid` + `preprocess`), Metal ViT/Aligner weight loader & forward pass (`vision.rs`), and multimodal `forward_batch` (`exp_probs_b_vl` + `engram_keep` + `DEAD` history).
- `crates/engine/src/deepseek_v4_flash_resident.rs` — multimodal prompt admission, visual encoding, content-addressed prefix caching, and unified UMA accounting with `mmproj`.
- `crates/genie/src/{main.rs,planner.rs,hub.rs}` — `--mmproj` / `--no-vision` CLI/env wiring, header-verified auto-discovery, UMA planning, and GGUF-only HF repo guidance.
- `tools/bench/bench/{config.py,models.py,runner.py}` — `mmproj_file` catalog wiring and `mmmu-pro` benchmarking for `deepseek-v4.1-flash-*`.
- `docs/serve.md` & `README.md` — multimodal GGUF usage and `--mmproj` documentation.

### Code Style

Follow repository Rust and Metal conventions in [`AGENTS.md`](../AGENTS.md) (American English identifiers, `UpperCamelCase` single-cap acronyms like `Bf16`/`Gguf`/`Vit`, `Result` for all fallible paths, `#[repr(C)]` + `size_of::<T>()` for Metal constant buffers):

```rust
/// Result of header-verified `mmproj` candidate discovery for `DeepSeek-V4.1-Flash`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmprojDiscovery {
    /// Vision disabled explicitly (`--no-vision`) or no compatible `mmproj` found.
    Disabled,
    /// Single or auto-selected compatible `deepseek41v` `mmproj` GGUF file.
    Selected {
        path: PathBuf,
        precision: MmprojPrecision,
        auto_selected_from: usize,
    },
}
```

### Implementation Plan

Task DAG (T1, T2, and T3 have disjoint ownership and run in parallel):

- [x] **T1 · `mmproj` GGUF header metadata & header-verified auto-discovery**
      Blocked by: None
      Owns: `crates/models/blocks/src/gguf.rs`
      Gate: review
      Acceptance: Parse `clip.*` metadata and tensor dtypes from GGUF headers without loading tensor payloads. Implement `MmprojHeaderMetadata`, `MmprojPrecision::{Bf16, Q8_0}`, `MmprojDiscovery`, `inspect_mmproj_gguf`, and `discover_compatible_mmproj`. Filter candidates by `general.type == "mmproj"`, `clip.projector_type == "deepseek41v"`, `projection_dim == expected_hidden_size`, and `{BF16, Q8_0}` matrix dtypes. Select highest precision (`BF16 > Q8_0`, largest size tie-breaker) when multiple compatible files exist, and ignore unrelated or incompatible projectors.
      Verify: `cargo test -p blocks --lib gguf`

- [x] **T2 · `deepseek41v` image preprocessor (`plan_grid` + `preprocess`)**
      Blocked by: None
      Owns: `crates/models/deepseek_v4_flash/src/vision_preprocess.rs`
      Acceptance: Match `llama.cpp` `mtmd_image_preprocessor_deepseek41v` on grid dimensions, token count `n_llm_h * (n_llm_w + 1) + 2`, bicubic resize via `vision::resample::resample_bicubic`, centered `(127, 127, 127)` gray pad with half-to-even rounding, `(x / 255 - mean) / std` normalization, BF16 RNE rounding, and `SHA-256` content+geometry digest across tiny (`< min_pixels`), portrait, landscape, and extreme aspect ratios.
      Verify: `cargo test -p deepseek_v4_flash --lib vision_preprocess`

- [x] **T3 · Multimodal `forward_batch` (`exp_probs_b_vl`, `engram_keep=0`, `DEAD` history)**
      Blocked by: None
      Owns: `crates/models/deepseek_v4_flash/src/{model.rs,engram.rs,cache.rs}`, `crates/models/deepseek_v4_flash/tests/synthetic_6l.rs`
      Gate: review
      Acceptance: Support mixed token and embedding segments in `DeepSeekV4FlashModel` while keeping text-only `forward_batch` zero-overhead. Route image segments with `layer.exp_probs_b_vl` when present and text segments with `layer.exp_probs_b`. Record `DEAD` (`-1`) in Engram n-gram history across image positions (cascading into the first `1..3` following text tokens) and pass `engram_keep = 0.0` for image positions (`1.0` for text). Pass synthetic 6L multimodal parity (resident, prefix snapshot restore, and `MoeSlotPool` streamed) under `MTL_DEBUG_LAYER=1`.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test synthetic_6l`

- [x] **T4 · Metal `deepseek41v` ViT encoder & aligner (`BF16` + `Q8_0`)**
      Blocked by: T1, T2
      Owns: `crates/models/deepseek_v4_flash/src/{vision.rs,lib.rs,config.rs}`, `crates/models/deepseek_v4_flash/tests/vision_parity.rs`
      Gate: review
      Acceptance: Load all 298 tensors for both `BF16` and `Q8_0` `mmproj` GGUF files via `blocks::gguf` with load-time shape and dtype validation. Execute patch embedding, 32 native-resolution ViT blocks (`vision_axial_rope`, `vision_seg_attention*`, `rmsnorm`, `swiglu`), `post_ln`, zero-padded `3x3` spatial unfold, 2-layer `vision_gelu_exact` MLP, and reading-order sentinel assembly (`img_start`, `img_end`, `image_newline`). Match an independent FP64 CPU reference on synthetic `BF16` (`cos_sim >= 0.999`) and `Q8_0` (`cos_sim >= 0.995`) fixtures under `MTL_DEBUG_LAYER=1`, with bounded or releasable transient scratch.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test vision_parity`

- [x] **T5 · Engine multimodal admission, content-addressed prefix cache & UMA accounting**
      Blocked by: T3, T4
      Owns: `crates/engine/src/{config.rs,deepseek_v4_flash_resident.rs,startup_log.rs}`
      Gate: review
      Acceptance: Add `mmproj_path: Option<PathBuf>` and `disable_vision: bool` on `EngineConfig` (keeping `EngineOpenOptions: Copy`). Open optional `DeepSeekV4VisionEncoder` in `DeepSeekV4FlashResident` with zero vision UMA when absent or disabled, log selected `mmproj` precision and bytes in the startup banner, and account for `mmproj` resident bytes in unified UMA budgeting (`MoeSlotPool`, `MemoryGuard`, Engram LRU). Lower single-image and multi-image `ContentPart::Visual` inputs (rejecting video frames and `> max_images`) into `<｜deepseek_image｜>` spans. Key visual prompts in RAM and ColdTier prefix caches by `SHA-256` content+geometry digests, and verify `c = 4` mixed text+image continuous batching parity plus `thinking_budget`, `reasoning_effort`, and DSML compatibility.
      Verify: `cargo test -p engine --features device-tests --lib deepseek_v4_flash`

- [x] **T6 · CLI `--mmproj` / `--no-vision`, UMA `plan`, `attach`, `hub` & docs**
      Blocked by: T1, T5
      Owns: `crates/genie/src/{main.rs,planner.rs,hub.rs,launchd.rs,models.rs}`, `docs/serve.md`, `README.md`
      Acceptance: Wire `--mmproj <path>` (`GENIE_MMPROJ`) and `--no-vision` (`GENIE_NO_VISION`) across `generate`, `serve`, `start`, `attach`, `plan`, and `launchd`. Enable `--image` (and reject `--frames`) on `genie generate` for `DeepSeek-V4.1-Flash`. Include `mmproj` weight bytes in `planner::ModelProfile` and UMA planning. Update `HfDownloadError::GgufOnlyRepo` guidance to include optional `--include "mmproj-*.gguf"` and `--mmproj`, and document multimodal GGUF usage in `docs/serve.md` and `README.md`.
      Verify: `cargo test -p genie --bin genie gguf && make lint`

- [x] **T7 · Benchmark harness (`tools/bench`) `mmproj` & `mmmu-pro` wiring**
      Blocked by: T6
      Owns: `tools/bench/bench/{config.py,models.py,runner.py}`, `tools/bench/tests/test_deepseek_v4_bench.py`
      Acceptance: Populate `mmproj_file` on `deepseek-v4.1-flash-iq1m` and `deepseek-v4.1-flash-iq2xxs` in `MODEL_CATALOG`, wire `mmproj` download and HF cache symlinking in `models.py`, pass `--mmproj` when launching `genie` and `llama.cpp` servers in `runner.py`, and pass dry-run unit tests for `mmmu-pro` and `vision` suites.
      Verify: `make test harness`

- [x] **T8 · Live M2 Ultra real-weight parity & `mmmu-pro` validation**
      Blocked by: T6, T7
      Owns: `specs/2026-12-26-deepseek-v4-1-flash-gguf-vision.md`
      Gate: review
      Acceptance: After explicit user approval to download real `mmproj` files on the remote M2 Ultra host, verify multimodal logit and greedy token parity against `llama.cpp` (`llama-mtmd-cli` / `llama-server`) for both `BF16` and `Q8_0` `mmproj`, verify `Q8_0` `mmproj` + `GENIE_EXPERT_CACHE_BYTES=30GiB` peak `phys_footprint` without raising `iogpu.wired_limit_mb`, complete a live `mmmu-pro` evaluation slice, and record verified results in this spec.
      Verify: Remote M2 Ultra live parity check over SSH + `tools/bench` `mmmu-pro` run + `make lint && make verify && make verify negative-control`

#### Verified Hardware Results (T8, Apple M2 Ultra 192 GiB, stock `iogpu.wired_limit_mb = 0`)

- **Real-weight parity (`DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M` + `Engram-IQ4_NL`, greedy `temperature = 0`, chat mode)**:
  - Single non-square `640x480` 4-quadrant image: Genie (`auto-BF16` and explicit `Q8_0`) and `llama.cpp` (`BF16` and `Q8_0`) all produced exact `245` prompt tokens and character-for-character identical output (`Top-left: red, top-right: green, bottom-left: blue, bottom-right: yellow.`).
  - Multi-image (`2x 336x336` striped comparison): Genie (`BF16` and `Q8_0`) and `llama.cpp` (`BF16` and `Q8_0`) all produced exact `405` prompt tokens and character-for-character identical output across both images.
  - CLI `genie generate --image` auto-selected `BF16` over `Q8_0`, planned `640x480 -> 644x490` (`grid h=12 w=16`, `206` vision tokens), and matched all four quadrant colors.
  - Multi-turn same-image follow-up hit Genie's content-addressed visual prefix cache (`cached_tokens = 244 / 280` and `208 / 222`), cutting end-to-end latency from `7.54s` to `1.14s` (`6.6x`) and `10.78s` to `1.01s` (`10.7x`).
- **64 GiB simulated UMA (`Q8_0` `mmproj` `494.0 MiB` + `GENIE_EXPERT_CACHE_BYTES=30GiB`, stock `iogpu.wired_limit_mb = 0`)**:
  - Measured via `proc_pid_rusage`: resident worker `phys_footprint = 37.57 GiB`, peak `lifetime_max_phys_footprint = 37.58 GiB` (`RSS = 36.61 GiB`), staying within macOS's stock 60% anonymous VM ceiling on 64 GiB systems with `0.01 GiB` transient ViT scratch delta.
- **Live `mmmu-pro` evaluation slice (`tools/bench`, 10 items, `seed = 42`, `eval-reasoning-effort = low`, `max_tokens = 2048`, `concurrency = 2`, `BF16` `mmproj`)**:
  - Initial run: Genie scored `66.67%` (`6/9` graded, `20.1` agg tok/s, median latency `76.1s`, `0` repetition collapse, `0` CJK drift, `0` empty answers), while `validation_Biology_21` (`1.14 MiB` JSON body with `892,604`-byte inline PNG) hit the pre-existing `1 MiB` `crates/server` HTTP body cap (`HTTP 413`).
  - After adding the route-scoped `32 MiB` inline-image body cap (`DEFAULT_IMAGE_MAX_BODY_BYTES`, keeping pure-text requests at `1 MiB`), re-testing `validation_Biology_21` live on M2 Ultra returned `HTTP 200` in `64.56s` (`654` prompt tokens, `186` completion tokens, exact answer `'F' == gt 'F'`), while an identical-size `1.14 MiB` plain-text request still returned `HTTP 413`, bringing Genie to `70.00%` (`7/10`) overall.
  - `llama.cpp` (`baseline`): `50.00%` (`5/10` overall, `44.44%` / `4/9` on the initial 9-item intersection, median latency `90.5s`); Genie achieved `+20.00 pp` overall (`+22.22 pp` paired) accuracy and `1.14x` latency speedup on the shared slice.

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Extend the synthetic GGUF fixture builder in `crates/models/deepseek_v4_flash/tests/synthetic_6l.rs` to write optional `blk.{i}.exp_probs_b_vl.bias` tensors and add a synthetic `deepseek41v` `mmproj` GGUF writer supporting both `BF16` and `Q8_0` matrix payloads so all local unit, device, and integration tests run offline without downloading multi-hundred-MiB checkpoints.

#### Unit tests
- `crates/models/blocks`: `2026-12-26` - target >= 90% on new `mmproj` GGUF header inspection and discovery paths (`inspect_mmproj_gguf`, `discover_compatible_mmproj`, single/multi-candidate priority `BF16 > Q8_0`, cross-model projector rejection, unsupported dtype rejection, corrupt header fail-fast).
- `crates/models/deepseek_v4_flash`: `2026-12-26` - target >= 90% on `vision_preprocess` (`plan_grid`, `preprocess`, extreme aspect ratios, `< min_pixels` upscaling, half-to-even gray-127 padding, BF16 RNE rounding, `SHA-256` content+geometry digest) and `vision` weight validation + FP64 CPU reference parity (`BF16` and `Q8_0`).
- `crates/engine`: `2026-12-26` - target >= 85% on `EngineConfig` validation (`mmproj_path`, `disable_vision`), `--max-images` limit rejection, video-frame rejection, text-only refusal of image inputs when vision is absent or disabled, and `startup_log` formatting.
- `crates/genie`: `2026-12-26` - target >= 85% on `--mmproj` / `GENIE_MMPROJ` and `--no-vision` / `GENIE_NO_VISION` CLI/env parsing across `generate`, `serve`, `start`, `attach`, `plan`, `launchd`, `planner` UMA accounting, and `hub.rs` GGUF-only error guidance.
- `tools/bench`: `2026-12-26` - target 100% pass across existing + new `test_deepseek_v4_bench.py` dry-run tests covering `mmproj_file` caching, `--mmproj` server flags, and `mmmu-pro` / `vision` suite resolution.

#### Integration tests
- `crates/models/deepseek_v4_flash/tests/vision_parity.rs`: Synthetic `BF16` and `Q8_0` `deepseek41v` `mmproj` Metal forward pass vs independent FP64 CPU reference under `MTL_DEBUG_LAYER=1` (`cos_sim >= 0.999` BF16, `>= 0.995` Q8_0) plus negative-control perturbation rejection.
- `crates/models/deepseek_v4_flash/tests/synthetic_6l.rs`: Mixed `[text, image_block, text]` multimodal forward parity verifying `exp_probs_b_vl` routing divergence vs `exp_probs_b`, `DEAD` (`-1`) Engram n-gram cascade across the first `1..3` post-image text tokens, `engram_keep = 0.0` invariance on image rows, prefix snapshot capture/restore across image spans, and `MoeSlotPool` NVMe streaming 100% greedy parity.
- `crates/engine/src/deepseek_v4_flash_resident.rs` (`--features device-tests`): Concurrent `c = 4` mixed text + image continuous batching parity vs `c = 1`, RAM + ColdTier prefix cache reuse across multi-turn image conversations, negative-control cache separation for two different images with identical dimensions, and `reasoning_effort` / `thinking_budget` / DSML compatibility on multimodal turns.
- `crates/server`: Multimodal request routing through OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages with `DeepSeekV4` parser and `400` error behavior when vision is disabled.

#### e2e tests
- Local macOS gate: `make lint && make lint commits origin/main && make test harness && make verify && make verify negative-control` (0 regressions across all 40+ shipped Metal verification suites).
- Remote M2 Ultra gate: End-to-end multimodal inference on real `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M` + `Engram-IQ4_NL` + `mmproj-{BF16,Q8_0}.gguf` comparing Genie vs `llama.cpp` (`llama-mtmd-cli` / `llama-server`), 64 GiB simulated UMA (`GENIE_EXPERT_CACHE_BYTES=30GiB`) peak `phys_footprint` check with `Q8_0` `mmproj`, and live `mmmu-pro` evaluation via `tools/bench`.

## Alternatives

- **Naive largest-file selection for multiple `mmproj-*.gguf` files**: Rejected. Choosing purely by filename and byte size can pick an unrelated model's projector or an unsupported `F32` file in a shared download directory. Filtering by GGUF header metadata (`clip.projector_type == "deepseek41v"`, `projection_dim`, supported dtypes) before picking highest precision / largest size keeps zero-friction UX without cross-model misloads.
- **Add `--mmproj-hf-file` in `v2a`**: Rejected for `v2a`. `--model` and `--ple` currently require local paths on GGUF-only repos; adding a one-off HF single-file downloader only for `mmproj` creates an asymmetric CLI and control-socket surface. Unified HF multi-quant GGUF pulling (covering backbone, PLE, and `mmproj` together) belongs in its own spec.
- **Support `BF16` `mmproj` only**: Rejected. Supporting `Q8_0` alongside `BF16` reuses existing `ggml_linear` `Q8_0` Metal kernels with minimal code while saving ~433 MiB resident UMA on 64 GiB Apple Silicon machines.
- **Fail fast when multiple compatible `mmproj` files exist in one folder**: Rejected. Users downloading `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` often have both `BF16` and `Q8_0` side by side; selecting the highest-precision compatible projector and logging the choice + `--mmproj` override gives a smoother default.

## Open Questions

- None. All `v2a` scope, discovery, precision, and CLI boundaries are resolved; detailed task breakdown and Metal kernel sizing belong to `my-plan`.
