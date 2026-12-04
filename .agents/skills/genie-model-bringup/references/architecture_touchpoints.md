# Genie Architecture Touchpoints for New Model Bring-Up

Use this checklist to wire a new model architecture cleanly across Genie's workspace without breaking crate boundaries or regressing shipped models.

## 1. Reusable Shared Building Blocks (Check Before Writing New Code)

| Layer | Crate / Path | Reusable Primitives |
| --- | --- | --- |
| **Model-agnostic blocks** | `crates/models/blocks/src/` | `moe.rs` (router/top-k/aux helpers), `swa.rs` (sliding window & ring math), `shortconv.rs` (causal lag buffers), `looped.rs` (`LoopSchedule`, `expert_residency_order()`), `attn_res.rs` (depth-wise residual attention) |
| **Metal linear & quant** | `crates/metal/src/nn/` | `linear_dispatch` (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, `F32`), Apple8 half-MMA, Apple10 Metal 4 TensorOps (`nn_linear_tensor.{metal,tensor}`, `nn_mla_tensor.{metal,tensor}`, `Q4F16`, `W4A8`, `BF16`), `Device::buffer_zero_copy_readonly` (`mmap` zero-copy), `F_NOCACHE` `io.rs` |
| **Metal MoE, MLA, DSA & attention** | `crates/metal/kernels/` | `nn_moe_grouped.metal` (512E indirect GEMV + `{128,64,32,16}` bucketed GEMM + `ClampedSwiGlu` + fused Combine), `nn_mla.{metal,tensor}` + `nn_mla_tensor.{metal,tensor}`, `nn_dsa_indexer.metal`, `nn_ihc_engram.metal`, `nn_attn_paged.metal`, `nn_attn_relpos_prefill.metal`, `nn_gdn.metal`, `nn_mrope.metal`, `nn_vision{,_tensor}.metal`, `nn_state_codec.metal` |
| **Prefix & KV cache** | `crates/cache/` | `#![forbid(unsafe_code)]` `RadixCache`, `KvPagePool` (`page_size = 32`, `Bf16`/`Int8`), COW tail pages, LPM scheduling, SSD cold tier |
| **Speculative runtime** | `crates/spec/` | `tree.rs` (equal-width best-first verify trees), `verify_budget.rs` (online sparse-MoE verify budget), `block_loop.rs`, `policy.rs`, `gate.rs` |
| **Vision preprocessing** | `crates/vision/` | Header-only image/frame budget planner, resize/patch grid planning, HTTP(S)/data-URI image loading |

## 2. Where a New Model Plugs In

| Step | Files to Add / Update | Contract |
| --- | --- | --- |
| **New model crate** | `crates/models/<arch>/` + workspace `Cargo.toml` | Owns `config.rs`, `weights.rs` (safetensors + zero-copy `mmap`), `model.rs`, optional `vision.rs`, and model-specific Metal glue (if any). Keep `#![forbid(unsafe_code)]` except a minimal `mmap.rs` if needed. |
| **Model detection & CLI** | `crates/genie/src/main.rs`, `crates/genie/src/adapter.rs` | Detect `model_type` / `architectures` from `config.json`, exclude external NVMe tables (`engram-store.json`) from `probe_auto_context_input` GPU weight budgeting, route bundled drafters through unified `--speculative*` + `discover_model_speculator` (`<model>/speculator/` -> `speculative_config.model` -> `<model>/dfly/`), handle `--kv-format`, `--activation-format`, `--no-speculative`, `--no-expert-streaming`. |
| **Resident execution** | `crates/engine/src/<arch>_resident.rs` (or shared trait adapter) + `crates/engine/src/startup_log.rs` | Iteration-level continuous batching, EWMA chunked prefill (`scheduler_policy.rs`), RAM radix prefix cache + `cache::cold::ColdTier` SSD backing (scoped by `NamespaceDigest`, `cold_dir_optional` fallback, clean `Drop` shutdown, `PrefixCacheSummary.cold_tier`), VM pressure guard (`memory_guard.rs`), and unified `genie: startup` telemetry line. |
| **Thinking & framing** | `crates/engine/src/thinking.rs`, `crates/server/src/parsers/` | Chat template framing, thinking start/end delimiters & budget closure (`thinking_budget`, `preserve_thinking`), and tool-call parser matching the model's exact markup. |
| **HTTP protocols** | `crates/server/src/{protocol,api,anthropic,responses}.rs` | Must work seamlessly across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages (SSE streaming, usage telemetry, cached token reporting, multimodal `image_url`). |
| **Converter** | `tools/convert/` (`manifest_<arch>.toml`, `cli.py`) | Mixed-precision rules (`q4`/`q4-dynamic`..`q8-dynamic`), AWQ calibration targeting, `--speculator` bundling, and `0` BF16 ULP validation against `mlx`. |
| **Verification & bench** | `tools/verify/`, `tools/bench/bench/config.py` | Register any new generic Metal kernel in `make verify` (+ negative control), and add a model catalog entry in `tools/bench/` for apples-to-apples multi-engine benchmarking. |

## 3. Two-Tier Ownership, Dual-Tier Metallib & Extension Touchpoints

- **Never put model-brand identifiers** (e.g. `inkling2_*`, `hy4_*`) into `crates/metal`. Name kernels and dispatch helpers strictly by operator mechanism, precision, and schedule (`<op>[_<subop>]_[<w_dtype>_][<a_dtype>_][<schedule>][_m<tile>|_r<rows>]`).
- **Never mutate an existing tuned kernel** or dispatch threshold in place for a new model's unusual shape if it could regress shipped models; add a shape-/tier-gated variant and verify both old and new canonical shapes.
- **Dual-tier `.tensor` sidecar separation (`hack/lib/build-metallib.sh`)**: Any shader using Metal 4 `mpp::tensor_ops` MUST live in a dedicated `<stem>_tensor.metal` file paired with `<stem>_tensor.family` and `<stem>_tensor.tensor` (`genie-tensor.metallib`, Apple10+ `-std=metal4.0`). Keep universal Metal 3 shaders in `<stem>.metal` (`genie.metallib`) and run `make build metallib` so both libraries and `TENSOR_KERNEL_FUNCTIONS` / sibling stem constants match with zero compiler warnings.
- **MoE & linear extension touchpoints**: When adding a new `MoeActivationKind` variant or raising `MAX_MOE_EXPERTS`, update `crates/metal/src/nn/relpos_prefill.rs` (`MoeTensorPrefillScratch::tiles_128` requires `+ MAX_MOE_EXPERTS` tile-header headroom, and `MOE_SCAN_4B_E512_KERNEL` / `16`-SG routers handle `E > MAX_MOE_EXPERTS_BASE`) AND `crates/metal/kernels/nn_linear_tensor.metal` (`nn_tensor_eval_pair`) alongside `nn_moe_grouped.metal` / `nn_moe_grouped` (`crates/metal/src/nn/moe.rs`).
- **Check `wrapper_fallbacks` and mixed-precision `required_*_kernels()`**:
  - Update `wrapper_fallbacks` in `crates/metal/src/nn.rs` whenever opening auxiliary `MTLCommandQueue` handles (e.g. concurrent vision queues), or new TensorOps kernels silently fall back to scalar paths.
  - Verify `required_<model>_kernels()` covers **both** target trunk formats AND any bundled speculator's weight formats: e.g. a `Q8G64` target with a `Q4G64` drafter MUST include `Q4_ROW` / `Q4_SKINNY` / `Q4_DECODE_*` kernels, or draft decode silently falls back to scalar `q4_matmul` (`6.0×` slowdown measured).
