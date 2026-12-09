# Spec: Typed Activation Views, Bit-Width-Templated Small-M Kernels, and Roofline Verification Gates

Status: Shipped
Type: Feature

## Summary

This enhancement hardens Genie's Metal kernel layer and verification gates across three horizontal axes. First, it replaces untyped `(&Buffer, bool)` activation staging with zero-cost strongly typed activation views across `crates/metal`, `crates/engine`, and all model crates. Second, it unifies Apple10 small-M (`M <= 32`) TensorOps linear kernels across `Q4G64`, `Q5G64`, `Q6G64`, and `Q8G64` behind one bit-width-templated Metal 4 implementation. Third, it adds a precision-matrix parity sweep and a hardware-sensed cold-DRAM Roofline gate to `tools/verify`.

## Motivation

Mixed-precision dynamic checkpoints (`Q4` routed experts, `Q6` attention and shared MLP, `Q8` hyper-connections, `BF16` routers) repeatedly expose three preventable defect classes during model bring-up:

- **Activation layout and padding bugs**: Passing an MXU even/odd nibble-deinterleaved `f16_g64` buffer to a contiguous raw-FP16 TensorOps kernel silently corrupts logits. Passing an unpadded fused-epilogue buffer (`0..rows`) into cooperative `matmul_tensor` (which binds a 2D DMA descriptor over `BM = 32/64/128` rows) reads stale `NaN`/`Inf` tail memory. Overloading `LinearScratch.row_sums` for both `Q4SkinnyF16` row sums and `W4A16_MXU` `float2` scales risks under-sized buffers (`minicpm5` allocates `8×` fewer bytes than `w4a8_scales_bytes`).
- **Per-bit-width kernel drift**: `Q5G64` lacks small-M TensorOps kernels completely. `Q6G64` lacks `m16_sk8_part` and `hc_up_gated_mix`. `Q8G64` lacks `sk4_r8`, `sk8_r8`, and `gate_up_swiglu`. Every missing cell forces silent fallback to slow paths until late benchmark profiling catches it.
- **Late manual performance discovery**: `tools/verify` checks numerical parity, but does not sweep all four affine bit widths across small-M boundaries or enforce a physical UMA Roofline floor against the active GPU.

### Goals

- Make activation format confusion (`F32`, `RawF16`, `RawBf16`, `SkinnyF16`, `MxuF16G64`, `W4A8Int8`), overlapping same-buffer sub-views, and missing zero-padded tail rows fail at compile time or before GPU dispatch.
- Complete an Expand–Migrate–Contract rollout across `crates/metal`, `crates/engine`, `crates/models/ane`, and all six model crates (`qwen4`, `qwen3_5`, `inkling2`, `hy4_flash`, `dflash2`, `minicpm5`), removing `LinearScratch.activation_ready: bool` completely.
- Consolidate Apple10 small-M (`M = 2..=32`) affine-g64 TensorOps kernels (`sk{4,8}_r8`, `sk{4,8}_m16`, `sk4_m32`, `sk{4,8}_r32`, `m16_sk8_part`, `gate_up_swiglu`, `hc_up_gated_mix`) behind one templated MSL unpacker covering `Q4G64`, `Q5G64`, `Q6G64`, and `Q8G64` with zero regression (`<= 2%`) on existing `Q6`/`Q8` latencies.
- Add a shipped-metallib precision-matrix parity suite (`affine_g64_small_m_matrix`) and a hardware-sensed cold-DRAM Roofline companion gate (`make verify roofline`, wired into `make ci`) with working `--negative-control` rejection.
- Target users: Genie kernel engineers, model bring-up engineers, and release verifiers working on local Apple Silicon macOS hosts.

### Non-Goals

- Changing external OpenAI, Anthropic, Hugging Face checkpoint, or CLI flags.
- Replacing Apple7–Apple9 `BaselineMma` or `HalfMma` kernels with Metal 4 TensorOps paths.
- Auto-tuning dispatch thresholds from model traces or hardcoding per-chip GB/s constants.
- Adding external Cargo crates or Python dependencies.
- Implementing Qwen4 prefill architecture overhauls (QSA 8-row tile union, Q6/Q8 weight repacking, async cross-chunk PLE read-ahead, BF16 residual streams, or paged KV pools); those belong to a separate follow-up spec built on top of this foundation.

## Proposal

Introduce three layered guarantees across `crates/metal`, all workspace model crates, and `tools/verify`:

1. **Typed activation views and split scratch capacity**: Separate unpopulated scratch capacity (`LinearScratch`, with distinct `skinny_row_sums` and `mxu_or_w4a8_scales` buffers) from populated typed activation inputs (`LinearInput` holding value-owned ref-counted `Buffer` handles for `F32Act`, `RawF16Act`, `RawBf16Act`, `SkinnyF16Act`, `MxuF16G64Act`, and `W4A8Int8Act`). Distinguish valid `rows` from `zero_padded_rows` on `RawF16Act` so unpadded fused small-M producers feed `sg_tensor` directly while cooperative `matmul_tensor` enforces `zero_padded_rows >= q4_tensor_padded_rows(rows)`.
2. **Templated small-M Metal 4 kernels**: Unify `Q4/Q5/Q6/Q8` small-M `execution_simdgroup` kernels inside `crates/metal/kernels/nn_linear_tensor.metal` using `template <uint BITS>` with specialized `Q5G64` 80-bit (`2.5 u32`) 3-word window addressing and branchless FP16 exponent injection. Atomically migrate `Q6` `M = 9..=32` kernels out of `nn_relpos_attention_split.metal` to prevent duplicate symbols in `genie-tensor.metallib`.
3. **Precision-matrix parity and cold-DRAM Roofline gate**: Keep `make verify` focused on fast deterministic parity (adding `affine_g64_small_m_matrix` and dual `KERNEL_METALLIB` + `TENSOR_METALLIB` digests). Add `make verify roofline` and `make verify roofline-negative-control` using `device.encode_plain()` + `finish_timed()` over a `>= 256 MiB` cold-DRAM ring against live Read-Only `B_meas` and compute `T_meas` probes, wired into `make ci`.

### User Stories

#### Story 1
As a model bring-up engineer wiring mixed-precision layers (`Q4/Q5/Q6/Q8/BF16`), I want the Rust type system to reject mixing `MxuF16G64Act`, `RawF16Act`, `RawBf16Act`, and under-padded views, so layout and tail-padding bugs fail before GPU execution.

#### Story 2
As a Metal kernel engineer, I want one bit-width-templated small-M TensorOps implementation covering `Q4/Q5/Q6/Q8`, so scheduling or epilogue improvements automatically cover all four bit widths without diverging copies.

#### Story 3
As a release engineer running `make verify` and `make ci`, I want automated FP64 parity across the `Q4/Q5/Q6/Q8 × small-M/tail` matrix and a hardware-sensed cold-DRAM Roofline gate, so slow-path fallbacks fail in seconds before any long benchmark runs.

### Core Features & Acceptance Criteria

1. **Typed Activation Views (`crates/metal/src/nn/activation.rs`)**
   - Define value-held (cheap ref-counted `Buffer` clone) view structs: `F32Act`, `RawF16Act`, `RawBf16Act`, `SkinnyF16Act`, `MxuF16G64Act`, `W4A8Int8Act`, and enum `LinearInput`.
   - `RawF16Act` tracks both `rows` and `zero_padded_rows` (`rows <= zero_padded_rows`, `buf.len() >= zero_padded_rows * cols * 2`). `encode_f32_to_f16_into` sets `zero_padded_rows = q4_tensor_padded_rows(rows)`. Fused unpadded epilogues and `byte_slice` tail views set `zero_padded_rows = rows`.
   - `sg_tensor_*` kernels require only `rows` (removing the artificial `16`-row / `32`-row host guard in `check_q8_tensor_buffers` and `linear_dispatch.rs`). Cooperative `matmul_tensor*` kernels enforce `require_zero_padded_rows(q4_tensor_padded_rows(rows))`.
   - Multi-buffer views (`SkinnyF16Act`, `MxuF16G64Act`, `W4A8Int8Act`) validate that byte ranges do not overlap when both `Buffer` handles share the same underlying Metal allocation (`std::ptr::eq(a.raw_buffer(), b.raw_buffer())`).
   - `LinearScratch` separates `skinny_row_sums` from `mxu_or_w4a8_scales`.
   - All six model crates (`qwen4`, `qwen3_5`, `inkling2`, `hy4_flash`, `dflash2`, `minicpm5`), `crates/models/ane`, and `crates/engine/src/qwen4_resident.rs` migrate off `activation_ready: bool`. The live `total_rows.next_multiple_of(32)` under-allocation guard in `crates/models/qwen4/src/model.rs` is fixed to `q4_tensor_padded_rows(total_rows)`.

2. **Bit-Width-Templated Small-M TensorOps Kernels (`crates/metal/kernels/nn_linear_tensor.metal`)**
   - Provide one `template <uint BITS>` affine-g64 unpacker covering `BITS ∈ {4, 5, 6, 8}`.
   - Specialize `BITS == 5` group addressing on `(cx >> 1) * 5 + (cx & 1) * 2` (`3` `u32` loads per row per group, shifting the 80-bit window by `(cx & 1) * 16`) with branchless FP16 exponent injection (`0` `uitofp` ops) to stay below the Apple10 `104`-VGPR `SK = 8` occupancy cliff.
   - Declare `threadgroup` partial buffers in `template [[host_name(...)]] kernel void` functions (never inside non-`kernel` MSL helpers).
   - Instantiate `Q4`, `Q5`, `Q6`, and `Q8` across `sk4_r8`, `sk8_r8`, `sk4_m16`, `sk8_m16`, `sk4_m32`, `sk4_r32`, `sk8_r32`, `m16_sk8_part`, `gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, and `hc_up_gated_mix_q{4,5,6,8}_g64_m16`.
   - Atomically move `q6_matmul_sg_tensor_sk{4_m32,8_m16,4_r32,8_r32}` from `nn_relpos_attention_split.metal` into `nn_linear_tensor.metal` so `genie-tensor.metallib` links cleanly with zero duplicate symbols.
   - Update all four Rust registration sites: `TENSOR_KERNEL_FUNCTIONS`, `KernelFamily::classify`, `linear_dispatch.rs` (`K_Q{5,6,8}_SKINNY_TENSOR` split from `BaselineMma`/`HalfMma`), and `shipped_kernel_names_forbid_small_m_row_count_tokens` (adding `RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS` and `QUANT_TENSOR_KERNELS`).
   - Benchmark non-MXU `Q4` `sg_tensor_sk{4,8}_r8` head-to-head against `Q4SkinnyF16` (`S = 8`) before changing `Q4G64` `M = 2..8` routing. Existing `Q6` and `Q8` latencies remain within `<= 2%`.

3. **Precision-Matrix Parity & Hardware-Sensed Roofline Gate (`tools/verify`)**
   - Report both `KERNEL_METALLIB` and `TENSOR_METALLIB` SHA-256 digests in `tools/verify` JSON output.
   - Add `affine_g64_small_m_matrix` parity suite sweeping `Q4/Q5/Q6/Q8`, `M ∈ {1, 2, 7, 8, 9, 14, 16, 17, 32, 35, 129, 140}`, `K ∈ {64, 128, 2048, 8192}`, unaligned `N ∈ {17, 33, 130, 132, 2560, 4100}`, stale `0x7E00` (`f16::NAN`) tail-row poisoning, and a 1-bit-shifted `Q5` negative control.
   - Add `genie-verify roofline` (invoked via `make verify roofline` and `make verify roofline-negative-control`, with `make verify roofline` added to `hack/ci.sh`).
   - Rotate Read-Only `uint4` streaming `B_meas` and `M ∈ {1, 8, 16}` linear probes across a cold-DRAM ring (`>= 256 MiB`, capped at `device.recommended_max_working_set_bytes() / 4`), batching `>= 16` dispatches inside `device.encode_plain()` + `finish_timed()` (immune to `GENIE_TRACE_ATTRIBUTION`).
   - Probe live matrix compute throughput `T_meas` (`matmul2d` on Apple10, `mma` on Apple7–Apple9) and gate `M = 512` against `min(B_meas, T_meas * weight_bytes / (2 * M))`. Gate narrow `m16_sk8_part` via its fused HC consumer.
   - `--negative-control` forces slow `Row` fallback on `M = 16` (1/16 weight-reuse ceiling across `TensorOps`, `HalfMma`, and `BaselineMma`) and `Q4Scalar` perturbation on `M = 1`, proving exit code `1`.

### Notes / Constraints / Caveats

- **Locked Decision 1**: Migrate all six model crates plus `ane` and `engine` in one Expand–Migrate–Contract cycle and remove `activation_ready: bool` completely.
- **Locked Decision 2**: Keep `make verify` focused on fast deterministic parity (`kernels`). Expose `make verify roofline` and `make verify roofline-negative-control` as companion targets and run `make verify roofline` inside `hack/ci.sh`.
- **Execution environment**: All build, lint, test, and Metal verification commands run locally on an Apple Silicon macOS host (`Apple M5 Max`, `apple10 / metal4`).
- **Dual-tier compatibility**: Apple7–Apple9 devices without Metal 4 `matmul2d` cleanly skip Apple10-only TensorOps suites while executing generic parity and Roofline gates.
- **Clean metallib validation**: Validate dual-tier metallibs with `make lint metallib` (which compiles in a temp directory) instead of `make build metallib` (which writes untracked files into `crates/metal/kernels/build/`).

### Boundaries

- **Always:**
  - Keep `crates/metal` 100% model-agnostic; name kernels by mechanism, precision, and tile/row schedule (`_r<rows>` for `< 16`, `_m<tile>` for `>= 16`).
  - Document every intentional non-fast fallback branch with `// SLOW PATH (...):`.
  - Verify both pass and `--negative-control` exit `1` for every new verification suite.
  - Back-propagate verified Apple10 `Q5`/`Q4` kernel and Roofline findings into `.agents/skills/genie-metal-kernels-overview/`.
- **Ask first:**
  - Before changing `Q4G64` `M = 2..8` default routing if head-to-head measurements against `Q4SkinnyF16` (`S = 8`) are mixed or regressive.
  - Before adding any Cargo dependency or modifying external CLI/HTTP wire contracts.
- **Never:**
  - Hardcode per-chip GB/s or TFLOPS Roofline floors.
  - Allow `RawF16Act` to coerce silently into `MxuF16G64Act` or `RawBf16Act`.
  - Use `_m1`–`_m15` in Metal kernel names, Rust constants, or `tools/verify` suite names to mean row counts.
  - Leave `activation_ready: bool` or untyped `row_sums` aliasing behind after `T5` lands.

### Risks and Mitigations

- `Q5G64` 80-bit (`2.5 u32`) lane straddling increases register pressure past `104` VGPRs on `SK = 8` (`-33%` occupancy) → Specialize `BITS == 5` with 3-word window loads and branchless FP16 exponent injection (`0` `uitofp`), keep bit-extraction temporaries scoped inside each K step, and verify latency against `Q6`/`Q8` on Apple M5 Max.
- Duplicate `Q6` symbols break `genie-tensor.metallib` linking between `nn_linear_tensor.metal` and `nn_relpos_attention_split.metal` → Move `q6_matmul_sg_tensor_sk{4_m32,8_m16,4_r32,8_r32}` atomically in `T6` and gate with `make lint metallib`.
- `4.5–8.5 MiB` probe weights fit in Apple Silicon SLC (`48–96 MiB`), hiding `2–3×` DRAM regressions in `genie-verify roofline` → Rotate every bandwidth probe across a cold-DRAM ring (`>= 256 MiB`, capped at `recommended_max_working_set_bytes() / 4`).
- `GENIE_TRACE_ATTRIBUTION` splits command buffers and inflates `finish_timed()` by `3–4×` → Construct Roofline command buffers strictly with `device.encode_plain()`.
- Sub-view borrowing (`dflash2` `workspace` slicing) fails Rust lifetime checks if typed views borrow `&'a Buffer` → Hold ref-counted `Buffer` by value inside typed activation structs and validate non-overlapping byte ranges when sharing one underlying Metal allocation.

## Design Details

### Commands

Execution environment: local Apple Silicon macOS host (terminal in workspace root; no remote host).

```sh
make lint metallib
make verify
make verify negative-control
make verify roofline
make verify roofline-negative-control
make lint
cargo test --workspace --lib
cargo test -p metal --features device-tests --test test_gated_hc_kernels
make ci
```

### Project Structure

- `crates/metal/src/nn/activation.rs` — zero-cost value-held typed activation views (`F32Act`, `RawF16Act`, `RawBf16Act`, `SkinnyF16Act`, `MxuF16G64Act`, `W4A8Int8Act`, `LinearInput`) and overlap/padding validators.
- `crates/metal/src/nn.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/nn/gated_hc.rs` — split `LinearScratch`, typed encoder entry points, and unified `Q4/Q5/Q6/Q8` small-M dispatch.
- `crates/metal/kernels/nn_linear_tensor.metal`, `crates/metal/kernels/nn_relpos_attention_split.metal` — bit-width-templated `Q4/Q5/Q6/Q8` small-M TensorOps kernels and atomic `Q6` consolidation.
- `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs` — `TENSOR_KERNEL_FUNCTIONS`, naming guards, and `KernelFamily::classify`.
- `crates/models/{qwen4,qwen3_5,inkling2,hy4_flash,dflash2,minicpm5,ane}/src/**`, `crates/engine/src/qwen4_resident.rs` — Expand–Migrate–Contract callers migrated to typed activation views.
- `tools/verify/src/{main.rs,kernels.rs,kernels/gated_hc_suites.rs,roofline.rs}`, `hack/{verify.sh,ci.sh}` — precision-matrix parity suite, dual metallib digest reporting, and cold-DRAM Roofline gate.

### Code Style

Follow [AGENTS.md](../AGENTS.md): single-capital acronyms (`RawF16Act`, `RawBf16Act`, `MxuF16G64Act`, `W4A8Int8Act`, `RooflineReport`, `RooflineError`), `encode_<op>[_<precision>][_<schedule>]`, `_r<rows>` for row counts `< 16`, and explicit `// SLOW PATH (...):` comments on fallback branches.

```rust
/// Contiguous row-major FP16 activation matrix with explicit zero-padded row count.
#[derive(Clone, Debug)]
pub struct RawF16Act {
    buf: Buffer,
    rows: usize,
    zero_padded_rows: usize,
    cols: usize,
}

impl RawF16Act {
    pub fn new(buf: Buffer, rows: usize, zero_padded_rows: usize, cols: usize) -> Result<Self, GpuError> {
        let min_bytes = zero_padded_rows.saturating_mul(cols).saturating_mul(size_of::<u16>());
        if rows == 0 || cols == 0 || zero_padded_rows < rows || buf.len() < min_bytes {
            return Err(GpuError::Encode(format!(
                "RawF16Act invalid shape rows={rows} zero_padded_rows={zero_padded_rows} cols={cols} buf_len={}",
                buf.len()
            )));
        }
        Ok(Self { buf, rows, zero_padded_rows, cols })
    }

    /// Enforce zero-padded tail rows before cooperative 2D-DMA `matmul_tensor` dispatch.
    pub fn require_zero_padded_rows(&self, min_padded_rows: usize) -> Result<&Buffer, GpuError> {
        if self.zero_padded_rows < min_padded_rows {
            return Err(GpuError::Encode(format!(
                "RawF16Act has zero_padded_rows={} < required {min_padded_rows}",
                self.zero_padded_rows
            )));
        }
        Ok(&self.buf)
    }
}
```

### Implementation Plan

- [x] **T1 · Typed activation module and LinearScratch expand**
      Blocked by: None
      Owns: `crates/metal/src/nn/activation.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/nn/gated_hc.rs`
      Gate: review
      Acceptance: `F32Act`, `RawF16Act` (separating `rows` from `zero_padded_rows`), `RawBf16Act`, `SkinnyF16Act`, `MxuF16G64Act`, `W4A8Int8Act`, and `LinearInput` exist with bounds and same-buffer overlap checks. `LinearScratch` separates `skinny_row_sums` from `mxu_or_w4a8_scales` while keeping legacy `activation_ready` compiling. `encode_f32_to_f16_into` sets `zero_padded_rows = q4_tensor_padded_rows(rows)`. `check_q8_tensor_buffers` and `linear_dispatch.rs` require only `rows` for `sg_tensor_*` while cooperative `matmul_tensor` enforces `require_zero_padded_rows(q4_tensor_padded_rows(rows))`.
      Verify: `cargo test -p metal --lib activation && cargo test -p metal --lib linear_dispatch`

- [x] **T2 · Migrate `qwen4` and `engine` vocabulary bridge**
      Blocked by: T1
      Owns: `crates/models/qwen4/src/**`, `crates/engine/src/qwen4_resident.rs`
      Acceptance: `hc.rs`, `model.rs`, and `qwen4_resident.rs` replace `HcF16Format` and raw `f16_ready` / `raw_f16_ready` booleans with typed activation views. `crates/models/qwen4/src/model.rs` fixes its `total_rows.next_multiple_of(32)` staging guard to `q4_tensor_padded_rows(total_rows)`. `x_pre_half` and `alongside_route_plan -> alongside_w13` pass `RawF16Act`.
      Verify: `cargo test -p qwen4 --lib && cargo test -p engine --lib qwen4`

- [x] **T3 · Migrate `qwen3_5` and `dflash2`**
      Blocked by: T1
      Owns: `crates/models/qwen3_5/src/**`, `crates/models/dflash2/src/**`
      Acceptance: `qwen3_5` `partial` sub-views (`F32Act`, unpadded `RawF16Act` for `HalfMmaWide`, padded `RawF16Act` for `TensorMatmul`, `MxuF16G64Act`) and `dflash2` `MetalVocabularyRef` plus `workspace` sub-views construct typed views with zero `row_sums`/`scales` aliasing.
      Verify: `cargo test -p qwen3_5 --lib && cargo test -p dflash2 --lib`

- [x] **T4 · Migrate `inkling2`, `hy4_flash`, `minicpm5`, and `ane`**
      Blocked by: T1
      Owns: `crates/models/inkling2/src/**`, `crates/models/hy4_flash/src/**`, `crates/models/minicpm5/src/**`, `crates/models/ane/src/**`
      Acceptance: `inkling2` `DualActivationScratch` replaces bool flags with `Option<RawF16Act>` and `Option<W4A8Int8Act>`. `minicpm5` separates `skinny_row_sums` from `mxu_or_w4a8_scales`. `hy4_flash` and `ane/src/prefill.rs` use typed activation constructors.
      Verify: `cargo test -p inkling2 --lib && cargo test -p hy4_flash --lib && cargo test -p minicpm5 --lib && cargo test -p ane --lib`

- [x] **T5 · Contract legacy `activation_ready` and untyped scratch aliases**
      Blocked by: T2, T3, T4
      Owns: `crates/metal/src/nn.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/nn/moe_pool.rs`, `crates/metal/tests/test_inkling2_prefill.rs`, `tools/verify/src/kernels.rs`
      Gate: review
      Acceptance: `LinearScratch.activation_ready`, untyped `row_sums` alias, and raw `Option<&Buffer>` `x_pre_half` overloads are deleted. Zero legacy callers remain across the workspace.
      Verify: `cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib`

- [x] **T6 · PoC and MSL template unification for `Q4/Q5/Q6/Q8` small-M TensorOps**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_linear_tensor.metal`, `crates/metal/kernels/nn_relpos_attention_split.metal`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`
      Gate: review
      Acceptance: One `template <uint BITS>` unpacker (with specialized `Q5` `(cx >> 1) * 5 + (cx & 1) * 2` 3-word window addressing and branchless FP16 exponent injection staying under `104` VGPRs on `SK = 8`) instantiates `Q4/Q5/Q6/Q8` across `sk{4,8}_r8`, `sk{4,8}_m16`, `sk4_m32`, `sk{4,8}_r32`, `m16_sk8_part`, `gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, and `hc_up_gated_mix_q{4,5,6,8}_g64_m16`. `Q6` `sk{4_m32,8_m16,4_r32,8_r32}` moves atomically out of `nn_relpos_attention_split.metal`. `TENSOR_KERNEL_FUNCTIONS`, `KernelFamily::classify`, and `shipped_kernel_names_forbid_small_m_row_count_tokens` (including `RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS` and `QUANT_TENSOR_KERNELS`) are updated and compile cleanly.
      Verify: `make lint metallib && cargo test -p metal --lib metallib && cargo test -p metal --lib attribution`

- [x] **T7 · Wire unified `Q4/Q5/Q6/Q8` small-M dispatch and verify latency parity**
      Blocked by: T5, T6
      Owns: `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/nn/moe.rs`, `crates/metal/tests/test_gated_hc_kernels.rs`, `.agents/skills/genie-metal-kernels-overview/**`
      Gate: review
      Acceptance: Typed encoders wire all new `Q4/Q5/Q6/Q8` small-M kernels. `linear_dispatch.rs` splits `K_Q{5,6,8}_SKINNY_TENSOR` from `BaselineMma`/`HalfMma` `K_Q{5,6,8}_SKINNY`, routes `Q5/Q6/Q8` uniformly, and routes non-MXU `Q4` `M = 2..8` only where head-to-head measurements beat `Q4SkinnyF16` (`S = 8`). Existing `Q6` and `Q8` latencies remain within `<= 2%`. Hardware findings are recorded in `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `cargo test -p metal --lib linear_dispatch && cargo test -p metal --features device-tests --test test_gated_hc_kernels`

- [x] **T8 · Precision-matrix parity suite and `TENSOR_METALLIB` digest**
      Blocked by: T7
      Owns: `tools/verify/src/kernels.rs`, `tools/verify/src/kernels/gated_hc_suites.rs`, `tools/verify/README.md`
      Acceptance: `tools/verify` JSON output includes both `KERNEL_METALLIB` and `TENSOR_METALLIB` SHA-256 digests. `affine_g64_small_m_matrix` passes FP64 CPU parity across `Q4/Q5/Q6/Q8`, `M ∈ {1, 2, 7, 8, 9, 14, 16, 17, 32, 35, 129, 140}`, `K ∈ {64, 128, 2048, 8192}`, unaligned `N ∈ {17, 33, 130, 132, 2560, 4100}`, stale `0x7E00` (`f16::NAN`) tail-row poisoning, and rejects `--negative-control` (including a 1-bit-shifted `Q5` bitstream).
      Verify: `make verify && make verify negative-control`

- [x] **T9 · Hardware-sensed cold-DRAM Roofline gate and CI wiring**
      Blocked by: T7
      Owns: `tools/verify/src/roofline.rs`, `tools/verify/src/main.rs`, `hack/verify.sh`, `hack/ci.sh`
      Gate: review
      Acceptance: `genie-verify roofline` runs `device.encode_plain()` + `finish_timed()` over a `>= 256 MiB` cold-DRAM ring (capped at `recommended_max_working_set_bytes() / 4`), measures live Read-Only `uint4` `B_meas` and compute `T_meas`, gates `Q4/Q5/Q6/Q8` at `M ∈ {1, 8, 16, 512}` plus fused HC `m16_sk8_part`, rejects `--negative-control` on `M = 16` (`Row`) and `M = 1` (`Q4Scalar`) with exit code `1`, and wires `make verify roofline` + `make verify roofline-negative-control` in `hack/verify.sh` and `make verify roofline` in `hack/ci.sh`.
      Verify: `make verify roofline && make verify roofline-negative-control && make lint`

### Test Plan

[ ] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

- Keep `make verify` (`27/27` suites) and `make lint` green on the baseline checkout before `T1` and `T6` begin.
- Update `crates/metal/src/metallib.rs` naming-guard test to cover `RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS` and `QUANT_TENSOR_KERNELS` alongside `TENSOR_KERNEL_FUNCTIONS`.

#### Unit tests

- `crates/metal`: `2026-12-09` - target `100%` branch coverage on `activation.rs` constructors (`RawF16Act`, `RawBf16Act`, `SkinnyF16Act`, `MxuF16G64Act`, `W4A8Int8Act` bounds, `require_zero_padded_rows`, same-buffer sub-view overlap rejection, and `minicpm5`-sized `skinny_row_sums` rejection on `MxuF16G64Act`) plus `linear_dispatch` table coverage across `Q4/Q5/Q6/Q8 × {BaselineMma, HalfMma, TensorOps}`.
- `crates/models/{qwen4,qwen3_5,inkling2,hy4_flash,dflash2,minicpm5,ane}` and `crates/engine`: `2026-12-09` - all existing `--lib` unit and GPU parity tests pass with typed activation views and zero legacy `activation_ready` callers.

#### Integration tests

- **Stale `NaN` tail-row poisoning**: Fill a `64`-row FP16 scratch buffer with `0x7E00`, run unpadded fused producers (`hc_up_gated_mix_q{4,5,6,8}_g64_m16`, `gate_up_swiglu_..._to_f16`) at `M = 7` into `sg_tensor` (must pass with zero NaNs), and verify cooperative `matmul_tensor_m64` at `M = 35` rejects the unpadded `RawF16Act` before GPU dispatch.
- **Cross-format isolation**: Verify `LinearWeight::Bf16` at `M = 16` and `M = 65` never feeds `RawF16Act` bytes into `bf16_matmul_tensor`.
- **Shipped metallib matrix (`make verify` & `make verify negative-control`)**: `affine_g64_small_m_matrix` passes across `Q4/Q5/Q6/Q8 × M ∈ {1,2,7,8,9,14,16,17,32,35,129,140} × K ∈ {64,128,2048,8192} × unaligned N`, and negative controls (including 1-bit-shifted `Q5`) exit `1`.
- **Hardware-sensed cold-DRAM Roofline (`make verify roofline` & `make verify roofline-negative-control`)**: Cold-DRAM ring (`>= 256 MiB`) prevents `B_eff > 1.05 * B_meas` SLC inflation, `GENIE_TRACE_ATTRIBUTION=kernel:...` does not perturb `encode_plain()` timing, and `--negative-control` exits `1`.

#### e2e tests

- Run `cargo test -p qwen4 --lib` GPU parity suite and a local `genie serve` smoke decode (`c = 1` greedy 1-sync and `c = 2` sampled 2-sync on cached `Qwen4-35B-A3B-4bit`) after `T7` to verify zero logits drift or latency regression before completing `T8`/`T9`.

## Alternatives

- **Runtime format enum on `Buffer` alone**: Rejected because layout mismatches still compile and surface only when a runtime branch executes. Value-held Rust wrapper types catch format confusion at compile time with zero GPU cost.
- **Migrate `qwen4` only and keep `activation_ready: bool` shims**: Rejected because all six model crates contain only `55` call sites in disjoint directories. Keeping dual APIs leaves five model crates exposed to layout/padding bugs and creates ongoing maintenance debt.
- **Generate MSL files via `build.rs`**: Rejected as unneeded build complexity. Metal 4 supports `template <uint BITS>` and `[[host_name(...)]]` natively.
- **Run `roofline` inside default `make verify` or hardcode per-chip GB/s thresholds**: Rejected because fixed thresholds break across Apple Silicon SKUs, and default `make verify` must remain zero-flake during noisy local development while `make verify roofline` enforces the performance floor in `make ci`.

## Open Questions

None. Both architectural decisions (full 6-model Expand–Migrate–Contract rollout and `make verify roofline` companion target in `make ci`) are resolved.
