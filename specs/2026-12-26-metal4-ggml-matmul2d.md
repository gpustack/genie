# Spec: Apple10 Metal 4 matmul2d Kernels for GGML Dense and Sub-2-Bit MoE

Status: Shipped
Type: Feature

## Summary

Add model-agnostic Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` kernels in `crates/metal` for Genie's seven shipped GGML block-quantized weight formats: dense `Q8_0` and `Q5_K` linear projections, and grouped sub-2-bit MoE (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) `gate_up` and `down` projections. On Apple10+ Metal 4 devices (M5 / M5 Max), single-pass `4 KiB` weight-tile staging paired with direct hardware `dextents` activation DMA unlocks dedicated matrix-unit throughput across prefill and batched verification while eliminating the `<= 160 MiB` two-pass FP16 DRAM dequantization round-trip for large-batch dense GGML projections. All new shaders are strictly gated via `.tensor` and `.family` (`apple10`, `metal4`) into `genie-tensor.metallib`, keeping Apple7–Apple9 (including Apple8 M2 Ultra) completely unchanged.

## Motivation

### Goals

- Accelerate GGML dense linear projections (`Q8_0`, `Q5_K`) on Apple10+ Metal 4 GPUs across compute- and transition-regime batches (`M >= 9`, plus `5 <= M <= 8` only where measured faster than `_r8`) by routing `HardwareTier::TensorOps` directly to single-pass `mpp::tensor_ops::matmul2d` kernels (`4 KiB` `w_tile` TG SRAM, zero `w_tiled_scratch` DRAM staging).
- Accelerate GGML grouped sub-2-bit MoE projections (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `T > 16`) on Apple10+ Metal 4 GPUs across both full-resident (`encode_ggml_moe_grouped_hmma`) and streamed `MoeSlotPool` (`encode_ggml_moe_grouped_hmma_wave`) paths with fused `PreClampedSwiGlu` (`act_kind == 3`) and `0 B` TG SRAM `constant`-space 2-bit codebooks.
- Preserve exact zero-copy `MAP_PRIVATE` GGUF residency (zero offline weight repacking, zero UMA bloat), 64-bit `u64` shard byte offsets, and `% 4 == 2` row-stride compatibility (`Q8_0 K = 288 -> 306 B`, `IQ1_S 450 B`, `IQ2_XXS 594 B`, `IQ2_XS 666 B`, `IQ2_S 738 B`).
- Keep Apple7–Apple9 (including Apple8 M2 Ultra) zero-regression by isolating every new shader in additive `.tensor` / `.family` files without mutating existing Metal 3.1 GGML shaders or dispatch cutoffs.
- Certify all new Apple10 kernels under `MTL_DEBUG_LAYER=1`, `0x7E00` NaN-poisoned tail checks, `maxTotalThreadsPerThreadgroup >= 256` occupancy gates, `make verify`, `make verify negative-control`, same-process Apple M5 Max Roofline microbenchmarks, and back-propagate verified findings into [`.agents/skills/genie-metal-kernels-overview/`](../.agents/skills/genie-metal-kernels-overview/SKILL.md).

### Non-Goals

- Mutating existing Metal 3.1 GGML kernels ([`nn_ggml_dequant.metal`](../crates/metal/kernels/nn_ggml_dequant.metal), [`nn_ggml_linear.metal`](../crates/metal/kernels/nn_ggml_linear.metal), [`nn_ggml_moe.metal`](../crates/metal/kernels/nn_ggml_moe.metal)) or altering Apple7–Apple9 dispatch behavior.
- Adding `M = 1` or `2 <= M <= 4` `matmul2d` kernels (strictly UMA memory-bandwidth bound; existing Metal 3.1 FP32 GEMV `_r1` / `_r4` and `_r16` indirect MoE GEMV remain optimal).
- Implementing `v1.1` `DSpark` speculative decoding or GGUF interleaved `17 B` `MXFP4` kernels (tracked in its own follow-up spec).
- Offline GGUF weight repacking or AoSoA memory-layout conversion.

## Proposal

Add strictly additive Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` GGML kernel libraries compiled exclusively into `genie-tensor.metallib` (`-std=metal4.0`), routed symmetrically through `Device::supports_ggml_linear_tensor()` / `Encoder::supports_ggml_linear_tensor()`, `Device::supports_ggml_moe_tensor()` / `Encoder::supports_ggml_moe_tensor()`, and `GGML_LINEAR_DISPATCH_TABLE`:

1. **Dense GGML Metal 4 `matmul2d` (`Q8_0`, `Q5_K`)**:
   - Single-pass fused dequantization from raw zero-copy GGUF bytes (`device const uchar*` + 64-bit `u64` byte offset) into a `4 KiB` (`64 × 32` `half`) threadgroup `w_tile`, multiplied against device-resident `half` activations streamed via hardware `tensor(...)` DMA with exact dynamic extent `dextents<int32_t, 2>(32, tile_rows)`.
   - Support tile shapes `BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32` (`execution_simdgroups<4>`, `128` threads/TG), writing FP32 outputs with arbitrary `out_stride` and unaligned `N % 64 != 0` tail bounds.
   - Update `HardwareTier::TensorOps` cells in `GGML_LINEAR_DISPATCH_TABLE` ([`linear_dispatch.rs`](../crates/metal/src/nn/linear_dispatch.rs)) for `SmallBlock`, `MedBlock`, and `LargeBlock` (and `Skinny` only if same-process Apple M5 Max microbenchmarks beat `_r8` across canonical shapes), bypassing the two-pass `<= 160 MiB` `w_tiled_scratch` DRAM round-trip on Apple10+.
2. **Grouped Sub-2-Bit GGML MoE Metal 4 `matmul2d` (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`)**:
   - Single-pass grouped `gate_up` (fusing `PreClampedSwiGlu`, `act_kind == 3`) and `down` kernels over `valid_rows <= 64` expert tiles (`BM = 16` or bucketed `BM ∈ {16, 32}` looped over `m_blk`, `BN = 64`, `BK = 32`, `execution_simdgroups<4>`).
   - Stage only a single `4 KiB` (`64 × 32` `half`) `w_tile` in threadgroup SRAM (reused sequentially for `gate` and `up` in `gate_up`), keep all four 2-bit packed codebooks (`IQ1_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`) in `constant` address space (`0 B` TG SRAM), and stream `x_grouped` (`half`) directly from device memory via exact `dextents<int32_t, 2>(32, tile_rows)` DMA.
   - Route `encode_ggml_moe_grouped_hmma` and `encode_ggml_moe_grouped_hmma_wave` ([`moe.rs`](../crates/metal/src/nn/moe.rs)) additively to the Metal 4 tensor kernels when `encoder.supports_ggml_moe_tensor()` is true, falling back to existing Metal 3.1 `bk32_constlut_m64` on all other families or whenever a measured regime does not win.
3. **Verification, Roofline Benchmarking & Living KB Back-Propagation**:
   - Extend `tools/verify` (`ggml_dense_linear`, `ggml_moe_iq_and_router`) with Apple10 Metal 4 parity, `0x7E00` NaN tail isolation, `% 4 == 2` stride, `> 4 GiB` `u64` offset, `maxTotalThreadsPerThreadgroup >= 256` occupancy, and negative-control checks.
   - Benchmark Metal 4 `matmul2d` vs Metal 3.1 HMMA / two-pass tiled F16 on Apple M5 Max (`40c`, `apple10/metal4`) across canonical dense and `E = 384 top-6` MoE shapes and record verified measurements and any refutations in `.agents/skills/genie-metal-kernels-overview/references/apple10/`.

### User Stories

#### Story 1
As a developer running GGUF models on Apple M5 / M5 Max (Apple10, Metal 4), I want `Q8_0`/`Q5_K` dense linear projections and `IQ1`/`IQ2` grouped MoE projections to execute on Apple10 matrix units (`mpp::tensor_ops::matmul2d`) without a `160 MiB` two-pass FP16 DRAM round-trip, so that prefill and batched verification achieve substantially higher throughput with lower transient scratch overhead.

#### Story 2
As a user running Genie on Apple7–Apple9 GPUs (including Apple8 M2 Ultra), I want all Metal 4 GGML kernels strictly isolated behind `.tensor` / `.family` (`apple10`, `metal4`) gates, so that non-Apple10 GPUs experience zero behavioral change and zero regressions.

#### Story 3
As a Metal kernel maintainer, I want every new Apple10 GGML kernel covered by deterministic FP64/FP16 parity tests, `0x7E00` NaN-tail probes, PSO occupancy assertions, negative controls, and updated hardware KB cards, so that correctness and hardware efficiency stay verifiable across future SDK and chip releases.

### Core Features & Acceptance Criteria

1. **Additive Apple10 Metal 4 GGML Kernel Libraries & Routing**:
   - New `.metal`, `.family` (`apple10`, `apple11`, `metal4`), and `.tensor` files compile into `genie-tensor.metallib` via `make build metallib` with zero `xcrun metal -Wall` warnings.
   - `Device::supports_ggml_linear_tensor(&self) -> bool` / `Encoder::supports_ggml_linear_tensor(&self) -> bool` and `Device::supports_ggml_moe_tensor(&self) -> bool` / `Encoder::supports_ggml_moe_tensor(&self) -> bool` are mirrored symmetrically and return `false` on Apple7–Apple9.
   - `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, and `GGML_LINEAR_DISPATCH_TABLE` expose exhaustive, wildcard-free manifests with 1:1 `#[repr(C)]` `metal_params!` structs (`<= 128 B`) and zero `KernelFamily::Other` classifications.
2. **Dense `Q8_0` & `Q5_K` Single-Pass `matmul2d` Correctness & Performance**:
   - Matches independent FP64 CPU and FP16 arithmetic references across `M ∈ {9, 16, 31, 32, 64, 129, 320, 512}`, aligned and unaligned `N` (`N % 64 != 0`), `% 4 == 2` row strides (`Q8_0 K = 288`), non-zero `start_row` / `out_stride`, and `> 4 GiB` `u64` byte offsets under `MTL_DEBUG_LAYER=1`.
   - `0x7E00` NaN-poisoned rows placed at `M..padded_M` produce zero contamination in output rows `0..M-1`.
   - Eliminates `w_tiled_scratch` allocation/round-trip on Apple10+ (`encode_ggml_linear` succeeds without tiled scratch for `M >= 320` on Apple10+).
   - Every new dense PSO satisfies `maxTotalThreadsPerThreadgroup >= 256` and `static_threadgroup_memory_length <= 4,608 B`.
   - Same-process Apple M5 Max microbenchmarks demonstrate measurable speedup over Metal 3.1 `_m64` and two-pass tiled F16 across canonical prefill shapes (`K = 5120, N ∈ {2304, 5120, 32768}`); any sub-regime that does not win stays routed to Metal 3.1 with documented proof.
3. **Grouped `IQ1_S` / `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` MoE `matmul2d` Correctness & Performance**:
   - All 10 Apple10 grouped MoE kernels (`gate_up` + `down` across all 5 IQ formats) match FP64/FP16 references for both `encode_ggml_moe_grouped_hmma` (full-resident) and `encode_ggml_moe_grouped_hmma_wave` (`MoeSlotPool` `RawSplit` streamed waves), including `PreClampedSwiGlu` (`act_kind == 3`), `% 4 == 2` row strides (`K = 2304`), partial `valid_rows < 64` tiles, `0x7E00` NaN-poisoned tail rows, and `> 4 GiB` `u64` offsets under `MTL_DEBUG_LAYER=1`.
   - Every new MoE PSO satisfies `maxTotalThreadsPerThreadgroup >= 256` and `static_threadgroup_memory_length <= 4,608 B`.
   - Same-process Apple M5 Max microbenchmarks compare Metal 4 `matmul2d` vs Metal 3.1 `bk32_constlut_m64` across `(64, 2304, 5120)` and `(64, 5120, 2304)` and route Apple10+ only where measured faster.
4. **Verification Gate & Living KB Back-Propagation**:
   - `make lint`, `make test`, `make verify`, and `make verify negative-control` pass cleanly with zero regressions on all existing suites.
   - New Apple10 hardware recipe card in `.agents/skills/genie-metal-kernels-overview/references/apple10/` records exact `[MEASURED]` Apple M5 Max numbers, tile sweeps, VGPR/SRAM occupancy, and any gotchas or refuted hypotheses, and updates `apple10/index.md` and `SKILL.md`.

### Notes / Constraints / Caveats

- Keep `crates/metal` strictly model-agnostic: name all files, functions, constants, and dispatch entries strictly by operator mechanism, precision, and schedule (never model brands).
- Follow kernel identifier grammar: use `_r<rows>` for row/token counts `<= 15`, and reserve `_m<tile>` strictly for matrix tile dimensions `>= 16` (`_m16`, `_m32`, `_m64`).
- Mirror every Metal constant buffer with a 1:1 `#[repr(C)]` `metal_params!` struct sized via `size_of::<T>()` (`<= 128 B`).
- Keep `crates/metal` `#![forbid(unsafe_code)]` outside existing FFI bindings, with zero new crate dependencies.

### Boundaries

- **Always:** Verify every new kernel under `MTL_DEBUG_LAYER=1`, `0x7E00` NaN-tail poisoning, `> 4 GiB` `u64` offsets, `maxTotalThreadsPerThreadgroup >= 256`, `make verify`, and `make verify negative-control`; record all verified Apple M5 Max measurements in `.agents/skills/genie-metal-kernels-overview/`.
- **Ask first:** Changing existing public `crates/metal` function signatures or adding external dependencies.
- **Never:** Mutate existing Metal 3.1 GGML shaders (`nn_ggml_dequant.metal`, `nn_ggml_linear.metal`, `nn_ggml_moe.metal`) for Apple10 tuning, introduce model names into `crates/metal`, or pick dispatch thresholds by unmeasured magic constants.

### Risks and Mitigations

- **VGPR pressure in fused `gate_up` `matmul2d` (`acc_gate` + `acc_up` simultaneously)** → Holding two `matmul2d` cooperative accumulators in registers simultaneously can push Apple10 VGPR count above `104` (`maxTotalThreadsPerThreadgroup < 256`), halving occupancy. Mitigate by benchmarking single-accumulator `BM = 16` (`acc_gate` + `acc_up` vs sequential `gate` then `up` with a `4 KiB` TG buffer) on Apple M5 Max and enforcing `maxTotalThreadsPerThreadgroup >= 256` in `tools/verify`.
- **De-quantization ALU bottleneck in sub-2-bit IQ formats (`IQ1_S`/`IQ2_S`) masking matrix-unit gains** → If `IQ*` bit-unpacking dominates over `matmul2d` tensor execution at small `valid_rows`, `matmul2d` could tie or lose to `bk32_constlut_m64` at small `M`. Mitigate by sweeping `valid_rows ∈ {16, 32, 64}` on real M5 Max hardware and routing only regimes with measured net speedup, recording any refutation in the living KB.
- **`Q5_K` `256`-element super-block vs `BK = 32` tile cadence** → Re-reading `Q5_K` super-block headers (`d`, `dmin`, `scales[12]`) every `32`-element `BK` step could waste bandwidth/ALU. Mitigate by processing 8 contiguous `BK = 32` sub-blocks per `256`-element super-block loop (hoisting `d`, `dmin`, and unpacked `scales`/`mins` in registers across the 8 `matmul2d` calls), matching `nn_ggml_linear.metal`'s super-block structure.
- **NaN-poisoned padded activation rows (`0x7E00`) contaminating `matmul2d` outputs** → Always bind activation tensors with exact runtime dynamic extent `dextents<int32_t, 2>(32, tile_rows)` matching [`nn_mxfp4_tensor.metal`](../crates/metal/kernels/nn_mxfp4_tensor.metal), and add explicit `0x7E00` tail-poisoning tests in `tools/verify`.

## Design Details

### Commands

Execution environment: **local Apple M5 Max** (`40` GPU cores, `64 GiB` UMA, `apple10` / `metal4`).

```sh
# Compile Metal 3.1 + Metal 4 (`genie-tensor.metallib`) libraries with -Wall
make build metallib

# Workspace lint (fmt, clippy -D warnings, metallib freshness, specs)
make lint

# Focused Metal GGML unit & integration tests under Metal API Validation
MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear --test test_ggml_moe

# Shipped kernel correctness & negative-control verification
make verify
make verify negative-control

# Downstream GGUF model & resident engine parity regression gate
MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test synthetic_6l --test vision_parity
cargo test -p engine --features device-tests --lib deepseek_v4_flash
```

### Project Structure

- `crates/metal/kernels/nn_ggml_linear_tensor.{metal,family,tensor}` — Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense GGML (`Q8_0`, `Q5_K`) shaders (`m16`, `m32`, `m64`).
- `crates/metal/kernels/nn_ggml_moe_tensor.{metal,family,tensor}` — Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` grouped sub-2-bit GGML MoE (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) `gate_up` + `down` shaders.
- `crates/metal/src/metallib.rs` — Kernel manifest constants (`GGML_LINEAR_TENSOR_*`, `GGML_MOE_TENSOR_*`), `TENSOR_KERNEL_FUNCTIONS`, and Apple10+ / non-Apple10 eligibility tests.
- `crates/metal/src/nn.rs` & `crates/metal/src/attribution.rs` — Symmetric `Device`/`Encoder` capability predicates (`supports_ggml_linear_tensor`, `supports_ggml_moe_tensor`), `is_tensor_kernel_name`, and `KernelFamily` attribution.
- `crates/metal/src/nn/ggml_linear.rs` & `crates/metal/src/nn/linear_dispatch.rs` — Dense GGML Metal 4 `matmul2d` encoder dispatch, `GgmlLinearBackend` variants, and exhaustive `GGML_LINEAR_DISPATCH_TABLE` updates for `HardwareTier::TensorOps`.
- `crates/metal/src/nn/moe.rs` — Grouped GGML MoE Metal 4 `matmul2d` routing in `encode_ggml_moe_grouped_hmma` and `encode_ggml_moe_grouped_hmma_wave`.
- `tools/verify/src/kernels/ggml_suites.rs` — Apple10 Metal 4 parity, NaN tail, `> 4 GiB` offset, occupancy, and negative-control gates.
- `.agents/skills/genie-metal-kernels-overview/references/apple10/metal4_ggml_matmul2d.md` — Verified Apple M5 Max hardware recipe card (plus `apple10/index.md` and `SKILL.md` router updates).

### Code Style

Follow Genie's Metal 4 `matmul2d` pattern in [`crates/metal/kernels/nn_mxfp4_tensor.metal`](../crates/metal/kernels/nn_mxfp4_tensor.metal) (exact dynamic-extent activation DMA + `4 KiB` `w_tile` TG SRAM + 64-bit `ulong` byte addressing from [`crates/metal/kernels/nn_ggml_moe.metal`](../crates/metal/kernels/nn_ggml_moe.metal)):

```metal
constexpr auto desc = matmul2d_descriptor(
    int(BM), int(64), int(32), false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

auto lop = tensor(x_tile + ulong(k_off),
                  dextents<int32_t, 2>(32, int(tile_rows)),
                  array<int, 2>({1, int(in_features)}));
auto rop = tensor(w_tile,
                  dextents<int32_t, 2>(32, 64),
                  array<int, 2>({1, 32}));
op.run(lop, rop, acc);
```

### Implementation Plan

Task DAG (sequential across shared `metallib.rs`/`nn.rs`/`attribution.rs` registries so each stage compiles, verifies, and benchmarks cleanly on Apple M5 Max):

- [x] **T1 · Apple10 Metal 4 dense GGML `matmul2d` (`Q8_0`, `Q5_K`)**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_ggml_linear_tensor.{metal,family,tensor}`, `crates/metal/src/nn/ggml_linear.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/attribution.rs`, `crates/metal/tests/test_ggml_linear.rs`
      Gate: review
      Acceptance: Implement single-pass `4 KiB` `w_tile` + `dextents` activation DMA Apple10 Metal 4 `matmul2d` kernels (`ggml_{q8_0,q5_k}_f16_matmul_tensor_m{16,32,64}`) with `Q5_K` 8-sub-block super-block header hoisting, 64-bit `u64` byte offsets, `% 4 == 2` row strides, and arbitrary `out_stride` / `start_row`. Register manifests, `Device/Encoder::supports_ggml_linear_tensor()`, `is_tensor_kernel_name`, and `attribution.rs`. Update `HardwareTier::TensorOps` cells in `GGML_LINEAR_DISPATCH_TABLE` (`SmallBlock`, `MedBlock`, `LargeBlock`, eliminating the `<= 160 MiB` two-pass `w_tiled_scratch` DRAM round-trip on Apple10+; route `Skinny` `5..=8` only if M5 Max microbenchmarks beat `_r8`). Pass FP64/FP16 parity, `0x7E00` NaN-poisoned tail immunity, `> 4 GiB` offsets, `maxTotalThreadsPerThreadgroup >= 256`, and `static_threadgroup_memory_length <= 4,608 B` under `MTL_DEBUG_LAYER=1`, plus non-Apple10 metallib isolation tests.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear && cargo test -p metal --lib metallib::tests`

- [x] **T2 · Apple10 Metal 4 grouped sub-2-bit GGML MoE `matmul2d` (`IQ1_S`..`IQ2_S`)**
      Blocked by: T1
      Owns: `crates/metal/kernels/nn_ggml_moe_tensor.{metal,family,tensor}`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/attribution.rs`, `crates/metal/tests/test_ggml_moe.rs`
      Gate: review
      Acceptance: Implement all 10 Apple10 Metal 4 grouped MoE `matmul2d` kernels (`gate_up` with fused `PreClampedSwiGlu` `act_kind == 3` and `down` across `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) using `4 KiB` `w_tile` TG SRAM, `constant`-space 2-bit codebooks (`0 B` TG SRAM), and exact `dextents` activation DMA over `valid_rows <= 64`. Register manifests, `Device/Encoder::supports_ggml_moe_tensor()`, `is_tensor_kernel_name`, and `attribution.rs`. Wire both `encode_ggml_moe_grouped_hmma` (full-resident) and `encode_ggml_moe_grouped_hmma_wave` (`MoeSlotPool` `RawSplit` streamed waves) cleanly with Apple7–Apple9 fallback unchanged. Pass FP64/FP16 parity, `0x7E00` NaN-poisoned tail immunity, `% 4 == 2` row strides (`K = 2304`), `> 4 GiB` offsets, `maxTotalThreadsPerThreadgroup >= 256`, and `static_threadgroup_memory_length <= 4,608 B` under `MTL_DEBUG_LAYER=1`.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_moe && cargo test -p metal --lib metallib::tests`

- [x] **T3 · `tools/verify` Apple10 Metal 4 GGML gates and negative controls**
      Blocked by: T1, T2
      Owns: `tools/verify/src/kernels/ggml_suites.rs`, `tools/verify/src/kernels.rs`
      Acceptance: Extend `ggml_dense_linear` and `ggml_moe_iq_and_router` to verify Apple10 Metal 4 `matmul2d` kernels alongside Metal 3.1, asserting `maxTotalThreadsPerThreadgroup >= 256`, `static_threadgroup_memory_length <= 4,608 B`, `0x7E00` NaN-tail isolation, `% 4 == 2` strides, `> 4 GiB` offsets, `FullResident` + `RawSplit` wave parity, and negative-control rejection of perturbed outputs.
      Verify: `make verify && make verify negative-control`

- [x] **T4 · Apple M5 Max Roofline microbenchmarks, dispatch finalization, and living KB back-propagation**
      Blocked by: T3
      Owns: `.agents/skills/genie-metal-kernels-overview/references/apple10/metal4_ggml_matmul2d.md`, `.agents/skills/genie-metal-kernels-overview/references/apple10/index.md`, `.agents/skills/genie-metal-kernels-overview/SKILL.md`, `specs/2026-12-26-metal4-ggml-matmul2d.md`
      Gate: review
      Acceptance: Run uncontended `--release` Apple M5 Max (`40c`, `apple10/metal4`) microbenchmarks (DVFS warmup + 21 timed runs) comparing Metal 4 `matmul2d` vs Metal 3.1 HMMA / two-pass tiled F16 across canonical dense (`M ∈ {8, 16, 32, 64, 128, 320, 512, 1024}`, `K = 5120`, `N ∈ {2304, 5120, 32768}`) and grouped MoE (`E = 384 top-6`, `valid_rows ∈ {16, 32, 64}`, `(64, 2304, 5120)` and `(64, 5120, 2304)`) shapes. Confirm every routed regime achieves measured speedup (falling back to Metal 3.1 with recorded refutation for any non-winning regime). Back-propagate verified `[MEASURED]` numbers, tile sweeps, and gotchas into `.agents/skills/genie-metal-kernels-overview/`, update this spec with verified hardware results, and pass full downstream `deepseek_v4_flash` and `engine` regression gates.
      Verify: `make lint && make verify && make verify negative-control && MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test synthetic_6l --test vision_parity && cargo test -p engine --features device-tests --lib deepseek_v4_flash`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Add `0x7E00` NaN-poisoned tail-row buffer helpers and PSO `maxTotalThreadsPerThreadgroup` / `static_threadgroup_memory_length` assertion helpers in `crates/metal/tests/test_ggml_linear.rs`, `crates/metal/tests/test_ggml_moe.rs`, and `tools/verify/src/kernels/ggml_suites.rs`.

#### Unit tests
- `crates/metal`: `2026-12-26` - target >= 90% on `metallib.rs` Apple10+/Metal4 library eligibility and Apple7–Apple9 safety tests, `linear_dispatch.rs` 30-cell `GGML_LINEAR_DISPATCH_TABLE` tests, and `attribution.rs` zero-`Other` classification tests.

#### Integration tests
- `crates/metal/tests/test_ggml_linear.rs`: `Q8_0` and `Q5_K` Apple10 Metal 4 `matmul2d` parity vs FP64 CPU and FP16 arithmetic references across `M ∈ {9, 16, 31, 32, 64, 129, 320, 512}`, aligned and unaligned `N`, `% 4 == 2` row strides (`Q8_0 K = 288`), non-zero `start_row` / `out_stride`, `0x7E00` NaN tail isolation, `> 4 GiB` offsets, zero `w_tiled_scratch` requirement on Apple10+, and PSO occupancy/SRAM checks under `MTL_DEBUG_LAYER=1`.
- `crates/metal/tests/test_ggml_moe.rs`: All 10 Apple10 Metal 4 grouped MoE `matmul2d` kernels (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` × `gate_up` / `down`) vs FP64/FP16 references across full-resident and `MoeSlotPool` `RawSplit` wave paths, `PreClampedSwiGlu` (`act_kind == 3`), `% 4 == 2` row strides (`K = 2304`), partial `valid_rows < 64` tiles, `0x7E00` NaN tail isolation, `> 4 GiB` offsets, and PSO occupancy/SRAM checks under `MTL_DEBUG_LAYER=1`.
- `crates/models/deepseek_v4_flash` & `crates/engine`: `MTL_DEBUG_LAYER=1 cargo test -p deepseek_v4_flash --test synthetic_6l --test vision_parity` and `cargo test -p engine --features device-tests --lib deepseek_v4_flash` confirming zero downstream parity regressions on Apple10.

#### e2e tests
- Local Apple M5 Max (`40c`, `64 GiB UMA`, `apple10/metal4`) full gate: `make lint && make verify && make verify negative-control` plus same-process `--release` Roofline microbenchmarks comparing Metal 4 `matmul2d` vs Metal 3.1 baselines across canonical dense and `E = 384 top-6` MoE shapes.

## Alternatives

- **Two-pass FP16 tiled dequantization feeding a generic FP16 `matmul2d` kernel**: Rejected for Apple10+. Materializing `[N_panel, K]` FP16 weights to DRAM consumes up to `160 MiB` of scratch UMA and adds two full DRAM passes (`dequant` write + `matmul` read) per projection, whereas single-pass `4 KiB` `w_tile` staging keeps dequantized weights in threadgroup SRAM at zero DRAM round-trip cost.
- **Load-time GGUF weight repacking to AoSoA / planar MXU tiles**: Rejected. Repacking breaks zero-copy `MAP_PRIVATE` GGUF residency and duplicates multi-gigabyte shards in anonymous UMA, defeating the memory footprint advantage of sharded low-bit GGUF checkpoints on 64 GiB Macs.
- **Bundle `v1.1` DSpark / GGUF `MXFP4` into this spec**: Rejected. Keeping `v2b` strictly focused on model-agnostic Apple10 Metal 4 `matmul2d` kernels for the seven already-shipped GGML formats allows immediate end-to-end verification on local Apple M5 Max hardware with zero cross-crate churn before starting `v1.1`.

## Open Questions

- None. Exact tile crossover was settled empirically on Apple M5 Max (`40c`, `64 GiB` UMA, `apple10/metal4`, `--release`, `6` warmup + `21` timed runs, median):
  - **PSO occupancy & SRAM**: All 16 new Apple10 PSOs (`6` dense `Q8_0`/`Q5_K` + `10` grouped MoE `IQ1_S`..`IQ2_S`) compile at `maxTotalThreadsPerThreadgroup = 1024` and `static_threadgroup_memory_length = 4,096 B`.
  - **Dense `Q8_0` & `Q5_K` (`K = 5120`, `N ∈ {2304, 5120, 32768}`)**: `M = 8` (`RowRegime::Skinny`) regresses (`0.51×–0.86×` `Q8_0`, `0.76×–0.91×` `Q5_K` at `N <= 5120`) and stays routed to Metal 3.1 `_r8`. All `M >= 16` shapes win decisively (`1.53×–3.44×` `Q8_0` peaking at `48.13 TFLOPS`, `1.53×–3.35×` `Q5_K` peaking at `46.80 TFLOPS`) while eliminating the `<= 160 MiB` two-pass `w_tiled_scratch` round-trip.
  - **Grouped MoE (`IQ1_S`..`IQ2_S`, `BM = 32` `gate_up` + `BM = 64` `down`, `H = 5120, I = 2304`)**: Single-expert dense tiles (`valid_rows ∈ {16, 32, 64}`) win across all 15 cells (`1.09×–2.45×`), and full `E = 384 top-6` sparse-MoE prefill (`T ∈ {64, 256, 512, 1024}`) achieves `1.27×–2.06×` speedup (`IQ1_S` `T = 1024`: `53.23 -> 25.79 ms`, `2.06×`; `IQ1_M` `T = 1024`: `55.70 -> 27.93 ms`, `1.99×`; `IQ2_S` `T = 1024`: `63.57 -> 36.17 ms`, `1.76×`) with zero extra UMA via `ws.expert_y` reuse.
  - Full verified tables and gotchas are recorded in [`.agents/skills/genie-metal-kernels-overview/references/apple10/metal4_ggml_matmul2d.md`](../.agents/skills/genie-metal-kernels-overview/references/apple10/metal4_ggml_matmul2d.md).
