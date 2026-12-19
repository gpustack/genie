# Metal 4 Zero-Staging W4A8 (`int8 × int8 → int32`) Prefill on Standard MLX Q4G64

> Target family: `apple10` (M5 / M5 Max, 40c) · Metal: `metal4` (macOS 26.2+ SDK)
> Status: `✅ Verified`

## Purpose
Exploit Apple10's 2× INT8 Neural Accelerator throughput (`~127 TFLOPS` vs `63.7 TFLOPS` FP16) directly on unconverted row-major MLX affine `Q4G64` weights with **zero threadgroup SRAM staging** and zero weight conversion.

## Hardware Fact & Roofline
- **Exact affine decomposition per 64-element group `g`**:
  $$\sum_{k=0}^{63} x_k (s_w q_k + b_w) = (s_w s_x) \underbrace{\sum_{k=0}^{63} \hat{x}_k q_k}_{\text{int8}\times\text{int8}\to\text{int32}} + b_w \underbrace{\sum_{k=0}^{63} x_k}_{\text{exact FP32 group sum}}$$
  with $\hat{x}_k = \text{clamp}(\text{rint}(x_k \cdot 127 / m), -127, 127)$, $s_x = m / 127$, and unsigned $q_k \in [0, 15] \subset \text{int8\_t}$.
- **Measured microbenchmark (`M=1024, N=17408, K=5120`, M5 Max, unconverted row-major Q4G64)**:
  - FP16 `q4_matmul_tensor`: `3.111 ms` (`58.67 TFLOPS`)
  - **W4A8 `q4_matmul_tensor_w4a8` (`128×32`, `SG_M=4, SG_N=1`, `WALK=16`)**: **`2.423 ms` (`75.33 TFLOPS` pure) / `2.463 ms` (`74.11 TFLOPS` e2e, `1.28×`)**. `[MEASURED]`
  - `64×64` (`_m64`): `69.69–71.26 TFLOPS`; `32×64` (`_m32`): `64.83–66.45 TFLOPS`. `[MEASURED]`
- **Why row-major Q4G64 plateaus at `75.3 TFLOPS` (Joint ALU Roofline `[INFERRED]`)**:
  - `122.9 TFLOPS` INT8 TensorOps takes `~1.49 ms`, while per-64-group scalar FP32 affine fold (`32 sitofp + 32 MUL + 64 FMA + 16 nibble unpacks + 8 simd_shuffle ≈ 170 ops/lane/group`) takes `~1.00 ms` on M5 Max's `~7.68 Tera-Inst/s` scalar ALU pipe.
- **Measured End-to-End M5 Max Prefill & Multi-Lane Verify (`64L H=5120 I=17408 Q4G64`)**:
  - Cold Prefill (`--activation-format int8`):
    - `prefill_512` (`932` tok): `861.9` (`bf16`) → `1,048.8` (baseline `int8`) → **`1,063.2 tok/s` (`877 ms`)** after sharing `f32_to_f16` across narrow `N = 48` projections. `[MEASURED]`
    - `prefill_2048` (`3,588` tok): `825.9` (`bf16`) → `1,036.2` (baseline `int8`) → **`1,044.8 tok/s` (`3,434 ms`)**. `[MEASURED]`
  - Multi-Lane Parallel Verify (`64L H=5120 I=17408 Q4G64`, Apple M5 Max, `100.0%` greedy parity): `[MEASURED]`
    - **Hybrid Precision-Roofline Crossover (`M <= 32` FP16 `m32` + `M >= 33` W4A8 `m64`)**:
      - `1×` (`M = 8`, `skinny_f16`): **`88.19 tok/s`**
      - `2×` (`M = 16`, `W = 8`, FP16 `q4_matmul_tensor_m32` vs W4A8 `m32`): FP16 `m32` (`112.6–117.9 tok/s` on `bf16`, `99.4` on `int8`) beats W4A8 `m32` (`106.7–111.7 tok/s`) because `M = 16 < M_ridge(FP16) ≈ 29` is DRAM-bandwidth bound.
      - `4×` (`M = 32`, `W = 8`, FP16 `q4_matmul_tensor_m32` vs W4A8 `m32`): FP16 `m32` (**`150.62–154.70 tok/s`**) beats W4A8 `m32` (`134.0–144.2 tok/s`, `74.6 ms` vs `44.3 ms`) because `q4_matmul_tensor_m32` runs `128` threads (`2×2` SGs, `16` float accumulators/lane) vs `q4_matmul_tensor_w4a8_m32`'s `64` threads (`1×2` SGs, `64` accumulators/lane).
      - **`8×` (`M = 64`, `W = 8`, W4A8 `q4_matmul_tensor_w4a8_m64` with 2-group pipelining + `packed_uint4` A loads)**: **`200.10 tok/s`** (`+9.8%` over `W = 4, M = 32` baseline `182.21 tok/s`, `+21.6%` over FP16 `m64` `164.57 tok/s`) because `M = 64` sits past `M_ridge(FP16) ≈ 29` and right near `M_ridge(W4A8) ≈ 58`! `[MEASURED]`
- **Measured 4-Bucket (`{128, 64, 32, 16}`) Zero-Staging Grouped MoE W4A8 (`T=512, D=2304, I=1024, E=128, top_k=8`, `48` virtual layers, M5 Max)**:
  - Quantizing `[T, D]` once into L2-resident `x_codes` (`1.125 MiB` at `T = 512, D = 2304` vs `18 MiB` `8×` gathered FP16!), gathering `grouped_tokens` inside `moe_gemm_w13_situ_q4_w4a8_tensor_m{128,64,32,16}`, writing `BF16` `[N_assign, inter]` (`bf16_to_i8_g64`), running `moe_gemm_w2_q4_w4a8_tensor_m{128,64,32,16}` into `BF16` `expert_y`, and reducing via `moe_combine_topk_bf16` cuts 48-layer MoE execution from `1.990 ms/L` (`95.5 ms/48L`, 4-bucket FP16) / `2.252 ms/L` (3-bucket FP16) to **`1.541 ms/L` (`74.0 ms/48L`)** in uncontended microbenchmark (`w4a8_scaled_err = 3.79e-3` vs FP64 oracle) and cuts `4,096`-token (`8 × 512` chunks × `48L`) end-to-end MoE GPU kernel sum from **`926.00 ms` → `722.38 ms` (`-203.62 ms`, `1.28×` faster)** with **`100.0%` bit-exact greedy parity** (`0` token diff across 512/2048/vision/speculative suites). `[MEASURED]`

## When Needed (Trigger)
- Apple10 (`metal4`), `M >= 33` (`> M_ridge(FP16) ≈ 29`), `N > 64`, `K >= 512` `Q4G64` projections when `--activation-format int8` (or `auto`) is selected — serving both wide multi-lane speculative verify (`M = 33..=64`, e.g. `8×` concurrency at `W = 8` → `M = 64`) and prefill blocks (`M >= 65`).
- Sparse Grouped MoE `Q4G64` prefill (`T >= 32`, `D % 64 == 0`, `inter % 64 == 0`, e.g. `E = 128, top_k = 8, D = 2304, I = 1024`) via `encode_moe_bucketed_gemm_tensor_w4a8`: quantize `[T, D]` once (`f32_to_i8_g64`), keep `M = 9..=31` on 4-bucket FP16 (`encode_moe_bucketed_gemm_tensor`), and keep discrete router gates on `>= 10`-bit `FP16`/`FP32` activations so top-`k` expert selection stays invariant.
- Keep `M = 9..=32` on zero-SRAM FP16 `q4_matmul_tensor_m32` (`128` threads, `16` float accumulators/lane) even in `int8` mode for peak DRAM bandwidth and higher decode precision.
- Fuse upstream elementwise ops straight into the quantizer (`swiglu_bf16_to_i8_g64`, `mul_sigmoid_to_i8_g64`, `rmsnorm_fwht32_in_to_i8_g64`, `fwht32_out_add_rmsnorm_fwht32_in_to_i8_g64`, `gdn_norm_gate_fwht32_in_to_i8_g64`) to eliminate intermediate FP32/BF16 DRAM writes.
- Route narrow `N <= 64` projections (`O = 48` decay gates) at `M >= 33` through `q4_matmul_tensor_f16` sharing one `f32_to_f16` activation buffer instead of `q4_matmul_narrow` (`82.64 ms → 61.31 ms`, `-25.8%` across `96` projections × `3,588` rows on M5 Max `[MEASURED]`).
- Enable W4A8 automatically under both `bf16` and `int8`/`auto` activation modes when weights carry two-sided Block-32 Walsh-Hadamard incoherence signs (`has_incoherence()`, keeping `fp32` exact): RHT suppresses per-group activation outliers so group-64 INT8 quantization preserves `100.0%` greedy parity while lifting `64L H=5120 I=17408` RHT prefill from `680/653 tok/s` to `1,119–1,138 / 1,051–1,107 tok/s` (`+67%`) `[MEASURED]`.

## Data Orchestration & Minimal MSL Pattern
```metal
// CRITICAL macOS 26.2 SDK ABI MACRO (when `xcrun metal -c` lacks -mmacosx-version-min=26.2):
#ifndef __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2
#define __MetalTensorOpsAvailability__ 1
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 1
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Per-simdgroup 16x32x16 int8 -> int32 register-resident cooperative tensor:
constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_set, execution_simdgroup> op_set;
matmul2d<desc_acc, execution_simdgroup> op_acc;
auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto acc0 = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
auto acc1 = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

// Lane coordinate map for 16x16/16x32 int8 fragment (avoids 25% overhead of get_multidimensional_index):
inline short2 int8_frag_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}
// Accumulate 4 steps of K=16 (= 1 group of 64) in int32, then fold in exact FP32:
// cf = fma(s_x * s_w, float(acc_i32), fma(b_w, sum_x, cf));
```

## Gotchas & Refutations
- **CRITICAL SDK GOTCHA #1 (`__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`)**: Compiling `.metal` without `-mmacosx-version-min=26.2` leaves `__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ == 260000`, causing Apple's `MPPTensorOpsAvailability.h` to route `get_left/right_input_cooperative_tensor` onto the wrong 32-bit destination layout! Either pass `-mmacosx-version-min=26.2` or pre-define `__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 = 1` before including `MetalPerformancePrimitives.h`. `[MEASURED]`
- **CRITICAL SDK GOTCHA #2 (macOS 27.0 SDK `thread` address-space qualifier in `decltype(ct)`)**: On macOS 27.0 (`metalfe-32023.921`), `MPPTensorOpsTraits.h`'s `__is_cooperative_tensor_type_v<T>` strips cv/ref/ptr but omits `__remove_addrspace_t<T>`, so passing `decltype(ct_a)` (which carries `thread` for a local cooperative tensor variable) into `op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), ...>()` fails SFINAE (`requirement 'false' was not satisfied`)! Always take the unqualified return type via `using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<...>());` so the exact same shader compiles with 0 warnings on both macOS 26 and macOS 27 SDKs. `[MEASURED]`
- **Pre-deinterleave `int8` codes in quantizer**: Having `f32_to_i8_g64` pre-deinterleave `(0,2,4,6),(1,3,5,7)` lane order via `simd_shuffle_xor(send, 1u)` and store `float2(s_x, sum_x)` at coalesced `scales[g * storage_rows + row]` saves register shuffles inside the inner GEMM loop. `[MEASURED]`
- **Subnormal & `NaN` safety**: Zero out scale (`s_x = 0, inv = 0`) when `m <= 0x1p-100f` (avoids `127/m` overflow below `2^-121`), and propagate quiet `NaN` via bit checks (`(bits & 0x7f80) == 0x7f80`) because fast-math can fold `isfinite()` to true.
- **Greedy thinking-chain parity vs `bf16`**: Over 64 layers (48 stateful GDN layers), W4A8 matches `bf16` for ~32–44 chunks (25%–35% of 128-tok `<think>` chain) before minor phrasing divergence (`"async"` vs `"asynchronous"`). Keep `bf16` as default for strict `100.0%` cross-engine greedy parity, and expose `int8` / `auto` as opt-in high-speed prefill. `[MEASURED]`
- **Refutation (`64×64` vs `128×32` on row-major Q4G64)**: `128×32` (`SG_M=4, SG_N=1`, 4× L1 weight reuse) beat `64×64` (`SG_M=2, SG_N=2`) by `+6–8%` (`75.3` vs `70.5 TFLOPS`). `[MEASURED]`
- **Refutation (W4A8 `m32` vs FP16 `m32` for `M = 9..=32` verify)**: Routing `M = 16 / 32` verify batches to `q4_matmul_tensor_w4a8_m32` (`64` threads, `32` rows/SG, `64` accumulator regs/lane) regressed `4×` (`M = 32`) from `150.6–154.7` down to `134.0–144.2 tok/s` (`74.6 ms` vs `44.3 ms` GEMM time) compared to zero-SRAM FP16 `q4_matmul_tensor_m32` (`128` threads, `16` rows/SG, `16` float regs/lane). Keep `M <= 32` on FP16 `m32` and switch to W4A8 at `M >= 33` (`m64`/`m128`). `[MEASURED]`
- **CRITICAL MSL CODEGEN GOTCHA (Register bloat from 2-group pipelining on `128×32` & runtime `if (has_hf1)` inside pipelined `m64`)**:
  - Adding 2-group weight pipelining (`wa[4]+wb[4]`) + `packed_uint4` A preloading to `128×32` (`4×1` SGs) regressed prefill `-7.5%` (`1,057 → 977 tok/s`) due to register pressure; keeping `128×32` on the lean single-group flat loop preserves `75.2–75.6 TFLOPS`.
  - On `64×64` (`m64`, `2×2` SGs, verify `M = 33..=64`), 2-group weight pipelining + `packed_uint4` A loads boosted `8×` verify from `191.8 → 200.1 tok/s` (`+4.3%`) ONLY when specialized at compile time (`template <typename OutT, bool TWO_HF>`) without a runtime `if (has_hf1)` branch inside the pipelined loop (a runtime `if (has_hf1)` with `uint4 qa10 = 0` spilled registers and crashed `8×` from `200.1` to `161.5 tok/s`!). Similarly, avoid C++ lambdas and dual-branch `if/else` instantiation inside `128×32` (`75.5 → 71.8 TFLOPS`). `[MEASURED]`
- **Refutation (4-group `K = 256`, `5.25 KiB` TG-SRAM weight staging in `128×32` `q4_matmul_tensor_w4a8`)**: Staging 4 groups (`K = 256`) of unpacked `int8` weights into threadgroup SRAM across the 4 simdgroups (`SG_M = 4, SG_N = 1`) regressed `3,588`-row W4A8 GEMM sum from `2,487.5 ms` to `2,525.5 ms` cold / `3,142 ms` warm `[MEASURED]`. Because `SG_N = 1`, all 4 simdgroups read the exact same 32 weight rows and already get 4× L1 cache broadcast with zero barriers, whereas TG staging adds `80 / 4 × 2 = 40` `threadgroup_barrier` stalls plus TG SRAM store/load instructions.
- **`w4a8_storage_rows(rows)` (`ceil_div(rows, 16) * 16`) stride invariant**: `encode_q4_matmul_tensor_w4a8_i8` indexes `x_scales` as `scales[g * w4a8_storage_rows(shape.rows) + m]`. Any fused producer kernel writing `x_scales` directly must pass `w4a8_storage_rows(rows)` (never the unpadded `rows` or a larger reusable scratch capacity), or non-16-multiple row counts (`e.g. 889`) will read misaligned group scales and emit `NaN`.
- **[REFUTED / CRITICAL AGX METAL 4 CODEGEN BUG] Runtime `if (has_hf1)` around a second `16×32×16` `int32` destination `cooperative_tensor` (`acc1`) inside a `K`-group loop (`m128`/`m64` Grouped MoE & dense prefill)**:
  - Previously, placing `op_set.run`/`op.run(..., acc1)` and the `cf1[16]` FP32 fold inside a warp-uniform runtime `if (has_hf1)` branch inside the `for (uint g = 0u; g < k_groups; ++g)` loop appeared to save throughput on `E=128` workloads. However, under high 40-core threadgroup occupancy on Apple10 (`E=256, top_k=8, D=2048, I=512`, `12`-buffer MoE kernels pushing live VGPRs past the `104`-VGPR spill threshold), the AGX Metal 4 JIT mis-lowers the live-across-branch SSA PHI / spill-reload edge for the 16th/final element of the second half-tile accumulator (`acc1[15]` / `cf1[15]`), intermittently zeroing it across all 32 lanes of randomly affected simdgroups — **`199/199` corrupt dispatches** on 256-tile `m64` `SplitAffine`, **`26/199`** on `m128` `SplitAffine`, and **`1/99`** on `Interleaved`/`w2` — even when `has_hf1 == true` for every simdgroup (`row_count == 64` or `128`). `[MEASURED]`
  - **Mandatory Invariant**: **NEVER** place `matmul2d::run` on a live destination `cooperative_tensor` inside a runtime conditional branch inside a reduction loop. Always split into a compile-time specialized body `<ACT_TWO_HF, ...>` and branch **once** at the kernel entrypoint (`if (local_row_base + 16u < row_count) body<true, PIPE_2G, ...>(...) else body<false, true, ...>(...)`), emitting unconditional `acc0`/`acc1` and `cf0`/`cf1` straight-line dataflow with direct store macros (no `thread const float*` pointer select) in `<true>` while keeping `<false>` on the lean single-half `acc0`/`cf0` path (`0/499` bit diffs across `m64`/`m128` partial & full tiles, max rel err `0.0034–0.0037` vs FP64). `[MEASURED]`
  - *Re-evaluation trigger*: only revisit if a future macOS / AGX Metal 4 driver version proves `0` bit diffs under `>= 256`-tile high-occupancy 500-iteration stress tests across both `SplitAffine` and `Interleaved` layouts; even then, entrypoint `TWO_HF` specialization already achieves parity latency (`1,112–1,396 us`) with simpler straight-line IR.
- **Refutation (`W6A8` INT8 `q6_matmul_tensor_w6a8` vs cooperative `FP16` `q6_matmul_tensor` on row-major `Q6G64`)**: Unlike `Q4G64` (`4`-bit nibbles unpacked with 1 shift + mask), zero-staging per-lane `W6A8` (`16×32×16` `execution_simdgroup`) must unpack 6-bit codes across 32-bit word boundaries (`3 × uint2` per 4 output cols) on every warp on top of the 170-op scalar FP32 affine fold, hitting M5 Max's scalar ALU ceiling (`241.7 ms` pure + `~14 ms` quant = `255.7 ms` across `1,216` dispatches on `4,096 × {8576, 2304} × 2304` vs **`230.92 ms`** for cooperative `execution_simdgroups<4>` FP16 `q6_matmul_tensor{,_split5}`, which amortizes 6-bit weight dequant `128×` across `BM = 128` rows in `8 KiB` TG SRAM). Keep `Q6G64` prefill on cooperative FP16 `q6_matmul_tensor{,_split5}`. `[MEASURED]`

## Verification & Provenance
- `cargo test --release -p metal --test test_affine4_tensor` (`10/10 PASS`), `cargo test --release -p metal --lib relpos_prefill::tests` (`4/4 PASS`), `genie-verify kernels` (`13/13 PASS`, `bf16_activations` 18 cases) + `--negative-control`, `64L H=5120 I=17408 Q4G64` and `48L E=128 top-8 D=2304 I=1024 Q4G64` workloads on Apple M5 Max (`apple10`/`metal4`).
