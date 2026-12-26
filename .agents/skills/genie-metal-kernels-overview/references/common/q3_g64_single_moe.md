# Affine Q3G64 Single-Matrix 512-Expert MoE (Metal 3 & Metal 4 TensorOps)

> Target family: `common` (`apple7`–`apple11`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Provide lossless, zero-repacking affine `Q3G64` (`3`-bit unsigned packed + per-`64` `BF16` scale & bias) grouped 512-expert single-matrix MoE (`w1` + elementwise activation, `w2`, zero `w3`) across universal Metal 3 (`nn_moe_q3.metal`) and Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` (`nn_moe_q3_tensor.metal`).

## Hardware Fact & Roofline
- **Q3G64 Data Contract (`crates/metal/src/nn/q3_moe.rs`, `nn_moe_q3.metal`, `nn_moe_q3_tensor.metal`)**:
  - Group size `Q3_G64_GROUP_SIZE = 64`: `2` half-groups of `32` unsigned 3-bit integers (`0..=7`), each packing `32 × 3 = 96` bits into **exactly `3` little-endian `uint32_t` words** (`u0, u1, u2` with zero wasted bits; `i = 10` straddles `u0[30..31] | u1[0]`, `i = 21` straddles `u1[31] | u2[0..1]`), giving **`6` `uint32_t` words (`24 B`)** per 64-weight group plus `2 B` `BF16` scale and `2 B` `BF16` bias (`28 B / 64 weights = 0.4375 B/weight`, `17.6%` smaller than OCP `MXFP4`). Bit-exact (`max_diff = 0.0`) verified against MLX `mx.dequantize(..., group_size=64, bits=3)`. `[MEASURED]`
  - **Zero-`uitofp` Factored GEMV Algebra (`1 + q/8` IEEE-754 Mantissa Injection)**:
    - `as_type<float>(0x3F800000u | (q << 20u)) == 1.0f + float(q) * 0.125f` unpacks unsigned 3-bit codes (`0..=7`) directly in FP32 with **zero `uitofp` instructions and zero `8388608.0f` bias subtractions**, folding the affine group equation as `s * dot(q, x) + b * sum_x = (8*s) * dot(1 + q/8, x) + (b - 8*s) * sum_x`. `[MEASURED]`
    - **8-Lane Sub-Warp Exact Half-Group Layout (`nn_moe_q3.metal`)**: partitioning each 32-lane simdgroup into `4` independent 8-lane sub-warps (`4` cols/SG = `16` cols/TG across ALL `M = 1..=16`, `1` exact 32-weight half-group `u0, u1, u2` per lane = `4` groups = `256` weights/step) achieves `100%` SIMD lane utilization on both `K = 768` (`3 × 256`) and `K = 4096` (`16 × 256`), eliminates duplicate word loads and cross-lane shuffles, cuts `s[g]/b[g]` loads `4×` vs 8-weights/lane, holds only `1` accumulator + `3` pointers + `2 × float4` live (`0` `alloca` spills), reduces in `3` `simd_shuffle_xor` steps, and evaluates `q3_eval_single_act` (`ClampedSquaredRelu` / `Silu`) or relaxed atomics `4`-way in parallel across lanes `{0, 8, 16, 24}`. `[MEASURED]`
  - **Exact-Group `BK = 64` Metal 4 TensorOps (`nn_moe_q3_tensor.metal`)**:
    - Setting `BK = 64, BN = 64` (`w_tile[64 * 64]` `half` = **`8 KiB`** TG SRAM, `4` concurrent TGs/core on Apple10's `32 KiB` TG SRAM) maps each of `128` threads to one exact half-group (`32` weights = `3` `u32` words -> `8 × half4` vector stores), eliminating duplicate `u1` loads and halving `threadgroup_barrier` and `matmul2d::run` iterations relative to `BK = 32`. `[INFERRED]`
    - Dynamic `dextents<int32_t, 2>(64, int(row_count))` clamps hardware DMA strictly at `row_count`, blocking `0x7E00` NaN-poisoned tail rows from contaminating valid rows. `[MEASURED]`
- **Apple10 (`M5 Max`, 40c, Metal 4) Measured Performance (`E = 512, D = 768, I = 4096, top_k = 10`, `2.75 MB/expert`, `ClampedSquaredRelu`)** `[MEASURED]`:
  - `16×` batched `route_remap_plan_e512` + `planned_combine` GEMV (`moe_gemv_w1_single_q3_g64_r{1,4,8}` + `moe_gemv_w2_combine_q3_g64_r{1,4,8}`, before `32`-lane `uitofp` -> after `8`-lane sub-warp zero-`uitofp`):
    - `M = 1`: `178.2 us/layer` (`154.5 GB/s`) -> **`67.6 us/layer` warm (`407.4 GB/s`, `2.64×`)** | **`86.1 us/layer` cold rotating (`319.6 GB/s` incl. `15.6 us` plan; `400.7 GB/s` pure `w1=33.3 + w2=35.4 us`)**
    - `M = 2`: **`121.1 us/layer` warm (`454.5 GB/s`)** | **`143.7 us/layer` cold (`383.0 GB/s` incl. `19.1 us` plan; `446.5 GB/s` pure `w1=59.7 + w2=63.6 us`)**
    - `M = 4`: `301.2 us/layer` (`365.6 GB/s`) -> **`252.7 us/layer` warm (`435.7 GB/s`)** | **`255.3 us/layer` cold (`431.2 GB/s` incl. `29.3 us` plan; `491.3 GB/s` pure `w1=110.6 + w2=113.5 us`)**
    - `M = 8`: `554.9 us/layer` (`396.8 GB/s`) -> **`486.3 us/layer` warm (`452.8 GB/s`)** | **`485.4 us/layer` cold (`453.7 GB/s` incl. `47.5 us` plan; `506.7 GB/s` pure `w1=215.7 + w2=218.9 us`)**
  - Bucketed `{64, 32, 16}` prefill (`nn_moe_q3.metal` HMMA vs `nn_moe_q3_tensor.metal` Metal 4 TensorOps):
    - `M = 64`: HMMA `9.990 ms` (`0.81 TFLOPS`) vs TensorOps **`3.987 ms`** (`2.02 TFLOPS`, **`2.51×`**)
    - `M = 256`: HMMA `12.146 ms` (`2.65 TFLOPS`) vs TensorOps **`5.105 ms`** (`6.31 TFLOPS`, **`2.38×`**, `28L` MoE-only `~1,791 tok/s`)
    - `M = 512`: HMMA `12.474 ms` (`5.16 TFLOPS`) vs TensorOps **`5.601 ms`** (`11.50 TFLOPS`, **`2.23×`**, `28L` MoE-only `~3,265 tok/s`)

## When Needed (Trigger)
- Single-matrix (`MoeW13Layout::Single`, `bits == 3`, `group_size == 64`, `64`-aligned `hidden_size` & `intermediate_size`) MoE layers using `ClampedSquaredRelu`, `Silu`, or identity activation:
  - `M = 1..=16`: `encode_moe_q3_g64_single_indirect_gemv_wave` or pre-planned `encode_moe_q3_g64_single_indirect_gemv_planned_combine{,_buffers}` (`w1_tiles = intermediate_size.div_ceil(16)` and `w2_combine_tiles = hidden_size.div_ceil(16)` uniformly across all `M = 1..=16`, matching `moe_mxfp4_w{1,2_combine}_tiles_per_expert`).
  - `M >= 16` on Metal 3 (`BaselineMma` / `HalfMma`): `encode_moe_q3_g64_single_bucketed_mma_wave` (`{64, 32, 16}` buckets, `BK = 32` half-group staging, `24.25 KiB` SRAM at `BM = 64`).
  - `M >= 16` on Apple10+ Metal 4 (`TensorOps`): `encode_moe_q3_g64_single_bucketed_tensor_wave` (`{64, 32, 16}` buckets, `BK = 64` `8 KiB` weight staging, `FP16` inter handoff).

## Data Orchestration & Minimal MSL Pattern
```metal
// 4 independent 8-lane sub-warps per 32-lane SG (`16` cols/TG, `256` weights/step):
uint sub_id = simd_lane >> 3u;   // 0..3 -> column within SG
uint sub_lane = simd_lane & 7u;  // 0..7 -> 4 groups x 2 half-groups of 32 weights
uint g_lane = sub_lane >> 1u;
uint half_lane = sub_lane & 1u;
// Zero-`uitofp`, zero-bias-subtract unpack (`1 + q/8` in [1.0, 1.875]):
float4 q0 = as_type<float4>(((uint4(bits24) << uint4(20u, 17u, 14u, 11u)) & 0x00700000u) | 0x3F800000u);
float s8 = 8.0f * sc;
acc = fma(s8, dot_unit, fma(bi - s8, sum_x, acc));
// 3-shuffle sub-warp reduction + 4-way parallel activation/atomic across lanes {0,8,16,24}:
acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
```

## Gotchas & Refutations
- **Zero-padding assumption on `u2[30..31]` is FALSE**: `32 × 3 = 96` bits fill all 96 bits of `(u0, u1, u2)` completely (`i = 31` occupies bits `29..=31` of `u2`). Never mask or assume top bits of `u2` are zero. `[MEASURED]`
- **Duplicate expert IDs in a single token's `top_k` list**: Indirect GEMV caps per-expert multiplicity at `MAX_ROWS` (`1, 4, 8, 16`) assuming `top_k` experts per token are distinct; synthetic test harnesses must generate distinct expert IDs per token. `[MEASURED]`
- **Zero `alloca` spills**: Holding `1` scalar `acc` + streaming `2 × float4` `x` pairs inside `q3_fold32_u3_unit` keeps `xcrun metal -O2 -S -emit-llvm` at `0` private-memory `alloca` spills across all GEMV kernels. `[MEASURED]`
- **Refuted — Zero-atomic direct `M = 1` `w2_combine` (`192` TGs, `4` cols/TG looping over `num_active` experts)**: Measured slower than indirect atomic `w2_combine` on Apple10 (`116.7 / 118.3 us/L` cold vs `105.4 / 106.9 us/L` cold for the same inner loop) because `192 / 40 = 4.8` TGs/core incurs a `20%` wave-tail imbalance and serializes expert loads per TG, whereas indirect `[48, 10, 1] = 480` TGs (`12.0` TGs/core) executes all 10 experts in parallel with negligible relaxed-atomic tail cost. *Re-evaluation trigger*: very large `D >= 4096` (eliminating wave tail at `D/4 >= 20 × cores`) combined with `top_k >= 32` atomic contention. `[MEASURED]`
- **Refuted — `64`-thread (`2` SGs × `2` cols/sub-warp) `x`-sharing Q3G64 GEMV**: Measured slower than `128`-thread (`4` SGs × `1` col/sub-warp) across all `M ∈ {1, 2, 4, 8}` on Apple10 (`M=1`: `72.6 / 92.7 us` vs `67.6 / 86.1 us`) because `x`/`inter_in` (`3`/`16 KiB`) already hit L1 while doubling VGPRs, halving SG occupancy, and serializing 2 `precise::tanh` activations in `sub_lane == 0`. *Re-evaluation trigger*: activation vectors exceeding per-core L1 cache (`K >= 32768`). `[MEASURED]`
- **Refuted — `32`-lane warp × `8` weights/lane (`256`/warp) with 4 cols/SG**: Measured `48.1 us` (`286 GB/s`) on `w1` `M=1` vs `33.3 us` (`413 GB/s`) for `8`-lane sub-warps (`32` weights/lane), due to `4×` redundant `s[g]/b[g]` loads, `2`-word sub-chunk reconstruction, and `4×` serial `precise::tanh` in `lane 0`. *Re-evaluation trigger*: sub-32 group sizes (`group_size < 32`) where 32 weights/lane would cross group boundaries. `[MEASURED]`

## Verification & Provenance
- `xcrun metal -Wall -c`: `0` warnings and `0` GEMV `alloca` spills on `nn_moe_q3.metal` (`-std=metal3.1`) and `nn_moe_q3_tensor.metal` (`-std=metal4.0`). `[MEASURED]`
- `MTL_DEBUG_LAYER=1 cargo test -p metal --lib --features device-tests --release q3_moe`: all `5/5` tests pass (`D=256, I=512` and `D=768, I=4096`; `ClampedSquaredRelu` & `Silu`; `0x7E00` NaN-poisoned TensorOps scratch; negative-control rejection of perturbed bits/scales/biases). `[MEASURED]`
- `genie-verify kernels --kernel q3_g64_moe` (`20/20` cases pass, `max_abs = 3.11e-4`, `233.1 ms`) + `--negative-control` rejection (`exit 1`). `[MEASURED]`
- Hardware verified on: `Apple M5 Max (40c, apple10, Metal 4)`.
