# Affine 5-Bit Group-64 (`Q5G64`) Bitstream Unpacking & `BK = 64` Staging

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Unpack MLX-exact affine 5-bit group-64 (`Q5G64`, `10 u32` = `40 bytes` per 64-weight group) weights at full DRAM read bandwidth during `M = 1` decode and high `simdgroup_half8x8` throughput during prefill with zero cross-group bit splits across all Apple7–Apple10+ GPUs.

## Hardware Fact & Roofline
- **Bit-packing geometry**:
  - `8` consecutive 5-bit unsigned codes `q[0..8]` (`0..31`) occupy `40 bits = 5 bytes` in contiguous little-endian bitstream order (matching `mlx.core.quantize(..., group_size=64, bits=5, mode="affine")`).
  - `32` weights (one **half-group**) occupy **`160 bits = 20 bytes = exactly 5 u32 words`** (`u0..u4`).
  - `64` weights (one **quantization group**) occupy **`320 bits = 40 bytes = exactly 10 u32 words`** (`u0..u9`), paired with one `bf16` scale and one `bf16` bias (`44 bytes / 64 weights = 0.6875 B/weight` total).
- **Roofline ridge point** (`W_bytes ≈ 0.6875` incl. metadata, `0.625` packed payload):
  - Apple M5 Max (`40c`, `538 GB/s` RO, `~15.5 TFLOPS` baseline `simdgroup_half8x8`, `~63.7 TFLOPS` FP16 TensorOps): `M_ridge ≈ 10` for universal `simdgroup_half8x8`, `~36` for FP16 TensorOps `[INFERRED]`.
  - Apple M2 Ultra (`76c`, `~700 GB/s` RO, `~27 TFLOPS` `simdgroup_half8x8`): `M_ridge ≈ 12` `[INFERRED]`.
- **Measured Apple M5 Max (`40c`, `apple10`/`metal4`) throughput (`test_affine5`, batched dispatches with DVFS warmup)**:
  - `M = 1` decode (`q5_matmul_row`, `1×5120×5120`): **`0.035 ms` (`516.60 GB/s`)**; `q5_matmul_row_bf16`: **`0.029 ms` (`633.12 GB/s`, SLC-warm 18 MB)** `[MEASURED]`.
  - `M = 1` decode (`q5_matmul_row`, `1×17408×5120`, ~61 MB > SLC): **`0.112 ms` (`547.61 GB/s`)**; `q5_matmul_row_bf16`: **`0.114 ms` (`538.32 GB/s`)** (~100% of M5 Max RO DRAM ceiling) `[MEASURED]`.
  - `M = 512` prefill (`q5_matmul_mma`, `512×17408×5120`, `64×64` tile, `9.5 KiB` TG SRAM): **`6.865 ms` (`13.30 TFLOPS`)**; `q5_matmul_mma_bf16`: **`6.832 ms` (`13.36 TFLOPS`)** (~87–88% of `q4_matmul_mma_half`'s `15.21 TFLOPS` on the same host) `[MEASURED]`.
  - `M = 512` Apple10 Metal 4 prefill (`q5_matmul_tensor`, `512×4608×2304`, `128×64×64`, `8 KiB` TG-staged `half` weight + direct device `half` activation): **`0.239 ms` (`45.56 TFLOPS`)** vs `q5_matmul_mma` `0.848 ms` (`12.82 TFLOPS`) = **`3.55×` speedup** (`max_abs = 2.38e-6` vs MMA, `2.6e-4..4.2e-4` scaled vs FP64) `[MEASURED]`.
  - `M = 2..=32` Apple10 Metal 4 small-M intra-TG Split-K (`q5_matmul_sg_tensor_sk{4,8}_{r8,m16,r32,m32}`, `m16_sk8_part`, `gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, `hc_up_gated_mix_q5_g64_m16`, `>= 256 MiB` cold-DRAM ring on M5 Max): specializing 80-bit (`2.5 u32`) lane straddling on `(cx >> 1) * 5 + (cx & 1) * 2` (`3`-word window shifted by `(cx & 1) * 16`) with branchless FP16 exponent injection (`0x6400u | code`, `0` `uitofp`) compiles all `10` `Q5G64` small-M kernels to `max_threads_per_threadgroup = 1024` (`<= 80` VGPRs even on `SK = 8`), reaching **`399–408 GB/s`** (`RawF16`) / **`360–368 GB/s`** (`F32`, `+13.5%` vs `q5_matmul_skinny`) at `M = 2..8` on `4096×2048` and **`391–403 GB/s` (`3.51×` vs `q5_matmul_tensor_m64`'s `114.8 GB/s`; `4.73×` on `2048×2048`)** at `M = 16` `[MEASURED]`.

## When Needed (Trigger)
- `Q5G64` layers in `q5` or mixed-precision `q5-dynamic` checkpoints (`in_features % 64 == 0`).
- `q5_matmul_row{,_bf16}` for `M = 1` memory-bound decode, narrow outputs (`N < 256` via 4-way intra-TG split-K), and exact FP32 small-batch rows.
- `q5_matmul_mma{,_bf16}` for universal Apple7–Apple10+ prefill (`M >= 16`) where baseline `simdgroup_half8x8` + FP32 accumulation is needed.
- **When NOT to use `q5_matmul_mma` or `q5_matmul_tensor_m64` on Apple10 small-M**: On Apple10 (`metal4`), route `M = 2..=32` (and `M > 128` `1..=32` tails) to `q5_matmul_sg_tensor_sk{4,8}_{r8,m16,r32,m32}` (`3.5–4.7×` faster than `q5_matmul_tensor_m64`), and route large prefill (`M > 32`) to `q5_matmul_tensor{,_m64}` (`3.55×` faster than `q5_matmul_mma`); keep `q5_matmul_skinny` and `q5_matmul_mma` strictly for `BaselineMma`/`HalfMma` (`apple7`–`apple9`) and scratch-omitted fallbacks.

## Data Orchestration & Minimal MSL Pattern
```metal
// 1. Exact 5-bit little-endian unpack of 8 codes from 40 bits split into
//    `a` (low 32 bits: q0..q5) and `b` (high 10 bits: q6..q7).
inline void q5_unpack8_raw(uint a, uint b, thread float4& lo, thread float4& hi) {
    lo = float4(
        float((a >>  0u) & 0x1Fu), float((a >>  5u) & 0x1Fu),
        float((a >> 10u) & 0x1Fu), float((a >> 15u) & 0x1Fu));
    hi = float4(
        float((a >> 20u) & 0x1Fu), float((a >> 25u) & 0x1Fu),
        float((b >>  0u) & 0x1Fu), float((b >>  5u) & 0x1Fu));
}

// 2. Decode (M = 1): each lane owns one 32-weight half-group (5 contiguous `uint`
//    words, zero cross-lane word duplication) with 2x K-unrolling and factored
//    affine fold `acc = fma(scale, dot(q, x), fma(bias, sum(x), acc))`.
//    Chunk 0 (q0..7):  a = u0,                        b = (u0 >> 30) | (u1 << 2)
//    Chunk 1 (q8..15): a = (u1 >> 8)  | (u2 << 24),   b = u2 >> 6
//    Chunk 2 (q16..23):a = (u2 >> 16) | (u3 << 16),   b = u3 >> 14
//    Chunk 3 (q24..31):a = (u3 >> 24) | (u4 << 8),    b = u4 >> 22

// 3. Prefill (`q5_matmul_mma`, 64x64 tile, 128 threads, 9.5 KiB TG SRAM):
//    Outer loop advances by full `BK = 64` groups (`w_ptr += 10`, load `scale`/`bias` once).
//    Each group stages two `32`-weight half-groups (`w[0..4]` then `w[5..9]`):
//    - `c = lane & 63` (output col), warp-uniform `w_sub = lane >> 6`:
//      SG 0-1 (`w_sub=0`) load `w[0..2]` -> unpack k=0..15;
//      SG 2-3 (`w_sub=1`) load `w[2..4]` -> unpack k=16..31.
```

## Gotchas & Refutations
- **Refutation (`18 KiB` single-stage `64×64×64` TG tile vs `9.5 KiB` `2×32` half-group staging)**:
  - Staging a full `[64, 64+8]` activation tile + `[64, 64+8]` weight tile (`18.0 KiB` TG SRAM) alongside `acc[16]` (`32` float regs) and 8-step `4×4` HMMA collapsed M5 Max `512×17408×5120` throughput to **`0.90 TFLOPS` (`101.58 ms`)** due to TG SRAM / register residency exhaustion (even after removing activation prefetch arrays and coalescing row loads). `[MEASURED]`
  - Keeping the outer loop aligned to `BK = 64` (`10 u32` words, single `scale`/`bias` load) while staging two `32`-weight half-groups (`5 u32` words each) in **`9.5 KiB` TG SRAM** (`act_tile[64×40]` + `w_tile[32×72]`) jumped throughput by **`14.9×`** to **`13.30 / 13.36 TFLOPS` (`6.865 / 6.832 ms`)**. `[MEASURED]`
- **MSL `threadgroup` storage rule**: Variables in `threadgroup` address space cannot be declared inside non-`kernel` inline helper templates (`error: variables in the threadgroup address space cannot be declared in a non-qualified function`); declare `threadgroup` arrays in the `kernel` entry points and pass them as `threadgroup T*` pointers into shared templates. `[MEASURED]`
- **5-bit word alignment**: `in_features` must be divisible by `64` (`10 u32` words/group = `40 bytes`); `32` weights = `5 u32` words is the smallest word-aligned sub-unit (never split at `16` weights across a group boundary because `16 * 5 = 80 bits = 2.5 u32`).

## Verification & Provenance
- `xcrun metal -Wall -c crates/metal/kernels/nn_linear_q5.metal` (`0` warnings).
- `cargo test --release -p metal --test test_affine5 -- --nocapture`: `4/4 PASS` across `M ∈ {1, 2, 7, 16, 33, 64, 128}`, `N ∈ {48, 70, 128, 512}`, `K ∈ {64, 256, 5120}` with non-zero signed biases against exact CPU `f64` reference (tolerances: `1.0e-3` FP32 row, `1.0e-2` BF16 row, `2.0e-3` scaled FP32 MMA, `1.0e-2` scaled BF16 MMA) + explicit negative controls rejecting perturbed outputs and 1-bit-shifted bitstreams.
- Verified on Apple M5 Max (`40c`, `apple10`/`metal4`, macOS 26).
