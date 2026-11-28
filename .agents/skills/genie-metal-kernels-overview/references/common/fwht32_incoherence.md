# Register-Only Online Block-32 Walsh-Hadamard Transform (`fwht32`)

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait. Model-agnostic; hardware-grounded.
> Target family: `common` (`apple7`–`apple11`, `mac2`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Execute two-sided Block-32 Random Hadamard Transform (RHT) incoherence processing (`H_32 * (D_in ⊙ x)` and `D_out ⊙ (H_32 * y)`) inside a single 32-lane Apple Silicon SIMD group using 5 `simd_shuffle_xor` butterfly stages with **0 bytes of threadgroup SRAM** and **0 extra DRAM passes** when fused into activation quantizers or gated-MLP bridges.

## Hardware Fact & Roofline
- **1:1 hardware SIMD width match**: Every Apple Silicon GPU (`apple7`–`apple11`) has a hardware SIMD group width of **32 lanes**, matching Block-32 Sylvester Walsh-Hadamard (`H_32[i, j] = (-1)^popcount(i & j) / sqrt(32)`) without cross-SIMD communication.
- **Zero SRAM / zero barriers**: A full 32-point butterfly requires `5` `simd_shuffle_xor(v, 1/2/4/8/16)` + `5` `fma` + `1` `rsqrt(32.0f)` instructions entirely in lane registers (`0 B` TG memory, `0` `threadgroup_barrier` calls).
- **1-bit packed sign vectors**: Sign vectors (`±1`) pack to **1 bit per element** (`u32[dim / 32]`, bit `lane = 1` → `-1.0f`, `0` → `+1.0f`), cutting sign bandwidth `32×` vs `i32` (`5120` signs = `640 B`, `17408` signs = `2176 B`, resident in L1 constant cache).
- **Roofline `[INFERRED]`**: Purely memory-bandwidth bound at all shapes (`~11` FLOPs / `5.125–8 B` = `1.4–2.1 FLOP/B` vs `~32 FLOP/B` FP32 ridge). Fusing `fwht32` into existing activation converters (`f32 -> f16`, `f32 -> f16 + row_sums`, `f32 -> i8_g64`, `bf16 SwiGLU -> i8_g64`, `mul_sigmoid -> i8_g64`) eliminates an entire `2 × M × K × 4 B` DRAM round-trip per projection.
- **`[MEASURED]` Microbenchmark** (`Apple M5 Max`, `40c`, `apple10 / metal4`, `cargo test --release -p metal --test test_fwht32 bench_fwht32_bandwidth -- --ignored --nocapture`, 5 warmup / 30–200 timed iters):

| Shape `(M × K)` | `fwht32_in_f32` (`8 B/elem`) | `fwht32_in_to_i8_g64` (`5.125 B/elem`) | `fwht32_bf16_swiglu_to_i8` (`5.125 B/elem`) |
| --- | ---: | ---: | ---: |
| `1 × 5120` (launch-bound) | `7.2 µs` (`5.7 GB/s`) | `9.1 µs` (`2.9 GB/s`) | `9.2 µs` (`2.8 GB/s`) |
| `512 × 5120` | `65.8 µs` (`318.8 GB/s`) | `134.2 µs` (`100.1 GB/s`) | `102.4 µs` (`131.2 GB/s`) |
| `512 × 17408` | **`153.7 µs` (`464.0 GB/s`)** | `258.4 µs` (`176.8 GB/s`) | `283.1 µs` (`161.3 GB/s`) |

## When Needed (Trigger)
- Any quantized projection whose weights were rotated by two-sided Block-32 RHT (`W_rot = (H_32 * D_out) * W * (D_in * H_32)`), carrying per-axis `input_signs` and/or `output_signs`.
- **Zero-overhead gating**: Represent signs as `Option<Box<IncoherenceSigns>>` so unrotated projections skip `fwht32` with zero branch/memory cost.
- **When NOT to use**: Never run on unrotated weights, and never split a rotated projection along an output dimension that is not a multiple of `32` prior to running the 32-point output butterfly.

## Data Orchestration & Minimal MSL Pattern
Exact sign convention (`H_32` is symmetric orthogonal, `H_32^2 = I`):
- **Input RHT** (before matmul with `W_rot`): `x_rot = H_32 * (D_in ⊙ x)`
- **Output RHT** (after matmul with `W_rot`): `y = D_out ⊙ (H_32 * y_rot)`
- Identity: `D_out * H_32 * [(H_32 * D_out) * W * (D_in * H_32)] * (H_32 * D_in * x) = W * x`.

```metal
constant float FWHT32_INV_SQRT32 = 0.17677669529663688f; // 1.0 / sqrt(32.0)

inline float fwht32_sign(device const uint* packed_signs, uint block_idx, uint lane) {
    uint word = packed_signs[block_idx];
    return ((word >> lane) & 1u) ? -1.0f : 1.0f;
}

inline float fwht32_butterfly(float v, uint lane) {
    v = fma(v, (lane & 1u)  ? -1.0f : 1.0f, simd_shuffle_xor(v, 1u));
    v = fma(v, (lane & 2u)  ? -1.0f : 1.0f, simd_shuffle_xor(v, 2u));
    v = fma(v, (lane & 4u)  ? -1.0f : 1.0f, simd_shuffle_xor(v, 4u));
    v = fma(v, (lane & 8u)  ? -1.0f : 1.0f, simd_shuffle_xor(v, 8u));
    v = fma(v, (lane & 16u) ? -1.0f : 1.0f, simd_shuffle_xor(v, 16u));
    return v * FWHT32_INV_SQRT32;
}
```

- **64-element group quantizer fusion (`fwht32_in_to_i8_g64`, `fwht32_bf16_swiglu_fwht32_to_i8_g64`, `fwht32_in_to_f16_rowsums`)**: One 32-lane SIMD group owns one 64-element quantization group by transforming consecutive blocks `2*g` (`lo`) and `2*g+1` (`hi`) in registers, then computing `simd_max(fmax(fabs(lo), fabs(hi)))` or `simd_sum(lo + hi)` directly — zero TG SRAM and zero barriers.
- **Kernel catalog (`crates/metal/kernels/nn_fwht32.metal`, `crates/metal/src/nn/fwht32.rs`)**:
  - Standalone & multi-slice output RHT: `fwht32_in_f32`, `fwht32_out_f32`, `fwht32_out_add_f32`, `fwht32_out_split_ba_f32`, `fwht32_out_split2_f32`, `fwht32_out_split3_f32`, `fwht32_out_qkv3_f32`
  - Fused input quantizers: `fwht32_in_to_f16`, `fwht32_in_to_f16_rowsums`, `fwht32_in_to_i8_g64`
  - Fused RMSNorm + input RHT (+ optional residual output-RHT): `rmsnorm_fwht32_in_{f32,to_f16,to_f16_rowsums,to_i8_g64}` (`256` threads/row; `_to_i8_g64` also emits zero-padded FP16 when `dims.w > 0` so W4A8 main projections and narrow FP16 gates share one pass), `fwht32_out_add_rmsnorm_fwht32_in_{f32,to_f16,to_f16_rowsums,to_i8_g64}`
  - Fused MLP bridges (out-RHT `gate` & `up` → SiLU*mul → in-RHT `down`, both split and concatenated `[rows, 2 * cols]` BF16): `fwht32_swiglu_fwht32_f32`, `fwht32_swiglu_fwht32_to_f16`, `fwht32_swiglu_fwht32_to_f16_rowsums`, `fwht32_bf16_swiglu_fwht32_to_i8_g64`, `fwht32_bf16_concat_swiglu_fwht32_to_{i8_g64,f16}`
  - Fused gating & per-head norm bridges: `mul_sigmoid_fwht32_in_{f32,to_f16,to_f16_rowsums,to_i8_g64}`, `gdn_norm_gate_fwht32_in_{f32,to_f16,to_f16_rowsums,to_i8_g64}` (`1` simdgroup = `32` threads per `(row, head)`, `32×` parallelization over scalar `gdn_norm_gate`)
- **Load-time zero-copy shared-input projection concatenation**: Concatenating sibling RHT projections that share `input_signs` (`[q; k; v]`, `[qkv; z]`, `[gate; up]`) into single contiguous buffers at load time with zero-copy `buffer_view` sub-slices (zero extra resident RAM) cuts prefill GEMM launches in half and pairs with `fwht32_out_split{2,3}_f32` and `fwht32_bf16_concat_swiglu_fwht32_to_{i8_g64,f16}`. Combined with fused norm/RHT/W4A8 bridges on M5 Max (`64L H=5120 I=17408` two-sided RHT `Q4G64`), prefill rises from `680/653 tok/s` to **`1,119–1,138 / 1,051–1,107 tok/s` (`1,156 tok/s` per `1,024`-row block, `+67%`)** and `M = 1` decode rises from `27.3 → 28.9 tok/s` (`31.7 ms` GPU) with `100.0%` greedy parity vs exact `fp32`, leaving all non-GEMM RHT + norm + SwiGLU + residual work at just `5.6%` (`200.6 ms` across `3,545` tokens) of prefill time `[MEASURED]`.

## Gotchas & Refutations
1. **Non-32-divisible output sub-slices straddle a Hadamard block**:
   - When a rotated projection concatenates two adjacent heads/gates of width `H` where `H % 32 != 0` but `2 * H % 32 == 0` (e.g. `48 + 48 = 96 = 3 × 32`), Hadamard block `1` mixes elements `[32..48)` of the first slice with `[0..16)` of the second. Splitting the weight matrix before applying `fwht32_out` silently corrupts all 32 straddling channels.
   - **Rule**: Keep straddling slices fused through the GEMM and de-interleave via `fwht32_out_split_ba_f32` *after* the 32-point butterfly completes. Conversely, reordering blocks whose width is a multiple of `32` (e.g. `256 = 8 × 32`) preserves every `H_32` block verbatim.
2. **Load-time affine zero-point folding (`bias = -scale * zp`)**:
   - Converting asymmetric `Q4G64` `(scale, 4-bit zp)` weights to Genie's native affine `(scale, bias = f32_to_bf16_rne(-scale * zp))` layout at load time lets every existing `Q4` GEMV, skinny HMMA, Metal 4 FP16, and W4A8 INT8 kernel run rotated checkpoints unmodified.
3. **Exact `NaN` / zero parity in fused `fwht32_in_to_i8_g64`**:
   - Replicating `f32_to_i8_g64`'s guard (`max_abs > 0.0f ? max_abs / 127.0f : (isnan(max_abs) ? max_abs : 0.0f)`) guarantees **byte-for-byte identical** INT8 codes vs unfused `fwht32_in_f32 + f32_to_i8_g64`, including all-zero and `NaN` groups.
4. **Unfused `fwht32_out` overhead (~5% at large `M`)**:
   - Separate post-GEMM `fwht32_out` passes incur an extra DRAM read/write of output activations; fusing `fwht32_out` into TensorOps GEMM epilogues is the lever to reclaim that last ~5% on large-`M` prefill.

## Verification & Provenance
- `make lint metallib` (`xcrun metal -Wall`): **0 warnings**.
- `cargo test -p metal --test test_fwht32` — **`6/6 PASS`** (`0.13 s` on `Apple M5 Max`, `apple10 / metal4`, macOS 26.6):
  - Standalone `fwht32_in/out/roundtrip`: `max_abs < 1e-5` vs exact `f64` Sylvester `H_32` across `(1×32, 1×96, 4×128, 19×5120)`.
  - Two-sided rotated matmul + `fwht32_out_add_f32`: `max_abs < 1e-4` vs unrotated dense `f64` reference; `fwht32_out_split_ba_f32` (`48 + 48`): `max_abs < 1e-5`.
  - `fwht32_in_to_i8_g64`: byte-for-byte identical INT8 codes vs unfused reference (including zero and `NaN` blocks).
  - Negative controls: swapped input/output RHT diverges (`> 0.1`); 1-bit sign flip diverges (`> 1e-2`); invalid sign lengths/values rejected.
