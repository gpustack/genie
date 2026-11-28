# Bit-Width-Aware Tiling & Regime Selection

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Select `(BM, BN, BK, SG_M, SG_N)` and dispatch regime thresholds from actual weight bit-width `W`, compute activation dtype `A`, and row count `M` rather than hard-coding one tile across mixed-precision layers.

## Hardware Fact & Roofline
1. **Valid `(W, A)` pairs on Apple Silicon**:
   - Native hardware matrix activation dtypes: `A32` (FP32), `A16` (FP16/BF16, all families), `A8` (INT8, **2× TFLOPS on `apple10` Metal 4 only**).
   - `A4` / `A5` / `A6` have no native matrix hardware on M1–M5; never quantize activations below `int8`.
   - Always maintain `W ≤ A`. Unsigned `Q4` (`0..15`), `Q5` (`0..31`), `Q6` (`0..63`) zero-extend into signed `int8_t` (`-128..127`) with zero overflow; `Q8` (`0..255`) maps via `q - 128` offset.
2. **Three physical tile laws**:
   - **Regime cutoff scales with `M_ridge(W, A)`**: `M_ridge ≈ (Peak_TFLOPS / BW_TB_s) * (W_bytes / 2)`.
   - **Reduction tile `BK` must align with weight packing & group size**:
     - `Q4G64` (`32 B/group`), `Q5G64` (`40 B = 10 u32`), `Q6G64` (`48 B = 12 u32`), `Q8G64` (`64 B = 16 u32`) → **`BK = 64`** avoids cross-group metadata reloads AND avoids mid-word bit-splits on 5-bit/6-bit!
     - Unquantized `BF16` has no group boundary → `BK = 32` minimizes register pressure and enables double-buffered staging.
   - **Aspect ratio `BM × BN` balances L1 weight reuse vs register/SRAM footprint**:
     - Staged FP16 (`W4A16`, 8 KiB SRAM per `64×64` weight tile): `128×64` (`M > 64`), `64×64` (`33..64`), `32×32` (`≤ 32`).
     - Zero-staging INT8 (`W4A8`, higher register pressure from `int32 → fp32` group fold): **`128×32` (`SG_M=4, SG_N=1`)** gives 4× L1 weight-row reuse across simdgroups (`75.33 TFLOPS` vs `70.5` for `64×64` `[MEASURED]`).

## When Needed (Trigger)
- Mixed-precision models (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`) where different projections in the same layer carry `Q4`, `Q5`, `Q6`, `Q8`, and `BF16`.
- Prefill blocks ranging from short prefix-cache tails (`M = 1..32`) to cold blocks (`M = 512..1024`).

## Data Orchestration & Minimal Dispatch Contract
```rust
// Conceptual bit-width-aware selector:
// (GpuFamily, W_bits, A_dtype, M, N, K) -> TilePlan { BM, BN, BK, kernel }
// - M == 1: bandwidth-bound GEMV (q4_decode_pair / q6_matmul_row / q8_matmul_row / bf16_matmul)
// - M in 2..=8 & K >= 512: skinny HMMA (S=8 on Apple10, ks4/S=4 on Apple8)
// - M >= 9 (W4A16): tensor_m32 (<=32) / tensor_m64 (<=64) / tensor_128x64 (>64)
// - M >= 32 & N > 64 & K >= 512 (Apple10 W4A8): w4a8_m32 (<=32) / w4a8_m64 (<=64) / w4a8_128x32 (>64)
// - Narrow sensitive gates (N <= 64, e.g. GDN in_proj_a/b O=48): stay exact FP32 / non-W4A8
```

## Gotchas & Refutations
- **Narrow synthetic fixtures (`K < 512`)**: Keep `Q4_SKINNY_MIN_INPUT = 512` so narrow unit-test fixtures (`K = 128..256`) stay on exact FP32 decode paths and preserve bit-exact `batch_decode` parity without affecting any real model (`K >= 1024`). `[MEASURED]`
- **Narrow GDN decay gates (`N = 48`)**: Never route `in_proj_a` / `in_proj_b` through FP16/INT8 matrix kernels; small errors compound exponentially inside recurrent GDN decay `exp(g_t)`. `[MEASURED]`
- **Refutation (`W4A8` at `M < 32`)**: At small `M`, dynamic INT8 quantization + scalar affine fold overhead outweighs INT8 TensorOps gain; gate W4A8 at `M >= 32`. `[MEASURED]`

## Verification & Provenance
- Verified on Apple M5 Max (`40c`, `apple10`/`metal4`) and Apple M2 Ultra (`76c`, `apple8`/`metal4`) via `test_affine4_tensor`, `test_affine4_half`, `genie-verify kernels` (`13/13 PASS`), and `64L H=5120 I=17408` `q4` + `q4-dynamic` benchmarks.
