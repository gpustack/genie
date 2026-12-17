# Apple10 Centered `Q5G64` `W5A8` & `0.0%`-Bloat `PlanarQ5Weight`

> Target family: `apple10` (M5 / M5 Pro / M5 Max / M5 Ultra) · Metal: `metal4`
> Status: `✅ Verified`

## Purpose
Lift Apple10 `Q5G64` prefill GEMMs (`M > 32`) from FP16 TensorOps (`~53.8 TFLOPS`) to coalesced `int8 × int8 → int32` Neural Accelerator throughput (`88.84 TFLOPS`) with `0.0%` weight byte bloat and `2.76×` lower activation-quantization RMS noise via centered `q' = q - 16 ∈ [-16, +15]` weights and exact FP32 `sum_x` bias folding.

## Hardware Fact & Roofline
- **Centered `Q5G64` algebra (`q' = q - 16 ∈ [-16, +15]`)**:
  - For each 64-element group `g`, `w = s_w · q + b_w = s_w · (q - 16) + (b_w + 16 · s_w) = s_w · q' + b_adj`.
  - Storing `q' ∈ [-16, +15]` as signed `int8_t` halves the dynamic range of the `int8 × int8 → int32` dot product compared to unsigned `q ∈ [0..31]`, while folding `16 · s_w` into the exact FP32 `b_adj = fma(16.0f, s_w, b_w)` multiplied by the unquantized FP32 group sum `sa.y = sum(x_g)`. This cuts activation-quantization RMS noise by **`2.76×`** versus unsigned `Q5` accumulation `[INFERRED]`.
  - Computing `b_adj = fma(16.0f, sw, bw)` in FP32 in the epilogue (storing raw BF16 `(sw, bw)` in `meta`) avoids `1`-ULP BF16 rounding error on `b_adj`.
- **Zero-bloat `PlanarQ5Weight` layout (`0.0%` overhead vs row-major `Q5G64`)**:
  - Per `64`-col × `64`-K super-block (`4,096` weights, split into `2` × `32`-col `sub_tile`s):
    - `plane_lo`: `[sub_tiles, k_groups, 2 (hk), 32 (lane)]` of `uint4` (`16 B`, `t = 0` in `.xy`, `t = 1` in `.zw`) = **`2,048 B`**.
    - `plane_hi`: `[sub_tiles, k_groups, 2 (hk), 32 (lane)]` of `uint` (`4 B`, `32` inverted bit-4 sign flags `neg = (q < 16)` packed `8` bits per byte across `t ∈ {0,1}`, `q ∈ {0..3}`) = **`512 B`**.
    - `meta`: `[sub_tiles, k_groups, 32 (col)]` of `uint` (`scale_bf16 | (bias_bf16 << 16)`) = **`256 B`**.
  - Total: `2,048 + 512 + 256 =` **`2,816 B / 4,096 weights = 0.6875 B/weight`** = exact `1.000×` byte parity with row-major `Q5G64` (`10 u32 × 64 + 64 × 4 B = 2,816 B`), with every section naturally `256 B`-aligned (`0` padding bytes) `[MEASURED]`.
  - Per `32×32×32` MXU half-group (`hk`), each simdgroup executes **only 2 coalesced loads** (`1 × uint4` = `512 B` + `1 × uint` = `128 B` = `640 B`, `16.7%` less weight traffic than `PlanarQ6`'s `768 B` across `4` loads) and zero TG SRAM / zero barriers.
- **Measured Apple M5 Max (`40c`, `apple10`, `metal4`) isolated microbenchmark (`cargo test --release -p metal --lib bench_q5_planar_matmul_tensor_w5a8_tflops -- --ignored --nocapture`, `8` warmup, `20 × 4` timed)** `[MEASURED]`:
  - `(M = 1024, N = 12288, K = 4096)`:
    - Row-major FP16 (`q5_matmul_tensor_f16`): `1.917 ms` (**`53.76 TFLOPS`**)
    - Row-major `q5_matmul_tensor_w5a8_bf16`: `1.960 ms` (**`52.58 TFLOPS`**; `53.08 TFLOPS` standalone)
    - **`q5_planar_matmul_tensor_w5a8` (F32 out)**: `1.187 ms` (**`86.86 TFLOPS`**, `1.65×` vs row-major `W5A8`)
    - **`q5_planar_matmul_tensor_w5a8_bf16` (BF16 out)**: `1.160 ms` (**`88.84 TFLOPS`**, `1.69×` vs row-major `W5A8`, `1.65×` vs FP16)
  - `(M = 1024, N = 4096, K = 12288)`:
    - Row-major FP16 (`q5_matmul_tensor_f16`): `2.089 ms` (**`49.34 TFLOPS`**)
    - Row-major `q5_matmul_tensor_w5a8_bf16`: `2.100 ms` (**`49.10 TFLOPS`**)
    - **`q5_planar_matmul_tensor_w5a8` (F32 out)**: `1.240 ms` (**`83.15 TFLOPS`**)
    - **`q5_planar_matmul_tensor_w5a8_bf16` (BF16 out)**: `1.238 ms` (**`83.28 TFLOPS`**, `1.70×` vs row-major `W5A8`)
- **Measured end-to-end prefill context (`7,815`-token cold prefill on Apple M5 Max, `40c`)** `[MEASURED]`:
  - `Q4G64` + `PlanarQ6`/`PlanarQ8` + fused INT8/BF16 bridges: `3,994 → 1,718 ms` (**`2.32×`**, `70.1 TFLOPS` end-to-end).
  - `Q5G64` with row-major `q5_matmul_tensor_w5a8` (before `PlanarQ5`): `2,768 → 2,522 ms` (`47.7 TFLOPS` end-to-end), directly bounded by row-major `W5A8`'s `52.6–53.1 TFLOPS` scattered-load ceiling; `PlanarQ5` lifts the `Q5G64` GEMM ceiling to `88.84 TFLOPS` (`1.69×`).

## When Needed (Trigger)
- `HardwareTier::TensorOps` (`apple10`, Metal 4), `activation_format.uses_w4a8_prefill()`, `M > 32`, `K % 64 == 0`, and `N > 64` (`W4A8_MAX_EXACT_OUT_FEATURES = 64`).
- Prefer `PlanarQ5Weight` (`q5_repack_planar_g64` + `q5_planar_matmul_tensor_w5a8{,_bf16,_m64,_bf16_m64}`) whenever UMA headroom admits load-time repacking (`N % 64 == 0 && K % 64 == 0 && N > 64`).
- Fall back to zero-repack row-major `q5_matmul_tensor_w5a8{,_bf16,_m64,_bf16_m64}` for arbitrary non-planar callers or tight UMA budgets.
- **When NOT to use**:
  - Narrow recurrent / decay gates (`N <= 64`, e.g., `N = 32 / 48`): keep exact FP16 activation paths so low-rank recurrence dynamics never suffer INT8 activation noise; share a single `x_f16` conversion across sibling narrow gates.
  - Sensitivity-promoted `Q6G64` / `Q8G64` layers inside dense hybrid mixed-precision checkpoints (`self_attn.{q,k,v,o}`, GDN `out_proj`, boundary `layers.{0,N-1}.mlp`): keep exact FP16 activations (`W6A16` / `W8A16` TensorOps). Quantizing their activations to symmetric group-64 `INT8` (`W6A8` / `W8A8`) injects correlated systematic calibration drift (`+0.009–0.015` KL, `-1.2 pp` AUROC) on both `4bit-dynamic` and `5bit-dynamic` decision workloads while adding extra planar UMA copies; restricting `W4A8`/`W5A8` to the `Q4G64`/`Q5G64` trunk eliminates the KL shift (`0.1986` vs `0.1988` `bf16` ref on 100-case `typed-decisions`, `0.1983` vs `0.1990` on `4bit-dynamic`) and runs faster (`23.5 s` vs `36.1 s`) `[MEASURED]`.
  - Small batches (`M <= 32`): use the unified small-M FP16 TensorOps family (`q5_matmul_tensor_sk{4,8}_{r8,m16,r32,m32}`).
  - Non-TensorOps hardware (`apple7`–`apple9`): Metal 4 `mpp::tensor_ops` is unavailable.

## Data Orchestration & Minimal MSL Pattern
```metal
// Carry-free SWAR centering (row-major q5_matmul_tensor_w5a8):
// [0..31] + 0x70 -> [112..143], ^ 0x80 -> [-16..+15] with zero cross-byte carry.
const char4 quad = as_type<char4>((p4 + 0x70707070u) ^ 0x80808080u);

// PlanarQ5 IMAD sign-extension unpack (3 ALU ops per 4 centered int8 weights, zero carry):
// hi_base stores neg = (q < 16) at bits [0..3] (t=0) and [4..7] (t=1) of each byte.
// Because 0xf0 and 0x0f nibbles are disjoint, (neg * 0xf0u) + lo_nib fuses to IMAD.
inline uint4 nn_planar_q5_expand_half(uint2 lo2, uint hi_base) {
    const uint w0 = (( hi_base        & 0x01010101u) * 0xf0u) + ( lo2.x        & 0x0f0f0f0fu);
    const uint w1 = (((hi_base >> 1u) & 0x01010101u) * 0xf0u) + ((lo2.x >> 4u) & 0x0f0f0f0fu);
    const uint w2 = (((hi_base >> 2u) & 0x01010101u) * 0xf0u) + ( lo2.y        & 0x0f0f0f0fu);
    const uint w3 = (((hi_base >> 3u) & 0x01010101u) * 0xf0u) + ((lo2.y >> 4u) & 0x0f0f0f0fu);
    return uint4(w0, w1, w2, w3);
}

// Epilogue: fold centering offset in exact FP32 with unquantized activation group sum sa.y.
const float sw = as_type<float>(sb << 16u);
const float bw_adj = fma(16.0f, sw, as_type<float>(sb & 0xffff0000u));
cf[i] += fma(sa.x * sw, float(ct_c[i]), bw_adj * sa.y);
```

## Gotchas & Refutations
- **64-bit funnel shift before `uint` cast on 4th Q5 code (`q5_matmul_tensor_w5a8` & `q5_repack_planar_g64`)**: Code 3 of an even/odd quad sits at bits `[30..34]` of the 64-bit shifted `ulong bits`. Shifting `uint(bits)` drops bit `34`; always shift `ulong` first: `uint(bits >> 6u) & 0x1f000000u`.
- **`nn_w4a8_quantize_group64` even/odd 8-byte activation swizzle**: `W4A8Int8Act` stores each 8-element block as `[q0, q2, q4, q6, q1, q3, q5, q7]` matching `ct_b`'s `cx` parity layout (`swizzled_k = (k & !7) + ((k & 1) << 2) + ((k & 7) >> 1)`). Independent CPU verification probes that read back `codes` must unswizzle when computing reference dot products.
- **Padding columns (`col >= out_features`) in `q5_repack_planar_g64`**: Must initialize padded nibbles to `0x10101010u` (`q = 16` → `lo = 0, neg = 0` → centered `q' = 0`) alongside `meta = 0`, rather than `0x00000000u` (`q = 0` → `q' = -16`).
- **Row-major `q5_matmul_tensor_w5a8` stalls at `~53 TFLOPS` despite `int8` Neural Accelerators**: Per-lane scattered 2-word `uint` loads across `4` columns × `2` `t` × `2` `hk` (`16` scattered loads + `8` 64-bit funnel shifts per `g = 64`) saturate LSU address/unpack throughput and barely match FP16 (`52.6` vs `53.8 TFLOPS`) in isolation. Coalescing into `PlanarQ5Weight` (`2` coalesced loads/half-group) jumps straight to **`88.84 TFLOPS` (`1.69×`)**. *Re-evaluation trigger*: hardware gather-decompress or native 5-bit tensor load instructions on future Apple GPU generations. `[MEASURED]`

## Verification & Provenance
- `make build metallib` (`0` shader warnings) + `cargo test --release -p metal -- q5_planar q5_matmul_tensor_w5a8 attribution metallib`:
  - `32×32×64` one-hot identity lane bijection (both K halves): `0` lane transposition errors, `max_rel = 5.07e-7 <= 1e-5` `[MEASURED]`.
  - Canonical + unaligned tail shapes (`m64`/`m128`, F32/BF16): `PlanarQ5` matches row-major `W5A8` bit-for-bit on BF16 and `<= 1e-5` on F32 `[MEASURED]`.
- `make verify` (`q5_affine` suite covering both row-major `W5A8` and `PlanarQ5`) + `make verify negative-control` + targeted `--suite q5_affine --negative-control` rejection `[MEASURED]`.
- Verified on Apple M5 Max (`40c`, `apple10`, `metal4`).
