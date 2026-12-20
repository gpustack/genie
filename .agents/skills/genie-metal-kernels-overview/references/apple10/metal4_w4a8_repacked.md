# Metal 4 Load-Time MXU-Repacked W4A8 (`Q4G64`/`Q4G32`) & Fused RHT Bridges

> Target family: `apple10` (M5 / M5 Max, 40c) · Metal: `metal4` (macOS 26.2+ SDK)
> Status: `✅ Verified`

## Purpose
Eliminate the `75.3 TFLOPS` scalar nibble-unpack / metadata-gather ceiling of row-major `Q4` W4A8 on Apple10 by repacking 4-bit weights and `(scale, bias | zero_point)` metadata at load time into `512 B` coalesced MXU tiles (`101.8–104.5 TFLOPS` warm GEMM, `99.4–102.3 TFLOPS` end-to-end), paired with intra-threadgroup split-K verify tiles (`M = 4..64`), `<104`-VGPR RHT `fwht32` epilogues, and cross-layer deferred `BF16` residual-norm fusion.

## Hardware Fact & Roofline
- **Why unconverted row-major `Q4G64` caps at `75.3 TFLOPS` while MXU-repacked `Q4G64` reaches `104.5 TFLOPS`**:
  - Row-major `Q4G64` forces scattered per-lane weight reads and `~170` scalar ops/lane/group.
  - Repacking weights once on GPU at load time (`q4_repack_w4a8_mxu_{g64,g32,zp_g64,zp_g32}` in `crates/metal/kernels/nn_quant_tensor.metal`) arranges each `(n_block = 32 cols, k_half = 32)` tile into `32 × uint4 = 512 B` (`4` contiguous 128-byte cache lines, `1 uint4/lane`) plus `128 B` of packed metadata:
    - **Affine `(scale_bf16, bias_bf16)` (`ZP = false`)**: `32 × uint32` words holding `(scale_bf16, bias_bf16)` per column; inner loop folds scale + bias in `32` single-instruction FP32 FMAs per 64-group (`cf += fma(sa.x * sw, float(ct_c), bw * sa.y)`).
    - **Zero-point (`ZP = true`, e.g. two-sided Block-32 RHT weights)**: precomputes `uchar4(128 - zp)` in metadata words `16..23` so 4-bit nibbles center directly into signed `int8_t` via `(((wv >> sh) & 0x0f0f0f0fu) + splat4(128 - zp)) ^ 0x80808080u`, eliminating `sum_x` loads completely (`32` FMAs/group instead of `64`).
- **M5 Max `104`-VGPR `24`-Warp Occupancy Cliff (`[MEASURED]`, Apple M5 Max 40c)**:
  - Apple10 sustains `24` simdgroups/core (`768` threads/core = `6` TGs of `128` threads or `3` TGs of `256` threads) only when per-thread VGPR usage stays `<= 104` and threadgroup SRAM stays `<= 10.66 KiB` (`32 KiB / 3` at `256` threads) or `<= 5.33 KiB` (`32 KiB / 6` at `128` threads).
  - In `mxu_q4g64_sg_32x32_dma` (`128` threads/TG, `0 B` SRAM, hardware `32×32×32` `left_tensor` DMA):
    - `ZP = false` (`no fwht32` epilogue) stays `< 104` VGPRs with `float2 sa00..sa11` (`102.3 TFLOPS` end-to-end across `1,024` dispatches). `[MEASURED]`
    - `ZP = true` with in-register `DO_FWHT` epilogue crosses `104` VGPRs (`24 -> 20` warps/core, `+161 ms` regression on `64L H=5120 I=17408` `3,545`-token prefill: `1,747 -> 1,908 ms`) if using `float2 sa + zp2`; keeping `ZP = true` on scalar `s_ptr[..].x` + SWAR byte-splat centering (`as_type<uint>(uchar4(zb))` at `128` threads/TG) preserves `24` warps/core (`99.4 TFLOPS` end-to-end). `[MEASURED]`
    - Conversely, in `256`-thread (`8` warps/TG, `8.0 KiB` SRAM) `q4_matmul_w4a8_mxu_zp_m16_sk8`, crossing `104` VGPRs drops occupancy from `3` TGs (`24` warps) to `2` TGs (`16` warps, `-33%` MLP); keeping `uint(zb.x) * 0x01010101u` inside `mxu_q4g64_sg_16x32_splitk` avoids hoisting 4 extra live splat VGPRs across `matmul2d::run`. `[MEASURED]`
- **Cross-Layer Deferred `BF16` Residual-Norm Fusion (`rows >= 16`) `[MEASURED]`**:
  - Writing `down_proj`, `o_proj`, and `out_proj` as `BF16` (`2 B/elem` write-only) and fusing `x += float(proj_bf16)` + `RMSNorm` + `fwht32_in -> i8` into the next sublayer's norm (`bf16_add_rmsnorm_{,fwht32_in_}to_i8_g64`) eliminates `7.9 GiB` of FP32 Read-Modify-Write traffic per `3,545`-token prefill and `122` norm launches per `16`-token speculative verify step.
- **Measured M5 Max Tile Sweep (`microbench_mxu_w4a8_tile_sweep`, Apple M5 Max 40c, warm L2/SLC) `[MEASURED]`**:
  - `N = 34816, K = 5120` (`Q4G64`, fused `gate_up`):
    - `M = 4`: row-major W4A8 `4.80 TF (0.297 ms)` | FP16 `4.74 TF (0.301 ms)` | **MXU `M16Sk8` `6.30 TF (0.227 ms, 1.31×)`**
    - `M = 16`: row-major W4A8 `18.93 TF (0.301 ms)` | FP16 `19.08 TF (0.299 ms)` | **MXU `M16Sk8` `25.02 TF (0.228 ms, 1.32×)`**
    - `M = 32`: row-major W4A8 `28.90 TF (0.395 ms)` | FP16 `31.31 TF (0.364 ms)` | **MXU `M32Sk2` `45.81 TF (0.249 ms, 1.58×)`**
    - `M = 64`: row-major W4A8 `49.37 TF (0.462 ms)` | FP16 `35.32 TF (0.646 ms)` | **MXU `M32Sk2` `65.53 TF (0.348 ms, 1.33× vs W4A8, 1.86× vs FP16)`**
    - `M = 512`: row-major W4A8 `73.61 TF (2.480 ms)` | **MXU `M128` `97.52–100.95 TF (1.808 ms, 1.37×)`**
    - `M = 1024`: row-major W4A8 `75.32 TF (4.847 ms)` | **MXU `M128` `99.07–102.87 TF (3.549 ms, 1.37×)`**
    - `M = 2048`: row-major W4A8 `76.48 TF (9.547 ms)` | **MXU `M128` `100.37–104.50 TF (6.987 ms, 1.37×)`**
  - `N = 5120, K = 17408` (`Q4G64`, deep-K `down_proj`):
    - `M = 16`: row-major W4A8 `11.60 TF (0.246 ms)` | **MXU `M16Sk8` `25.50 TF (0.112 ms, 2.20×)`**
    - `M = 32`: row-major W4A8 `16.39 TF (0.348 ms)` | **MXU `M32Sk2` `42.31 TF (0.135 ms, 2.58×)`**
    - `M = 2048`: row-major W4A8 `68.12 TF (5.359 ms)` | **MXU `M128` `91.52–94.29 TF (3.872 ms, 1.38×)`**
- **Exact-FP16 `W4A16_MXU` MLP Sweep (`5120 -> 17408 -> 5120` `Q4G64`, `apple10 / metal4`, `w4a16_mxu` vs row-major `f16_fused`) `[MEASURED]`**:
  - `q4_matmul_w4a16_mxu_{m16,m16_sk8,m32}` (`16×32` split-K / `32×32`) and 1-pass `q4_matmul_w4a16_mxu_gate_up_swiglu_f16_m16_sk4` (`M <= 16`) consume the exact same load-time `512 B` repacked `MxuQ4Weight` tiles (`encode_f32_to_f16_g64_sum`) without INT8 activation quantization:
    - `M = 8`: **`367.3` vs `738.4 us` (`-50.3%`)**
    - `M = 16`: **`380.1` vs `609.2 us` (`-37.6%`)**
    - `M = 32`: **`492.5` vs `654.6 us` (`-24.8%`)**
    - `M = 64`: **`787.2` vs `903.0 us` (`-12.8%`)**
    - `M = 512`: **`5,218.9` vs `5,409.7 us` (`-3.5%`)**
    - `M = 1024`: `10,461.3` vs `10,389.1 us` (`+0.7%`, parity)
  - Under `--activation-format bf16`, routing small-batch verify (`rows <= 32`) to `W4A16_MXU` preserves exact FP16 semantics without regressing `rows >= 33` row-major `q4_f16_fused` prefill; when UMA headroom pressure triggers `MxuOnlyQ4` (releasing duplicate row-major affine buffers and saving **`~13.8 GiB`** on `64L H = 5120 I = 17408` `27B`-class models), `W4A16_MXU` serves all `rows >= 2` with parity (`max_abs < 1.5e-2`) while `--activation-format auto|int8` stays on `W4A8_MXU`. `[MEASURED]`
- **Narrow Cross-TG Split-K (`q4_matmul_w4a16_mxu_m16_sk8_part`), 16-Col Half-Warp `q4_gemv_mxu_hw_g64`, & Fused 4-Stream `hc_up_gated_mix_w4a16_mxu_m16` (`40L H = 2048, E = 256 top-8 + 1 shared I = 512, 4-stream HC lowrank = 256`, `apple10 / metal4`) `[MEASURED]`**:
  - **16-col half-warp `q4_gemv_mxu_hw_g64{,_bf16,_add}` (`rows == 1`, `ceil_div(out_features, 32) <= 400`, `512 B` SRAM)**: Splits each `32`-col MXU block into `2` single-half-warp TGs (`2` `uint4` loads/lane/step, separate kernel entry point so 32-col VGPRs/SRAM do not bloat 16-col occupancy), cutting `82`-dispatch GEMV latency from `2.439 -> 2.319 ms` (`-0.120 ms/tok`; `lm_head` `[248320, 2048]` hits `584 GB/s` in `0.489 ms`).
  - **Cross-TG 8-way Split-K `q4_matmul_w4a16_mxu_m16_sk8_part` (`rows <= 16`, `ceil_div(out_features, 32) <= 16`, `in_features >= 2048`)**: Replaces starved `(9, 1) = 9`-TG dispatches on `[288, 8192]` projections with `(9, 8) = 72` TGs (`32` K-slices) + single-warp `(lowrank / 64, rows)` `hc_split_silu_inject_to_f16_g64`, cutting `81`-dispatch multi-lane latency `1.740 -> 1.072 ms` (`-0.668 ms/step`, `1.91×` on the GEMM).
  - **Fused `hc_up_gated_mix_w4a16_mxu_m16` (`2 <= rows <= 64`, `num_streams = 4`, `hidden_size % 64 == 0`, `256` threads = `8` warps `sg = stream * 2 + sub_b`, `16 KiB` swizzled SRAM, `1` barrier)**: Eliminates `81` `up_raw` DRAM round-trips and `81` `hc_gated_mix_to_f16_g64` launches per step (`1.339 -> 0.729 ms`, **`-0.610 ms/step`** at `M = 5..8`; `1.516 -> 0.885 ms`, **`-0.631 ms`** at `M = 20`).
  - **Page-aligned `newBufferWithBytesNoCopy` + post-repack drop of unaligned `F_NOCACHE` copy buffers (`data_base % 16 != 0`)**: Repacking `MxuOnlyQ4` trunk + HC weights at load time and dropping raw `Affine` copies cuts Peak RSS **`25.65 -> 18.50 GiB` (`-7.15 GiB`)** while lifting end-to-end throughput `67.06 -> 144.25 tok/s` (`2.15×` `1×`), `172.91 -> 305.46–309.98 tok/s` (`1.79×` `8×`), and `1,909.4 -> 4,677.1 tok/s` (`bf16`) / `5,040.2 tok/s` (`int8+auto`) at `PF2048`.

## When Needed (Trigger)
- Apple10 (`MTLGPUFamily::Apple10` + `Metal4`, `device.supports_w4a8_mxu()`), `Q4G64` or `Q4G32` weights (both affine `scale+bias` under `--activation-format int8|auto` and zero-point + two-sided Block-32 RHT weights under `bf16|int8|auto`):
  - **`M = 1` (RHT / zero-point weights without affine fallback)**: `q4_gemv_mxu_{g64,g32}` (`256` threads, `SK = 8` intra-TG reduction) and `q4_gemv_mxu_g32` `r4` (`rows = 2..4` register-reused GEMV).
  - **`M = 2..16` (speculative verify & `2×` concurrent verify)**: `M16Sk8` (`256` threads, `SK = 8`, `8.0 KiB` SRAM, 1-barrier fast path for `rows <= 8`) when `in_features >= 8192` or `out_features * in_features >= 5120 * 12288`; `M16Sk4` (`128` threads, `SK = 4`, 1-barrier 4-warp coalesced reduction) on smaller matrices.
  - **`M = 17..64` (`4×`/`8×` concurrent multi-lane verify)**: `M32Sk2` (`128` threads, `BM=32, BN=32, SK=2`, `4 KiB` SRAM) for `Q4G64`; `M32` (`SK=2`) or `M64` for `Q4G32`.
  - **`M >= 65` (prefill)**: `M128` (`128` threads, `BM=128, BN=32`, `0 B` SRAM, `4×` intra-TG L1 weight broadcast, `WALK=8` Morton/swizzled L2 tile walk) + automatic second-launch `M16Sk8`/`M16Sk4` split only when `rows > 128` has a tiny spillover `rows % 128 in 1..=16`.
- **When NOT to use**:
  - Do **NOT** dispatch on `apple7`/`apple8`/`apple9` (no `mpp::tensor_ops` INT8 Neural Accelerators; gated by `nn_quant_tensor.family` `apple10 metal4` and `supports_w4a8_mxu()`).
  - Do **NOT** use W4A8 when `--activation-format fp32` is requested or on non-RHT `bf16` mode (`--activation-format bf16` uses exact-FP16 `W4A16_MXU` for `rows <= 32` — or all `rows >= 2` under `MxuOnlyQ4` — and row-major `q4_f16_fused` when duplicate `Affine` buffers remain resident at `rows >= 33`).
  - Keep narrow `out_features <= 64` scalar gates (`N = 48`) out of wide `BN = 32` W4A8 tiles unless concatenated into a wide fused projection (`qkv_z_ba_mxu`).

## Data Orchestration & Minimal MSL Pattern
```metal
// 1. Hardware 32x32x32 `left_tensor` DMA + conflict-free 512B MXU weight tile (`0 B` SRAM):
constexpr auto desc_set = matmul2d_descriptor(32, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply);
constexpr auto desc_acc = matmul2d_descriptor(32, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_set, execution_simdgroup> op_set;
matmul2d<desc_acc, execution_simdgroup> op_acc;

device int8_t* a_ptr = reinterpret_cast<device int8_t*>(
    const_cast<device char*>(codes + ulong(row_base) * ulong(in_features)));
auto dummy_a = tensor(a_ptr, extents<int, 32, 32>{}, array<int, 2>{1, int(in_features)});
using lt_t = decltype(dummy_a);
using rb_t = decltype(op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_c = op_set.template get_destination_cooperative_tensor<lt_t, rb_t, int32_t>();

// 2. Per 64-group (`hk = 0..1` of K=32): 1 coalesced `uint4` load/lane -> centered `int8_t`:
const uint4 wv = w_ptr[hk * 32u]; // 32 lanes * 16B = 512B contiguous!
// ZP=true (`128`-thread M128): SWAR byte-splat avoids quarter-rate integer MUL and sum_x loads:
const char4 b0 = as_type<char4>((((wv.x >> sh) & 0x0f0f0f0fu) + as_type<uint>(uchar4(zb.x))) ^ 0x80808080u);
// Hardware DMA streams `A[32, 32]` directly into matrix registers:
auto left_t = tensor(a_ptr + hk * 32u, extents<int, 32, 32>{}, array<int, 2>{1, int(in_features)});
if (hk == 0u) op_set.run(left_t, ct_b, ct_c);
else          op_acc.run(left_t, ct_b, ct_c);

// 3. Zero-SRAM 3-shuffle register `fwht32` epilogue across cooperative fragment pairs:
// Each lane holds 4 contiguous cols (`cx * 4 .. cx * 4 + 3`) in `lo` and `16 + cx * 4` in `hi`:
// Stage 0..1: in-register butterfly on `float4`; Stage 2..3: `simd_shuffle_xor(..., 1u)` & `8u`;
// Stage 4 (stride 16): in-register `lo +/- hi`! Zero threadgroup memory, zero barriers.
```

## Gotchas & Refutations
- **AGX compiler constant-folding bug on `device const uchar4*` zero-point byte loads**: Indexing scalar bytes out of a non-volatile `device const uchar*` inside an unrolled template loop caused Metal's optimizer to hoist/mis-schedule byte extractions on Apple10; reading the packed 32-bit word via `device const volatile uint* zp_v = m_ptr + 16u + cy; uchar4 zb = as_type<uchar4>(*zp_v);` emits a single clean 32-bit load per 64-group. `[MEASURED]`
- **Refutation 1 (`char4` vector add for zero-point centering)**: Replacing 32-bit SWAR `(nib + splat(128 - zp)) ^ 0x80808080u` with `as_type<char4>(nib) + neg_zp` scalarized into 16 byte adds per `uint4` on AGX and regressed `3,545`-token GEMM time by **`+152 ms`** (`1,747 -> 1,909 ms`). `[MEASURED]`
- **Refutation 2 (`M32N128` / `M64N128` vs `M128` on `472`–`931` prefill rows)**: Switching unaligned prefill blocks (`472` or `931` rows) from `M128` (`4×` intra-TG L1 weight reuse) to `M32N128` (`1×` reuse) or `M64N128` (`2×` reuse) regressed end-to-end prefill by **`+33 ms` to `+38 ms`** because DRAM weight read amplification outweighed row-tail padding savings. `[MEASURED]`
- **Refutation 3 (`BM = 96` 3-warp and `BM = 160` 5-warp tiles)**: `BM = 96` regressed `+31.9 ms` (`3×` L1 reuse); `BM = 160` (`5` warps = `160` threads -> `4` TGs/core = `20/24` warps = `83.3%` occupancy) regressed `+9.9 ms` (`2,039.1 -> 2,049.0 ms`) because losing `4` warps/core across all chunks cost more than saving `32` padded rows on the tail chunk. `[MEASURED]`
- **Refutation 4 (Two-launch `M128 + M32/M64` tail split for `tail_rows > 16`)**: Splitting `rows % 128 > 16` into `M128` + `M32Sk2`/`M64` streamed `13.8 GiB` of weights from DRAM a second time (`~29 ms` penalty), regressing `932`-token prefill by `+12.6 ms`. Restrict two-launch tail splitting strictly to `rows > 128 && (rows % 128) in 1..=16`. `[MEASURED]`
- **Refutation 5 (16-col `q4_gemv_mxu_hw_g64` above `400` 32-col blocks or merged inside 32-col `q4_gemv_mxu_g64`)**: Extending 16-col half-warp above `400` blocks (`452` blocks = `904` TGs, 6 waves on `40c` `apple10`) adds `+0.03 ms` multi-wave scheduling overhead, and co-locating both 16-col and 32-col branches in one `kernel void` inflates the 16-col path's SRAM (`1024 B` vs `512 B`) and VGPR footprint (`+0.03 ms`). Keep `q4_gemv_mxu_hw_g64` as a separate entry point gated at `ceil_div(out_features, 32) <= 400` (re-evaluate cutoff on `>= 80`-core Ultra SKUs). `[MEASURED]`
- **Refutation 6 (8-simdgroup `M16Sk8` `q4_matmul_w4a16_mxu_m16_sk8` on narrow `in_features <= 4096` residual/shared projections during greedy speculative verify)**: `q4_matmul_w4a16_mxu_m16_sk8` stages 8 simdgroup partial sums in `half` (`threadgroup float4 shared_half[8][64]`). Across `40–81` layers on `in_features in {512, 2048, 4096}`, 8-way `FP16` cross-SG rounding shifts near-tie greedy logits relative to `4`-way `m16` / `FP32` `q4_gemv_mxu`, dropping speculative acceptance `2.54 -> 1.92–2.02 tok/cycle` (`189.5 -> 146.2–151.8 tok/s`) while saving only `0.11 ms/round`. Keep `M16Sk8` gated on `in_features >= 8192` (re-evaluate only if `M16Sk8` switches cross-SG staging to `FP32` SRAM). `[MEASURED]`
- **Fused gated SwiGLU + `MxuEpilogue::AddF32` (`swiglu_concat_bf16_gated_to_f16_g64`)**: Scaling `silu(gate) * up` by `sigmoid(row_gate_logits[row])` directly inside the `g64`-swizzled `FP16` activation pack lets the downstream `down_proj` W4A16 MXU kernel accumulate onto the FP32 branch residual via `MxuEpilogue::AddF32`, eliminating `40` post-down gating/add launches per verify step. `[MEASURED]`
- **`52L H=6656 I=19968` `MxuOnlyQ4` Streaming Repack + Sandwich Post-Norm (`eps = 1e-8`) FP32 Boundary (`apple10 / metal4`)**: Streaming `MxuQ4Weight` repacks layer-by-layer and dropping row-major `Q4` buffers immediately when `estimated_text_bytes + estimated_ffn_q4_bytes > working_set / 2` eliminates **`0.00%`** UMA bloat (`11.665 GB` FFN footprint) while achieving cold-DRAM timings of **`20.94 ms`** (`M = 1` `q4_gemv_mxu`), **`20.76 ms`** (`M = 16` 1-pass `q4_matmul_w4a8_mxu_gate_up_swiglu_i8_m16_sk4` + `down_sk8`), and **`25.30 ms`** (`M = 32` `m32_sk2`). Pairing `MxuEpilogue::F32` (never fusing residual add into `o_proj`/`down_proj` before `eps = 1e-8` sandwich post-norms!) with fused `rmsnorm_post_add_prenorm_to_{f16_f32,i8_g64,f16_g64}` eliminates **`412`** standalone `f32_to_f16` launches per step (`make verify` + `cargo test -p metal --lib quant_tensor`). `[MEASURED]`
- **Single-Lane vs Batched `block_size = 16` Drafter MXU Parity (`Q4_SKINNY_MAX_ROWS = 16` vs `Q4_ROW_MAX_TOKENS = 8` Trap)**: On `block_size = 16` `Q4G64` drafters, single-lane drafting (`rows = 16`) exceeds `Q4_ROW_MAX_TOKENS (8)` and previously fell into `245 GB/s` `_r2` HMMA (`5.51 ms`) instead of `MxuQ4Weight` (`~2.70 ms`). Routing single-lane `rows = 16` drafter projections onto `MxuQ4Weight` (`W4A8`/`W4A16` MXU) and dropping duplicate row-major Q4 buffers (`drop_row_major_q4_for_mxu`) cuts drafter projection latency in half while freeing **`~1.35 GB`** of duplicate UMA. `[MEASURED]`

## Verification & Provenance
- `cargo test -p metal --lib quant_tensor` (`8/8 PASS` + `microbench_mxu_w4a8_tile_sweep`), `make verify` (`genie-verify kernels` including `mxu_w4a8` FP32 reference parity + `--negative-control`), Apple M5 Max (`40c`, `64 GiB`, `macOS 26.6.2`):
  - Two-sided RHT `Q4G64` (`64L H=5120 I=17408`) + bundled `Q4G64`/`Q4G32` `16`-node tree speculator: Prefill 512 `1,054.8 -> 1,589.3 tok/s` (`559 ms`), Prefill 2048 `994.9 -> 1,683.7 tok/s` (`2,105 ms`), `1×` speculative decode `83.45 -> 96.96 tok/s` (`2.99×`), `100.0%` greedy parity. `[MEASURED]`
  - Affine `Q4G64` pure-GPU `int8` KV + `int8` activation (`64L H=5120 I=17408`, no ANE): Prefill 512 `1,075 -> 1,571.8 tok/s` (`593 ms`), Prefill 2048 `1,024 -> 1,461.9 tok/s` (`2,454 ms`), `2×/4×/8×` concurrent speculative decode `118/179/252 -> 141.57/213.68/285.24 tok/s`, `100.0%` greedy parity. `[MEASURED]`
