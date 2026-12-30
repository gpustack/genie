# Apple10 Metal 4 `matmul2d` for GGML Dense (16 Formats) and Grouped MoE (12 Formats)

> Target family: `apple10` (`apple10`, `apple11`) · Metal: `metal4` (`genie-tensor.metallib`)
> Status: `✅ Verified`

## Purpose
Accelerate zero-copy GGUF dense linear projections across all **16 formats** (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`) and grouped MoE projections across all **12 formats** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `Q1_0` `Block128`, and interleaved `17 B` `MXFP4`, including `K = 640` `down` via a 4-regime `Block32`/`Block64`/`Block128`/`SuperBlock256` stepper and 2-matrix `ClampedSquaredRelu`/`Silu` `up` kernels) on Apple10+ Metal 4 matrix units via single-pass `4 KiB` `w_tile` TG SRAM staging and hardware `dextents` activation DMA (`0x7E00` NaN-tail immune), eliminating the `<= 160 MiB` two-pass FP16 DRAM dequantization round-trip.

## Hardware Fact & Roofline
- **Occupancy & Static TG SRAM (`nn_ggml_linear_tensor.metal`, `nn_ggml_moe_tensor.metal`)** `[MEASURED]`:
  - All **48** dense PSOs (`16` formats × `m{16,32,64}`) and all **36** grouped MoE PSOs (`12` formats × `{gate_up, up, down}_*_f16_tensor_m64`) compile at exact **`static_threadgroup_memory_length = 4,096 B` (`4 KiB`)** with `execution_simdgroups<4>` (`128` threads/TG; **`maxTotalThreadsPerThreadgroup = 1024`** verified under `MTL_DEBUG_LAYER=1` across all 24 new low-bit dense PSOs and all 36 MoE tensor PSOs, including `Q1_0` and `MXFP4` `up_tensor_m64`).
  - All 2-bit packed IQ codebooks (`IQ1_S` `4 KiB`, `IQ2_S` `2 KiB`, `IQ2_XS` `1 KiB`, `IQ2_XXS` `0.5 KiB`, `IQ3_S` `1 KiB` `ushort[512]`, `IQ3_XXS`) live in Metal **`static constant` address space** (`nn_ggml_dequant_tables.h`, **`0 B` TG SRAM**).
  - Super-block (`256`-element) header hoisting across the 8 contiguous `BK = 32` sub-blocks eliminates 7/8 redundant device-memory reloads across `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ3_S`, `Q2_K`, `Q3_K`, and `IQ1`..`IQ3` formats; small-block `Q8_0`/`IQ4_NL` (`Block32`), `Q2_0` (`Block64`, `2 × BK=32` sub-steps/block), and `Q1_0` (`Block128`, `4 × BK=32` sub-steps/block, `18 B`, `% 4 == 2` 2-byte `ushort` loads) traverse directly via the 4-regime `Block32`/`Block64`/`Block128`/`SuperBlock256` stepper so `K = 640` `down` executes without truncation.
  - **`Q2_0` (`ggml_type = 42`, `18 B / 64`, linear LSB-first `(q - 1) * d`) vs `IQ*` trade-off** `[MEASURED]`: `Q2_0` reaches the highest Metal 4 compute throughput across the baseline dense formats (**`50.35 TFLOPS`** at `M = 512`, `0 B` LUT, branchless bit shifts and zero codebook indirection), whereas `IQ*` formats achieve lower bits-per-weight (`1.56–3.44 bpw`) at slightly lower peak TFLOPS (`44.51–48.09 TFLOPS`) due to constant-space codebook lookups.
  - Grouped MoE `gate_up` uses **`BM = 32`** (`acc_gate` + `acc_up` = `32` floats/thread, fusing `PreClampedSwiGlu` `act_kind == 3` and NaN-preserving clamp on `act_kind == 0` in registers with zero TG shuffle), while **2-matrix `up` (`ClampedSquaredRelu` soft-`tanh` `act_kind == 6` / `Silu` `act_kind == 5`) and `down` both fit single-pass `BM = 64`** (`acc` = `32` floats/thread, single pass over `valid_rows <= 64`, including `mxfp4`'s cold extreme-`UE8M0` path) at `max_tg = 1024` and `4,096 B` SRAM without falling back to `BM = 32u`, reusing `ws.expert_y` as contiguous `x_grouped_half` (`moe_gather_x_half_f32`) before `down` overwrites it — **zero extra UMA allocation**. Dynamic `dextents<int32_t, 2>(32, int(blk_rows))` prevents pre-filled `0x7E00` NaN tails beyond `valid_rows` from leaking into valid outputs.
- **Apple M5 Max (`40c`, `64 GiB` UMA, `apple10/metal4`, `--release`, `N = 32768, K = 5120`) Peak Throughput Across All 8 Dense Formats vs Metal 3.1** `[MEASURED]`:

| Format | Peak Metal 4 `matmul2d` (`TFLOPS`) | Peak `M` | Speedup vs Metal 3.1 (`Peak M` / `M = 320` or highlight) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`Q2_0`** | **`50.35 TFLOPS`** (`49.93` @ `M=1024`) | `512` | **`3.59×`** (`4.00×` @ `M=16`) | `18 B / 64`, `0 B` LUT, branchless `(q - 1) * d` |
| **`Q4_K`** | **`50.15 TFLOPS`** | `1024` | **`3.40×`** (`3.52×` @ `M=320`) | `144 B / 256`, hoisted `scales[12]` |
| **`IQ4_XS`** | **`48.09 TFLOPS`** | `1024` | **`3.25×`** (`3.40×` @ `M=512`) | `136 B / 256`, split-half nibbles + `ls - 32` |
| **`Q8_0`** | **`47.62 TFLOPS`** | `1024` | **`3.24×`** (`3.45×` @ `M=320`) | `34 B / 32`, `Block32` |
| **`IQ4_NL`** | **`46.88 TFLOPS`** | `512` | **`3.36×`** (`3.44×` @ `M=320`) | `18 B / 32`, `Block32` + 16-entry LUT |
| **`Q5_K`** | **`46.83 TFLOPS`** | `1024` | **`3.18×`** (`3.33×` @ `M=320`) | `176 B / 256`, hoisted `qh[16]` + `qs` reuse |
| **`IQ3_S`** | **`44.51 TFLOPS`** | `512` | **`3.19×`** (`3.27×` @ `M=320`) | `110 B / 256`, `ushort[512]` `constant` LUT |
| **`Q6_K`** | **`40.94 TFLOPS`** | `1024` | **`2.77×`** (`2.91×` @ `M=320`) | `210 B / 256`, `d@208`, signed `int8` `scales[16]` |

- **Apple M5 Max (`40c`, `64 GiB` UMA, `apple10/metal4`, `--release`, `6` warmup + `21` timed runs, median) Dense `Q8_0` & `Q5_K` Sweep (`K = 5120`)** `[MEASURED]`:

| Format | `M` | `N` | Metal 3.1 (`us` / `TFLOPS`) | Metal 4 `matmul2d` (`us` / `TFLOPS`) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` | 8 (`_r8` vs `m16`) | 2304 / 5120 / 32768 | 303.2 / 222.0 / 607.8 | 595.9 / 258.5 / 716.0 | **0.51× / 0.86× / 0.85×** *(refuted)* |
| `Q8_0` | 16 (`_m64` vs `m16`) | 2304 / 5120 / 32768 | 440.7 / 457.6 / 1,778.4 | 259.5 / 255.2 / 686.2 | **1.70× / 1.79× / 2.59×** |
| `Q8_0` | 32 (`_m64` vs `m32`) | 2304 / 5120 / 32768 | 407.8 / 460.8 / 1,789.9 | 254.5 / 272.6 / 778.0 | **1.60× / 1.69× / 2.30×** |
| `Q8_0` | 64 (`_m64` vs `m64`) | 2304 / 5120 / 32768 | 438.0 / 486.2 / 1,805.0 | 281.3 / 308.4 / 913.0 | **1.56× / 1.58× / 1.98×** |
| `Q8_0` | 128 (`_m64` vs `m64`) | 2304 / 5120 / 32768 | 471.0 / 753.8 / 3,282.5 | 291.5 / 350.9 / 1,228.2 | **1.62× / 2.15× / 2.67×** |
| `Q8_0` | 320 (`TiledF16` vs `m64`) | 2304 / 5120 / 32768 | 769.1 / 1,526.7 / 8,345.5 | 347.2 / 554.3 / 2,426.0 | **2.22× / 2.75× / 3.44×** (`44.26 TFLOPS`) |
| `Q8_0` | 512 (`TiledF16` vs `m64`) | 2304 / 5120 / 32768 | 1,115.6 / 2,065.6 / 12,455.7 | 446.2 / 795.8 / 3,683.8 | **2.50× / 2.60× / 3.38×** (`46.64 TFLOPS`) |
| `Q8_0` | 1024 (`TiledF16` vs `m64`) | 2304 / 5120 / 32768 | 1,871.0 / 3,793.1 / 23,288.3 | 723.3 / 1,308.1 / 7,138.9 | **2.59× / 2.90× / 3.26×** (**`48.13 TFLOPS`**) |
| `Q5_K` | 8 (`_r8` vs `m16`) | 2304 / 5120 / 32768 | 196.6 / 233.0 / 608.7 | 257.5 / 256.8 / 573.8 | **0.76× / 0.91× / 1.06×** *(refuted)* |
| `Q5_K` | 16 (`_m64` vs `m16`) | 2304 / 5120 / 32768 | 426.9 / 491.5 / 1,811.1 | 258.6 / 267.8 / 602.6 | **1.65× / 1.84× / 3.01×** |
| `Q5_K` | 32 (`_m64` vs `m32`) | 2304 / 5120 / 32768 | 433.8 / 516.8 / 1,848.1 | 268.8 / 273.3 / 637.5 | **1.61× / 1.89× / 2.90×** |
| `Q5_K` | 64 (`_m64` vs `m64`) | 2304 / 5120 / 32768 | 463.7 / 503.2 / 1,854.8 | 285.8 / 329.6 / 781.7 | **1.62× / 1.53× / 2.37×** |
| `Q5_K` | 128 (`_m64` vs `m64`) | 2304 / 5120 / 32768 | 491.3 / 783.0 / 3,362.5 | 301.4 / 355.7 / 1,181.7 | **1.63× / 2.20× / 2.85×** |
| `Q5_K` | 320 (`TiledF16` vs `m64`) | 2304 / 5120 / 32768 | 773.8 / 1,501.3 / 8,326.1 | 352.3 / 626.2 / 2,489.0 | **2.20× / 2.40× / 3.35×** (`43.14 TFLOPS`) |
| `Q5_K` | 512 (`TiledF16` vs `m64`) | 2304 / 5120 / 32768 | 1,072.8 / 2,054.7 / 12,646.0 | 512.7 / 840.2 / 3,829.9 | **2.09× / 2.45× / 3.30×** (`44.86 TFLOPS`) |
| `Q5_K` | 1024 (`TiledF16` vs `m64`) | 2304 / 5120 / 32768 | 1,848.2 / 3,760.8 / 23,259.6 | 790.7 / 1,381.2 / 7,342.3 | **2.34× / 2.72× / 3.17×** (**`46.80 TFLOPS`**) |

- **Apple M5 Max (`40c`, `64 GiB` UMA, `--release`, `6` warmup + `21` timed runs, median) Grouped Sub-2-Bit MoE (`H = 5120, I = 2304`)** `[MEASURED]`:
  - **Single-expert dense tile (`gate_up` `(rows, 2304, 5120)` + `down` `(rows, 5120, 2304)`)**:
    - `IQ1_S`: `16` = `1,177.0 -> 768.6 us` (**`1.53×`**), `32` = `1,183.0 -> 518.7 us` (**`2.28×`**), `64` = `1,378.5 -> 562.8 us` (**`2.45×`**).
    - `IQ1_M`: `16` = `458.0 -> 358.1 us` (**`1.28×`**), `32` = `726.8 -> 366.4 us` (**`1.98×`**), `64` = `1,268.8 -> 533.0 us` (**`2.38×`**).
    - `IQ2_XXS`: `16` = `523.1 -> 470.8 us` (**`1.11×`**), `32` = `856.0 -> 456.6 us` (**`1.87×`**), `64` = `1,479.7 -> 731.5 us` (**`2.02×`**).
    - `IQ2_XS`: `16` = `483.4 -> 444.2 us` (**`1.09×`**), `32` = `801.6 -> 447.8 us` (**`1.79×`**), `64` = `1,412.0 -> 675.4 us` (**`2.09×`**).
    - `IQ2_S`: `16` = `494.6 -> 439.5 us` (**`1.13×`**), `32` = `817.2 -> 447.7 us` (**`1.83×`**), `64` = `1,480.7 -> 671.3 us` (**`2.21×`**).
    - `MXFP4` (`17 B / 32` elements, `BK = 32` direct single-block loop): `16` = `1,253.6 -> 855.3 us` (**`1.47×`**), `32` = `1,158.4 -> 518.3 us` (**`2.23×`**), `64` = `1,493.8 -> 660.4 us` (**`2.26×`**).
    - `IQ3_XXS` (`98 B / 256` elements): `16` = `539.7 -> 424.1 us` (**`1.27×`**), `32` = `781.0 -> 424.5 us` (**`1.84×`**), `64` = `1,391.9 -> 601.8 us` (**`2.31×`**).
    - `IQ3_S` (`110 B / 256` elements): `16` = `456.5 -> 399.9 us` (**`1.14×`**), `32` = `780.1 -> 410.6 us` (**`1.90×`**), `64` = `1,388.2 -> 604.3 us` (**`2.30×`**).
    - `IQ4_XS` (`136 B / 256` elements): `16` = `514.3 -> 441.5 us` (**`1.16×`**), `32` = `802.1 -> 434.5 us` (**`1.85×`**), `64` = `1,444.3 -> 630.4 us` (**`2.29×`**).
    - `IQ4_NL` (`18 B / 32` elements): `16` = `482.4 -> 431.0 us` (**`1.12×`**), `32` = `787.5 -> 443.2 us` (**`1.78×`**), `64` = `1,442.5 -> 643.2 us` (**`2.24×`**).
    - `Q2_0` (`18 B / 64` elements): `16` = `460.3 -> 404.3 us` (**`1.14×`**), `32` = `719.0 -> 436.8 us` (**`1.65×`**), `64` = `1,262.7 -> 594.8 us` (**`2.12×`**).
  - **Single-expert `K = 640` `Block32`/`Block64` MoE tile (`H = 3584, I = 640`, non-256-multiple `down`)** `[MEASURED]`:
    - `IQ4_NL` (`Block32`, `20` blocks/row): `16` = `376.1 -> 347.5 us` (**`1.08×`**), `32` = `524.2 -> 350.8 us` (**`1.49×`**), `64` = `898.3 -> 473.5 us` (**`1.90×`**).
    - `Q2_0` (`Block64`, `10` blocks/row): `16` = `359.4 -> 325.0 us` (**`1.11×`**), `32` = `502.0 -> 303.9 us` (**`1.65×`**), `64` = `833.5 -> 437.6 us` (**`1.90×`**).
  - **Full `E = 128, top-3, H = 5120, I = 2304` `MXFP4` sparse-MoE grouped execution (`~2.46 GiB` 128-expert UMA footprint)**:
    - `MXFP4`: `T = 20`: `5.02 -> 3.95 ms` (**`1.27×`**), `T = 64`: `9.73 -> 7.76 ms` (**`1.25×`**), `T = 256`: `12.15 -> 9.90 ms` (**`1.23×`**).
  - **Full `E = 384, top-6, H = 5120, I = 2304` sparse-MoE prefill (authentic multi-GiB 384-expert UMA footprint)**:
    - `IQ1_S`: `T = 64`: `23.19 -> 15.75 ms` (**`1.47×`**), `T = 256`: `35.43 -> 24.32 ms` (**`1.46×`**), `T = 512`: `36.49 -> 24.86 ms` (**`1.47×`**), `T = 1024`: `53.23 -> 25.79 ms` (**`2.06×`**).
    - `IQ1_M`: `T = 64`: `24.12 -> 16.86 ms` (**`1.43×`**), `T = 256`: `37.62 -> 26.38 ms` (**`1.43×`**), `T = 512`: `37.96 -> 26.87 ms` (**`1.41×`**), `T = 1024`: `55.70 -> 27.93 ms` (**`1.99×`**).
    - `IQ2_S`: `T = 64`: `25.26 -> 19.51 ms` (**`1.29×`**), `T = 256`: `39.60 -> 31.15 ms` (**`1.27×`**), `T = 512`: `41.56 -> 32.29 ms` (**`1.29×`**), `T = 1024`: `63.57 -> 36.17 ms` (**`1.76×`**).

## When Needed (Trigger)
- **Apple10+ Metal 4 (`supports_ggml_linear_tensor()`)**:
  - Route all **16 dense GGML formats** (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`) for **`M >= 9`** (`BM = 16` for `9..=16`, `BM = 32` for `17..=32`, `BM = 64` for `>= 33`) directly to `nn_ggml_linear_tensor.metal`, bypassing two-pass `w_tiled_scratch` (`<= 160 MiB`) completely.
  - **When NOT to use**: `M <= 8` (`M = 1` `_r1`, `2 <= M <= 4` `_r4` / Option 1A `skinny_r8`, `5 <= M <= 8` `_r8` skinny HMMA), or non-Apple10 (`apple7`/`apple8`/`apple9`).
- **Apple10+ Metal 4 (`supports_ggml_moe_tensor()`)**:
  - Route all **12 grouped MoE formats** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `Q1_0`, `MXFP4`) for `T > 16` (both 3-matrix `gate_up` + `down` and 2-matrix `up` + `down`, full-resident `encode_ggml_moe*_grouped_hmma` and `MoeSlotPool` `RawSplit` `*_wave`) to `moe_gather_x_half_f32` (reusing `ws.expert_y`) + `nn_ggml_moe_tensor.metal`.
  - **When NOT to use**: `T <= 16` (memory-bandwidth-bound indirect FP32 GEMV `_r16`), or non-Apple10 (`apple7`/`apple8`/`apple9`).

## Data Orchestration & Minimal MSL Pattern
```metal
// Exact dynamic-extent activation DMA + 4 KiB w_tile + hoisted 256-elem super-block loop:
constexpr auto desc = matmul2d_descriptor(
    int(BM), 64, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

for (uint sb = 0u; sb < num_sb; ++sb) {
    // Hoist super-block d / dmin / scales / qh once per 256 elements (8 x BK=32 steps).
    for (uint ib32 = 0u; ib32 < 8u; ++ib32) {
        stage_sub32_into_w_tile(sb_ptr, hdr, ib32, half16, w_dst); // 4,096 B w_tile
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto lop = tensor(x_tile + ulong(sb) * 256ul + ulong(ib32 * 32u),
                          dextents<int32_t, 2>(32, int(blk_rows)),
                          array<int, 2>({1, int(in_features)}));
        auto rop = tensor(w_tile, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
        op.run(lop, rop, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
```

## Gotchas & Refutations
- **Refuted — Routing `RowRegime::Skinny` (`5 <= M <= 8`) dense `Q8_0`/`Q5_K` to `BM = 16` `matmul2d`**: On Apple M5 Max (`40c`), `M = 8` `ggml_{q8_0,q5_k}_f16_matmul_tensor_m16` (`BN = 64`) regresses **`0.51×–0.86×`** (`Q8_0`) and **`0.76×–0.91×`** (`Q5_K` at `N <= 5120`) vs Metal 3.1 `_r8` (`BN = 16` with 4-way K-split across 4 SGs). At `N = 2304`, `BN = 64` launches only `36` TGs (`< 40` GPU cores) while half of `BM = 16` is idle. Keep `M = 5..8` on `_r8` and enter `matmul2d` at `M >= 9`. *Re-evaluation trigger*: dedicated `BM = 8, BN = 32` Split-K (`SK = 4/8`) GGML `matmul2d` kernels if speculative verify widths of `5..8` become Amdahl-dominant. `[MEASURED]`
- **Gotcha — `threadgroup` array declaration scope in Metal 4 templated helpers**: Declaring `threadgroup half w_tile[...]` inside a non-`kernel` helper fails `xcrun metal` compilation; declare `alignas(16) threadgroup half w_tile[64 * 32]` in the `kernel` entry point and pass `threadgroup half* w_tile` to the templated helper. `[MEASURED]`
- **Gotcha — Zero-allocation `x_grouped_half` reuse of `ws.expert_y` in grouped MoE**: `ws.expert_y` (`total_assign * hidden_size * 4 B`) is dead before `down` runs, so `moe_gather_x_half_f32` writes `x_grouped_half` (`total_assign * hidden_size * 2 B`) into `ws.expert_y` for `gate_up`, separated by `encoder.memory_barrier_buffers()` before `gate_up` and before `down` overwrites `ws.expert_y`. Exact `dextents<int32_t, 2>(32, int(blk_rows))` prevents stale or `0x7E00`-poisoned tail rows beyond `wave_assign` from leaking into valid outputs. `[MEASURED]`
- **Gotcha — `2`-byte-safe packed reads (`packed_char4`/`packed_uchar4`/`packed_ushort2`)**: Always use `device const uchar*` with `ulong` byte offsets and 1-/2-byte-aligned packed types so `% 4 == 2` row strides (`Q8_0 K = 288 -> 306 B`, `IQ1_S 450 B`, `IQ2_XXS 594 B`, `IQ2_XS 666 B`, `IQ2_S 738 B`) and `> 4 GiB` offsets pass `MTL_DEBUG_LAYER=1` with zero alignment faults. `[MEASURED]`

## Verification & Provenance
- `make build metallib` — **PASS** (`0` warnings under `-Wall`, `nn_ggml_linear_tensor.air` & `nn_ggml_moe_tensor.air` linked exclusively into `genie-tensor.metallib`).
- `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear --test test_ggml_moe --test ggml_moe_q1_and_2mat` — **PASS** (`17/17` dense + `13/13` MoE + `6/6` Q1_0/2-matrix tests, including `max_threads_per_threadgroup = 1024`, `static_tg_mem = 4,096 B`, `0x7E00` NaN tail isolation, `% 4 == 2` strides, `SingleRaw` 2-wave streaming, and live `> 4 GiB` `u64` offsets).
- `MTL_DEBUG_LAYER=1 make verify && make verify negative-control` — **PASS** (`45/45` suites, `ggml_dense_linear`: `692` cases, `ggml_moe_iq_and_router`: `182` cases, negative controls rejected on both GGML suites).
- `cargo test --release -p metal --test test_ggml_linear bench_ggml_dense_metal4_vs_metal3 -- --ignored --nocapture`, `cargo test --release -p metal --test test_ggml_moe bench_ggml_moe_metal4_vs_metal3 -- --ignored --nocapture`, and `cargo test --release -p metal --test test_ggml_moe bench_ggml_moe_mxfp4 -- --ignored --nocapture` — **PASS** (`48.13 TFLOPS` `Q8_0`, `46.80 TFLOPS` `Q5_K`, `1.27×–2.45×` grouped IQ MoE speedup, `1.23×–2.26×` grouped `MXFP4` MoE speedup).
- Hardware verified on: `Apple M5 Max (40c, 64 GiB UMA, apple10, Metal 4)`.
