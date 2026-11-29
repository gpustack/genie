# Apple8 Direct-Lane-Load Half-MMA, `wide_gemm`, Tiled F16 Prefill & AMX Co-Prefill

> Target family: `apple8` (M2 / M2 Ultra, 76c, `800 GB/s`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Maximize `simdgroup_matrix` utilization on Apple8 GPUs (which lack M5's Metal 4 Neural Accelerators) across prefill (`r64c64t128`, `wide_gemm`, pre-tiled `q4_dequant_f16_tiled` + `f16_matmul_mma_tiled`, and optional Apple AMX CPU co-prefill), small batch (`M = 2..3` `decode_m2`), and medium batch / speculative verify (`M = 4..8` `ks4` skinny HMMA).

## Hardware Fact & Roofline
- Apple8 has high DRAM bandwidth (`800 GB/s` theoretical, `~750 GB/s` measured dequant write bandwidth on M2 Ultra, 76 cores) and `~27 TFLOPS` theoretical FP16 `simdgroup_matrix` (`M_ridge ≈ 10` for `W4A16`).
- Practical dense FP16 GEMM ceiling on M2 Ultra (76 cores, `(1024, 17408, 5120)` / `(1024, 5120, 17408)`): **`18.37 / 17.72 TFLOPS`** (`9.94 / 10.30 ms`); dense BF16 is **`12.95–14.19 TFLOPS`** `[MEASURED]`.
- Even on macOS 26+ (`metal4`), Apple8 has **no** Metal 4 TensorOps matrix units; `nn_linear_tensor` must NEVER be routed to Apple8.
- **M2 Ultra `1024`-tok prefill bubble & attribution (`64L H=5120 I=17408 Q4G64`)**:
  - Unsplit `cbs = 1` execution has **`1.1 ms`** host encoding and **`1.5 ms` (`0.04%`)** `wall - gpu` overhead on steady `1024`-tok blocks (`17–22 ms` on the first block after idle). The previously reported `0.46 s` (`11.5%`) wall-vs-GPU gap was an instrumentation artifact of `GENIE_TRACE_ATTRIBUTION=kernel` splitting 1 command buffer into `1,265` command buffers (`enc = 3.41 s`). `[MEASURED]`
  - Real prefill bottleneck: `93.1%` of GPU time (`3.361 s` / `3.610 s` per `1024`-tok block) was `q4_matmul_mma_half_wide[_bf16]`. `[MEASURED]`
- **Measured M2 Ultra `W4A16` wide GEMM microbenchmark (`(1024, 17408, 5120)` / `(1024, 5120, 17408)`)** `[MEASURED]`:
  - Legacy `q4_matmul_mma_half_wide` (with global register prefetch): **`15.21 / 14.31 TFLOPS`** (`12.00 / 12.76 ms`) — slower than `q4_matmul_mma_half` (`15.1–16.2 TFLOPS`).
  - Fixed fused `q4_matmul_mma_half_wide` (no global register prefetch, 2-step fragment ping-pong, `WIDE_MMA_SWIZZLE_M = 8`): **`16.96 / 15.92 TFLOPS`** (`10.76 / 11.47 ms`, `+11.5%`).
  - Pre-tiled two-pass `q4_dequant_f16_tiled` (`0.30 ms`, `~748 GB/s`) + `f16_matmul_mma_tiled` (`64×64×32`, `128` threads, `maxTotalThreadsPerThreadgroup = 832`, 2-step fragment ping-pong): **`18.39 / 16.94 TFLOPS`** (`9.93 / 10.77 ms`, **`+20.9% / +18.5%`** over legacy wide GEMM, bitwise identical to `q4_matmul_mma_half`, `max_diff = 0.0`).
  - Crossover vs fused `q4_matmul_mma_half_wide`: between `M = 256` and `M = 512` (`Q4_TILED_WIDE_MIN_ROWS = 320`, `178 MiB` reusable scratch on Apple8 prefill, `0` bytes on decode or Apple10).
- **Measured M2 Ultra end-to-end A/B (`64L H=5120 I=17408 Q4G64`, `reps = 3`, `100.0%` greedy parity)** `[MEASURED]`:
  - Prior baseline: Prefill 512 / 2048 **`278.1 / 276.2 tok/s`**, Decode 1× **`34.07 tok/s`**, parallel block verify (`W = 8`) **`65.34 tok/s` (`1.92×`)**, Concurrent `2× / 4× / 8×` **`36.8 / 63.4 / 96.5 tok/s`**.
  - Stage 1 (pure GPU: fixed fused `wide_gemm` + pre-tiled `q4_dequant_f16_tiled` / `f16_matmul_mma_tiled[_bf16]`, `GENIE_CPU_COPREFILL=0`): Prefill 512 **`321.6 tok/s`** (`2898 ms`, `+15.6%`), Prefill 2048 **`318.4 tok/s`** (`11269 ms`, `+15.3%`), Decode 1× **`33.84 tok/s`**, Peak RSS **`16.09 GiB`**, Greedy Match **`100.0%`**.
  - Stage 2 (auto-calibrated GPU + Apple AMX `cblas_sgemm` CPU co-prefill, `M >= 1024`, `340 MiB` single reusable FP32 dequant workspace, `6.25%` / `64`-row CPU split on `1024`-tok blocks): Prefill 512 **`321.3 tok/s`** (`2901 ms`), Prefill 2048 **`324.1 tok/s`** (`11072 ms`, `+17.3%` vs baseline, `+5.7 tok/s` over pure GPU), Decode 1× **`33.96 tok/s`**, Peak RSS **`16.46 GiB`**, Greedy Match **`100.0%`**.

## When Needed (Trigger)
- `M = 1`: factored `q4_decode_pair` + fused 2-dispatch MLP (`nn_mlp_*`).
- `M = 2..3`: register-tiled `q4_decode_m2` / `q4_decode_m3` (avoids 8-row HMMA tile padding waste!).
- `M = 4..8` (and speculative verify `W = 8`): `q4_matmul_skinny_f16_ks4` (`S = 4`, `128` threads, `out_features <= 8192` or split-K `ks4`).
- `M >= 16` (`< 64`): `q4_matmul_mma_half` (`r64c64t128`, direct-lane-load half operands, FP32 accumulate).
- `64 <= M < 320` (whole 64-col tiles): fused `wide_gemm` (`mma_f32_to_f16` shared conversion + `q4_matmul_mma_half_wide_f16` + BF16 MLP intermediates).
- `M >= 320` (whole 64-col tiles, `Device::offers_tiled_wide_gemm()`): two-pass `q4_dequant_f16_tiled` + `f16_matmul_mma_tiled[_bf16]` reusing one per-block FP16 tile scratch buffer.
- `M >= 32` dense `BF16 × FP32 → FP32` (`!supports_bf16_tensor_matmul()` on `apple7`–`apple9`): `bf16_matmul_mma` (`nn_bf16.metal`, `64×64×32` `simdgroup_half8x8` + FP32 accumulate, `128` threads, `9.5 KiB` TG SRAM, 2D tile swizzle, 2-step fragment ping-pong, zero-padded arbitrary `M / N / K` tails including `4304 % 32 = 16`).
- `M >= 1024` (wide `Q4G64` MLP on non-TensorOps Apple8 with `>= 4 GiB` UMA headroom): optional runtime-calibrated Apple AMX CPU co-prefill (`crates/metal/src/nn/cpu_coprefill.rs`, `Accelerate` FP32 `cblas_sgemm` + `vvexpf` SwiGLU + `MTLSharedEvent` synchronization, override via `GENIE_CPU_COPREFILL=0|1|<frac>`).

## Gotchas & Refutations
- **Global register prefetch inside `q4_matmul_mma_half_wide` hurts Apple8**: Holding `next_a / next_b / next_wp / next_s / next_b_bias` across iterations drops `maxTotalThreadsPerThreadgroup` (`832 -> 640`) and spills registers, regressing wide-GEMM throughput by `~10%` (`16.96 -> 15.21 TFLOPS`). Keep 2-step `simdgroup_matrix` fragment ping-pong only. `[MEASURED]`
- **`simdgroup_matrix<half, 8, 8>` accumulator on Apple8 is a trap**: Switching accumulators from `float` to `half` collapses throughput to `~2.0 TFLOPS` (~8× slower than FP32 accumulate) with severe numerical error. Always accumulate in `float`. `[MEASURED]`
- **`simdgroup_load(..., transpose=true)` on row-major `B` regresses Apple8**: Throughput drops from `18.4` to `12.5–14.1 TFLOPS`. Pre-tile `B` into `[n_tile][k_chunk][32][64]` layout (`q4_dequant_f16_tiled`) so `simdgroup_load` stays contiguous (`transpose=false`). `[MEASURED]`
- **Double-buffered `BK = 16` (`10.5 KiB`) and `BK = 64` (`17.5 KiB`) lose to single-buffered `64×64×32` (`9.5 KiB`)**: Single-buffered `BK = 32` with `128` threads and 2-step fragment ping-pong hits highest occupancy and reaches the dense FP16 Steel ceiling on Apple8. `[MEASURED]`
- **Accelerate `cblas_sgemm` narrow-N cliff & over-splitting**: Calling `cblas_sgemm` on narrow N-panels (`512–1024`) under-parallelizes GCD (`30–33 ms` vs `10.9 ms` full-N). Always run `cblas_sgemm` on full `N`, never use `BNNS` (SIGSEGV on BF16), reuse a single `340 MiB` FP32 weight buffer (pre-dequantizing `gate` during GPU Attention/GDN, then streaming `up` and `down`), and keep `M >= 1024` with a small CPU fraction (`6.25%` / `64` rows on M2 Ultra; `12.5%` / `128` rows regresses to `312.8 tok/s` due to CPU AMX time + DRAM contention exceeding the GPU slice). `[MEASURED]`
- **`ks4` is Apple8-specific — NEVER enable `ks4` on Apple10**: On Apple8 (76 cores, lower per-core compute), `ks4` improves occupancy on `M = 4..8`; on Apple10 (40 cores, wider SIMD/cache), `ks4` adds partial-reduction overhead and is strictly slower than `S = 8` (`256` threads) without split-K. `[MEASURED]`
- **Narrow GDN gates (`O = 48`)**: `q4_matmul_mma_half` and tiled wide GEMMs reject non-64-multiple outputs (`!has_full_output_tiles()`) and route them to exact FP32 `q4_matmul_narrow` / `q4_matmul_scalar`.
- **Chunked vs Full prefill precision on `M = 32` vs `M >= 64`**: Because `Q4_WIDE_GEMM_MIN_ROWS = 64` switches MLP gate/up output from FP32 (`M <= 32`) to BF16 (`M >= 64`), multi-layer GDN recurrence tests comparing 32-row chunked vs 128-row full blocks see `~1.1%` scaled logit delta (vs `< 0.1%` when both use the same intermediate precision). `[MEASURED]`
- **`state_only_prefill_rows`**: Skipping `final_norm + lm_head` on intermediate prefill blocks works identically when `capture == true` (hidden capture occurs inside the layer loop before `lm_head`), lifting Apple8 captured prefill by `+12–15 tok/s`. `[MEASURED]`
- **Refuted on `E = 512, top_k = 16` `M = 7..8` sparse-MoE verify (`moe_gemv_w13_situ_q4_mma_r8`, `moe_gemv_w2_q4_mma_bf16_r8`, `moe_gemv_w13_situ_q4_c2_r8`)**:
  - `moe_gemv_w13_situ_q4_mma_r8` + `moe_gemv_w2_q4_mma_bf16_r8` regressed **`+16..28 ms/step`** on `M = 7..8` because `8 KiB` `sh_w` threadgroup staging halves occupancy and Q4 transpose/staging overhead hurts the majority of active experts having only `tok_cnt <= 2`. `[MEASURED]`
  - `moe_gemv_w13_situ_q4_c2_r8` regressed **`+12 ms/step`** from register spills (`32` FP32 accumulators + multiple base pointers on Apple8). Keep register-lean `moe_gemv_w13_situ_q4_m8` (`16` accumulators + `tok_cnt == 1, 2, <= 4` scalar fast paths). *Re-evaluation trigger*: higher per-expert hit density (`tok_cnt >= 6` at `M >= 24`, e.g. dense multi-lane verify or fewer experts `E <= 64`) or hardware matrix-DMA units (`apple10`). `[MEASURED]`

## Verification & Provenance
- `genie-verify kernels` (`13/13 PASS`) + `--negative-control` rejection + `cargo test -p metal --test test_affine4_half` + `cargo test -p metal --lib cpu_coprefill` + `cargo test -p qwen3_5 --lib apple8_prefill` on Apple M2 Ultra (`76c`, `apple8`/`metal4`) and Apple M5 Max (`apple10`/`metal4`).
