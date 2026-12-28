# Absorbed MLA, Compressed IndexPool DSA & 4-Stream Hyper-Connections

> Target family: `common` (`apple8` + `apple10`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Achieve high occupancy and bit-exact numerical parity across latent multi-head attention (`kv_lora = 512`, `qk_rope = 64`), top-2048 compressed indexer selection with `-ffast-math`-safe radix sorting, and 4-stream multi-stream hyper-connection reductions (`Split-K` wide reduction + external N-gram gating) across both `apple8` and `apple10`. *(512-expert `top_k = 16` `ClampedSwiGlu` MoE kernels and scans are documented in [`moe_grouped_gemm_and_tiering.md`](moe_grouped_gemm_and_tiering.md).)*

## Hardware Fact & Roofline
- **Apple10 (`M5 Max`, `apple10`, `NH = 32, kv_lora = 512, qk_rope = 64, ctx = 2048`) Absorbed MLA (`nn_mla_tensor.{metal,tensor}` vs `nn_mla.metal`)** `[MEASURED]`:
  - `M = 64` causal prefill: `UniversalMma` (`256` threads, `20.8 KiB` TG SRAM) = **`5,060.9 us`** vs Apple10 Metal 4 `matmul2d` `TensorOps` (`mla_attend_tensor_f16`, `execution_simdgroups<4>`, `128` threads, `18.4 KiB` TG SRAM, zero-copy `tCache.slice<576, 64>` directly from device memory) = **`477.4 us`** (**`10.6×` speedup**).
  - `M = 1` decode (`ctx = 2048`): Split-K (`16` splits + `mla_attend_splitk_reduce_f16`) improves latency from **`323.9 us` -> `251–260 us`** (`1.25×`, DRAM bandwidth-bound on cached `576`-dim FP16 rows).
- **AGXMetalG17X (`apple10`) `32,768`-Byte Runtime Threadgroup Memory Hard Limit** `[MEASURED]`:
  - `xcrun metal -c` succeeds offline on shaders declaring `32,832 B` (`float sacc[8][1024] + 64 B`), but runtime PSO creation fails with `MetalError code 3: Threadgroup memory size (32832) exceeds maximum (32768)`.
  - Holding per-lane output accumulators in registers + reducing across `8` simdgroups via a 2-pass `512`-column buffer (`threadgroup float sacc[8][512]`, `16.06 KiB` total) fixes PSO creation and eliminates per-step TG SRAM read/write traffic in `mla_attend_generic_f16`.
- **Apple8 (`M2 Ultra`, `60`-Core SKU, `D = 3072`) Split-K Wide Multi-Stream Reductions (`nn_ihc_engram.metal`)** `[MEASURED]`:
  - Reducing `4 × 3072 = 12,288` elements per token with `1–2` TGs severely underutilizes `60`-core `apple8` (`10.77 ms` across layers at prefill).
  - **2-stage Split-K `float4` (`24` K-slices)**: `ihc_pre_reduce_splitk_part_f32` stages partial sums inside the unwritten output buffer (**zero extra scratch allocation**) followed by `ihc_pre_reduce_splitk_reduce_f32`, cutting reduction latency **`2.73×` (`10.77 -> 3.95 ms`)**; vectorized `ihc_post_scatter_f32` cuts **`3.05×` (`1.98 -> 0.65 ms`)**.
- **Apple10 (`M5 Max`, `40c`, `H = 2048, num_streams = 4, lowrank = 256`, `80–81` sublayers) Gated 4-Stream Hyper-Connections (`nn_gated_hc.metal` + `nn_quant_tensor.metal`)** `[MEASURED]`:
  - **Single-wave 16-col half-warp `M = 1` MXU Split-K**: `hc_down_inject_q4_mxu_part_g64_r1_f32` (`(18, 8) = 144` / `136` TGs `<= 160` single-wave limit, `512 B` SRAM) cuts `81`-dispatch latency `0.583 -> 0.518 ms`; `hc_up_gated_mix_q4_mxu_g64_r1_f32` (`128` TGs of `256` threads = `1,024` warps, `2.5 KiB` SRAM) cuts `0.796 -> 0.720 ms`.
  - **Unrolled 9-row BF16 deferred MoE combine inside `hc_inject_scale_add_rmsnorm_f32` (`branch_bf16_rows == 9`)**: Parallelizing the 9 BF16 expert row loads in registers cuts `80`-dispatch latency `0.540 -> 0.396 ms` (`-0.144 ms/tok`), beating separate `moe_combine_topk_bf16` + `hc_inject_scale_add_rmsnorm_f32` (`0.372 + 0.232 = 0.604 ms`) by **`-0.208 ms/tok`** and `-40` launches.
  - **Multi-row (`M = 2..64`) `hc_split_silu_inject_to_f16_g64` + `hc_up_gated_mix_w4a16_mxu_m16`**: Launching `hc_split_silu_inject_to_f16_g64` at `(lowrank / 64, tokens)` (`TG = 32`) avoids the 2-TG core-starvation cliff (`1.198 -> 0.365 ms`), and fusing `hc_up` W4A16 MXU `m16` + 4-stream sigmoid mix + `(mixed_half, mixed_scales)` cuts `81` sublayers `1.339 -> 0.729 ms` (`-0.610 ms/step`).
  - **Apple8 (`M2 Ultra`, `60c`, `48L H=2560`, `96` HC dispatches + `36` GDN layers) HC register-caching, narrow `BF16` & non-`MxuQ4` `batched8` GDN decode** `[MEASURED]`:
    - **`hc_inject_scale_add_rmsnorm_f32` `width <= 4096` (`u0..u3` register-cached `float4` fast path, `1024` max threads, `128 B` SRAM)**: Eliminates the second DRAM read of the updated residual stream across `96` dispatches at `H = 2560`, cutting Apple8 latency from **`2.883 -> 1.185 ms/tok` (`2.43×`)**.
    - **Apple8 `M = 2..8` narrow `BF16` routing (`bf16_matmul_f32_mma_r8` + `bf16_matmul_row_f32` widened `split_k` + `<= 2 MiB` L2 sibling `bf16_matmul_row_pair`)**: Bypassing `dflash::bf16_matmul` + 2-pass `splitk` on narrow `BF16` projections (routers, HC bottlenecks, indexers) via `bf16_matmul_f32_mma_r8` (`BM=8, BN=32, BK=32`, `5,760 B` = `5` TGs/core on Apple8 for `N >= 1024, K % 32 == 0` such as `97× [10240, 320]`), `bf16_matmul_row_f32` (`split_k` widened to `(N < 256 && K >= 256) || (N <= 512 && K >= 4096)` lifting `97× [320, 10240]` from `80 -> 320` TGs + dedicated `tile_rows <= 4` register branch), and `bf16_matmul_row_pair` cut `M = 4` BF16 step latency (`26.97 -> 16.82 ms/step` in Round 2 and pushed end-to-end `Decode 4×` to `64.26 tok/s`, `+33.2%` over baseline).
    - **Non-`MxuQ4` `batched8` GDN decode (`gdn_decode_prep_f32` + `gdn_step_batched8_r1_f32`)**: Decoupling `batched8` GDN decode from `MxuQ4`-only paths cuts `36`-layer `M = 4` GDN decode latency from **`8.50 -> 1.99 ms/step` (`4.27×`)**.
  - **4-stream `mHC` block-diffusion tap-capture contract & multi-lane speculative-verify batching (`40L` = `30` GDN + `10` block-sparse GQA, `4`-stream HC `H = 2048, lowrank = 256`, `apple10 / metal4`)** `[MEASURED]`:
    - **Tap-capture contract**: Block-diffusion drafters trained against `layers[L + 1].attn_hc` mixed input (`1`-stream `[M, H]` activation immediately after attention HC mix of layer `L + 1`, rather than applying the final `MixOnly` readout mixer to post-layer `L` `4`-stream state) raise `1×` acceptance from **`1.74 -> 2.54 tok/cycle` (`+46%`)** and `4×` acceptance to **`3.46–3.97 tok/cycle`**, while eliminating `5 × 3 = 15` extra HC dispatches per round (`0.00 ms` extra GPU compute).
    - **Fused exact-FP32 `[E + 1, H]` BF16 router + shared-expert scalar gate + row-major `FP16` staging (`bf16_router_shared_gate_f16x_f32`)**: Zero-SRAM register-streaming `ushort8` dot-product path for `M <= 8` (`256` threads = `8` outputs/TG) and `4`-way intra-TG `simdgroup_float8x8` Split-K (`128` threads, `16 × 16` tile) for `M > 8`, optionally writing saturated `[-65504, 65504]` row-major `FP16` activations for downstream `only_m16` Grouped MoE GEMM (`80` separate router + shared-gate dispatches collapsed into `40` single launches).
    - **Batched multi-lane deferred recurrence & block-sparse QSA prep (`gdn_deferred_prep_bf16_batched8_f32`, `gdn_step_deferred_batched8_f32`, `qsa_multirow_prep_bf16_batched4_f32`)**: Packing per-lane ping-pong pending slabs contiguously and batching up to `8` GDN deferred-verify lanes (`1` dispatch/layer instead of `4` projections + `3 × L` copies + `L` recurrence launches) plus up to `4` block-sparse GQA prep lanes cuts single-lane verify dispatches **`1,399 -> 929` (`-33.6%`)** and target verify GPU time **`11.76 -> 8.75 ms` (`-25.6%`)**.

## When Needed (Trigger)
- Latent KV attention (`kv_lora = 512, qk_rope = 64` -> `576` cols/row) on Apple10 Metal 4 (`mla_attend_tensor_f16`, `.tensor` sidecar in `genie-tensor.metallib`) vs Apple8/generic (`mla_attend_flash_bm16_f16` / `mla_attend_generic_f16`).
- Top-k sparse indexers (`dsa_idx_score_f32`, `dsa_idx_select_i32`) sorting FP32 scores containing `+0.0f` and `-0.0f` into 8-bit radix histograms.
- Wide multi-stream hidden reductions (`M >= 16` or `4 * hidden >= 8192`) on high-core-count `apple8` GPUs (`ihc_pre_reduce_splitk_part_f32`).

## Data Orchestration & Minimal MSL Patterns

### 1. Zero-Copy Absorbed MLA `matmul2d` (`nn_mla_tensor.metal`)
Contiguous latent+RoPE cache tiles stream directly from device memory (`tCache.slice<576, 64>`) into `matmul2d` without staging 64-slot keys in TG SRAM (`18.4 KiB` total TG SRAM):
```metal
tensor<device half, dextents<int32_t, 2>, tensor_inline> tCache(cbase, dextents<int32_t, 2>(MLA_T_KV_ROW, safe_slots));
constexpr auto dQK_full = matmul2d_descriptor(16, 64, MLA_T_KV_ROW, false, true, false);
matmul2d<dQK_full, execution_simdgroups<4>> opQK_full;
auto mK = tCache.template slice<MLA_T_KV_ROW, 64>(0, slot0);
opQK_full.run(mQ, mK, tS);
```

### 2. `-ffast-math`-Safe Radix Float Key (`nn_dsa_indexer.metal`)
```metal
// Normalize -0.0f to +0.0f in integer bits so -ffast-math cannot fold away
// `(f == 0.0f) ? 0.0f : f` and rank -0.0f (0x7FFFFFFFu) below +0.0f (0x80000000u).
inline uint dsa_f2key(float f) {
    uint b = as_type<uint>(f);
    b = ((b & 0x7FFFFFFFu) == 0u) ? 0u : b;
    return b ^ ((b >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u);
}
```

## Gotchas & Refutations
- **Metal `-ffast-math` signed-zero canonicalization trap**: Writing `(f == 0.0f) ? 0.0f : f` in float is folded away by default Metal `-ffast-math`, causing `-0.0f` (`0x7FFFFFFFu`) to sort strictly below `+0.0f` (`0x80000000u`) in radix top-k histograms. Always normalize `(b & 0x7FFFFFFFu) == 0u` in `uint` bit-space (`[MEASURED]` caught on `dsa_idx_select_i32`).
- **`AGXMetalG17X` `32,768 B` silent offline compile pass / runtime PSO failure**: Any shader declaring `32,832 B`+ of threadgroup memory compiles cleanly under `xcrun metal -c` and fails only when creating the compute PSO at runtime (`MetalError code 3`). Audit static `threadgroup` allocations across `.metal` targets to stay `<= 32,768 B`.
- **`.tensor` sidecar requirement**: Shaders importing `metal_tensor` (`nn_mla_tensor.metal`, `nn_linear_tensor.metal`, `nn_quant_tensor.metal`, `nn_vision_tensor.metal`) MUST carry a matching `<stem>.tensor` file so `hack/lib/build-metallib.sh` routes them exclusively into `genie-tensor.metallib` (`-std=metal4.0`) instead of breaking Apple7–Apple9 builds in `genie.metallib`.
- **Refuted — `TG = 128` (`1` warp/stream) on `hc_up_gated_mix_q4_mxu_g64_r1_f32` at `lowrank = 256` (`k_groups = 4`)**: Shrinking `TG = 256` (`1` K-group/half-warp, `1,024` active warps across `128` TGs) to `TG = 128` (`2` serial K-groups/half-warp, `512` warps) regressed `81`-dispatch latency `0.730 -> 0.878 ms` (`+0.148 ms`) on `40c` `apple10`. Re-evaluate only when `lowrank <= 128` (`k_groups <= 2`). `[MEASURED]`
- **Refuted — Coarse `((lowrank / 64).div_ceil(8), tokens.div_ceil(4))` grid on `hc_split_silu_inject_to_f16_g64`**: At `lowrank = 256, tokens <= 8`, that grid launches `(1, 2) = 2` TGs across `40` cores (`38` cores idle, `1.198 ms`); `(lowrank / 64, tokens)` with `TG = 32` launches `32` TGs (`0.365 ms`, `3.28×` faster). `[MEASURED]`
- **Precision guard — Keep 4-stream HC low-rank (`lowrank = 256`) projections in W4A16 even under `--activation-format auto`**: Quantizing the `256`-dim (`4` groups of `64`) HC bottleneck to W4A8 INT8 across `81` blocks perturbs all 4 residual streams and causes digit-order drift on zero-shot recall/reversal tasks while saving `< 3%` prefill time; keeping `encode_hc_mix_with_options` on W4A16 preserves fused `hc_inject_scale_add_rmsnorm_f16_g64` and restores exact parity while GDN/QSA/MoE continue using W4A8. `[MEASURED]`
- **Gotcha — Reusing final `MixOnly` readout weights on intermediate 4-stream `mHC` layers**: Applying the model's final readout hyper-connection mixer to `post_layer[L]` `4`-stream states produces an out-of-distribution representation for intermediate speculative drafter taps (`1.74` vs `2.54 tok/cycle`) and wastes `15` dispatches/step; tap `layers[L + 1].attn_hc` mixed output directly unless the drafter checkpoint explicitly bundles dedicated tap-mixer weights. `[MEASURED]`
- **Half-SRAM `hc_up_gated_mix_w4a16_mxu_m16_r8` for `rows <= 8`**: `hc_up_gated_mix_w4a16_mxu_m16` allocates `16 KiB` of TG SRAM (`16 × 64` rows across two 8-row halves) and runs epilogue loops for all 16 rows. Adding a dedicated `_r8` variant (`8 KiB` TG SRAM, single 8-row epilogue) dispatched automatically for `rows <= 8` halves TG-SRAM occupancy footprint and removes dead `row >= 8` epilogue work across all 81 HC blocks per speculative verify step (`test_gated_hc_kernels` `rows = 5` FP64 parity `< 2e-2`). `[MEASURED]`

- **Verification & Provenance**:
  - `make verify && make verify negative-control` (`mla_absorbed`, `dsa_indexer`, `ihc_engram`, `gated_hc_block_sparse`, `hybrid_kv_twolevel_dsa_mhc_engram`) + `cargo test -p metal --features device-tests --test test_gated_hc_kernels` on Apple M5 Max (`40c`, `apple10`/`metal4`) and Apple M2 Ultra (`60c`–`76c`, `apple8`).
- **Related GGML/Hybrid-KV/Sinkhorn-20/Two-Level-DSA Primitives**: See [`ggml_quant_and_nvme_io.md`](ggml_quant_and_nvme_io.md) for additive YaRN RoPE (`precise::pow`/`precise::log` required at `pos >= 4096`), Sinkhorn-20 `-ffast-math` `exp` (`max_abs = 2.692e-7` vs `precise::exp` `2.39×` slower), simultaneous SWA+compressed-KV+FP32 sinks, `cand_pin = +1e30f` two-level GPU DSA, and `IQ4_NL` (`144 B/row`) Engram gating.
