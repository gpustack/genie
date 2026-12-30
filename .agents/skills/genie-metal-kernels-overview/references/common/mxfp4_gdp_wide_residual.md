# Native OCP MXFP4, Rank-H Gated DeltaProduct, N-Stream Wide Residual & NoPE DSA

> Target family: `common` (`apple7`–`apple11`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Achieve zero-bloat native OCP `MXFP4` (`E2M1` + per-32 `UE8M0`) dense and 512-expert single-matrix MoE execution, register-tiled Rank-`H` Gated DeltaProduct (`GDP`) WY prefill and tree verification, vectorized N-stream wide-residual fusion without host syncs, and token-level NoPE sparse MQA across both Metal 3 (`apple7`–`apple9`) and Apple10+ Metal 4 (`TensorOps`).

## Hardware Fact & Roofline
- **OCP `MXFP4` Data Contract (`nn_mxfp4.metal`, `nn_mxfp4_tensor.metal`, `crates/metal/src/nn/mxfp4.rs`)**:
  - Group size `MXFP4_GROUP_SIZE = 32`: `16 B` packed `E2M1` nibbles (low nibble first, byte-identical in little-endian to `U32 [out, in / 8]`) + `1 B` `UE8M0` exponent (`e = 0 -> 2^-127`, `1 <= e <= 254 -> 2^(e - 127)`, `e == 255 -> NaN`), **zero `.biases`**. `[INFERRED]`
  - **Lossless zero-bloat passthrough**: unlike affine `Q4G64` repacking or dequant-requant conversion, native `MXFP4` keeps exact `0.5 B/weight` nibbles + `0.03125 B/weight` scale bytes (`0.53125 B/weight` total) directly in Metal buffers.
  - **Apple10+ Metal 4 TensorOps (`nn_mxfp4_tensor.metal`)**: `mpp::tensor_ops::matmul2d` (`execution_simdgroups<4>`, `BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`) stages only a **`4 KiB`** weight tile (`w_tile[64 * 32]` `half`) in threadgroup SRAM, holding VGPR count `< 104` (`maxTotalThreadsPerThreadgroup >= 256`) while streaming `half` activations directly from device memory. `[MEASURED]`
- **Rank-`H` Gated DeltaProduct (`nn_gdp.metal`, `crates/metal/src/nn/gdp.rs`)**:
  - Canonical `dk = 128, dv = 64`: `1` threadgroup (`256` threads = `8` simdgroups) per head keeps the full `S[64, 128]` FP32 state resident in `8 × float4` registers (`st0..st7`) across all `H` sequential non-commutative Householder updates (`H = 3`) and tree verification nodes (`MAX_GDP_TREE_NODES = 16`).
  - Chunked WY prefill (`gdp_wy_prefill_f32`) processes `L = chunk_tokens * H <= 24` micro-steps per chunk in **`20.75 KiB < 32 KiB`** TG SRAM (`k_sh[24][128]` `12 KiB` + `v_sh[24][64]` `6 KiB` + `a_sh[24][24]` `2.25 KiB` + scalars `~0.5 KiB`). `[INFERRED]`
- **N-Stream Wide Residual & GPU Activation Fusion (`nn_wide_residual.metal`, `nn_core.metal`)** `[MEASURED]`:
  - **Apple8 (`M2 Ultra`, `H = 3072`, `40L` sparse-MoE `E=512 top-10 D=1024 I=3072 MXFP4` + `32` GDP `R=3 dk=128 dv=64` + `8` NoPE MQA `head_dim=256 kheads=1`, `3`-stream wide residual)**:
    - Coalescing the `40`-layer forward pass into a single Metal command buffer and moving `ClampedSquaredRelu` onto GPU (`clamped_squared_relu_f32` in `nn_core.metal`, removing `33` host syncs/token) lifted decode **`10.36 -> 47.28 tok/s`** (`4.56×`) and cut TTFT **`2944 -> 297.7 ms`** (`9.89×`). `[MEASURED]`
    - Vectorizing `wide_residual_write_read_rmsnorm_f32` (`float4` loads/stores + hoisted per-stream `keep`/`gain`/`read` gates in the `num_streams == 3 && hidden_size % 4 == 0` fast path) cut wide-residual fusion latency from **`2.27 ms` -> `~0.2 ms`** and lifted end-to-end `40L` decode **`47.28 -> 53.90 tok/s` (`+14%`)**. `[MEASURED]`
- **Apple8 (`HalfMma`) Speculative Verify Tile Boundary (`RowRegime::Skinny` `M <= 8` vs `SmallBlock` `M = 16`)** `[MEASURED]`:
  - On non-TensorOps (`HalfMma` / Apple8) GPUs, `RowRegime::Skinny` (`2 <= M <= 8`) keeps `mxfp4_matmul_skinny`, `q{6,8}_matmul_skinny`, and indirect MoE GEMV `moe_gemv_*_r8` in row/GEMV kernels, whereas `M >= 9` (`SmallBlock`, e.g., `M = 16`) steps up to `32 × 64` / `64 × 64` MMA tiles (`mxfp4_matmul_mma`, `moe_gemm_*_m16`).
  - On Apple8 (`M2 Ultra`, `40L` sparse-MoE): `M = 16` target verify jumps **`7.7×`** over `M = 1` (**`171.0 ms` vs `22.2 ms`**); capping default non-TensorOps speculative verify batch width to **`M <= 8`** (`<= 7` drafted proposals) avoids the `M = 16` MMA cliff. `[MEASURED]`
- **Token-Level NoPE DSA Indexer & Paged Sparse-MQA (`nn_dsa_indexer.metal`, `nn_attn_paged.metal`, `nn_paged_gqa_sparse_tensor.metal`)**:
  - `dsa_tok_nope_score_f32` micro-batches `16..=64` query rows (`DEFAULT_DSA_TOK_MICRO_BATCH = 32`) so long-context (`1M`) scoring stays bounded in scratch memory; `dsa_mqa_paged_hd256_{bf16,int8}` serves Metal 3 (`8` simdgroups, `8.1 KiB` TG SRAM merge, `head_dim = 256`, `kheads = 1`, `topk = 2048`), while Apple10+ Metal 4 (`encoder.supports_paged_gqa_sparse_tensor()`) additively routes `encode_dsa_mqa_paged_hd256` to Tier-1 `attn_paged_gqa_sparse_tensor_hd256_{bf16,int8}` (`3.41×–11.11×` cold-DRAM speedup across `M = 1..2048`; see `references/apple10/paged_gqa_sparse_tensor.md`).
- **Concurrent Encoder Barrier Hardening (`mxfp4.rs`, `linear_dispatch.rs`, `dsa.rs`, `nn.rs`)**:
  - All internal multi-dispatch helpers (`plan/zero+w1 -> w2 -> combine`, `hist -> scan -> place -> gather_x_half -> w1 -> w2 -> combine`, 2-pass `f32_to_{f16,bf16,i8_g64}` / `skinny_f32_to_f16_rowsums` / `mma_f32_to_f16` / `fwht32` -> matmul, `splitk` -> reduce, `dsa_tok_nope_score` -> `select`, and Split-KV partial -> combine) emit `encoder.memory_barrier_buffers()` between dependent stages. Because `Encoder::memory_barrier_buffers` checks `buffer.concurrent.get()`, it is a zero-instruction no-op in serial encoders while guaranteeing hazard-free overlap inside `with_concurrent`. `[MEASURED]`
- **Transactional GPU `expert_to_slot` Routing, Abort Predication, Fused `read_rmsnorm_to_f16`, & `MXFP4` Small-M Combine (`nn_moe_grouped.metal`, `nn_mxfp4.metal`, `nn_wide_residual.metal`, `nn_gdp.metal`, `nn_attn_paged.metal`, `nn_dsa_indexer.metal`)** `[MEASURED]`:
  - `moe_route_remap_plan_e512_f32` runs `512` threads (`16` SGs, `1` lane per expert) with register-resident top-k (`sh_ids`/`sh_probs`, eliminating stack spills), checks `abort_layer`, maps selected IDs via `expert_to_slot`, atomically latches `abort_layer = layer_tag` + zeroes `w1`/`w2` indirect args on any `0xFFFF_FFFF` miss, and builds indirect grouped GEMV schedules on 100% hit.
  - Adding a permanent `4 B` zero-initialized buffer on `Device::zero_u32_buffer()` lets `abort_flag`-predicated state writers (`wide_residual_write{,_read_rmsnorm}_f32`, `gdp_conv1d_silu_f32`, `gdp_step{,_tree}_f32`, `rope_k_paged`, `cache_write_v_paged_strided`, `dsa_tok_k_norm_store_f16`) skip mutations cleanly when `abort != 0` with zero extra shader variants.
  - `wide_residual_read_rmsnorm_to_f16` fuses `N`-stream read + RMSNorm into simultaneous `out_f32` and zero-padded `[padded_rows, H]` `out_f16` (`RawF16Act`) output in one pass.
  - `moe_gemv_w1_single_mxfp4_{r1,r4,r8,}` (`4` 8-lane sub-warps per SG = `16` cols/TG across all `M = 1..=16`, `1` exact 32-weight MXFP4 group = `16 B` + `1` `UE8M0` scale per lane, `8` groups = `256` weights/step -> `100%` SIMD lane utilization on `K = 768 = 24` groups, `3`-shuffle sub-warp reduction, `4`-way parallel `ClampedSquaredRelu`) and `moe_gemv_w2_combine_mxfp4_{r1,r4,r8,}` (`COLS_PER_SG = 4`, straight-line `has_c3` hoisted `uint2` loads when `num_groups % 16 == 0`, `4` scalar accumulators, zero `alloca` spills): on Apple10 (`M5 Max`, `E=512, D=768, I=4096, top_k=10`, `3.34 MB/expert`, `16×` batched), lifts `planned_combine` throughput to **`75.7 us/L` warm (`441.6 GB/s`) / `90.8 us/L` cold (`368.2 GB/s` incl. plan; `453.5 GB/s` pure `w1+w2`) at `M = 1`**, **`152.3 us/L` cold (`438.9 GB/s`) at `M = 2`**, **`277.0 us/L` cold (`482.6 GB/s`; `541.7 GB/s` pure `w1+w2`) at `M = 4`**, and **`529.0 us/L` cold (`505.5 GB/s`; `556.6 GB/s` pure `w1+w2`, `w1` cut `506.6 -> 237.6 us`, `2.13×`) at `M = 8`**. `[MEASURED]`
  - `q2_matmul_tile_winners_g64_r1` (`nn_linear_q6_q8.metal`): scanning `128`-row `Q2G64` vocabulary tiles with `4`-row register blocking (`a0..a3`) and `col += 1024` coalesced `uint2` loads (`100%` SIMD lane utilization at `K = 3072`, `4×` fewer `x` reads & `sum_x` ALU ops) cut 3-token draft chain latency to **`2.79 ms/round`** (`0.93 ms/draft`) on Apple10 (`M5 Max`) and **`4.31 ms/round`** (`1.44 ms/draft`) on Apple8 (`M2 Ultra`). `[MEASURED]`

## When Needed (Trigger)
- **Native OCP `MXFP4` (`group_size = 32`) dense or single-matrix MoE (`MoeW13Layout::Single`, `ClampedSquaredRelu`)**:
  - `M = 1`: `mxfp4_matmul_r1{,_bf16}` (`8` output cols/TG) and `moe_gemv_w1_single_mxfp4_r1` + `moe_gemv_w2_mxfp4_r1`.
  - `2 <= M <= 8` (`RowRegime::Skinny`): `mxfp4_matmul_skinny` and `moe_gemv_*_mxfp4_r8` (`moe_gemv_*_mxfp4` up to `M <= 16`).
  - `M >= 9` on Metal 3 (`BaselineMma` / `HalfMma`): `mxfp4_matmul_mma{,_bf16}` (`32 × 64 × 32` Half-MMA) and `{64, 32, 16}` bucketed `moe_gemm_{w1_single,w2}_mxfp4_m{64,32,16}`.
  - `M >= 9` on Apple10+ Metal 4 (`TensorOps`): `mxfp4_matmul_tensor{,_bf16}{,_m32,_m64}` and `{64, 32, 16}` bucketed `moe_gemm_{w1_single,w2}_mxfp4_tensor_m{64,32,16}` (with `FP16` activations gathered via `encode_moe_gather_x_half`).
  - When **NOT** to use `mxfp4_matmul_tensor*`: `M <= 8` (memory-bandwidth bound; `mxfp4_matmul_r1` / `mxfp4_matmul_skinny` avoid `F32 -> F16` staging overhead) or non-32-aligned `in_features`.
- **Rank-`H` Gated DeltaProduct (`dk = 128, dv = 64, H <= 24`)**:
  - `M = 1` decode: `gdp_conv1d_silu_f32` + `gdp_step_f32`.
  - `M >= 2` prefill: `gdp_wy_prefill_f32` (falls back to `gdp_step_f32` when `dk != 128 || dv != 64 || H > 24`).
  - Speculative tree/chain verify (`num_nodes <= 16`): `gdp_step_tree_f32` + zero-sync GPU `gdp_commit_state_f32`.
- **N-stream wide residual & dense `ClampedSquaredRelu`**:
  - Replace separate `write + barrier + read + rmsnorm` dispatches with `wide_residual_write_read_rmsnorm_f32` between sublayers, and use `clamped_squared_relu_f32` in-place on GPU instead of host readback for dense FFN layers.
- **Non-TensorOps (`HalfMma` / Apple8) speculative verify**:
  - Default verify batch width `M <= 8` (`<= 7` proposals) whenever `!device.supports_tensor_matmul()`.

## Data Orchestration & Minimal MSL Pattern

### 1. Apple10+ `MXFP4` Dynamic-Extent DMA + Cold Extreme-`UE8M0` Epilogue (`nn_mxfp4_tensor.metal`)
```metal
// Dynamic extent `(BK, tile_rows)` clamps hardware DMA strictly to `0..tile_rows-1`,
// blocking `0x7E00` NaN-poisoned tail rows from contaminating `acc`.
auto tA0 = tensor(const_cast<device half*>(x) + ulong(m_base) * ulong(p.in_features),
                  dextents<int32_t, 2>(int(MXFP4T_BK), int(tile_rows)),
                  array<int, 2>({1, int(p.in_features)}));

// Normal scales (`115 <= e <= 138`) dequantize into `half w_tile[64 * 32]` (4 KiB);
// extreme scales (`e < 115 || e > 138`, incl. `e == 0`, `254`, `255 -> NaN`) zero-mask
// `w_tile` and evaluate exact FP32 `mxfp4t_scale_f32` in the cold epilogue.
bool row_extreme = (e < 115u || e > 138u);
```

### 2. Register-Tiled `gdp_step_tree_f32` Parent Reuse (`nn_gdp.metal`)
```metal
// Track which node's post-update state sits in `float4 st0..st7` (`-2` none, `-1` root, `>= 0` snap)
// so linear verify chains skip redundant DRAM state reloads across nodes.
int loaded_id = -2;
for (uint node = 0u; node < p.num_nodes; ++node) {
    const int par = p.parent[node];
    if (par != loaded_id) {
        device const float4* src4 = reinterpret_cast<device const float4*>(
            (par < 0) ? (state_buf + ulong(head) * head_state_elems)
                      : (snap_states + ulong(uint(par)) * ulong(p.snap_stride) + ulong(head) * head_state_elems));
        st0 = src4[(r_base + 0u) * 32u + lane]; /* ... st1..st7 ... */
    }
    // apply softplus decay once, then H sequential L2-normed Householder rank-1 updates
    loaded_id = int(node);
}
```

### 3. Hoisted `float4` Wide-Residual Write+Read+RMSNorm (`nn_wide_residual.metal`)
```metal
if (p.num_streams == 3u && (p.hidden_size & 3u) == 0u) {
    // Hoist per-stream keep, gain, and read gates outside the vector loop.
    for (uint i = tid; i < h4; i += 256u) {
        float4 u = has_extra ? (u4[i] + e4[i]) : u4[i];
        float4 ns0 = fma(float4(keep0), s0[i], float4(gain0) * u);
        float4 ns1 = fma(float4(keep1), s1[i], float4(gain1) * u);
        float4 ns2 = fma(float4(keep2), s2[i], float4(gain2) * u);
        s0[i] = ns0; s1[i] = ns1; s2[i] = ns2;
        float4 v = fma(float4(rg0), ns0, fma(float4(rg1), ns1, float4(rg2) * ns2));
        o4[i] = v;
        sum_sq += dot(v, v);
    }
}
```

## Gotchas & Refutations
- **Subnormal `UE8M0` `e == 0` (`2^-127`) FTZ trap**: With default Metal `-ffast-math` flushing denorms to zero, multiplying directly by `2^-127` (`0x00000000` / subnormal) collapses to `0.0f`. Wrap `mxfp4_scale_f32` / `mxfp4t_scale_f32` in `#pragma clang fp reassociate(off) contract(off)` and compute `e == 0` as `(val * as_type<float>(0x00800000u)) * 0.5f` (`val * 2^-126 * 0.5`). `[MEASURED]`
- **Padded `0x7E00` NaN contamination in `matmul2d`**: Using a static `BM` extent in `tensor(...)` reads `0x7E00` NaN-poisoned rows beyond `p.rows`, corrupting valid `0..tile_rows-1` outputs. Always pass exact `dextents<int32_t, 2>(BK, int(tile_rows))` so hardware DMA clamps at `tile_rows`. `[MEASURED]`
- **WY cumulative decay `-Inf - (-Inf) = NaN` trap**: `gdp_log_decay` must clamp at `-104.0f` (`exp(-104) == 0.0f` in FP32) so `g_cum[i] - g_cum[j]` never evaluates `-Inf - (-Inf)` inside `gdp_wy_prefill_f32`. `[MEASURED]`
- **AIR private-memory `alloca` spills**: Indexing register arrays (`float4 st[8]` in `nn_gdp.metal`, or `float acc[8]` in `nn_mxfp4.metal`) with runtime indices triggers private-memory `alloca` stack spills in `xcrun metal -O2 -S -emit-llvm`. Expand into named scalars (`st0..st7`, `a0_0..a1_7`) + `1`/`2`-row fast paths. `[MEASURED]`
- **Deterministic tie-breaking & NaN keys in `dsa_tok_select_topk_i32`**: Replace atomic emit loops with a 2-stage deterministic prefix-scan (`simd_prefix_exclusive_sum`) and map NaN scores in `dsa_f2key` to `0xFF800000u` (`-INFINITY`) so tied keys (`0.0f`) produce bit-identical ascending indices across runs. `[MEASURED]`
- **Apple8 `M = 16` MMA verify cliff (`HalfMma` vs `TensorOps`)**: Letting non-TensorOps (`HalfMma`) speculative verify default to `M = 16` jumps from `22.2 ms` (`M = 1`) to `171.0 ms` (`7.7×`), whereas `M <= 8` stays inside `RowRegime::Skinny` (`mxfp4_matmul_skinny`, `q{6,8}_matmul_skinny`, `moe_gemv_*_r8`). *Re-evaluation trigger*: Apple10+ `TensorOps` (`m16` `matmul2d`) or dedicated `BM = 16` skinny-MMA `mxfp4` schedules on Apple8. `[MEASURED]`
- **Single-tile speculative `L -> L+1` MoE NVMe prefill lookahead (`GENIE_MOE_PREFILL_LOOKAHEAD=1`)**: Tested on Apple M5 Max (`4G`–`Auto` tiers), regressed `-6.3%` to `-28.0%` due to I/O contention against active wave reads; keep default off. *Re-evaluation trigger*: async NVMe queue isolation with zero contention against synchronous `load_batch_sync`. `[MEASURED]`
- **Metal 3.1 lacks `atomic_compare_exchange_strong_explicit`**: `-std=metal3.1` only provides `atomic_compare_exchange_weak_explicit`; use `uint expected = 0u; while (expected == 0u && !atomic_compare_exchange_weak_explicit(abort_layer, &expected, tag, ...)) {}` to latch a non-zero abort tag atomically across TGs without spurious failure loss. `[MEASURED]`
- **`MXFP4` E2M1 dequantization LUT (`MXFP4_E2M1_F32[nib]`) vs `simd_shuffle(lut_reg, nib)`**: Keep direct constant LUT table indexing inside `mxfp4_unpack8_f32_shuf`; `simd_shuffle`-based nibble decode was measured `2.25×` slower on Apple8 (`4.0 -> 8.99 ms` across `28` MoE layers due to `simdgroup` crossbar overhead). *Re-evaluation trigger*: future GPU families with dedicated 4-bit LUT/permute instructions. `[MEASURED]`
- **Multi-row `float acc[4][4]` else-branch in small-M MoE GEMV (`_r4` / `_r8`)**: At `M = 4` with `E = 512, top_k = 10`, `~94%` of active experts receive `cnt == 1`; keeping a `float acc[4][4]` fallback branch in the same kernel function causes VGPR spilling across 100% of threadgroups (measured `12.03 -> 6.51 ms` on Apple8 when replaced by a `4`-accumulator `for (r in 0..cnt)` loop). *Re-evaluation trigger*: dense MoE workloads with `E <= 16` where average `cnt >= 3` justifies a dedicated multi-row kernel. `[MEASURED]`
- **Global `F_GLOBAL_NOCACHE` (`set_nocache_hint`) on streamed MXFP4 shards when `B_ubc_reserve` is active**: Disabling XNU UBC on streamed shards regressed cold decode `4–10×` on Apple10 (`33.9 -> 6.44 tok/s` `M=1` baseline; `11.13 -> 1.15 tok/s` `M=4` streamed MTP) because adjacent experts in the same 16 KiB OS page lost page-cache reuse. Keep UBC enabled once `B_ubc_reserve` protects `vm_page_filecache_min`, and register `BoundedStreamed` native `MTLBuffer` pools once in `MTLResidencySet` at init (when `vm_pressure_level == 1`) to eliminate per-CB IOGPU re-wiring across both cold multi-CB streaming and warm 1-CB optimistic decode. *Re-evaluation trigger*: `<= 32 GiB` hosts where active UBC cannot hold `>= 1 GiB` without triggering `vm_pressure_level >= 2`. `[MEASURED]`
- **Equal `visit_weight = 1` for single-layer sequential draft MoE (`mtp.layers.0`) under streamed budgets**: Under `50%` streamed slots, an equal `visit_weight = 1` gives the draft MoE layer only `50%` residency even though it executes `depth = 3` sequential steps (`30` expert lookups) per trunk verify round, triggering `1.3–1.8` aborts/round (`propose_ms = 8.25–11.05 ms`). Weighting the draft MoE layer by `visit_weight = depth` prioritizes `100%` residency (`1.59 GiB`), cutting draft aborts to `0` and `propose_ms` to `2.79 ms/round` on Apple10 (`4.31 ms/round` on Apple8). *Re-evaluation trigger*: multi-layer drafters where full draft residency exceeds `15%` of total expert pool budget. `[MEASURED]`
- **Raising 1-CB optimistic miss resume cap (`misses_in_step < 1` -> `L / 4`) on streamed 28-layer `E = 512` MoE**: Tested on Apple M5 Max (`64 GiB`, `68–72%` streamed slots, 2-matrix GGML `IQ3_XXS`); raising `can_resume_1cb` from `1` to `7` regressed warm decode `-49%` (`59.27 -> 29.93 tok/s`) because each mid-trunk abort still drains all remaining predicated kernels on the GPU and serializes `pread` instead of overlapping I/O behind Attention + Shared FFN via Stage A/B/C. Keep `misses_in_step < 1`; when `B_ubc_reserve` protects XNU UBC on `> 32 GiB` hosts (`vm_pressure_level == 1`), keeping UBC enabled on `PreadTransport` streamed GGML shards cuts warm TTFT `-16%..-20%` (`169.7 -> 135.4 ms`) and lifts decode to `60.2 tok/s` (`64.8 tok/s` with hybrid `DFlash2`). *Re-evaluation trigger*: hardware indirect command buffers that stop dispatch on `abort_layer != 0` without draining trailing predicated layers. `[MEASURED]`

## Verification & Provenance
- `make verify && make verify negative-control` (`mxfp4_linear_moe`: `30` cases, `gdp_wide_residual_dsa_mqa`: `32` cases; `39/39` suites PASS + negative-control rejections under `MTL_DEBUG_LAYER=1`). `[MEASURED]`
- `MTL_DEBUG_LAYER=1 cargo test --release -p metal --lib -- --test-threads=1` (`378 passed, 0 failed`, including `mxfp4_single_matrix_multi_wave_matches_full_resident_bit_exact` and `clamped_squared_relu_f32_gpu_matches_fp64_reference`). `[MEASURED]`
- `xcrun metal -std=metal3.1 -mmacosx-version-min=14.0 -ffast-math -Wno-c++17-extensions -O2 -S -emit-llvm`: confirmed `0` private-memory `alloca` spills in `nn_mxfp4.metal` and `nn_gdp.metal`. `[MEASURED]`
- Hardware verified on: `Apple M5 Max (40c, apple10, Metal 4)` and `Apple M2 Ultra (76c, apple8, Metal 4)`.
