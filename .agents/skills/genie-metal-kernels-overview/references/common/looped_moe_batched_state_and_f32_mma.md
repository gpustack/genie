# Narrow FP32-Input `simdgroup_float8x8` BF16 GEMM, Stacked Sibling `Q6G64` Views & Multi-Lane State/Attention Fusion

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Eliminate non-MoE prefill and multi-lane decode/verify bottlenecks in deep looped sparse architectures (`48` virtual visits over shared weights, narrow FP32-sensitive BF16 projections, sibling `Q6G64` attention projections, depth-wise residual attention mixing, 4-tap causal `ShortConv`, and hybrid SWA/global relative-position attention) across `apple7`–`apple10+`.

## Hardware Fact & Roofline
1. **Narrow BF16 Projections with Mandatory FP32 Activation Precision (`N in {24, 32, 64, 128}, K in {2304, 4608}`)**:
   - Loop controllers (`[64, 4608]`, `[2304, 64]`), top-k router gates (`[128, 2304]`), attention sink projections (`[24, 2304]`), and dynamic conv kernel generators (`[32, 2304]`) require full 23-bit FP32 input mantissas (`FP16` input truncation shifts top-8 expert routing decisions across `48` recurrent visits).
   - Apple's `simdgroup_matrix<float, 8, 8>` hardware MMA (`apple7`–`apple10+`) natively accepts `FP32` activation tiles (`[BM, BK]`) multiplied by upcast `BF16 -> FP32` weight tiles (`[BN, BK]`), preserving exact `FP32` inputs while replacing `O(M · N · K)` scalar inner loops.
   - Because `N` is narrow (`24..128`), a `32 × 32 × 16` tile emits only `ceil(N / 32) = 1..4` column tiles; at `M = 64` (`8` lanes × `8` verify tokens), `32 × 32` launches only `2..8` threadgroups across `40`–`76` GPU cores (`80–95%` core under-utilization). Shrinking `(BM, BN)` to **`16 × 16`** while doubling `BK` to **`32`** (`bf16_matmul_f32_mma`, `4` simdgroups = `128` threads, `4.5 KiB` TG SRAM = `sA[16][36]` `float` + `sB[16][36]` `ushort`, `1` `float4` + `1` `ushort4` load per thread) **quadruples threadgroup count** and **halves barrier frequency**. `[INFERRED]` + `[MEASURED]`
2. **`[MEASURED]` Apple M5 Max (`40c`, `apple10 / metal4`, `48` virtual visits, `D = 2304, I = 1152, E = 128, top_k = 8`, single-command-buffer GPU hardware timestamps)**:

| Mechanism / Phase (`48` visits) | Baseline Kernel(s) | Optimized Kernel(s) | `M = 1` Decode | `8×` Decode (`M = 8`) | `8×` Verify (`8 × 8`, `M = 64`) | `T = 512` Prefill Chunk |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Narrow BF16 Linear (`208`–`400` disps)** | `bf16_matmul_row_f32` (`256t` split-K) | `bf16_matmul_f32_mma` (`16×16×32`, `M > 16`) | `1.08 ms` (kept `_row`) | `3.99 ms` (kept `_row`) | `15.76 → 13.39 ms` (`32×32` was `29.68 ms`) | **`96.75 → 17.20 ms` (`5.63×`)** |
| **Low-Rank `R = 64` Mix (`96` disps)** | `loop_controller_mix_bf16` / `apply_f32` | `_bf16_r1` / `_mma_r8` (`8×32×16`) / `_mma` (`32×32×16`) | **`0.75 → 0.45 ms` (`1.67×`)** | **`1.18 → 0.71 ms` (`1.66×`)** | `1.44 ms` (`-96` `up` GEMMs) | `4.68 ms` (`-192` `up` GEMMs) |
| **Stacked Sibling `Q6G64` (`[8576, 2304]`)** | `5` separate `Q6G64` disps (`288` disps) | `1` stacked view (`152` disps) + `split_rows_5way_f32` | **`3.04 → 2.53 ms` (`1.20×`)** | **`3.91 → 3.40 ms` (`1.15×`)** | **`17.81 → 10.62 ms` (`1.68×`)** | **`34.97 → 30.58 ms` (`1.14×`)** |
| **Multi-Lane `ShortConv` + `KV` Ring (`1..8` lanes)** | Per-lane `shortconv_f32` + `update_ring` + `swa_ring` | `shortconv_batched_f32` + `kv_prep_cache_batched_bf16` | **`1.27 → 1.08 ms`** (`-48` disps) | **`5.75 → 1.10 ms` (`5.23×`, `-1,728` disps)** | **`13.27 → 1.89 ms` (`7.02×`, `-3,264` disps)** | `6.74 → 6.32 ms` (`shortconv_residual_f32`) |
| **Multi-Lane RelPos Split-KV (`1..8` lanes)** | `8 ×` per-lane `gqa_split` + `reduce` (`768` disps) | `attn_relpos_bf16_kv_gqa_split_b8` (`96` disps) | `2.14 ms` (`1` lane) | **`12.08 → 3.28 ms` (`3.68×`)** | **`17.66 → 9.91 ms` (`1.78×`)** | `15.55 ms` (`tensor_hd128`) |
| **Depth `AttnRes` (`n_states = 1..15`, `120` calls)** | `1` TG/row `attn_res_mix_f32` (`1–8` TGs at `M <= 8`) | Adaptive `attn_res_mix_f32` + 2-pass `scores` + `combine` | **`1.68 → 1.52 ms`** | **`1.66 → 1.48 ms`** | **`2.06 → 1.93 ms`** | **`7.46 → 7.06 ms`** |
| **Grouped `Q4G64` `w13` `c8` Unpack (`K = 2304`)** | `c16` (`144` chunks = `4.5` waves, `50%` wave-5 idle) | `moeg_q4_unpack8_u1` (`c8` = `288 = 9 × 32`, `0%` idle) | **`2.70 → 2.53 ms`** | **`9.00 → 8.28 ms`** | — (uses TensorOps GEMM) | — |

   - Across `T = 4191` (`2048`-suite prefill), replacing scalar `bf16_matmul_row_f32` with `16 × 16 × 32` `bf16_matmul_f32_mma` cuts narrow-BF16 projection time from **`793.63 → 152.50 ms` (`5.20×`, `-641.1 ms` GPU time)** and total prefill GPU span from **`2,995.52 → 2,001.95 ms` (`1.50×`)**. `[MEASURED]`
   - Across `8×` multi-lane decode (`M = 8`) and `8×` speculative verify (`M = 64`), multi-lane fusion cuts per-step kernel dispatches from **`4,068 → 1,574`** (`-61.3%`) and **`6,281 → 1,977`** (`-68.5%`), reducing GPU step latency from **`40.31 → 29.51 ms` (`1.37×`)** and **`96.55 → 73.92 ms` (`1.31×`)**. `[MEASURED]`
3. **Dual-Pool Zero-Copy Paged RelPos Attention (`page_size = 32`, `Bf16`), O(1) SWA Reclamation & `1024`-Row Cold Sparse-MoE Prefill (`48` visits = `8` global + `40` SWA-`1024`, `E = 128, top_k = 8`)**:
   - Replacing per-session contiguous KV allocations and `140–360 MiB` host-heap KV snapshot copies with two layer-major `KvPagePool`s (`global_kv_pool` over `8` global visits = `1.0 MiB/page`; `local_kv_pool` over `40` SWA-`1024` visits = `5.0 MiB/page`) + `Arc<PhysicalPage>` Radix sharing + compact exact-FP32 `ShortConv` lag sidecars (`< 3.75 MiB`) eliminates all KV copies on checkpoint/restore and bounds live SWA memory per active lane to `sliding_window + spec_capacity = 34` pages (`O(1)` in context length). `[INFERRED]` + `[MEASURED]`
   - **Paged RelPos kernel family (`nn_loop_ops.metal`, `nn_attn_relpos_prefill.metal`, `nn_linear_tensor.metal`)**:
     - `kv_prep_paged_batched_bf16`: fused per-lane `ShortConv` / RMSNorm + `Bf16` KV write into `(pool, page_tables[lane * max_pages + logical_page - base_page])` with copy-on-write on shared tail pages.
     - `attn_relpos_paged_{bf16_kv, bf16_kv_gqa_split, bf16_kv_gqa_split_b8, mma_hd128, mma_gqa_bq8_b8_hd128, tensor_hd128}`: indirect page-table gather `(t / 32) - base_page -> phys_slot` preserving exact FP32 relative-position bias `R @ a_{t - q_abs}` and sink-logit online softmax across decode, `8×` verify, `simdgroup_float8x8` portable prefill, and Apple10 `mpp::tensor_ops` prefill.
   - **Zero-split intra-chunk `ShortConv` staging + `LogitMode::LastRowPerLane` + `1024`-row cold MoE chunks**:
     - Copying only the `3`-row causal `ShortConv` lag window at `rel_d` inside the forward command buffer (`encode_copy_f32`) allows recording periodic `256`-token Radix checkpoints **without splitting** a `1024`-row MoE prefill pass into smaller sub-batches (`64` tokens/expert average across `128` `top-8` experts vs `32` at `512` rows, feeding `m64`/`m128` bucketed MoE GEMM tiles while cutting weight streaming passes in half), and evaluating `lm_head` only on the final token per lane (`LogitMode::LastRowPerLane`) eliminates `[1024, V]` unembedding waste.
     - **`[MEASURED]` end-to-end impact on `40c` `apple10 / metal4` (`48` visits, `D = 2304, I = 1152, E = 128, top_k = 8, Q4G64`, `V = 200,058`)**:
       - **Peak RSS**: **`21.53 → 16.02 GiB` (`-5.51 GiB`)** baseline; **`22.36 → 17.56 GiB` (`-4.80 GiB`)** `+dflash2`.
       - **Cold Prefill**: `512`-suite **`2,172.8 → 2,759.8 tok/s` (`+27.0%`)**; `2048`-suite **`2,266.4 → 2,979.1 tok/s` (`+31.4%`)** baseline and **`2,220.8 → 2,740.8 tok/s` (`+23.4%`)** `+dflash2`.
       - **Multi-Turn Radix Reuse (`1× / 8×`)**: `0%`: **`3,030.8 / 2,950.4 tok/s`** (`+25.0% / +19.7%`); `20%`: **`3,604.9 / 3,611.5 tok/s`** (`+38.9% / +35.8%`); `50%`: **`5,059.0 / 5,129.0 tok/s`** (`+42.0% / +34.6%`); `80%`: **`10,131.5 / 11,247.5 tok/s`** (`+45.2% / +54.0%`, `8×` wall `5.5 s → 3.6 s`).
       - **Concurrent Decode (`+dflash2`)**: `1×: 122.88 tok/s` (`1.70×`), `2×: 136.05 tok/s` (`+15.7%`), `4×: 213.96 tok/s` (`+15.1%`), `8×: 313.11 tok/s` (`+9.6%`), `100.0%` greedy parity.
   - **Fused MoE Top-K Combine + 4-Tap `ShortConv` (`moe_combine_shortconv_batched_bf16`), 3-Way Batched `R = 64` TensorOps Loop Controllers & Dual-Pool `Int8` Paged RelPos Attention (`40c` `apple10 / metal4`, `48` visits, `D = 2048, I = 1024, E = 128, top_k = 8`)**:
     - Fusing weighted `BF16` expert combine directly into causal/tree 4-tap `ShortConv` + residual add (`moe_combine_shortconv_batched_bf16`, `0.58–0.66 ms/step` across `48` visits) eliminates `48` `[T, D]` intermediate buffer round-trips per step. `[MEASURED]`
     - Stacking 3 sibling `R = 64` loop controllers (`[attn, k, v]`) into `loop_rms_concat_batched_f16` + `loop_down_bf16_f16a_batched_{row_f16out, f16out_tensor_m16, f16out_tensor}` + `loop_controller_mix_bf16_f16a_batched_tensor{,_m16}` runs all `48` 3-way controller blocks in `0.53–0.68 ms/step` (`mix`) + `0.92–1.29 ms/step` (`down`), lifting `512`-token cold prefill (`+dflash2`) to **`3,409.7 tok/s`** (`Bf16`) and **`3,645.7 tok/s`** (`Int8` KV + `W4A8`). `[MEASURED]`
     - Dual-pool `KvFormat::Int8` (`kv_prep_paged_batched_int8` + `attn_relpos_paged_{int8_kv_gqa_split, int8_kv_gqa_split_b8, tree_int8_kv_gqa_split_b8, mma_int8_hd128, tensor_int8_hd128, tensor_gqa2_int8_hd128, tensor_gqa_int8_hd128}`) stores symmetric per-head `(k_scale, v_scale)` `float2` pairs at page tail offsets (`2 * page_size * H_kv * D_h`) and pre-scales `vv * v_scale` once per key load instead of per accumulator multiply, halving KV DRAM traffic while keeping `100.0%` greedy parity. `[MEASURED]`
   - **Single-Pass 4-Simdgroup Paged RelPos Attention (`attn_relpos_paged_bf16_kv_sg4_hd128`), Zero-Spill `attn_res_mix_bf16_f32`, & `2112`-Row Cold Sparse-MoE Prefill (`40c` `apple10 / metal4`, `48` visits, `D = 2304, I = 1152, E = 128, top_k = 8, Q4/Q6/Q8G64`)**:
     - Launching `1` Q-head/TG × `4` simdgroups (`128` threads = `24 × 4 = 96` warps) with `2 KiB` TG SRAM online-softmax reduction (`attn_relpos_paged_bf16_kv_sg4_hd128`) strictly when `num_queries <= 8 && max_visible <= 256` eliminates the second `attn_relpos_bf16_kv_reduce` kernel + partial DRAM round-trip, cutting short-context RelPos attention **`1.357 → 0.947 ms` (`-30.2%`)** at `M = 1` and **`1.461 → 0.952 ms` (`-34.8%`)** at `M = 4` verify. `[MEASURED]`
     - Removing runtime-indexed `ushort4[8][3]` / `float4[3]` / `float[9]` thread-local arrays in `attn_res_mix_bf16_f32` (replacing with scalar registers + TG-SRAM pre-multiplied `w_eff`) and fusing local `rmsnorm` at `batch <= 16` cuts `attn_res_mix_bf16_f32` **`0.969 → 0.929 ms`** and `rmsnorm` **`0.253 → 0.200 ms` (`-21%`)**. `[MEASURED]`
     - Raising uncontended cold sparse-MoE prefill chunks from `1088 → 2112` rows (`PREFILL_COLD_BLOCK_ROWS = 2112`) halves MoE weight streaming passes on `~4,191`-token prompts (`4 → 2` passes) and feeds `m128` TensorOps tiles; combined with `2`-row/SG `q{6,8}_matmul_row`, `HAZARD_TRACKING_MODE_UNTRACKED` zero-copy readonly weights, and `OpenBuffer::bind_pipeline` dedup, end-to-end HTTP performance on `40c` `apple10` (`bf16` KV / `bf16` act, `100.0%` greedy parity) improves to:
       - `1×` plain decode: **`78.05 → 85.25 tok/s` (`+9.2%`)**; `1×` `+dflash2` (`BF16` drafter): **`128.28 → 146.18 tok/s` (`+14.0%`, `1.72×`)**; `2× / 4×` `+dflash2`: **`166.63 / 267.28 → 176.02 / 281.72 tok/s` (`+5.5%`)**. `[MEASURED]`
       - `2048`-suite cold prefill: **`3,270.6 → 3,398.9 tok/s`** (`bf16`), **`3,175.4 → 3,401.3 tok/s` (`+7.1%`)** (`bf16 +dflash2`), and **`3,437.5 → 3,521.4 tok/s`** (`int8` W4A8; `8× +dflash2` **`417.00 → 446.27 tok/s`, `+7.0%`**). `[MEASURED]`

## When Needed (Trigger)
- **`bf16_matmul_f32_mma` (`16 × 16 × 32` `simdgroup_float8x8`)**:
  - Use when `A_dtype == F32` (cannot truncate activations to `FP16`/`BF16`), `W_dtype == BF16`, **`M > 16`**, and **`ceil(N / 16) * ceil(M / 16) >= 16`**.
  - **Do NOT use** at `M <= 16` when `N <= 128`: keep intra-TG split-K `bf16_matmul_row_f32` (`N` threadgroups × `256` threads), which saturates all GPU cores on narrow `N` (`3.99 ms` at `M = 8`).
- **Low-Rank `R = 64` Fused Epilogue (`loop_controller_mix_bf16_{r1,mma_r8,mma}`)**:
  - Use whenever an architecture projects `s ∈ R^{M × R}` (`R <= 64`, `R % 8 == 0`) through `W_up ∈ BF16^{D × R}` (`D >= 1024`) followed immediately by an elementwise recurrence (`sigmoid(u + b) ⊙ state + (1 - sigmoid(u + b)) ⊙ h`):
    - `M == 1`: `loop_controller_mix_bf16_r1` (`8` rows/simdgroup, `4` lanes/row reading `16` `BF16` weights = `2 × ushort4` = `128 B`/simdgroup, `2`-step `simd_shuffle_xor` reduction, zero TG SRAM).
    - `2 <= M <= 16`: `loop_controller_mix_bf16_mma_r8` (`8 × 32 × 16` `simdgroup_float8x8`; because `D = 2304` yields `72` TGs, `BM = 8` saturates all cores with zero row padding at `M = 8`).
    - `M > 16`: `loop_controller_mix_bf16_mma` (`32 × 32 × 16` `simdgroup_float8x8`).
- **Zero-VRAM Stacked Sibling `QxG64` Projections (`Buffer::byte_slice` + `split_rows_5way_f32`)**:
  - When multiple narrow row-major `QxG64` projections (`wr = 384`, `wk = 1024`, `wv = 1024`) share one normalized input `x`, pack them into one contiguous buffer (`[8576, 2304]`), expose individual `Buffer::byte_slice` sub-views (`0 B` duplicate VRAM), dispatch one combined GEMV/GEMM, use **zero-copy output views at `M == 1`**, and launch one `float4` de-interleave (`split_rows_5way_f32`) for `M >= 2`.
- **Multi-Lane Batched State & RelPos Attention (`1..=8` concurrent lanes)**:
  - Pass per-lane ring slots and sequence lengths in a compact `constant uint4* lane_meta` array (`<= 128 B`, bound in its own `setBytes` slot) to fuse `1..=8` lanes into a single dispatch for `shortconv_batched_f32` (preloading the 3-tap causal lag history into registers and committing the updated ring state on exit), `kv_prep_cache_batched_bf16`, `kv_cache_update_batched_bf16`, and `attn_relpos_bf16_kv_gqa_split_b8`.
  - Switch from `attn_relpos_bf16_kv_gqa_split_b8` (`1` SG/split) to `attn_relpos_mma_gqa_bq8_b8_hd128` (`4` SGs = `128` threads sharing `[32, 128]` K/V across `GQA × 8` query rows via `simdgroup_float8x8`) **only** when `max_lane_visible >= 1024` (where KV exceeds L2/SLC residency) or on non-TensorOps families (`apple7`–`apple9`) for short `16 <= M <= 64` prefill.

## Data Orchestration & Minimal MSL Pattern
```metal
// 16x16x32 FP32-input BF16-weight simdgroup_float8x8 GEMM (`bf16_matmul_f32_mma`):
// 128 threads (4 SGs in a 2x2 grid of 8x8 tiles); 4.5 KiB TG SRAM (stride 36 avoids bank conflicts).
threadgroup float  sA[16][36];
threadgroup ushort sB[16][36];
uint sg_m = (sg_id >> 1u) * 8u, sg_n = (sg_id & 1u) * 8u;
uint load_rc = tid >> 3u;           // 0..15 row within 16-row/16-col tile
uint load_k4 = (tid & 7u) * 4u;     // 0..28 (1 float4 + 1 ushort4 per thread covers BK=32)

simdgroup_float8x8 acc(0.0f);
for (uint k0 = 0u; k0 < K; k0 += 32u) {
    float4  a4 = (r_a < M && k0 + load_k4 + 3u < K) ? *reinterpret_cast<device const float4*>(x + r_a * K + k0 + load_k4) : float4(0.0f);
    ushort4 b4 = (c_b < N && k0 + load_k4 + 3u < K) ? *reinterpret_cast<device const ushort4*>(w + c_b * K + k0 + load_k4) : ushort4(0u);
    sA[load_rc][load_k4 + 0u] = a4.x; /* ... a4.yzw ... */
    sB[load_rc][load_k4 + 0u] = b4.x; /* ... b4.yzw ... */
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_float8x8 mA, mB;
        simdgroup_load(mA, &sA[sg_m][ks], 36ul, ulong2(0, 0), false);
        // Upcast 2 elements per lane from sB[sg_n..sg_n+8][ks..ks+8] into mB.thread_elements(),
        // then issue hardware 8x8x8 FP32 MMA:
        simdgroup_multiply_accumulate(acc, mA, mB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
```

## Gotchas & Refutations
- **Refuted — `8 × 32 × 32` `simdgroup_float8x8` MMA at `M = 8` on Narrow `N <= 128` (`N in {24, 32, 64, 128}`)**:
  - Launching `(ceil(N / 32), ceil(8 / 8)) = 1..4` threadgroups leaves `90–97.5%` of a 40-core M5 Max GPU completely idle, **regressing** `208` dispatches at `M = 8` from **`3.99 ms`** (`bf16_matmul_row_f32`, which launches `N = 24..128` 256-thread split-K threadgroups) to **`16.56 ms` (`4.15×` slower)**. Conversely, on **wide** `D = 2304` (`loop_controller_mix_bf16_mma_r8`, `72` TGs), `8 × 32 × 16` saturates all cores and speeds up **`1.18 → 0.71 ms` (`1.66×`)**. Gate `bf16_matmul_f32_mma` strictly on `M > 16 && grid_tgs >= 16`. `[MEASURED]`
- **Refuted — `16`-bit `ushort` `c4` Sub-Chunking on `Q4G64` `w2` (`K = 1152`) vs `32`-bit `uint` `c8` on `w13` (`K = 2304`)**:
  - In `moe_gemv_w13_situ_q4_{m1,m8}` (`K = 2304`), `c16` (`2304 / 16 = 144 = 4.5 × 32`) wastes `50%` of lanes on wave 5; switching to `c8` (`1` `uint` = `8` nibbles/lane, `2304 / 8 = 288 = 9 × 32`, `0%` tail-lane idle waste) speeds up `m1` (`2.70 → 2.53 ms`) and `m8` (`9.00 → 8.28 ms`).
  - Applying `c4` (`1` `ushort` = `4` nibbles/lane, `1152 / 4 = 288 = 9 × 32`) to `w2` (`K = 1152`, where `c16` already divides `1152 / 16 = 72` into `3` waves) triples loop iterations (`3 → 9`) with narrow 16-bit L1 loads and **regresses** `m1` (`1.44 → 1.69 ms`) and `m8` (`7.43 → 8.17 ms`). Keep `c16` (`uint2` 64-bit loads) on `K = 1152`. `[MEASURED]`
- **Refuted — Unconditional Per-Simdgroup Depth-State Assignment in `attn_res_mix_f32` When `n_states < 8`**:
  - Assigning one depth state per simdgroup (`for (s = sg; s < n_states; s += 8)`) leaves `8 - n_states` simdgroups (`62–87.5%` of threads) idle on early blocks (`n_states = 1..3`), regressing early calls in `M = 1` decode (`~0.9 → 1.85 ms`) and `M = 512` prefill (`7.46 → 7.98 ms`). Use 256-thread cooperative reduction when `n_states < num_sg`, zero-barrier per-simdgroup dot products when `n_states >= num_sg`, and a 2-pass multi-core split (`attn_res_scores_f32` across `(n_states, rows)` TGs + `attn_res_combine_f32` across `(ceil(D / 512), rows)` TGs) when `rows <= 16 && n_states >= 2`. `[MEASURED]`
- **Refuted — Using `64`-TG `attn_relpos_mma_gqa_bq8_b8_hd128` for Short-Context Multi-Lane Verify (`seq_len < 1024`)**:
  - At `8` lanes × `8` queries (`M = 64`, `seq_len ≈ 280`, total KV across `8` lanes `≈ 9 MB << 48 MB` SLC), `64`-TG `mma_gqa_bq8_b8_hd128` suffers `40 + 24` core wave quantization plus `~40` TG barriers (`15.56 ms`), losing to zero-barrier `attn_relpos_bf16_kv_gqa_split_b8` (`1,024` 1-SG TGs streaming from L2/SLC in **`9.91 ms`**, **`1.57×` faster**). Reserve `mma_gqa_bq8_b8_hd128` for `max_lane_visible >= 1024` and non-TensorOps `16 <= M <= 64` prefill. `[MEASURED]`
- **Gotcha — Metal `setBytes` 128-Byte Inline Constant Slot Limit**:
  - Embedding `[uint4; 8]` (`128 B`) per-lane metadata inside a kernel's scalar parameter struct pushes the struct to `160–176 B`, exceeding Genie's `128 B` wide inline constant slot ceiling (`Encoder::set_bytes` panic). Always pass scalar header params in buffer slot `N` and `constant uint4* lane_meta` (`8 × 16 B = 128 B`) in a separate inline slot `N + 1`. `[MEASURED]`
- **Gotcha — Holding Radix `PrefixLease` Locks Across Multi-Turn Generation Blocks O(1) SWA Reclamation**:
  - Once a session clones `Arc<PhysicalPage>` handles into its own page table, holding a `PrefixLease` (`lock_ref > 0`) on the matched Radix leaf prevents `evict_fraction` from reclaiming expired Turn-1 SWA pages during `8×` Turn-2 fan-out (`KV page pool exhausted`). Rely directly on `Arc<PhysicalPage>` reference counting (no long-lived tree lease) so `evict_fraction` can drop unused Radix leaves while active sessions keep their live window pages pinned safely. `[MEASURED]`
- **Gotcha — `Tree::insert` Initializes `last_access = 0` Before Post-Insert `gc(now_ms)`**:
  - Calling `PrefixCache::gc(now_ms)` immediately after `PrefixCache::insert(...)` without touching the newly inserted path stamps `last_access = 0` on the new leaf, causing `gc` to treat it as the coldest leaf (and immediately TTL-evict 100% of new checkpoints once `now_ms > ttl_ms`!). Always touch the inserted `[0..depth)` path at `now_ms` and drop temporary `Restore`/`Vec<PageRef>` handles before invoking `gc(now_ms)`. `[MEASURED]`
- **Gotcha — Scope Mixed `bf16_f16a_matmul_tensor_f16` strictly to `M > 32 && N <= 128 && K > 128` and Keep Dense `Bf16` MoE on Exact FP32**:
  - Gating FP16-input `bf16_f16a_matmul_tensor_f16` on `N <= 128 || K <= 128` accidentally routes wide output projections with tiny `K` (`K = 64`) or dense `Bf16` MoE layers onto FP16 mantissa truncation across `48` recurrent visits, drifting greedy argmax at `M >= 16`.
  - Furthermore, at `M <= 32` (`2×` and `4×` speculative verify), `bf16_f16a_matmul_tensor_m64` (`1` simdgroup/TG) launches only `ceil(N / 32) * ceil(M / 16) = 2..8` simdgroups across a 40-core M5 Max (`5–20%` core utilization, **`33.4 us/dispatch`** on `[28, 128]`), losing **`4.6×`** to `bf16_matmul_row_f32` (**`7.3 us/dispatch`**). Gate `bf16_f16a_matmul_tensor_f16` strictly on `M > 32 && out_features <= 128 && in_features > 128`. `[MEASURED]`
- **Refuted — 2-Pass `attn_res_scores_bf16_f32` + `attn_res_combine_bf16_f32` When `num_blocks < 4` or `M > 16`**:
  - Splitting small depth-state mixes (`M = 2..8, num_blocks = 2..3`, `< 100 KiB` resident in L1/SLC) or medium batches (`M = 17..39`) into two kernel launches adds `~6 us` of dispatch + barrier overhead per call (`11.8 us/call` across `81` calls = `0.96 ms/step`). Restrict the 2-pass split strictly to `M <= 16 && num_blocks >= 4`. `[MEASURED]`
- **Refuted — Halving `Int8` Split-KV `want_splits` (`192/24` vs `384/48`)**:
  - Cutting `Int8` Split-KV target threadgroups in half (`192` vs `384` at `M = 1`; `384` vs `768` batched) starves 40-core GPUs on `2K–4K` contexts (`3,429 → 2,841 tok/s`). Keep `384/48` and `768/16` split targets across both `Bf16` and `Int8` KV pools. `[MEASURED]`
- **Refuted — `attn_relpos_paged_bf16_kv_sg4_hd128` (`1` Q-head/TG) Above `max_visible = 256` Under `GQA >= 3`**:
  - Extending `attn_relpos_paged_bf16_kv_sg4_hd128` to `max_visible = 1024` forces each Q-head threadgroup to re-read K/V `n_rep = 3×` across `1024` keys, **regressing** `2K`-context attention from **`2.15 → 4.12 ms`** vs GQA-shared Split-KV (`gqa_split + reduce`). Strictly gate `sg4_hd128` to `num_queries <= 8 && max_visible <= 256` where K/V remains L2-resident and `sg4_hd128` wins `-30%` to `-35%`; for `2 <= num_queries <= 16 && max_visible > 256` on `apple10 / metal4`, route to direct-DMA `bfloat` `attn_relpos_paged_{tree_,}tensor_gqa_split_hd128` (`-32.4%`, `2.584 → 1.746 ms`; see `references/apple10/metal4_tensor_ops_fp16.md`). *Re-evaluation trigger*: architectures with `GQA = 1` (MHA) or next-gen GPUs with much larger per-core L2 caches. `[MEASURED]`
- **Refuted — `simdgroup_half8x8` TG-Staged Split-KV GQA Attention (`bq8_split`) at `W = 8, seq ≈ 960`**:
  - Staging `32 × 128` BF16→FP16 K/V in `10.5 KiB` TG SRAM with `3` TG barriers/tile and `1` idle simdgroup (`GQA = 3`) regressed **`2.584 → 2.955 ms` (`+0.371 ms`)** on M5 Max because `3.93 MB/visit << 48 MB` SLC makes zero-barrier SLC reads cheaper than TG-SRAM staging + barriers + BF16→FP16 casts. *Re-evaluation trigger*: single-lane verify contexts (`seq >= 4096`) exceeding SLC capacity, or non-TensorOps families (`apple7`–`apple9`) without direct-DMA `bfloat` `matmul2d`. `[MEASURED]`

## Verification & Provenance
- `cargo test -p metal --lib nn::loop_ops::tests` & `nn::relpos_prefill::tests` — **PASS** against FP64 CPU reference + negative control (`bf16_matmul_f32_mma` `max_abs <= 1e-4`, `loop_controller_mix_bf16_{r1,mma_r8,mma}` `max_abs <= 1e-4`, multi-lane `shortconv_batched_f32` + `kv_prep_paged_batched_bf16` + `attn_relpos_paged_{bf16_kv,bf16_kv_gqa_split,bf16_kv_gqa_split_b8,mma_hd128,mma_gqa_bq8_b8_hd128,tensor_hd128}` `max_abs <= 2.5e-2`).
- `cargo test --release -p metal --lib` (`nn::loop_ops::tests` + `nn::relpos_prefill::tests`), end-to-end zero-copy paged KV + copy-on-write + O(1) SWA reclamation + multi-lane Roofline gating device suites (`34/34 PASS`), and `make verify` (`15/15` suites `PASS` + negative control rejected) on `40c` `apple10 / metal4`.
