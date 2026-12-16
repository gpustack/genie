# Narrow FP32-Input `simdgroup_float8x8` BF16 GEMM, Low-Rank Loop Mix & Stacked Sibling Views

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Eliminate non-MoE linear projection and depth-mixing bottlenecks in deep recurrent/looped architectures (`48` virtual visits over shared weights, narrow FP32-sensitive BF16 projections, low-rank `R = 64` loop controllers, stacked sibling `Q6G64` attention projections, and depth-wise `AttnRes` mixing) across `apple7`–`apple10+`.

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
| **Depth `AttnRes` (`n_states = 1..15`, `120` calls)** | `1` TG/row `attn_res_mix_f32` (`1–8` TGs at `M <= 8`) | Adaptive `attn_res_mix_f32` + 2-pass `scores` + `combine` | **`1.68 → 1.52 ms`** | **`1.66 → 1.48 ms`** | **`2.06 → 1.93 ms`** | **`7.46 → 7.06 ms`** |

   - Across `T = 4191` (`2048`-suite prefill), replacing scalar `bf16_matmul_row_f32` with `16 × 16 × 32` `bf16_matmul_f32_mma` cuts narrow-BF16 projection time from **`793.63 → 152.50 ms` (`5.20×`, `-641.1 ms` GPU time)** and total prefill GPU span from **`2,995.52 → 2,001.95 ms` (`1.50×`)**. `[MEASURED]`
   - **3-Way Batched `R = 64` TensorOps Loop Controllers** (`40c` `apple10 / metal4`, `48` visits): Stacking 3 sibling `R = 64` loop controllers (`[attn, k, v]`) into `loop_rms_concat_batched_f16` + `loop_down_bf16_f16a_batched_{row_f16out, f16out_tensor_m16, f16out_tensor}` + `loop_controller_mix_bf16_f16a_batched_tensor{,_m16}` runs all `48` 3-way controller blocks in `0.53–0.68 ms/step` (`mix`) + `0.92–1.29 ms/step` (`down`), lifting `512`-token cold prefill (`+dflash2`) to **`3,409.7 tok/s`** (`Bf16`) and **`3,645.7 tok/s`** (`Int8` KV + `W4A8`). `[MEASURED]`
   - **Zero-Spill `attn_res_mix_bf16_f32` (`__attribute__((noinline))` Cold Outlining, `n_states <= 64`, Quarter-Warp + `precise::exp`) & local `rmsnorm` fusion**: Removing runtime-indexed `ushort4[8][3]` / `float4[3]` / `float[9]` thread-local arrays in `attn_res_mix_bf16_f32` (replacing with scalar registers + TG-SRAM pre-multiplied `w_eff`) and fusing local `rmsnorm` at `batch <= 16` cuts `attn_res_mix_bf16_f32` **`0.969 → 0.929 ms`** and `rmsnorm` **`0.253 → 0.200 ms` (`-21%`)** `[MEASURED]`. Outlining the generic fallback with `__attribute__((noinline))` further eliminates all **5 entry-block LLVM stack `alloca`s** (`352 B`/thread stack frame) in `attn_res_mix_bf16_f32` (and `1` `alloca` each in `attn_res_scores_bf16_f32` / `attn_res_combine_bf16_f32`), while reusing `shared_scores`/`shared_weights` (`512` floats each = `64 × 8`, `0 B` extra SRAM) with quarter-warp reduction and SIMD `precise::exp` extends the zero-spill fast path to `blocks <= 63` (`n_q == 1`) / `blocks <= 31` (`2 <= n_q <= 4`), cutting 48L `blocks = 12..16` `fused_rms` (`hidden = 2304`, `rows = 4..16`) from **`0.945–1.463 ms` to `0.436–0.551 ms` (`-55%..-61%`)** and `hidden = 2048` (`blocks = 12..16`) from **`0.790–1.092 ms` to `0.367–0.526 ms`** `[MEASURED]`.
3. **Zero-Barrier, Zero-SRAM Two-Pass Split-K BF16 Linear (`bf16_matmul_splitk_partial` + `bf16_matmul_splitk_reduce`, `nn_bf16.metal`) for Narrow-`N`, Wide-`K` Shapes (`rows <= 32, out_features <= 32, in_features >= 1024, in_features % 4 == 0`)**:
   - Standard `dflash::bf16_matmul` launches only `ceil(out_features / 4) * ceil(rows / 8)` threadgroups (`1` TG for `out = 4, rows <= 8`), stalling on 1 GPU core out of 40 when `in_features >= 1024`.
   - Partitioning `in_features / 4` quads across `k_splits = min(target, ceil((in_features / 4) / 32).max(1))` (`target = 64` for `K >= 4096`, `32` for `K >= 1024`, `16` otherwise) with a `128`-thread (`4`-simdgroup) zero-barrier, zero-SRAM partial kernel writing `[rows, out_features, k_splits]` partials (each simdgroup owns `1` output feature and up to `8` rows, template-unrolled over `tile_rows ∈ 1..=8`, reading each `ushort4` weight quad once across all tile rows) plus a coalesced `1`-simdgroup-per-output (`groups_x = ceil(rows * out_features / 4)`, `128` threads/TG) `simd_sum` reduction kernel saturates GPU cores and eliminates strided partial reads.
   - `[MEASURED]` Apple M5 Max (`40c`, `apple10 / metal4`, `cargo test --release -p metal --features device-tests --test test_bf16_splitk bf16_splitk_microbench_narrow_n_wide_k -- --test-threads=1 --nocapture`, `out = 4, in = 8192`):
     - `rows = 1`: cold-weight `30.78 → 4.33 us` (**`7.10×`**, `3.19 → 22.69 GB/s`); warm-L2 `26.38 → 5.04 us` (**`5.23×`**).
     - `rows = 8`: cold-weight `11.96 → 4.42 us` (**`2.71×`**, `27.41 → 74.21 GB/s`); warm-L2 `9.22 → 4.87 us` (**`1.89×`**).
     - `rows = 16`: cold-weight `12.37 → 4.92 us` (**`2.52×`**, `47.71 → 120.02 GB/s`); warm-L2 `9.17 → 5.19 us` (**`1.77×`**).
     - Flipping `partials` from `[k_splits, rows, out_features]` (1-thread-per-output strided reads, `8.09–11.70 us` total) to `[rows, out_features, k_splits]` with 1-simdgroup coalesced `simd_sum` cut combined `partial + reduce` latency by **`1.87–2.65×`** across `rows = 1, 8, 16`.

## When Needed (Trigger)
- **`bf16_matmul_splitk_partial` + `bf16_matmul_splitk_reduce` (`nn_bf16.metal`)**:
  - Routed automatically inside `encode_linear_bf16_typed` (`LinearInput::F32`) before backend selection when `rows <= 32 && out_features <= 32 && in_features >= 1024 && in_features % 4 == 0 && encoder.supports_bf16_splitk()` and `scratch.activation` holds at least `k_splits * rows * out_features * 4` bytes (with `16 B`-aligned `x` and `8 B`-aligned `weight`). Falls back gracefully to the existing path when scratch is absent or dimensions exceed the narrow-`N` regime.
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
- **Refuted — Unconditional Per-Simdgroup Depth-State Assignment in `attn_res_mix_f32` When `n_states < 8`**:
  - Assigning one depth state per simdgroup (`for (s = sg; s < n_states; s += 8)`) leaves `8 - n_states` simdgroups (`62–87.5%` of threads) idle on early blocks (`n_states = 1..3`), regressing early calls in `M = 1` decode (`~0.9 → 1.85 ms`) and `M = 512` prefill (`7.46 → 7.98 ms`). Use 256-thread cooperative reduction when `n_states < num_sg`, zero-barrier per-simdgroup dot products when `n_states >= num_sg`, and a 2-pass multi-core split (`attn_res_scores_f32` across `(n_states, rows)` TGs + `attn_res_combine_f32` across `(ceil(D / 512), rows)` TGs) when `rows <= 16 && n_states >= 2`. `[MEASURED]`
- **Refuted — 2-Pass `attn_res_scores_bf16_f32` + `attn_res_combine_bf16_f32` When `num_blocks < 4` or `M > 16`**:
  - Splitting small depth-state mixes (`M = 2..8, num_blocks = 2..3`, `< 100 KiB` resident in L1/SLC) or medium batches (`M = 17..39`) into two kernel launches adds `~6 us` of dispatch + barrier overhead per call (`11.8 us/call` across `81` calls = `0.96 ms/step`). Restrict the 2-pass split strictly to `M <= 16 && num_blocks >= 4`. `[MEASURED]`
- **Gotcha — Scope Mixed `bf16_f16a_matmul_tensor_f16` strictly to `M > 32 && N <= 128 && K > 128` and Keep Dense `Bf16` MoE on Exact FP32**:
  - Gating FP16-input `bf16_f16a_matmul_tensor_f16` on `N <= 128 || K <= 128` accidentally routes wide output projections with tiny `K` (`K = 64`) or dense `Bf16` MoE layers onto FP16 mantissa truncation across `48` recurrent visits, drifting greedy argmax at `M >= 16`.
  - Furthermore, at `M <= 32` (`2×` and `4×` speculative verify), `bf16_f16a_matmul_tensor_m64` (`1` simdgroup/TG) launches only `ceil(N / 32) * ceil(M / 16) = 2..8` simdgroups across a 40-core M5 Max (`5–20%` core utilization, **`33.4 us/dispatch`** on `[28, 128]`), losing **`4.6×`** to `bf16_matmul_row_f32` (**`7.3 us/dispatch`**). Gate `bf16_f16a_matmul_tensor_f16` strictly on `M > 32 && out_features <= 128 && in_features > 128`. `[MEASURED]`
- **Zero-SRAM `BF16_INLINE` `bf16_matmul_row{,_pair,_triple,_quad}` & `256`-Thread `8`-Way Split-K `bf16_router_shared_gate_f16x_r16_f32` (`rows <= 32`) `[MEASURED]`**:
  - Marking the `bf16_matmul_row_impl` inner helper `__attribute__((always_inline))` (`BF16_INLINE`) with `1/4/8`-row/TG 3-way dispatch and `2×` pipelined `uint4` K-unroll eliminates non-inlined function-call spill overhead on `M = 1` dense-BF16 trunk decode (sibling-fused across Q/K/V/gate/up quads and PLE key/value pairs), lifting Apple M5 Max `M = 1` dense-BF16-trunk + Q4G64-MoE decode **`75.44 -> 83.97 tok/s` (`+11.3%`)**.
  - Upgrading `bf16_router_shared_gate_f16x_r16_f32` from scalar loops (`0.848 ms`, `49 GB/s` across `40` layers) to a **`256`-thread `2`-col/TG `8`-way Split-K `align 16` `uint4`/`float4`** kernel (`512 B` TG SRAM, `maxThreads = 1024`) extended to **`rows <= 32`** keeps both `1×` and `4×` speculative verify router+shared-gate+`x_half` emission at full memory bandwidth without TG-SRAM occupancy cliffs (`gated_hc_block_sparse` `85/85` cases PASS on both Apple M5 Max and Apple M2 Ultra). `[MEASURED]`

## Verification & Provenance
- `cargo test -p metal --lib nn::loop_ops::tests` — **PASS** against FP64 CPU reference + negative control (`bf16_matmul_f32_mma` `max_abs <= 1e-4`, `loop_controller_mix_bf16_{r1,mma_r8,mma}` `max_abs <= 1e-4`), plus `make verify` (`15/15` suites `PASS` + negative control rejected) on `40c` `apple10 / metal4`.
- `cargo test -p metal --features device-tests --test test_bf16_splitk` + `genie-verify kernels --kernel bf16_splitk` + `--negative-control` — **PASS** against FP64 reference (`max_abs = 3.81e-6`, `max_rel = 1.03e-4`, negative control rejected) on `40c` `apple10 / metal4`.
