# Zero-Sync GPU Top-K Block Selection & Direct-KV Block-Sparse GQA

> Target family: `apple10` (M5 / M5 Max, 40c; portable SIMD fallback on `apple7`–`apple9`) · Metal: `metal3` / `metal4`
> Status: `✅ Verified`

## Purpose
Eliminate mid-forward GPU->CPU top-K synchronization stalls, `O(KV)` full-sequence KV dequantization (`state_codec_decode_*`), and scalar FP32 block-sparse GQA bottlenecks by running 4-pass 8-bit radix top-K block selection (`block_indexer_topk_i32`), zero-barrier GQA-shared Split-KV SIMD attention (`block_sparse_gqa_split_{fp32,bf16,int8}` + `block_sparse_gqa_split_combine`), and Apple10 Metal 4 `mpp::tensor_ops::matmul2d` block-sparse attention (`block_sparse_gqa_tensor_hd{128,256}_{bf16,int8}`) inside one contiguous command encoder.

## Hardware Fact & Roofline
All timings below are `[MEASURED]` on Apple M5 Max (`40c`, `apple10 / metal4`, `10` sparse layers, `Hq = 16, Hkv = 2` [`8:1` GQA], `HD = 256`, `block_size = 4`, `topk_blocks = 512` [`<= 2048` selected keys], `KV = 16,384` tokens, `num_blocks = 4096`) via `cargo test -p metal --release --test test_gated_hc_kernels bench_block_sparse_gqa_16k_apple10 -- --ignored --nocapture`:

- **Zero-Sync 4-Pass 8-Bit Radix Top-K (`block_indexer_topk_i32` + `block_indexer_score_f32`)**:
  - `T = 1` (`10L`): **`0.83 ms`** total for scoring + exact IEEE `total_cmp` descending top-K + ascending block emission (replacing `10` mid-forward `Encoder::finish()` GPU->CPU syncs so the entire multi-layer forward runs inside **`1` command encoder**). `[MEASURED]`
  - `T = 512` (`10L`): **`13.08 ms`** total (`0.026 ms/tok`). `[MEASURED]`
  - Replacing `uint kc[8]` with named `uint4 kc_lo, kc_hi` registers (and `float4 m_local, s_local` in `block_sparse_gqa_split_combine`) eliminates all AGX private-memory `alloca` spills (`xcrun metal -S -emit-llvm`). `[MEASURED]`
- **Direct-KV Block-Sparse GQA (`O(selected_tokens)`, zero `O(KV)` dequantization)**:
  - `block_sparse_gqa_tensor_hd256_{bf16,int8}` (`DepthSlices = 4`, `SliceD = 64`, `128` threads = `4` warps/TG, `8,704 B = 8.50 KiB <= 8,720 B` TG SRAM -> `4` TGs/core on Apple10, `NN_BS_CT32` constant-index unrolling) vs `block_sparse_gqa_split_{bf16,int8}` (`0 B` TG SRAM, `0` barriers inside KV loop, `min(gqa, 8)` simdgroups sharing L1-cached K/V reads):
    - `T = 1` (`s = 64`, `128` TGs): `BF16`: **`simd 0.51 ms`** vs `tensor 0.58 ms`; `Int8`: **`tensor 0.55 ms`** vs `simd 0.70 ms` (vs `7.81 ms` scalar FP32 + `3.56 ms` `O(KV)` decode = **`~20×` decode speedup**). `[MEASURED]`
    - `T = 4` (`s = 16`, `128` TGs): `BF16`: **`simd 0.70 ms`** vs `tensor 0.73 ms`; `Int8`: **`tensor 0.70 ms`** vs `simd 1.17 ms`. `[MEASURED]`
    - `T = 8` (`s = 8`, `128` TGs): `BF16`: **`tensor 0.98 ms`** vs `simd 1.05 ms`; `Int8`: **`tensor 0.89 ms`** vs `simd 1.93 ms`. `[MEASURED]`
    - `T = 64` (`s = 1`, `128` TGs): `BF16`: **`tensor 3.23 ms`** vs `simd 5.36 ms`; `Int8`: **`tensor 3.34 ms`** vs `simd 10.38 ms`. `[MEASURED]`
    - `T = 512` (`s = 1`, `1,024` TGs): `BF16`: **`tensor 18.11 ms`** (`0.035 ms/tok`, `1.78×` vs `simd 32.25 ms`, **`~14.8×`** vs scalar FP32 `0.523 ms/tok`); `Int8`: **`tensor 17.79 ms`** (`3.10×` vs `simd 55.19 ms`). `[MEASURED]`

## When Needed (Trigger)
- Any compressed block-sparse attention architecture with fixed-size KV blocks (`block_size`, `topk_blocks`), causal trailing block, and `Fp32` / `Bf16` / block-32 `Int8` KV caches.
- **Dispatch routing (`encode_block_sparse_gqa_direct`)**:
  - Route `Apple10 + Metal4` (`supports_block_sparse_tensor()`) with `gqa >= 4` and `(head_dim ∈ {128, 256}, kv_format ∈ {Bf16, Int8})` to `block_sparse_gqa_tensor_hd{128,256}_{bf16,int8}` EXCEPT tiny-batch `BF16` decode (`kv_format == Bf16 && tokens <= 4 && gqa <= 8`), where zero-barrier `block_sparse_gqa_split_bf16` wins (`0.51 vs 0.58 ms` at `T = 1`).
  - Route `Fp32`, `gqa < 4`, non-`{128, 256}` head dimensions, and `apple7`–`apple9` devices to `block_sparse_gqa_split_{fp32,bf16,int8}` + `block_sparse_gqa_split_combine`.
  - Keep `splits == 1` (zero combine dispatch) whenever `base_tgs = tokens * num_kv_heads * q_groups >= 64` or `topk_blocks < 8`; split along `topk_blocks` toward `128` TGs (`splits <= 128`) during decode / small batches.
- **When NOT to use**:
  - Do **NOT** dispatch `nn_block_sparse_tensor.metal` on `apple7`–`apple9` (compiled exclusively into `genie-tensor.metallib` via `.family` + `.tensor` sidecars).

## Data Orchestration & Minimal MSL Pattern
```metal
// Raw IEEE-754 bit flip for -ffast-math-safe `f32::total_cmp` radix keys:
inline uint block_topk_bits_to_key(uint b) {
    return b ^ ((b >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u);
}

// Apple10 Metal 4 TensorOps block-sparse tile (`8.50 KiB <= 8.52 KiB` -> 4 TGs/core):
template <ushort HD>
struct BlockSparseTensorTgMem {
    union Stage {
        bfloat kv_tile[16u * uint(HD)]; // 16 keys x HD bfloat (K, then V)
        struct {
            float sc_exch[(uint(HD) / 64u) * 16u * 16u]; // 4 slices x 16x16 QK^T
            float row_meta[16u];
        } sm;
    } stage;
    bfloat smem_p[16u * 16u]; // 16 Q-heads x 16 keys softmax probabilities
};
```

## Gotchas & Refutations
- **Private-memory stack `alloca` in `block_indexer_topk_i32` & `block_sparse_gqa_split_combine`**: Using local arrays `uint kc[8]` or `float m_local[4]; float s_local[4]` indexed inside `#pragma unroll` loops emitted stack `alloca` in AIR (`xcrun metal -std=metal3.1 -O3 -S -emit-llvm`). Replacing them with named `uint4 kc_lo, kc_hi` and `float4 m_local, s_local` reduced stack allocations to `0 B`. `[MEASURED]`
- **Cooperative-tensor `get_capacity()` unroll trap in `nn_block_sparse_tensor.metal`**: Just like paged FlashAttention (`NN_ATTN_CT64`), `block_sparse_gqa_tensor_*` MUST unroll `32`-element `q_ct` and `out_acc` loads/rescales/stores with compile-time indices (`NN_BS_CT32`) so AGX promotes accumulators to VGPRs. `[MEASURED]`
- **Tiny-batch `BF16` decode (`T <= 4, gqa <= 8`) prefers zero-barrier SIMD over TensorOps**: For `BF16` `T = 1` (`s = 64`), staging 16-key tiles through threadgroup SRAM with per-tile barriers (`0.58 ms`) trails zero-barrier L1-shared SIMD Split-KV (`0.51 ms`), whereas `Int8` still favors TensorOps (`0.55 vs 0.70 ms`) because each block-32 scale + `char4 -> bfloat4` dequant runs once per 16-key tile instead of `8×` per Q-head. *Re-evaluation trigger*: direct-DMA `device bfloat` gather or hardware indirect `tensor` loads in a future Metal SDK. `[MEASURED]`
- **128K Contiguous Register-Cached Radix Top-K (`block_indexer_topk_i32`, `avail <= 4096`)**: Caching only `avail <= 2048` (`64K` at `block_size = 32`) in strided per-thread registers forced `64K–128K` contexts onto the uncached path (`6×` DRAM reads of `scores` across 4 radix passes + 2-stage scatter = `0.955 ms` for `20×` dispatches at `90K c = 2`). Caching contiguous slices `[g0, g1)` (`per = ceil(avail / 256) <= 16`) in `uint k_reg[16]` with a 16-bit `alive` mask across radix passes 1..3 reads `scores` from DRAM **once** up to `avail <= 4096` (`128K`) and cuts `block_indexer_topk_i32` roughly **`2×`** (`47.8 -> ~25.5 us/dispatch`), while preserving exact tie-breaking and the `avail > 4096` streaming fallback. `[MEASURED]`
- **Metal 4 TensorOps Block Indexer Scoring (`block_indexer_score_tensor_f32`) & Multi-Lane Query Hoist**: Gating `block_indexer_score_tensor_f32` (`32×32×32` BF16->FP32 `matmul2d`, `num_heads == 4, head_dim == 128`) on `num_blocks >= 64` accelerates long-context block scoring while avoiding tile overhead on short contexts. Under multi-lane decode (`c >= 2`), ALWAYS hoist `index_q_proj` and `index_q_norm` (`grouped_rmsnorm`) out of the per-lane loop to execute once across `total_rows` (reusing `qsa_mixed_f16_ready`), eliminating `c×` redundant `f32_to_f16_g64` + `index_q_proj` + `grouped_rmsnorm` dispatches (`-0.40 ms/round` at `c = 2`, 10 sparse layers). `[MEASURED]`
- **Fused Batched-4 Int8 Multi-Row QSA Prep (`qsa_multirow_prep_int8_batched4_f32`) & Additive Tree Block-Sparse GQA**: Fusing Q-MRoPE, K-MRoPE + block-32 Int8 K/V quantization, and raw indexer-key copy across up to `4` lanes per dispatch eliminates per-lane launch overhead during multi-row speculative verify. Tree-masked block-sparse GQA (`block_sparse_gqa_tree_{split,tensor}_*` and GPU-metadata `block_sparse_gqa_tree_buf_*`) with deferred `qsa_compact_tree_kv` and `gdn_deferred_prep_tree_bf16_f32` preserves exact sequential decode parity across `Fp32`/`Bf16`/`Int8`. `[MEASURED]`
- **Single-Dispatch SIMD-Register Bitonic Top-K (`block_indexer_topk_i32`, `1.75×` faster at 100K) & Refuted 4-Dispatch Split**: Executing bitonic sort stages `size <= 32` & `stride <= 16` purely in registers via `simd_shuffle_xor` (`block_topk_bitonic_sort_u32`, cutting `n_pad = 1024` barriers from `55 -> 21` and eliminating TG-SRAM traffic on `40/55` stages), paired with `packed_uint4` coalesced loads and 2-way replicated `hist11` (`hist11` + `hist11_alt`) in Pass 0, cuts `100K` `block_indexer_topk_i32` attribution from **`0.61–0.68 ms -> 0.34–0.38 ms`** (`-0.27 ms/fwd`) with exact CPU parity on unaligned (`12,347`) and all-equal (`9,001`) inputs. **Refuted**: Splitting `block_indexer_topk` into 4 dispatches (`block_indexer_topk_split_*_i32`) measured flat/slower (`0.66–0.85 ms`) because the `finish` stage alone spent `0.347 ms` in the 55-barrier TG-SRAM bitonic sort plus 4-dispatch overhead. `[MEASURED]`
- **Zero-TG-SRAM `bf16_router_shared_gate_f16x_r16_f32` & Stack-Spill-Free `moeg_route_topk_plan_4b_small_impl`**: Extending the zero-barrier BF16 router + shared-gate kernel to `rows <= 16` (`65` TGs saturating 40 cores) halves router weight reads across `rows = 9..=16` (`1×` vs `2×`), and adding `#pragma unroll` + `simd_shuffle_xor` butterfly carrying `best_prob` in `moeg_route_topk_plan_4b_small_impl` eliminates dynamic-index stack spills on `prob[win_slot]` / `sel[win_slot]` and removes `simd_sum(lane_prob)`. `[MEASURED]`
- **`MTLDispatchType::CONCURRENT` MoE + Shared-Expert Overlap (`Encoder::with_concurrent` + `memory_barrier_buffers`)**: Overlapping independent shared-expert work alongside sparse MoE across 5 explicit buffer-barrier waves (`router || shared_gate_up` -> `1-TG route_plan || 4-TG shared SwiGLU` -> `MoE w13 || shared_down -> mlp_branch` -> `MoE w2` -> `moe_combine_topk(ResidualAdd(&mlp_branch))`) across 40 MoE layers (`rows <= 16`, `only_m16`) hides shared-expert latency completely on Apple10 (`-1.41 ms/cyc`, `15.89 -> 14.48 ms` median 100K decode cycle, `12.89 ms` warm short-ctx cycle, `+10.81 tok/s` AgentX Per-User, ITL p90 `8.21 -> 6.74 ms`). `[MEASURED]`
- **Refuted — Fused `hc_split_silu_up_gated_mix_w4a16_mxu_m16`**: Fusing HC split-K + SiLU into `mxu_q4g64_f16_sg_16x32_tg` measured **`+0.40 ms` slower** (`1.55 ms` vs `1.15 ms` unfused across 81 calls on M5 Max) because staging `down_half` in threadgroup SRAM + `32×` redundant split-K/SiLU work loses to Apple10's L1 read-only cache on `device const half*`. Keep `hc_split_silu_inject_to_f16_g64` + `hc_up_gated_mix_w4a16_mxu_m16` unfused. `[MEASURED]`
- **4×-Unrolled `has_banned != 0` in `sample_topk32_partial`**: Matching the 4×-unrolled ILP loop of `has_banned == 0` for the banned-token bitmask path keeps `sample_topk32_partial` at `~40–52 us` per batched verify step even when `--mask-eos-on-ignore-eos` masks model EOS tokens to `-inf` on `ignore_eos = true` requests. `[MEASURED]`
- **`only_m16_small` + Fast `exp` in `moe_route_topk_plan_tensor_4b_small_f32` & QSA Sparse Concurrent Overlap**: Setting bit 1 (`only_m16_small`, `num_tokens <= 16`) skips 3 of 5 prefix-sum passes and all integer divisions in the 1-TG route planner while replacing `precise::exp` with `exp`. On sparse (`kv > 2K`) QSA layers (`!use_w4a8`), wrapping Wave 1 (`qkv_idx_mxu || index_q_proj`) and Wave 2 (`split4_bf16_to_f32 || grouped_rmsnorm(index_q)`) inside `Encoder::with_concurrent` + `memory_barrier_buffers` overlaps the small indexer query projection alongside main QKV projection. `[MEASURED]`

## Verification & Provenance
- `cargo test -p metal --release --test test_gated_hc_kernels` (`PASS`: exact bit-for-bit top-K parity including ties, `-0.0/+0.0`, dense, and `avail > 2048`; FP64 parity for `Fp32 < 1e-5`, `Bf16 < 2e-3`, `Int8 < 4e-3` across SIMD Split-KV and TensorOps `HD = {128, 256}`, `splits = {1, 4, 8}`).
- `make verify` & `make verify negative-control` (`gated_hc_block_sparse` suite `PASS`, negative-control perturbation rejected).
- Verified on Apple M5 Max (`40c`, `apple10 / metal4`).
