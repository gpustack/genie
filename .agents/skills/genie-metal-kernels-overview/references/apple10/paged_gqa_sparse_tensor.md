# Metal 4 TensorOps Paged GQA/MQA Sparse+Dense Causal Attention

> Target family: `apple10` (M5 / M5 Max, 40c) · Metal: `metal4` (macOS 26.0+ SDK)
> Status: `✅ Verified`

## Purpose
Eliminate redundant `GQA`-factor (`group_size`-fold) scattered paged KV gathers on Apple10+ Metal 4 by sharing each `KvPagePool` key/value tile across up to `BM = 16` query heads via depth-sliced `mpp::tensor_ops::matmul2d`, supporting arbitrary `(q_heads, kv_heads)`, `head_dim ∈ {128, 256}`, `Bf16` and `Int8` KV, dense and sparse (`topk_indices`) causal masking, multi-lane ragged rows, and wave-planned Split-KV.

## Hardware Fact & Roofline
- **Schedule & Occupancy (`crates/metal/kernels/nn_paged_gqa_sparse_tensor.metal`, `THREADS = 128` = `4` simdgroups, `BM = 16` Q-heads/TG)**:
  - `HD = 256`: `4` simdgroups × `SliceD = 64`, `BK = 16` keys/tile, `8` threads/key (`4 × uint4 = 64 B`/thread coalesced `512 B` row load in `Bf16`; `2 × uint4 = 32 B`/thread in `Int8`), static unioned TG SRAM = **`8,704 B` (`8.50 KiB <= 10.66 KiB` -> `3–4` TGs/core)**.
  - `HD = 128`: `4` simdgroups × `SliceD = 32`, `BK = 32` keys/tile, `4` threads/key (`256 B` coalesced row load in `Bf16`), static unioned TG SRAM = **`9,584 B` (`9.36 KiB <= 10.66 KiB` -> `3` TGs/core)**.
  - All `6` compiled PSOs (`attn_paged_gqa_sparse_tensor_hd{128,256}_{bf16,int8}` and `attn_paged_gqa_sparse_split_combine_hd{128,256}_f32`) report **`max_threads_per_threadgroup = 1024`** (`< 80` VGPRs, zero register-file occupancy cliff) on Apple M5 Max (`40c`, `apple10 / metal4`). `[MEASURED]`
- **Cold-DRAM Head-to-Head vs Scalar 1-Q-Head/TG (`dsa_mqa_paged_hd256_{bf16,int8}`)** `[MEASURED]` (Apple M5 Max, `40c`, `8` distinct `KvPagePool` layers, `ctx = 16,384` tokens = `128 MiB` `Bf16` / `65 MiB` `Int8` `>> 48 MiB` SLC, `topk = 2048`, `16 Q / 1 KV`, `HD = 256`, DVFS-warmed median of `3..11` iterations):
  - **`Bf16`**:
    - `M = 1` (decode, `32` splits × `64` keys): **`1.190 ms -> 0.349 ms`** (**`3.41×`**).
    - `M = 8` (batched verify, `11` splits × `192` keys): **`2.161 ms -> 0.525 ms`** (**`4.12×`**, `255.7 GB/s` effective).
    - `M = 256` (contended prefill, unsplit): **`36.175 ms -> 3.947 ms`** (**`9.16×`**, `1,088.1 GB/s` effective with SLC reuse).
    - `M = 2048` (cold prefill chunk, unsplit): **`276.080 ms -> 26.976 ms`** (**`10.23×`**, `1,273.7 GB/s` effective).
  - **`Int8`**:
    - `M = 1` (decode, `32` splits × `64` keys): **`1.161 ms -> 0.335 ms`** (**`3.47×`**).
    - `M = 8` (batched verify, `11` splits × `192` keys): **`1.942 ms -> 0.494 ms`** (**`3.93×`**, `138.1 GB/s` effective).
    - `M = 256` (contended prefill, unsplit): **`37.671 ms -> 4.074 ms`** (**`9.25×`**, `535.3 GB/s` effective).
    - `M = 2048` (cold prefill chunk, unsplit): **`290.563 ms -> 26.144 ms`** (**`11.11×`**, `667.4 GB/s` effective).
- **Split-KV Wave Planner (`paged_gqa_sparse_split_plan`)**:
  - `groups_per_kv = ceil(group_size / 16)`, `base_tgs = tokens * kv_heads * groups_per_kv`.
  - When `base_tgs < 64 && attend_cap > 64`, splits `attend_cap` into `64`-aligned `split_keys` targeting `120` TGs/wave (`num_splits <= 32`, recomputed as `ceil(attend_cap / split_keys)` so no trailing empty splits launch) and combines via warp-reduced base-2 online softmax (`attn_paged_gqa_sparse_split_combine_hd{128,256}_f32` supporting up to `64` splits). When `base_tgs >= 64` (prefill), `num_splits = 1` writes normalized FP32 directly with zero combine pass. `[INFERRED]`

## When Needed (Trigger)
- `apple10` + `metal4` paged GQA/MQA causal attention (`head_dim ∈ {128, 256}`, `KvFormat::{Bf16, Int8}`, `group_size >= 1`) in dense or token-sparse (`topk_indices`) regimes, single-lane (`p0 + tok`) or multi-lane ragged (`PagedGqaSparseRowDesc`).
- Additive routing: `encode_dsa_mqa_paged_hd256` automatically delegates to `encode_paged_gqa_sparse_tensor` (using grow-only cached Split-KV scratch on `Device`) whenever `encoder.supports_paged_gqa_sparse_tensor()` is `true`.
- **When NOT to use**:
  - `apple7`–`apple9` / Metal 3 devices (keep scalar `dsa_mqa_paged_hd256_{bf16,int8}` fallback).
  - `KvFormat::Fp32` or `head_dim ∉ {128, 256}`.
  - Inside `with_concurrent` when launching multiple Split-KV attentions simultaneously: pass explicit disjoint scratch via `encode_paged_gqa_sparse_tensor_with_scratch`.

## Data Orchestration & Minimal MSL Pattern
```metal
// Depth-sliced `execution_simdgroup` (`4` SGs = `128` threads):
// each SG owns `SliceD = HD / 4` (`32` for HD=128, `64` for HD=256),
// holding `1` `ct_q` (`8-16` VGPRs) and `1` `ct_o` (`16-32` VGPRs).
constexpr auto qk_desc = matmul2d_descriptor(
    16, BK, SliceD, false, true, true, matmul2d_descriptor::mode::multiply);
constexpr auto pv_desc = matmul2d_descriptor(
    16, SliceD, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroup> qk_op;
matmul2d<pv_desc, execution_simdgroup> pv_op;

// Int8 staging: `int8_t` in `[-127, 127]` converts bit-exactly to `bfloat`;
// `k_scale` is applied in FP32 softmax and `v_scale` is folded into `smem_p`
// while keeping `running_sum` unweighted.
if constexpr (FMT == PGQA_FMT_INT8) {
    smem_p[sm_row * uint(BK) + kk] = bfloat(pr * stage.sm.v_scale[kk]);
}
```

## Gotchas & Refutations
- **Refuted — `execution_simdgroups<4>` with register-resident `ct_q` input `cooperative_tensor`**: Metal 4 MPP (`MPPTensorOpsMatMul2dImpl.h`) enforces `static_assert(__is_same_v<scope, execution_simdgroup>, "Input cooperative tensors require a single SIMD group")`. Splitting `HD` across `4` `execution_simdgroup` warps (`SliceD = HD / 4`) both satisfies MPP and avoids `4×` `Q` register duplication (`16 + 32 = 48` VGPRs vs `64 + 32 = 96` VGPRs), achieving `max_threads_per_threadgroup = 1024`. *Re-evaluation trigger*: a future Metal 4 MPP SDK lifting the single-simdgroup restriction on input cooperative tensors. `[MEASURED]`
- **All-masked tile WAR barrier before `continue`**: When `stage.sm.tile_has_valid == 0u` (e.g., an all-`-1` sentinel tile), a `threadgroup_barrier(mem_flags::mem_threadgroup)` MUST precede `continue` so fast threads entering the next tile do not overwrite `stage.kv_tile` while sibling threads are still reading `stage.sm.tile_has_valid`. `[INFERRED]`
- **Concurrent Split-KV internal barrier**: `encode_paged_gqa_sparse_tensor_with_scratch` emits `encoder.memory_barrier_buffers()` between the Split-KV partial pass and `attn_paged_gqa_sparse_split_combine_hd{128,256}_f32` (zero-cost no-op in serial mode, bit-identical under `with_concurrent`). `[MEASURED]`
- **Universal `16 B` alignment & `MTL_DEBUG_LAYER=1` dummy bindings**: Host wrappers enforce `16 B` alignment on `q`, `pool`, `out`, `row_descs`, `partial_out`, and `partial_stats`, and bind `q` / `out` to unused optional slots (`topk_indices`, `key_counts`, `row_descs`, `partial_stats`) so every bound buffer satisfies Metal API validation. `[MEASURED]`

## Verification & Provenance
- Zero-warning compile & zero user-array `alloca`: `xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -S -emit-llvm crates/metal/kernels/nn_paged_gqa_sparse_tensor.metal -o -` (only MPP internal `matmul2d_descriptor` / `[2 x i32]` deferred-static-alloca intrinsics, zero non-MPP `alloca`s). `[MEASURED]`
- Parity & negative control: `make verify` + `make verify negative-control` (`mxfp4_gdp_dsa_suites`: `HD ∈ {128, 256}`, `Bf16` & `Int8`, `(q_heads, kv_heads) ∈ {(16,1), (16,2), (12,1), (8,8)}`, dense + sparse + shuffled pages + `-1` sentinels + all-`-1` split/row + causal out-of-range indices + per-KV-head indices + multi-lane `PagedGqaSparseRowDesc`) and `MTL_DEBUG_LAYER=1 cargo test -p metal --lib paged_gqa_sparse`. `[MEASURED]`
- Hardware verified on: Apple M5 Max (`40c`, `apple10`, Metal 4).
