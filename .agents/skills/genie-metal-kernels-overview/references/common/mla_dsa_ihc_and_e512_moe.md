# Absorbed MLA, Compressed IndexPool DSA, 4-Stream Hyper-Connections & 512-Expert Clamped MoE

> Target family: `common` (`apple8` + `apple10`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Achieve high occupancy and bit-exact numerical parity across latent multi-head attention (`kv_lora = 512`, `qk_rope = 64`), top-2048 compressed indexer selection with `-ffast-math`-safe radix sorting, 4-stream multi-stream hyper-connection (`Split-K` wide reduction + external N-gram gating), and 512-expert `top_k = 16` `ClampedSwiGlu` sparse MoE across both `apple8` and `apple10`.

## Hardware Fact & Roofline
- **Apple10 (`M5 Max`, `apple10`, `NH = 32, kv_lora = 512, qk_rope = 64, ctx = 2048`) Absorbed MLA (`nn_mla_tensor.{metal,tensor}` vs `nn_mla.metal`)** `[MEASURED]`:
  - `M = 64` causal prefill: `UniversalMma` (`256` threads, `20.8 KiB` TG SRAM) = **`5,060.9 us`** vs Apple10 Metal 4 `matmul2d` `TensorOps` (`mla_attend_tensor_f16`, `execution_simdgroups<4>`, `128` threads, `18.4 KiB` TG SRAM, zero-copy `tCache.slice<576, 64>` directly from device memory) = **`477.4 us`** (**`10.6×` speedup**).
  - `M = 1` decode (`ctx = 2048`): Split-K (`16` splits + `mla_attend_splitk_reduce_f16`) improves latency from **`323.9 us` -> `251–260 us`** (`1.25×`, DRAM bandwidth-bound on cached `576`-dim FP16 rows).
- **AGXMetalG17X (`apple10`) `32,768`-Byte Runtime Threadgroup Memory Hard Limit** `[MEASURED]`:
  - `xcrun metal -c` succeeds offline on shaders declaring `32,832 B` (`float sacc[8][1024] + 64 B`), but runtime PSO creation fails with `MetalError code 3: Threadgroup memory size (32832) exceeds maximum (32768)`.
  - Holding per-lane output accumulators in registers + reducing across `8` simdgroups via a 2-pass `512`-column buffer (`threadgroup float sacc[8][512]`, `16.06 KiB` total) fixes PSO creation and eliminates per-step TG SRAM read/write traffic in `mla_attend_generic_f16`.
- **512-Expert (`E <= 512, top_k = 16`) Single-TG 16-SG Prefix Scans (`nn_moe_grouped.metal`)** `[MEASURED]`:
  - Raising single-TG router/planner/bucket scans (`moe_route_topk_e512_f32`, `moe_plan_indirect_gemv_e512`, `moe_route_topk_plan_indirect_gemv_e512_f32`, `moe_scan_and_emit_buckets_4b_e512`, `moe_plan_tensor_4b_small_e512`) from `256` (`8` SGs) to `512` threads (`16` SGs) uses `64–320 B` cross-SG scratch with zero register spill.
  - Bucketed 4-bucket (`{128, 64, 32, 16}`) TensorOps planning (`MoeTensorPrefillScratch::tiles_128`) MUST allocate `+ MAX_MOE_EXPERTS` tile-header headroom (`max_assign.div_ceil(32) + MAX_MOE_EXPERTS`).
- **Apple8 (`M2 Ultra`, `60`-Core SKU, `D = 3072`) Split-K Wide Multi-Stream Reductions (`nn_ihc_engram.metal`)** `[MEASURED]`:
  - Reducing `4 × 3072 = 12,288` elements per token with `1–2` TGs severely underutilizes `60`-core `apple8` (`10.77 ms` across layers at prefill).
  - **2-stage Split-K `float4` (`24` K-slices)**: `ihc_pre_reduce_splitk_part_f32` stages partial sums inside the unwritten output buffer (**zero extra scratch allocation**) followed by `ihc_pre_reduce_splitk_reduce_f32`, cutting reduction latency **`2.73×` (`10.77 -> 3.95 ms`)**; vectorized `ihc_post_scatter_f32` cuts **`3.05×` (`1.98 -> 0.65 ms`)**, and fused 512E router+plan saves **`1.01 ms`**.

## When Needed (Trigger)
- Latent KV attention (`kv_lora = 512, qk_rope = 64` -> `576` cols/row) on Apple10 Metal 4 (`mla_attend_tensor_f16`, `.tensor` sidecar in `genie-tensor.metallib`) vs Apple8/generic (`mla_attend_flash_bm16_f16` / `mla_attend_generic_f16`).
- Top-k sparse indexers (`dsa_idx_score_f32`, `dsa_idx_select_i32`) sorting FP32 scores containing `+0.0f` and `-0.0f` into 8-bit radix histograms.
- Wide multi-stream hidden reductions (`M >= 16` or `4 * hidden >= 8192`) on high-core-count `apple8` GPUs (`ihc_pre_reduce_splitk_part_f32`).
- Sparse MoE with `256 < E <= 512` or `ClampedSwiGlu` bounded gating (`min(silu(gate), limit) * clamp(up, -limit, limit)`).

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
- **`top_k = 16` BF16 `moe_combine_topk_bf16` cancellation noise**: Summing `16` BF16 expert outputs of opposite signs produces elementwise cancellation spikes in synthetic fixtures; validate `moe_combine_topk_bf16` using relative L2 error (`rel_l2`) + cosine similarity (`cos_sim >= 0.999`) alongside strict `ClampedSwiGlu` negative controls (`limit`-exceeding weights so unclamped `SwiGlu` fails immediately).
- **`ClampedSwiGlu` NaN preservation**: Use ternary comparison `(silu(g) < limit) ? silu(g) : limit` + `(u < -limit) ? -limit : ((u > limit) ? limit : u)` rather than `clamp(...)`/`fmin(...)` if `NaN` propagation must match CPU IEEE-754 ordering under `-ffast-math`.
- **`.tensor` sidecar requirement**: Shaders importing `metal_tensor` (`nn_mla_tensor.metal`, `nn_linear_tensor.metal`, `nn_quant_tensor.metal`, `nn_vision_tensor.metal`) MUST carry a matching `<stem>.tensor` file so `hack/lib/build-metallib.sh` routes them exclusively into `genie-tensor.metallib` (`-std=metal4.0`) instead of breaking Apple7–Apple9 builds in `genie.metallib`.

## Verification & Provenance
- `make verify && make verify gate` (`mla_absorbed`, `dsa_indexer`, `ihc_engram`, `moe_e512_clamped`, `19/19 PASS` + negative-control rejections) + `cargo test -p metal --test test_mla_dsa_kernels` + `cargo test -p metal --lib moe_512_experts_router_and_clamped_swiglu_gemv_gemm_tensor_parity` on Apple M5 Max (`40c`, `apple10`/`metal4`) and Apple M2 Ultra (`60c`–`76c`, `apple8`).
