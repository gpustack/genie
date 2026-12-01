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

## Verification & Provenance
- `make verify && make verify gate` (`mla_absorbed`, `dsa_indexer`, `ihc_engram`, `19/19 PASS` + negative-control rejections) + `cargo test -p metal --test test_mla_dsa_kernels` on Apple M5 Max (`40c`, `apple10`/`metal4`) and Apple M2 Ultra (`60c`–`76c`, `apple8`).
