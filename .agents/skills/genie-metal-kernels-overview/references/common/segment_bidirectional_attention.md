# Bidirectional Segment Attention (`cu_seqlens` Online Softmax & Register Budget)

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3` / `metal4`
> Status: `✅ Verified`

## Purpose
Eliminate global-memory output read-modify-write traffic and scalar FP32 dot-product bottlenecks in bidirectional `cu_seqlens` segment attention (`[rows, heads, head_dim]`, FP32) using `simdgroup_half8x8` FlashAttention-2 MMA (`rows >= 64`, `D ∈ {64, 72, 80, 96, 128}`) with a barrier-free `float4` online-softmax fallback for short/unaligned segments.

## Hardware Fact & Roofline
- Workload geometry: bidirectional multi-head self-attention inside variable-length segments (`cu_seqlens`).
  - **MMA FlashAttention-2 (`vision_seg_attention_mma_d{64,72,80,96,128}`, `rows >= 64`)**: `256` threads (`8` simdgroups, `BQ = 64` query rows, `BK = 32` keys) dispatched as whole threadgroups `(heads, ceil_div(rows, 64), 1)`. Each simdgroup keeps `Qf[DT]` (`simdgroup_half8x8`) and `Of[DT]` (`simdgroup_matrix<float, 8, 8>`) resident in registers (`DT = D / 8`) while cooperatively staging one `32 × (D + 8)` `half` K/V tile in TG SRAM (`5 KiB` at `D = 72`, `8.5 KiB` at `D = 128`). Online softmax (`exp2` + `simd_shuffle_xor(1)`/`(8)`) and output accumulation remain in FP32; multi-segment straddling blocks and non-multiple-of-64 tails are masked per key.
  - **Vectorized FP32 fallback (`vision_seg_attention`, `rows < 64` or unsupported `head_dim`)**: `1` thread per `(row, head)`, dispatched as `dispatch_threads((rows, heads, 1), (64, 1, 1))`, barrier-free for exact FP32 accuracy (`max_abs <= 1e-5`).
- Compute & traffic at `rows = 4096, heads = 16, head_dim = 72`:
  - Exact attention FLOPs per layer: `4 * 4096^2 * 16 * 72 = 77.3 GFLOPs` (`27` layers = `2.09 TFLOPs`) `[INFERRED]`.
  - Naive 2-pass scalar kernel with global `out[d]` RMW: `~385 GB/layer` traffic `[INFERRED]`.
  - Single-pass `float4` online softmax (`acc[18]` in regs, `q4` L1-streamed): `~0.25 GB/layer` traffic, FP32 ALU bound (`~3.7 TFLOPS`).
  - `simdgroup_half8x8` FlashAttention-2 (`BQ = 64, BK = 32`, `5 KiB` TG SRAM): `64×` query reuse per K/V tile load, shifting from FP32 ALU to HMMA tensor throughput (`11.82 TFLOPS`).
- `[MEASURED]` Apple M5 Max (`40` GPU cores, `apple10 / metal4`, macOS `26.6.2`, `rows = 4096, H = 16, D = 72`, `27` layers = `2.09 TFLOPs`):
  - Naive 2-pass scalar + global `out[d]` RMW: **`284.52 ms/layer`** (`0.27 TFLOPS`; `27` layers = `7,682.1 ms`).
  - Single-pass 4-key `float4` online softmax (`q_reg[18]` + `acc[18]` pinned, `~184` regs/thread): **`34.61 ms/layer`** (`2.23 TFLOPS`, `8.22×`).
  - Single-pass 4-key `float4` online softmax (`acc[18]` in regs + L1-streamed `q4`, `~104` regs/thread): **`20.97–22.58 ms/layer`** (`3.43–3.69 TFLOPS`, `27` layers = `566–610 ms`, `13.57×`).
  - **`simdgroup_half8x8` FlashAttention-2 (`vision_seg_attention_mma_d72`, `BQ = 64, BK = 32`)**: **`6.54 ms/layer`** (`11.82 TFLOPS`; `27` layers = **`176.56 ms`**, **`3.45×`** vs `float4` online softmax, **`43.5×`** vs naive 2-pass). Total 27-block dense + attention tower GPU sum: **`318.06 ms`** (`100.0%` greedy parity).
  - **Apple10 Metal 4 `matmul2d` FlashAttention-2 (`vision_seg_attention_tensor_d72` / `vision_seg_attention_tensor_fast_d{64,72}`, `M = 32, N = 128, D = 72, DQ = 80`, `24.25 KiB` TG SRAM, head-major BF16 Q/K/V planes from `vision_qkv_rope_bf16` / `vision_qkv_rope_precomp_bf16`)**: Initial `matmul2d` FlashAttention-2 hit `3.12 ms/layer` (`84.36 ms` across `27` layers), and optimizing `nn_vision_tensor.metal` with (1) hardware `fast::exp2` (`scale_log2`), (2) a `#pragma unroll` branchless interior tile path (`tg_single_seg && tile_k_base >= tg_k_start && tile_k_base + N <= tg_k_end`), (3) `#pragma unroll` compile-time coordinate folding on `running` (`get_multidimensional_index`) + `threadgroup uint any_rescale` skip when no row in the 32-row tile raised `running_max`, and (4) `op_set` (`mode::multiply` on `chunk == 0`) + vectorized cooperative `out_ct.store` / `out_ct.load + out_ct.store` on full interior tiles in `vision_bf16_matmul_tensor_impl` (`28.05 ms` vs `35.75 ms` `-21.5%` on residual projections, 0-ULP IEEE-754 order preserved) drops 27-layer attention to **`63.20 ms` (`2.34 ms/layer`, `33.0 TFLOPS`, `-25.1%`)** and the **entire end-to-end 27-block × 4096-patch visual tower** (patchify, bilinear position embedding, RoPE precomputation, 27 blocks, and 2×2 merger) from `157–160 ms` to **`130.47 ms` (`-18.6%`)** on M5 Max (`100.0%` greedy parity). `[MEASURED]`
    - **Refuted Apple10 FlashAttention-2 tile alternatives (`27L × 4096 × 16H × D=72`, `[MEASURED]`)**:
      - `M = 32, N = 64` (`12.25 KiB`, 2 TGs/core): **`98.36 ms`** (`+16.6%` slower — halving K-tile doubles K/V loop count and `running` rescaling work, outweighing 2× TG occupancy).
      - `M = 64, N = 64` (`16.5 KiB` aliased score/prob SRAM): **`121.99 ms`** (`+44.6%` slower) in isolated attention and **`+63.5 ms` end-to-end ViT regression (`160.3 ms -> 223.8 ms`)** in `vision_seg_attention_tensor_fast_d72` — doubling tile iterations (`64` vs `32`) doubles `scores.store` + `threadgroup_barrier` + `running` FP32 register footprint and rescale passes.

## When Needed (Trigger)
- Route `rows >= 64` and `D ∈ {64, 72, 80, 96, 128}` to `vision_seg_attention_mma_d{64,72,80,96,128}` (auto-registered in `Device::open` `wrapper_fallbacks` whenever `vision_seg_attention` is requested).
- Keep the barrier-free `float4` (`vision_seg_attention_vec4`) / scalar path for `rows < 64` or arbitrary `head_dim` where FP32 `1e-5` accuracy or non-multiple-of-8 widths are required.

## Data Orchestration & Minimal MSL Pattern
```metal
template <uint VEC_DIM>
inline void vision_seg_attention_vec4(device const float* q,
                                      device const float* k,
                                      device const float* v,
                                      device float* out,
                                      uint row, uint head, uint stride,
                                      uint head_dim, uint start, uint end) {
    const uint stride4 = stride >> 2;
    const uint head_off4 = (head * head_dim) >> 2;
    device const float4* q4 = reinterpret_cast<device const float4*>(q) + row * stride4 + head_off4;
    device const float4* k4_base = reinterpret_cast<device const float4*>(k) + head_off4;
    device const float4* v4_base = reinterpret_cast<device const float4*>(v) + head_off4;
    device float4* o4 = reinterpret_cast<device float4*>(out) + row * stride4 + head_off4;

    const float scale_log2 = rsqrt(float(head_dim)) * 1.4426950408889634f;
    float4 acc[VEC_DIM]; // Register-resident output only (~72 regs at D=72)
    for (uint i = 0; i < VEC_DIM; ++i) acc[i] = float4(0.0f);

    float running_max = -INFINITY;
    float denominator = 0.0f;
    uint other = start;
    for (; other + 3 < end; other += 4) {
        // Stream q4[i] from L1 with 4x reuse across k0..k3 (avoids +72 reg spill/occupancy cliff).
        float4 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint i = 0; i < VEC_DIM; ++i) {
            float4 qi = q4[i];
            d0 = fma(qi, k4_base[(other + 0) * stride4 + i], d0);
            d1 = fma(qi, k4_base[(other + 1) * stride4 + i], d1);
            d2 = fma(qi, k4_base[(other + 2) * stride4 + i], d2);
            d3 = fma(qi, k4_base[(other + 3) * stride4 + i], d3);
        }
        float s0 = ((d0.x + d0.y) + (d0.z + d0.w)) * scale_log2;
        float s1 = ((d1.x + d1.y) + (d1.z + d1.w)) * scale_log2;
        float s2 = ((d2.x + d2.y) + (d2.z + d2.w)) * scale_log2;
        float s3 = ((d3.x + d3.y) + (d3.z + d3.w)) * scale_log2;
        float m_block = max(max(s0, s1), max(s2, s3));
        if (m_block > running_max) {
            float rescale = (running_max == -INFINITY) ? 0.0f : exp2(running_max - m_block);
            running_max = m_block;
            denominator *= rescale;
            for (uint i = 0; i < VEC_DIM; ++i) acc[i] *= rescale;
        }
        float w0 = exp2(s0 - running_max), w1 = exp2(s1 - running_max);
        float w2 = exp2(s2 - running_max), w3 = exp2(s3 - running_max);
        denominator += (w0 + w1) + (w2 + w3);
        for (uint i = 0; i < VEC_DIM; ++i) {
            float4 a = acc[i];
            a = fma(w0, v4_base[(other + 0) * stride4 + i], a);
            a = fma(w1, v4_base[(other + 1) * stride4 + i], a);
            a = fma(w2, v4_base[(other + 2) * stride4 + i], a);
            a = fma(w3, v4_base[(other + 3) * stride4 + i], a);
            acc[i] = a;
        }
    }
    // Tail loop for remaining 0..3 keys, then write o4[i] = acc[i] * (1 / denominator) once.
}
```

## Gotchas & Refutations
- **Refuted — pinning both `q_reg[VEC_DIM]` and `acc[VEC_DIM]` in registers**: At `D = 72` (`VEC_DIM = 18`), holding both arrays consumes `144+` FP32 registers (`~184` total with loop state), cutting Apple10 simdgroup occupancy and causing `34.61 ms` vs `20.97 ms` (`-39.4%` latency when streaming `q4` from L1 across a 4-key unroll) `[MEASURED]`.
- **Non-uniform `dispatch_threads` edge threadgroups**: Because `vision_seg_attention` is dispatched with `dispatch_threads((rows, heads, 1), (64, 1, 1))`, the kernel must stay barrier-free so arbitrary non-multiple-of-64 `rows` (e.g., `rows = 5, 28`) execute safely on every Apple GPU family.
- **First-iteration `-INFINITY` guard**: Checking `(running_max == -INFINITY) ? 0.0f : exp2(running_max - m_block)` avoids `-INF - (-INF)` edge hazards and guarantees exact `0.0f` output on all-zero inputs.
- **FP16 input quantization sensitivity on extreme synthetic logits (`amp = 12.0`)**: Because `Qf`, `K_frag`, and `P` enter `simdgroup_half8x8` as `half`, inputs with `O(100)` dot-product logits shift by `~0.05` before softmax (`max_abs ~ 2.4e-2` vs FP64 at `amp = 12.0`), while standard normalized activations stay within `<= 2e-3` and preserve `100.0%` greedy parity.
- **Residual bottleneck after Metal 4 fused ViT pipeline**: Total 27-block × 4096-patch visual tower GPU time on M5 Max drops to **`156.88 ms`** (`84.36 ms` `vision_seg_attention_tensor_d72` + `68.14 ms` epilogue-fused `bf16_matmul_tensor_*` + `2.54 ms` `vision_qkv_rope_bf16` + `1.84 ms` `vision_layer_norm_bf16`; `8` dispatches/block vs `21`) `[MEASURED]`.
- **Vectorized 128-thread `vision_layer_norm` (`float4` + `simd_sum`)**: Upgrading `vision_layer_norm` from 1 thread/row scalar to 128 threads/row (`4` simdgroups) benefits all Apple7–Apple10+ families; on Apple10, `vision_layer_norm_bf16` fuses the `f32 -> padded BF16` write and executes 54 × 4096 × 1152 norms in `1.84 ms` total `[MEASURED]`.
- **Two-pass LayerNorm threadgroup SRAM WAR race (`vision_layer_norm` & `vision_layer_norm_bf16`)**: Reusing a single `threadgroup float sg_sum[4]` across the mean and variance passes with only one post-write `threadgroup_barrier` (and no post-read barrier before `sg_sum[sg] = sg_sq`) creates a Write-After-Read data race between the 4 simdgroups when `width` loops are short. On Apple M5 Max (`apple10 / metal4`), this produced `2,832` non-deterministic differing bytes across repeated `[1280, 512]` projections (`~3.3e-4` downstream logit drift) and occasional `max_abs = 0.466` transient spikes in multi-block visual forward tests `[MEASURED]`. Splitting variance writes into a separate 16-byte `threadgroup float sg_sq_buf[4]` eliminates the WAR race completely (`0` differing bytes, `0.0` repeated-call and cold-vs-warm drift across `34/34` `make verify` suites) with **zero extra barriers** and zero occupancy loss `[MEASURED]`. (Invalidation trigger: none — WAR hazards in shared memory without a separating barrier are illegal across every Apple GPU family.)
- **Interleaved 2D axial RoPE + LayerScale fused Metal 4 ViT blocks (`D = 64`)**: Vision encoders using interleaved 2D axial RoPE `(2k, 2k+1)` (e.g., `(col+1, row+1)` with trailing `(0, 0)` CLS) and per-channel LayerScale (`out += lambda * (x W^T + b)`) reuse the same Apple10 Metal 4 `vision_seg_attention_tensor_d64` + `bf16_matmul_tensor_*` pipeline via two shape-generic primitives: `vision_qkv_rope_interleaved_bf16` (fused QKV unpack + interleaved 2D axial RoPE + zero-padded head-major BF16 plane packing) and `bf16_matmul_tensor_bias_scaled_residual_f32` (`Epilogue == 4u`, fusing `fma(scale[c], acc + bias[c], *dst)` directly in the `matmul2d` register store without an extra residual-add dispatch). Portable Apple7–Apple9 fallback uses `vision_axial_rope_interleaved` + `vision_scaled_residual_add` + `vision_seg_attention_mma_d64`.
- **Multi-image `cu_seqlens` ViT batching + existing Metal 4 fused ViT (`27L D=1152 H=16 d=72`, `16 × 256×256`)** `[MEASURED]`:
  - Serializing uncached multi-image requests as one independent ViT forward per image wastes GPU launch/epilogue overhead (`16 × 687 = 10,992` dispatches on `16 × 256×256`).
  - Batching uncached images into a single `cu_seqlens`-delimited ViT forward capped by the geometry-derived area ceiling `MAX_PLANNED_AREA / patch_size^2 = 4,096` patch rows (publishing immutable `buffer_view` slices into the image cache) and routing Apple10 through the existing 8-dispatch/block fused Metal 4 ViT pipeline (`vision_seg_attention_tensor_fast_d72` + `BF16_TENSOR_BIAS_*` epilogues, **zero new `.metal` shaders**, **`0 B` extra scratch**) cuts `16 × 256×256` ViT on Apple M5 Max (`apple10 / metal4`, `40c`, `64 GiB`) from **`10,992 -> 221` dispatches (`49.7×` fewer)**, **`204.7 -> 88.2 ms` GPU (`2.32×` faster)**, and end-to-end `16`-image p50 latency from **`356.5 -> 143.0 ms` (`2.49×`, `35.6 -> 51.3 img/s`)**, with `0.0` bit-exact fresh-batched vs cached parity. *(Invalidation / re-evaluation trigger: images whose aggregate patch rows exceed `4,096` naturally partition into multiple batches; `merged_rows % 64 != 0` requires zero-padding or fallback to portable `vision_seg_attention_mma_d*`.)*

## Verification & Provenance
- Metal compile lint: `make lint metallib` → `PASS` (`0` warnings, `apple7`–`apple11` / `mac2`).
- Exact FP64 parity + MMA multi-segment/tail tests: `cargo test --release -p qwen3_5 --lib --features device-tests vision_seg_attention` + `cargo test --release -p qwen3_5 --test vision_step --features device-tests -- --include-ignored` (`9/9 PASS`) + `genie-verify kernels` (`13/13 PASS`).
- Hardware & OS stack verified on: `Apple M5 Max (40c, 64 GiB UMA, apple10 / metal4, macOS 26.6.2)` and `Apple M2 Ultra (76c, 192 GiB UMA, apple8 / metal4, macOS 27.0.1)`.
