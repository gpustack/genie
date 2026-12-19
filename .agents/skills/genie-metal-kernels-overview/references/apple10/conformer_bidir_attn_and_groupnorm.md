# Apple10 Bidirectional Attention (`head_dim ∈ {96, 128, 160}`), `GroupNorm(1, C)`, & Conformer Primitives

> Target family: `apple10` (M5 / M5 Pro / M5 Max / M5 Ultra) · Metal: `metal4` (with `common` fallback kernels noted)
> Status: `✅ Verified`

## Purpose
Accelerate encoder-decoder sequence workloads with non-power-of-two `head_dim ∈ {96, 128, 160}`, deep unnormalized/RMSNorm'd SwiGLU stacks, utterance-wide `GroupNorm(1, C)`, and small-batch GQA causal decoding on Apple10 without triggering 7-bit `bfloat` staging drift, 1-TG occupancy collapse, or stack `alloca` spills.

## Hardware Fact & Roofline
- **Metal 4 `matmul2d` bidirectional FlashAttention-2 (`head_dim ∈ {96, 128, 160}`)**:
  - `96 = 6 × 16`, `128 = 8 × 16`, and `160 = 10 × 16` divide Apple10 Neural Accelerator `16`-element matrix tiles with zero `head_dim` channel padding.
  - Tile configuration: `M = 32`, `N_FULL = 64`, `N_HALF = 32`, `execution_simdgroups<4>` (`128` threads/TG), compile-time unrolled cooperative-tensor loops (`BIDIR_FOR_CT`), static TG SRAM **`18.27 KiB` (`D = 96`) / `20.27 KiB` (`D = 128`) / `24.27 KiB` (`D = 160`)** — all strictly below the `32,768 B` `AGXMetalG17X` ceiling.
  - **10-bit `half` vs 7-bit `bfloat` staging (`IoT = float`)**: `sizeof(half) == sizeof(bfloat) == 2 B`, so upgrading `Q/K/V/probs` threadgroup staging from 7-bit `bfloat` (`2^-7 = 7.8e-3`) to 10-bit `half` (`2^-10 = 9.8e-4`, `8×` finer mantissa precision) keeps identical SRAM bytes while delivering **`5.18×`** speedup over scalar `ExactOnline` on a `48L D=1280 H=8 hd=160 I=3840` encoder (`long_65s` 2-chunk: `59.99 → 11.57 ms`, `align_24s`: `9.83 → 2.70 ms`, **`3.64×`**) at **`56/56` exact greedy parity** (vs `54/56` drift on 7-bit `bfloat` staging) `[MEASURED]`.
- **Mixed-type `half × bfloat → float` TensorOps (`bf16_f16a_matmul_tensor*`) vs SwiGLU `down_proj` precision boundary**:
  - On `48L D=1280 H=8 hd=160 I=3840` native `BF16` encoders, routing RMSNorm'd/bounded projections (`qkv`, `gate_up`, `attn_out`, `pw1/2`, `cross_*`, `lm_head`) through 10-bit `half × bfloat → float` `bf16_f16a_matmul_tensor*` yields **`2.04×`** matmul speedup (`align_24s`: `79.40 → 38.92 ms` split as `19.49 ms` TensorOps + `19.43 ms` `down_proj` MMA) at **`56/56` exact greedy parity** `[MEASURED]`.
  - Unnormalized quadratic SwiGLU products (`SiLU(gate) * up`) fed into `down_proj` require **24-bit FP32 activations (`bf16_matmul_f32_mma`)** across 48-layer deep encoders to avoid outlier rounding drift.
- **Utterance-wide `GroupNorm(1, C)` multi-TG decomposition (`num_groups = 1, C = 1024, T <= 438`)**:
  - A 1-TG-per-group launch (`grid.x = num_groups = 1, B = 1`) occupies **`1 / 40` GPU cores (`2.5%` occupancy)** on Apple M5 Max and spends `15.60–22.83 ms` (`4` dispatches, `3.90–5.71 ms/dispatch`, `42.4%` of `24L` / `26.2%` of `48L` forced-alignment GPU time) largely on `1.35M–1.86M` 64-bit `ulong /` and `ulong %` software divisions `[MEASURED]`.
  - Practical UMA bandwidth Roofline for `4` stages × `3` passes × `438 × 1024 × 4 B ≈ 21.5 MiB` at `~546 GB/s` is `~0.04 ms` (`~0.08 ms` with launch overhead) `[INFERRED]`.
  - Division-free `float4` 3-pass multi-TG reduction (`MASKED_GN_T_BLOCK = 32`, kernels `masked_group_norm_{sum,var,scale}_f32`) saturates all 40 cores with exact two-pass FP32 mean-then-variance stability (`max_abs_err <= 1e-6`), cutting `align_24s` from **`15.60 → 0.08 ms` (`195×`)** and `long_65s` from **`22.65–22.83 → 0.16 ms` (`142×`)** `[MEASURED]`.
- **Register-resident 1-pass `float4` online-softmax GQA causal decode (`decode_causal_attn_online_f32`)**:
  - Legacy 2-pass single-simdgroup attention (`grid.x = 8` Q heads = `20%` occupancy, scalar strided loads, private `float[16]` stack array) spends `147.91 ms` (`long_65s`) and `130.13 ms` (`conc_c8`) `[MEASURED]`.
  - 4-simdgroup (`128` threads/TG) KV-split online softmax with `float4 qv, acc` register-resident at `head_dim = 128` (`32 × 4 = 128`, coalesced `128-bit` loads, `2.1 KiB` TG SRAM merge) cuts `long_65s` from **`147.91 → 5.44 ms` (`27.2×`)** (`BF16`: `149.02 → 6.19 ms`) and `conc_c8` from **`130.13 → 3.36 ms` (`38.7×`)** (`BF16`: `130.50 → 3.39 ms`) `[MEASURED]`.
- **GPU `log_softmax_gather_cols_f32` (CTC target-column gather)**:
  - Computing full-vocab (`438 × 14,965`) `log_softmax` on CPU after a `26.2 MiB` D2H copy costs `12.89 ms/chunk` (`25.8 ms` for 2 chunks) `[MEASURED]`.
  - Computing exact full-vocabulary `max` + `precise::exp/log` `logsumexp` on GPU (`256` threads/TG, `1` TG/row) and writing back only `num_cols <= 128` target columns (`224 KiB`, `117×` smaller D2H transfer) drops `align_24s` to **`0.11–0.12 ms` (`117×`)** and `long_65s` to **`0.16 ms` (`161×`)** `[MEASURED]`.
- **Zero-extra-SRAM `simdgroup_store` epilogue reuse (Conv2d / dilated Conv1d)**:
  - `conv2d_pw_k1s1_f32` (`w_tile[64][33] + x_tile[32][33]`, **`12.38 KiB`** TG SRAM) and `conv1d_dilated_dense_f32` (`x_tap[32][33] + w_tap_t[32][65]`, **`12.25 KiB`** TG SRAM) reuse the weight staging tile after a `threadgroup_barrier` for `simdgroup_store` epilogue staging, avoiding manual lane-coordinate bit-twiddling while keeping static TG SRAM `<= 12.4 KiB` `[MEASURED]`.
- **Zero-copy sibling activation sharing (`RawF16Act`)**:
  - Keeping zero-copy `mmap` encoder sibling projections (`gate`+`up`, `q`+`k`+`v`) as `Separate` views and sharing one `encode_f32_to_f16_into` conversion eliminates `3.4×–5.2×` Peak RSS double-residency (`1.45/1.12/0.96 → 0.28 GiB` on `48L` quantized shards; `0.41/0.34/0.32 → 0.18–0.19 GiB` on `24L`) while retaining `~99%` of stacked long-form throughput `[MEASURED]`.

## When Needed (Trigger)
- Bidirectional encoder self-attention with `head_dim ∈ {96, 128, 160}` on `apple10` (`Metal 4`) — route `bidir_attn_tensor_d{96,128,160}_{bf16,f32}` (and fall back to `bidir_attn_mma_d{96,128,160}_{f32,bf16}` `10-bit half` `6.50 / 8.50 / 10.50 KiB` TG SRAM on non-TensorOps families).
- `GroupNorm(num_groups, C)` whenever `batch_size * num_groups < GPU core count` (especially `num_groups = 1` utterance-wide normalization).
- Small-batch (`B = 1..8`, `head_dim = 128`) GQA causal decoder attention and sparse target-column CTC `log_softmax` gather (`num_cols << vocab_size`).
- Native `BF16` deep encoders (`L >= 24`): route bounded projections to `bf16_f16a_matmul_tensor*`; keep quadratic SwiGLU `down_proj` on `bf16_matmul_f32_mma`.
- **When NOT to use**:
  - Do NOT route `IoT = float` `bidir_attn_tensor` through 7-bit `bfloat` staging.
  - Do NOT route `num_groups = 1` through a `grid.x = num_groups` single-TG reduction kernel.
  - Do NOT route `bf16_matmul_tensor` (7-bit `bfloat` activations) on deep precision-sensitive encoders (`56/56 → 55/56`, `170 ms` boundary drift `[MEASURED]`).
  - Do NOT route sub-512-frame (`T <= 438`) biased encoders to ANE on `apple10` (see Refutations below).

## Data Orchestration & Minimal MSL Pattern
```metal
// 1. 10-bit `half` staging specialization for `IoT = float` (identical 2 B/elem SRAM vs bfloat).
template <typename IoT>
struct BidirStageType {
    using type = bfloat;
    using vec4_type = bfloat4;
};
template <>
struct BidirStageType<float> {
    using type = half;
    using vec4_type = half4;
};

// 2. Compile-time unroll macro avoids `!llvm.loop` branches & `alloca` in Metal 4.0 tensor ops.
#define BIDIR_CT8(M, B) \
    M((B) + 0) M((B) + 1) M((B) + 2) M((B) + 3) \
    M((B) + 4) M((B) + 5) M((B) + 6) M((B) + 7)
#define BIDIR_FOR_CT(D, M)         \
    if constexpr ((D) == 96u) { BIDIR_CT24(M) } \
    else if constexpr ((D) == 128u) { BIDIR_CT32(M) } \
    else { BIDIR_CT40(M) }

// 3. Register-resident 1-pass `float4` online-softmax GQA causal decode (head_dim == 128, 4 SG).
const float4 qv = *reinterpret_cast<device const float4*>(q + q_base + (ulong(lane) << 2ul));
float m_sg = -INFINITY, l_sg = 0.0f;
float4 acc = float4(0.0f);
for (uint t = sg; t < kv_len; t += 4u) {
    const ulong kv_off = kv_b_base + ulong(t) * kv_stride_t + (ulong(lane) << 2ul);
    const float4 kv = *reinterpret_cast<device const float4*>(k_cache + kv_off);
    const float score = simd_sum(dot(qv, kv)) * p.scale;
    const float m_new = fmax(m_sg, score);
    const float alpha = (m_sg > -INFINITY) ? precise::exp(m_sg - m_new) : 0.0f;
    const float prob = precise::exp(score - m_new);
    l_sg = fma(l_sg, alpha, prob);
    m_sg = m_new;
    const float4 vv = *reinterpret_cast<device const float4*>(v_cache + kv_off);
    acc = fma(vv, float4(prob), acc * alpha);
}
// Merge 4 simdgroups via 2.1 KiB SRAM: sg_m[4], sg_l[4], sg_acc[4][32].

// 4. Division-free multi-TG GroupNorm partial sum (`MASKED_GN_T_BLOCK = 32`, grid `(t_blocks, G, B)`).
for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
    const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
    for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
        const float4 v = *reinterpret_cast<device const float4*>(x + row_off + (ulong(c4) << 2ul));
        local_sum += (v.x + v.y) + (v.z + v.w);
    }
}
```

## Gotchas & Refutations
- **MSL `threadgroup` array declaration rule**: `threadgroup` arrays cannot be declared inside a `static inline` helper called by a `kernel void` (compiler error: `variables in the threadgroup address space cannot be declared in a non-qualified function`). Declare them directly inside the `kernel void` wrapper and pass pointers, or make the template itself a `kernel void` entry point (`nn_bidir_attn_tensor.metal::bidir_attn_tensor_impl`).
- **MSL `-Wunused-const-variable` under `-Werror`**: Even `constant uint *_ACT_NONE = 0u;` fails under `-Wall -Wextra -Werror` if only non-zero branches reference constants; explicitly handle or reference every constant.
- **Pre-SROA `alloca [8 x float]` despite `#pragma unroll`**: In `nn_bidir_attn_tensor.metal`, a 2-iteration `for` loop over `float logits[8]` left `alloca [8 x float]` with dynamic GEP indices in LLVM IR (`xcrun metal -std=metal4.0 -O3 -S -emit-llvm`). Replacing it with explicit `float4` variables (`l0/l1`, `exps0/exps1`) eliminated stack `alloca` completely.
- **Refuted — 7-bit `bfloat` staging / activations on deep encoders (`48L D=1280 H=8 hd=160 I=3840`)**: `bfloat`-staged `bidir_attn_tensor_d160_f32` dropped exact parity `56/56 → 54/56` and ran slower (`266.89` vs `255.91 ms` `B = 1` vs `HalfMma`) when `IoT = float` disabled the 64-key direct-DMA path; `bf16_matmul_tensor` (7-bit `bfloat` activations) dropped parity `56/56 → 55/56` with `170 ms` boundary drift `[MEASURED]`. Replaced by 10-bit `half` staging (`5.18×`, `56/56`) + `bf16_f16a_matmul_tensor*` (`2.04×`, `56/56`, keeping `down_proj` on `bf16_matmul_f32_mma`). *Re-evaluation trigger*: future matrix units supporting `FP16`-mantissa-equivalent or wider native `BF16`/FP32 tensor staging without precision loss.
- **Refuted — ANE heterogeneous offload for sub-512-frame biased encoders on `apple10`**: Workloads with `T <= 438 < MIN_ROWS = 512`, `D ∈ {768, 1280}` (`% 2560 != 0`), `I ∈ {2304, 3840}` (`% 512 != 0`), additive `mlp_bias = true`, and `48–96` sequential FFN sub-blocks violate ANE tile/bias invariants and cannot absorb `~2.5–3%` per-subblock W8A8+FWHT RMS error. On 40-core M5 Max, Metal 4 TensorOps already executes all `96` FFN sub-blocks in `26.3 ms/chunk` (`52.56 ms` across 2 chunks) versus `u = 0.15–0.26` ANE UMA contention and `20–52 s` cold MIL compile `[MEASURED]`. *Re-evaluation trigger*: `<= 10`-core non-`apple10` SoCs with `B * T >= 876` batched chunks and bias-preserving FP16 MIL graphs.
- **Refuted — 4-bit (`Q4G64`) quantization of early stem Macaron FFNs (`layers 0..=8`) on compact `D = 768` encoders (`24L D=768 H=8 hd=96 I=2304`)**: Final-layer semantic WER holds (`-0.04 pp` English, `-0.29 pp` multilingual) while intermediate-layer frame-level CTC boundary F1 drops **`> 1.50 pp`** (`+1.90 pp` drop, driven by CJK drift) and zero-energy `30 s` silence enters a repetition loop (`12.5%`). Promoting only stem FFNs (`0..=8`) to `Q5G64` and the final encoder FFN (`L - 1`) to `Q6G64` (`+4.0%` shard bytes, `4.26 bpw` effective) restores all timestamp (`+1.39 pp <= 1.50 pp`) and silence (`0.0%`) gates `[MEASURED]`. *Re-evaluation trigger*: quantization-aware training (QAT) or higher-group-granularity (`G <= 32`) / outlier-rotated weights verified against frame-level boundary F1.

## Verification & Provenance
- `make build metallib && python3 hack/lib/verify-metallib.py` (`0` warnings across Metal 3.1 + Metal 4.0 archives, `fresh`).
- `MTL_DEBUG_LAYER=1 cargo test -p metal conformer`: `PASS` (zero Metal API Validation warnings).
- `make verify` (`36 / 36` suites, `conformer_asr` `104` cases vs FP64 reference, `max_abs = 0.003905654 <= 0.015`) + `make verify negative-control` (`PASS`, rejects perturbed output) + `make verify roofline` + `make verify roofline-negative-control`.
- Live parity under `MTL_DEBUG_LAYER=1` (`56/56` exact greedy parity on both `24L D=768` and `48L D=1280` `BF16` checkpoints, `[4s, 34s]` mask-bleed `0.000000e0`, batched `M = 4` vs serial `B = 1` `4/4`).
- Verified on Apple M5 Max (`40c`, `64 GiB` UMA, `apple10`, `metal4`).
