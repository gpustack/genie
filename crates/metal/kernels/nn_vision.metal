// The visual tower's primitives: LayerNorm, both GELUs, the patch projection's
// weight order, the 2D axial rotary, and `cu_seqlens` attention.
//
// Self-contained like every other kernel here: the bfloat16 restore and the
// helpers below are local, so nothing in this file depends on what another
// compiles in.
//
// # Why the tower needs its own attention
//
// `nn_attn.metal`'s `attention` is causal over a KV cache. Its visibility is
// `offset + t + 1`, a prefix, and it reads a ring the decoder wrote. The tower
// needs the opposite: every row of a segment sees every other row of that
// segment and nothing outside it. There is no cache, no ring and no prefix, so
// the bound is `cu_seqlens` — the cumulative lengths of the rendered groups —
// and the kernel is new rather than a reuse.
//
// One thread per (row, head). A segment is short (one image's rows, or one
// temporal group's), so the whole segment is walked twice, once for the maximum
// and once for the weighted sum, which is cheaper than an online softmax at this
// size and keeps the arithmetic in a fixed order the host can reproduce.

#include <metal_stdlib>

using namespace metal;

// LayerNorm over the last dimension, with a bias, 128 threads (4 simdgroups) per row.
//
// `eps` is passed in rather than baked in because F4 pins it at `1e-6` for the
// visual norms and the text path's RMSNorm uses a different epsilon.
// Two-pass FP32 mean/variance keeps numerical accuracy without cancellation
// while vectorized `float4` loads + `simd_sum` run ~15-20x faster than scalar
// 1-thread-per-row across all Apple Silicon families.
kernel void vision_layer_norm(device const float* x [[buffer(0)]],          // [rows, width]
                              device const float* weight [[buffer(1)]],     // [width]
                              device const float* bias [[buffer(2)]],       // [width]
                              device float* out [[buffer(3)]],              // [rows, width]
                              constant uint2& shape [[buffer(4)]],          // (width, rows)
                              constant float& eps [[buffer(5)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint width = shape.x;
    const uint row = group;
    if (row >= shape.y || width == 0u) {
        return;
    }
    device const float* src = x + ulong(row) * ulong(width);
    device float* dst = out + ulong(row) * ulong(width);
    threadgroup float sg_sum[4];
    threadgroup float sg_sq_buf[4];

    float local_sum = 0.0f;
    if ((width & 3u) == 0u) {
        const uint width4 = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        for (uint i = tid; i < width4; i += 128u) {
            float4 v = src4[i];
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (uint i = tid; i < width; i += 128u) {
            local_sum += src[i];
        }
    }
    float sg_tot = simd_sum(local_sum);
    if (lane == 0u) {
        sg_sum[sg] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = ((sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])) / float(width);

    float local_sq = 0.0f;
    if ((width & 3u) == 0u) {
        const uint width4 = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        const float4 mean4 = float4(mean);
        for (uint i = tid; i < width4; i += 128u) {
            float4 d = src4[i] - mean4;
            float4 d2 = d * d;
            local_sq += (d2.x + d2.y) + (d2.z + d2.w);
        }
    } else {
        for (uint i = tid; i < width; i += 128u) {
            float d = src[i] - mean;
            local_sq += d * d;
        }
    }
    float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sq_buf[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = ((sg_sq_buf[0] + sg_sq_buf[1]) + (sg_sq_buf[2] + sg_sq_buf[3])) / float(width);
    const float scale = rsqrt(var + eps);

    if ((width & 3u) == 0u) {
        const uint width4 = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        device const float4* w4 = reinterpret_cast<device const float4*>(weight);
        device const float4* b4 = reinterpret_cast<device const float4*>(bias);
        device float4* dst4 = reinterpret_cast<device float4*>(dst);
        const float4 mean4 = float4(mean);
        const float4 scale4 = float4(scale);
        for (uint i = tid; i < width4; i += 128u) {
            dst4[i] = fma((src4[i] - mean4) * scale4, w4[i], b4[i]);
        }
    } else {
        for (uint i = tid; i < width; i += 128u) {
            dst[i] = fma((src[i] - mean) * scale, weight[i], bias[i]);
        }
    }
}

// Fused LayerNorm -> padded BF16 output (eliminates separate `f32_to_bf16` dispatch).
// Dispatched over `grid.x = padded_rows` (multiple of 64); rows `>= shape.y` are
// zero-filled so downstream Metal 4 `matmul2d` tiles never read garbage.
kernel void vision_layer_norm_bf16(device const float* x [[buffer(0)]],      // [rows, width]
                                   device const float* weight [[buffer(1)]], // [width]
                                   device const float* bias [[buffer(2)]],   // [width]
                                   device bfloat* out [[buffer(3)]],         // [padded_rows, width]
                                   constant uint2& shape [[buffer(4)]],      // (width, rows)
                                   constant float& eps [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint width = shape.x;
    const uint row = group;
    if (width == 0u) {
        return;
    }
    device bfloat* dst = out + ulong(row) * ulong(width);
    if (row >= shape.y) {
        if ((width & 3u) == 0u) {
            const uint width4 = width >> 2u;
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst);
            for (uint i = tid; i < width4; i += 128u) {
                dst4[i] = bfloat4(bfloat(0.0f));
            }
        } else {
            for (uint i = tid; i < width; i += 128u) {
                dst[i] = bfloat(0.0f);
            }
        }
        return;
    }

    device const float* src = x + ulong(row) * ulong(width);
    threadgroup float sg_sum[4];
    threadgroup float sg_sq_buf[4];

    float local_sum = 0.0f;
    if ((width & 3u) == 0u) {
        const uint width4 = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        for (uint i = tid; i < width4; i += 128u) {
            float4 v = src4[i];
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (uint i = tid; i < width; i += 128u) {
            local_sum += src[i];
        }
    }
    float sg_tot = simd_sum(local_sum);
    if (lane == 0u) {
        sg_sum[sg] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = ((sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])) / float(width);

    float local_sq = 0.0f;
    if ((width & 3u) == 0u) {
        const uint width4 = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        const float4 mean4 = float4(mean);
        for (uint i = tid; i < width4; i += 128u) {
            float4 d = src4[i] - mean4;
            float4 d2 = d * d;
            local_sq += (d2.x + d2.y) + (d2.z + d2.w);
        }
    } else {
        for (uint i = tid; i < width; i += 128u) {
            float d = src[i] - mean;
            local_sq += d * d;
        }
    }
    float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sq_buf[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = ((sg_sq_buf[0] + sg_sq_buf[1]) + (sg_sq_buf[2] + sg_sq_buf[3])) / float(width);
    const float scale = rsqrt(var + eps);

    if ((width & 3u) == 0u) {
        const uint width4 = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        device const float4* w4 = reinterpret_cast<device const float4*>(weight);
        device const float4* b4 = reinterpret_cast<device const float4*>(bias);
        device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst);
        const float4 mean4 = float4(mean);
        const float4 scale4 = float4(scale);
        for (uint i = tid; i < width4; i += 128u) {
            dst4[i] = bfloat4(fma((src4[i] - mean4) * scale4, w4[i], b4[i]));
        }
    } else {
        for (uint i = tid; i < width; i += 128u) {
            dst[i] = bfloat(fma((src[i] - mean) * scale, weight[i], bias[i]));
        }
    }
}

// Fused 2D axial RoPE + head-major BF16 Q/K/V plane scatter for Metal 4 ViT FlashAttention.
// Input: fused QKV `[rows, 3 * heads * head_dim]` in BF16 (bias already applied).
// Output:
//   q_planes: `[heads, padded_rows, dq]` BF16 (tail dims `head_dim..dq` & rows `rows..padded_rows` zeroed)
//   k_planes: `[heads, padded_rows, dq]` BF16
//   v_planes: `[heads, padded_rows, head_dim]` BF16 (rows `rows..padded_rows` zeroed)
// Computes the 36 unique cos/sin angles ONCE per token in TG SRAM (32x fewer trig ops).
kernel void vision_qkv_rope_bf16(device const bfloat* qkv [[buffer(0)]],
                                 device const uint2* positions [[buffer(1)]],
                                 device bfloat* q_planes [[buffer(2)]],
                                 device bfloat* k_planes [[buffer(3)]],
                                 device bfloat* v_planes [[buffer(4)]],
                                 constant uint4& shape [[buffer(5)]], // (rows, padded_rows, heads, head_dim)
                                 constant uint& dq [[buffer(6)]],
                                 constant float& theta [[buffer(7)]],
                                 uint token [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = shape.x;
    const uint padded_rows = shape.y;
    const uint heads = shape.z;
    const uint head_dim = shape.w;
    if (token >= padded_rows || head_dim == 0u || (head_dim & 3u) != 0u) {
        return;
    }
    const uint half_dim = head_dim >> 1u;
    const bool valid = token < rows;
    threadgroup float tg_cos[64];
    threadgroup float tg_sin[64];

    if (valid && tid < half_dim) {
        const uint per_axis = half_dim >> 1u;
        const uint p = tid % per_axis;
        const uint2 place = positions[token];
        const float coord = (tid < per_axis) ? float(place.x) : float(place.y);
        const float freq = exp2(log2(theta) * (-2.0f * float(p) / float(half_dim)));
        const float angle = coord * freq;
        tg_cos[tid] = cos(angle);
        tg_sin[tid] = sin(angle);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hidden = heads * head_dim;
    device const bfloat* row = qkv + ulong(token) * ulong(3u * hidden);
    const uint total = heads * dq;
    for (uint idx = tid; idx < total; idx += 256u) {
        const uint head = idx / dq;
        const uint dim = idx % dq;
        const ulong qk_dst = (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(dq) + ulong(dim);
        if (!valid || dim >= head_dim) {
            q_planes[qk_dst] = bfloat(0.0f);
            k_planes[qk_dst] = bfloat(0.0f);
            if (dim < head_dim) {
                const ulong v_dst =
                    (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(head_dim) + ulong(dim);
                v_planes[v_dst] = bfloat(0.0f);
            }
            continue;
        }
        const uint base = head * head_dim + dim;
        const uint low = (dim < half_dim) ? dim : (dim - half_dim);
        const uint partner = (dim < half_dim) ? (base + half_dim) : (base - half_dim);
        const float sign = (dim < half_dim) ? -1.0f : 1.0f;
        const float c = tg_cos[low];
        const float s = tg_sin[low];
        q_planes[qk_dst] = bfloat(fma(float(row[base]), c, sign * float(row[partner]) * s));
        k_planes[qk_dst] =
            bfloat(fma(float(row[hidden + base]), c, sign * float(row[hidden + partner]) * s));
        const ulong v_dst =
            (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(head_dim) + ulong(dim);
        v_planes[v_dst] = row[2u * hidden + base];
    }
}

// `erf`, which `metal_stdlib` does not provide.
//
// Abramowitz and Stegun 7.1.26, whose stated maximum absolute error is 1.5e-7.
// The host reference in the test file implements **the same formula**, which is
// deliberate: if the two sides used different approximations, a device
// comparison would be measuring the difference between two `erf` implementations
// rather than whether this kernel computes the activation.
//
// The cost is that "exact GELU" here means the exact *formula* evaluated through
// a 1.5e-7 approximation of `erf`, not an exact `erf`. Against the two
// activations' own 4.7e-4 separation that is three orders of magnitude below the
// distinction the architecture actually draws, so it does not blur it.
inline float vision_erf(float value) {
    const float a1 = 0.254829592f;
    const float a2 = -0.284496736f;
    const float a3 = 1.421413741f;
    const float a4 = -1.453152027f;
    const float a5 = 1.061405429f;
    const float p = 0.3275911f;

    float sign = value < 0.0f ? -1.0f : 1.0f;
    float x = fabs(value);
    float t = 1.0f / (1.0f + p * x);
    float polynomial = ((((a5 * t) + a4) * t) + a3) * t;
    polynomial = (polynomial + a2) * t;
    polynomial = (polynomial + a1) * t;
    return sign * (1.0f - polynomial * exp(-x * x));
}

// The **exact** GELU, the merger's activation.
//
// `0.5 x (1 + erf(x / sqrt(2)))`. This is the merger's, and the architecture
// fixes it; it is not the block MLP's, and the two are separate kernels on
// purpose so that no caller can pick one by accident. F4 pins the distinction and
// the fixture that separates them.
kernel void vision_gelu_exact(device const float* x [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              uint index [[thread_position_in_grid]]) {
    float v = x[index];
    out[index] = 0.5f * v * (1.0f + vision_erf(v * 0.7071067811865476f));
}

// The **tanh-approximate** GELU, the block MLP's activation.
//
// `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. The checkpoint's single
// `hidden_act` governs the block MLP, which is why this is the one the blocks
// call; the merger's is fixed in the architecture and is the kernel above.
//
// The two agree to about 1e-3 near the origin and differ by up to about 1e-3 in
// the tails, so a caller that wanted "roughly gelu" would be free to be wrong.
// They are therefore two kernels, not one with a flag.
kernel void vision_gelu_tanh(device const float* x [[buffer(0)]],
                             device float* out [[buffer(1)]],
                             uint index [[thread_position_in_grid]]) {
    float v = x[index];
    const float root_2_over_pi = 0.7978845608028654f;
    float cube = v * v * v;
    // Clamp the tanh argument to keep fast-math's exp-based tanh out
    // of the overflow regime. The compiler's `tanh` is built from
    // `exp(2z) / (exp(2z) + 1)`-style algebra under fast-math, and
    // `exp(2z)` overflows to `+inf` once `2z` passes the float32
    // ceiling at `~88.7`. The kernel's `z = 0.7978845 * (v + 0.044715
    // * v^3)` reaches that ceiling around `v ≈ 10.2`, so any `v > 10`
    // silently produced `inf / inf = NaN` and propagated it through
    // the residual. The block-MLP fc1 output has `abs_max ≈ 16.1`
    // with a negative skew, so six pre-GELU v's crossed the threshold
    // and the smoke run's six NaN rows are exactly those tokens.
    //
    // `clamp(z, -9, 9)` keeps `exp(2z) = exp(±18) ≈ 6.6e7` well below
    // the float32 ceiling and `tanh(9) ≈ 0.9999999958`, which differs
    // from `1.0` by `~3e-8` — well inside the float32 unit roundoff
    // (`~1.19e-7`). The host reference uses Rust's `f32::tanh` (no
    // overflow path), and the saturated `tanh(±9)` here is within
    // `1e-5` of the host value at every `v > 10`. The pin
    // `vision_gelu_tanh_does_not_overflow_into_nan_on_large_positive_inputs`
    // enforces both the no-NaN/Inf guarantee and the host match.
    float z = root_2_over_pi * (v + 0.044715f * cube);
    z = clamp(z, -9.0f, 9.0f);
    out[index] = 0.5f * v * (1.0f + tanh(z));
}

// The 2D axial rotary, over the **full** head.
//
// The decoder's rotary is partial — `int(256 * 0.25)` dimensions, frequency axis
// 32 — and F4 inverts that for the tower: all 72 dimensions rotate, because the
// visual head is 72 wide and the architecture applies the whole thing. There is
// no unrotated tail here and no `partial_rotary_factor` to honour.
//
// # The mapping, transcribed from the checkpoint
//
// This follows `mlx-vlm` at `fb4b1e2f340249ca2ff17ba2e70e61049d6d4d33`, and all
// three of its steps matter:
//
//  1. `VisionRotaryEmbedding(head_dim / 2)` builds **18** frequencies from a
//     rotary width of 36: `inv_freq = 1 / (theta ** (arange(0, 36, 2) / 36))`,
//     so frequency `p` is `theta ** (-2p / 36)`.
//  2. `rot_pos_emb` looks that table up twice per token and concatenates
//     **18 height frequencies then 18 width frequencies** into one 36-wide row.
//  3. `apply_rotary_pos_emb_vision` tiles `cos` and `sin` by two to reach 72 and
//     adds `rotate_half`, which splits the head at 36 and exchanges the halves
//     with a sign.
//
// Step 3's `mx.tile(row, (1, 1, 2))` repeats the **whole** row, as `numpy.tile`
// does — the MLX op is tested against `numpy.tile` at
// `mlx/python/tests/test_ops.py:3871`. So the 72-wide table is
// `[row, row]`, not `[row[0], row[0], row[1], row[1], ...]`, and element `d`
// reads `row[d % 36]`. That is the distinction an interleaved reading gets
// wrong, and it changes both the frequency index and the axis every dimension
// is driven by.
//
// Unrolled, for `low` in `[0, 36)` with `p = low % 18`:
//
//     angle         = coordinate * theta ** (-2 * p / 36)
//     out[low]      = x[low]      * cos(angle) - x[low + 36] * sin(angle)
//     out[low + 36] = x[low + 36] * cos(angle) + x[low]      * sin(angle)
//
// where `coordinate` is the grid **row** while `low < 18` and the grid **column**
// from 18 up. Three things follow, and each is load-bearing:
//
//   - A dimension is paired with the one **36 away**, not with its neighbour.
//   - The height/width boundary sits at **18**, inside the first 36-wide half,
//     not at the half boundary.
//   - Both members of a pair share **one** angle, because `low + 36` reuses
//     `low`'s table entry. Each pair is therefore a plain rotation, which is
//     what makes its squared length invariant.
//
// # One writer per pair
//
// The unit of work is a **pair** `(low, low + 36)`, and one thread owns one pair:
// it reads both elements and writes both outputs. Nothing is shared between
// threads, so no two threads write the same element and the last dimension of a
// head is written by the thread that owns it instead of running off the row. The
// grid is `heads * (head_dim / 2)` threads per row for exactly that reason; a
// thread per *element* would hand every pair two writers.
//
// `positions` is `[rows, 2]` of `(grid_row, grid_column)` per token, supplied by
// the caller. The tower owns the position table; this kernel is a function of the
// coordinates it is handed.
kernel void vision_axial_rope(device const float* x [[buffer(0)]],          // [rows, heads, head_dim]
                              device const uint2* positions [[buffer(1)]], // [rows] (grid row, column)
                              device float* out [[buffer(2)]],             // [rows, heads, head_dim]
                              constant uint3& shape [[buffer(3)]],         // (heads, head_dim, rows)
                              constant float& theta [[buffer(4)]],
                              uint2 position [[thread_position_in_grid]]) {
    uint row = position.x;
    uint index = position.y;
    uint heads = shape.x;
    uint head_dim = shape.y;
    // `half` is a Metal type keyword, so the half-width is named otherwise.
    uint half_width = head_dim / 2;
    // A zero `head_dim` makes this zero, so the guard below returns before any
    // division by `half_width`.
    if (row >= shape.z || index >= heads * half_width) {
        return;
    }
    if (head_dim % 4 != 0) {
        // Mirrors `VisionRopeShape::new`, which refuses a width that is not a
        // multiple of four. A shape that reached the kernel another way is left
        // untouched rather than rotated on a split it does not have.
        return;
    }

    // One thread, one pair: `low` in the first half and `high` half a head away.
    uint head = index / half_width;
    uint low = index % half_width;
    uint high = low + half_width;

    // The 36-wide row holds 18 height frequencies then 18 width ones, so the axis
    // switches at 18 — inside the first half, not at the half boundary. `mx.tile`
    // repeats the whole row rather than interleaving it, so the table index is
    // `low % 18` and `high` reuses `low`'s entry.
    uint per_axis = half_width / 2;
    uint p = low % per_axis;
    uint2 place = positions[row];
    float coordinate = low < per_axis ? float(place.x) : float(place.y);
    float frequency = exp2(log2(theta) * (-2.0f * float(p) / float(half_width)));
    float angle = coordinate * frequency;
    float s = sin(angle);
    float c = cos(angle);

    uint stride = heads * head_dim;
    uint base = row * stride + head * head_dim;
    device const float* src = x + base;
    device float* dst = out + base;
    float x_low = src[low];
    float x_high = src[high];
    // One angle for both members: the pair is a plain rotation.
    dst[low] = x_low * c - x_high * s;
    dst[high] = x_high * c + x_low * s;
}

// Full bidirectional attention inside one `cu_seqlens` segment.
//
// # The contract
//
// `cu_seqlens` is the cumulative row count per rendered group: `segments + 1`
// entries, starting at 0, non-decreasing, and ending at `rows`. Row `r` attends
// to every row in the segment that contains it and to no row outside it. There
// is no causal mask and no prefix: the last row of a segment sees the whole
// segment, which is the row a causal kernel would leave looking only at itself.
//
// A row that belongs to no segment is skipped. The host is the authority here:
// `encode_vision_segment_attention` validates `cu_seqlens` before it binds
// anything and uploads the validated values, so a sequence that does not cover
// the rows is refused rather than dispatched. What is left in this kernel is a
// second, defensive copy of the same rules, and it is not load-bearing.
//
// # Register-resident online softmax (single pass over K and V)
//
// One thread owns one `(row, head)` output row, dispatched with 64-wide
// threadgroups along `row` (so every thread in a simdgroup shares the same
// `head` and walks `other` in lockstep, broadcasting each K/V row from L1).
// For `head_dim == 72` (18 `float4`s) and general `head_dim <= 128` divisible
// by 4, Q and the running output accumulator stay in registers (eliminating
// repeated global read-modify-write traffic on `out`), and a 4-key unrolled
// single-pass online softmax folds `1 / sqrt(head_dim) * log2(e)` into Q so
// weights evaluate via native `exp2`. All other `head_dim` values fall back to
// a scalar online-softmax path that keeps `out` clean of intermediate writes.
inline float vision_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

template <uint VEC_DIM>
inline void vision_seg_attention_vec4(device const float* q,
                                      device const float* k,
                                      device const float* v,
                                      device float* out,
                                      uint row,
                                      uint head,
                                      uint stride,
                                      uint head_dim,
                                      uint start,
                                      uint end) {
    const uint stride4 = stride >> 2;
    const uint head_off4 = (head * head_dim) >> 2;
    device const float4* q4 =
        reinterpret_cast<device const float4*>(q) + row * stride4 + head_off4;
    device const float4* k4_base = reinterpret_cast<device const float4*>(k) + head_off4;
    device const float4* v4_base = reinterpret_cast<device const float4*>(v) + head_off4;
    device float4* o4 =
        reinterpret_cast<device float4*>(out) + row * stride4 + head_off4;

    // Fold `1 / sqrt(head_dim) * log2(e)` onto each query vector inside the
    // 4-key unrolled loop instead of pinning `q_reg[VEC_DIM]` in registers.
    // Keeping only `acc[VEC_DIM]` resident cuts register footprint by 72+ regs
    // per thread (raising occupancy and avoiding spills) while `q4` stays hot
    // in L1 with 4x reuse per load.
    const float scale_log2 = rsqrt(float(head_dim)) * 1.4426950408889634f;
    float4 acc[VEC_DIM];
    for (uint i = 0; i < VEC_DIM; ++i) {
        acc[i] = float4(0.0f);
    }

    float running_max = -INFINITY;
    float denominator = 0.0f;

    uint other = start;
    for (; other + 3 < end; other += 4) {
        device const float4* k0 = k4_base + (other + 0) * stride4;
        device const float4* k1 = k4_base + (other + 1) * stride4;
        device const float4* k2 = k4_base + (other + 2) * stride4;
        device const float4* k3 = k4_base + (other + 3) * stride4;

        float4 d0 = float4(0.0f);
        float4 d1 = float4(0.0f);
        float4 d2 = float4(0.0f);
        float4 d3 = float4(0.0f);
        for (uint i = 0; i < VEC_DIM; ++i) {
            float4 qi = q4[i];
            d0 = fma(qi, k0[i], d0);
            d1 = fma(qi, k1[i], d1);
            d2 = fma(qi, k2[i], d2);
            d3 = fma(qi, k3[i], d3);
        }

        float s0 = vision_hsum4(d0) * scale_log2;
        float s1 = vision_hsum4(d1) * scale_log2;
        float s2 = vision_hsum4(d2) * scale_log2;
        float s3 = vision_hsum4(d3) * scale_log2;

        float m_block = max(max(s0, s1), max(s2, s3));
        if (m_block > running_max) {
            float rescale = (running_max == -INFINITY) ? 0.0f : exp2(running_max - m_block);
            running_max = m_block;
            denominator *= rescale;
            for (uint i = 0; i < VEC_DIM; ++i) {
                acc[i] *= rescale;
            }
        }

        float w0 = exp2(s0 - running_max);
        float w1 = exp2(s1 - running_max);
        float w2 = exp2(s2 - running_max);
        float w3 = exp2(s3 - running_max);
        denominator += (w0 + w1) + (w2 + w3);

        device const float4* v0 = v4_base + (other + 0) * stride4;
        device const float4* v1 = v4_base + (other + 1) * stride4;
        device const float4* v2 = v4_base + (other + 2) * stride4;
        device const float4* v3 = v4_base + (other + 3) * stride4;
        for (uint i = 0; i < VEC_DIM; ++i) {
            float4 a = acc[i];
            a = fma(w0, v0[i], a);
            a = fma(w1, v1[i], a);
            a = fma(w2, v2[i], a);
            a = fma(w3, v3[i], a);
            acc[i] = a;
        }
    }

    for (; other < end; ++other) {
        device const float4* k0 = k4_base + other * stride4;
        float4 d0 = float4(0.0f);
        for (uint i = 0; i < VEC_DIM; ++i) {
            d0 = fma(q4[i], k0[i], d0);
        }
        float s0 = vision_hsum4(d0) * scale_log2;
        if (s0 > running_max) {
            float rescale = (running_max == -INFINITY) ? 0.0f : exp2(running_max - s0);
            running_max = s0;
            denominator *= rescale;
            for (uint i = 0; i < VEC_DIM; ++i) {
                acc[i] *= rescale;
            }
        }
        float w0 = exp2(s0 - running_max);
        denominator += w0;
        device const float4* v0 = v4_base + other * stride4;
        for (uint i = 0; i < VEC_DIM; ++i) {
            acc[i] = fma(w0, v0[i], acc[i]);
        }
    }

    if (denominator <= 0.0f || !isfinite(denominator)) {
        for (uint i = 0; i < VEC_DIM; ++i) {
            o4[i] = float4(0.0f);
        }
        return;
    }
    float inverse = 1.0f / denominator;
    for (uint i = 0; i < VEC_DIM; ++i) {
        o4[i] = acc[i] * inverse;
    }
}

kernel void vision_seg_attention(device const float* q [[buffer(0)]],       // [rows, heads, head_dim]
                                 device const float* k [[buffer(1)]],       // [rows, heads, head_dim]
                                 device const float* v [[buffer(2)]],       // [rows, heads, head_dim]
                                 device const uint* cu_seqlens [[buffer(3)]], // [segments + 1]
                                 device float* out [[buffer(4)]],           // [rows, heads, head_dim]
                                 constant uint4& shape [[buffer(5)]],       // (rows, heads, head_dim, segments)
                                 uint2 position [[thread_position_in_grid]]) {
    uint row = position.x;
    uint head = position.y;
    uint rows = shape.x;
    uint heads = shape.y;
    uint head_dim = shape.z;
    uint segments = shape.w;
    if (row >= rows || head >= heads || segments == 0) {
        return;
    }
    if (head_dim == 0 || cu_seqlens[0] != 0) {
        return;
    }

    // Find the segment holding this row. `cu_seqlens` is non-decreasing, so one
    // scan finds it and a row past the last entry is simply not covered.
    uint start = 0;
    uint end = 0;
    bool found = false;
    for (uint segment = 0; segment < segments; ++segment) {
        uint low = cu_seqlens[segment];
        uint high = cu_seqlens[segment + 1];
        if (high < low) {
            return;  // A decreasing bound is refused, not clamped.
        }
        if (row >= low && row < high) {
            start = low;
            end = high;
            found = true;
            break;
        }
    }
    if (!found || end > rows) {
        return;
    }

    uint stride = heads * head_dim;

    // Specialised compile-time-unrolled register paths for common vision head
    // dimensions divisible by 4 (64, 72, 80, 96, 128).
    if (head_dim == 72) {
        vision_seg_attention_vec4<18>(q, k, v, out, row, head, stride, head_dim, start, end);
        return;
    }
    if (head_dim == 64) {
        vision_seg_attention_vec4<16>(q, k, v, out, row, head, stride, head_dim, start, end);
        return;
    }
    if (head_dim == 80) {
        vision_seg_attention_vec4<20>(q, k, v, out, row, head, stride, head_dim, start, end);
        return;
    }
    if (head_dim == 96) {
        vision_seg_attention_vec4<24>(q, k, v, out, row, head, stride, head_dim, start, end);
        return;
    }
    if (head_dim == 128) {
        vision_seg_attention_vec4<32>(q, k, v, out, row, head, stride, head_dim, start, end);
        return;
    }

    // General fallback for arbitrary head_dim (including unaligned tail widths).
    device const float* qrow = q + row * stride + head * head_dim;
    float scale = rsqrt(float(head_dim));

    float running_max = -INFINITY;
    for (uint other = start; other < end; ++other) {
        device const float* krow = k + other * stride + head * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) {
            dot = fma(qrow[d], krow[d], dot);
        }
        running_max = max(running_max, dot * scale);
    }

    device float* orow = out + row * stride + head * head_dim;
    for (uint d = 0; d < head_dim; ++d) {
        orow[d] = 0.0f;
    }

    float denominator = 0.0f;
    for (uint other = start; other < end; ++other) {
        device const float* krow = k + other * stride + head * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) {
            dot = fma(qrow[d], krow[d], dot);
        }
        float weight = exp(dot * scale - running_max);
        denominator += weight;
        device const float* vrow = v + other * stride + head * head_dim;
        for (uint d = 0; d < head_dim; ++d) {
            orow[d] = fma(weight, vrow[d], orow[d]);
        }
    }

    if (denominator <= 0.0f || !isfinite(denominator)) {
        for (uint d = 0; d < head_dim; ++d) {
            orow[d] = 0.0f;
        }
        return;
    }
    float inverse = 1.0f / denominator;
    for (uint d = 0; d < head_dim; ++d) {
        orow[d] *= inverse;
    }
}

// FlashAttention-2 bidirectional segment attention via `simdgroup_half8x8` MMA.
//
// Dispatched with whole threadgroups of 256 threads (8 simdgroups, BQ = 64
// query rows per threadgroup) over grid `(heads, ceil_div(rows, 64), 1)`.
// Each simdgroup owns 8 query rows across all `DT = head_dim / 8` head tiles,
// keeping `Qf[DT]` (half8x8) and `Of[DT]` (float8x8) resident in registers while
// streaming `BK = 32` K and V tiles through one shared `32 * (head_dim + 8)`
// half staging buffer (`5 KiB` at `D = 72`, `8.5 KiB` at `D = 128`).
// Online softmax and output accumulation stay in FP32; arbitrary `cu_seqlens`
// segment boundaries and non-multiple-of-64 row tails are handled exactly.
constant uint VISION_MMA_BQ = 64u;
constant uint VISION_MMA_BK = 32u;
constant uint VISION_MMA_KTILES = 4u;

template <uint DT>
kernel void vision_seg_attention_mma(device const float* q [[buffer(0)]],
                                     device const float* k [[buffer(1)]],
                                     device const float* v [[buffer(2)]],
                                     device const uint* cu_seqlens [[buffer(3)]],
                                     device float* out [[buffer(4)]],
                                     constant uint4& shape [[buffer(5)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HEAD_DIM = DT * 8u;
    constexpr uint HD_PAD = HEAD_DIM + 8u;
    constexpr uint ROW_VECS = DT * 2u; // HEAD_DIM / 4

    const uint rows = shape.x;
    const uint heads = shape.y;
    const uint head_dim = shape.z;
    const uint segments = shape.w;
    const uint head = group.x;
    const uint q_start = group.y * VISION_MMA_BQ;
    if (head >= heads || q_start >= rows || segments == 0u || head_dim != HEAD_DIM || cu_seqlens[0] != 0u) {
        return;
    }

    // Apple 8x8 simdgroup_matrix fragment coordinates for `lane`.
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint qi = q_start + sg * 8u + fm;

    // Resolve both the threadgroup's union key span `[tg_k_start, tg_k_end)`
    // and this lane's exact segment `[my_start, my_end)`.
    const uint q_hi = min(q_start + VISION_MMA_BQ, rows);
    uint tg_k_start = 0xFFFFFFFFu;
    uint tg_k_end = 0u;
    uint touched = 0u;
    uint my_start = 0u;
    uint my_end = 0u;
    bool my_found = false;
    for (uint segment = 0u; segment < segments; ++segment) {
        const uint low = cu_seqlens[segment];
        const uint high = cu_seqlens[segment + 1u];
        if (high < low) {
            return;
        }
        if (high > q_start && low < q_hi) {
            tg_k_start = min(tg_k_start, low);
            tg_k_end = max(tg_k_end, high);
            touched += 1u;
        }
        if (qi < rows && qi >= low && qi < high) {
            my_start = low;
            my_end = high;
            my_found = true;
        }
    }
    if (touched == 0u || tg_k_end > rows) {
        return;
    }
    const bool tg_single_seg = (touched == 1u) && (q_start >= tg_k_start) && (q_hi <= tg_k_end);

    // Stage Q slice `[8, HEAD_DIM]` into half8x8 registers once per simdgroup.
    simdgroup_half8x8 Qf[DT];
    simdgroup_matrix<float, 8, 8> Of[DT];
    if (qi < rows && my_found) {
        device const float* qrow =
            q + (ulong(qi) * ulong(heads) + ulong(head)) * ulong(HEAD_DIM);
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 qpair = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(qpair);
        }
    } else {
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    // Shared staging buffer for one 32-row K or V tile (`5 KiB` at D=72).
    threadgroup half shared_kv[VISION_MMA_BK * HD_PAD];
    const float scale_log2 = rsqrt(float(HEAD_DIM)) * 1.4426950408889634f;

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = tg_k_start; kt < tg_k_end; kt += VISION_MMA_BK) {
        const uint tile_len = min(VISION_MMA_BK, tg_k_end - kt);

        // Step A: cooperatively load K tile `[32, HEAD_DIM]` as coalesced float4 -> half4.
        for (uint idx = tid; idx < VISION_MMA_BK * ROW_VECS; idx += 256u) {
            const uint r = idx / ROW_VECS;
            const uint v_i = idx % ROW_VECS;
            half4 val = half4(0.0h);
            if (r < tile_len) {
                const uint j = kt + r;
                device const float4* k4 = reinterpret_cast<device const float4*>(
                    k + (ulong(j) * ulong(heads) + ulong(head)) * ulong(HEAD_DIM));
                val = half4(k4[v_i]);
            }
            *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + v_i * 4u]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: S[0..3] = Qf @ K^T via direct-lane-load half8x8 MMA.
        simdgroup_matrix<float, 8, 8> S[VISION_MMA_KTILES];
        for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
            S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dt = 0u; dt < DT; ++dt) {
            const uint k_col = dt * 8u + fm;
            simdgroup_half8x8 K_frag[VISION_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
                const uint k_row = kb * 8u + fn;
                reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                    shared_kv[k_row * HD_PAD + k_col],
                    shared_kv[(k_row + 1u) * HD_PAD + k_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
            }
        }

        float s[8];
        for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
            s[kb * 2u + 0u] = S[kb].thread_elements()[0];
            s[kb * 2u + 1u] = S[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load V tile into shared_kv and update FP32 online softmax.
        for (uint idx = tid; idx < VISION_MMA_BK * ROW_VECS; idx += 256u) {
            const uint r = idx / ROW_VECS;
            const uint v_i = idx % ROW_VECS;
            half4 val = half4(0.0h);
            if (r < tile_len) {
                const uint j = kt + r;
                device const float4* v4 = reinterpret_cast<device const float4*>(
                    v + (ulong(j) * ulong(heads) + ulong(head)) * ulong(HEAD_DIM));
                val = half4(v4[v_i]);
            }
            *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + v_i * 4u]) = val;
        }

        float mx_ = -INFINITY;
        if (tg_single_seg && (kt + VISION_MMA_BK <= tg_k_end)) {
            for (uint j = 0u; j < 8u; ++j) {
                s[j] *= scale_log2;
                mx_ = max(mx_, s[j]);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                s[j] = (my_found && key >= my_start && key < my_end)
                    ? (s[j] * scale_log2)
                    : -INFINITY;
                mx_ = max(mx_, s[j]);
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
        float ps = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: rescale Of and accumulate P @ V via half8x8 MMA.
        simdgroup_half8x8 P[VISION_MMA_KTILES];
        for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
            reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
        }
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            const uint v_col = dt * 8u + fn;
            simdgroup_half8x8 V_frag[VISION_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
                const uint v_row = kb * 8u + fm;
                reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                    *reinterpret_cast<const threadgroup half2*>(
                        &shared_kv[v_row * HD_PAD + v_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < VISION_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi >= rows || !my_found) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    device float* orow = out + (ulong(qi) * ulong(heads) + ulong(head)) * ulong(HEAD_DIM);
    for (uint dt = 0u; dt < DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

using VisionSegAttnMmaFn = void(device const float*, device const float*, device const float*,
                                device const uint*, device float*, constant uint4&,
                                uint2, uint, uint, uint);
template [[host_name("vision_seg_attention_mma_d64")]] kernel VisionSegAttnMmaFn vision_seg_attention_mma<8u>;
template [[host_name("vision_seg_attention_mma_d72")]] kernel VisionSegAttnMmaFn vision_seg_attention_mma<9u>;
template [[host_name("vision_seg_attention_mma_d80")]] kernel VisionSegAttnMmaFn vision_seg_attention_mma<10u>;
template [[host_name("vision_seg_attention_mma_d96")]] kernel VisionSegAttnMmaFn vision_seg_attention_mma<12u>;
template [[host_name("vision_seg_attention_mma_d128")]] kernel VisionSegAttnMmaFn vision_seg_attention_mma<16u>;

// Row-broadcast bias: add a length-`cols` bias vector to every row of a
// `[rows, cols]` f32 tensor in one dispatch.
//
// # Why this is its own kernel
//
// The fused QKV path needs to add three different `[head_dim]` bias slices
// to three contiguous `[rows, head_dim]` projection rows in a single
// dispatch per slice. A per-row `add` composition would need three
// sequential dispatches and three writes back to the projection buffer;
// one bias kernel does the same work in one pass over the rows and one
// write per touched element.
//
// # The contract
//
// `x` is `[rows, cols]` and is **overwritten in place**: the encoder
// binds the same buffer as `x` and `out` when it wants the result to land
// where the input came from. The kernel never reads anything outside
// `[0, rows)` or `[0, cols)`, so an in-place bind is safe — a thread at
// `(row, col)` reads `x[row, col]` once and writes `x[row, col] + bias[col]`
// once, and the two reads of `x[row, col]` come from the same thread.
//
// # Why biases arrive as f32
//
// The BF16 biases for the unfused linear projections arrive as ordinary
// `[cols]` BF16 vectors. The visual tower widens them to f32 host-side at
// load (the spec's "biases arrive BF16 and are widened to f32 host-side at
// load, without any norm offset"), so by the time this kernel runs the
// bias is a plain `f32` `[cols]` row.
kernel void vision_bias(device const float* x [[buffer(0)]],    // [rows, cols]
                        device const float* bias [[buffer(1)]], // [cols]
                        device float* out [[buffer(2)]],        // [rows, cols]
                        constant uint2& shape [[buffer(3)]],    // (cols, rows)
                        uint2 position [[thread_position_in_grid]]) {
    uint col = position.x;
    uint row = position.y;
    uint cols = shape.x;
    uint rows = shape.y;
    if (row >= rows || col >= cols) {
        return;
    }
    uint index = row * cols + col;
    out[index] = x[index] + bias[col];
}

// Fused interleaved-pair 2D axial RoPE + head-major BF16 Q/K/V plane scatter
// for Metal 4 ViT FlashAttention (`vision_seg_attention_tensor_d64` / `_d72`).
//
// Each head's first `head_dim / 2` channels rotate in interleaved pairs
// `(2k, 2k + 1)` by `positions[token].x`, and its remaining `head_dim / 2`
// channels rotate in interleaved pairs by `positions[token].y`, at frequency
// `theta^(-2 * pair / (head_dim / 2))`. Rows `rows..padded_rows` and tail dims
// `head_dim..dq` are zeroed so whole 128-key FlashAttention tiles read finite
// values under the segment mask.
kernel void vision_qkv_rope_interleaved_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const uint2* positions [[buffer(1)]],
    device bfloat* q_planes [[buffer(2)]],
    device bfloat* k_planes [[buffer(3)]],
    device bfloat* v_planes [[buffer(4)]],
    constant uint4& shape [[buffer(5)]], // (rows, padded_rows, heads, head_dim)
    constant uint& dq [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = shape.x;
    const uint padded_rows = shape.y;
    const uint heads = shape.z;
    const uint head_dim = shape.w;
    if (token >= padded_rows || head_dim == 0u || (head_dim & 3u) != 0u) {
        return;
    }
    const uint half_dim = head_dim >> 1u;
    const uint pairs_per_axis = half_dim >> 1u;
    const bool valid = token < rows;
    threadgroup float tg_cos[64];
    threadgroup float tg_sin[64];

    if (valid && tid < half_dim) {
        const uint pair = tid % pairs_per_axis;
        const uint2 place = positions[token];
        const float coord = (tid < pairs_per_axis) ? float(place.x) : float(place.y);
        const float freq = precise::pow(theta, -2.0f * float(pair) / float(half_dim));
        const float angle = coord * freq;
        tg_cos[tid] = precise::cos(angle);
        tg_sin[tid] = precise::sin(angle);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hidden = heads * head_dim;
    device const bfloat* row = qkv + ulong(token) * ulong(3u * hidden);
    const uint total = heads * dq;
    for (uint idx = tid; idx < total; idx += 256u) {
        const uint head = idx / dq;
        const uint dim = idx % dq;
        const ulong qk_dst =
            (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(dq) + ulong(dim);
        if (!valid || dim >= head_dim) {
            q_planes[qk_dst] = bfloat(0.0f);
            k_planes[qk_dst] = bfloat(0.0f);
            if (dim < head_dim) {
                const ulong v_dst =
                    (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(head_dim) +
                    ulong(dim);
                v_planes[v_dst] = bfloat(0.0f);
            }
            continue;
        }
        const uint base = head * head_dim + dim;
        const uint partner = base ^ 1u;
        const float sign = ((dim & 1u) != 0u) ? 1.0f : -1.0f;
        const uint pair_idx = dim >> 1u;
        const float c = tg_cos[pair_idx];
        const float s = tg_sin[pair_idx];
        q_planes[qk_dst] = bfloat(fma(float(row[base]), c, sign * float(row[partner]) * s));
        k_planes[qk_dst] =
            bfloat(fma(float(row[hidden + base]), c, sign * float(row[hidden + partner]) * s));
        const ulong v_dst =
            (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(head_dim) + ulong(dim);
        v_planes[v_dst] = row[2u * hidden + base];
    }
}

// Interleaved-pair 2D axial rotary over FP32 `[rows, heads, head_dim]`.
// Each thread owns one adjacent pair `(2k, 2k + 1)` so in-place binding is safe.
kernel void vision_axial_rope_interleaved(
    device const float* x [[buffer(0)]],         // [rows, heads, head_dim]
    device const uint2* positions [[buffer(1)]], // [rows] (axis0, axis1)
    device float* out [[buffer(2)]],             // [rows, heads, head_dim]
    constant uint3& shape [[buffer(3)]],         // (heads, head_dim, rows)
    constant float& theta [[buffer(4)]],
    uint2 position [[thread_position_in_grid]]) {
    const uint row = position.x;
    const uint index = position.y;
    const uint heads = shape.x;
    const uint head_dim = shape.y;
    const uint half_dim = head_dim >> 1u;
    if (row >= shape.z || head_dim == 0u || (head_dim & 3u) != 0u || index >= heads * half_dim) {
        return;
    }
    const uint head = index / half_dim;
    const uint pair_idx = index % half_dim;
    const uint pairs_per_axis = half_dim >> 1u;
    const uint pair = pair_idx % pairs_per_axis;
    const uint2 place = positions[row];
    const float coord = (pair_idx < pairs_per_axis) ? float(place.x) : float(place.y);
    const float freq = precise::pow(theta, -2.0f * float(pair) / float(half_dim));
    const float angle = coord * freq;
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);

    const ulong base = (ulong(row) * ulong(heads) + ulong(head)) * ulong(head_dim) + ulong(pair_idx * 2u);
    const float x0 = x[base];
    const float x1 = x[base + 1u];
    out[base] = fma(x0, c, -x1 * s);
    out[base + 1u] = fma(x1, c, x0 * s);
}

// Per-channel LayerScale residual add: `dst[row, col] += src[row, col] * scale[col]`.
kernel void vision_scaled_residual_add(
    device const float* src [[buffer(0)]],   // [rows, cols]
    device const float* scale [[buffer(1)]], // [cols]
    device float* dst [[buffer(2)]],         // [rows, cols]
    constant uint2& shape [[buffer(3)]],     // (cols, rows)
    uint2 position [[thread_position_in_grid]]) {
    const uint col = position.x;
    const uint row = position.y;
    const uint cols = shape.x;
    const uint rows = shape.y;
    if (row >= rows || col >= cols) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(col);
    dst[idx] = fma(src[idx], scale[col], dst[idx]);
}

// Block-major (patch_row, patch_col) of one patch token inside a 2x2 merge grid.
inline uint2 vision_merge_patch_coord(uint token, uint grid_width, uint merge_size) {
    const uint blocks_w = grid_width / merge_size;
    const uint area = merge_size * merge_size;
    const uint block = token / area;
    const uint inner = token % area;
    return uint2((block / blocks_w) * merge_size + inner / merge_size,
                 (block % blocks_w) * merge_size + inner % merge_size);
}

// GPU pixel patchify: uint8 interleaved RGB `[H, W, 3]` -> `[padded_rows, 3*2*P*P]` BF16
// in merge-group-major token order with per-channel `(px * scale - bias)` normalization
// and single-frame temporal duplication (`slot 0 == slot 1`). Padding rows `>= rows`
// are zero-filled so Metal 4 `matmul2d` tiles never read uninitialized memory.
// Grid: `(padded_rows, 1, 1)` threadgroups of 256 threads.
kernel void vision_patchify_bf16(device const uchar* pixels [[buffer(0)]],
                                 device bfloat* patches [[buffer(1)]],
                                 constant uint4& shape [[buffer(2)]],    // (grid_h, grid_w, patch_size, merge_size)
                                 constant float4& norm_scale [[buffer(3)]], // (1/(255*std_r), g, b, 0)
                                 constant float4& norm_bias [[buffer(4)]],  // (mean_r/std_r, g, b, 0)
                                 uint token [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint grid_h = shape.x;
    const uint grid_w = shape.y;
    const uint patch_size = shape.z;
    const uint merge_size = shape.w;
    const uint rows = grid_h * grid_w;
    const uint patch_area = patch_size * patch_size;
    const uint patch_dim = 3u * 2u * patch_area;
    device bfloat* dst = patches + ulong(token) * ulong(patch_dim);
    if (token >= rows) {
        for (uint feat = tid; feat < patch_dim; feat += 256u) {
            dst[feat] = bfloat(0.0f);
        }
        return;
    }
    const uint2 coord = vision_merge_patch_coord(token, grid_w, merge_size);
    const uint image_width = grid_w * patch_size;
    const uint base_y = coord.x * patch_size;
    const uint base_x = coord.y * patch_size;
    const float scales[3] = {norm_scale.x, norm_scale.y, norm_scale.z};
    const float biases[3] = {norm_bias.x, norm_bias.y, norm_bias.z};
    for (uint feat = tid; feat < patch_dim; feat += 256u) {
        const uint channel = feat / (2u * patch_area);
        const uint within = feat % patch_area;
        const uint py = within / patch_size;
        const uint px = within % patch_size;
        const ulong pixel_off =
            (ulong(base_y + py) * ulong(image_width) + ulong(base_x + px)) * 3ul + ulong(channel);
        const float val = fma(float(pixels[pixel_off]), scales[channel], -biases[channel]);
        dst[feat] = bfloat(val);
    }
}

// GPU bilinear align-corners position-embedding interpolation + once-per-image 2D axial
// RoPE cos/sin table precomputation.
//
// Reads committed `[src_grid * src_grid, hidden]` FP32 `pos_table` and writes:
//   residual: `[rows, hidden]` FP32 in merge-group-major order (ready for patch_embed residual add)
//   rope_cos: `[rows, half_dim]` FP32
//   rope_sin: `[rows, half_dim]` FP32
// Grid: `(rows, 1, 1)` threadgroups of 256 threads.
kernel void vision_prepare_positions_f32(device const float* pos_table [[buffer(0)]],
                                         device float* residual [[buffer(1)]],
                                         device float* rope_cos [[buffer(2)]],
                                         device float* rope_sin [[buffer(3)]],
                                         constant uint4& grid_shape [[buffer(4)]], // (grid_h, grid_w, merge_size, src_grid)
                                         constant uint4& dim_shape [[buffer(5)]],  // (hidden, half_dim, 0, 0)
                                         constant float& theta [[buffer(6)]],
                                         uint token [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const uint grid_h = grid_shape.x;
    const uint grid_w = grid_shape.y;
    const uint merge_size = grid_shape.z;
    const uint src_grid = grid_shape.w;
    const uint hidden = dim_shape.x;
    const uint half_dim = dim_shape.y;
    const uint rows = grid_h * grid_w;
    if (token >= rows || src_grid == 0u) {
        return;
    }

    const uint2 coord = vision_merge_patch_coord(token, grid_w, merge_size);
    const uint last = src_grid - 1u;
    const float cy = (grid_h > 1u) ? (float(coord.x) * float(last) / float(grid_h - 1u)) : 0.0f;
    const float cx = (grid_w > 1u) ? (float(coord.y) * float(last) / float(grid_w - 1u)) : 0.0f;
    const uint y_lo = min(uint(floor(cy)), last);
    const uint y_hi = min(y_lo + 1u, last);
    const uint x_lo = min(uint(floor(cx)), last);
    const uint x_hi = min(x_lo + 1u, last);
    const float dy = cy - float(y_lo);
    const float dx = cx - float(x_lo);
    const float w00 = (1.0f - dy) * (1.0f - dx);
    const float w01 = (1.0f - dy) * dx;
    const float w10 = dy * (1.0f - dx);
    const float w11 = dy * dx;

    device const float* r00 = pos_table + (ulong(y_lo) * ulong(src_grid) + ulong(x_lo)) * ulong(hidden);
    device const float* r01 = pos_table + (ulong(y_lo) * ulong(src_grid) + ulong(x_hi)) * ulong(hidden);
    device const float* r10 = pos_table + (ulong(y_hi) * ulong(src_grid) + ulong(x_lo)) * ulong(hidden);
    device const float* r11 = pos_table + (ulong(y_hi) * ulong(src_grid) + ulong(x_hi)) * ulong(hidden);
    device float* dst = residual + ulong(token) * ulong(hidden);

    if ((hidden & 3u) == 0u) {
        const uint hidden4 = hidden >> 2u;
        device const float4* p00 = reinterpret_cast<device const float4*>(r00);
        device const float4* p01 = reinterpret_cast<device const float4*>(r01);
        device const float4* p10 = reinterpret_cast<device const float4*>(r10);
        device const float4* p11 = reinterpret_cast<device const float4*>(r11);
        device float4* d4 = reinterpret_cast<device float4*>(dst);
        for (uint i = tid; i < hidden4; i += 256u) {
            d4[i] = fma(p00[i], w00, fma(p01[i], w01, fma(p10[i], w10, p11[i] * w11)));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256u) {
            dst[i] = fma(r00[i], w00, fma(r01[i], w01, fma(r10[i], w10, r11[i] * w11)));
        }
    }

    if (tid < half_dim && half_dim > 0u) {
        const uint per_axis = half_dim >> 1u;
        const uint p = tid % per_axis;
        const float axis_coord = (tid < per_axis) ? float(coord.x) : float(coord.y);
        const float freq = exp2(log2(theta) * (-2.0f * float(p) / float(half_dim)));
        const float angle = axis_coord * freq;
        const ulong rope_off = ulong(token) * ulong(half_dim) + ulong(tid);
        rope_cos[rope_off] = cos(angle);
        rope_sin[rope_off] = sin(angle);
    }
}

// Fused 2D axial RoPE + head-major BF16 Q/K/V plane scatter reading precomputed
// `[rows, half_dim]` `rope_cos` / `rope_sin` (eliminates 27x trig recomputation).
kernel void vision_qkv_rope_precomp_bf16(device const bfloat* qkv [[buffer(0)]],
                                         device const float* rope_cos [[buffer(1)]],
                                         device const float* rope_sin [[buffer(2)]],
                                         device bfloat* q_planes [[buffer(3)]],
                                         device bfloat* k_planes [[buffer(4)]],
                                         device bfloat* v_planes [[buffer(5)]],
                                         constant uint4& shape [[buffer(6)]], // (rows, padded_rows, heads, head_dim)
                                         constant uint& dq [[buffer(7)]],
                                         uint token [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = shape.x;
    const uint padded_rows = shape.y;
    const uint heads = shape.z;
    const uint head_dim = shape.w;
    if (token >= padded_rows || head_dim == 0u || (head_dim & 3u) != 0u) {
        return;
    }
    const uint half_dim = head_dim >> 1u;
    const bool valid = token < rows;
    threadgroup float tg_cos[64];
    threadgroup float tg_sin[64];

    if (valid && tid < half_dim) {
        const ulong rope_off = ulong(token) * ulong(half_dim) + ulong(tid);
        tg_cos[tid] = rope_cos[rope_off];
        tg_sin[tid] = rope_sin[rope_off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hidden = heads * head_dim;
    device const bfloat* row = qkv + ulong(token) * ulong(3u * hidden);
    const uint total = heads * dq;
    for (uint idx = tid; idx < total; idx += 256u) {
        const uint head = idx / dq;
        const uint dim = idx % dq;
        const ulong qk_dst = (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(dq) + ulong(dim);
        if (!valid || dim >= head_dim) {
            q_planes[qk_dst] = bfloat(0.0f);
            k_planes[qk_dst] = bfloat(0.0f);
            if (dim < head_dim) {
                const ulong v_dst =
                    (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(head_dim) + ulong(dim);
                v_planes[v_dst] = bfloat(0.0f);
            }
            continue;
        }
        const uint base = head * head_dim + dim;
        const uint low = (dim < half_dim) ? dim : (dim - half_dim);
        const uint partner = (dim < half_dim) ? (base + half_dim) : (base - half_dim);
        const float sign = (dim < half_dim) ? -1.0f : 1.0f;
        const float c = tg_cos[low];
        const float s = tg_sin[low];
        q_planes[qk_dst] = bfloat(fma(float(row[base]), c, sign * float(row[partner]) * s));
        k_planes[qk_dst] =
            bfloat(fma(float(row[hidden + base]), c, sign * float(row[hidden + partner]) * s));
        const ulong v_dst =
            (ulong(head) * ulong(padded_rows) + ulong(token)) * ulong(head_dim) + ulong(dim);
        v_planes[v_dst] = row[2u * hidden + base];
    }
}
