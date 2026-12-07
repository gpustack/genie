// Affine 6-bit (Q6G64) and 8-bit (Q8G64) group-64 projections, plus Q6/Q8/BF16
// embedding gather kernels, matching `mlx.core.quantize` (`mode = "affine"`,
// `group_size = 64`) bit-for-bit.
//
// Wire layout (`in_features % 64 == 0`):
// - `scales` & `biases`: BF16 (`ushort`), shape `[out_features, in_features / 64]`.
// - `Q6G64` `packed`: U32, shape `[out_features, in_features * 3 / 16]` (12 `uint`
//   words = 48 bytes per 64-element group). Every 4 weights occupy 3 bytes
//   `(b0, b1, b2)` in little-endian contiguous 6-bit order, and every 16 weights
//   occupy 3 `uint` words `(w0, w1, w2)` (96 bits).
// - `Q8G64` `packed`: U32, shape `[out_features, in_features / 4]` (16 `uint`
//   words = 64 bytes per 64-element group, 4 `uchar` weights per `uint`).
// - Dequantization: `w = float(q) * float(scale) + float(bias)`.

#include <metal_stdlib>

using namespace metal;

#define Q68_INLINE inline __attribute__((always_inline))

Q68_INLINE float q68_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

struct Q68Chunk16 {
    float4 w0;
    float4 w1;
    float4 w2;
    float4 w3;
};

// Unpack 4 contiguous 6-bit unsigned values from the low 24 bits of `w`
// using exact IEEE-754 binary32 mantissa injection (`2^23 = 8388608.0f`).
Q68_INLINE float4 q6_unpack4_raw(uint w) {
    const uint4 shifts = uint4(0u, 6u, 12u, 18u);
    return as_type<float4>(((uint4(w) >> shifts) & uint4(0x3Fu)) | uint4(0x4B000000u))
        - float4(8388608.0f);
}

// Unpack 16 contiguous 6-bit integer weights (0..63) from three little-endian
// `uint` words `(u0, u1, u2)` (96 bits) without applying scale or bias.
Q68_INLINE Q68Chunk16 q6_unpack_16_raw(uint u0, uint u1, uint u2) {
    Q68Chunk16 out;
    uint a0 = u0;
    uint a1 = (u0 >> 24u) | (u1 << 8u);
    uint b0 = (u1 >> 16u) | (u2 << 16u);
    uint b1 = u2 >> 8u;
    out.w0 = q6_unpack4_raw(a0);
    out.w1 = q6_unpack4_raw(a1);
    out.w2 = q6_unpack4_raw(b0);
    out.w3 = q6_unpack4_raw(b1);
    return out;
}

// Unpack 16 contiguous 8-bit integer weights (0..255) from `uint4` (128 bits)
// without applying scale or bias.
Q68_INLINE Q68Chunk16 q8_unpack_16_raw(uint4 qw) {
    Q68Chunk16 out;
    out.w0 = float4(as_type<uchar4>(qw.x));
    out.w1 = float4(as_type<uchar4>(qw.y));
    out.w2 = float4(as_type<uchar4>(qw.z));
    out.w3 = float4(as_type<uchar4>(qw.w));
    return out;
}

// Fold 16 integer weights against 16 FP32 activations with factored group
// `scale` and `bias`: `acc += scale * dot(q, x) + bias * sum(x)`.
Q68_INLINE float q68_fold_16_factored(device const float* x_row,
                                      uint k_base,
                                      Q68Chunk16 q,
                                      float scale,
                                      float bias,
                                      float acc) {
    device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(k_base));
    float4 x0 = xv[0];
    float4 x1 = xv[1];
    float4 x2 = xv[2];
    float4 x3 = xv[3];

    float4 dq = q.w0 * x0;
    dq = fma(q.w1, x1, dq);
    dq = fma(q.w2, x2, dq);
    dq = fma(q.w3, x3, dq);

    float4 sx = (x0 + x1) + (x2 + x3);
    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

// ---------------------------------------------------------------------------
// Embedding Gather Kernels: Q6G64, Q8G64, and BF16
// ---------------------------------------------------------------------------

kernel void embed_gather_q6(device const uint* packed [[buffer(0)]],    // [vocab, hidden * 3 / 16]
                            device const ushort* scales [[buffer(1)]],  // [vocab, hidden / 64]
                            device const ushort* biases [[buffer(2)]],  // [vocab, hidden / 64]
                            device const uint* tokens [[buffer(3)]],    // [count]
                            device float* out [[buffer(4)]],            // [count, hidden]
                            constant uint3& cfg [[buffer(5)]],          // (count, hidden, groups)
                            uint index [[thread_position_in_grid]]) {
    uint hidden = cfg.y;
    uint groups_per_row = cfg.z;
    if (index >= cfg.x * hidden) {
        return;
    }
    uint t = index / hidden;
    uint h = index % hidden;
    uint row = tokens[t];

    ulong row_bytes = ulong(groups_per_row) * 48ul;
    device const uchar* rbytes =
        reinterpret_cast<device const uchar*>(packed) + ulong(row) * row_bytes;
    ulong tri = ulong(h >> 2u) * 3ul;
    uint b0 = uint(rbytes[tri + 0ul]);
    uint b1 = uint(rbytes[tri + 1ul]);
    uint b2 = uint(rbytes[tri + 2ul]);

    uint sel = h & 3u;
    uint q = 0u;
    if (sel == 0u) {
        q = b0 & 0x3Fu;
    } else if (sel == 1u) {
        q = (b0 >> 6u) | ((b1 & 0x0Fu) << 2u);
    } else if (sel == 2u) {
        q = (b1 >> 4u) | ((b2 & 0x03u) << 4u);
    } else {
        q = b2 >> 2u;
    }

    ulong slot = ulong(row) * ulong(groups_per_row) + ulong(h / 64u);
    float scale = q68_bf16_to_f32(scales[slot]);
    float bias = q68_bf16_to_f32(biases[slot]);
    out[index] = float(q) * scale + bias;
}

kernel void embed_gather_q8(device const uint* packed [[buffer(0)]],    // [vocab, hidden / 4]
                            device const ushort* scales [[buffer(1)]],  // [vocab, hidden / 64]
                            device const ushort* biases [[buffer(2)]],  // [vocab, hidden / 64]
                            device const uint* tokens [[buffer(3)]],    // [count]
                            device float* out [[buffer(4)]],            // [count, hidden]
                            constant uint3& cfg [[buffer(5)]],          // (count, hidden, groups)
                            uint index [[thread_position_in_grid]]) {
    uint hidden = cfg.y;
    uint groups_per_row = cfg.z;
    if (index >= cfg.x * hidden) {
        return;
    }
    uint t = index / hidden;
    uint h = index % hidden;
    uint row = tokens[t];

    device const uchar* rbytes =
        reinterpret_cast<device const uchar*>(packed) + ulong(row) * ulong(hidden);
    uint q = uint(rbytes[h]);

    ulong slot = ulong(row) * ulong(groups_per_row) + ulong(h / 64u);
    float scale = q68_bf16_to_f32(scales[slot]);
    float bias = q68_bf16_to_f32(biases[slot]);
    out[index] = float(q) * scale + bias;
}

kernel void embed_gather_bf16(device const ushort* table [[buffer(0)]],  // [vocab, hidden]
                              device const uint* tokens [[buffer(1)]],   // [count]
                              device float* out [[buffer(2)]],           // [count, hidden]
                              constant uint2& cfg [[buffer(3)]],         // (count, hidden)
                              uint index [[thread_position_in_grid]]) {
    uint hidden = cfg.y;
    if (index >= cfg.x * hidden) {
        return;
    }
    uint t = index / hidden;
    uint h = index % hidden;
    uint row = tokens[t];
    out[index] = q68_bf16_to_f32(table[ulong(row) * ulong(hidden) + ulong(h)]);
}

// ---------------------------------------------------------------------------
// Scalar Reference / Fallback Kernels: `q6_matmul` and `q8_matmul`
// ---------------------------------------------------------------------------

kernel void q6_matmul(device const float* x [[buffer(0)]],           // [tokens, in]
                      device const uint* packed [[buffer(1)]],       // [out, in * 3 / 16]
                      device const ushort* scales [[buffer(2)]],     // [out, in / 64]
                      device const ushort* biases [[buffer(3)]],     // [out, in / 64]
                      device float* out [[buffer(4)]],               // [tokens, out]
                      constant uint3& dims [[buffer(5)]],            // (tokens, out, in)
                      uint2 position [[thread_position_in_grid]]) {  // (out, token)
    uint n = position.x;
    uint t = position.y;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (n >= out_features || t >= dims.x) {
        return;
    }

    uint groups_per_row = in_features / 64u;
    uint words_per_row = groups_per_row * 12u;

    device const float* src = x + ulong(t) * ulong(in_features);
    device const uint* wrow = packed + ulong(n) * ulong(words_per_row);
    device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
    device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

    float total = 0.0f;
    for (uint g = 0u; g < groups_per_row; ++g) {
        float scale = q68_bf16_to_f32(srow[g]);
        float bias = q68_bf16_to_f32(brow[g]);
        uint wbase = g * 12u;
        uint kbase = g * 64u;
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint u0 = wrow[wbase + sub * 3u + 0u];
            uint u1 = wrow[wbase + sub * 3u + 1u];
            uint u2 = wrow[wbase + sub * 3u + 2u];
            Q68Chunk16 q = q6_unpack_16_raw(u0, u1, u2);
            total = q68_fold_16_factored(src, kbase + sub * 16u, q, scale, bias, total);
        }
    }
    out[ulong(t) * ulong(out_features) + ulong(n)] = total;
}

kernel void q8_matmul(device const float* x [[buffer(0)]],           // [tokens, in]
                      device const uint* packed [[buffer(1)]],       // [out, in / 4]
                      device const ushort* scales [[buffer(2)]],     // [out, in / 64]
                      device const ushort* biases [[buffer(3)]],     // [out, in / 64]
                      device float* out [[buffer(4)]],               // [tokens, out]
                      constant uint3& dims [[buffer(5)]],            // (tokens, out, in)
                      uint2 position [[thread_position_in_grid]]) {  // (out, token)
    uint n = position.x;
    uint t = position.y;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (n >= out_features || t >= dims.x) {
        return;
    }

    uint groups_per_row = in_features / 64u;
    uint words_per_row = in_features / 4u;

    device const float* src = x + ulong(t) * ulong(in_features);
    device const uint4* wvec =
        reinterpret_cast<device const uint4*>(packed + ulong(n) * ulong(words_per_row));
    device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
    device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

    float total = 0.0f;
    for (uint g = 0u; g < groups_per_row; ++g) {
        float scale = q68_bf16_to_f32(srow[g]);
        float bias = q68_bf16_to_f32(brow[g]);
        uint kbase = g * 64u;
        for (uint sub = 0u; sub < 4u; ++sub) {
            Q68Chunk16 q = q8_unpack_16_raw(wvec[g * 4u + sub]);
            total = q68_fold_16_factored(src, kbase + sub * 16u, q, scale, bias, total);
        }
    }
    out[ulong(t) * ulong(out_features) + ulong(n)] = total;
}

// ---------------------------------------------------------------------------
// Decode (`M = 1`) & Skinny (`M = 2..=8`) Kernels:
// - `q6_matmul_row` & `q8_matmul_row` (`M = 1` / row-wise exact FP32 GEMV)
// - `q6_matmul_skinny` & `q8_matmul_skinny` (`M = 2..=8` `simdgroup_half8x8` HMMA)
// ---------------------------------------------------------------------------
//
// Separating `q{6,8}_matmul_row` (`M = 1` scalar-FP32 registers, 32 B TG scratch)
// from `q{6,8}_matmul_skinny` (`M = 2..=8` `simdgroup_half8x8` HMMA, `S = 8` =
// 256 threads, `NT = 1` for `N < 1024` and `NT = 2` = 16 output cols/TG for
// `N >= 1024`) eliminates HMMA register bloat on `M = 1` decode AND eliminates
// the old 50%-idle `fm < 4` HMMA / 8x activation over-read bottleneck on `M = 2..=8`.

constant uint Q68_ROW_SIMDGROUPS = 4u;

Q68_INLINE float q6_dot4_raw(uint w, float4 a, float dot) {
    float4 q = q6_unpack4_raw(w);
    dot = fma(q.x, a.x, dot);
    dot = fma(q.y, a.y, dot);
    dot = fma(q.z, a.z, dot);
    dot = fma(q.w, a.w, dot);
    return dot;
}

Q68_INLINE float q8_dot4_raw(uint w, float4 a, float dot) {
    uchar4 b = as_type<uchar4>(w);
    dot = fma(float(b.x), a.x, dot);
    dot = fma(float(b.y), a.y, dot);
    dot = fma(float(b.z), a.z, dot);
    dot = fma(float(b.w), a.w, dot);
    return dot;
}

template <bool IS_Q8>
Q68_INLINE float q68_fold16_stream(device const float* xb,
                                   uint k_base,
                                   uint u0,
                                   uint u1,
                                   uint u2,
                                   uint u3,
                                   float scale,
                                   float bias,
                                   float acc) {
    device const float4* xv = reinterpret_cast<device const float4*>(xb + ulong(k_base));
    float4 x0 = xv[0];
    float4 x1 = xv[1];
    float4 x2 = xv[2];
    float4 x3 = xv[3];
    float4 sx = (x0 + x1) + (x2 + x3);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    float dot = 0.0f;
    if constexpr (IS_Q8) {
        dot = q8_dot4_raw(u0, x0, dot);
        dot = q8_dot4_raw(u1, x1, dot);
        dot = q8_dot4_raw(u2, x2, dot);
        dot = q8_dot4_raw(u3, x3, dot);
    } else {
        dot = q6_dot4_raw(u0, x0, dot);
        dot = q6_dot4_raw((u0 >> 24u) | (u1 << 8u), x1, dot);
        dot = q6_dot4_raw((u1 >> 16u) | (u2 << 16u), x2, dot);
        dot = q6_dot4_raw(u2 >> 8u, x3, dot);
    }
    return fma(scale, dot, fma(bias, sum_x, acc));
}

template <bool IS_Q8>
Q68_INLINE uint4 q68_load_raw16(device const uint* wrow, uint chunk) {
    if constexpr (IS_Q8) {
        return reinterpret_cast<device const uint4*>(wrow)[chunk];
    } else {
        uint wb = chunk * 3u;
        return uint4(wrow[wb + 0u], wrow[wb + 1u], wrow[wb + 2u], 0u);
    }
}

template <bool IS_Q8>
Q68_INLINE void q68_matmul_row_impl(device const float* x,
                                    device const uint* packed,
                                    device const ushort* scales,
                                    device const ushort* biases,
                                    device float* out,
                                    uint3 dims,
                                    uint2 group,
                                    uint2 grid_groups,
                                    uint2 tg_threads,
                                    uint lane,
                                    threadgroup float* shared_part) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint r = group.y;
    if (r >= rows || out_features == 0u || in_features == 0u) {
        return;
    }

    uint sg = lane >> 5u;
    uint l = lane & 31u;
    uint n_sgs = max(tg_threads.x >> 5u, 1u);
    uint groups_per_row = in_features / 64u;
    ulong words_per_row = ulong(groups_per_row) * (IS_Q8 ? 16ul : 12ul);
    uint num_chunks = in_features / 16u;
    device const float* xb = x + ulong(r) * ulong(in_features);
    ulong out_row = ulong(r) * ulong(out_features);

    // 1. 4-way intra-TG split-K on 1 output row per TG (`N <= 512 && K >= 256`, 128 threads).
    if (in_features >= 256u
        && n_sgs == Q68_ROW_SIMDGROUPS
        && grid_groups.x == out_features
        && out_features <= 512u) {
        uint n = group.x;
        if (n >= out_features) {
            return;
        }
        device const uint* wrow = packed + ulong(n) * words_per_row;
        device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
        device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint c_base = 0u;
        for (; c_base + 256u <= num_chunks; c_base += 256u) {
            uint c0 = c_base + lane;
            uint c1 = c_base + 128u + lane;
            ushort s0_b = srow[c0 >> 2u];
            ushort b0_b = brow[c0 >> 2u];
            ushort s1_b = srow[c1 >> 2u];
            ushort b1_b = brow[c1 >> 2u];
            uint4 w0 = q68_load_raw16<IS_Q8>(wrow, c0);
            uint4 w1 = q68_load_raw16<IS_Q8>(wrow, c1);
            acc0 = q68_fold16_stream<IS_Q8>(
                xb, c0 * 16u, w0.x, w0.y, w0.z, w0.w,
                q68_bf16_to_f32(s0_b), q68_bf16_to_f32(b0_b), acc0
            );
            acc1 = q68_fold16_stream<IS_Q8>(
                xb, c1 * 16u, w1.x, w1.y, w1.z, w1.w,
                q68_bf16_to_f32(s1_b), q68_bf16_to_f32(b1_b), acc1
            );
        }
        uint c0 = c_base + lane;
        uint c1 = c_base + 128u + lane;
        if (c0 < num_chunks) {
            ushort s0_b = srow[c0 >> 2u];
            ushort b0_b = brow[c0 >> 2u];
            uint4 w0 = q68_load_raw16<IS_Q8>(wrow, c0);
            if (c1 < num_chunks) {
                ushort s1_b = srow[c1 >> 2u];
                ushort b1_b = brow[c1 >> 2u];
                uint4 w1 = q68_load_raw16<IS_Q8>(wrow, c1);
                acc1 = q68_fold16_stream<IS_Q8>(
                    xb, c1 * 16u, w1.x, w1.y, w1.z, w1.w,
                    q68_bf16_to_f32(s1_b), q68_bf16_to_f32(b1_b), acc1
                );
            }
            acc0 = q68_fold16_stream<IS_Q8>(
                xb, c0 * 16u, w0.x, w0.y, w0.z, w0.w,
                q68_bf16_to_f32(s0_b), q68_bf16_to_f32(b0_b), acc0
            );
        }
        float s = simd_sum(acc0 + acc1);
        if (l == 0u) {
            shared_part[sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            out[out_row + ulong(n)] =
                (shared_part[0] + shared_part[1]) + (shared_part[2] + shared_part[3]);
        }
        return;
    }

    // 2. Zero-barrier 8 output rows/TG (`groups_x == ceil(N / 8)`, 128 threads = 4 warps/TG):
    //    2 output rows per simdgroup sharing L1 `float4` activation loads and `sum_x`
    //    while overlapping two independent row weight fetches in flight.
    uint n0 = group.x * (Q68_ROW_SIMDGROUPS * 2u) + sg * 2u;
    if (n0 >= out_features) {
        return;
    }
    uint n1 = n0 + 1u;
    device const uint* wrow0 = packed + ulong(n0) * words_per_row;
    device const ushort* srow0 = scales + ulong(n0) * ulong(groups_per_row);
    device const ushort* brow0 = biases + ulong(n0) * ulong(groups_per_row);

    if (n1 < out_features) {
        device const uint* wrow1 = packed + ulong(n1) * words_per_row;
        device const ushort* srow1 = scales + ulong(n1) * ulong(groups_per_row);
        device const ushort* brow1 = biases + ulong(n1) * ulong(groups_per_row);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint c = l; c < num_chunks; c += 32u) {
            uint g = c >> 2u;
            ushort s0_b = srow0[g];
            ushort b0_b = brow0[g];
            ushort s1_b = srow1[g];
            ushort b1_b = brow1[g];
            uint4 w0 = q68_load_raw16<IS_Q8>(wrow0, c);
            uint4 w1 = q68_load_raw16<IS_Q8>(wrow1, c);

            device const float4* xv = reinterpret_cast<device const float4*>(xb + ulong(c * 16u));
            float4 x0 = xv[0];
            float4 x1 = xv[1];
            float4 x2 = xv[2];
            float4 x3 = xv[3];
            float4 sx = (x0 + x1) + (x2 + x3);
            float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

            float dot0 = 0.0f;
            float dot1 = 0.0f;
            if constexpr (IS_Q8) {
                dot0 = q8_dot4_raw(w0.x, x0, dot0);
                dot0 = q8_dot4_raw(w0.y, x1, dot0);
                dot0 = q8_dot4_raw(w0.z, x2, dot0);
                dot0 = q8_dot4_raw(w0.w, x3, dot0);
                dot1 = q8_dot4_raw(w1.x, x0, dot1);
                dot1 = q8_dot4_raw(w1.y, x1, dot1);
                dot1 = q8_dot4_raw(w1.z, x2, dot1);
                dot1 = q8_dot4_raw(w1.w, x3, dot1);
            } else {
                dot0 = q6_dot4_raw(w0.x, x0, dot0);
                dot0 = q6_dot4_raw((w0.x >> 24u) | (w0.y << 8u), x1, dot0);
                dot0 = q6_dot4_raw((w0.y >> 16u) | (w0.z << 16u), x2, dot0);
                dot0 = q6_dot4_raw(w0.z >> 8u, x3, dot0);
                dot1 = q6_dot4_raw(w1.x, x0, dot1);
                dot1 = q6_dot4_raw((w1.x >> 24u) | (w1.y << 8u), x1, dot1);
                dot1 = q6_dot4_raw((w1.y >> 16u) | (w1.z << 16u), x2, dot1);
                dot1 = q6_dot4_raw(w1.z >> 8u, x3, dot1);
            }
            acc0 = fma(q68_bf16_to_f32(s0_b), dot0, fma(q68_bf16_to_f32(b0_b), sum_x, acc0));
            acc1 = fma(q68_bf16_to_f32(s1_b), dot1, fma(q68_bf16_to_f32(b1_b), sum_x, acc1));
        }
        float sum0 = simd_sum(acc0);
        float sum1 = simd_sum(acc1);
        if (l == 0u) {
            out[out_row + ulong(n0)] = sum0;
            out[out_row + ulong(n1)] = sum1;
        }
        return;
    }

    float acc0 = 0.0f;
    for (uint c = l; c < num_chunks; c += 32u) {
        ushort s0_b = srow0[c >> 2u];
        ushort b0_b = brow0[c >> 2u];
        uint4 w0 = q68_load_raw16<IS_Q8>(wrow0, c);
        acc0 = q68_fold16_stream<IS_Q8>(
            xb, c * 16u, w0.x, w0.y, w0.z, w0.w,
            q68_bf16_to_f32(s0_b), q68_bf16_to_f32(b0_b), acc0
        );
    }
    float sum = simd_sum(acc0);
    if (l == 0u) {
        out[out_row + ulong(n0)] = sum;
    }
}

kernel void q6_matmul_row(device const float* x [[buffer(0)]],         // [rows, in]
                          device const uint* packed [[buffer(1)]],     // [out, in * 3 / 16]
                          device const ushort* scales [[buffer(2)]],   // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],   // [out, in / 64]
                          device float* out [[buffer(4)]],             // [rows, out]
                          constant uint3& dims [[buffer(5)]],          // (rows, out, in)
                          uint2 group [[threadgroup_position_in_grid]],
                          uint2 grid_groups [[threadgroups_per_grid]],
                          uint2 tg_threads [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[Q68_ROW_SIMDGROUPS];
    q68_matmul_row_impl<false>(
        x, packed, scales, biases, out, dims, group, grid_groups, tg_threads, lane, shared_part
    );
}

kernel void q8_matmul_row(device const float* x [[buffer(0)]],         // [rows, in]
                          device const uint* packed [[buffer(1)]],     // [out, in / 4]
                          device const ushort* scales [[buffer(2)]],   // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],   // [out, in / 64]
                          device float* out [[buffer(4)]],             // [rows, out]
                          constant uint3& dims [[buffer(5)]],          // (rows, out, in)
                          uint2 group [[threadgroup_position_in_grid]],
                          uint2 grid_groups [[threadgroups_per_grid]],
                          uint2 tg_threads [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[Q68_ROW_SIMDGROUPS];
    q68_matmul_row_impl<true>(
        x, packed, scales, biases, out, dims, group, grid_groups, tg_threads, lane, shared_part
    );
}

struct Q8MultiProj2Params {
    uint rows;
    uint in_features;
    uint out0;
    uint out1;
    uint g0;
    uint g1;
    uint pad0;
    uint pad1;
};

struct Q8MultiProj3Params {
    uint rows;
    uint in_features;
    uint out0;
    uint out1;
    uint out2;
    uint g0;
    uint g1;
    uint g2;
};

struct Q8MultiProj4Params {
    uint rows;
    uint in_features;
    uint out0;
    uint out1;
    uint out2;
    uint out3;
    uint g0;
    uint g1;
    uint g2;
    uint g3;
    uint pad0;
    uint pad1;
};

kernel void q8_matmul_row_pair(device const float* x [[buffer(0)]],
                               device const uint* p0 [[buffer(1)]],
                               device const ushort* s0 [[buffer(2)]],
                               device const ushort* b0 [[buffer(3)]],
                               device float* o0 [[buffer(4)]],
                               device const uint* p1 [[buffer(5)]],
                               device const ushort* s1 [[buffer(6)]],
                               device const ushort* b1 [[buffer(7)]],
                               device float* o1 [[buffer(8)]],
                               constant Q8MultiProj2Params& params [[buffer(9)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint2 grid_groups [[threadgroups_per_grid]],
                               uint2 tg_threads [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_threadgroup]]) {
    uint local_gx = group.x;
    uint local_groups_x;
    uint out_features;
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    if (local_gx < params.g0) {
        packed = p0;
        scales = s0;
        biases = b0;
        out = o0;
        out_features = params.out0;
        local_groups_x = params.g0;
    } else {
        local_gx -= params.g0;
        if (local_gx >= params.g1) {
            return;
        }
        packed = p1;
        scales = s1;
        biases = b1;
        out = o1;
        out_features = params.out1;
        local_groups_x = params.g1;
    }
    threadgroup float shared_part[Q68_ROW_SIMDGROUPS];
    q68_matmul_row_impl<true>(
        x,
        packed,
        scales,
        biases,
        out,
        uint3(params.rows, out_features, params.in_features),
        uint2(local_gx, group.y),
        uint2(local_groups_x, grid_groups.y),
        tg_threads,
        lane,
        shared_part
    );
}

kernel void q8_matmul_row_triple(device const float* x [[buffer(0)]],
                                 device const uint* p0 [[buffer(1)]],
                                 device const ushort* s0 [[buffer(2)]],
                                 device const ushort* b0 [[buffer(3)]],
                                 device float* o0 [[buffer(4)]],
                                 device const uint* p1 [[buffer(5)]],
                                 device const ushort* s1 [[buffer(6)]],
                                 device const ushort* b1 [[buffer(7)]],
                                 device float* o1 [[buffer(8)]],
                                 device const uint* p2 [[buffer(9)]],
                                 device const ushort* s2 [[buffer(10)]],
                                 device const ushort* b2 [[buffer(11)]],
                                 device float* o2 [[buffer(12)]],
                                 constant Q8MultiProj3Params& params [[buffer(13)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint2 grid_groups [[threadgroups_per_grid]],
                                 uint2 tg_threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    uint local_gx = group.x;
    uint local_groups_x;
    uint out_features;
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    const uint g01 = params.g0 + params.g1;
    if (local_gx < params.g0) {
        packed = p0;
        scales = s0;
        biases = b0;
        out = o0;
        out_features = params.out0;
        local_groups_x = params.g0;
    } else if (local_gx < g01) {
        local_gx -= params.g0;
        packed = p1;
        scales = s1;
        biases = b1;
        out = o1;
        out_features = params.out1;
        local_groups_x = params.g1;
    } else {
        local_gx -= g01;
        if (local_gx >= params.g2) {
            return;
        }
        packed = p2;
        scales = s2;
        biases = b2;
        out = o2;
        out_features = params.out2;
        local_groups_x = params.g2;
    }
    threadgroup float shared_part[Q68_ROW_SIMDGROUPS];
    q68_matmul_row_impl<true>(
        x,
        packed,
        scales,
        biases,
        out,
        uint3(params.rows, out_features, params.in_features),
        uint2(local_gx, group.y),
        uint2(local_groups_x, grid_groups.y),
        tg_threads,
        lane,
        shared_part
    );
}

kernel void q8_matmul_row_quad(device const float* x [[buffer(0)]],
                               device const uint* p0 [[buffer(1)]],
                               device const ushort* s0 [[buffer(2)]],
                               device const ushort* b0 [[buffer(3)]],
                               device float* o0 [[buffer(4)]],
                               device const uint* p1 [[buffer(5)]],
                               device const ushort* s1 [[buffer(6)]],
                               device const ushort* b1 [[buffer(7)]],
                               device float* o1 [[buffer(8)]],
                               device const uint* p2 [[buffer(9)]],
                               device const ushort* s2 [[buffer(10)]],
                               device const ushort* b2 [[buffer(11)]],
                               device float* o2 [[buffer(12)]],
                               device const uint* p3 [[buffer(13)]],
                               device const ushort* s3 [[buffer(14)]],
                               device const ushort* b3 [[buffer(15)]],
                               device float* o3 [[buffer(16)]],
                               constant Q8MultiProj4Params& params [[buffer(17)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint2 grid_groups [[threadgroups_per_grid]],
                               uint2 tg_threads [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_threadgroup]]) {
    uint local_gx = group.x;
    uint local_groups_x;
    uint out_features;
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    const uint g01 = params.g0 + params.g1;
    const uint g012 = g01 + params.g2;
    if (local_gx < params.g0) {
        packed = p0;
        scales = s0;
        biases = b0;
        out = o0;
        out_features = params.out0;
        local_groups_x = params.g0;
    } else if (local_gx < g01) {
        local_gx -= params.g0;
        packed = p1;
        scales = s1;
        biases = b1;
        out = o1;
        out_features = params.out1;
        local_groups_x = params.g1;
    } else if (local_gx < g012) {
        local_gx -= g01;
        packed = p2;
        scales = s2;
        biases = b2;
        out = o2;
        out_features = params.out2;
        local_groups_x = params.g2;
    } else {
        local_gx -= g012;
        if (local_gx >= params.g3) {
            return;
        }
        packed = p3;
        scales = s3;
        biases = b3;
        out = o3;
        out_features = params.out3;
        local_groups_x = params.g3;
    }
    threadgroup float shared_part[Q68_ROW_SIMDGROUPS];
    q68_matmul_row_impl<true>(
        x,
        packed,
        scales,
        biases,
        out,
        uint3(params.rows, out_features, params.in_features),
        uint2(local_gx, group.y),
        uint2(local_groups_x, grid_groups.y),
        tg_threads,
        lane,
        shared_part
    );
}

// Weight-reusing skinny (`M = 2..=8`) HMMA kernels:
// - `N < 1024`: 256-thread (`NT = 1, S = 8`) `simdgroup_half8x8` HMMA (`512` warps on `N = 512`).
// - `1024 <= N <= 4096`: 128-thread (`NT = 2, S = 4`) `simdgroup_half8x8` HMMA (`36 % 4 == 0`, 1-wave).
// - `N > 4096`: 256-thread (`NT = 2, S = 8`) `simdgroup_half8x8` HMMA.
template <bool IS_Q8, uint NT, uint S>
Q68_INLINE void q68_matmul_skinny_tile(device const float* x,
                                       device const uint* packed,
                                       device const ushort* scales,
                                       device const ushort* biases,
                                       device float* out,
                                       uint3 dims,
                                       uint2 group,
                                       uint sgi,
                                       uint l,
                                       threadgroup float* part) {
    const uint R = dims.x;
    const uint N = dims.y;
    const uint K = dims.z;
    const uint n0 = group.x * (8u * NT);
    const uint m0 = group.y * 8u;
    if (R == 0u || N == 0u || K == 0u || n0 >= N || m0 >= R) {
        return;
    }

    const uint G = K >> 6u;
    const ulong K_ul = ulong(K);
    const ulong N_ul = ulong(N);
    const ulong groups_per_row = ulong(G);
    const ulong words_per_row = groups_per_row * (IS_Q8 ? 16ul : 12ul);

    const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
    const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);
    const uint c16 = fn >> 1u;

    const uint r0 = min(m0 + fn, R - 1u);
    const uint r1 = min(m0 + fn + 1u, R - 1u);
    device const float* x0_base = x + ulong(r0) * K_ul + ulong(8u * fm);
    device const float* x1_base = x + ulong(r1) * K_ul + ulong(8u * fm);

    device const uint* wptr[NT];
    device const ushort* sptr[NT];
    device const ushort* bptr[NT];
    float2 acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, N - 1u);
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(c16 * (IS_Q8 ? 4u : 3u));
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
        acc[t] = float2(0.0f);
    }

    for (uint g = sgi; g < G; g += S) {
        // 1. Issue all DRAM weight/scale/bias loads and L1 activation loads up front
        //    before any dependent ALU ops so all `NT` tiles overlap in flight.
        uint4 raw_w[NT];
        ushort raw_s[NT];
        ushort raw_b[NT];
        const ulong w_col = ulong(g) * (IS_Q8 ? 16ul : 12ul);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const uint* wp = wptr[t] + w_col;
            if constexpr (IS_Q8) {
                raw_w[t] = *reinterpret_cast<device const uint4*>(wp);
            } else {
                raw_w[t] = uint4(wp[0], wp[1], wp[2], 0u);
            }
            raw_s[t] = sptr[t][g];
            raw_b[t] = bptr[t][g];
        }

        const ulong xo = ulong(64u * g);
        const float4 fa0 = *reinterpret_cast<device const float4*>(x0_base + xo);
        const float4 fb0 = *reinterpret_cast<device const float4*>(x1_base + xo);
        const float4 fa1 = *reinterpret_cast<device const float4*>(x0_base + xo + 4ul);
        const float4 fb1 = *reinterpret_cast<device const float4*>(x1_base + xo + 4ul);

        // 2. Process L1-hot activations while DRAM weight loads complete.
        const half4 ha0 = half4(fa0);
        const half4 hb0 = half4(fb0);
        const half4 ha1 = half4(fa1);
        const half4 hb1 = half4(fb1);

        const float4 sfa = fa0 + fa1;
        const float4 sfb = fb0 + fb1;
        float2 sum_r = float2(
            (sfa.x + sfa.y) + (sfa.z + sfa.w),
            (sfb.x + sfb.y) + (sfb.z + sfb.w)
        );
        sum_r += simd_shuffle_xor(sum_r, ushort(2));
        sum_r += simd_shuffle_xor(sum_r, ushort(4));
        sum_r += simd_shuffle_xor(sum_r, ushort(16));

        simdgroup_matrix<float, 8, 8> P[NT];
        uint2 p0[NT];
        uint2 p1[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            P[t] = simdgroup_matrix<float, 8, 8>(0.0f);
            if constexpr (IS_Q8) {
                p0[t] = uint2(raw_w[t].x, raw_w[t].z);
                p1[t] = uint2(raw_w[t].y, raw_w[t].w);
            } else {
                uint u0 = raw_w[t].x;
                uint u1 = raw_w[t].y;
                uint u2 = raw_w[t].z;
                p0[t] = uint2(u0, (u1 >> 16u) | (u2 << 16u));
                p1[t] = uint2((u0 >> 24u) | (u1 << 8u), u2 >> 8u);
            }
        }

        constexpr uint MASK = IS_Q8 ? 0xFFu : 0x3Fu;
        constexpr uint SHIFT = IS_Q8 ? 8u : 6u;
        constexpr half CENTER = IS_Q8 ? 1152.0h : 1056.0h;

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b;
            reinterpret_cast<thread half2&>(b.thread_elements()) = half2(ha0[s], hb0[s]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                uint pair = (p0[t].x & MASK) | ((p0[t].y & MASK) << 16u) | 0x64006400u;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    as_type<half2>(pair) - half2(CENTER);
                p0[t] >>= SHIFT;
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b;
            reinterpret_cast<thread half2&>(b.thread_elements()) = half2(ha1[s], hb1[s]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                uint pair = (p1[t].x & MASK) | ((p1[t].y & MASK) << 16u) | 0x64006400u;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    as_type<half2>(pair) - half2(CENTER);
                p1[t] >>= SHIFT;
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float s_val = q68_bf16_to_f32(raw_s[t]);
            float bi_adj = fma(s_val, IS_Q8 ? 128.0f : 32.0f, q68_bf16_to_f32(raw_b[t]));
            const float2 pv = reinterpret_cast<thread float2&>(P[t].thread_elements());
            acc[t] = fma(float2(bi_adj), sum_r, fma(float2(s_val), pv, acc[t]));
        }
    }

    const uint tg_base = sgi * (NT * 64u);
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint c_local = 8u * t + fm;
        part[tg_base + fn * (8u * NT) + c_local] = acc[t].x;
        part[tg_base + (fn + 1u) * (8u * NT) + c_local] = acc[t].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sgi * 32u + l; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            v += part[q * (NT * 64u) + i];
        }
        const uint row = m0 + i / (8u * NT);
        const uint col = n0 + i % (8u * NT);
        if (row < R && col < N) {
            out[ulong(row) * N_ul + ulong(col)] = v;
        }
    }
}

kernel void q6_matmul_skinny(device const float* x [[buffer(0)]],        // [rows, in]
                             device const uint* packed [[buffer(1)]],    // [out, in * 3 / 16]
                             device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                             device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                             device float* out [[buffer(4)]],            // [rows, out]
                             constant uint3& dims [[buffer(5)]],         // (rows, out, in)
                             uint2 group [[threadgroup_position_in_grid]],
                             uint2 tg_threads [[threads_per_threadgroup]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8u * 2u * 64u];
    if (tg_threads.x >= 512u) {
        q68_matmul_skinny_tile<false, 1u, 16u>(
            x, packed, scales, biases, out, dims, group, sgi, lane, part
        );
    } else {
        q68_matmul_skinny_tile<false, 2u, 8u>(
            x, packed, scales, biases, out, dims, group, sgi, lane, part
        );
    }
}

kernel void q8_matmul_skinny(device const float* x [[buffer(0)]],        // [rows, in]
                             device const uint* packed [[buffer(1)]],    // [out, in / 4]
                             device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                             device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                             device float* out [[buffer(4)]],            // [rows, out]
                             constant uint3& dims [[buffer(5)]],         // (rows, out, in)
                             uint2 group [[threadgroup_position_in_grid]],
                             uint2 tg_threads [[threads_per_threadgroup]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8u * 2u * 64u];
    if (tg_threads.x >= 512u) {
        q68_matmul_skinny_tile<true, 1u, 16u>(
            x, packed, scales, biases, out, dims, group, sgi, lane, part
        );
    } else {
        q68_matmul_skinny_tile<true, 2u, 8u>(
            x, packed, scales, biases, out, dims, group, sgi, lane, part
        );
    }
}

kernel void q8_matmul_skinny_pair(device const float* x [[buffer(0)]],
                                  device const uint* p0 [[buffer(1)]],
                                  device const ushort* s0 [[buffer(2)]],
                                  device const ushort* b0 [[buffer(3)]],
                                  device float* o0 [[buffer(4)]],
                                  device const uint* p1 [[buffer(5)]],
                                  device const ushort* s1 [[buffer(6)]],
                                  device const ushort* b1 [[buffer(7)]],
                                  device float* o1 [[buffer(8)]],
                                  constant Q8MultiProj2Params& params [[buffer(9)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint2 tg_threads [[threads_per_threadgroup]],
                                  uint sgi [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint local_gx = group.x;
    uint out_features;
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    if (local_gx < params.g0) {
        packed = p0;
        scales = s0;
        biases = b0;
        out = o0;
        out_features = params.out0;
    } else {
        local_gx -= params.g0;
        if (local_gx >= params.g1) {
            return;
        }
        packed = p1;
        scales = s1;
        biases = b1;
        out = o1;
        out_features = params.out1;
    }
    threadgroup float part[8u * 2u * 64u];
    const uint3 dims = uint3(params.rows, out_features, params.in_features);
    const uint2 local_group = uint2(local_gx, group.y);
    if (tg_threads.x >= 512u) {
        q68_matmul_skinny_tile<true, 1u, 16u>(
            x, packed, scales, biases, out, dims, local_group, sgi, lane, part
        );
    } else {
        q68_matmul_skinny_tile<true, 2u, 8u>(
            x, packed, scales, biases, out, dims, local_group, sgi, lane, part
        );
    }
}

kernel void q8_matmul_skinny_triple(device const float* x [[buffer(0)]],
                                    device const uint* p0 [[buffer(1)]],
                                    device const ushort* s0 [[buffer(2)]],
                                    device const ushort* b0 [[buffer(3)]],
                                    device float* o0 [[buffer(4)]],
                                    device const uint* p1 [[buffer(5)]],
                                    device const ushort* s1 [[buffer(6)]],
                                    device const ushort* b1 [[buffer(7)]],
                                    device float* o1 [[buffer(8)]],
                                    device const uint* p2 [[buffer(9)]],
                                    device const ushort* s2 [[buffer(10)]],
                                    device const ushort* b2 [[buffer(11)]],
                                    device float* o2 [[buffer(12)]],
                                    constant Q8MultiProj3Params& params [[buffer(13)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint2 tg_threads [[threads_per_threadgroup]],
                                    uint sgi [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint local_gx = group.x;
    uint out_features;
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    const uint g01 = params.g0 + params.g1;
    if (local_gx < params.g0) {
        packed = p0;
        scales = s0;
        biases = b0;
        out = o0;
        out_features = params.out0;
    } else if (local_gx < g01) {
        local_gx -= params.g0;
        packed = p1;
        scales = s1;
        biases = b1;
        out = o1;
        out_features = params.out1;
    } else {
        local_gx -= g01;
        if (local_gx >= params.g2) {
            return;
        }
        packed = p2;
        scales = s2;
        biases = b2;
        out = o2;
        out_features = params.out2;
    }
    threadgroup float part[8u * 2u * 64u];
    const uint3 dims = uint3(params.rows, out_features, params.in_features);
    const uint2 local_group = uint2(local_gx, group.y);
    if (tg_threads.x >= 512u) {
        q68_matmul_skinny_tile<true, 1u, 16u>(
            x, packed, scales, biases, out, dims, local_group, sgi, lane, part
        );
    } else {
        q68_matmul_skinny_tile<true, 2u, 8u>(
            x, packed, scales, biases, out, dims, local_group, sgi, lane, part
        );
    }
}

kernel void q8_matmul_skinny_quad(device const float* x [[buffer(0)]],
                                  device const uint* p0 [[buffer(1)]],
                                  device const ushort* s0 [[buffer(2)]],
                                  device const ushort* b0 [[buffer(3)]],
                                  device float* o0 [[buffer(4)]],
                                  device const uint* p1 [[buffer(5)]],
                                  device const ushort* s1 [[buffer(6)]],
                                  device const ushort* b1 [[buffer(7)]],
                                  device float* o1 [[buffer(8)]],
                                  device const uint* p2 [[buffer(9)]],
                                  device const ushort* s2 [[buffer(10)]],
                                  device const ushort* b2 [[buffer(11)]],
                                  device float* o2 [[buffer(12)]],
                                  device const uint* p3 [[buffer(13)]],
                                  device const ushort* s3 [[buffer(14)]],
                                  device const ushort* b3 [[buffer(15)]],
                                  device float* o3 [[buffer(16)]],
                                  constant Q8MultiProj4Params& params [[buffer(17)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint2 tg_threads [[threads_per_threadgroup]],
                                  uint sgi [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint local_gx = group.x;
    uint out_features;
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    const uint g01 = params.g0 + params.g1;
    const uint g012 = g01 + params.g2;
    if (local_gx < params.g0) {
        packed = p0;
        scales = s0;
        biases = b0;
        out = o0;
        out_features = params.out0;
    } else if (local_gx < g01) {
        local_gx -= params.g0;
        packed = p1;
        scales = s1;
        biases = b1;
        out = o1;
        out_features = params.out1;
    } else if (local_gx < g012) {
        local_gx -= g01;
        packed = p2;
        scales = s2;
        biases = b2;
        out = o2;
        out_features = params.out2;
    } else {
        local_gx -= g012;
        if (local_gx >= params.g3) {
            return;
        }
        packed = p3;
        scales = s3;
        biases = b3;
        out = o3;
        out_features = params.out3;
    }
    threadgroup float part[8u * 2u * 64u];
    const uint3 dims = uint3(params.rows, out_features, params.in_features);
    const uint2 local_group = uint2(local_gx, group.y);
    if (tg_threads.x >= 512u) {
        q68_matmul_skinny_tile<true, 1u, 16u>(
            x, packed, scales, biases, out, dims, local_group, sgi, lane, part
        );
    } else {
        q68_matmul_skinny_tile<true, 2u, 8u>(
            x, packed, scales, biases, out, dims, local_group, sgi, lane, part
        );
    }
}

// Pre-converted FP16 activation + exact FP32 group-64 `row_sums` Q8G64 skinny HMMA
// (reuses `skinny_f32_to_f16_rowsums` from `nn_linear_row.metal` — halves activation
// L1/L2 traffic and eliminates per-group `float4 -> half4` casts & `simd_shuffle_xor`).
template <uint NT, uint S, uint KS>
Q68_INLINE void q8_matmul_skinny_f16_tile(device const half* x_half,
                                          device const float* row_sums,
                                          device const uint* packed,
                                          device const ushort* scales,
                                          device const ushort* biases,
                                          device float* out,
                                          uint3 dims,
                                          uint2 group,
                                          uint sgi,
                                          uint l,
                                          threadgroup float* part) {
    const uint R = dims.x;
    const uint N = dims.y;
    const uint K = dims.z;
    const uint n0 = group.x * (8u * NT);
    const uint m0 = (KS == 1u) ? (group.y * 8u) : 0u;
    const uint ks = (KS == 1u) ? 0u : group.y;
    if (R == 0u || N == 0u || K == 0u || n0 >= N || m0 >= R || ks >= KS) {
        return;
    }

    const uint G = K >> 6u;
    const uint g_start = (KS == 1u) ? 0u : ((ks * G) / KS);
    const uint g_end = (KS == 1u) ? G : (((ks + 1u) * G) / KS);
    const ulong K_ul = ulong(K);
    const ulong N_ul = ulong(N);
    const ulong groups_per_row = ulong(G);
    const ulong words_per_row = groups_per_row * 16ul;

    const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
    const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);
    const uint c16 = fn >> 1u;

    device const half* xh_base = x_half + ulong(m0 + fn) * K_ul + ulong(8u * fm);

    device const uint* wptr[NT];
    device const ushort* sptr[NT];
    device const ushort* bptr[NT];
    float2 acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, N - 1u);
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(c16 * 4u);
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
        acc[t] = float2(0.0f);
    }

    for (uint g = g_start + sgi; g < g_end; g += S) {
        uint4 raw_w[NT];
        ushort raw_s[NT];
        ushort raw_b[NT];
        const ulong w_col = ulong(g) * 16ul;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            raw_w[t] = *reinterpret_cast<device const uint4*>(wptr[t] + w_col);
            raw_s[t] = sptr[t][g];
            raw_b[t] = bptr[t][g];
        }

        const ulong xo = ulong(64u * g);
        const uint4 va = *reinterpret_cast<device const uint4*>(xh_base + xo);
        const uint4 vb = *reinterpret_cast<device const uint4*>(xh_base + K_ul + xo);
        const half4 ha0 = as_type<half4>(va.xy);
        const half4 ha1 = as_type<half4>(va.zw);
        const half4 hb0 = as_type<half4>(vb.xy);
        const half4 hb1 = as_type<half4>(vb.zw);
        const float2 sum_r = *reinterpret_cast<device const float2*>(
            row_sums + ulong(g * 16u + m0 + fn)
        );

        simdgroup_matrix<float, 8, 8> P[NT];
        uint2 p0[NT];
        uint2 p1[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            P[t] = simdgroup_matrix<float, 8, 8>(0.0f);
            p0[t] = uint2(raw_w[t].x, raw_w[t].z);
            p1[t] = uint2(raw_w[t].y, raw_w[t].w);
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b;
            reinterpret_cast<thread half2&>(b.thread_elements()) = half2(ha0[s], hb0[s]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                uint pair = (p0[t].x & 0xFFu) | ((p0[t].y & 0xFFu) << 16u) | 0x64006400u;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    as_type<half2>(pair) - half2(1152.0h);
                p0[t] >>= 8u;
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b;
            reinterpret_cast<thread half2&>(b.thread_elements()) = half2(ha1[s], hb1[s]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                uint pair = (p1[t].x & 0xFFu) | ((p1[t].y & 0xFFu) << 16u) | 0x64006400u;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    as_type<half2>(pair) - half2(1152.0h);
                p1[t] >>= 8u;
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float s_val = q68_bf16_to_f32(raw_s[t]);
            float bi_adj = fma(s_val, 128.0f, q68_bf16_to_f32(raw_b[t]));
            const float2 pv = reinterpret_cast<thread float2&>(P[t].thread_elements());
            acc[t] = fma(float2(bi_adj), sum_r, fma(float2(s_val), pv, acc[t]));
        }
    }

    const uint tg_base = sgi * (NT * 64u);
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint c_local = 8u * t + fm;
        part[tg_base + fn * (8u * NT) + c_local] = acc[t].x;
        part[tg_base + (fn + 1u) * (8u * NT) + c_local] = acc[t].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong slice_stride = ulong(R) * N_ul;
    for (uint i = sgi * 32u + l; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            v += part[q * (NT * 64u) + i];
        }
        const uint row = m0 + i / (8u * NT);
        const uint col = n0 + i % (8u * NT);
        if (row < R && col < N) {
            if constexpr (KS == 1u) {
                out[ulong(row) * N_ul + ulong(col)] = v;
            } else {
                out[ulong(ks) * slice_stride + ulong(row) * N_ul + ulong(col)] = v;
            }
        }
    }
}

kernel void q8_matmul_skinny_f16_r1_n1_s4(device const half* x_half [[buffer(0)]],
                                          device const float* row_sums [[buffer(1)]],
                                          device const uint* packed [[buffer(2)]],
                                          device const ushort* scales [[buffer(3)]],
                                          device const ushort* biases [[buffer(4)]],
                                          device float* out [[buffer(5)]],
                                          constant uint3& dims [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint sgi [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 1u * 64u];
    q8_matmul_skinny_f16_tile<1u, 4u, 1u>(
        x_half, row_sums, packed, scales, biases, out, dims, group, sgi, lane, part
    );
}

kernel void q8_matmul_skinny_f16_r1_n2_s4(device const half* x_half [[buffer(0)]],
                                          device const float* row_sums [[buffer(1)]],
                                          device const uint* packed [[buffer(2)]],
                                          device const ushort* scales [[buffer(3)]],
                                          device const ushort* biases [[buffer(4)]],
                                          device float* out [[buffer(5)]],
                                          constant uint3& dims [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint sgi [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    q8_matmul_skinny_f16_tile<2u, 4u, 1u>(
        x_half, row_sums, packed, scales, biases, out, dims, group, sgi, lane, part
    );
}

kernel void q8_matmul_skinny_f16_r1_n2_s8(device const half* x_half [[buffer(0)]],
                                          device const float* row_sums [[buffer(1)]],
                                          device const uint* packed [[buffer(2)]],
                                          device const ushort* scales [[buffer(3)]],
                                          device const ushort* biases [[buffer(4)]],
                                          device float* out [[buffer(5)]],
                                          constant uint3& dims [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint sgi [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8u * 2u * 64u];
    q8_matmul_skinny_f16_tile<2u, 8u, 1u>(
        x_half, row_sums, packed, scales, biases, out, dims, group, sgi, lane, part
    );
}

kernel void q8_matmul_skinny_f16_r1_n2_ks4(device const half* x_half [[buffer(0)]],
                                           device const float* row_sums [[buffer(1)]],
                                           device const uint* packed [[buffer(2)]],
                                           device const ushort* scales [[buffer(3)]],
                                           device const ushort* biases [[buffer(4)]],
                                           device float* partials [[buffer(5)]],
                                           constant uint3& dims [[buffer(6)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint sgi [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    q8_matmul_skinny_f16_tile<2u, 4u, 4u>(
        x_half, row_sums, packed, scales, biases, partials, dims, group, sgi, lane, part
    );
}

kernel void q8_matmul_skinny_splitk_reduce(device const float* partials [[buffer(0)]],
                                           device float* out [[buffer(1)]],
                                           constant uint3& dims [[buffer(2)]], // (R, N, KS)
                                           uint tgpig [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    const uint R = dims.x;
    const uint N = dims.y;
    const uint ks_count = dims.z;
    const ulong slice_stride = ulong(R) * ulong(N);
    const ulong idx = ulong(tgpig) * 128ul + ulong(tid);
    if (slice_stride == 0ul || idx >= slice_stride) {
        return;
    }
    float acc = 0.0f;
    for (uint ks = 0u; ks < ks_count; ++ks) {
        acc += partials[ulong(ks) * slice_stride + idx];
    }
    out[idx] = acc;
}

kernel void q8_matmul_skinny_f16_fused2_r1_n1_s4(device const half* x_half [[buffer(0)]],
                                                 device const float* row_sums [[buffer(1)]],
                                                 device const uint* packed0 [[buffer(2)]],
                                                 device const ushort* scales0 [[buffer(3)]],
                                                 device const ushort* biases0 [[buffer(4)]],
                                                 device float* out0 [[buffer(5)]],
                                                 device const uint* packed1 [[buffer(6)]],
                                                 device const ushort* scales1 [[buffer(7)]],
                                                 device const ushort* biases1 [[buffer(8)]],
                                                 device float* out1 [[buffer(9)]],
                                                 constant uint4& dims [[buffer(10)]], // (R, N0, N1, K)
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint sgi [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 1u * 64u];
    const uint gx0 = (dims.y + 7u) >> 3u;
    const bool second = group.x >= gx0;
    device const uint* p = second ? packed1 : packed0;
    device const ushort* s = second ? scales1 : scales0;
    device const ushort* b = second ? biases1 : biases0;
    device float* o = second ? out1 : out0;
    const uint n = second ? dims.z : dims.y;
    const uint2 g = second ? uint2(group.x - gx0, group.y) : group;
    const uint3 d = uint3(dims.x, n, dims.w);
    q8_matmul_skinny_f16_tile<1u, 4u, 1u>(
        x_half, row_sums, p, s, b, o, d, g, sgi, lane, part
    );
}

kernel void q8_matmul_skinny_f16_fused3_r1_n1_s4(device const half* x_half [[buffer(0)]],
                                                 device const float* row_sums [[buffer(1)]],
                                                 device const uint* packed0 [[buffer(2)]],
                                                 device const ushort* scales0 [[buffer(3)]],
                                                 device const ushort* biases0 [[buffer(4)]],
                                                 device float* out0 [[buffer(5)]],
                                                 device const uint* packed1 [[buffer(6)]],
                                                 device const ushort* scales1 [[buffer(7)]],
                                                 device const ushort* biases1 [[buffer(8)]],
                                                 device float* out1 [[buffer(9)]],
                                                 device const uint* packed2 [[buffer(10)]],
                                                 device const ushort* scales2 [[buffer(11)]],
                                                 device const ushort* biases2 [[buffer(12)]],
                                                 device float* out2 [[buffer(13)]],
                                                 constant uint4& dims0 [[buffer(14)]], // (R, N0, N1, N2)
                                                 constant uint& K [[buffer(15)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint sgi [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 1u * 64u];
    const uint gx0 = (dims0.y + 7u) >> 3u;
    const uint gx1 = (dims0.z + 7u) >> 3u;
    device const uint* p = packed0;
    device const ushort* s = scales0;
    device const ushort* b = biases0;
    device float* o = out0;
    uint n = dims0.y;
    uint gx = group.x;
    if (group.x >= gx0 + gx1) {
        p = packed2;
        s = scales2;
        b = biases2;
        o = out2;
        n = dims0.w;
        gx = group.x - (gx0 + gx1);
    } else if (group.x >= gx0) {
        p = packed1;
        s = scales1;
        b = biases1;
        o = out1;
        n = dims0.z;
        gx = group.x - gx0;
    }
    const uint3 d = uint3(dims0.x, n, K);
    q8_matmul_skinny_f16_tile<1u, 4u, 1u>(
        x_half, row_sums, p, s, b, o, d, uint2(gx, group.y), sgi, lane, part
    );
}

// ---------------------------------------------------------------------------
// Tiled Half-Operand HMMA Multi-Row Prefill Kernels: `q6_matmul_mma` & `q8_matmul_mma`
// ---------------------------------------------------------------------------
//
// `Q68_MMA_NR1 = 64` activation rows x `Q68_MMA_NR0 = 32` output columns per
// threadgroup (`128` threads = 4 simdgroups, `Q68_MMA_NK = 32` per sub-tile).
// Uses `simdgroup_half8x8` HMMA operands with FP32 `simdgroup_matrix<float, 8, 8>`
// accumulators and padded `half` threadgroup tiles (`[64, 40]` + `[32, 40]` =
// `7.5 KiB` total TG SRAM) so Apple8 fits 4 resident threadgroups per GPU core.
// Outer 64-input group loop loads BF16 `scale`/`bias` once per two `NK = 32`
// sub-tiles, dequantizes weights in FP32 to preserve full BF16 scale dynamic
// range, and software-pipelines DRAM loads against ping-pong HMMA execution.

constant uint Q68_MMA_NR1 = 64u;
constant uint Q68_MMA_NR0 = 32u;
constant uint Q68_MMA_NK = 32u;
constant uint Q68_MMA_BKP = Q68_MMA_NK + 8u;
constant uint Q68_MMA_BNP = Q68_MMA_NR0 + 8u;
constant uint Q68_MMA_SWIZZLE_M = 16u;

Q68_INLINE uint2 q68_swizzle_tile(uint2 grid_xy, uint grid_cols, uint grid_rows, uint swizzle_m) {
    uint row_group_base = (grid_xy.y / swizzle_m) * swizzle_m;
    uint group_m = min(swizzle_m, grid_rows - row_group_base);
    uint local_id = (grid_xy.y - row_group_base) * grid_cols + grid_xy.x;
    uint col_tile = local_id / group_m;
    uint row_tile = row_group_base + (local_id % group_m);
    return uint2(col_tile, row_tile);
}

Q68_INLINE void q68_mma_load_frag_4x2(const threadgroup half* act_tile,
                                      const threadgroup half* w_tile,
                                      uint as_off,
                                      uint bs_off,
                                      thread simdgroup_half8x8* ma,
                                      thread simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        reinterpret_cast<thread uint&>(ma[m].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&act_tile[as_off + m * 16u * Q68_MMA_BKP]);
    }
    #pragma unroll
    for (uint n = 0u; n < 2u; ++n) {
        reinterpret_cast<thread uint&>(mb[n].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&w_tile[bs_off + n * 16u]);
    }
}

Q68_INLINE void q68_mma_hmma_step_4x2(thread simdgroup_matrix<float, 8, 8>* acc,
                                      thread const simdgroup_half8x8* ma,
                                      thread const simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        uint n0 = (m & 1u);
        uint n1 = 1u - n0;
        simdgroup_multiply_accumulate(acc[m * 2u + n0], ma[m], mb[n0], acc[m * 2u + n0]);
        simdgroup_multiply_accumulate(acc[m * 2u + n1], ma[m], mb[n1], acc[m * 2u + n1]);
    }
}

Q68_INLINE void q68_mma_fold_subtile_64x32(const threadgroup half* act_tile,
                                           const threadgroup half* w_tile,
                                           uint as_base,
                                           uint bs_base,
                                           thread simdgroup_matrix<float, 8, 8>* acc) {
    simdgroup_half8x8 ma0[4], mb0[2];
    simdgroup_half8x8 ma1[4], mb1[2];
    q68_mma_load_frag_4x2(act_tile, w_tile, as_base, bs_base, ma0, mb0);
    q68_mma_load_frag_4x2(act_tile, w_tile, as_base + 8u, bs_base + 8u * Q68_MMA_BNP, ma1, mb1);
    q68_mma_hmma_step_4x2(acc, ma0, mb0);
    q68_mma_load_frag_4x2(act_tile, w_tile, as_base + 16u, bs_base + 16u * Q68_MMA_BNP, ma0, mb0);
    q68_mma_hmma_step_4x2(acc, ma1, mb1);
    q68_mma_load_frag_4x2(act_tile, w_tile, as_base + 24u, bs_base + 24u * Q68_MMA_BNP, ma1, mb1);
    q68_mma_hmma_step_4x2(acc, ma0, mb0);
    q68_mma_hmma_step_4x2(acc, ma1, mb1);
}

Q68_INLINE void q6_mma_unpack8_transposed(uint w0,
                                          uint w1,
                                          bool odd_half,
                                          float scale,
                                          float bias,
                                          threadgroup half* wdst) {
    uint a0 = odd_half ? ((w0 >> 16u) | (w1 << 16u)) : w0;
    uint a1 = odd_half ? (w1 >> 8u) : ((w0 >> 24u) | (w1 << 8u));
    half4 d_lo = half4(fma(q6_unpack4_raw(a0), float4(scale), float4(bias)));
    half4 d_hi = half4(fma(q6_unpack4_raw(a1), float4(scale), float4(bias)));
    wdst[0u * Q68_MMA_BNP] = d_lo.x;
    wdst[1u * Q68_MMA_BNP] = d_lo.y;
    wdst[2u * Q68_MMA_BNP] = d_lo.z;
    wdst[3u * Q68_MMA_BNP] = d_lo.w;
    wdst[4u * Q68_MMA_BNP] = d_hi.x;
    wdst[5u * Q68_MMA_BNP] = d_hi.y;
    wdst[6u * Q68_MMA_BNP] = d_hi.z;
    wdst[7u * Q68_MMA_BNP] = d_hi.w;
}

Q68_INLINE void q8_mma_unpack8_transposed(uint2 pair,
                                          float scale,
                                          float bias,
                                          threadgroup half* wdst) {
    half4 d_lo = half4(fma(float4(as_type<uchar4>(pair.x)), float4(scale), float4(bias)));
    half4 d_hi = half4(fma(float4(as_type<uchar4>(pair.y)), float4(scale), float4(bias)));
    wdst[0u * Q68_MMA_BNP] = d_lo.x;
    wdst[1u * Q68_MMA_BNP] = d_lo.y;
    wdst[2u * Q68_MMA_BNP] = d_lo.z;
    wdst[3u * Q68_MMA_BNP] = d_lo.w;
    wdst[4u * Q68_MMA_BNP] = d_hi.x;
    wdst[5u * Q68_MMA_BNP] = d_hi.y;
    wdst[6u * Q68_MMA_BNP] = d_hi.z;
    wdst[7u * Q68_MMA_BNP] = d_hi.w;
}

Q68_INLINE void q68_mma_store_64x32(device float* out,
                                    uint rows,
                                    uint out_features,
                                    uint row_base,
                                    uint col_base,
                                    bool full_m,
                                    bool full_n,
                                    short tm,
                                    short tn,
                                    short fm,
                                    short fn,
                                    thread simdgroup_matrix<float, 8, 8>* acc) {
    const ulong out_ul = ulong(out_features);
    if (full_m && full_n) {
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            uint r0 = row_base + uint(tm + fm) + m * 16u;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint c0 = col_base + uint(tn + fn) + j * 16u;
                float2 frag =
                    reinterpret_cast<thread float2&>(acc[m * 2u + j].thread_elements());
                *reinterpret_cast<device packed_float2*>(out + ulong(r0) * out_ul + ulong(c0)) =
                    frag;
            }
        }
        return;
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        uint r0 = row_base + uint(tm + fm) + m * 16u;
        if (r0 < rows) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint c0 = col_base + uint(tn + fn) + j * 16u;
                float2 frag =
                    reinterpret_cast<thread float2&>(acc[m * 2u + j].thread_elements());
                if (c0 < out_features) {
                    out[ulong(r0) * out_ul + ulong(c0)] = frag.x;
                }
                if (c0 + 1u < out_features) {
                    out[ulong(r0) * out_ul + ulong(c0 + 1u)] = frag.y;
                }
            }
        }
    }
}

kernel void q6_matmul_mma(device const float* x [[buffer(0)]],        // [rows, in]
                          device const uint* packed [[buffer(1)]],    // [out, in * 3 / 16]
                          device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                          device float* out [[buffer(4)]],            // [rows, out]
                          constant uint4& dims [[buffer(5)]],         // (rows, out, in, 0)
                          uint3 grid [[threadgroup_position_in_grid]],
                          uint3 tid [[thread_position_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint grid_cols = (out_features + Q68_MMA_NR0 - 1u) / Q68_MMA_NR0;
    uint grid_rows = (rows + Q68_MMA_NR1 - 1u) / Q68_MMA_NR1;
    uint2 swizzled = q68_swizzle_tile(grid.xy, grid_cols, grid_rows, Q68_MMA_SWIZZLE_M);

    uint lane = tid.x;
    uint slid = lane & 31u;
    uint col_base = swizzled.x * Q68_MMA_NR0;
    uint row_base = swizzled.y * Q68_MMA_NR1;

    bool full_m = row_base + Q68_MMA_NR1 <= rows;
    bool full_n = col_base + Q68_MMA_NR0 <= out_features;

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sgi >> 1u);
    short tn = 8 * short(sgi & 1u);

    uint as_base = uint(tm + fm) * Q68_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * Q68_MMA_BNP + uint(tn + fn);

    alignas(16) threadgroup half act_tile[Q68_MMA_NR1 * Q68_MMA_BKP];
    alignas(16) threadgroup half w_tile[Q68_MMA_NK * Q68_MMA_BNP];

    simdgroup_matrix<float, 8, 8> acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint num_groups = in_features / 64u;
    ulong groups_per_row = ulong(num_groups);
    ulong words_per_row = groups_per_row * 12ul;

    // 128 lanes stage `[64, 32]` activations via 4 `float4` loads per lane.
    uint ar0 = lane >> 3u;         // 0..15
    uint ak = (lane & 7u) * 4u;    // 0..28
    threadgroup half4* act_dst0 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 0u) * Q68_MMA_BKP + ak]);
    threadgroup half4* act_dst1 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 16u) * Q68_MMA_BKP + ak]);
    threadgroup half4* act_dst2 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 32u) * Q68_MMA_BKP + ak]);
    threadgroup half4* act_dst3 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 48u) * Q68_MMA_BKP + ak]);

    // Warp-uniform `w_sub = lane >> 5` (0..3) and contiguous `c = lane & 31`
    // eliminate both Q6 even/odd branch divergence and TG write bank conflicts.
    uint c = lane & 31u;
    uint w_sub = lane >> 5u;
    bool odd_half = (w_sub & 1u) != 0u;
    uint w_word_off = (w_sub >> 1u) * 3u + (w_sub & 1u);
    uint wcol = col_base + c;
    bool valid_col = full_n || (wcol < out_features);
    threadgroup half* wdst = w_tile + (w_sub * 8u) * Q68_MMA_BNP + c;

    if (full_m && full_n && num_groups > 0u) {
        device const float* x_r0 = x + ulong(row_base + ar0 + 0u) * ulong(in_features) + ulong(ak);
        device const float* x_r1 = x_r0 + 16ul * ulong(in_features);
        device const float* x_r2 = x_r0 + 32ul * ulong(in_features);
        device const float* x_r3 = x_r0 + 48ul * ulong(in_features);
        device const uint* w_ptr = packed + ulong(wcol) * words_per_row + ulong(w_word_off);
        device const ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        device const ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        ushort next_s = s_ptr[0];
        ushort next_b = b_ptr[0];
        float4 next_a0 = *reinterpret_cast<device const float4*>(x_r0);
        float4 next_a1 = *reinterpret_cast<device const float4*>(x_r1);
        float4 next_a2 = *reinterpret_cast<device const float4*>(x_r2);
        float4 next_a3 = *reinterpret_cast<device const float4*>(x_r3);
        uint next_w0 = w_ptr[0];
        uint next_w1 = w_ptr[1];

        for (uint g = 0u; g + 1u < num_groups; ++g) {
            float sc = q68_bf16_to_f32(next_s);
            float bi = q68_bf16_to_f32(next_b);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            q6_mma_unpack8_transposed(next_w0, next_w1, odd_half, sc, bi, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            next_a0 = *reinterpret_cast<device const float4*>(x_r0 + 32u);
            next_a1 = *reinterpret_cast<device const float4*>(x_r1 + 32u);
            next_a2 = *reinterpret_cast<device const float4*>(x_r2 + 32u);
            next_a3 = *reinterpret_cast<device const float4*>(x_r3 + 32u);
            next_w0 = w_ptr[6];
            next_w1 = w_ptr[7];
            next_s = s_ptr[g + 1u];
            next_b = b_ptr[g + 1u];

            q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            q6_mma_unpack8_transposed(next_w0, next_w1, odd_half, sc, bi, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 12u;
            next_a0 = *reinterpret_cast<device const float4*>(x_r0);
            next_a1 = *reinterpret_cast<device const float4*>(x_r1);
            next_a2 = *reinterpret_cast<device const float4*>(x_r2);
            next_a3 = *reinterpret_cast<device const float4*>(x_r3);
            next_w0 = w_ptr[0];
            next_w1 = w_ptr[1];

            q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float sc = q68_bf16_to_f32(next_s);
        float bi = q68_bf16_to_f32(next_b);
        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        q6_mma_unpack8_transposed(next_w0, next_w1, odd_half, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        next_a0 = *reinterpret_cast<device const float4*>(x_r0 + 32u);
        next_a1 = *reinterpret_cast<device const float4*>(x_r1 + 32u);
        next_a2 = *reinterpret_cast<device const float4*>(x_r2 + 32u);
        next_a3 = *reinterpret_cast<device const float4*>(x_r3 + 32u);
        next_w0 = w_ptr[6];
        next_w1 = w_ptr[7];

        q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        q6_mma_unpack8_transposed(next_w0, next_w1, odd_half, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
    } else if (num_groups > 0u) {
        bool r0_ok = (row_base + ar0 + 0u) < rows;
        bool r1_ok = (row_base + ar0 + 16u) < rows;
        bool r2_ok = (row_base + ar0 + 32u) < rows;
        bool r3_ok = (row_base + ar0 + 48u) < rows;
        if (!valid_col) {
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                wdst[e * Q68_MMA_BNP] = half(0.0h);
            }
        }
        device const float* x_r0 = x + ulong(row_base + ar0 + 0u) * ulong(in_features) + ulong(ak);
        device const float* x_r1 = x_r0 + 16ul * ulong(in_features);
        device const float* x_r2 = x_r0 + 32ul * ulong(in_features);
        device const float* x_r3 = x_r0 + 48ul * ulong(in_features);
        device const uint* w_ptr = packed + ulong(wcol) * words_per_row + ulong(w_word_off);
        device const ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        device const ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        for (uint g = 0u; g < num_groups; ++g) {
            float sc = valid_col ? q68_bf16_to_f32(s_ptr[g]) : 0.0f;
            float bi = valid_col ? q68_bf16_to_f32(b_ptr[g]) : 0.0f;

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                *act_dst0 =
                    r0_ok ? half4(*reinterpret_cast<device const float4*>(x_r0 + k_off)) : half4(0.0h);
                *act_dst1 =
                    r1_ok ? half4(*reinterpret_cast<device const float4*>(x_r1 + k_off)) : half4(0.0h);
                *act_dst2 =
                    r2_ok ? half4(*reinterpret_cast<device const float4*>(x_r2 + k_off)) : half4(0.0h);
                *act_dst3 =
                    r3_ok ? half4(*reinterpret_cast<device const float4*>(x_r3 + k_off)) : half4(0.0h);
                if (valid_col) {
                    uint w_off = sub * 6u;
                    q6_mma_unpack8_transposed(
                        w_ptr[w_off], w_ptr[w_off + 1u], odd_half, sc, bi, wdst
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 12u;
        }
    }

    q68_mma_store_64x32(
        out, rows, out_features, row_base, col_base, full_m, full_n, tm, tn, fm, fn, acc
    );
}

kernel void q8_matmul_mma(device const float* x [[buffer(0)]],        // [rows, in]
                          device const uint* packed [[buffer(1)]],    // [out, in / 4]
                          device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                          device float* out [[buffer(4)]],            // [rows, out]
                          constant uint4& dims [[buffer(5)]],         // (rows, out, in, 0)
                          uint3 grid [[threadgroup_position_in_grid]],
                          uint3 tid [[thread_position_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint grid_cols = (out_features + Q68_MMA_NR0 - 1u) / Q68_MMA_NR0;
    uint grid_rows = (rows + Q68_MMA_NR1 - 1u) / Q68_MMA_NR1;
    uint2 swizzled = q68_swizzle_tile(grid.xy, grid_cols, grid_rows, Q68_MMA_SWIZZLE_M);

    uint lane = tid.x;
    uint slid = lane & 31u;
    uint col_base = swizzled.x * Q68_MMA_NR0;
    uint row_base = swizzled.y * Q68_MMA_NR1;

    bool full_m = row_base + Q68_MMA_NR1 <= rows;
    bool full_n = col_base + Q68_MMA_NR0 <= out_features;

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sgi >> 1u);
    short tn = 8 * short(sgi & 1u);

    uint as_base = uint(tm + fm) * Q68_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * Q68_MMA_BNP + uint(tn + fn);

    alignas(16) threadgroup half act_tile[Q68_MMA_NR1 * Q68_MMA_BKP];
    alignas(16) threadgroup half w_tile[Q68_MMA_NK * Q68_MMA_BNP];

    simdgroup_matrix<float, 8, 8> acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint num_groups = in_features / 64u;
    ulong groups_per_row = ulong(num_groups);
    ulong words_per_row = ulong(in_features / 4u);

    uint ar0 = lane >> 3u;         // 0..15
    uint ak = (lane & 7u) * 4u;    // 0..28
    threadgroup half4* act_dst0 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 0u) * Q68_MMA_BKP + ak]);
    threadgroup half4* act_dst1 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 16u) * Q68_MMA_BKP + ak]);
    threadgroup half4* act_dst2 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 32u) * Q68_MMA_BKP + ak]);
    threadgroup half4* act_dst3 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 48u) * Q68_MMA_BKP + ak]);

    uint c = lane & 31u;
    uint w_sub = lane >> 5u;
    uint wcol = col_base + c;
    bool valid_col = full_n || (wcol < out_features);
    threadgroup half* wdst = w_tile + (w_sub * 8u) * Q68_MMA_BNP + c;

    if (full_m && full_n && num_groups > 0u) {
        device const float* x_r0 = x + ulong(row_base + ar0 + 0u) * ulong(in_features) + ulong(ak);
        device const float* x_r1 = x_r0 + 16ul * ulong(in_features);
        device const float* x_r2 = x_r0 + 32ul * ulong(in_features);
        device const float* x_r3 = x_r0 + 48ul * ulong(in_features);
        device const uint* w_ptr = packed + ulong(wcol) * words_per_row + ulong(w_sub * 2u);
        device const ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        device const ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        ushort next_s = s_ptr[0];
        ushort next_b = b_ptr[0];
        float4 next_a0 = *reinterpret_cast<device const float4*>(x_r0);
        float4 next_a1 = *reinterpret_cast<device const float4*>(x_r1);
        float4 next_a2 = *reinterpret_cast<device const float4*>(x_r2);
        float4 next_a3 = *reinterpret_cast<device const float4*>(x_r3);
        uint2 next_wp = *reinterpret_cast<device const uint2*>(w_ptr);

        for (uint g = 0u; g + 1u < num_groups; ++g) {
            float sc = q68_bf16_to_f32(next_s);
            float bi = q68_bf16_to_f32(next_b);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            q8_mma_unpack8_transposed(next_wp, sc, bi, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            next_a0 = *reinterpret_cast<device const float4*>(x_r0 + 32u);
            next_a1 = *reinterpret_cast<device const float4*>(x_r1 + 32u);
            next_a2 = *reinterpret_cast<device const float4*>(x_r2 + 32u);
            next_a3 = *reinterpret_cast<device const float4*>(x_r3 + 32u);
            next_wp = *reinterpret_cast<device const uint2*>(w_ptr + 8u);
            next_s = s_ptr[g + 1u];
            next_b = b_ptr[g + 1u];

            q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            q8_mma_unpack8_transposed(next_wp, sc, bi, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 16u;
            next_a0 = *reinterpret_cast<device const float4*>(x_r0);
            next_a1 = *reinterpret_cast<device const float4*>(x_r1);
            next_a2 = *reinterpret_cast<device const float4*>(x_r2);
            next_a3 = *reinterpret_cast<device const float4*>(x_r3);
            next_wp = *reinterpret_cast<device const uint2*>(w_ptr);

            q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float sc = q68_bf16_to_f32(next_s);
        float bi = q68_bf16_to_f32(next_b);
        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        q8_mma_unpack8_transposed(next_wp, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        next_a0 = *reinterpret_cast<device const float4*>(x_r0 + 32u);
        next_a1 = *reinterpret_cast<device const float4*>(x_r1 + 32u);
        next_a2 = *reinterpret_cast<device const float4*>(x_r2 + 32u);
        next_a3 = *reinterpret_cast<device const float4*>(x_r3 + 32u);
        next_wp = *reinterpret_cast<device const uint2*>(w_ptr + 8u);

        q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        q8_mma_unpack8_transposed(next_wp, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
    } else if (num_groups > 0u) {
        bool r0_ok = (row_base + ar0 + 0u) < rows;
        bool r1_ok = (row_base + ar0 + 16u) < rows;
        bool r2_ok = (row_base + ar0 + 32u) < rows;
        bool r3_ok = (row_base + ar0 + 48u) < rows;
        if (!valid_col) {
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                wdst[e * Q68_MMA_BNP] = half(0.0h);
            }
        }
        device const float* x_r0 = x + ulong(row_base + ar0 + 0u) * ulong(in_features) + ulong(ak);
        device const float* x_r1 = x_r0 + 16ul * ulong(in_features);
        device const float* x_r2 = x_r0 + 32ul * ulong(in_features);
        device const float* x_r3 = x_r0 + 48ul * ulong(in_features);
        device const uint* w_ptr = packed + ulong(wcol) * words_per_row + ulong(w_sub * 2u);
        device const ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        device const ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        for (uint g = 0u; g < num_groups; ++g) {
            float sc = valid_col ? q68_bf16_to_f32(s_ptr[g]) : 0.0f;
            float bi = valid_col ? q68_bf16_to_f32(b_ptr[g]) : 0.0f;

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                *act_dst0 =
                    r0_ok ? half4(*reinterpret_cast<device const float4*>(x_r0 + k_off)) : half4(0.0h);
                *act_dst1 =
                    r1_ok ? half4(*reinterpret_cast<device const float4*>(x_r1 + k_off)) : half4(0.0h);
                *act_dst2 =
                    r2_ok ? half4(*reinterpret_cast<device const float4*>(x_r2 + k_off)) : half4(0.0h);
                *act_dst3 =
                    r3_ok ? half4(*reinterpret_cast<device const float4*>(x_r3 + k_off)) : half4(0.0h);
                if (valid_col) {
                    uint2 pair = *reinterpret_cast<device const uint2*>(w_ptr + sub * 8u);
                    q8_mma_unpack8_transposed(pair, sc, bi, wdst);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                q68_mma_fold_subtile_64x32(act_tile, w_tile, as_base, bs_base, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 16u;
        }
    }

    q68_mma_store_64x32(
        out, rows, out_features, row_base, col_base, full_m, full_n, tm, tn, fm, fn, acc
    );
}
