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

// Pre-converted FP16 activation + exact FP32 group-64 `row_sums` Q6G64 / Q8G64 skinny HMMA
// (reuses `skinny_f32_to_f16_rowsums` from `nn_linear_row.metal` — halves activation
// L1/L2 traffic and eliminates per-group `float4 -> half4` casts & `simd_shuffle_xor`).
template <bool IS_Q8, uint NT, uint S, uint KS>
Q68_INLINE void q68_matmul_skinny_f16_tile(device const half* x_half,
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
    const ulong words_per_row = groups_per_row * (IS_Q8 ? 16ul : 12ul);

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
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(c16 * (IS_Q8 ? 4u : 3u));
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
        acc[t] = float2(0.0f);
    }

    for (uint g = g_start + sgi; g < g_end; g += S) {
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
    q68_matmul_skinny_f16_tile<true, 1u, 4u, 1u>(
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
    q68_matmul_skinny_f16_tile<true, 2u, 4u, 1u>(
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
    q68_matmul_skinny_f16_tile<true, 2u, 8u, 1u>(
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
    q68_matmul_skinny_f16_tile<true, 2u, 4u, 4u>(
        x_half, row_sums, packed, scales, biases, partials, dims, group, sgi, lane, part
    );
}

kernel void q6_matmul_skinny_f16_r1_n1_s4(device const half* x_half [[buffer(0)]],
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
    q68_matmul_skinny_f16_tile<false, 1u, 4u, 1u>(
        x_half, row_sums, packed, scales, biases, out, dims, group, sgi, lane, part
    );
}

kernel void q6_matmul_skinny_f16_r1_n2_s4(device const half* x_half [[buffer(0)]],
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
    q68_matmul_skinny_f16_tile<false, 2u, 4u, 1u>(
        x_half, row_sums, packed, scales, biases, out, dims, group, sgi, lane, part
    );
}

kernel void q6_matmul_skinny_f16_r1_n2_s8(device const half* x_half [[buffer(0)]],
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
    q68_matmul_skinny_f16_tile<false, 2u, 8u, 1u>(
        x_half, row_sums, packed, scales, biases, out, dims, group, sgi, lane, part
    );
}

kernel void q6_matmul_skinny_f16_r1_n2_ks4(device const half* x_half [[buffer(0)]],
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
    q68_matmul_skinny_f16_tile<false, 2u, 4u, 4u>(
        x_half, row_sums, packed, scales, biases, partials, dims, group, sgi, lane, part
    );
}

Q68_INLINE void q68_skinny_reduce_impl(device const float* partials,
                                       device float* out,
                                       uint3 dims,
                                       uint tgpig,
                                       uint tid) {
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

kernel void q8_matmul_skinny_splitk_reduce(device const float* partials [[buffer(0)]],
                                           device float* out [[buffer(1)]],
                                           constant uint3& dims [[buffer(2)]], // (R, N, KS)
                                           uint tgpig [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    q68_skinny_reduce_impl(partials, out, dims, tgpig, tid);
}

kernel void q68_skinny_reduce_f32(device const float* partials [[buffer(0)]],
                                  device float* out [[buffer(1)]],
                                  constant uint3& dims [[buffer(2)]], // (R, N, KS)
                                  uint tgpig [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    q68_skinny_reduce_impl(partials, out, dims, tgpig, tid);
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
    q68_matmul_skinny_f16_tile<true, 1u, 4u, 1u>(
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
    q68_matmul_skinny_f16_tile<true, 1u, 4u, 1u>(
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

    // Coalesce Q8 weight loads along K: 4 consecutive lanes read all 32 contiguous Q8
    // bytes (`4 x uint2 = 32 B`) of the same output column `c` per sub-tile (`8` cols/warp).
    uint c = lane >> 2u;
    uint w_sub = lane & 3u;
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

        for (uint g = 0u; g < num_groups; ++g) {
            float sc = q68_bf16_to_f32(s_ptr[g]);
            float bi = q68_bf16_to_f32(b_ptr[g]);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                float4 a0 = *reinterpret_cast<device const float4*>(x_r0 + k_off);
                float4 a1 = *reinterpret_cast<device const float4*>(x_r1 + k_off);
                float4 a2 = *reinterpret_cast<device const float4*>(x_r2 + k_off);
                float4 a3 = *reinterpret_cast<device const float4*>(x_r3 + k_off);
                uint2 pair = *reinterpret_cast<device const uint2*>(w_ptr + sub * 8u);

                *act_dst0 = half4(a0);
                *act_dst1 = half4(a1);
                *act_dst2 = half4(a2);
                *act_dst3 = half4(a3);
                q8_mma_unpack8_transposed(pair, sc, bi, wdst);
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

// ---------------------------------------------------------------------------
// 2-Stage Coarse-to-Exact Draft `lm_head` (`Q2G64` -> `Q8G64`)
// ---------------------------------------------------------------------------
// Layout (`in_features % 64 == 0`, `G = in_features / 64`):
// - `q2_packed`: `[vocab_size, G * 4]` `uint` (`uint4` per group-64, 16 weights/word)
// - `q2_sb`:     `[vocab_size, G]` `uint` (`half2(scale, bias)` per group-64)

struct Q2TileWinnerParams {
    uint rows;
    uint vocab_size;
    uint in_features;
    uint candidates_per_tile; // 1 or 2 winners per 128-row tile
};

struct Q8IndexedEvalParams {
    uint rows;
    uint num_cands;
    uint in_features;
    uint vocab_size;
};

struct Q8IndexedArgmaxFinalParams {
    uint num_groups;
    uint step_idx;
    uint rows;
    uint pad1;
};

// 1-shot GPU converter repacking `Q8G64 [V, K]` -> `Q2G64 [V, K]`.
// 4 threads per group-64 (`1` `uint4` = `16` bytes each); 64 groups per 256-thread TG.
kernel void quantize_q8_g64_to_q2_g64(device const uint* q8_packed [[buffer(0)]],
                                      device const ushort* q8_scales [[buffer(1)]],
                                      device const ushort* q8_biases [[buffer(2)]],
                                      device uint* q2_packed [[buffer(3)]],
                                      device uint* q2_sb [[buffer(4)]],
                                      constant uint2& dims [[buffer(5)]], // (vocab_size, in_features)
                                      uint group_x [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint V = dims.x;
    const uint K = dims.y;
    const uint G = K >> 6u;
    const ulong total_groups = ulong(V) * ulong(G);
    const ulong global_lane = ulong(group_x) * 256ul + ulong(tid);
    const ulong grp_idx = global_lane >> 2u;
    const uint sub = uint(global_lane & 3ul);
    if (grp_idx >= total_groups) {
        return;
    }

    const uint4 qw = *reinterpret_cast<device const uint4*>(
        q8_packed + grp_idx * 16ul + ulong(sub) * 4ul
    );
    const uchar4 c0 = as_type<uchar4>(qw.x);
    const uchar4 c1 = as_type<uchar4>(qw.y);
    const uchar4 c2 = as_type<uchar4>(qw.z);
    const uchar4 c3 = as_type<uchar4>(qw.w);

    const uchar4 mn4 = min(min(c0, c1), min(c2, c3));
    const uchar4 mx4 = max(max(c0, c1), max(c2, c3));
    const uint lmin = uint(min(min(mn4.x, mn4.y), min(mn4.z, mn4.w)));
    const uint lmax = uint(max(max(mx4.x, mx4.y), max(mx4.z, mx4.w)));

    uint gmin = min(lmin, simd_shuffle_xor(lmin, ushort(1)));
    gmin = min(gmin, simd_shuffle_xor(gmin, ushort(2)));
    uint gmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
    gmax = max(gmax, simd_shuffle_xor(gmax, ushort(2)));

    const uint span = gmax - gmin;
    uint word = 0u;
    if (span > 0u) {
        const float inv_span = 3.0f / float(span);
        #define Q2_PACK_BYTE(B, BIT) \
            (min(3u, uint(rint(float(uint(B) - gmin) * inv_span))) << (BIT))
        word |= Q2_PACK_BYTE(c0.x, 0u)  | Q2_PACK_BYTE(c0.y, 2u)  | Q2_PACK_BYTE(c0.z, 4u)  | Q2_PACK_BYTE(c0.w, 6u);
        word |= Q2_PACK_BYTE(c1.x, 8u)  | Q2_PACK_BYTE(c1.y, 10u) | Q2_PACK_BYTE(c1.z, 12u) | Q2_PACK_BYTE(c1.w, 14u);
        word |= Q2_PACK_BYTE(c2.x, 16u) | Q2_PACK_BYTE(c2.y, 18u) | Q2_PACK_BYTE(c2.z, 20u) | Q2_PACK_BYTE(c2.w, 22u);
        word |= Q2_PACK_BYTE(c3.x, 24u) | Q2_PACK_BYTE(c3.y, 26u) | Q2_PACK_BYTE(c3.z, 28u) | Q2_PACK_BYTE(c3.w, 30u);
        #undef Q2_PACK_BYTE
    }
    q2_packed[grp_idx * 4ul + ulong(sub)] = word;

    if (sub == 0u) {
        const float s8 = q68_bf16_to_f32(q8_scales[grp_idx]);
        const float b8 = q68_bf16_to_f32(q8_biases[grp_idx]);
        const float s2 = (span > 0u) ? (float(span) * s8 / 3.0f) : 0.0f;
        const float b2 = float(gmin) * s8 + b8;
        q2_sb[grp_idx] = as_type<uint>(half2(half(s2), half(b2)));
    }
}

Q68_INLINE float4 q2_unpack4_raw(uint w) {
    const uint4 shifts = uint4(0u, 2u, 4u, 6u);
    return as_type<float4>(((uint4(w) >> shifts) & uint4(3u)) | uint4(0x4B000000u))
        - float4(8388608.0f);
}

Q68_INLINE float q2_dot16(uint w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot(q2_unpack4_raw(w), x0)
         + dot(q2_unpack4_raw(w >> 8u), x1)
         + dot(q2_unpack4_raw(w >> 16u), x2)
         + dot(q2_unpack4_raw(w >> 24u), x3);
}

// Stage 1 (M = 1): Scan 128-row `Q2G64` tiles with 4-row register blocking and
// 1024-element/iteration coalesced `uint2` loads (`100%` SIMD lane utilization for
// `K = 3072`, `4x` fewer `x` loads and `sum_x` ALU ops), emitting top-1 or top-2
// winning `vocab_row_id` per tile (`cand_ids [num_tiles * candidates_per_tile]`).
kernel void q2_matmul_tile_winners_g64_r1(device const float* x [[buffer(0)]],
                                          device const uint* q2_packed [[buffer(1)]],
                                          device const uint* q2_sb [[buffer(2)]],
                                          device uint* cand_ids [[buffer(3)]],
                                          constant Q2TileWinnerParams& p [[buffer(4)]],
                                          uint group_x [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_base = group_x * 128u;
    if (tile_base >= p.vocab_size || p.in_features == 0u) {
        return;
    }
    const uint G = p.in_features >> 6u;
    const ulong w64_stride = ulong(G) * 2ul; // uint2 per row (32 elems per uint2)
    const ulong sb_stride = ulong(G);
    device const uint2* w64 = reinterpret_cast<device const uint2*>(q2_packed);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    const uint base_row = tile_base + sg * 16u;
    const uint lg = lane >> 1u;

    float bval = -INFINITY;
    uint bid = 0xFFFFFFFFu;
    float sval = -INFINITY;
    uint sid = 0xFFFFFFFFu;

    for (uint q = 0u; q < 4u; ++q) {
        const uint row = base_row + q * 4u;
        if (row >= p.vocab_size) {
            break;
        }
        const bool has1 = (row + 1u) < p.vocab_size;
        const bool has2 = (row + 2u) < p.vocab_size;
        const bool has3 = (row + 3u) < p.vocab_size;
        device const uint2* w0 = w64 + ulong(row) * w64_stride;
        device const uint2* w1 = has1 ? (w0 + w64_stride) : w0;
        device const uint2* w2 = has2 ? (w0 + 2ul * w64_stride) : w0;
        device const uint2* w3 = has3 ? (w0 + 3ul * w64_stride) : w0;
        device const uint* sb0 = q2_sb + ulong(row) * sb_stride;
        device const uint* sb1 = has1 ? (sb0 + sb_stride) : sb0;
        device const uint* sb2 = has2 ? (sb0 + 2ul * sb_stride) : sb0;
        device const uint* sb3 = has3 ? (sb0 + 3ul * sb_stride) : sb0;

        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        for (uint col = 0u; col < p.in_features; col += 1024u) {
            const uint k_lane = col + lane * 32u;
            if (k_lane < p.in_features) {
                const uint xoff4 = k_lane >> 2u;
                const float4 x0 = x4[xoff4 + 0u];
                const float4 x1 = x4[xoff4 + 1u];
                const float4 x2 = x4[xoff4 + 2u];
                const float4 x3 = x4[xoff4 + 3u];
                const float4 x4v = x4[xoff4 + 4u];
                const float4 x5 = x4[xoff4 + 5u];
                const float4 x6 = x4[xoff4 + 6u];
                const float4 x7 = x4[xoff4 + 7u];
                const float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                               + ((x1.x + x1.y) + (x1.z + x1.w))
                               + ((x2.x + x2.y) + (x2.z + x2.w))
                               + ((x3.x + x3.y) + (x3.z + x3.w))
                               + ((x4v.x + x4v.y) + (x4v.z + x4v.w))
                               + ((x5.x + x5.y) + (x5.z + x5.w))
                               + ((x6.x + x6.y) + (x6.z + x6.w))
                               + ((x7.x + x7.y) + (x7.z + x7.w));
                const uint wi = (col >> 5u) + lane;
                const uint gi = (col >> 6u) + lg;

                const uint2 p0 = w0[wi];
                const half2 h0 = as_type<half2>(sb0[gi]);
                const float d0 = q2_dot16(p0.x, x0, x1, x2, x3) + q2_dot16(p0.y, x4v, x5, x6, x7);
                a0 = fma(float(h0.x), d0, fma(float(h0.y), sx, a0));

                if (has1) {
                    const uint2 p1 = w1[wi];
                    const half2 h1 = as_type<half2>(sb1[gi]);
                    const float d1 = q2_dot16(p1.x, x0, x1, x2, x3) + q2_dot16(p1.y, x4v, x5, x6, x7);
                    a1 = fma(float(h1.x), d1, fma(float(h1.y), sx, a1));
                }
                if (has2) {
                    const uint2 p2 = w2[wi];
                    const half2 h2 = as_type<half2>(sb2[gi]);
                    const float d2 = q2_dot16(p2.x, x0, x1, x2, x3) + q2_dot16(p2.y, x4v, x5, x6, x7);
                    a2 = fma(float(h2.x), d2, fma(float(h2.y), sx, a2));
                }
                if (has3) {
                    const uint2 p3 = w3[wi];
                    const half2 h3 = as_type<half2>(sb3[gi]);
                    const float d3 = q2_dot16(p3.x, x0, x1, x2, x3) + q2_dot16(p3.y, x4v, x5, x6, x7);
                    a3 = fma(float(h3.x), d3, fma(float(h3.y), sx, a3));
                }
            }
        }

        const float s0 = simd_sum(a0);
        const float s1 = has1 ? simd_sum(a1) : -INFINITY;
        const float s2 = has2 ? simd_sum(a2) : -INFINITY;
        const float s3 = has3 ? simd_sum(a3) : -INFINITY;
        if (lane == 0u) {
            #define Q2_UPDATE_TOP2(SC, ID)                                          \
                if ((SC) > bval || ((SC) == bval && (ID) < bid)) {                  \
                    sval = bval;                                                    \
                    sid = bid;                                                      \
                    bval = (SC);                                                    \
                    bid = (ID);                                                     \
                } else if ((SC) > sval || ((SC) == sval && (ID) < sid)) {           \
                    sval = (SC);                                                    \
                    sid = (ID);                                                     \
                }
            Q2_UPDATE_TOP2(s0, row + 0u)
            if (has1) { Q2_UPDATE_TOP2(s1, row + 1u) }
            if (has2) { Q2_UPDATE_TOP2(s2, row + 2u) }
            if (has3) { Q2_UPDATE_TOP2(s3, row + 3u) }
            #undef Q2_UPDATE_TOP2
        }
    }

    threadgroup float tg_val[16];
    threadgroup uint tg_id[16];
    if (lane == 0u) {
        tg_val[sg] = bval;
        tg_id[sg] = bid;
        tg_val[8u + sg] = sval;
        tg_id[8u + sg] = sid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v1 = (lane < 16u) ? tg_val[lane] : -INFINITY;
        uint i1 = (lane < 16u) ? tg_id[lane] : 0xFFFFFFFFu;
        float v_orig = v1;
        uint i_orig = i1;
        #pragma unroll
        for (ushort mask = 8; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(v1, mask);
            uint oi = simd_shuffle_xor(i1, mask);
            if (ov > v1 || (ov == v1 && oi < i1)) {
                v1 = ov;
                i1 = oi;
            }
        }
        const ulong out_base = ulong(group_x) * ulong(p.candidates_per_tile);
        if (lane == 0u) {
            cand_ids[out_base] = i1;
        }
        if (p.candidates_per_tile > 1u) {
            float v2 = (i_orig != i1) ? v_orig : -INFINITY;
            uint i2 = (i_orig != i1) ? i_orig : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort mask = 8; mask >= 1; mask >>= 1) {
                float ov = simd_shuffle_xor(v2, mask);
                uint oi = simd_shuffle_xor(i2, mask);
                if (ov > v2 || (ov == v2 && oi < i2)) {
                    v2 = ov;
                    i2 = oi;
                }
            }
            if (lane == 0u) {
                cand_ids[out_base + 1ul] = (i2 != 0xFFFFFFFFu) ? i2 : i1;
            }
        }
    }
}

// Stage 1 (M = 2): Register-clean 2-row-amortized `Q2G64` tile winner scan (zero `alloca`s).
// Loads each `Q2G64` weight pair (`w0`, `w1`) ONCE from DRAM and scores both rows (`r = 0, 1`)
// using `q2_dot16`, emitting `cand_ids [2, num_tiles * candidates_per_tile]`.
kernel void q2_matmul_tile_winners_g64_r2(device const float* x [[buffer(0)]],
                                          device const uint* q2_packed [[buffer(1)]],
                                          device const uint* q2_sb [[buffer(2)]],
                                          device uint* cand_ids [[buffer(3)]],
                                          constant Q2TileWinnerParams& p [[buffer(4)]],
                                          uint group_x [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_base = group_x * 128u;
    if (tile_base >= p.vocab_size || p.in_features == 0u) {
        return;
    }
    const uint G = p.in_features >> 6u;
    const ulong w64_stride = ulong(G) * 2ul;
    const ulong sb_stride = ulong(G);
    const uint num_tiles = (p.vocab_size + 127u) >> 7u;
    device const uint2* w64 = reinterpret_cast<device const uint2*>(q2_packed);
    device const float4* x4_0 = reinterpret_cast<device const float4*>(x);
    device const float4* x4_1 = reinterpret_cast<device const float4*>(x + ulong(p.in_features));
    const uint base_row = tile_base + sg * 16u;
    const uint lg = lane >> 1u;

    float bval0 = -INFINITY, sval0 = -INFINITY;
    uint bid0 = 0xFFFFFFFFu, sid0 = 0xFFFFFFFFu;
    float bval1 = -INFINITY, sval1 = -INFINITY;
    uint bid1 = 0xFFFFFFFFu, sid1 = 0xFFFFFFFFu;

    for (uint q = 0u; q < 8u; ++q) {
        const uint row = base_row + q * 2u;
        if (row >= p.vocab_size) {
            break;
        }
        const bool has1 = (row + 1u) < p.vocab_size;
        device const uint2* w0 = w64 + ulong(row) * w64_stride;
        device const uint2* w1 = has1 ? (w0 + w64_stride) : w0;
        device const uint* sb0 = q2_sb + ulong(row) * sb_stride;
        device const uint* sb1 = has1 ? (sb0 + sb_stride) : sb0;

        float a00 = 0.0f, a01 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f;
        for (uint col = 0u; col < p.in_features; col += 1024u) {
            const uint k_lane = col + lane * 32u;
            if (k_lane < p.in_features) {
                const uint wi = (col >> 5u) + lane;
                const uint gi = (col >> 6u) + lg;
                const uint2 p0 = w0[wi];
                const half2 h0 = as_type<half2>(sb0[gi]);
                const uint2 p1 = has1 ? w1[wi] : uint2(0u);
                const half2 h1 = has1 ? as_type<half2>(sb1[gi]) : half2(0.0h);

                const uint xoff4 = k_lane >> 2u;
                {
                    const float4 x0 = x4_0[xoff4 + 0u];
                    const float4 x1 = x4_0[xoff4 + 1u];
                    const float4 x2 = x4_0[xoff4 + 2u];
                    const float4 x3 = x4_0[xoff4 + 3u];
                    const float4 x4v = x4_0[xoff4 + 4u];
                    const float4 x5 = x4_0[xoff4 + 5u];
                    const float4 x6 = x4_0[xoff4 + 6u];
                    const float4 x7 = x4_0[xoff4 + 7u];
                    const float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                                   + ((x1.x + x1.y) + (x1.z + x1.w))
                                   + ((x2.x + x2.y) + (x2.z + x2.w))
                                   + ((x3.x + x3.y) + (x3.z + x3.w))
                                   + ((x4v.x + x4v.y) + (x4v.z + x4v.w))
                                   + ((x5.x + x5.y) + (x5.z + x5.w))
                                   + ((x6.x + x6.y) + (x6.z + x6.w))
                                   + ((x7.x + x7.y) + (x7.z + x7.w));
                    const float d0 = q2_dot16(p0.x, x0, x1, x2, x3) + q2_dot16(p0.y, x4v, x5, x6, x7);
                    a00 = fma(float(h0.x), d0, fma(float(h0.y), sx, a00));
                    if (has1) {
                        const float d1 = q2_dot16(p1.x, x0, x1, x2, x3) + q2_dot16(p1.y, x4v, x5, x6, x7);
                        a01 = fma(float(h1.x), d1, fma(float(h1.y), sx, a01));
                    }
                }
                {
                    const float4 x0 = x4_1[xoff4 + 0u];
                    const float4 x1 = x4_1[xoff4 + 1u];
                    const float4 x2 = x4_1[xoff4 + 2u];
                    const float4 x3 = x4_1[xoff4 + 3u];
                    const float4 x4v = x4_1[xoff4 + 4u];
                    const float4 x5 = x4_1[xoff4 + 5u];
                    const float4 x6 = x4_1[xoff4 + 6u];
                    const float4 x7 = x4_1[xoff4 + 7u];
                    const float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                                   + ((x1.x + x1.y) + (x1.z + x1.w))
                                   + ((x2.x + x2.y) + (x2.z + x2.w))
                                   + ((x3.x + x3.y) + (x3.z + x3.w))
                                   + ((x4v.x + x4v.y) + (x4v.z + x4v.w))
                                   + ((x5.x + x5.y) + (x5.z + x5.w))
                                   + ((x6.x + x6.y) + (x6.z + x6.w))
                                   + ((x7.x + x7.y) + (x7.z + x7.w));
                    const float d0 = q2_dot16(p0.x, x0, x1, x2, x3) + q2_dot16(p0.y, x4v, x5, x6, x7);
                    a10 = fma(float(h0.x), d0, fma(float(h0.y), sx, a10));
                    if (has1) {
                        const float d1 = q2_dot16(p1.x, x0, x1, x2, x3) + q2_dot16(p1.y, x4v, x5, x6, x7);
                        a11 = fma(float(h1.x), d1, fma(float(h1.y), sx, a11));
                    }
                }
            }
        }

        const float s00 = simd_sum(a00);
        const float s01 = has1 ? simd_sum(a01) : -INFINITY;
        const float s10 = simd_sum(a10);
        const float s11 = has1 ? simd_sum(a11) : -INFINITY;
        if (lane == 0u) {
            #define Q2_R2_UPD(BV, BI, SV, SI, SC, ID)                               \
                if ((SC) > (BV) || ((SC) == (BV) && (ID) < (BI))) {                 \
                    (SV) = (BV); (SI) = (BI); (BV) = (SC); (BI) = (ID);             \
                } else if ((SC) > (SV) || ((SC) == (SV) && (ID) < (SI))) {          \
                    (SV) = (SC); (SI) = (ID);                                       \
                }
            Q2_R2_UPD(bval0, bid0, sval0, sid0, s00, row)
            Q2_R2_UPD(bval1, bid1, sval1, sid1, s10, row)
            if (has1) {
                Q2_R2_UPD(bval0, bid0, sval0, sid0, s01, row + 1u)
                Q2_R2_UPD(bval1, bid1, sval1, sid1, s11, row + 1u)
            }
            #undef Q2_R2_UPD
        }
    }

    threadgroup float tg_val[2][16];
    threadgroup uint tg_id[2][16];
    if (lane == 0u) {
        tg_val[0][sg] = bval0;
        tg_id[0][sg] = bid0;
        tg_val[0][8u + sg] = sval0;
        tg_id[0][8u + sg] = sid0;
        tg_val[1][sg] = bval1;
        tg_id[1][sg] = bid1;
        tg_val[1][8u + sg] = sval1;
        tg_id[1][8u + sg] = sid1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const uint r = sg;
        float v1 = (lane < 16u) ? tg_val[r][lane] : -INFINITY;
        uint i1 = (lane < 16u) ? tg_id[r][lane] : 0xFFFFFFFFu;
        const float v_orig = v1;
        const uint i_orig = i1;
        #pragma unroll
        for (ushort mask = 8; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(v1, mask);
            uint oi = simd_shuffle_xor(i1, mask);
            if (ov > v1 || (ov == v1 && oi < i1)) {
                v1 = ov;
                i1 = oi;
            }
        }
        const ulong row_stride = ulong(num_tiles) * ulong(p.candidates_per_tile);
        const ulong out_base = ulong(r) * row_stride + ulong(group_x) * ulong(p.candidates_per_tile);
        if (lane == 0u) {
            cand_ids[out_base] = i1;
        }
        if (p.candidates_per_tile > 1u) {
            float v2 = (i_orig != i1) ? v_orig : -INFINITY;
            uint i2 = (i_orig != i1) ? i_orig : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort mask = 8; mask >= 1; mask >>= 1) {
                float ov = simd_shuffle_xor(v2, mask);
                uint oi = simd_shuffle_xor(i2, mask);
                if (ov > v2 || (ov == v2 && oi < i2)) {
                    v2 = ov;
                    i2 = oi;
                }
            }
            if (lane == 0u) {
                cand_ids[out_base + 1ul] = (i2 != 0xFFFFFFFFu) ? i2 : i1;
            }
        }
    }
}

// Stage 1 (M = 1..=8): Register-clean `Q2G64` tile winner scan (zero dynamic-index `alloca`s).
// Loads each `Q2G64` row weight ONCE via coalesced `uint2` and evaluates all `R <= 8` input rows
// with `q2_dot16`, emitting `cand_ids [rows, num_tiles * candidates_per_tile]`.
kernel void q2_matmul_tile_winners_g64_r8(device const float* x [[buffer(0)]],
                                          device const uint* q2_packed [[buffer(1)]],
                                          device const uint* q2_sb [[buffer(2)]],
                                          device uint* cand_ids [[buffer(3)]],
                                          constant Q2TileWinnerParams& p [[buffer(4)]],
                                          uint group_x [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_base = group_x * 128u;
    if (tile_base >= p.vocab_size || p.rows == 0u || p.rows > 8u || p.in_features == 0u) {
        return;
    }
    const uint R = p.rows;
    const uint G = p.in_features >> 6u;
    const ulong w64_stride = ulong(G) * 2ul;
    const ulong sb_stride = ulong(G);
    const uint num_tiles = (p.vocab_size + 127u) >> 7u;
    device const uint2* w64 = reinterpret_cast<device const uint2*>(q2_packed);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    const ulong x_row_stride4 = ulong(p.in_features >> 2u);
    const uint base_row = tile_base + sg * 16u;
    const uint lg = lane >> 1u;

    float bv0 = -INFINITY, sv0 = -INFINITY; uint bi0 = 0xFFFFFFFFu, si0 = 0xFFFFFFFFu;
    float bv1 = -INFINITY, sv1 = -INFINITY; uint bi1 = 0xFFFFFFFFu, si1 = 0xFFFFFFFFu;
    float bv2 = -INFINITY, sv2 = -INFINITY; uint bi2 = 0xFFFFFFFFu, si2 = 0xFFFFFFFFu;
    float bv3 = -INFINITY, sv3 = -INFINITY; uint bi3 = 0xFFFFFFFFu, si3 = 0xFFFFFFFFu;
    float bv4 = -INFINITY, sv4 = -INFINITY; uint bi4 = 0xFFFFFFFFu, si4 = 0xFFFFFFFFu;
    float bv5 = -INFINITY, sv5 = -INFINITY; uint bi5 = 0xFFFFFFFFu, si5 = 0xFFFFFFFFu;
    float bv6 = -INFINITY, sv6 = -INFINITY; uint bi6 = 0xFFFFFFFFu, si6 = 0xFFFFFFFFu;
    float bv7 = -INFINITY, sv7 = -INFINITY; uint bi7 = 0xFFFFFFFFu, si7 = 0xFFFFFFFFu;

    for (uint q = 0u; q < 16u; ++q) {
        const uint row = base_row + q;
        if (row >= p.vocab_size) {
            break;
        }
        device const uint2* w0 = w64 + ulong(row) * w64_stride;
        device const uint* sb0 = q2_sb + ulong(row) * sb_stride;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint col = 0u; col < p.in_features; col += 1024u) {
            const uint k_lane = col + lane * 32u;
            if (k_lane < p.in_features) {
                const uint wi = (col >> 5u) + lane;
                const uint gi = (col >> 6u) + lg;
                const uint2 p0 = w0[wi];
                const half2 h0 = as_type<half2>(sb0[gi]);
                const float s2 = float(h0.x);
                const float b2 = float(h0.y);
                const ulong xoff4 = ulong(k_lane >> 2u);

                #define Q2_R8_ACC(IDX, ACC)                                         \
                    if ((IDX) < R) {                                                \
                        device const float4* xr = x4 + ulong(IDX) * x_row_stride4 + xoff4; \
                        const float4 x0 = xr[0u];                                   \
                        const float4 x1 = xr[1u];                                   \
                        const float4 x2 = xr[2u];                                   \
                        const float4 x3 = xr[3u];                                   \
                        const float4 x4v = xr[4u];                                  \
                        const float4 x5 = xr[5u];                                   \
                        const float4 x6 = xr[6u];                                   \
                        const float4 x7 = xr[7u];                                   \
                        const float sx = ((x0.x + x0.y) + (x0.z + x0.w))            \
                                       + ((x1.x + x1.y) + (x1.z + x1.w))            \
                                       + ((x2.x + x2.y) + (x2.z + x2.w))            \
                                       + ((x3.x + x3.y) + (x3.z + x3.w))            \
                                       + ((x4v.x + x4v.y) + (x4v.z + x4v.w))        \
                                       + ((x5.x + x5.y) + (x5.z + x5.w))            \
                                       + ((x6.x + x6.y) + (x6.z + x6.w))            \
                                       + ((x7.x + x7.y) + (x7.z + x7.w));           \
                        const float d = q2_dot16(p0.x, x0, x1, x2, x3)              \
                                      + q2_dot16(p0.y, x4v, x5, x6, x7);            \
                        (ACC) = fma(s2, d, fma(b2, sx, (ACC)));                     \
                    }
                Q2_R8_ACC(0u, a0)
                Q2_R8_ACC(1u, a1)
                Q2_R8_ACC(2u, a2)
                Q2_R8_ACC(3u, a3)
                Q2_R8_ACC(4u, a4)
                Q2_R8_ACC(5u, a5)
                Q2_R8_ACC(6u, a6)
                Q2_R8_ACC(7u, a7)
                #undef Q2_R8_ACC
            }
        }

        #define Q2_R8_UPD(IDX, ACC, BV, BI, SV, SI)                                 \
            if ((IDX) < R) {                                                        \
                const float sc = simd_sum(ACC);                                     \
                if (lane == 0u) {                                                   \
                    if (sc > (BV) || (sc == (BV) && row < (BI))) {                  \
                        (SV) = (BV); (SI) = (BI); (BV) = sc; (BI) = row;            \
                    } else if (sc > (SV) || (sc == (SV) && row < (SI))) {           \
                        (SV) = sc; (SI) = row;                                      \
                    }                                                               \
                }                                                                   \
            }
        Q2_R8_UPD(0u, a0, bv0, bi0, sv0, si0)
        Q2_R8_UPD(1u, a1, bv1, bi1, sv1, si1)
        Q2_R8_UPD(2u, a2, bv2, bi2, sv2, si2)
        Q2_R8_UPD(3u, a3, bv3, bi3, sv3, si3)
        Q2_R8_UPD(4u, a4, bv4, bi4, sv4, si4)
        Q2_R8_UPD(5u, a5, bv5, bi5, sv5, si5)
        Q2_R8_UPD(6u, a6, bv6, bi6, sv6, si6)
        Q2_R8_UPD(7u, a7, bv7, bi7, sv7, si7)
        #undef Q2_R8_UPD
    }

    threadgroup float tg_val[8][16];
    threadgroup uint tg_id[8][16];
    if (lane == 0u) {
        if (0u < R) { tg_val[0][sg] = bv0; tg_id[0][sg] = bi0; tg_val[0][8u + sg] = sv0; tg_id[0][8u + sg] = si0; }
        if (1u < R) { tg_val[1][sg] = bv1; tg_id[1][sg] = bi1; tg_val[1][8u + sg] = sv1; tg_id[1][8u + sg] = si1; }
        if (2u < R) { tg_val[2][sg] = bv2; tg_id[2][sg] = bi2; tg_val[2][8u + sg] = sv2; tg_id[2][8u + sg] = si2; }
        if (3u < R) { tg_val[3][sg] = bv3; tg_id[3][sg] = bi3; tg_val[3][8u + sg] = sv3; tg_id[3][8u + sg] = si3; }
        if (4u < R) { tg_val[4][sg] = bv4; tg_id[4][sg] = bi4; tg_val[4][8u + sg] = sv4; tg_id[4][8u + sg] = si4; }
        if (5u < R) { tg_val[5][sg] = bv5; tg_id[5][sg] = bi5; tg_val[5][8u + sg] = sv5; tg_id[5][8u + sg] = si5; }
        if (6u < R) { tg_val[6][sg] = bv6; tg_id[6][sg] = bi6; tg_val[6][8u + sg] = sv6; tg_id[6][8u + sg] = si6; }
        if (7u < R) { tg_val[7][sg] = bv7; tg_id[7][sg] = bi7; tg_val[7][8u + sg] = sv7; tg_id[7][8u + sg] = si7; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < R) {
        const uint r = sg;
        float v1 = (lane < 16u) ? tg_val[r][lane] : -INFINITY;
        uint i1 = (lane < 16u) ? tg_id[r][lane] : 0xFFFFFFFFu;
        const float v_orig = v1;
        const uint i_orig = i1;
        #pragma unroll
        for (ushort mask = 8; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(v1, mask);
            uint oi = simd_shuffle_xor(i1, mask);
            if (ov > v1 || (ov == v1 && oi < i1)) {
                v1 = ov;
                i1 = oi;
            }
        }
        const ulong row_stride = ulong(num_tiles) * ulong(p.candidates_per_tile);
        const ulong out_base = ulong(r) * row_stride + ulong(group_x) * ulong(p.candidates_per_tile);
        if (lane == 0u) {
            cand_ids[out_base] = i1;
        }
        if (p.candidates_per_tile > 1u) {
            float v2 = (i_orig != i1) ? v_orig : -INFINITY;
            uint i2 = (i_orig != i1) ? i_orig : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort mask = 8; mask >= 1; mask >>= 1) {
                float ov = simd_shuffle_xor(v2, mask);
                uint oi = simd_shuffle_xor(i2, mask);
                if (ov > v2 || (ov == v2 && oi < i2)) {
                    v2 = ov;
                    i2 = oi;
                }
            }
            if (lane == 0u) {
                cand_ids[out_base + 1ul] = (i2 != 0xFFFFFFFFu) ? i2 : i1;
            }
        }
    }
}

Q68_INLINE float q8_eval_single_row_sg(device const float* x_row,
                                       device const uint* q8_packed,
                                       device const ushort* q8_scales,
                                       device const ushort* q8_biases,
                                       uint tok,
                                       uint in_features,
                                       uint lane) {
    const uint G = in_features >> 6u;
    const ulong words_per_row = ulong(G) * 16ul;
    device const uint* w_row = q8_packed + ulong(tok) * words_per_row;
    device const ushort* s_row = q8_scales + ulong(tok) * ulong(G);
    device const ushort* b_row = q8_biases + ulong(tok) * ulong(G);

    float acc = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        const float sc = q68_bf16_to_f32(s_row[g]);
        const float bi = q68_bf16_to_f32(b_row[g]);
        const ulong w_off = ulong(g) * 16ul;
        const uint k_base = g * 64u;
        const uint4 qw0 = *reinterpret_cast<device const uint4*>(w_row + w_off + 0ul);
        const uint4 qw1 = *reinterpret_cast<device const uint4*>(w_row + w_off + 4ul);
        const uint4 qw2 = *reinterpret_cast<device const uint4*>(w_row + w_off + 8ul);
        const uint4 qw3 = *reinterpret_cast<device const uint4*>(w_row + w_off + 12ul);
        acc = q68_fold_16_factored(x_row, k_base + 0u,  q8_unpack_16_raw(qw0), sc, bi, acc);
        acc = q68_fold_16_factored(x_row, k_base + 16u, q8_unpack_16_raw(qw1), sc, bi, acc);
        acc = q68_fold_16_factored(x_row, k_base + 32u, q8_unpack_16_raw(qw2), sc, bi, acc);
        acc = q68_fold_16_factored(x_row, k_base + 48u, q8_unpack_16_raw(qw3), sc, bi, acc);
    }
    return simd_sum(acc);
}

// Stage 2 (M = 1): Rescore candidate IDs against exact `Q8G64` `lm_head` and emit per-TG
// argmax partials (`partial_scores`, `partial_ids`).
kernel void q8_matmul_indexed_argmax_g64_r1(device const float* x [[buffer(0)]],
                                            device const uint* q8_packed [[buffer(1)]],
                                            device const ushort* q8_scales [[buffer(2)]],
                                            device const ushort* q8_biases [[buffer(3)]],
                                            device const uint* cand_ids [[buffer(4)]],
                                            device float* partial_scores [[buffer(5)]],
                                            device uint* partial_ids [[buffer(6)]],
                                            constant Q8IndexedEvalParams& p [[buffer(7)]],
                                            uint group_x [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint c_idx = group_x * 8u + sg;
    float score = -INFINITY;
    uint tok = 0xFFFFFFFFu;
    if (c_idx < p.num_cands) {
        uint cid = cand_ids[c_idx];
        if (cid < p.vocab_size) {
            tok = cid;
            score = q8_eval_single_row_sg(x, q8_packed, q8_scales, q8_biases, tok, p.in_features, lane);
        }
    }

    threadgroup float tg_scores[8];
    threadgroup uint tg_ids[8];
    if (lane == 0u) {
        tg_scores[sg] = score;
        tg_ids[sg] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float bv = (lane < 8u) ? tg_scores[lane] : -INFINITY;
        uint bi = (lane < 8u) ? tg_ids[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort mask = 4; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(bv, mask);
            uint oi = simd_shuffle_xor(bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            partial_scores[group_x] = bv;
            partial_ids[group_x] = bi;
        }
    }
}

// Final single-TG argmax reduction over `q8_matmul_indexed_argmax_g64_r1` partials,
// writing the winning token ID directly into `out_tok_buf[step_idx]`.
kernel void q8_indexed_argmax_final_f32(device const float* partial_scores [[buffer(0)]],
                                        device const uint* partial_ids [[buffer(1)]],
                                        device uint* out_tok_buf [[buffer(2)]],
                                        constant Q8IndexedArgmaxFinalParams& p [[buffer(3)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.num_groups; i += 256u) {
        float v = partial_scores[i];
        uint id = partial_ids[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    #pragma unroll
    for (ushort mask = 16; mask >= 1; mask >>= 1) {
        float ov = simd_shuffle_xor(bv, mask);
        uint oi = simd_shuffle_xor(bi, mask);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float tg_scores[8];
    threadgroup uint tg_ids[8];
    if (lane == 0u) {
        tg_scores[sg] = bv;
        tg_ids[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? tg_scores[lane] : -INFINITY;
        uint id = (lane < 8u) ? tg_ids[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort mask = 4; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(v, mask);
            uint oi = simd_shuffle_xor(id, mask);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0u) {
            out_tok_buf[p.step_idx] = (id != 0xFFFFFFFFu) ? id : 0u;
        }
    }
}

// Stage 2 (M >= 1): Rescore candidate IDs `[rows, num_cands]` against exact `Q8G64` `lm_head`
// and emit exact FP32 candidate scores `[rows, num_cands]`.
kernel void q8_matmul_indexed_scores_g64_r8(device const float* x [[buffer(0)]],
                                            device const uint* q8_packed [[buffer(1)]],
                                            device const ushort* q8_scales [[buffer(2)]],
                                            device const ushort* q8_biases [[buffer(3)]],
                                            device const uint* cand_ids [[buffer(4)]],
                                            device float* cand_scores_out [[buffer(5)]],
                                            constant Q8IndexedEvalParams& p [[buffer(6)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    const uint c_idx = group.x * 8u + sg;
    if (r >= p.rows || c_idx >= p.num_cands) {
        return;
    }
    const ulong idx = ulong(r) * ulong(p.num_cands) + ulong(c_idx);
    const uint cid = cand_ids[idx];
    if (cid >= p.vocab_size) {
        if (lane == 0u) {
            cand_scores_out[idx] = -INFINITY;
        }
        return;
    }
    device const float* x_row = x + ulong(r) * ulong(p.in_features);
    const float score = q8_eval_single_row_sg(
        x_row, q8_packed, q8_scales, q8_biases, cid, p.in_features, lane
    );
    if (lane == 0u) {
        cand_scores_out[idx] = score;
    }
}

// Stage 2 (M = 1..=8): Rescore candidate IDs `[rows, num_cands]` against exact `Q8G64` `lm_head`
// and emit per-TG per-row argmax partials (`partial_scores`, `partial_ids` `[rows, num_groups]`).
kernel void q8_matmul_indexed_argmax_g64_r8(device const float* x [[buffer(0)]],
                                            device const uint* q8_packed [[buffer(1)]],
                                            device const ushort* q8_scales [[buffer(2)]],
                                            device const ushort* q8_biases [[buffer(3)]],
                                            device const uint* cand_ids [[buffer(4)]],
                                            device float* partial_scores [[buffer(5)]],
                                            device uint* partial_ids [[buffer(6)]],
                                            constant Q8IndexedEvalParams& p [[buffer(7)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    const uint num_groups = (p.num_cands + 7u) >> 3u;
    if (r >= p.rows || group.x >= num_groups) {
        return;
    }
    const uint c_idx = group.x * 8u + sg;
    float score = -INFINITY;
    uint tok = 0xFFFFFFFFu;
    if (c_idx < p.num_cands) {
        const uint cid = cand_ids[ulong(r) * ulong(p.num_cands) + ulong(c_idx)];
        if (cid < p.vocab_size) {
            tok = cid;
            device const float* x_row = x + ulong(r) * ulong(p.in_features);
            score = q8_eval_single_row_sg(
                x_row, q8_packed, q8_scales, q8_biases, tok, p.in_features, lane
            );
        }
    }

    threadgroup float tg_scores[8];
    threadgroup uint tg_ids[8];
    if (lane == 0u) {
        tg_scores[sg] = score;
        tg_ids[sg] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float bv = (lane < 8u) ? tg_scores[lane] : -INFINITY;
        uint bi = (lane < 8u) ? tg_ids[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort mask = 4; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(bv, mask);
            uint oi = simd_shuffle_xor(bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            const ulong out_idx = ulong(r) * ulong(num_groups) + ulong(group.x);
            partial_scores[out_idx] = bv;
            partial_ids[out_idx] = bi;
        }
    }
}

// Final per-row single-TG argmax reduction over `q8_matmul_indexed_argmax_g64_r8` partials,
// writing winning token IDs directly into `out_tok_buf[step_idx * rows + r]`.
kernel void q8_indexed_argmax_final_r8(device const float* partial_scores [[buffer(0)]],
                                       device const uint* partial_ids [[buffer(1)]],
                                       device uint* out_tok_buf [[buffer(2)]],
                                       constant Q8IndexedArgmaxFinalParams& p [[buffer(3)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    if (r >= p.rows) {
        return;
    }
    const ulong base = ulong(r) * ulong(p.num_groups);
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.num_groups; i += 256u) {
        const float v = partial_scores[base + ulong(i)];
        const uint id = partial_ids[base + ulong(i)];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    #pragma unroll
    for (ushort mask = 16; mask >= 1; mask >>= 1) {
        float ov = simd_shuffle_xor(bv, mask);
        uint oi = simd_shuffle_xor(bi, mask);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float tg_scores[8];
    threadgroup uint tg_ids[8];
    if (lane == 0u) {
        tg_scores[sg] = bv;
        tg_ids[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? tg_scores[lane] : -INFINITY;
        uint id = (lane < 8u) ? tg_ids[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort mask = 4; mask >= 1; mask >>= 1) {
            float ov = simd_shuffle_xor(v, mask);
            uint oi = simd_shuffle_xor(id, mask);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0u) {
            out_tok_buf[ulong(p.step_idx) * ulong(p.rows) + ulong(r)] =
                (id != 0xFFFFFFFFu) ? id : 0u;
        }
    }
}
