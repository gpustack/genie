// Universal Metal 3 OCP MXFP4 (`E2M1` nibbles + per-32 `UE8M0` scales)
// dense linear and grouped 512-expert MoE kernels (`genie.metallib`, Apple7-Apple11).
//
// Encoding contract:
// - Group size: `32` weights (`16` bytes packed E2M1 nibbles, low nibble first;
//   byte-identical in little-endian to MLX `u32` `[out, in / 8]`).
// - Per-32 scale: `uchar` `UE8M0` exponent (`0 -> 2^-127`, `127 -> 1.0`,
//   `254 -> 2^127`, `255 -> NaN`). Zero bias.
// - No `_m1.._m15` row-count suffixes; `_r<rows>` for small-M, `_m<tile>=16..`
//   for matrix tiles.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#define MXFP4_INLINE inline __attribute__((always_inline))

constant uint MXFP4_GROUP_SIZE = 32u;
constant uint MXFP4_MAX_GEMV_TOKENS = 16u;

constant float MXFP4_E2M1_F32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

MXFP4_INLINE ushort mxfp4_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

// Multiply `val` by `UE8M0(e)` in FP32, preserving exact `e == 0` (`2^-127`),
// `1 <= e <= 254` (`2^(e - 127)`), and `e == 255` (`NaN`) without FTZ loss.
MXFP4_INLINE float mxfp4_scale_f32(float val, uchar e) {
    #pragma clang fp reassociate(off) contract(off)
    if (e == 255u) {
        return as_type<float>(0x7FC00000u);
    }
    if (e == 0u) {
        float t = val * as_type<float>(0x00800000u);
        return t * 0.5f;
    }
    return val * as_type<float>(uint(e) << 23u);
}

// Initialize register-resident E2M1 LUT in lanes `0..15` once per simdgroup.
MXFP4_INLINE float mxfp4_init_lut_reg(uint simd_lane) {
    return (simd_lane < 16u) ? MXFP4_E2M1_F32[simd_lane] : 0.0f;
}

// Decode 8 packed E2M1 nibbles via direct `constant float MXFP4_E2M1_F32[16]`
// LUT lookup. Empirically [MEASURED] on Apple8 (M2 Ultra) to be 2.25x faster
// than `simd_shuffle(lut_reg, nib)` (4.0 ms vs 8.99 ms across 28 MoE layers)
// because 8 cross-lane shuffles per 32-bit word saturate the shuffle pipeline.
MXFP4_INLINE void mxfp4_unpack8_f32_shuf(uint word,
                                         float lut_reg,
                                         thread float4& w0,
                                         thread float4& w1) {
    (void)lut_reg;
    w0 = float4(
        MXFP4_E2M1_F32[(word >>  0u) & 0xFu],
        MXFP4_E2M1_F32[(word >>  4u) & 0xFu],
        MXFP4_E2M1_F32[(word >>  8u) & 0xFu],
        MXFP4_E2M1_F32[(word >> 12u) & 0xFu]);
    w1 = float4(
        MXFP4_E2M1_F32[(word >> 16u) & 0xFu],
        MXFP4_E2M1_F32[(word >> 20u) & 0xFu],
        MXFP4_E2M1_F32[(word >> 24u) & 0xFu],
        MXFP4_E2M1_F32[(word >> 28u) & 0xFu]);
}

MXFP4_INLINE float mxfp4_dot8_word_shuf(uint word, float4 x0, float4 x1, float lut_reg) {
    float4 w0, w1;
    mxfp4_unpack8_f32_shuf(word, lut_reg, w0, w1);
    return dot(w0, x0) + dot(w1, x1);
}

MXFP4_INLINE uint mxfp4_load_u32_aligned4(device const uchar* p) {
    return *reinterpret_cast<device const uint*>(p);
}

MXFP4_INLINE uint mxfp4_load_u32_unaligned(device const uchar* p) {
    return as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4*>(p)));
}

// Clamped squared ReLU: `(clamp_scale * tanh(max(x, 0) / clamp_scale))^2`.
MXFP4_INLINE float mxfp4_clamped_sq_relu(float x, float clamp_scale) {
    if (isnan(x)) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    float r = x / clamp_scale;
    float t;
    if (r < 0.0625f) {
        float r2 = r * r;
        t = fma(r * r2, fma(r2, 2.0f / 15.0f, -1.0f / 3.0f), r);
    } else if (r >= 15.0f) {
        t = 1.0f;
    } else {
        t = precise::tanh(r);
    }
    float v = clamp_scale * t;
    return v * v;
}

MXFP4_INLINE float mxfp4_eval_single_act(float x, uint act_kind, float clamp_scale) {
    if (act_kind == 6u) {
        return mxfp4_clamped_sq_relu(x, clamp_scale);
    }
    if (act_kind == 4u) {
        float r = max(x, 0.0f);
        return r * r;
    }
    return x;
}

// ---------------------------------------------------------------------------
// 1. Dense MXFP4 Linear Kernels (`_r1`, `_skinny`, `_mma`)
// ---------------------------------------------------------------------------

struct Mxfp4LinearParams {
    uint rows;
    uint out_features;
    uint in_features;
    uint flags; // bit 0: bf16 output
};

template <bool BF16_OUT>
MXFP4_INLINE void mxfp4_matmul_r1_impl(device const float* x,
                                       device const uchar* packed,
                                       device const uchar* scales,
                                       device uchar* out,
                                       constant Mxfp4LinearParams& p,
                                       uint tg_x,
                                       uint tid,
                                       uint simd_lane) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    uint sg = tid >> 5u;
    uint lane = simd_lane;
    uint row0 = (tg_x * 4u + sg) * 2u;
    if (row0 >= p.out_features) {
        return;
    }
    bool has_row1 = (row0 + 1u) < p.out_features;
    uint num_groups = p.in_features / MXFP4_GROUP_SIZE;
    ulong packed_row_stride = ulong(p.in_features >> 1u);
    ulong scale_row_stride = ulong(num_groups);

    device const uchar* w0 = packed + ulong(row0) * packed_row_stride;
    device const uchar* s0 = scales + ulong(row0) * scale_row_stride;
    device const uchar* w1 = has_row1 ? (w0 + packed_row_stride) : w0;
    device const uchar* s1 = has_row1 ? (s0 + scale_row_stride) : s0;

    uint g_lane = lane >> 2u;
    uint w_lane = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
        uint g = g_base + g_lane;
        bool active = (g < num_groups);
        float4 x0 = float4(0.0f);
        float4 x1 = float4(0.0f);
        uint word0 = 0u;
        uint word1 = 0u;
        uchar e0 = 127u;
        uchar e1 = 127u;
        if (active) {
            uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;
            ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
            x0 = *reinterpret_cast<device const float4*>(x + k_base);
            x1 = *reinterpret_cast<device const float4*>(x + k_base + 4u);
            word0 = mxfp4_load_u32_aligned4(w0 + w_off);
            e0 = s0[g];
            if (has_row1) {
                word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                e1 = s1[g];
            }
        }
        float d0 = mxfp4_dot8_word_shuf(word0, x0, x1, lut_reg);
        float d1 = has_row1 ? mxfp4_dot8_word_shuf(word1, x0, x1, lut_reg) : 0.0f;
        if (active) {
            acc0 += mxfp4_scale_f32(d0, e0);
            if (has_row1) {
                acc1 += mxfp4_scale_f32(d1, e1);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (BF16_OUT) {
            device ushort* out_bf16 = reinterpret_cast<device ushort*>(out);
            out_bf16[row0] = mxfp4_f32_to_bf16(acc0);
            if (has_row1) {
                out_bf16[row0 + 1u] = mxfp4_f32_to_bf16(acc1);
            }
        } else {
            device float* out_f32 = reinterpret_cast<device float*>(out);
            out_f32[row0] = acc0;
            if (has_row1) {
                out_f32[row0 + 1u] = acc1;
            }
        }
    }
}

kernel void mxfp4_matmul_r1(device const float* x [[buffer(0)]],
                            device const uchar* packed [[buffer(1)]],
                            device const uchar* scales [[buffer(2)]],
                            device uchar* out [[buffer(3)]],
                            constant Mxfp4LinearParams& p [[buffer(4)]],
                            uint tg_x [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]]) {
    mxfp4_matmul_r1_impl<false>(x, packed, scales, out, p, tg_x, tid, simd_lane);
}

kernel void mxfp4_matmul_r1_bf16(device const float* x [[buffer(0)]],
                                 device const uchar* packed [[buffer(1)]],
                                 device const uchar* scales [[buffer(2)]],
                                 device uchar* out [[buffer(3)]],
                                 constant Mxfp4LinearParams& p [[buffer(4)]],
                                 uint tg_x [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]]) {
    mxfp4_matmul_r1_impl<true>(x, packed, scales, out, p, tg_x, tid, simd_lane);
}

kernel void mxfp4_matmul_skinny(device const float* x [[buffer(0)]],
                                device const uchar* packed [[buffer(1)]],
                                device const uchar* scales [[buffer(2)]],
                                device uchar* out [[buffer(3)]],
                                constant Mxfp4LinearParams& p [[buffer(4)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd_lane [[thread_index_in_simdgroup]]) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    uint sg = tid >> 5u;
    uint lane = simd_lane;
    uint row0 = (tg.x * 4u + sg) * 2u;
    uint m_base = tg.y * 8u;
    if (row0 >= p.out_features || m_base >= p.rows) {
        return;
    }
    uint m_count = min(8u, p.rows - m_base);
    bool has_row1 = (row0 + 1u) < p.out_features;
    uint num_groups = p.in_features / MXFP4_GROUP_SIZE;
    ulong packed_row_stride = ulong(p.in_features >> 1u);
    ulong scale_row_stride = ulong(num_groups);

    device const uchar* w0 = packed + ulong(row0) * packed_row_stride;
    device const uchar* s0 = scales + ulong(row0) * scale_row_stride;
    device const uchar* w1 = has_row1 ? (w0 + packed_row_stride) : w0;
    device const uchar* s1 = has_row1 ? (s0 + scale_row_stride) : s0;

    uint g_lane = lane >> 2u;
    uint w_lane = lane & 3u;
    bool bf16_out = (p.flags & 1u) != 0u;

    if (m_count == 1u) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        device const float* xm0 = x + ulong(m_base) * ulong(p.in_features);
        for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
            uint g = g_base + g_lane;
            bool active = (g < num_groups);
            float4 x0 = float4(0.0f);
            float4 x1 = float4(0.0f);
            uint word0 = 0u;
            uint word1 = 0u;
            uchar e0 = 127u;
            uchar e1 = 127u;
            if (active) {
                uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;
                ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
                x0 = *reinterpret_cast<device const float4*>(xm0 + k_base);
                x1 = *reinterpret_cast<device const float4*>(xm0 + k_base + 4u);
                word0 = mxfp4_load_u32_aligned4(w0 + w_off);
                e0 = s0[g];
                if (has_row1) {
                    word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                    e1 = s1[g];
                }
            }
            float d0 = mxfp4_dot8_word_shuf(word0, x0, x1, lut_reg);
            float d1 = has_row1 ? mxfp4_dot8_word_shuf(word1, x0, x1, lut_reg) : 0.0f;
            if (active) {
                a0 += mxfp4_scale_f32(d0, e0);
                if (has_row1) {
                    a1 += mxfp4_scale_f32(d1, e1);
                }
            }
        }
        float v0 = simd_sum(a0);
        float v1 = has_row1 ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
            ulong out_idx = ulong(m_base) * ulong(p.out_features) + ulong(row0);
            if (bf16_out) {
                device ushort* out_bf16 = reinterpret_cast<device ushort*>(out);
                out_bf16[out_idx] = mxfp4_f32_to_bf16(v0);
                if (has_row1) { out_bf16[out_idx + 1u] = mxfp4_f32_to_bf16(v1); }
            } else {
                device float* out_f32 = reinterpret_cast<device float*>(out);
                out_f32[out_idx] = v0;
                if (has_row1) { out_f32[out_idx + 1u] = v1; }
            }
        }
        return;
    }

    if (m_count == 2u) {
        float a0_0 = 0.0f, a0_1 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f;
        device const float* xm0 = x + ulong(m_base) * ulong(p.in_features);
        device const float* xm1 = xm0 + ulong(p.in_features);
        for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
            uint g = g_base + g_lane;
            bool active = (g < num_groups);
            uint word0 = 0u;
            uint word1 = 0u;
            uchar e0 = 127u;
            uchar e1 = 127u;
            float4 x0a = float4(0.0f), x0b = float4(0.0f);
            float4 x1a = float4(0.0f), x1b = float4(0.0f);
            if (active) {
                uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;
                ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
                word0 = mxfp4_load_u32_aligned4(w0 + w_off);
                e0 = s0[g];
                x0a = *reinterpret_cast<device const float4*>(xm0 + k_base);
                x0b = *reinterpret_cast<device const float4*>(xm0 + k_base + 4u);
                x1a = *reinterpret_cast<device const float4*>(xm1 + k_base);
                x1b = *reinterpret_cast<device const float4*>(xm1 + k_base + 4u);
                if (has_row1) {
                    word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                    e1 = s1[g];
                }
            }
            float4 w0a, w0b;
            mxfp4_unpack8_f32_shuf(word0, lut_reg, w0a, w0b);
            float4 w1a = float4(0.0f), w1b = float4(0.0f);
            if (has_row1) {
                mxfp4_unpack8_f32_shuf(word1, lut_reg, w1a, w1b);
            }
            if (active) {
                a0_0 += mxfp4_scale_f32(dot(w0a, x0a) + dot(w0b, x0b), e0);
                a0_1 += mxfp4_scale_f32(dot(w0a, x1a) + dot(w0b, x1b), e0);
                if (has_row1) {
                    a1_0 += mxfp4_scale_f32(dot(w1a, x0a) + dot(w1b, x0b), e1);
                    a1_1 += mxfp4_scale_f32(dot(w1a, x1a) + dot(w1b, x1b), e1);
                }
            }
        }
        float v0_0 = simd_sum(a0_0), v0_1 = simd_sum(a0_1);
        float v1_0 = has_row1 ? simd_sum(a1_0) : 0.0f;
        float v1_1 = has_row1 ? simd_sum(a1_1) : 0.0f;
        if (lane == 0u) {
            ulong idx0 = ulong(m_base) * ulong(p.out_features) + ulong(row0);
            ulong idx1 = idx0 + ulong(p.out_features);
            if (bf16_out) {
                device ushort* out_bf16 = reinterpret_cast<device ushort*>(out);
                out_bf16[idx0] = mxfp4_f32_to_bf16(v0_0);
                out_bf16[idx1] = mxfp4_f32_to_bf16(v0_1);
                if (has_row1) {
                    out_bf16[idx0 + 1u] = mxfp4_f32_to_bf16(v1_0);
                    out_bf16[idx1 + 1u] = mxfp4_f32_to_bf16(v1_1);
                }
            } else {
                device float* out_f32 = reinterpret_cast<device float*>(out);
                out_f32[idx0] = v0_0;
                out_f32[idx1] = v0_1;
                if (has_row1) {
                    out_f32[idx0 + 1u] = v1_0;
                    out_f32[idx1 + 1u] = v1_1;
                }
            }
        }
        return;
    }

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
        uint g = g_base + g_lane;
        bool active = (g < num_groups);
        uint word0 = 0u;
        uint word1 = 0u;
        uchar e0 = 127u;
        uchar e1 = 127u;
        if (active) {
            ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
            word0 = mxfp4_load_u32_aligned4(w0 + w_off);
            e0 = s0[g];
            if (has_row1) {
                word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                e1 = s1[g];
            }
        }
        float4 w0a, w0b;
        mxfp4_unpack8_f32_shuf(word0, lut_reg, w0a, w0b);
        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has_row1) {
            mxfp4_unpack8_f32_shuf(word1, lut_reg, w1a, w1b);
        }
        if (active) {
            uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;

            #define MXFP4_SKINNY_ACC(M_IDX, A0, A1)                                                 \
                if ((M_IDX) < m_count) {                                                            \
                    device const float* xm =                                                        \
                        x + ulong(m_base + (M_IDX)) * ulong(p.in_features) + k_base;                \
                    float4 x0 = *reinterpret_cast<device const float4*>(xm);                        \
                    float4 x1 = *reinterpret_cast<device const float4*>(xm + 4u);                   \
                    (A0) += mxfp4_scale_f32(dot(w0a, x0) + dot(w0b, x1), e0);                       \
                    if (has_row1) {                                                                 \
                        (A1) += mxfp4_scale_f32(dot(w1a, x0) + dot(w1b, x1), e1);                   \
                    }                                                                               \
                }
            MXFP4_SKINNY_ACC(0u, a0_0, a1_0)
            MXFP4_SKINNY_ACC(1u, a0_1, a1_1)
            MXFP4_SKINNY_ACC(2u, a0_2, a1_2)
            MXFP4_SKINNY_ACC(3u, a0_3, a1_3)
            MXFP4_SKINNY_ACC(4u, a0_4, a1_4)
            MXFP4_SKINNY_ACC(5u, a0_5, a1_5)
            MXFP4_SKINNY_ACC(6u, a0_6, a1_6)
            MXFP4_SKINNY_ACC(7u, a0_7, a1_7)
            #undef MXFP4_SKINNY_ACC
        }
    }

    #define MXFP4_SKINNY_STORE(M_IDX, A0, A1)                                                       \
        if ((M_IDX) < m_count) {                                                                    \
            float v0 = simd_sum((A0));                                                              \
            float v1 = has_row1 ? simd_sum((A1)) : 0.0f;                                            \
            if (lane == 0u) {                                                                       \
                ulong out_idx = ulong(m_base + (M_IDX)) * ulong(p.out_features) + ulong(row0);      \
                if (bf16_out) {                                                                     \
                    device ushort* out_bf16 = reinterpret_cast<device ushort*>(out);                \
                    out_bf16[out_idx] = mxfp4_f32_to_bf16(v0);                                      \
                    if (has_row1) {                                                                 \
                        out_bf16[out_idx + 1u] = mxfp4_f32_to_bf16(v1);                             \
                    }                                                                               \
                } else {                                                                            \
                    device float* out_f32 = reinterpret_cast<device float*>(out);                   \
                    out_f32[out_idx] = v0;                                                          \
                    if (has_row1) {                                                                 \
                        out_f32[out_idx + 1u] = v1;                                                 \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
        }
    MXFP4_SKINNY_STORE(0u, a0_0, a1_0)
    MXFP4_SKINNY_STORE(1u, a0_1, a1_1)
    MXFP4_SKINNY_STORE(2u, a0_2, a1_2)
    MXFP4_SKINNY_STORE(3u, a0_3, a1_3)
    MXFP4_SKINNY_STORE(4u, a0_4, a1_4)
    MXFP4_SKINNY_STORE(5u, a0_5, a1_5)
    MXFP4_SKINNY_STORE(6u, a0_6, a1_6)
    MXFP4_SKINNY_STORE(7u, a0_7, a1_7)
    #undef MXFP4_SKINNY_STORE
}

template <bool BF16_OUT>
MXFP4_INLINE void mxfp4_matmul_mma_impl(device const float* x,
                                        device const uchar* packed,
                                        device const uchar* scales,
                                        device uchar* out,
                                        constant Mxfp4LinearParams& p,
                                        uint2 tg,
                                        uint tid,
                                        uint simd_lane,
                                        threadgroup half* a_tile,
                                        threadgroup half* b_tile,
                                        threadgroup float* c_tile,
                                        threadgroup uchar* s_tile,
                                        threadgroup uint* tg_any_extreme) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    uint n_base = tg.x * BN;
    uint m_base = tg.y * BM;
    if (n_base >= p.out_features || m_base >= p.rows) {
        return;
    }

    uint sg = tid >> 5u;
    uint sg_m = sg >> 1u;
    uint sg_n = sg & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint num_groups = p.in_features / BK;
    ulong packed_row_stride = ulong(p.in_features >> 1u);
    ulong scale_row_stride = ulong(num_groups);

    for (uint g = 0u; g < num_groups; ++g) {
        if (tid == 0u) {
            tg_any_extreme[0] = 0u;
        }
        // Load A tile [32, 32] with strict row guard (0.0h beyond p.rows).
        {
            uint a_row = tid >> 2u;
            uint a_col = (tid & 3u) * 8u;
            uint global_m = m_base + a_row;
            if (global_m < p.rows) {
                device const float* xr = x + ulong(global_m) * ulong(p.in_features) + ulong(g * BK + a_col);
                float4 v0 = *reinterpret_cast<device const float4*>(xr);
                float4 v1 = *reinterpret_cast<device const float4*>(xr + 4u);
                a_tile[a_row * BK + a_col + 0u] = half(v0.x);
                a_tile[a_row * BK + a_col + 1u] = half(v0.y);
                a_tile[a_row * BK + a_col + 2u] = half(v0.z);
                a_tile[a_row * BK + a_col + 3u] = half(v0.w);
                a_tile[a_row * BK + a_col + 4u] = half(v1.x);
                a_tile[a_row * BK + a_col + 5u] = half(v1.y);
                a_tile[a_row * BK + a_col + 6u] = half(v1.z);
                a_tile[a_row * BK + a_col + 7u] = half(v1.w);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    a_tile[a_row * BK + a_col + i] = 0.0h;
                }
            }
        }

        bool local_extreme = false;
        if (tid < BN) {
            uint global_n = n_base + tid;
            uchar e = (global_n < p.out_features)
                ? scales[ulong(global_n) * scale_row_stride + ulong(g)]
                : 127u;
            s_tile[tid] = e;
            local_extreme = (e < 115u || e > 138u);
        }
        bool sg_extreme = simd_any(local_extreme);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31u) == 0u && sg_extreme) {
            tg_any_extreme[0] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool extreme = (tg_any_extreme[0] != 0u);

        {
            uint b_row = tid >> 1u;
            uint b_half = tid & 1u;
            uint k_off = b_half * 16u;
            uint global_n = n_base + b_row;
            uint w0 = 0u;
            uint w1 = 0u;
            half sc = 0.0h;
            if (global_n < p.out_features) {
                device const uchar* wp = packed + ulong(global_n) * packed_row_stride
                                       + ulong(g) * 16ul + ulong(b_half) * 8ul;
                w0 = mxfp4_load_u32_aligned4(wp);
                w1 = mxfp4_load_u32_aligned4(wp + 4ul);
                sc = extreme ? 1.0h : half(as_type<float>(uint(s_tile[b_row]) << 23u));
            }
            float4 d0a, d0b, d1a, d1b;
            mxfp4_unpack8_f32_shuf(w0, lut_reg, d0a, d0b);
            mxfp4_unpack8_f32_shuf(w1, lut_reg, d1a, d1b);
            b_tile[b_row * BK + k_off + 0u]  = half(d0a.x) * sc;
            b_tile[b_row * BK + k_off + 1u]  = half(d0a.y) * sc;
            b_tile[b_row * BK + k_off + 2u]  = half(d0a.z) * sc;
            b_tile[b_row * BK + k_off + 3u]  = half(d0a.w) * sc;
            b_tile[b_row * BK + k_off + 4u]  = half(d0b.x) * sc;
            b_tile[b_row * BK + k_off + 5u]  = half(d0b.y) * sc;
            b_tile[b_row * BK + k_off + 6u]  = half(d0b.z) * sc;
            b_tile[b_row * BK + k_off + 7u]  = half(d0b.w) * sc;
            b_tile[b_row * BK + k_off + 8u]  = half(d1a.x) * sc;
            b_tile[b_row * BK + k_off + 9u]  = half(d1a.y) * sc;
            b_tile[b_row * BK + k_off + 10u] = half(d1a.z) * sc;
            b_tile[b_row * BK + k_off + 11u] = half(d1a.w) * sc;
            b_tile[b_row * BK + k_off + 12u] = half(d1b.x) * sc;
            b_tile[b_row * BK + k_off + 13u] = half(d1b.y) * sc;
            b_tile[b_row * BK + k_off + 14u] = half(d1b.z) * sc;
            b_tile[b_row * BK + k_off + 15u] = half(d1b.w) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!extreme) {
            #pragma unroll
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a_frag[2];
                simdgroup_half8x8 b_frag[4];
                #pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    simdgroup_load(a_frag[mi], a_tile + (sg_m * 16u + mi * 8u) * BK + kk, BK);
                }
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_load(b_frag[ni], b_tile + (sg_n * 32u + ni * 8u) * BK + kk, BK, ulong2(0, 0), true);
                }
                #pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                    }
                }
            }
        } else {
            // Exact FP32 extreme-scale fold (zero extra registers):
            // spill `acc` -> `c_tile`, accumulate FP32 `x * e2m1 * UE8M0(e)`, reload `acc`.
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_store(acc[mi][ni], c_tile + (sg_m * 16u + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < BM * BN; idx += 128u) {
                uint lm = idx / BN;
                uint ln = idx - lm * BN;
                uint gm = m_base + lm;
                uint gn = n_base + ln;
                if (gm < p.rows && gn < p.out_features) {
                    device const float* xr = x + ulong(gm) * ulong(p.in_features) + ulong(g * BK);
                    float d = 0.0f;
                    for (uint k = 0u; k < BK; ++k) {
                        d = fma(xr[k], float(b_tile[ln * BK + k]), d);
                    }
                    c_tile[idx] += mxfp4_scale_f32(d, s_tile[ln]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_load(acc[mi][ni], c_tile + (sg_m * 16u + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], c_tile + (sg_m * 16u + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx - lm * BN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.rows && gn < p.out_features) {
            ulong out_idx = ulong(gm) * ulong(p.out_features) + ulong(gn);
            if (BF16_OUT) {
                reinterpret_cast<device ushort*>(out)[out_idx] = mxfp4_f32_to_bf16(c_tile[idx]);
            } else {
                reinterpret_cast<device float*>(out)[out_idx] = c_tile[idx];
            }
        }
    }
}

kernel void mxfp4_matmul_mma(device const float* x [[buffer(0)]],
                             device const uchar* packed [[buffer(1)]],
                             device const uchar* scales [[buffer(2)]],
                             device uchar* out [[buffer(3)]],
                             constant Mxfp4LinearParams& p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[32u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[32u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tg_any_extreme[1];
    mxfp4_matmul_mma_impl<false>(x, packed, scales, out, p, tg, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tg_any_extreme);
}

kernel void mxfp4_matmul_mma_bf16(device const float* x [[buffer(0)]],
                                  device const uchar* packed [[buffer(1)]],
                                  device const uchar* scales [[buffer(2)]],
                                  device uchar* out [[buffer(3)]],
                                  constant Mxfp4LinearParams& p [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[32u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[32u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tg_any_extreme[1];
    mxfp4_matmul_mma_impl<true>(x, packed, scales, out, p, tg, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tg_any_extreme);
}

// ---------------------------------------------------------------------------
// 2. Grouped 512-Expert Single-Matrix MXFP4 MoE GEMV (`M <= 16`)
// ---------------------------------------------------------------------------

struct Mxfp4MoeExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;         // 6 = ClampedSquaredRelu, 4 = SquaredRelu, else identity
    float clamp_scale;
    uint flags;            // bit 0: bf16 output (for w2)
    uint pad0;
    uint pad1;
};

// Unified high-occupancy 8-lane sub-warp (`4` independent cols/SG = `16` cols/TG)
// MXFP4 `w1` single-matrix GEMV across `M = 1..=16`:
// - Each lane loads 1 exact 32-weight MXFP4 group (`16` bytes via 128-bit `uint4` load +
//   1 `uchar` UE8M0 scale = `4x` fewer scale loads and `mxfp4_scale_f32` calls).
// - Each 8-lane sub-warp covers `8` groups = `256` weights/step -> 100% SIMD lane occupancy
//   on `K = 768` (`24` groups = `3 x 8`) with only 1 accumulator + 2 pointers/thread,
//   3-shuffle sub-warp reduction, and 4-way parallel `ClampedSquaredRelu` epilogue.
template <uint MAX_ROWS>
MXFP4_INLINE void moe_gemv_w1_single_mxfp4_impl(device const float* x,
                                                device const uchar* packed,
                                                device const uchar* scales,
                                                device const uint* active_experts,
                                                device const uint* expert_offsets,
                                                device const uint* grouped_tokens,
                                                device float* inter_out,
                                                constant Mxfp4MoeExecParams& p,
                                                uint2 group,
                                                uint tid,
                                                uint simd_lane) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    uint sg = tid >> 5u;
    uint col_base = (group.x * 4u + sg) * 4u;
    if (col_base >= p.intermediate_size) {
        return;
    }
    uint active_idx = group.y;
    uint expert_id = active_experts[active_idx];
    uint row_start = expert_offsets[active_idx];
    uint row_end = expert_offsets[active_idx + 1u];
    uint cnt = min(row_end - row_start, MAX_ROWS);
    if (cnt == 0u) {
        return;
    }

    uint sub_id = simd_lane >> 3u;   // 0..3 -> 4 columns per simdgroup
    uint sub_lane = simd_lane & 7u;  // 0..7 -> 8 groups = 256 weights/step
    uint col = col_base + sub_id;
    bool col_valid = (col < p.intermediate_size);
    uint safe_col = col_valid ? col : (p.intermediate_size - 1u);

    uint num_groups = p.hidden_size / MXFP4_GROUP_SIZE;
    ulong packed_row_stride = ulong(p.hidden_size >> 1u);
    ulong scale_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(p.intermediate_size) * packed_row_stride;
    ulong expert_scale_base = ulong(expert_id) * ulong(p.intermediate_size) * scale_row_stride;

    device const uchar* w_row = packed + expert_packed_base + ulong(safe_col) * packed_row_stride;
    device const uchar* s_row = scales + expert_scale_base + ulong(safe_col) * scale_row_stride;
    uint full_groups = num_groups & ~7u;

    for (uint r = 0u; r < cnt; ++r) {
        uint tok = grouped_tokens[row_start + r];
        device const float* xr = x + ulong(tok) * ulong(p.hidden_size);
        float acc = 0.0f;

        if (col_valid) {
            for (uint g_base = 0u; g_base < full_groups; g_base += 8u) {
                uint g = g_base + sub_lane;
                uint k_base = g * MXFP4_GROUP_SIZE;
                device const uint* wp = reinterpret_cast<device const uint*>(w_row + ulong(g) * 16ul);
                uint w0 = wp[0];
                uint w1 = wp[1];
                uint w2 = wp[2];
                uint w3 = wp[3];
                uchar e = s_row[g];
                device const float4* xp = reinterpret_cast<device const float4*>(xr + k_base);
                float d = 0.0f;
                d += mxfp4_dot8_word_shuf(w0, xp[0], xp[1], lut_reg);
                d += mxfp4_dot8_word_shuf(w1, xp[2], xp[3], lut_reg);
                d += mxfp4_dot8_word_shuf(w2, xp[4], xp[5], lut_reg);
                d += mxfp4_dot8_word_shuf(w3, xp[6], xp[7], lut_reg);
                acc += mxfp4_scale_f32(d, e);
            }
            if (full_groups < num_groups) {
                uint g = full_groups + sub_lane;
                if (g < num_groups) {
                    uint k_base = g * MXFP4_GROUP_SIZE;
                    device const uint* wp = reinterpret_cast<device const uint*>(w_row + ulong(g) * 16ul);
                    uint w0 = wp[0];
                    uint w1 = wp[1];
                    uint w2 = wp[2];
                    uint w3 = wp[3];
                    uchar e = s_row[g];
                    device const float4* xp = reinterpret_cast<device const float4*>(xr + k_base);
                    float d = 0.0f;
                    d += mxfp4_dot8_word_shuf(w0, xp[0], xp[1], lut_reg);
                    d += mxfp4_dot8_word_shuf(w1, xp[2], xp[3], lut_reg);
                    d += mxfp4_dot8_word_shuf(w2, xp[4], xp[5], lut_reg);
                    d += mxfp4_dot8_word_shuf(w3, xp[6], xp[7], lut_reg);
                    acc += mxfp4_scale_f32(d, e);
                }
            }
        }

        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub_lane == 0u && col_valid) {
            ulong out_idx = ulong(row_start + r) * ulong(p.intermediate_size) + ulong(col);
            inter_out[out_idx] = mxfp4_eval_single_act(acc, p.act_kind, p.clamp_scale);
        }
        if (MAX_ROWS == 1u) {
            break;
        }
    }
}

kernel void moe_gemv_w1_single_mxfp4_r1(device const float* x [[buffer(0)]],
                                        device const uchar* packed [[buffer(1)]],
                                        device const uchar* scales [[buffer(2)]],
                                        device const uint* active_experts [[buffer(3)]],
                                        device const uint* expert_offsets [[buffer(4)]],
                                        device const uint* grouped_tokens [[buffer(5)]],
                                        device float* inter_out [[buffer(6)]],
                                        constant Mxfp4MoeExecParams& p [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_mxfp4_impl<1u>(x, packed, scales, active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w1_single_mxfp4_r4(device const float* x [[buffer(0)]],
                                        device const uchar* packed [[buffer(1)]],
                                        device const uchar* scales [[buffer(2)]],
                                        device const uint* active_experts [[buffer(3)]],
                                        device const uint* expert_offsets [[buffer(4)]],
                                        device const uint* grouped_tokens [[buffer(5)]],
                                        device float* inter_out [[buffer(6)]],
                                        constant Mxfp4MoeExecParams& p [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_mxfp4_impl<4u>(x, packed, scales, active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w1_single_mxfp4_r8(device const float* x [[buffer(0)]],
                                        device const uchar* packed [[buffer(1)]],
                                        device const uchar* scales [[buffer(2)]],
                                        device const uint* active_experts [[buffer(3)]],
                                        device const uint* expert_offsets [[buffer(4)]],
                                        device const uint* grouped_tokens [[buffer(5)]],
                                        device float* inter_out [[buffer(6)]],
                                        constant Mxfp4MoeExecParams& p [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_mxfp4_impl<8u>(x, packed, scales, active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w1_single_mxfp4(device const float* x [[buffer(0)]],
                                     device const uchar* packed [[buffer(1)]],
                                     device const uchar* scales [[buffer(2)]],
                                     device const uint* active_experts [[buffer(3)]],
                                     device const uint* expert_offsets [[buffer(4)]],
                                     device const uint* grouped_tokens [[buffer(5)]],
                                     device float* inter_out [[buffer(6)]],
                                     constant Mxfp4MoeExecParams& p [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_mxfp4_impl<MXFP4_MAX_GEMV_TOKENS>(x, packed, scales, active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid, simd_lane);
}

template <uint MAX_ROWS>
MXFP4_INLINE void moe_gemv_w2_mxfp4_impl(device const float* inter_in,
                                         device const uchar* packed,
                                         device const uchar* scales,
                                         device const uint* active_experts,
                                         device const uint* expert_offsets,
                                         device const float* grouped_weights,
                                         device float* expert_y,
                                         constant Mxfp4MoeExecParams& p,
                                         uint2 group,
                                         uint tid,
                                         uint simd_lane) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    uint sg = tid >> 5u;
    uint lane = simd_lane;
    uint col0 = (group.x * 4u + sg) * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.hidden_size;
    uint active_idx = group.y;
    uint expert_id = active_experts[active_idx];
    uint row_start = expert_offsets[active_idx];
    uint row_end = expert_offsets[active_idx + 1u];
    uint cnt = min(row_end - row_start, MAX_ROWS);
    if (cnt == 0u) {
        return;
    }

    uint num_groups = p.intermediate_size / MXFP4_GROUP_SIZE;
    ulong packed_row_stride = ulong(p.intermediate_size >> 1u);
    ulong scale_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(p.hidden_size) * packed_row_stride;
    ulong expert_scale_base = ulong(expert_id) * ulong(p.hidden_size) * scale_row_stride;

    device const uchar* w0 = packed + expert_packed_base + ulong(col0) * packed_row_stride;
    device const uchar* s0 = scales + expert_scale_base + ulong(col0) * scale_row_stride;
    device const uchar* w1 = has_col1 ? (w0 + packed_row_stride) : w0;
    device const uchar* s1 = has_col1 ? (s0 + scale_row_stride) : s0;

    uint g_lane = lane >> 2u;
    uint w_lane = lane & 3u;

    if (cnt == 1u) {
        device const float* xr0 = inter_in + ulong(row_start) * ulong(p.intermediate_size);
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
            uint g = g_base + g_lane;
            bool active = (g < num_groups);
            float4 x0 = float4(0.0f);
            float4 x1 = float4(0.0f);
            uint word0 = 0u;
            uint word1 = 0u;
            uchar e0 = 127u;
            uchar e1 = 127u;
            if (active) {
                uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;
                ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
                x0 = *reinterpret_cast<device const float4*>(xr0 + k_base);
                x1 = *reinterpret_cast<device const float4*>(xr0 + k_base + 4u);
                word0 = mxfp4_load_u32_aligned4(w0 + w_off);
                e0 = s0[g];
                if (has_col1) {
                    word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                    e1 = s1[g];
                }
            }
            float d0 = mxfp4_dot8_word_shuf(word0, x0, x1, lut_reg);
            float d1 = has_col1 ? mxfp4_dot8_word_shuf(word1, x0, x1, lut_reg) : 0.0f;
            if (active) {
                a0 += mxfp4_scale_f32(d0, e0);
                if (has_col1) {
                    a1 += mxfp4_scale_f32(d1, e1);
                }
            }
        }
        float v0 = simd_sum(a0);
        float v1 = has_col1 ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
            float rw = grouped_weights[row_start];
            ulong out_base = ulong(row_start) * ulong(p.hidden_size) + ulong(col0);
            expert_y[out_base] = v0 * rw;
            if (has_col1) {
                expert_y[out_base + 1u] = v1 * rw;
            }
        }
        return;
    }

    if (MAX_ROWS >= 2u) {
        if (cnt == 2u) {
            device const float* xr0 = inter_in + ulong(row_start) * ulong(p.intermediate_size);
            device const float* xr1 = xr0 + ulong(p.intermediate_size);
            float a0_0 = 0.0f, a0_1 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f;
            for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
                uint g = g_base + g_lane;
                bool active = (g < num_groups);
                uint word0 = 0u;
                uint word1 = 0u;
                uchar e0 = 127u;
                uchar e1 = 127u;
                float4 x0a = float4(0.0f), x0b = float4(0.0f);
                float4 x1a = float4(0.0f), x1b = float4(0.0f);
                if (active) {
                    uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;
                    ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
                    word0 = mxfp4_load_u32_aligned4(w0 + w_off);
                    e0 = s0[g];
                    x0a = *reinterpret_cast<device const float4*>(xr0 + k_base);
                    x0b = *reinterpret_cast<device const float4*>(xr0 + k_base + 4u);
                    x1a = *reinterpret_cast<device const float4*>(xr1 + k_base);
                    x1b = *reinterpret_cast<device const float4*>(xr1 + k_base + 4u);
                    if (has_col1) {
                        word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                        e1 = s1[g];
                    }
                }
                float4 w0a, w0b;
                mxfp4_unpack8_f32_shuf(word0, lut_reg, w0a, w0b);
                float4 w1a = float4(0.0f), w1b = float4(0.0f);
                if (has_col1) {
                    mxfp4_unpack8_f32_shuf(word1, lut_reg, w1a, w1b);
                }
                if (active) {
                    a0_0 += mxfp4_scale_f32(dot(w0a, x0a) + dot(w0b, x0b), e0);
                    a0_1 += mxfp4_scale_f32(dot(w0a, x1a) + dot(w0b, x1b), e0);
                    if (has_col1) {
                        a1_0 += mxfp4_scale_f32(dot(w1a, x0a) + dot(w1b, x0b), e1);
                        a1_1 += mxfp4_scale_f32(dot(w1a, x1a) + dot(w1b, x1b), e1);
                    }
                }
            }
            float v0_0 = simd_sum(a0_0), v0_1 = simd_sum(a0_1);
            float v1_0 = has_col1 ? simd_sum(a1_0) : 0.0f;
            float v1_1 = has_col1 ? simd_sum(a1_1) : 0.0f;
            if (lane == 0u) {
                float rw0 = grouped_weights[row_start];
                float rw1 = grouped_weights[row_start + 1u];
                ulong out0 = ulong(row_start) * ulong(p.hidden_size) + ulong(col0);
                ulong out1 = out0 + ulong(p.hidden_size);
                expert_y[out0] = v0_0 * rw0;
                expert_y[out1] = v0_1 * rw1;
                if (has_col1) {
                    expert_y[out0 + 1u] = v1_0 * rw0;
                    expert_y[out1 + 1u] = v1_1 * rw1;
                }
            }
            return;
        }
    }

    if (MAX_ROWS > 2u) {
        for (uint r_base = 0u; r_base < cnt; r_base += 8u) {
            uint chunk = min(8u, cnt - r_base);
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

            for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
                uint g = g_base + g_lane;
                bool active = (g < num_groups);
                uint word0 = 0u;
                uint word1 = 0u;
                uchar e0 = 127u;
                uchar e1 = 127u;
                if (active) {
                    ulong w_off = ulong(g) * 16ul + ulong(w_lane) * 4ul;
                    word0 = mxfp4_load_u32_aligned4(w0 + w_off);
                    e0 = s0[g];
                    if (has_col1) {
                        word1 = mxfp4_load_u32_aligned4(w1 + w_off);
                        e1 = s1[g];
                    }
                }
                float4 w0a, w0b;
                mxfp4_unpack8_f32_shuf(word0, lut_reg, w0a, w0b);
                float4 w1a = float4(0.0f), w1b = float4(0.0f);
                if (has_col1) {
                    mxfp4_unpack8_f32_shuf(word1, lut_reg, w1a, w1b);
                }
                if (active) {
                    uint k_base = g * MXFP4_GROUP_SIZE + w_lane * 8u;

                    #define MXFP4_W2_ACC(R_IDX, A0, A1)                                             \
                        if ((R_IDX) < chunk) {                                                      \
                            device const float* xr =                                                \
                                inter_in                                                            \
                                + ulong(row_start + r_base + (R_IDX)) * ulong(p.intermediate_size)  \
                                + k_base;                                                           \
                            float4 x0 = *reinterpret_cast<device const float4*>(xr);                \
                            float4 x1 = *reinterpret_cast<device const float4*>(xr + 4u);           \
                            (A0) += mxfp4_scale_f32(dot(w0a, x0) + dot(w0b, x1), e0);               \
                            if (has_col1) {                                                         \
                                (A1) += mxfp4_scale_f32(dot(w1a, x0) + dot(w1b, x1), e1);           \
                            }                                                                       \
                        }
                    MXFP4_W2_ACC(0u, a0_0, a1_0)
                    MXFP4_W2_ACC(1u, a0_1, a1_1)
                    MXFP4_W2_ACC(2u, a0_2, a1_2)
                    MXFP4_W2_ACC(3u, a0_3, a1_3)
                    MXFP4_W2_ACC(4u, a0_4, a1_4)
                    MXFP4_W2_ACC(5u, a0_5, a1_5)
                    MXFP4_W2_ACC(6u, a0_6, a1_6)
                    MXFP4_W2_ACC(7u, a0_7, a1_7)
                    #undef MXFP4_W2_ACC
                }
            }

            #define MXFP4_W2_STORE(R_IDX, A0, A1)                                                   \
                if ((R_IDX) < chunk) {                                                              \
                    float v0 = simd_sum((A0));                                                      \
                    float v1 = has_col1 ? simd_sum((A1)) : 0.0f;                                    \
                    if (lane == 0u) {                                                               \
                        uint rr = row_start + r_base + (R_IDX);                                     \
                        float rw = grouped_weights[rr];                                             \
                        ulong out_base = ulong(rr) * ulong(p.hidden_size) + ulong(col0);            \
                        expert_y[out_base] = v0 * rw;                                               \
                        if (has_col1) {                                                             \
                            expert_y[out_base + 1u] = v1 * rw;                                      \
                        }                                                                           \
                    }                                                                               \
                }
            MXFP4_W2_STORE(0u, a0_0, a1_0)
            MXFP4_W2_STORE(1u, a0_1, a1_1)
            MXFP4_W2_STORE(2u, a0_2, a1_2)
            MXFP4_W2_STORE(3u, a0_3, a1_3)
            MXFP4_W2_STORE(4u, a0_4, a1_4)
            MXFP4_W2_STORE(5u, a0_5, a1_5)
            MXFP4_W2_STORE(6u, a0_6, a1_6)
            MXFP4_W2_STORE(7u, a0_7, a1_7)
            #undef MXFP4_W2_STORE
        }
    }
}

kernel void moe_gemv_w2_mxfp4_r1(device const float* inter_in [[buffer(0)]],
                                 device const uchar* packed [[buffer(1)]],
                                 device const uchar* scales [[buffer(2)]],
                                 device const uint* active_experts [[buffer(3)]],
                                 device const uint* expert_offsets [[buffer(4)]],
                                 device const float* grouped_weights [[buffer(5)]],
                                 device float* expert_y [[buffer(6)]],
                                 constant Mxfp4MoeExecParams& p [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_mxfp4_impl<1u>(inter_in, packed, scales, active_experts, expert_offsets, grouped_weights, expert_y, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_mxfp4_r8(device const float* inter_in [[buffer(0)]],
                                 device const uchar* packed [[buffer(1)]],
                                 device const uchar* scales [[buffer(2)]],
                                 device const uint* active_experts [[buffer(3)]],
                                 device const uint* expert_offsets [[buffer(4)]],
                                 device const float* grouped_weights [[buffer(5)]],
                                 device float* expert_y [[buffer(6)]],
                                 constant Mxfp4MoeExecParams& p [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_mxfp4_impl<8u>(inter_in, packed, scales, active_experts, expert_offsets, grouped_weights, expert_y, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_mxfp4(device const float* inter_in [[buffer(0)]],
                              device const uchar* packed [[buffer(1)]],
                              device const uchar* scales [[buffer(2)]],
                              device const uint* active_experts [[buffer(3)]],
                              device const uint* expert_offsets [[buffer(4)]],
                              device const float* grouped_weights [[buffer(5)]],
                              device float* expert_y [[buffer(6)]],
                              constant Mxfp4MoeExecParams& p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_mxfp4_impl<MXFP4_MAX_GEMV_TOKENS>(inter_in, packed, scales, active_experts, expert_offsets, grouped_weights, expert_y, p, group, tid, simd_lane);
}

// Fast FP32 zero-initializer for `moe_out [M, N]` prior to `moe_gemv_w2_combine_mxfp4_*`.
kernel void mxfp4_zero_f32(device float* out [[buffer(0)]],
                           constant uint& count [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    uint idx4 = gid * 4u;
    if (idx4 >= count) {
        return;
    }
    if (idx4 + 3u < count && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        *reinterpret_cast<device float4*>(out + idx4) = float4(0.0f);
        return;
    }
    for (uint i = 0u; i < 4u && idx4 + i < count; ++i) {
        out[idx4 + i] = 0.0f;
    }
}

// Fused `w2` MXFP4 GEMV + `topk_probs` weighting + `atomic_fetch_add_explicit` combine into
// `moe_out [M, hidden_size]`:
// - `COLS_PER_SG = 4` (`16` cols/TG), 64-bit `uint2` (`16` nibbles/lane) loads,
// - Direct `MXFP4_E2M1_F32` constant LUT,
// - Register-minimal `if (cnt == 1u)` fast path,
// - Eliminates intermediate `expert_y` DRAM round-trip and standalone `moe_combine_topk_f32`.
template <uint MAX_ROWS>
MXFP4_INLINE void moe_gemv_w2_combine_mxfp4_impl(device const float* inter_in,
                                                 device const uchar* packed,
                                                 device const uchar* scales,
                                                 device const uint* active_experts,
                                                 device const uint* expert_offsets,
                                                 device const uint* grouped_tokens,
                                                 device const float* grouped_weights,
                                                 device atomic_float* moe_out,
                                                 constant Mxfp4MoeExecParams& p,
                                                 uint2 group,
                                                 uint tid,
                                                 uint simd_lane) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    uint sg = tid >> 5u;
    uint lane = simd_lane;
    uint col0 = (group.x * 4u + sg) * 4u;
    if (col0 >= p.hidden_size) {
        return;
    }
    uint active_idx = group.y;
    uint expert_id = active_experts[active_idx];
    uint row_start = expert_offsets[active_idx];
    uint row_end = expert_offsets[active_idx + 1u];
    uint cnt = min(row_end - row_start, MAX_ROWS);
    if (cnt == 0u) {
        return;
    }

    uint num_groups = p.intermediate_size / MXFP4_GROUP_SIZE;
    ulong packed_row_stride = ulong(p.intermediate_size >> 1u);
    ulong scale_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(p.hidden_size) * packed_row_stride;
    ulong expert_scale_base = ulong(expert_id) * ulong(p.hidden_size) * scale_row_stride;

    bool has_c1 = (col0 + 1u) < p.hidden_size;
    bool has_c2 = (col0 + 2u) < p.hidden_size;
    bool has_c3 = (col0 + 3u) < p.hidden_size;

    device const uchar* w0 = packed + expert_packed_base + ulong(col0) * packed_row_stride;
    device const uchar* s0 = scales + expert_scale_base + ulong(col0) * scale_row_stride;
    device const uchar* w1 = has_c1 ? (w0 + packed_row_stride) : w0;
    device const uchar* s1 = has_c1 ? (s0 + scale_row_stride) : s0;
    device const uchar* w2 = has_c2 ? (w0 + 2ul * packed_row_stride) : w0;
    device const uchar* s2 = has_c2 ? (s0 + 2ul * scale_row_stride) : s0;
    device const uchar* w3 = has_c3 ? (w0 + 3ul * packed_row_stride) : w0;
    device const uchar* s3 = has_c3 ? (s0 + 3ul * scale_row_stride) : s0;

    bool use_16w = ((num_groups & 15u) == 0u) && has_c3;
    uint g16_lane = lane >> 1u;
    uint w16_lane = lane & 1u;
    uint g8_lane = lane >> 2u;
    uint w8_lane = lane & 3u;

    for (uint r = 0u; r < cnt; ++r) {
        device const float* xr = inter_in + ulong(row_start + r) * ulong(p.intermediate_size);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        if (use_16w) {
            for (uint g_base = 0u; g_base < num_groups; g_base += 16u) {
                uint g = g_base + g16_lane;
                uint k_base = g * MXFP4_GROUP_SIZE + w16_lane * 16u;
                ulong w_off = ulong(g) * 16ul + ulong(w16_lane) * 8ul;
                device const float4* xp = reinterpret_cast<device const float4*>(xr + k_base);
                float4 x0 = xp[0];
                float4 x1 = xp[1];
                float4 x2 = xp[2];
                float4 x3 = xp[3];
                uint2 ww0 = *reinterpret_cast<device const uint2*>(w0 + w_off);
                uint2 ww1 = *reinterpret_cast<device const uint2*>(w1 + w_off);
                uint2 ww2 = *reinterpret_cast<device const uint2*>(w2 + w_off);
                uint2 ww3 = *reinterpret_cast<device const uint2*>(w3 + w_off);
                uchar e0 = s0[g], e1 = s1[g], e2 = s2[g], e3 = s3[g];
                acc0 += mxfp4_scale_f32(
                    mxfp4_dot8_word_shuf(ww0.x, x0, x1, lut_reg)
                        + mxfp4_dot8_word_shuf(ww0.y, x2, x3, lut_reg), e0);
                acc1 += mxfp4_scale_f32(
                    mxfp4_dot8_word_shuf(ww1.x, x0, x1, lut_reg)
                        + mxfp4_dot8_word_shuf(ww1.y, x2, x3, lut_reg), e1);
                acc2 += mxfp4_scale_f32(
                    mxfp4_dot8_word_shuf(ww2.x, x0, x1, lut_reg)
                        + mxfp4_dot8_word_shuf(ww2.y, x2, x3, lut_reg), e2);
                acc3 += mxfp4_scale_f32(
                    mxfp4_dot8_word_shuf(ww3.x, x0, x1, lut_reg)
                        + mxfp4_dot8_word_shuf(ww3.y, x2, x3, lut_reg), e3);
            }
        } else {
            for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
                uint g = g_base + g8_lane;
                if (g < num_groups) {
                    uint k_base = g * MXFP4_GROUP_SIZE + w8_lane * 8u;
                    ulong w_off = ulong(g) * 16ul + ulong(w8_lane) * 4ul;
                    device const float4* xp = reinterpret_cast<device const float4*>(xr + k_base);
                    float4 x0 = xp[0];
                    float4 x1 = xp[1];
                    acc0 += mxfp4_scale_f32(
                        mxfp4_dot8_word_shuf(mxfp4_load_u32_aligned4(w0 + w_off), x0, x1, lut_reg),
                        s0[g]);
                    if (has_c1) {
                        acc1 += mxfp4_scale_f32(
                            mxfp4_dot8_word_shuf(mxfp4_load_u32_aligned4(w1 + w_off), x0, x1, lut_reg),
                            s1[g]);
                    }
                    if (has_c2) {
                        acc2 += mxfp4_scale_f32(
                            mxfp4_dot8_word_shuf(mxfp4_load_u32_aligned4(w2 + w_off), x0, x1, lut_reg),
                            s2[g]);
                    }
                    if (has_c3) {
                        acc3 += mxfp4_scale_f32(
                            mxfp4_dot8_word_shuf(mxfp4_load_u32_aligned4(w3 + w_off), x0, x1, lut_reg),
                            s3[g]);
                    }
                }
            }
        }
        float v0 = simd_sum(acc0);
        float v1 = has_c1 ? simd_sum(acc1) : 0.0f;
        float v2 = has_c2 ? simd_sum(acc2) : 0.0f;
        float v3 = has_c3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            uint rr = row_start + r;
            uint tok = grouped_tokens[rr];
            float rw = grouped_weights[rr];
            device atomic_float* dst = moe_out + ulong(tok) * ulong(p.hidden_size) + ulong(col0);
            atomic_fetch_add_explicit(&dst[0], v0 * rw, memory_order_relaxed);
            if (has_c1) { atomic_fetch_add_explicit(&dst[1], v1 * rw, memory_order_relaxed); }
            if (has_c2) { atomic_fetch_add_explicit(&dst[2], v2 * rw, memory_order_relaxed); }
            if (has_c3) { atomic_fetch_add_explicit(&dst[3], v3 * rw, memory_order_relaxed); }
        }
        if (MAX_ROWS == 1u) {
            break;
        }
    }
}

kernel void moe_gemv_w2_combine_mxfp4_r1(device const float* inter_in [[buffer(0)]],
                                         device const uchar* packed [[buffer(1)]],
                                         device const uchar* scales [[buffer(2)]],
                                         device const uint* active_experts [[buffer(3)]],
                                         device const uint* expert_offsets [[buffer(4)]],
                                         device const uint* grouped_tokens [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device atomic_float* moe_out [[buffer(7)]],
                                         constant Mxfp4MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_mxfp4_impl<1u>(inter_in, packed, scales, active_experts, expert_offsets, grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_combine_mxfp4_r4(device const float* inter_in [[buffer(0)]],
                                         device const uchar* packed [[buffer(1)]],
                                         device const uchar* scales [[buffer(2)]],
                                         device const uint* active_experts [[buffer(3)]],
                                         device const uint* expert_offsets [[buffer(4)]],
                                         device const uint* grouped_tokens [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device atomic_float* moe_out [[buffer(7)]],
                                         constant Mxfp4MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_mxfp4_impl<4u>(inter_in, packed, scales, active_experts, expert_offsets, grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_combine_mxfp4_r8(device const float* inter_in [[buffer(0)]],
                                         device const uchar* packed [[buffer(1)]],
                                         device const uchar* scales [[buffer(2)]],
                                         device const uint* active_experts [[buffer(3)]],
                                         device const uint* expert_offsets [[buffer(4)]],
                                         device const uint* grouped_tokens [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device atomic_float* moe_out [[buffer(7)]],
                                         constant Mxfp4MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_mxfp4_impl<8u>(inter_in, packed, scales, active_experts, expert_offsets, grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_combine_mxfp4(device const float* inter_in [[buffer(0)]],
                                      device const uchar* packed [[buffer(1)]],
                                      device const uchar* scales [[buffer(2)]],
                                      device const uint* active_experts [[buffer(3)]],
                                      device const uint* expert_offsets [[buffer(4)]],
                                      device const uint* grouped_tokens [[buffer(5)]],
                                      device const float* grouped_weights [[buffer(6)]],
                                      device atomic_float* moe_out [[buffer(7)]],
                                      constant Mxfp4MoeExecParams& p [[buffer(8)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_mxfp4_impl<MXFP4_MAX_GEMV_TOKENS>(inter_in, packed, scales, active_experts, expert_offsets, grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

// ---------------------------------------------------------------------------
// 3. Grouped 512-Expert Single-Matrix MXFP4 MoE Bucketed GEMM (`{64, 32, 16}`)
// ---------------------------------------------------------------------------

template <uint BM, bool IS_W1>
MXFP4_INLINE void moe_gemm_mxfp4_mma_impl(device const float* x_in,
                                          device const uchar* packed,
                                          device const uchar* scales,
                                          device const uint4* tiles,
                                          device const uint* grouped_tokens,
                                          device const float* grouped_weights,
                                          device float* out,
                                          constant Mxfp4MoeExecParams& p,
                                          uint2 group,
                                          uint tid,
                                          uint simd_lane,
                                          threadgroup half* a_tile,
                                          threadgroup half* b_tile,
                                          threadgroup float* c_tile,
                                          threadgroup uchar* s_tile,
                                          threadgroup uint* tok_map,
                                          threadgroup uint* tg_any_extreme) {
    const float lut_reg = mxfp4_init_lut_reg(simd_lane);
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint SG_ROWS = BM / 2u;        // 32, 16, or 8
    constexpr uint MI_TILES = SG_ROWS / 8u;  // 4, 2, or 1

    uint4 tile = tiles[group.y];
    uint expert_id = tile.x;
    uint row_start = tile.y;
    uint row_count = min(tile.z, BM);
    uint n_base = group.x * BN;
    uint out_dim = IS_W1 ? p.intermediate_size : p.hidden_size;
    uint in_dim = IS_W1 ? p.hidden_size : p.intermediate_size;
    if (n_base >= out_dim || row_count == 0u) {
        return;
    }

    uint sg = tid >> 5u;
    uint sg_m = sg >> 1u;
    uint sg_n = sg & 1u;

    if (tid < BM) {
        if (tid < row_count) {
            tok_map[tid] = IS_W1 ? grouped_tokens[row_start + tid] : (row_start + tid);
        } else {
            tok_map[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[MI_TILES][4];
    #pragma unroll
    for (uint mi = 0u; mi < MI_TILES; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint num_groups = in_dim / BK;
    ulong packed_row_stride = ulong(in_dim >> 1u);
    ulong scale_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(out_dim) * packed_row_stride;
    ulong expert_scale_base = ulong(expert_id) * ulong(out_dim) * scale_row_stride;

    for (uint g = 0u; g < num_groups; ++g) {
        if (tid == 0u) {
            tg_any_extreme[0] = 0u;
        }
        // Load A tile [BM, 32] (128 threads).
        for (uint idx4 = tid; idx4 < (BM * BK) / 4u; idx4 += 128u) {
            uint lm = idx4 >> 3u;
            uint lk = (idx4 & 7u) * 4u;
            if (lm < row_count) {
                uint src_row = tok_map[lm];
                float4 v = *reinterpret_cast<device const float4*>(
                    x_in + ulong(src_row) * ulong(in_dim) + ulong(g * BK + lk));
                a_tile[lm * BK + lk + 0u] = half(v.x);
                a_tile[lm * BK + lk + 1u] = half(v.y);
                a_tile[lm * BK + lk + 2u] = half(v.z);
                a_tile[lm * BK + lk + 3u] = half(v.w);
            } else {
                a_tile[lm * BK + lk + 0u] = 0.0h;
                a_tile[lm * BK + lk + 1u] = 0.0h;
                a_tile[lm * BK + lk + 2u] = 0.0h;
                a_tile[lm * BK + lk + 3u] = 0.0h;
            }
        }

        bool local_extreme = false;
        if (tid < BN) {
            uint global_n = n_base + tid;
            uchar e = (global_n < out_dim)
                ? scales[expert_scale_base + ulong(global_n) * scale_row_stride + ulong(g)]
                : 127u;
            s_tile[tid] = e;
            local_extreme = (e < 115u || e > 138u);
        }
        bool sg_extreme = simd_any(local_extreme);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31u) == 0u && sg_extreme) {
            tg_any_extreme[0] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool extreme = (tg_any_extreme[0] != 0u);

        {
            uint b_row = tid >> 1u;
            uint b_half = tid & 1u;
            uint k_off = b_half * 16u;
            uint global_n = n_base + b_row;
            uint w0 = 0u;
            uint w1 = 0u;
            half sc = 0.0h;
            if (global_n < out_dim) {
                device const uchar* wp = packed + expert_packed_base
                                       + ulong(global_n) * packed_row_stride
                                       + ulong(g) * 16ul + ulong(b_half) * 8ul;
                w0 = mxfp4_load_u32_aligned4(wp);
                w1 = mxfp4_load_u32_aligned4(wp + 4ul);
                sc = extreme ? 1.0h : half(as_type<float>(uint(s_tile[b_row]) << 23u));
            }
            float4 d0a, d0b, d1a, d1b;
            mxfp4_unpack8_f32_shuf(w0, lut_reg, d0a, d0b);
            mxfp4_unpack8_f32_shuf(w1, lut_reg, d1a, d1b);
            b_tile[b_row * BK + k_off + 0u]  = half(d0a.x) * sc;
            b_tile[b_row * BK + k_off + 1u]  = half(d0a.y) * sc;
            b_tile[b_row * BK + k_off + 2u]  = half(d0a.z) * sc;
            b_tile[b_row * BK + k_off + 3u]  = half(d0a.w) * sc;
            b_tile[b_row * BK + k_off + 4u]  = half(d0b.x) * sc;
            b_tile[b_row * BK + k_off + 5u]  = half(d0b.y) * sc;
            b_tile[b_row * BK + k_off + 6u]  = half(d0b.z) * sc;
            b_tile[b_row * BK + k_off + 7u]  = half(d0b.w) * sc;
            b_tile[b_row * BK + k_off + 8u]  = half(d1a.x) * sc;
            b_tile[b_row * BK + k_off + 9u]  = half(d1a.y) * sc;
            b_tile[b_row * BK + k_off + 10u] = half(d1a.z) * sc;
            b_tile[b_row * BK + k_off + 11u] = half(d1a.w) * sc;
            b_tile[b_row * BK + k_off + 12u] = half(d1b.x) * sc;
            b_tile[b_row * BK + k_off + 13u] = half(d1b.y) * sc;
            b_tile[b_row * BK + k_off + 14u] = half(d1b.z) * sc;
            b_tile[b_row * BK + k_off + 15u] = half(d1b.w) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!extreme) {
            #pragma unroll
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a_frag[MI_TILES];
                simdgroup_half8x8 b_frag[4];
                #pragma unroll
                for (uint mi = 0u; mi < MI_TILES; ++mi) {
                    simdgroup_load(a_frag[mi], a_tile + (sg_m * SG_ROWS + mi * 8u) * BK + kk, BK);
                }
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_load(b_frag[ni], b_tile + (sg_n * 32u + ni * 8u) * BK + kk, BK, ulong2(0, 0), true);
                }
                #pragma unroll
                for (uint mi = 0u; mi < MI_TILES; ++mi) {
                    #pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint mi = 0u; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_store(acc[mi][ni], c_tile + (sg_m * SG_ROWS + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < BM * BN; idx += 128u) {
                uint lm = idx / BN;
                uint ln = idx - lm * BN;
                uint gn = n_base + ln;
                if (lm < row_count && gn < out_dim) {
                    device const float* xr = x_in + ulong(tok_map[lm]) * ulong(in_dim) + ulong(g * BK);
                    float d = 0.0f;
                    for (uint k = 0u; k < BK; ++k) {
                        d = fma(xr[k], float(b_tile[ln * BK + k]), d);
                    }
                    c_tile[idx] += mxfp4_scale_f32(d, s_tile[ln]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint mi = 0u; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_load(acc[mi][ni], c_tile + (sg_m * SG_ROWS + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint mi = 0u; mi < MI_TILES; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], c_tile + (sg_m * SG_ROWS + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx - lm * BN;
        uint gn = n_base + ln;
        if (lm < row_count && gn < out_dim) {
            float v = c_tile[idx];
            if (IS_W1) {
                v = mxfp4_eval_single_act(v, p.act_kind, p.clamp_scale);
            } else {
                v *= grouped_weights[row_start + lm];
            }
            out[ulong(row_start + lm) * ulong(out_dim) + ulong(gn)] = v;
        }
    }
}

kernel void moe_gemm_w1_single_mxfp4_m64(device const float* x [[buffer(0)]],
                                         device const uchar* packed [[buffer(1)]],
                                         device const uchar* scales [[buffer(2)]],
                                         device const uint4* tiles [[buffer(3)]],
                                         device const uint* grouped_tokens [[buffer(4)]],
                                         device float* inter_out [[buffer(5)]],
                                         constant Mxfp4MoeExecParams& p [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[64u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[64u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tok_map[64u];
    threadgroup uint tg_any_extreme[1];
    moe_gemm_mxfp4_mma_impl<64u, true>(x, packed, scales, tiles, grouped_tokens, nullptr, inter_out, p, group, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tok_map, tg_any_extreme);
}

kernel void moe_gemm_w1_single_mxfp4_m32(device const float* x [[buffer(0)]],
                                         device const uchar* packed [[buffer(1)]],
                                         device const uchar* scales [[buffer(2)]],
                                         device const uint4* tiles [[buffer(3)]],
                                         device const uint* grouped_tokens [[buffer(4)]],
                                         device float* inter_out [[buffer(5)]],
                                         constant Mxfp4MoeExecParams& p [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[32u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[32u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tok_map[32u];
    threadgroup uint tg_any_extreme[1];
    moe_gemm_mxfp4_mma_impl<32u, true>(x, packed, scales, tiles, grouped_tokens, nullptr, inter_out, p, group, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tok_map, tg_any_extreme);
}

kernel void moe_gemm_w1_single_mxfp4_m16(device const float* x [[buffer(0)]],
                                         device const uchar* packed [[buffer(1)]],
                                         device const uchar* scales [[buffer(2)]],
                                         device const uint4* tiles [[buffer(3)]],
                                         device const uint* grouped_tokens [[buffer(4)]],
                                         device float* inter_out [[buffer(5)]],
                                         constant Mxfp4MoeExecParams& p [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[16u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[16u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tok_map[16u];
    threadgroup uint tg_any_extreme[1];
    moe_gemm_mxfp4_mma_impl<16u, true>(x, packed, scales, tiles, grouped_tokens, nullptr, inter_out, p, group, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tok_map, tg_any_extreme);
}

kernel void moe_gemm_w2_mxfp4_m64(device const float* inter_in [[buffer(0)]],
                                  device const uchar* packed [[buffer(1)]],
                                  device const uchar* scales [[buffer(2)]],
                                  device const uint4* tiles [[buffer(3)]],
                                  device const float* grouped_weights [[buffer(4)]],
                                  device float* expert_y [[buffer(5)]],
                                  constant Mxfp4MoeExecParams& p [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[64u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[64u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tok_map[64u];
    threadgroup uint tg_any_extreme[1];
    moe_gemm_mxfp4_mma_impl<64u, false>(inter_in, packed, scales, tiles, nullptr, grouped_weights, expert_y, p, group, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tok_map, tg_any_extreme);
}

kernel void moe_gemm_w2_mxfp4_m32(device const float* inter_in [[buffer(0)]],
                                  device const uchar* packed [[buffer(1)]],
                                  device const uchar* scales [[buffer(2)]],
                                  device const uint4* tiles [[buffer(3)]],
                                  device const float* grouped_weights [[buffer(4)]],
                                  device float* expert_y [[buffer(5)]],
                                  constant Mxfp4MoeExecParams& p [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[32u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[32u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tok_map[32u];
    threadgroup uint tg_any_extreme[1];
    moe_gemm_mxfp4_mma_impl<32u, false>(inter_in, packed, scales, tiles, nullptr, grouped_weights, expert_y, p, group, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tok_map, tg_any_extreme);
}

kernel void moe_gemm_w2_mxfp4_m16(device const float* inter_in [[buffer(0)]],
                                  device const uchar* packed [[buffer(1)]],
                                  device const uchar* scales [[buffer(2)]],
                                  device const uint4* tiles [[buffer(3)]],
                                  device const float* grouped_weights [[buffer(4)]],
                                  device float* expert_y [[buffer(5)]],
                                  constant Mxfp4MoeExecParams& p [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup half a_tile[16u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[16u * 64u];
    threadgroup uchar s_tile[64u];
    threadgroup uint tok_map[16u];
    threadgroup uint tg_any_extreme[1];
    moe_gemm_mxfp4_mma_impl<16u, false>(inter_in, packed, scales, tiles, nullptr, grouped_weights, expert_y, p, group, tid, simd_lane, a_tile, b_tile, c_tile, s_tile, tok_map, tg_any_extreme);
}
