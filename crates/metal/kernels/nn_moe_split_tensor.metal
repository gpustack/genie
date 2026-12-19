// Zero-Copy Split Gate/Up and Byte-Addressed (`u8`) Apple10 Metal 4 TensorOps
// Grouped MoE GEMM Kernels (`nn_moe_split_tensor.metal`).
//
// Reads separate `[E, intermediate_size, hidden_size]` `gate` and `up` tensors
// (and unaligned `[E, hidden_size, intermediate_size]` `w2` tensors) directly
// from read-only file-backed `mmap` Metal buffers via 1-byte-aligned
// `device const uchar*` pointers across `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`,
// and `BF16` (both FP16 and W4A8 paths).

#include <metal_stdlib>
#include <metal_tensor>
#ifndef __MetalTensorOpsAvailability__
#define __MetalTensorOpsAvailability__
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 1
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270000)
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_3 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270300)
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint MOES_TENSOR_COLS = 64u;
constant uint MOES_TENSOR_K = 64u;
constant int MOES_W4A8_FRAG_M = 16;
constant int MOES_W4A8_FRAG_N = 32;
constant int MOES_W4A8_FRAG_K = 16;
constant int MOES_W4A8_ELEMENTS = 16;

enum : uint {
    MOES_TFMT_Q4 = 4u,
    MOES_TFMT_Q5 = 5u,
    MOES_TFMT_Q6 = 6u,
    MOES_TFMT_Q8 = 8u,
    MOES_TFMT_BF16 = 16u,
};

struct MoeSplitTensorExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;         // 0 = SwiGLU, 1 = SITU, 2 = ClampedSwiGLU
    float gate_softcap;
    float up_softcap;
    uint pad0;
    uint pad1;
};

static inline uint moes_u8_u32(device const uchar* p) {
    return as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4*>(p)));
}

static inline uint2 moes_u8_u32x2(device const uchar* p) {
    return uint2(moes_u8_u32(p), moes_u8_u32(p + 4ul));
}

static inline uint4 moes_u8_u32x4(device const uchar* p) {
    return uint4(
        moes_u8_u32(p),
        moes_u8_u32(p + 4ul),
        moes_u8_u32(p + 8ul),
        moes_u8_u32(p + 12ul));
}

static inline ushort moes_u8_u16(device const uchar* p) {
    return as_type<ushort>(uchar2(*reinterpret_cast<device const packed_uchar2*>(p)));
}

static inline ushort2 moes_u8_u16x2(device const uchar* p) {
    return ushort2(moes_u8_u16(p), moes_u8_u16(p + 2ul));
}

static inline ushort4 moes_u8_u16x4(device const uchar* p) {
    return ushort4(
        moes_u8_u16(p),
        moes_u8_u16(p + 2ul),
        moes_u8_u16(p + 4ul),
        moes_u8_u16(p + 6ul));
}

static inline float moes_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline float moes_tanh_clamped(float x) {
    if (isnan(x)) {
        return x;
    }
    const float ax = fabs(x);
    if (ax < 0.0625f) {
        const float x2 = x * x;
        return fma(x * x2, fma(x2, 2.0f / 15.0f, -1.0f / 3.0f), x);
    }
    if (ax >= 15.0f) {
        return copysign(1.0f, x);
    }
    return precise::tanh(x);
}

static inline float moes_sigmoid(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x >= 0.0f) {
        const float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        const float e = precise::exp(x);
        return e / (1.0f + e);
    }
}

static inline float moes_eval_pair(float gate,
                                   float up,
                                   uint act_kind,
                                   float gate_softcap,
                                   float up_softcap) {
    const float sig = moes_sigmoid(gate);
    if (act_kind == 0u) {
        return (gate * sig) * up;
    }
    if (act_kind == 2u) {
        const float lim = gate_softcap;
        const float sg = gate * sig;
        const float silu_clamped = (sg > lim) ? lim : sg;
        const float up_clamped = (up < -lim) ? -lim : ((up > lim) ? lim : up);
        return silu_clamped * up_clamped;
    }
    const float gt = moes_tanh_clamped(gate / gate_softcap);
    const float ut = moes_tanh_clamped(up / up_softcap);
    return (gate_softcap * gt * sig) * (up_softcap * ut);
}

static inline void moes_dequant8_h2(uint word, half scale, half bias, threadgroup half* dst) {
#pragma clang fp reassociate(off) contract(off)
    const half2 s = half2(scale);
    const half2 b = half2(bias);
    const half2 q04 = as_type<half2>((word & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((word & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi = word >> 8u;
    const half2 q26 = as_type<half2>((hi & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const half2 v04 = fma(q04, s, b);
    const half2 v15 = fma(q15, s, b);
    const half2 v26 = fma(q26, s, b);
    const half2 v37 = fma(q37, s, b);
    *reinterpret_cast<threadgroup half4*>(dst) = half4(v04.x, v15.x, v26.x, v37.x);
    *reinterpret_cast<threadgroup half4*>(dst + 4) = half4(v04.y, v15.y, v26.y, v37.y);
}

static inline half4 moes_dequant4_h(uint h16, half2 s, half2 b) {
#pragma clang fp reassociate(off) contract(off)
    const uint p2 = (h16 & 0x00ffu) | ((h16 & 0xff00u) << 8u);
    const half2 q02 = as_type<half2>((p2 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q13 = as_type<half2>((p2 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const half2 v02 = fma(q02, s, b);
    const half2 v13 = fma(q13, s, b);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

static inline void moes_q5_unpack8(uint a, uint b, half4 s4, half4 b4, threadgroup half4* dst4) {
    const half4 lo = half4(
        half((a >> 0u) & 0x1Fu),
        half((a >> 5u) & 0x1Fu),
        half((a >> 10u) & 0x1Fu),
        half((a >> 15u) & 0x1Fu));
    const half4 hi = half4(
        half((a >> 20u) & 0x1Fu),
        half((a >> 25u) & 0x1Fu),
        half((b >> 0u) & 0x1Fu),
        half((b >> 5u) & 0x1Fu));
    dst4[0] = fma(lo, s4, b4);
    dst4[1] = fma(hi, s4, b4);
}

static inline half4 moes_q6_unpack4(uint w, half scale, half bias) {
#pragma clang fp reassociate(off) contract(off)
    const half2 s2 = half2(scale);
    const half2 b2 = half2(bias);
    const half2 q02 =
        as_type<half2>(((w & 0x3fu) | ((w << 4u) & 0x003f0000u)) | 0x64006400u) - half2(1024.0h);
    const half2 q13 =
        as_type<half2>((((w >> 4u) & 0xfcu) | (w & 0x00fc0000u)) | 0x5c005c00u) - half2(256.0h);
    const half2 v02 = fma(q02, s2, b2);
    const half2 v13 = fma(q13, s2, b2);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

static inline short2 moes_w4a8_coord(ushort lane) {
    const short qid = short(lane >> 2u);
    return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1u) & 3u));
}

template <uint BN = MOES_TENSOR_COLS, typename AccT>
static inline void moes_coop_store_w2(thread AccT& acc,
                                      device float* out,
                                      device const float* grouped_weights,
                                      uint row_start,
                                      uint row_count,
                                      uint col_base,
                                      uint out_features) {
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx = acc.get_multidimensional_index(i);
        const uint r_local = uint(idx[1]);
        if (r_local < row_count) {
            acc[i] *= grouped_weights[row_start + r_local];
        }
    }
    const uint tile_cols = min(BN, out_features - col_base);
    auto tile = tensor(out + ulong(row_start) * ulong(out_features) + ulong(col_base),
                       dextents<int32_t, 2>((int)tile_cols, (int)row_count),
                       array<int, 2>({1, (int)out_features}));
    acc.store(tile);
}

template <uint BN = MOES_TENSOR_COLS, typename AccT>
static inline void moes_coop_store_w2(thread AccT& acc,
                                      device bfloat* out,
                                      device const float* grouped_weights,
                                      uint row_start,
                                      uint row_count,
                                      uint col_base,
                                      uint out_features) {
    #pragma unroll
    for (ushort i = 0; i + 3 < acc.get_capacity(); i += 4) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx0 = acc.get_multidimensional_index(i);
        const uint r_local = uint(idx0[1]);
        const uint c0 = col_base + uint(idx0[0]);
        if (r_local < row_count) {
            const uint gp = row_start + r_local;
            const float rw = grouped_weights[gp];
            if (((out_features & 3u) == 0u) && (c0 + 3u < out_features)) {
                *reinterpret_cast<device bfloat4*>(out + ulong(gp) * ulong(out_features) + ulong(c0)) =
                    bfloat4(
                        bfloat(acc[i + 0] * rw),
                        bfloat(acc[i + 1] * rw),
                        bfloat(acc[i + 2] * rw),
                        bfloat(acc[i + 3] * rw));
            } else {
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    if (c0 + uint(j) < out_features) {
                        out[ulong(gp) * ulong(out_features) + ulong(c0 + uint(j))] =
                            bfloat(acc[i + j] * rw);
                    }
                }
            }
        }
    }
}

static inline void moes_sg_store_w2_vec4(device float* dst, float4 v) {
    *reinterpret_cast<device float4*>(dst) = v;
}

static inline void moes_sg_store_w2_vec4(device bfloat* dst, float4 v) {
    *reinterpret_cast<device bfloat4*>(dst) =
        bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

// ---------------------------------------------------------------------------
// 1. Generic FP16-activation TG-staged TensorOps (`Q5G64`, `Q6G64`, `Q8G64`, `BF16`)
// ---------------------------------------------------------------------------

template <uint FMT, uint BM, bool IS_W13, typename OutT>
static inline void moes_gemm_tensor_impl(device const half* act_grouped,
                                         device const uchar* gate_packed,
                                         device const uchar* gate_scales,
                                         device const uchar* gate_biases,
                                         device const uchar* up_packed,
                                         device const uchar* up_scales,
                                         device const uchar* up_biases,
                                         device const uchar* gate_bf16,
                                         device const uchar* up_bf16,
                                         device const uint4* tile_descs,
                                         device const float* grouped_weights,
                                         device OutT* out,
                                         constant MoeSplitTensorExecParams& p,
                                         threadgroup half* wgt,
                                         uint3 grid,
                                         uint3 tid) {
    const uint4 desc_row = tile_descs[grid.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint col_base = grid.x * MOES_TENSOR_COLS;
    if (col_base >= out_features || row_count == 0u) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(MOES_TENSOR_COLS),
        static_cast<int>(MOES_TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(MOES_TENSOR_COLS),
        static_cast<int>(MOES_TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;

    const int act_m_ext = static_cast<int>(BM);
    device half* x_tile =
        const_cast<device half*>(act_grouped) + ulong(row_start) * ulong(in_features);
    auto left_init = tensor(x_tile,
                            dextents<int32_t, 2>((int)MOES_TENSOR_K, act_m_ext),
                            array<int, 2>({1, (int)in_features}));
    auto right_init = tensor(wgt,
                             dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)MOES_TENSOR_COLS),
                             array<int, 2>({1, (int)MOES_TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left_init), decltype(right_init), float>();

    const uint c = tid.x >> 1u;
    const uint half_idx = tid.x & 1u;
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const uint clamped_col = valid_col ? col : (out_features - 1u);
    const bool is_up = IS_W13 && ((clamped_col & 1u) != 0u);
    const ulong logical_rows = IS_W13 ? ulong(p.intermediate_size) : ulong(p.hidden_size);
    const ulong logical_col = IS_W13 ? ulong(clamped_col >> 1u) : ulong(clamped_col);
    const ulong full_row_idx = ulong(eid) * logical_rows + logical_col;
    threadgroup half* row_dst = wgt + c * MOES_TENSOR_K + half_idx * 32u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(row_dst);

    if constexpr (FMT == MOES_TFMT_BF16) {
        device const uchar* bf16_src = is_up ? up_bf16 : gate_bf16;
        device const uchar* w_row_base = bf16_src + full_row_idx * ulong(in_features) * 2ul;
        const bool aligned_k = ((in_features & 63u) == 0u);
        for (uint k0 = 0u; k0 < in_features; k0 += MOES_TENSOR_K) {
            const uint k_lane_base = k0 + half_idx * 32u;
            if (valid_col && (aligned_k || (k_lane_base + 31u) < in_features)) {
                device const uchar* wp = w_row_base + ulong(k_lane_base) * 2ul;
                #pragma unroll
                for (uint e = 0u; e < 8u; ++e) {
                    const ushort4 wb = moes_u8_u16x4(wp + ulong(e) * 8ul);
                    const float4 wf = as_type<float4>(uint4(wb) << 16u);
                    dst4[e] = half4(clamp(wf, float4(-65504.0f), float4(65504.0f)));
                }
            } else if (valid_col) {
                for (uint e = 0u; e < 32u; ++e) {
                    const uint ki = k_lane_base + e;
                    row_dst[e] = (ki < in_features)
                        ? half(clamp(moes_bf16_to_f32(moes_u8_u16(w_row_base + ulong(ki) * 2ul)), -65504.0f, 65504.0f))
                        : half(0.0h);
                }
            } else {
                #pragma unroll
                for (uint e = 0u; e < 8u; ++e) {
                    dst4[e] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_rem = min(MOES_TENSOR_K, in_features - k0);
            auto lop = tensor(x_tile + ulong(k0),
                              dextents<int32_t, 2>((int)k_rem, act_m_ext),
                              array<int, 2>({1, (int)in_features}));
            auto rop = tensor(wgt,
                              dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)MOES_TENSOR_COLS),
                              array<int, 2>({1, (int)MOES_TENSOR_K}));
            if (k0 == 0u) {
                op_set.run(lop, rop, acc);
            } else {
                op.run(lop, rop, acc);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const uchar* packed_src = is_up ? up_packed : gate_packed;
        device const uchar* scales_src = is_up ? up_scales : gate_scales;
        device const uchar* biases_src = is_up ? up_biases : gate_biases;
        const uint groups_per_row = in_features >> 6u;
        constexpr uint WORDS_PER_GROUP = (FMT == MOES_TFMT_Q4) ? 8u
                                       : (FMT == MOES_TFMT_Q5) ? 10u
                                       : (FMT == MOES_TFMT_Q6) ? 12u
                                                               : 16u;
        constexpr uint HALF_BYTES = (WORDS_PER_GROUP >> 1u) * 4u;
        constexpr ulong GROUP_BYTES = ulong(WORDS_PER_GROUP) * 4ul;
        const ulong bytes_per_row = ulong(groups_per_row) * GROUP_BYTES;
        const ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
        device const uchar* w_base = packed_src + full_row_idx * bytes_per_row + ulong(half_idx * HALF_BYTES);
        device const uchar* s_base = scales_src + full_row_idx * sb_bytes_per_row;
        device const uchar* b_base = biases_src + full_row_idx * sb_bytes_per_row;

        for (uint g = 0u; g < groups_per_row; ++g) {
            if (valid_col) {
                const ulong gb = ulong(g) * 2ul;
                const half scale = half(moes_bf16_to_f32(moes_u8_u16(s_base + gb)));
                const half bias = half(moes_bf16_to_f32(moes_u8_u16(b_base + gb)));
                device const uchar* wp = w_base + ulong(g) * GROUP_BYTES;
                if constexpr (FMT == MOES_TFMT_Q4) {
                    const uint4 qw = moes_u8_u32x4(wp);
                    moes_dequant8_h2(qw.x, scale, bias, row_dst + 0u);
                    moes_dequant8_h2(qw.y, scale, bias, row_dst + 8u);
                    moes_dequant8_h2(qw.z, scale, bias, row_dst + 16u);
                    moes_dequant8_h2(qw.w, scale, bias, row_dst + 24u);
                } else if constexpr (FMT == MOES_TFMT_Q5) {
                    const uint u0 = moes_u8_u32(wp + 0ul);
                    const uint u1 = moes_u8_u32(wp + 4ul);
                    const uint u2 = moes_u8_u32(wp + 8ul);
                    const uint u3 = moes_u8_u32(wp + 12ul);
                    const uint u4 = moes_u8_u32(wp + 16ul);
                    const half4 s4 = half4(scale);
                    const half4 b4 = half4(bias);
                    moes_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), s4, b4, dst4 + 0u);
                    moes_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, s4, b4, dst4 + 2u);
                    moes_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, s4, b4, dst4 + 4u);
                    moes_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, s4, b4, dst4 + 6u);
                } else if constexpr (FMT == MOES_TFMT_Q6) {
                    #pragma unroll
                    for (uint sub = 0u; sub < 2u; ++sub) {
                        const ulong sb = ulong(sub) * 12ul;
                        const uint u0 = moes_u8_u32(wp + sb + 0ul);
                        const uint u1 = moes_u8_u32(wp + sb + 4ul);
                        const uint u2 = moes_u8_u32(wp + sb + 8ul);
                        dst4[sub * 4u + 0u] = moes_q6_unpack4(u0, scale, bias);
                        dst4[sub * 4u + 1u] = moes_q6_unpack4((u0 >> 24u) | (u1 << 8u), scale, bias);
                        dst4[sub * 4u + 2u] = moes_q6_unpack4((u1 >> 16u) | (u2 << 16u), scale, bias);
                        dst4[sub * 4u + 3u] = moes_q6_unpack4(u2 >> 8u, scale, bias);
                    }
                } else {
                    const uint4 q0 = moes_u8_u32x4(wp);
                    const uint4 q1 = moes_u8_u32x4(wp + 16ul);
                    const half4 s4 = half4(scale);
                    const half4 b4 = half4(bias);
                    dst4[0] = fma(half4(as_type<uchar4>(q0.x)), s4, b4);
                    dst4[1] = fma(half4(as_type<uchar4>(q0.y)), s4, b4);
                    dst4[2] = fma(half4(as_type<uchar4>(q0.z)), s4, b4);
                    dst4[3] = fma(half4(as_type<uchar4>(q0.w)), s4, b4);
                    dst4[4] = fma(half4(as_type<uchar4>(q1.x)), s4, b4);
                    dst4[5] = fma(half4(as_type<uchar4>(q1.y)), s4, b4);
                    dst4[6] = fma(half4(as_type<uchar4>(q1.z)), s4, b4);
                    dst4[7] = fma(half4(as_type<uchar4>(q1.w)), s4, b4);
                }
            } else {
                #pragma unroll
                for (uint e = 0u; e < 8u; ++e) {
                    dst4[e] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto lop = tensor(x_tile + ulong(g * MOES_TENSOR_K),
                              dextents<int32_t, 2>((int)MOES_TENSOR_K, act_m_ext),
                              array<int, 2>({1, (int)in_features}));
            auto rop = tensor(wgt,
                              dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)MOES_TENSOR_COLS),
                              array<int, 2>({1, (int)MOES_TENSOR_K}));
            if (g == 0u) {
                op_set.run(lop, rop, acc);
            } else {
                op.run(lop, rop, acc);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if constexpr (IS_W13) {
        bool reg_paired = ((acc.get_capacity() & 1) == 0);
        #pragma unroll
        for (ushort i = 0; i + 1 < acc.get_capacity(); i += 2) {
            const bool v0 = acc.is_valid_element(i);
            const bool v1 = acc.is_valid_element(i + 1);
            if (v0 != v1) {
                reg_paired = false;
            } else if (v0) {
                auto i0 = acc.get_multidimensional_index(i);
                auto i1 = acc.get_multidimensional_index(i + 1);
                if (i0[1] != i1[1] || ((i0[0] & 1) != 0) || (i1[0] != i0[0] + 1)) {
                    reg_paired = false;
                }
            }
        }
        if (reg_paired) {
            #pragma unroll
            for (ushort i = 0; i + 1 < acc.get_capacity(); i += 2) {
                if (!acc.is_valid_element(i)) {
                    continue;
                }
                auto idx0 = acc.get_multidimensional_index(i);
                const uint r_local = uint(idx0[1]);
                const uint c0 = col_base + uint(idx0[0]);
                if (r_local < row_count && c0 < out_features) {
                    const float act = moes_eval_pair(
                        acc[i], acc[i + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    const uint gp = row_start + r_local;
                    out[ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u)] =
                        OutT(half(clamp(act, -65504.0f, 65504.0f)));
                }
            }
        } else {
            threadgroup float* epi = reinterpret_cast<threadgroup float*>(wgt);
            constexpr uint PASSES = (BM + 31u) / 32u;
            #pragma unroll
            for (uint pass = 0u; pass < PASSES; ++pass) {
                const uint r_lo = pass * 32u;
                const uint r_hi = min(r_lo + 32u, BM);
                #pragma unroll
                for (ushort i = 0; i < acc.get_capacity(); ++i) {
                    if (!acc.is_valid_element(i)) {
                        continue;
                    }
                    auto idx = acc.get_multidimensional_index(i);
                    const uint r_local = uint(idx[1]);
                    if (r_local >= r_lo && r_local < r_hi) {
                        epi[(r_local - r_lo) * MOES_TENSOR_COLS + uint(idx[0])] = acc[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint pairs = (r_hi - r_lo) * (MOES_TENSOR_COLS >> 1u);
                for (uint pi = tid.x; pi < pairs; pi += 128u) {
                    const uint r_local = r_lo + (pi >> 5u);
                    const uint pair_c = pi & 31u;
                    const uint c0 = col_base + pair_c * 2u;
                    if (r_local < row_count && c0 < out_features) {
                        const uint base = (r_local - r_lo) * MOES_TENSOR_COLS + pair_c * 2u;
                        const float act = moes_eval_pair(
                            epi[base], epi[base + 1u], p.act_kind, p.gate_softcap, p.up_softcap);
                        const uint gp = row_start + r_local;
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u)] =
                            OutT(half(clamp(act, -65504.0f, 65504.0f)));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        moes_coop_store_w2<MOES_TENSOR_COLS>(
            acc, out, grouped_weights, row_start, row_count, col_base, out_features);
    }
}

// ---------------------------------------------------------------------------
// 2. Fast Q4G64 FP16-activation Double-Buffered Coop (`BM = 128, 64`)
// ---------------------------------------------------------------------------

template <uint BM, bool IS_W13, typename OutT, uint BN = MOES_TENSOR_COLS>
static inline void moes_gemm_q4_tensor_coop_impl(device const half* act_grouped,
                                                 device const uchar* gate_packed,
                                                 device const uchar* gate_scales,
                                                 device const uchar* gate_biases,
                                                 device const uchar* up_packed,
                                                 device const uchar* up_scales,
                                                 device const uchar* up_biases,
                                                 device const uint4* tile_descs,
                                                 device const float* grouped_weights,
                                                 device OutT* out,
                                                 constant MoeSplitTensorExecParams& p,
                                                 threadgroup half* wgt,
                                                 uint3 grid,
                                                 uint3 tid) {
    const uint4 desc_row = tile_descs[grid.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint col_base = grid.x * BN;
    if (col_base >= out_features || row_count == 0u) {
        return;
    }

    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(BN),
        static_cast<int>(MOES_TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(BN),
        static_cast<int>(MOES_TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;
    matmul2d<descriptor, execution_simdgroups<4>> op;

    device half* x_tile =
        const_cast<device half*>(act_grouped) + ulong(row_start) * ulong(in_features);
    auto left_init = tensor(x_tile,
                            dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)BM),
                            array<int, 2>({1, (int)in_features}));
    auto right_init = tensor(wgt,
                             dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)BN),
                             array<int, 2>({1, (int)MOES_TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left_init), decltype(right_init), float>();

    const uint c = (BN == 64u) ? (tid.x >> 1u) : (tid.x >> 2u);
    const uint sub = (BN == 64u) ? (tid.x & 1u) : (tid.x & 3u);
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const uint clamped_col = valid_col ? col : (out_features - 1u);
    const bool is_up = IS_W13 && ((clamped_col & 1u) != 0u);
    const ulong logical_rows = IS_W13 ? ulong(p.intermediate_size) : ulong(p.hidden_size);
    const ulong logical_col = IS_W13 ? ulong(clamped_col >> 1u) : ulong(clamped_col);
    const ulong full_row_idx = ulong(eid) * logical_rows + logical_col;
    const uint stage_stride = BN * MOES_TENSOR_K;
    const uint lane_w_off = c * MOES_TENSOR_K + ((BN == 64u) ? (sub * 32u) : (sub * 16u));

    const uint groups_per_row = in_features >> 6u;
    if (groups_per_row == 0u) {
        return;
    }
    const ulong bytes_per_row = ulong(groups_per_row) * 32ul;
    const ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    device const uchar* packed_src = is_up ? up_packed : gate_packed;
    device const uchar* scales_src = is_up ? up_scales : gate_scales;
    device const uchar* biases_src = is_up ? up_biases : gate_biases;
    device const uchar* w_base =
        packed_src + full_row_idx * bytes_per_row + ulong((BN == 64u) ? (sub * 16u) : (sub * 8u));
    device const uchar* s_base = scales_src + full_row_idx * sb_bytes_per_row;
    device const uchar* b_base = biases_src + full_row_idx * sb_bytes_per_row;

    ushort4 s_q4 = ushort4(0u);
    ushort4 b_q4 = ushort4(0u);
    ushort s_u16 = ushort(0u);
    ushort b_u16 = ushort(0u);
    uint4 qw4 = uint4(0u);
    uint2 qw2 = uint2(0u);
    if (valid_col) {
        if (groups_per_row >= 4u) {
            s_q4 = moes_u8_u16x4(s_base);
            b_q4 = moes_u8_u16x4(b_base);
            s_u16 = s_q4.x;
            b_u16 = b_q4.x;
        } else {
            s_u16 = moes_u8_u16(s_base);
            b_u16 = moes_u8_u16(b_base);
        }
        if constexpr (BN == 64u) {
            qw4 = moes_u8_u32x4(w_base);
        } else {
            qw2 = moes_u8_u32x2(w_base);
        }
    }

    for (uint g = 0u; g < groups_per_row; ++g) {
        threadgroup half* cur_stage = wgt + (g & 1u) * stage_stride;
        threadgroup half* r_dst = cur_stage + lane_w_off;
        if (valid_col) {
            const half scale = half(moes_bf16_to_f32(s_u16));
            const half bias = half(moes_bf16_to_f32(b_u16));
            if constexpr (BN == 64u) {
                moes_dequant8_h2(qw4.x, scale, bias, r_dst + 0u);
                moes_dequant8_h2(qw4.y, scale, bias, r_dst + 8u);
                moes_dequant8_h2(qw4.z, scale, bias, r_dst + 16u);
                moes_dequant8_h2(qw4.w, scale, bias, r_dst + 24u);
            } else {
                moes_dequant8_h2(qw2.x, scale, bias, r_dst + 0u);
                moes_dequant8_h2(qw2.y, scale, bias, r_dst + 8u);
            }
        } else {
            threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(r_dst);
            constexpr uint Z_COUNT = (BN == 64u) ? 8u : 4u;
            #pragma unroll
            for (uint e = 0u; e < Z_COUNT; ++e) {
                d4[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (valid_col && gn < groups_per_row) {
            const uint rem4 = gn & 3u;
            if (rem4 == 0u) {
                if (gn + 3u < groups_per_row) {
                    s_q4 = moes_u8_u16x4(s_base + ulong(gn) * 2ul);
                    b_q4 = moes_u8_u16x4(b_base + ulong(gn) * 2ul);
                    s_u16 = s_q4.x;
                    b_u16 = b_q4.x;
                } else {
                    s_u16 = moes_u8_u16(s_base + ulong(gn) * 2ul);
                    b_u16 = moes_u8_u16(b_base + ulong(gn) * 2ul);
                }
            } else if (gn - rem4 + 3u < groups_per_row) {
                s_u16 = (rem4 == 1u) ? s_q4.y : ((rem4 == 2u) ? s_q4.z : s_q4.w);
                b_u16 = (rem4 == 1u) ? b_q4.y : ((rem4 == 2u) ? b_q4.z : b_q4.w);
            } else {
                s_u16 = moes_u8_u16(s_base + ulong(gn) * 2ul);
                b_u16 = moes_u8_u16(b_base + ulong(gn) * 2ul);
            }
            if constexpr (BN == 64u) {
                qw4 = moes_u8_u32x4(w_base + ulong(gn) * 32ul);
            } else {
                qw2 = moes_u8_u32x2(w_base + ulong(gn) * 32ul);
            }
        }

        auto lop = tensor(x_tile + ulong(g * MOES_TENSOR_K),
                          dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)BM),
                          array<int, 2>({1, (int)in_features}));
        auto rop = tensor(cur_stage,
                          dextents<int32_t, 2>((int)MOES_TENSOR_K, (int)BN),
                          array<int, 2>({1, (int)MOES_TENSOR_K}));
        if (g == 0u) {
            op_set.run(lop, rop, acc);
        } else {
            op.run(lop, rop, acc);
        }
    }

    if constexpr (IS_W13) {
        #pragma unroll
        for (ushort i = 0; i + 3 < acc.get_capacity(); i += 4) {
            if (!acc.is_valid_element(i)) {
                continue;
            }
            auto idx0 = acc.get_multidimensional_index(i);
            const uint r_local = uint(idx0[1]);
            const uint c0 = col_base + uint(idx0[0]);
            if (r_local < row_count) {
                const uint gp = row_start + r_local;
                if (c0 + 3u < out_features) {
                    const float a0 = moes_eval_pair(
                        acc[i + 0], acc[i + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    const float a1 = moes_eval_pair(
                        acc[i + 2], acc[i + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                    const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u);
                    *reinterpret_cast<device packed_half2*>(out + dst_off) = half2(
                        half(clamp(a0, -65504.0f, 65504.0f)),
                        half(clamp(a1, -65504.0f, 65504.0f)));
                } else if (c0 + 1u < out_features) {
                    const float a0 = moes_eval_pair(
                        acc[i + 0], acc[i + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    out[ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u)] =
                        OutT(half(clamp(a0, -65504.0f, 65504.0f)));
                }
            }
        }
    } else {
        moes_coop_store_w2<BN>(
            acc, out, grouped_weights, row_start, row_count, col_base, out_features);
    }
}

// ---------------------------------------------------------------------------
// 3. Zero-SRAM `execution_simdgroup` Q4G64 FP16 (`BM = 32, 16`, grouped & indexed)
// ---------------------------------------------------------------------------

template <uint BM, bool IS_W13, typename OutT, bool IS_INDEXED = false>
static inline void moes_gemm_q4_tensor_sg_impl(device const half* act_grouped,
                                               device const uchar* gate_packed,
                                               device const uchar* gate_scales,
                                               device const uchar* gate_biases,
                                               device const uchar* up_packed,
                                               device const uchar* up_scales,
                                               device const uchar* up_biases,
                                               device const uint4* tile_descs,
                                               device const float* grouped_weights,
                                               device OutT* out,
                                               constant MoeSplitTensorExecParams& p,
                                               uint2 tgpig,
                                               ushort lane,
                                               ushort sg,
                                               ushort tg_threads,
                                               device const uint* grouped_tokens = nullptr) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint4 desc_row = tile_descs[tgpig.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint sg_n_count = (BM == 32u) ? 2u : max(2u, uint(tg_threads) >> 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = (BM == 32u) ? uint(sg & 1u) : 0u;
    const uint sg_n = (BM == 32u) ? uint(sg >> 1u) : uint(sg);
    if (sg_n >= sg_n_count || row_count == 0u) {
        return;
    }
    const uint local_row_base = sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    if (local_row_base >= row_count || col_base >= out_features) {
        return;
    }

    const uint groups_per_row = in_features >> 6u;
    const uint k_groups = groups_per_row;
    const ulong bytes_per_row = ulong(groups_per_row) * 32ul;
    const ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M,
        FRAG_N,
        FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const ulong logical_rows = IS_W13 ? ulong(p.intermediate_size) : ulong(p.hidden_size);
    const ulong expert_row_base = ulong(eid) * logical_rows;
    device const uchar* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        const bool is_up_q = IS_W13 && ((n_q & 1u) != 0u);
        const ulong lcol_q = IS_W13 ? ulong(n_q >> 1u) : ulong(n_q);
        device const uchar* psrc = is_up_q ? up_packed : gate_packed;
        w_ptr[q] = psrc + (expert_row_base + lcol_q) * bytes_per_row + ulong(cx * 8u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const uint n_lane = valid_col_lane ? col_lane : (out_features - 1u);
    const bool is_up_lane = IS_W13 && ((n_lane & 1u) != 0u);
    const ulong lcol_lane = IS_W13 ? ulong(n_lane >> 1u) : ulong(n_lane);
    const ulong sb_off = (expert_row_base + lcol_lane) * sb_bytes_per_row;
    device const uchar* s_lane_ptr = (is_up_lane ? up_scales : gate_scales) + sb_off;
    device const uchar* b_lane_ptr = (is_up_lane ? up_biases : gate_biases) + sb_off;

    const bool has_r1 = (local_row_base + 8u < row_count);
    const uint r0 = min(local_row_base + cy, row_count - 1u);
    const uint r1 = min(local_row_base + cy + 8u, row_count - 1u);
    const uint src_r0 = IS_INDEXED ? grouped_tokens[row_start + r0] : (row_start + r0);
    const uint src_r1 = IS_INDEXED ? grouped_tokens[row_start + r1] : (row_start + r1);
    device const half* a_ptr0 =
        act_grouped + ulong(src_r0) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 =
        act_grouped + ulong(src_r1) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] = 0.0f;
    }

    #define MOES_SG_STEP_ONE(A_BASE, T_IDX, W0_H16, W1_H16, W2_H16, W3_H16, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        { \
            const half4 db0 = moes_dequant4_h((W0_H16), (SC0), (BI0)); \
            const half4 db1 = moes_dequant4_h((W1_H16), (SC1), (BI1)); \
            const half4 db2 = moes_dequant4_h((W2_H16), (SC2), (BI2)); \
            const half4 db3 = moes_dequant4_h((W3_H16), (SC3), (BI3)); \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w; \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w; \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w; \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w; \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u); \
            const half4 a0 = *reinterpret_cast<device const half4*>(a_ptr0 + a_off); \
            const half4 a1 = has_r1 ? *reinterpret_cast<device const half4*>(a_ptr1 + a_off) : half4(0.0h); \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w; \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w; \
            op.run(ct_a, ct_b, acc); \
        }

    uint g = 0u;
    for (; g + 1u < k_groups; g += 2u) {
        ushort2 s_pair = ushort2(0u);
        ushort2 b_pair = ushort2(0u);
        if (valid_col_lane) {
            s_pair = moes_u8_u16x2(s_lane_ptr + ulong(g) * 2ul);
            b_pair = moes_u8_u16x2(b_lane_ptr + ulong(g) * 2ul);
        }
        const uint sb_a = uint(s_pair.x) | (uint(b_pair.x) << 16u);
        const uint sb_b = uint(s_pair.y) | (uint(b_pair.y) << 16u);

        const ulong w_off_a = ulong(g) * 32ul;
        const ulong w_off_b = ulong(g + 1u) * 32ul;
        const uint2 wa0 = moes_u8_u32x2(w_ptr[0] + w_off_a);
        const uint2 wa1 = moes_u8_u32x2(w_ptr[1] + w_off_a);
        const uint2 wa2 = moes_u8_u32x2(w_ptr[2] + w_off_a);
        const uint2 wa3 = moes_u8_u32x2(w_ptr[3] + w_off_a);
        const uint2 wb0 = moes_u8_u32x2(w_ptr[0] + w_off_b);
        const uint2 wb1 = moes_u8_u32x2(w_ptr[1] + w_off_b);
        const uint2 wb2 = moes_u8_u32x2(w_ptr[2] + w_off_b);
        const uint2 wb3 = moes_u8_u32x2(w_ptr[3] + w_off_b);

        {
            const uint sba0 = simd_shuffle(sb_a, ushort(cy));
            const uint sba1 = simd_shuffle(sb_a, ushort(cy + 8u));
            const uint sba2 = simd_shuffle(sb_a, ushort(cy + 16u));
            const uint sba3 = simd_shuffle(sb_a, ushort(cy + 24u));
            const half2 sca0 = half2(half(as_type<float>(sba0 << 16u)));
            const half2 bia0 = half2(half(as_type<float>(sba0 & 0xffff0000u)));
            const half2 sca1 = half2(half(as_type<float>(sba1 << 16u)));
            const half2 bia1 = half2(half(as_type<float>(sba1 & 0xffff0000u)));
            const half2 sca2 = half2(half(as_type<float>(sba2 << 16u)));
            const half2 bia2 = half2(half(as_type<float>(sba2 & 0xffff0000u)));
            const half2 sca3 = half2(half(as_type<float>(sba3 << 16u)));
            const half2 bia3 = half2(half(as_type<float>(sba3 & 0xffff0000u)));
            const ulong a_base = ulong(g * 64u);
            MOES_SG_STEP_ONE(a_base, 0u, wa0.x & 0xffffu, wa1.x & 0xffffu, wa2.x & 0xffffu, wa3.x & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            MOES_SG_STEP_ONE(a_base, 1u, wa0.x >> 16u,    wa1.x >> 16u,    wa2.x >> 16u,    wa3.x >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            MOES_SG_STEP_ONE(a_base, 2u, wa0.y & 0xffffu, wa1.y & 0xffffu, wa2.y & 0xffffu, wa3.y & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            MOES_SG_STEP_ONE(a_base, 3u, wa0.y >> 16u,    wa1.y >> 16u,    wa2.y >> 16u,    wa3.y >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
        }
        {
            const uint sbb0 = simd_shuffle(sb_b, ushort(cy));
            const uint sbb1 = simd_shuffle(sb_b, ushort(cy + 8u));
            const uint sbb2 = simd_shuffle(sb_b, ushort(cy + 16u));
            const uint sbb3 = simd_shuffle(sb_b, ushort(cy + 24u));
            const half2 scb0 = half2(half(as_type<float>(sbb0 << 16u)));
            const half2 bib0 = half2(half(as_type<float>(sbb0 & 0xffff0000u)));
            const half2 scb1 = half2(half(as_type<float>(sbb1 << 16u)));
            const half2 bib1 = half2(half(as_type<float>(sbb1 & 0xffff0000u)));
            const half2 scb2 = half2(half(as_type<float>(sbb2 << 16u)));
            const half2 bib2 = half2(half(as_type<float>(sbb2 & 0xffff0000u)));
            const half2 scb3 = half2(half(as_type<float>(sbb3 << 16u)));
            const half2 bib3 = half2(half(as_type<float>(sbb3 & 0xffff0000u)));
            const ulong a_base = ulong((g + 1u) * 64u);
            MOES_SG_STEP_ONE(a_base, 0u, wb0.x & 0xffffu, wb1.x & 0xffffu, wb2.x & 0xffffu, wb3.x & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            MOES_SG_STEP_ONE(a_base, 1u, wb0.x >> 16u,    wb1.x >> 16u,    wb2.x >> 16u,    wb3.x >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            MOES_SG_STEP_ONE(a_base, 2u, wb0.y & 0xffffu, wb1.y & 0xffffu, wb2.y & 0xffffu, wb3.y & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            MOES_SG_STEP_ONE(a_base, 3u, wb0.y >> 16u,    wb1.y >> 16u,    wb2.y >> 16u,    wb3.y >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
        }
    }
    if (g < k_groups) {
        const ushort s_u16 = valid_col_lane ? moes_u8_u16(s_lane_ptr + ulong(g) * 2ul) : ushort(0u);
        const ushort b_u16 = valid_col_lane ? moes_u8_u16(b_lane_ptr + ulong(g) * 2ul) : ushort(0u);
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));
        const ulong w_off = ulong(g) * 32ul;
        const uint2 wv0 = moes_u8_u32x2(w_ptr[0] + w_off);
        const uint2 wv1 = moes_u8_u32x2(w_ptr[1] + w_off);
        const uint2 wv2 = moes_u8_u32x2(w_ptr[2] + w_off);
        const uint2 wv3 = moes_u8_u32x2(w_ptr[3] + w_off);
        const ulong a_base = ulong(g * 64u);
        MOES_SG_STEP_ONE(a_base, 0u, wv0.x & 0xffffu, wv1.x & 0xffffu, wv2.x & 0xffffu, wv3.x & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOES_SG_STEP_ONE(a_base, 1u, wv0.x >> 16u,    wv1.x >> 16u,    wv2.x >> 16u,    wv3.x >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOES_SG_STEP_ONE(a_base, 2u, wv0.y & 0xffffu, wv1.y & 0xffffu, wv2.y & 0xffffu, wv3.y & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOES_SG_STEP_ONE(a_base, 3u, wv0.y >> 16u,    wv1.y >> 16u,    wv2.y >> 16u,    wv3.y >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef MOES_SG_STEP_ONE

    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint r_local = local_row_base + r * 8u + cy;
        if (r_local >= row_count) {
            continue;
        }
        const uint gp = row_start + r_local;
        if constexpr (IS_W13) {
            #pragma unroll
            for (uint half_n = 0u; half_n < 2u; ++half_n) {
                const uint n0 = col_base + cx * 4u + half_n * 16u;
                const int e0 = int(half_n * 8u + r * 4u);
                if (n0 + 3u < out_features) {
                    const float a0 = moes_eval_pair(
                        acc[e0 + 0], acc[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    const float a1 = moes_eval_pair(
                        acc[e0 + 2], acc[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                    const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u);
                    *reinterpret_cast<device packed_half2*>(out + dst_off) = half2(
                        half(clamp(a0, -65504.0f, 65504.0f)),
                        half(clamp(a1, -65504.0f, 65504.0f)));
                } else {
                    if (n0 + 1u < out_features) {
                        const float a0 = moes_eval_pair(
                            acc[e0 + 0], acc[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] =
                            OutT(half(clamp(a0, -65504.0f, 65504.0f)));
                    }
                    if (n0 + 3u < out_features) {
                        const float a1 = moes_eval_pair(
                            acc[e0 + 2], acc[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong((n0 >> 1u) + 1u)] =
                            OutT(half(clamp(a1, -65504.0f, 65504.0f)));
                    }
                }
            }
        } else {
            const float rw = grouped_weights[gp];
            #pragma unroll
            for (uint half_n = 0u; half_n < 2u; ++half_n) {
                const uint n0 = col_base + cx * 4u + half_n * 16u;
                const int e0 = int(half_n * 8u + r * 4u);
                if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
                    device OutT* dst = out + ulong(gp) * ulong(out_features) + ulong(n0);
                    moes_sg_store_w2_vec4(
                        dst, float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]) * rw);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if (n0 + j < out_features) {
                            out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] =
                                OutT(acc[e0 + int(j)] * rw);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-SRAM W4A8 (`int8 x int8 -> int32`) Q4G64 Grouped MoE GEMM
// ---------------------------------------------------------------------------

template <bool ACT_TWO_HF, bool PIPE_2G, bool IS_W13>
static inline void moes_gemm_q4_w4a8_tensor_sg_body(device const char* act_codes,
                                                    device const float2* act_scales,
                                                    device const uchar* gate_packed,
                                                    device const uchar* gate_scales,
                                                    device const uchar* gate_biases,
                                                    device const uchar* up_packed,
                                                    device const uchar* up_scales,
                                                    device const uchar* up_biases,
                                                    device const uint* grouped_tokens,
                                                    device const float* grouped_weights,
                                                    device bfloat* out,
                                                    constant MoeSplitTensorExecParams& p,
                                                    uint eid,
                                                    uint row_start,
                                                    uint row_count,
                                                    uint out_features,
                                                    uint in_features,
                                                    uint storage_rows,
                                                    uint local_row_base,
                                                    uint col_base,
                                                    ushort lane) {
    const uint groups_per_row = in_features >> 6u;
    const uint k_groups = groups_per_row;
    const ulong bytes_per_row = ulong(groups_per_row) * 32ul;
    const ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    const short2 coord = moes_w4a8_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        MOES_W4A8_FRAG_M,
        MOES_W4A8_FRAG_N,
        MOES_W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        MOES_W4A8_FRAG_M,
        MOES_W4A8_FRAG_N,
        MOES_W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float cf0[MOES_W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < MOES_W4A8_ELEMENTS; ++e) {
        cf0[e] = 0.0f;
    }

    const ulong logical_rows = IS_W13 ? ulong(p.intermediate_size) : ulong(p.hidden_size);
    const ulong expert_row_base = ulong(eid) * logical_rows;
    device const uchar* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        const bool is_up_q = IS_W13 && ((n_q & 1u) != 0u);
        const ulong lcol_q = IS_W13 ? ulong(n_q >> 1u) : ulong(n_q);
        device const uchar* psrc = is_up_q ? up_packed : gate_packed;
        w_ptr[q] = psrc + (expert_row_base + lcol_q) * bytes_per_row + ulong(cx * 8u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const uint n_lane = valid_col_lane ? col_lane : (out_features - 1u);
    const bool is_up_lane = IS_W13 && ((n_lane & 1u) != 0u);
    const ulong lcol_lane = IS_W13 ? ulong(n_lane >> 1u) : ulong(n_lane);
    const ulong sb_off = (expert_row_base + lcol_lane) * sb_bytes_per_row;
    device const uchar* s_lane_ptr = (is_up_lane ? up_scales : gate_scales) + sb_off;
    device const uchar* b_lane_ptr = (is_up_lane ? up_biases : gate_biases) + sb_off;

    const uint gp00 = row_start + min(local_row_base + cy, row_count - 1u);
    const uint gp01 = row_start + min(local_row_base + cy + 8u, row_count - 1u);
    const uint m00 = IS_W13 ? grouped_tokens[gp00] : gp00;
    const uint m01 = IS_W13 ? grouped_tokens[gp01] : gp01;
    device const char* a_ptr00 = act_codes + ulong(m00) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr01 = act_codes + ulong(m01) * ulong(in_features) + ulong(cx * 16u);

    #define MOES_W4A8_STORE_HF(ROW_OFF, CF_ARR) \
        { \
            _Pragma("unroll") \
            for (int r = 0; r < 2; ++r) { \
                const uint r_local = local_row_base + (ROW_OFF) + uint(r * 8) + cy; \
                if (r_local >= row_count) { \
                    continue; \
                } \
                const uint gp = row_start + r_local; \
                if constexpr (IS_W13) { \
                    _Pragma("unroll") \
                    for (int half_n = 0; half_n < 2; ++half_n) { \
                        const uint n0 = col_base + uint(coord.x) + uint(half_n * 16); \
                        const int e0 = half_n * 8 + r * 4; \
                        if (n0 + 3u < out_features) { \
                            const float a0 = moes_eval_pair( \
                                (CF_ARR)[e0 + 0], (CF_ARR)[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap); \
                            const float a1 = moes_eval_pair( \
                                (CF_ARR)[e0 + 2], (CF_ARR)[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap); \
                            const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u); \
                            out[dst_off] = bfloat(a0); \
                            out[dst_off + 1ul] = bfloat(a1); \
                        } else if (n0 + 1u < out_features) { \
                            const float a0 = moes_eval_pair( \
                                (CF_ARR)[e0 + 0], (CF_ARR)[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap); \
                            out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] = bfloat(a0); \
                        } \
                    } \
                } else { \
                    const float rw = grouped_weights[gp]; \
                    _Pragma("unroll") \
                    for (int half_n = 0; half_n < 2; ++half_n) { \
                        const uint n0 = col_base + uint(coord.x) + uint(half_n * 16); \
                        const int e0 = half_n * 8 + r * 4; \
                        if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) { \
                            *reinterpret_cast<device bfloat4*>(out + ulong(gp) * ulong(out_features) + ulong(n0)) = \
                                bfloat4( \
                                    bfloat((CF_ARR)[e0 + 0] * rw), \
                                    bfloat((CF_ARR)[e0 + 1] * rw), \
                                    bfloat((CF_ARR)[e0 + 2] * rw), \
                                    bfloat((CF_ARR)[e0 + 3] * rw)); \
                        } else { \
                            _Pragma("unroll") \
                            for (uint j = 0u; j < 4u; ++j) { \
                                if (n0 + j < out_features) { \
                                    out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] = \
                                        bfloat((CF_ARR)[e0 + int(j)] * rw); \
                                } \
                            } \
                        } \
                    } \
                } \
            } \
        }

    if constexpr (!ACT_TWO_HF) {
        #define MOES_W4A8_RUN_G1(G_IDX, SB_VAL, WV_ARR) \
            { \
                const ulong a_base = ulong((G_IDX) * 64u); \
                const uint4 qa00 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr00 + a_base)); \
                const uint4 qa01 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr01 + a_base)); \
                const ulong sc_base = ulong((G_IDX)) * ulong(storage_rows); \
                const float2 sa00 = act_scales[sc_base + ulong(m00)]; \
                const float2 sa01 = act_scales[sc_base + ulong(m01)]; \
                _Pragma("unroll") \
                for (uint t = 0u; t < 4u; ++t) { \
                    _Pragma("unroll") \
                    for (int q = 0; q < 4; ++q) { \
                        const uint word = (t < 2u) ? (WV_ARR)[q].x : (WV_ARR)[q].y; \
                        const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu; \
                        const char4 quad = as_type<char4>(bits); \
                        const int base = q * 4; \
                        ct_b[base + 0] = quad.x; \
                        ct_b[base + 1] = quad.y; \
                        ct_b[base + 2] = quad.z; \
                        ct_b[base + 3] = quad.w; \
                    } \
                    const uint u0 = (t == 0u) ? qa00.x : ((t == 1u) ? qa00.y : ((t == 2u) ? qa00.z : qa00.w)); \
                    const uint u1 = (t == 0u) ? qa01.x : ((t == 1u) ? qa01.y : ((t == 2u) ? qa01.z : qa01.w)); \
                    const char4 c0 = as_type<char4>(u0); \
                    const char4 c1 = as_type<char4>(u1); \
                    ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                    ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                    if (t == 0u) { \
                        op_set.run(ct_a, ct_b, acc0); \
                    } else { \
                        op.run(ct_a, ct_b, acc0); \
                    } \
                } \
                float sw[8]; \
                float bw[8]; \
                _Pragma("unroll") \
                for (int j = 0; j < 4; ++j) { \
                    const uint sb0 = simd_shuffle((SB_VAL), ushort(coord.x + j)); \
                    const uint sb1 = simd_shuffle((SB_VAL), ushort(coord.x + 16 + j)); \
                    sw[j] = as_type<float>(sb0 << 16u); \
                    bw[j] = as_type<float>(sb0 & 0xffff0000u); \
                    sw[j + 4] = as_type<float>(sb1 << 16u); \
                    bw[j + 4] = as_type<float>(sb1 & 0xffff0000u); \
                } \
                _Pragma("unroll") \
                for (int e = 0; e < MOES_W4A8_ELEMENTS; ++e) { \
                    const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01; \
                    const int c_idx = (e & 3) + ((e >> 3) << 2); \
                    cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e])); \
                } \
            }

        ushort4 s_cache = ushort4(0u);
        ushort4 b_cache = ushort4(0u);
        uint g = 0u;
        for (; g + 1u < k_groups; g += 2u) {
            if ((g & 3u) == 0u && valid_col_lane) {
                if (g + 3u < k_groups) {
                    s_cache = moes_u8_u16x4(s_lane_ptr + ulong(g) * 2ul);
                    b_cache = moes_u8_u16x4(b_lane_ptr + ulong(g) * 2ul);
                } else {
                    s_cache = ushort4(
                        moes_u8_u16(s_lane_ptr + ulong(g) * 2ul),
                        moes_u8_u16(s_lane_ptr + ulong(g + 1u) * 2ul),
                        (g + 2u < k_groups) ? moes_u8_u16(s_lane_ptr + ulong(g + 2u) * 2ul) : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        moes_u8_u16(b_lane_ptr + ulong(g) * 2ul),
                        moes_u8_u16(b_lane_ptr + ulong(g + 1u) * 2ul),
                        (g + 2u < k_groups) ? moes_u8_u16(b_lane_ptr + ulong(g + 2u) * 2ul) : ushort(0u),
                        ushort(0u));
                }
            }
            const bool hi_pair = ((g & 2u) != 0u);
            const uint sb_a = hi_pair
                ? (uint(s_cache.z) | (uint(b_cache.z) << 16u))
                : (uint(s_cache.x) | (uint(b_cache.x) << 16u));
            const uint sb_b = hi_pair
                ? (uint(s_cache.w) | (uint(b_cache.w) << 16u))
                : (uint(s_cache.y) | (uint(b_cache.y) << 16u));

            uint2 wa[4];
            uint2 wb[4];
            const ulong w_off_a = ulong(g) * 32ul;
            const ulong w_off_b = ulong(g + 1u) * 32ul;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wa[q] = moes_u8_u32x2(w_ptr[q] + w_off_a);
                wb[q] = moes_u8_u32x2(w_ptr[q] + w_off_b);
            }
            MOES_W4A8_RUN_G1(g, sb_a, wa)
            MOES_W4A8_RUN_G1(g + 1u, sb_b, wb)
        }
        if (g < k_groups) {
            const ushort s_u16 = valid_col_lane ? moes_u8_u16(s_lane_ptr + ulong(g) * 2ul) : ushort(0u);
            const ushort b_u16 = valid_col_lane ? moes_u8_u16(b_lane_ptr + ulong(g) * 2ul) : ushort(0u);
            const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);
            uint2 wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = moes_u8_u32x2(w_ptr[q] + ulong(g) * 32ul);
            }
            MOES_W4A8_RUN_G1(g, sb_lane, wv)
        }
        #undef MOES_W4A8_RUN_G1

        MOES_W4A8_STORE_HF(0u, cf0)
        return;
    }

    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    float cf1[MOES_W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < MOES_W4A8_ELEMENTS; ++e) {
        cf1[e] = 0.0f;
    }

    // `ACT_TWO_HF == true` is dispatched only when `local_row_base + 16u < row_count`,
    // keeping `acc1` and `cf1` 100% unconditional inside the K-group loop.
    const uint gp10 = row_start + min(local_row_base + 16u + cy, row_count - 1u);
    const uint gp11 = row_start + min(local_row_base + 24u + cy, row_count - 1u);
    const uint m10 = IS_W13 ? grouped_tokens[gp10] : gp10;
    const uint m11 = IS_W13 ? grouped_tokens[gp11] : gp11;
    device const char* a_ptr10 = act_codes + ulong(m10) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr11 = act_codes + ulong(m11) * ulong(in_features) + ulong(cx * 16u);

    ushort4 s_cache = ushort4(0u);
    ushort4 b_cache = ushort4(0u);
    for (uint g = 0u; g < k_groups; ++g) {
        if ((g & 3u) == 0u && valid_col_lane) {
            if (g + 3u < k_groups) {
                s_cache = moes_u8_u16x4(s_lane_ptr + ulong(g) * 2ul);
                b_cache = moes_u8_u16x4(b_lane_ptr + ulong(g) * 2ul);
            } else {
                s_cache = ushort4(
                    moes_u8_u16(s_lane_ptr + ulong(g) * 2ul),
                    (g + 1u < k_groups) ? moes_u8_u16(s_lane_ptr + ulong(g + 1u) * 2ul) : ushort(0u),
                    (g + 2u < k_groups) ? moes_u8_u16(s_lane_ptr + ulong(g + 2u) * 2ul) : ushort(0u),
                    ushort(0u));
                b_cache = ushort4(
                    moes_u8_u16(b_lane_ptr + ulong(g) * 2ul),
                    (g + 1u < k_groups) ? moes_u8_u16(b_lane_ptr + ulong(g + 1u) * 2ul) : ushort(0u),
                    (g + 2u < k_groups) ? moes_u8_u16(b_lane_ptr + ulong(g + 2u) * 2ul) : ushort(0u),
                    ushort(0u));
            }
        }
        const uint g_mod = g & 3u;
        const ushort s_u16 = (g_mod == 0u) ? s_cache.x : ((g_mod == 1u) ? s_cache.y : ((g_mod == 2u) ? s_cache.z : s_cache.w));
        const ushort b_u16 = (g_mod == 0u) ? b_cache.x : ((g_mod == 1u) ? b_cache.y : ((g_mod == 2u) ? b_cache.z : b_cache.w));
        const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);

        uint2 wv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            wv[q] = moes_u8_u32x2(w_ptr[q] + ulong(g) * 32ul);
        }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint word = (t < 2u) ? wv[q].x : wv[q].y;
                const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(bits);
                const int base = q * 4;
                ct_b[base + 0] = quad.x;
                ct_b[base + 1] = quad.y;
                ct_b[base + 2] = quad.z;
                ct_b[base + 3] = quad.w;
            }
            const ulong a_off = ulong(g * 64u + t * 4u);
            {
                const char4 qa0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr00 + a_off));
                const char4 qa1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr01 + a_off));
                ct_a[0] = qa0.x; ct_a[1] = qa0.y; ct_a[2] = qa0.z; ct_a[3] = qa0.w;
                ct_a[4] = qa1.x; ct_a[5] = qa1.y; ct_a[6] = qa1.z; ct_a[7] = qa1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc0);
                } else {
                    op.run(ct_a, ct_b, acc0);
                }
            }
            {
                const char4 qa0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr10 + a_off));
                const char4 qa1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr11 + a_off));
                ct_a[0] = qa0.x; ct_a[1] = qa0.y; ct_a[2] = qa0.z; ct_a[3] = qa0.w;
                ct_a[4] = qa1.x; ct_a[5] = qa1.y; ct_a[6] = qa1.z; ct_a[7] = qa1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc1);
                } else {
                    op.run(ct_a, ct_b, acc1);
                }
            }
        }

        float sw[8];
        float bw[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint sb0 = simd_shuffle(sb_lane, ushort(coord.x + j));
            const uint sb1 = simd_shuffle(sb_lane, ushort(coord.x + 16 + j));
            sw[j] = as_type<float>(sb0 << 16u);
            bw[j] = as_type<float>(sb0 & 0xffff0000u);
            sw[j + 4] = as_type<float>(sb1 << 16u);
            bw[j + 4] = as_type<float>(sb1 & 0xffff0000u);
        }

        const ulong sc_base = ulong(g) * ulong(storage_rows);
        const float2 sa00 = act_scales[sc_base + ulong(m00)];
        const float2 sa01 = act_scales[sc_base + ulong(m01)];
        #pragma unroll
        for (int e = 0; e < MOES_W4A8_ELEMENTS; ++e) {
            const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01;
            const int c_idx = (e & 3) + ((e >> 3) << 2);
            cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e]));
        }
        const float2 sa10 = act_scales[sc_base + ulong(m10)];
        const float2 sa11 = act_scales[sc_base + ulong(m11)];
        #pragma unroll
        for (int e = 0; e < MOES_W4A8_ELEMENTS; ++e) {
            const float2 sa = (((e & 7) >> 2) == 0) ? sa10 : sa11;
            const int c_idx = (e & 3) + ((e >> 3) << 2);
            cf1[e] = fma(sa.x * sw[c_idx], float(acc1[e]), fma(bw[c_idx], sa.y, cf1[e]));
        }
    }

    MOES_W4A8_STORE_HF(0u, cf0)
    MOES_W4A8_STORE_HF(16u, cf1)
    #undef MOES_W4A8_STORE_HF
}

template <uint SG_M, uint SG_N, bool TWO_HF, bool PIPE_2G, bool IS_W13>
static inline void moes_gemm_q4_w4a8_tensor_sg_impl(device const char* act_codes,
                                                    device const float2* act_scales,
                                                    device const uchar* gate_packed,
                                                    device const uchar* gate_scales,
                                                    device const uchar* gate_biases,
                                                    device const uchar* up_packed,
                                                    device const uchar* up_scales,
                                                    device const uchar* up_biases,
                                                    device const uint4* tile_descs,
                                                    device const uint* grouped_tokens,
                                                    device const float* grouped_weights,
                                                    device bfloat* out,
                                                    constant MoeSplitTensorExecParams& p,
                                                    uint2 tgpig,
                                                    ushort lane,
                                                    ushort sg) {
    const uint4 desc_row = tile_descs[tgpig.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint storage_rows = IS_W13 ? p.pad0 : p.pad1;

    const uint sg_m = (SG_N == 1u) ? uint(sg) : (uint(sg) % SG_M);
    const uint sg_n = (SG_N == 1u) ? 0u : (uint(sg) / SG_M);
    if (sg_m >= SG_M || sg_n >= SG_N || row_count == 0u) {
        return;
    }
    constexpr uint ROWS_PER_SG = TWO_HF ? 32u : 16u;
    const uint local_row_base = sg_m * ROWS_PER_SG;
    const uint col_base = tgpig.x * (SG_N * 32u) + sg_n * 32u;
    if (local_row_base >= row_count || col_base >= out_features) {
        return;
    }

    if constexpr (TWO_HF) {
        if (local_row_base + 16u < row_count) {
            moes_gemm_q4_w4a8_tensor_sg_body<true, PIPE_2G, IS_W13>(
                act_codes, act_scales, gate_packed, gate_scales, gate_biases,
                up_packed, up_scales, up_biases, grouped_tokens, grouped_weights,
                out, p, eid, row_start, row_count, out_features, in_features,
                storage_rows, local_row_base, col_base, lane);
        } else {
            moes_gemm_q4_w4a8_tensor_sg_body<false, PIPE_2G, IS_W13>(
                act_codes, act_scales, gate_packed, gate_scales, gate_biases,
                up_packed, up_scales, up_biases, grouped_tokens, grouped_weights,
                out, p, eid, row_start, row_count, out_features, in_features,
                storage_rows, local_row_base, col_base, lane);
        }
    } else {
        moes_gemm_q4_w4a8_tensor_sg_body<false, PIPE_2G, IS_W13>(
            act_codes, act_scales, gate_packed, gate_scales, gate_biases,
            up_packed, up_scales, up_biases, grouped_tokens, grouped_weights,
            out, p, eid, row_start, row_count, out_features, in_features,
            storage_rows, local_row_base, col_base, lane);
    }
}

// ---------------------------------------------------------------------------
// 5. Kernel Entrypoints
// ---------------------------------------------------------------------------

#define DEFINE_MOES_TENSOR_Q4_COOP_BUCKET(BM_VAL, BN_VAL, MTAG)                                 \
    kernel void moe_gemm_split_gate_up_situ_q4_tensor_##MTAG(                                   \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint4* tile_descs [[buffer(7)]],                                           \
        device half* inter_half [[buffer(8)]],                                                  \
        constant MoeSplitTensorExecParams& p [[buffer(9)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[2u * BN_VAL * MOES_TENSOR_K];                          \
        moes_gemm_q4_tensor_coop_impl<BM_VAL, true, half, BN_VAL>(                              \
            x_grouped_half, gate_packed, gate_scales, gate_biases,                              \
            up_packed, up_scales, up_biases, tile_descs, nullptr,                               \
            inter_half, p, wgt, grid, tid                                                       \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_q4_tensor_##MTAG(                                                \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeSplitTensorExecParams& p [[buffer(7)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[2u * BN_VAL * MOES_TENSOR_K];                          \
        moes_gemm_q4_tensor_coop_impl<BM_VAL, false, float, BN_VAL>(                            \
            inter_half, packed, scales, biases, nullptr, nullptr, nullptr,                      \
            tile_descs, grouped_weights, expert_y, p, wgt, grid, tid                            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_q4_tensor_bf16_##MTAG(                                           \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device bfloat* expert_y_bf16 [[buffer(6)]],                                             \
        constant MoeSplitTensorExecParams& p [[buffer(7)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[2u * BN_VAL * MOES_TENSOR_K];                          \
        moes_gemm_q4_tensor_coop_impl<BM_VAL, false, bfloat, BN_VAL>(                           \
            inter_half, packed, scales, biases, nullptr, nullptr, nullptr,                      \
            tile_descs, grouped_weights, expert_y_bf16, p, wgt, grid, tid                       \
        );                                                                                      \
    }

#define DEFINE_MOES_TENSOR_Q4_SG_BUCKET(BM_VAL, MTAG)                                           \
    kernel void moe_gemm_split_gate_up_situ_q4_tensor_##MTAG(                                   \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint4* tile_descs [[buffer(7)]],                                           \
        device half* inter_half [[buffer(8)]],                                                  \
        constant MoeSplitTensorExecParams& p [[buffer(9)]],                                     \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moes_gemm_q4_tensor_sg_impl<BM_VAL, true, half>(                                        \
            x_grouped_half, gate_packed, gate_scales, gate_biases,                              \
            up_packed, up_scales, up_biases, tile_descs, nullptr,                               \
            inter_half, p, tgpig, lane, sg, tgp.x                                               \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_split_gate_up_situ_q4_idx_tensor_##MTAG(                               \
        device const half* x_half [[buffer(0)]],                                                \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint4* tile_descs [[buffer(7)]],                                           \
        device const uint* grouped_tokens [[buffer(8)]],                                        \
        device half* inter_half [[buffer(9)]],                                                  \
        constant MoeSplitTensorExecParams& p [[buffer(10)]],                                    \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moes_gemm_q4_tensor_sg_impl<BM_VAL, true, half, true>(                                  \
            x_half, gate_packed, gate_scales, gate_biases,                                      \
            up_packed, up_scales, up_biases, tile_descs, nullptr,                               \
            inter_half, p, tgpig, lane, sg, tgp.x, grouped_tokens                               \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_q4_tensor_##MTAG(                                                \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeSplitTensorExecParams& p [[buffer(7)]],                                     \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moes_gemm_q4_tensor_sg_impl<BM_VAL, false, float>(                                      \
            inter_half, packed, scales, biases, nullptr, nullptr, nullptr,                      \
            tile_descs, grouped_weights, expert_y, p, tgpig, lane, sg, tgp.x                    \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_q4_tensor_bf16_##MTAG(                                           \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device bfloat* expert_y_bf16 [[buffer(6)]],                                             \
        constant MoeSplitTensorExecParams& p [[buffer(7)]],                                     \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moes_gemm_q4_tensor_sg_impl<BM_VAL, false, bfloat>(                                     \
            inter_half, packed, scales, biases, nullptr, nullptr, nullptr,                      \
            tile_descs, grouped_weights, expert_y_bf16, p, tgpig, lane, sg, tgp.x               \
        );                                                                                      \
    }

#define DEFINE_MOES_TENSOR_Q4_W4A8_BUCKET(SG_M_V, SG_N_V, TWO_HF_V, PIPE_V, MTAG)               \
    kernel void moe_gemm_split_gate_up_situ_q4_w4a8_tensor_##MTAG(                              \
        device const char* x_codes [[buffer(0)]],                                               \
        device const float2* x_scales [[buffer(1)]],                                            \
        device const uchar* gate_packed [[buffer(2)]],                                          \
        device const uchar* gate_scales [[buffer(3)]],                                          \
        device const uchar* gate_biases [[buffer(4)]],                                          \
        device const uchar* up_packed [[buffer(5)]],                                            \
        device const uchar* up_scales [[buffer(6)]],                                            \
        device const uchar* up_biases [[buffer(7)]],                                            \
        device const uint4* tile_descs [[buffer(8)]],                                           \
        device const uint* grouped_tokens [[buffer(9)]],                                        \
        device bfloat* inter_bf16 [[buffer(10)]],                                               \
        constant MoeSplitTensorExecParams& p [[buffer(11)]],                                    \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]]                                            \
    ) {                                                                                         \
        moes_gemm_q4_w4a8_tensor_sg_impl<SG_M_V, SG_N_V, TWO_HF_V, PIPE_V, true>(               \
            x_codes, x_scales, gate_packed, gate_scales, gate_biases,                           \
            up_packed, up_scales, up_biases, tile_descs, grouped_tokens, nullptr,               \
            inter_bf16, p, tgpig, lane, sg                                                      \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_q4_w4a8_tensor_##MTAG(                                           \
        device const char* inter_codes [[buffer(0)]],                                           \
        device const float2* inter_scales [[buffer(1)]],                                        \
        device const uchar* packed [[buffer(2)]],                                               \
        device const uchar* scales [[buffer(3)]],                                               \
        device const uchar* biases [[buffer(4)]],                                               \
        device const uint4* tile_descs [[buffer(5)]],                                           \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device bfloat* expert_y_bf16 [[buffer(7)]],                                             \
        constant MoeSplitTensorExecParams& p [[buffer(8)]],                                     \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]]                                            \
    ) {                                                                                         \
        moes_gemm_q4_w4a8_tensor_sg_impl<SG_M_V, SG_N_V, TWO_HF_V, PIPE_V, false>(              \
            inter_codes, inter_scales, packed, scales, biases, nullptr, nullptr, nullptr,       \
            tile_descs, nullptr, grouped_weights, expert_y_bf16, p, tgpig, lane, sg             \
        );                                                                                      \
    }

#define DEFINE_MOES_TENSOR_BUCKET(SUFFIX, FMT_ENUM, BM_VAL, MTAG)                               \
    kernel void moe_gemm_split_gate_up_situ_##SUFFIX##_tensor_##MTAG(                           \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint4* tile_descs [[buffer(7)]],                                           \
        device half* inter_half [[buffer(8)]],                                                  \
        constant MoeSplitTensorExecParams& p [[buffer(9)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[MOES_TENSOR_COLS * MOES_TENSOR_K];                     \
        moes_gemm_tensor_impl<FMT_ENUM, BM_VAL, true, half>(                                    \
            x_grouped_half, gate_packed, gate_scales, gate_biases,                              \
            up_packed, up_scales, up_biases, nullptr, nullptr,                                  \
            tile_descs, nullptr, inter_half, p, wgt, grid, tid                                  \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_##SUFFIX##_tensor_##MTAG(                                        \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeSplitTensorExecParams& p [[buffer(7)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[MOES_TENSOR_COLS * MOES_TENSOR_K];                     \
        moes_gemm_tensor_impl<FMT_ENUM, BM_VAL, false, float>(                                  \
            inter_half, packed, scales, biases, nullptr, nullptr, nullptr,                      \
            nullptr, nullptr, tile_descs, grouped_weights, expert_y, p, wgt, grid, tid          \
        );                                                                                      \
    }

#define DEFINE_MOES_TENSOR_ALL_BUCKETS(SUFFIX, FMT_ENUM)  \
    DEFINE_MOES_TENSOR_BUCKET(SUFFIX, FMT_ENUM, 64u, m64) \
    DEFINE_MOES_TENSOR_BUCKET(SUFFIX, FMT_ENUM, 32u, m32) \
    DEFINE_MOES_TENSOR_BUCKET(SUFFIX, FMT_ENUM, 16u, m16)

#define DEFINE_MOES_TENSOR_BF16_BUCKET(BM_VAL, MTAG)                                            \
    kernel void moe_gemm_split_gate_up_situ_bf16_tensor_##MTAG(                                 \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uchar* gate_weight [[buffer(1)]],                                          \
        device const uchar* up_weight [[buffer(2)]],                                            \
        device const uint4* tile_descs [[buffer(3)]],                                           \
        device half* inter_half [[buffer(4)]],                                                  \
        constant MoeSplitTensorExecParams& p [[buffer(5)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[MOES_TENSOR_COLS * MOES_TENSOR_K];                     \
        moes_gemm_tensor_impl<MOES_TFMT_BF16, BM_VAL, true, half>(                              \
            x_grouped_half, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,               \
            gate_weight, up_weight, tile_descs, nullptr, inter_half, p, wgt, grid, tid          \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_bf16_tensor_##MTAG(                                              \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* weight [[buffer(1)]],                                               \
        device const uint4* tile_descs [[buffer(2)]],                                           \
        device const float* grouped_weights [[buffer(3)]],                                      \
        device float* expert_y [[buffer(4)]],                                                   \
        constant MoeSplitTensorExecParams& p [[buffer(5)]],                                     \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[MOES_TENSOR_COLS * MOES_TENSOR_K];                     \
        moes_gemm_tensor_impl<MOES_TFMT_BF16, BM_VAL, false, float>(                            \
            inter_half, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                   \
            weight, nullptr, tile_descs, grouped_weights, expert_y, p, wgt, grid, tid           \
        );                                                                                      \
    }

DEFINE_MOES_TENSOR_Q4_COOP_BUCKET(128u, 64u, m128)
DEFINE_MOES_TENSOR_Q4_COOP_BUCKET(64u, 64u, m64)
DEFINE_MOES_TENSOR_Q4_SG_BUCKET(32u, m32)
DEFINE_MOES_TENSOR_Q4_SG_BUCKET(16u, m16)
DEFINE_MOES_TENSOR_Q4_W4A8_BUCKET(4u, 1u, true, false, m128)
DEFINE_MOES_TENSOR_Q4_W4A8_BUCKET(2u, 2u, true, false, m64)
DEFINE_MOES_TENSOR_Q4_W4A8_BUCKET(2u, 2u, false, true, m32)
DEFINE_MOES_TENSOR_Q4_W4A8_BUCKET(1u, 2u, false, true, m16)
DEFINE_MOES_TENSOR_ALL_BUCKETS(q5, MOES_TFMT_Q5)
DEFINE_MOES_TENSOR_ALL_BUCKETS(q6, MOES_TFMT_Q6)
DEFINE_MOES_TENSOR_ALL_BUCKETS(q8, MOES_TFMT_Q8)
DEFINE_MOES_TENSOR_BF16_BUCKET(64u, m64)
DEFINE_MOES_TENSOR_BF16_BUCKET(32u, m32)
DEFINE_MOES_TENSOR_BF16_BUCKET(16u, m16)

// ---------------------------------------------------------------------------
// 6. Intra-TG Split-K (`SK = 4`, `BN = 32`, `128` threads, `8 KiB` / `4 KiB` TG SRAM)
//    Zero-Copy Split Gate/Up, Byte-Addressed `w2_u8`, and Single-Dispatch Chained
//    `w13 -> w2` `Q4G64` `m16` / `r8` Kernels
// ---------------------------------------------------------------------------

constant uint MOES_CHAINED_READY = 1u;
constant uint MOES_CHAINED_GIVEN_UP = 2u;
constant uint MOES_CHAINED_DEFAULT_POLLS = 4096u;

static inline half4 moes_load_half4(device const half* p) {
    return *reinterpret_cast<device const half4*>(p);
}

static inline half4 moes_load_half4(device coherent(device) const half* p) {
    return *reinterpret_cast<device coherent(device) const half4*>(p);
}

static inline void moes_store_half2(device half* p, half2 v) {
    *reinterpret_cast<device packed_half2*>(p) = v;
}

static inline void moes_store_half2(device coherent(device) half* p, half2 v) {
    *reinterpret_cast<device coherent(device) packed_half2*>(p) = v;
}

static inline float moes_q4_dot8_h2(uint bits, float4 lo, float4 hi, float acc) {
#pragma clang fp reassociate(off) contract(off)
    const half2 q04 = as_type<half2>((bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi_bits = bits >> 8u;
    const half2 q26 = as_type<half2>((hi_bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi_bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    acc = fma(lo.x, float(q04.x), acc);
    acc = fma(lo.y, float(q15.x), acc);
    acc = fma(lo.z, float(q26.x), acc);
    acc = fma(lo.w, float(q37.x), acc);
    acc = fma(hi.x, float(q04.y), acc);
    acc = fma(hi.y, float(q15.y), acc);
    acc = fma(hi.z, float(q26.y), acc);
    acc = fma(hi.w, float(q37.y), acc);
    return acc;
}

static inline void moes_q4_dot8_h2_r2(uint bits,
                                      float4 lo0,
                                      float4 hi0,
                                      float4 lo1,
                                      float4 hi1,
                                      thread float& acc0,
                                      thread float& acc1) {
#pragma clang fp reassociate(off) contract(off)
    const half2 q04 = as_type<half2>((bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi_bits = bits >> 8u;
    const half2 q26 = as_type<half2>((hi_bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi_bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const float f0 = float(q04.x);
    const float f1 = float(q15.x);
    const float f2 = float(q26.x);
    const float f3 = float(q37.x);
    const float f4 = float(q04.y);
    const float f5 = float(q15.y);
    const float f6 = float(q26.y);
    const float f7 = float(q37.y);
    acc0 = fma(lo0.x, f0, acc0);
    acc0 = fma(lo0.y, f1, acc0);
    acc0 = fma(lo0.z, f2, acc0);
    acc0 = fma(lo0.w, f3, acc0);
    acc0 = fma(hi0.x, f4, acc0);
    acc0 = fma(hi0.y, f5, acc0);
    acc0 = fma(hi0.z, f6, acc0);
    acc0 = fma(hi0.w, f7, acc0);
    acc1 = fma(lo1.x, f0, acc1);
    acc1 = fma(lo1.y, f1, acc1);
    acc1 = fma(lo1.z, f2, acc1);
    acc1 = fma(lo1.w, f3, acc1);
    acc1 = fma(hi1.x, f4, acc1);
    acc1 = fma(hi1.y, f5, acc1);
    acc1 = fma(hi1.z, f6, acc1);
    acc1 = fma(hi1.w, f7, acc1);
}

// Quarter-warp (`8` lanes/pair, `16` (gate, up) pairs = `32` cols per 128-thread TG)
// register GEMV fast path for `row_count in 1..=2` on 8-byte-aligned split Q4G64 w13.
// Zero TG SRAM, zero barriers; 8 lanes coalesce exact 128 B cache lines per weight row.
template <typename OutPtr>
__attribute__((noinline)) static void moes_w13_q4_gemv_r2_impl(
    device const half* x_half,
    device const uchar* gate_packed,
    device const uchar* gate_scales,
    device const uchar* gate_biases,
    device const uchar* up_packed,
    device const uchar* up_scales,
    device const uchar* up_biases,
    uint4 desc_row,
    device const uint* grouped_tokens,
    OutPtr inter_half,
    constant MoeSplitTensorExecParams& p,
    uint col_tile_x,
    uint tid
) {
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;
    const uint pair_local = tid >> 3u;
    const uint sub = tid & 7u;
    const uint inter_col = col_tile_x * 16u + pair_local;
    if (row_count == 0u || inter_col >= p.intermediate_size) {
        return;
    }

    const uint in_f = p.hidden_size;
    const uint chunks32 = in_f >> 5u;
    const uint groups_per_row = in_f >> 6u;
    const ulong bytes_per_row = ulong(groups_per_row) * 32ul;
    const ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    const ulong full_row = ulong(eid) * ulong(p.intermediate_size) + ulong(inter_col);

    device const uchar* gw_base = gate_packed + full_row * bytes_per_row;
    device const ushort* gs_ptr =
        reinterpret_cast<device const ushort*>(gate_scales + full_row * sb_bytes_per_row);
    device const ushort* gb_ptr =
        reinterpret_cast<device const ushort*>(gate_biases + full_row * sb_bytes_per_row);
    device const uchar* uw_base = up_packed + full_row * bytes_per_row;
    device const ushort* us_ptr =
        reinterpret_cast<device const ushort*>(up_scales + full_row * sb_bytes_per_row);
    device const ushort* ub_ptr =
        reinterpret_cast<device const ushort*>(up_biases + full_row * sb_bytes_per_row);

    const uint src_r0 = grouped_tokens[row_start];
    device const half* x0_row = x_half + ulong(src_r0) * ulong(in_f);

    if (row_count == 1u) {
        float ag = 0.0f;
        float au = 0.0f;
        for (uint c32 = sub; c32 < chunks32; c32 += 8u) {
            const uint g = c32 >> 1u;
            const ulong w_off = ulong(c32) * 16ul;
            const uint2 gw_lo = *reinterpret_cast<device const uint2*>(gw_base + w_off);
            const uint2 gw_hi = *reinterpret_cast<device const uint2*>(gw_base + w_off + 8ul);
            const uint2 uw_lo = *reinterpret_cast<device const uint2*>(uw_base + w_off);
            const uint2 uw_hi = *reinterpret_cast<device const uint2*>(uw_base + w_off + 8ul);
            const float gsc = moes_bf16_to_f32(gs_ptr[g]);
            const float gbi = moes_bf16_to_f32(gb_ptr[g]);
            const float usc = moes_bf16_to_f32(us_ptr[g]);
            const float ubi = moes_bf16_to_f32(ub_ptr[g]);
            device const half* xp = x0_row + ulong(c32 * 32u);
            float dg = 0.0f;
            float du = 0.0f;
            float4 sx = float4(0.0f);
            const uint4 gw = uint4(gw_lo.x, gw_lo.y, gw_hi.x, gw_hi.y);
            const uint4 uw = uint4(uw_lo.x, uw_lo.y, uw_hi.x, uw_hi.y);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float4 x_lo = float4(moes_load_half4(xp + ulong(i * 8u)));
                const float4 x_hi = float4(moes_load_half4(xp + ulong(i * 8u + 4u)));
                sx += x_lo + x_hi;
                dg = moes_q4_dot8_h2(gw[i], x_lo, x_hi, dg);
                du = moes_q4_dot8_h2(uw[i], x_lo, x_hi, du);
            }
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
            ag = fma(dg, gsc, fma(sum_x, gbi, ag));
            au = fma(du, usc, fma(sum_x, ubi, au));
        }
        ag += simd_shuffle_xor(ag, ushort(4));
        au += simd_shuffle_xor(au, ushort(4));
        ag += simd_shuffle_xor(ag, ushort(2));
        au += simd_shuffle_xor(au, ushort(2));
        ag += simd_shuffle_xor(ag, ushort(1));
        au += simd_shuffle_xor(au, ushort(1));
        if (sub == 0u) {
            const float act = moes_eval_pair(ag, au, p.act_kind, p.gate_softcap, p.up_softcap);
            inter_half[ulong(row_start) * ulong(p.intermediate_size) + ulong(inter_col)] =
                half(clamp(act, -65504.0f, 65504.0f));
        }
        return;
    }

    const uint src_r1 = grouped_tokens[row_start + 1u];
    device const half* x1_row = x_half + ulong(src_r1) * ulong(in_f);
    float ag0 = 0.0f;
    float au0 = 0.0f;
    float ag1 = 0.0f;
    float au1 = 0.0f;
    for (uint c32 = sub; c32 < chunks32; c32 += 8u) {
        const uint g = c32 >> 1u;
        const ulong w_off = ulong(c32) * 16ul;
        const uint2 gw_lo = *reinterpret_cast<device const uint2*>(gw_base + w_off);
        const uint2 gw_hi = *reinterpret_cast<device const uint2*>(gw_base + w_off + 8ul);
        const uint2 uw_lo = *reinterpret_cast<device const uint2*>(uw_base + w_off);
        const uint2 uw_hi = *reinterpret_cast<device const uint2*>(uw_base + w_off + 8ul);
        const float gsc = moes_bf16_to_f32(gs_ptr[g]);
        const float gbi = moes_bf16_to_f32(gb_ptr[g]);
        const float usc = moes_bf16_to_f32(us_ptr[g]);
        const float ubi = moes_bf16_to_f32(ub_ptr[g]);
        device const half* xp0 = x0_row + ulong(c32 * 32u);
        device const half* xp1 = x1_row + ulong(c32 * 32u);
        float dg0 = 0.0f;
        float du0 = 0.0f;
        float dg1 = 0.0f;
        float du1 = 0.0f;
        float4 sx0 = float4(0.0f);
        float4 sx1 = float4(0.0f);
        const uint4 gw = uint4(gw_lo.x, gw_lo.y, gw_hi.x, gw_hi.y);
        const uint4 uw = uint4(uw_lo.x, uw_lo.y, uw_hi.x, uw_hi.y);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float4 x0_lo = float4(moes_load_half4(xp0 + ulong(i * 8u)));
            const float4 x0_hi = float4(moes_load_half4(xp0 + ulong(i * 8u + 4u)));
            const float4 x1_lo = float4(moes_load_half4(xp1 + ulong(i * 8u)));
            const float4 x1_hi = float4(moes_load_half4(xp1 + ulong(i * 8u + 4u)));
            sx0 += x0_lo + x0_hi;
            sx1 += x1_lo + x1_hi;
            moes_q4_dot8_h2_r2(gw[i], x0_lo, x0_hi, x1_lo, x1_hi, dg0, dg1);
            moes_q4_dot8_h2_r2(uw[i], x0_lo, x0_hi, x1_lo, x1_hi, du0, du1);
        }
        const float sum_x0 = (sx0.x + sx0.y) + (sx0.z + sx0.w);
        const float sum_x1 = (sx1.x + sx1.y) + (sx1.z + sx1.w);
        ag0 = fma(dg0, gsc, fma(sum_x0, gbi, ag0));
        au0 = fma(du0, usc, fma(sum_x0, ubi, au0));
        ag1 = fma(dg1, gsc, fma(sum_x1, gbi, ag1));
        au1 = fma(du1, usc, fma(sum_x1, ubi, au1));
    }
    ag0 += simd_shuffle_xor(ag0, ushort(4));
    au0 += simd_shuffle_xor(au0, ushort(4));
    ag1 += simd_shuffle_xor(ag1, ushort(4));
    au1 += simd_shuffle_xor(au1, ushort(4));
    ag0 += simd_shuffle_xor(ag0, ushort(2));
    au0 += simd_shuffle_xor(au0, ushort(2));
    ag1 += simd_shuffle_xor(ag1, ushort(2));
    au1 += simd_shuffle_xor(au1, ushort(2));
    ag0 += simd_shuffle_xor(ag0, ushort(1));
    au0 += simd_shuffle_xor(au0, ushort(1));
    ag1 += simd_shuffle_xor(ag1, ushort(1));
    au1 += simd_shuffle_xor(au1, ushort(1));
    if (sub == 0u) {
        const float act0 = moes_eval_pair(ag0, au0, p.act_kind, p.gate_softcap, p.up_softcap);
        const float act1 = moes_eval_pair(ag1, au1, p.act_kind, p.gate_softcap, p.up_softcap);
        const ulong base0 = ulong(row_start) * ulong(p.intermediate_size) + ulong(inter_col);
        inter_half[base0] = half(clamp(act0, -65504.0f, 65504.0f));
        inter_half[base0 + ulong(p.intermediate_size)] = half(clamp(act1, -65504.0f, 65504.0f));
    }
}

// Quarter-warp (`8` lanes/pair, `16` output pairs = `32` cols per 128-thread TG)
// register GEMV fast path for `row_count in 1..=2` on 16-byte-aligned Q4G64 w2 -> BF16.
// Zero TG SRAM, zero barriers; reads only the tile's own live rows (`0..row_count`) of `inter_half`.
template <typename ActPtr>
__attribute__((noinline)) static void moes_w2_q4_gemv_r2_impl(
    ActPtr inter_half,
    device const uint* packed,
    device const ushort* scales,
    device const ushort* biases,
    uint4 desc_row,
    device const float* grouped_weights,
    device bfloat* expert_y_bf16,
    constant MoeSplitTensorExecParams& p,
    uint col_tile_x,
    uint tid
) {
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;
    const uint pair_local = tid >> 3u;
    const uint sub = tid & 7u;
    const uint col0 = col_tile_x * 32u + pair_local * 2u;
    if (row_count == 0u || col0 >= p.hidden_size) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < p.hidden_size;
    const uint col1 = has_col1 ? (col0 + 1u) : col0;

    const uint in_f = p.intermediate_size;
    const uint chunks32 = in_f >> 5u;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    const ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    const ulong row0 = exp_base + ulong(col0);
    const ulong row1 = exp_base + ulong(col1);

    device const uint* w0_ptr = packed + row0 * words_per_row;
    device const ushort* s0_ptr = scales + row0 * ulong(groups_per_row);
    device const ushort* b0_ptr = biases + row0 * ulong(groups_per_row);
    device const uint* w1_ptr = packed + row1 * words_per_row;
    device const ushort* s1_ptr = scales + row1 * ulong(groups_per_row);
    device const ushort* b1_ptr = biases + row1 * ulong(groups_per_row);

    ActPtr x0_row = inter_half + ulong(row_start) * ulong(in_f);

    if (row_count == 1u) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint c32 = sub; c32 < chunks32; c32 += 8u) {
            const uint g = c32 >> 1u;
            const ulong w_off = ulong(c32) * 4ul;
            const uint4 w0 = *reinterpret_cast<device const uint4*>(w0_ptr + w_off);
            const uint4 w1 = *reinterpret_cast<device const uint4*>(w1_ptr + w_off);
            const float sc0 = moes_bf16_to_f32(s0_ptr[g]);
            const float bi0 = moes_bf16_to_f32(b0_ptr[g]);
            const float sc1 = moes_bf16_to_f32(s1_ptr[g]);
            const float bi1 = moes_bf16_to_f32(b1_ptr[g]);
            ActPtr xp = x0_row + ulong(c32 * 32u);
            float d0 = 0.0f;
            float d1 = 0.0f;
            float4 sx = float4(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float4 x_lo = float4(moes_load_half4(xp + ulong(i * 8u)));
                const float4 x_hi = float4(moes_load_half4(xp + ulong(i * 8u + 4u)));
                sx += x_lo + x_hi;
                d0 = moes_q4_dot8_h2(w0[i], x_lo, x_hi, d0);
                d1 = moes_q4_dot8_h2(w1[i], x_lo, x_hi, d1);
            }
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
            a0 = fma(d0, sc0, fma(sum_x, bi0, a0));
            a1 = fma(d1, sc1, fma(sum_x, bi1, a1));
        }
        a0 += simd_shuffle_xor(a0, ushort(4));
        a1 += simd_shuffle_xor(a1, ushort(4));
        a0 += simd_shuffle_xor(a0, ushort(2));
        a1 += simd_shuffle_xor(a1, ushort(2));
        a0 += simd_shuffle_xor(a0, ushort(1));
        a1 += simd_shuffle_xor(a1, ushort(1));
        if (sub == 0u) {
            const float rw = grouped_weights[row_start];
            const ulong dst = ulong(row_start) * ulong(p.hidden_size) + ulong(col0);
            if (has_col1) {
                *reinterpret_cast<device bfloat2*>(expert_y_bf16 + dst) =
                    bfloat2(bfloat(a0 * rw), bfloat(a1 * rw));
            } else {
                expert_y_bf16[dst] = bfloat(a0 * rw);
            }
        }
        return;
    }

    ActPtr x1_row = inter_half + ulong(row_start + 1u) * ulong(in_f);
    float a00 = 0.0f;
    float a01 = 0.0f;
    float a10 = 0.0f;
    float a11 = 0.0f;
    for (uint c32 = sub; c32 < chunks32; c32 += 8u) {
        const uint g = c32 >> 1u;
        const ulong w_off = ulong(c32) * 4ul;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(w0_ptr + w_off);
        const uint4 w1 = *reinterpret_cast<device const uint4*>(w1_ptr + w_off);
        const float sc0 = moes_bf16_to_f32(s0_ptr[g]);
        const float bi0 = moes_bf16_to_f32(b0_ptr[g]);
        const float sc1 = moes_bf16_to_f32(s1_ptr[g]);
        const float bi1 = moes_bf16_to_f32(b1_ptr[g]);
        ActPtr xp0 = x0_row + ulong(c32 * 32u);
        ActPtr xp1 = x1_row + ulong(c32 * 32u);
        float d00 = 0.0f;
        float d01 = 0.0f;
        float d10 = 0.0f;
        float d11 = 0.0f;
        float4 sx0 = float4(0.0f);
        float4 sx1 = float4(0.0f);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float4 x0_lo = float4(moes_load_half4(xp0 + ulong(i * 8u)));
            const float4 x0_hi = float4(moes_load_half4(xp0 + ulong(i * 8u + 4u)));
            const float4 x1_lo = float4(moes_load_half4(xp1 + ulong(i * 8u)));
            const float4 x1_hi = float4(moes_load_half4(xp1 + ulong(i * 8u + 4u)));
            sx0 += x0_lo + x0_hi;
            sx1 += x1_lo + x1_hi;
            moes_q4_dot8_h2_r2(w0[i], x0_lo, x0_hi, x1_lo, x1_hi, d00, d10);
            moes_q4_dot8_h2_r2(w1[i], x0_lo, x0_hi, x1_lo, x1_hi, d01, d11);
        }
        const float sum_x0 = (sx0.x + sx0.y) + (sx0.z + sx0.w);
        const float sum_x1 = (sx1.x + sx1.y) + (sx1.z + sx1.w);
        a00 = fma(d00, sc0, fma(sum_x0, bi0, a00));
        a01 = fma(d01, sc1, fma(sum_x0, bi1, a01));
        a10 = fma(d10, sc0, fma(sum_x1, bi0, a10));
        a11 = fma(d11, sc1, fma(sum_x1, bi1, a11));
    }
    a00 += simd_shuffle_xor(a00, ushort(4));
    a01 += simd_shuffle_xor(a01, ushort(4));
    a10 += simd_shuffle_xor(a10, ushort(4));
    a11 += simd_shuffle_xor(a11, ushort(4));
    a00 += simd_shuffle_xor(a00, ushort(2));
    a01 += simd_shuffle_xor(a01, ushort(2));
    a10 += simd_shuffle_xor(a10, ushort(2));
    a11 += simd_shuffle_xor(a11, ushort(2));
    a00 += simd_shuffle_xor(a00, ushort(1));
    a01 += simd_shuffle_xor(a01, ushort(1));
    a10 += simd_shuffle_xor(a10, ushort(1));
    a11 += simd_shuffle_xor(a11, ushort(1));
    if (sub == 0u) {
        const float rw0 = grouped_weights[row_start];
        const float rw1 = grouped_weights[row_start + 1u];
        const ulong dst0 = ulong(row_start) * ulong(p.hidden_size) + ulong(col0);
        const ulong dst1 = dst0 + ulong(p.hidden_size);
        if (has_col1) {
            *reinterpret_cast<device bfloat2*>(expert_y_bf16 + dst0) =
                bfloat2(bfloat(a00 * rw0), bfloat(a01 * rw0));
            *reinterpret_cast<device bfloat2*>(expert_y_bf16 + dst1) =
                bfloat2(bfloat(a10 * rw1), bfloat(a11 * rw1));
        } else {
            expert_y_bf16[dst0] = bfloat(a00 * rw0);
            expert_y_bf16[dst1] = bfloat(a10 * rw1);
        }
    }
}

template <bool IS_W13,
          typename OutT,
          bool IS_INDEXED,
          bool HAS_UPPER_HALF = true,
          bool ALIGNED = false,
          typename ActPtr = device const half*,
          typename OutPtr = device OutT*>
static inline void moes_gemm_q4_tensor_sk4_m16_impl(
    ActPtr act_in,
    device const uchar* gate_packed,
    device const uchar* gate_scales,
    device const uchar* gate_biases,
    device const uchar* up_packed,
    device const uchar* up_scales,
    device const uchar* up_biases,
    device const uint4* tile_descs,
    device const float* grouped_weights,
    OutPtr out,
    constant MoeSplitTensorExecParams& p,
    uint2 tgpig,
    ushort lane,
    ushort sg,
    threadgroup float4* part4,
    device const uint* grouped_tokens = nullptr
) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint4 desc_row = tile_descs[tgpig.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint col_base = tgpig.x * 32u;
    if (sg >= 4u || row_count == 0u || col_base >= out_features) {
        return;
    }

    const uint k_groups = in_features >> 6u;
    const ulong bytes_per_row = ulong(k_groups) * 32ul;
    const ulong sb_bytes_per_row = ulong(k_groups) * 2ul;
    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);
    const uint tid = uint(sg) * 32u + uint(lane);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M, FRAG_N, FRAG_K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const ulong logical_rows = IS_W13 ? ulong(p.intermediate_size) : ulong(p.hidden_size);
    const ulong expert_row_base = ulong(eid) * logical_rows;
    device const uchar* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        const bool is_up_q = IS_W13 && ((n_q & 1u) != 0u);
        const ulong lcol_q = IS_W13 ? ulong(n_q >> 1u) : ulong(n_q);
        device const uchar* psrc = is_up_q ? up_packed : gate_packed;
        w_ptr[q] = psrc + (expert_row_base + lcol_q) * bytes_per_row + ulong(cx * 8u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const uint n_lane = valid_col_lane ? col_lane : (out_features - 1u);
    const bool is_up_lane = IS_W13 && ((n_lane & 1u) != 0u);
    const ulong lcol_lane = IS_W13 ? ulong(n_lane >> 1u) : ulong(n_lane);
    const ulong sb_off = (expert_row_base + lcol_lane) * sb_bytes_per_row;
    device const uchar* s_lane_ptr = (is_up_lane ? up_scales : gate_scales) + sb_off;
    device const uchar* b_lane_ptr = (is_up_lane ? up_biases : gate_biases) + sb_off;

    const bool has_r0 = (cy < row_count);
    const bool has_r1 = HAS_UPPER_HALF && (cy + 8u < row_count);
    const uint r0 = min(cy, row_count - 1u);
    const uint r1 = HAS_UPPER_HALF ? min(cy + 8u, row_count - 1u) : 0u;
    const uint src_r0 = IS_INDEXED ? grouped_tokens[row_start + r0] : (row_start + r0);
    const uint src_r1 = HAS_UPPER_HALF
        ? (IS_INDEXED ? grouped_tokens[row_start + r1] : (row_start + r1))
        : 0u;
    ActPtr a_ptr0 = act_in + ulong(src_r0) * ulong(in_features) + ulong(cx * 16u);
    ActPtr a_ptr1 =
        HAS_UPPER_HALF ? (act_in + ulong(src_r1) * ulong(in_features) + ulong(cx * 16u)) : nullptr;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
        acc[i] = 0.0f;
    }
    if constexpr (!HAS_UPPER_HALF) {
        ct_a[4] = 0.0h;
        ct_a[5] = 0.0h;
        ct_a[6] = 0.0h;
        ct_a[7] = 0.0h;
    }

    #define MOES_SK4_STEP(A_BASE, T_IDX, W0_H16, W1_H16, W2_H16, W3_H16, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        {                                                                                                         \
            const half4 db0 = moes_dequant4_h((W0_H16), (SC0), (BI0));                                            \
            const half4 db1 = moes_dequant4_h((W1_H16), (SC1), (BI1));                                            \
            const half4 db2 = moes_dequant4_h((W2_H16), (SC2), (BI2));                                            \
            const half4 db3 = moes_dequant4_h((W3_H16), (SC3), (BI3));                                            \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w;                               \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w;                               \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w;                               \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w;                               \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u);                                                   \
            const half4 a0 = has_r0 ? moes_load_half4(a_ptr0 + a_off) : half4(0.0h);                              \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;                                       \
            if constexpr (HAS_UPPER_HALF) {                                                                       \
                const half4 a1 = has_r1 ? moes_load_half4(a_ptr1 + a_off) : half4(0.0h);                          \
                ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;                                   \
            }                                                                                                     \
            op.run(ct_a, ct_b, acc);                                                                              \
        }

    #pragma clang loop unroll_count(2)
    for (uint g = uint(sg); g < k_groups; g += 4u) {
        ushort s_u16 = ushort(0u);
        ushort b_u16 = ushort(0u);
        if (valid_col_lane) {
            if constexpr (ALIGNED) {
                s_u16 = *reinterpret_cast<device const ushort*>(s_lane_ptr + ulong(g) * 2ul);
                b_u16 = *reinterpret_cast<device const ushort*>(b_lane_ptr + ulong(g) * 2ul);
            } else {
                s_u16 = moes_u8_u16(s_lane_ptr + ulong(g) * 2ul);
                b_u16 = moes_u8_u16(b_lane_ptr + ulong(g) * 2ul);
            }
        }
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));

        const ulong w_off = ulong(g) * 32ul;
        uint2 wv0, wv1, wv2, wv3;
        if constexpr (ALIGNED) {
            wv0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off);
            wv1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off);
            wv2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off);
            wv3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off);
        } else {
            wv0 = moes_u8_u32x2(w_ptr[0] + w_off);
            wv1 = moes_u8_u32x2(w_ptr[1] + w_off);
            wv2 = moes_u8_u32x2(w_ptr[2] + w_off);
            wv3 = moes_u8_u32x2(w_ptr[3] + w_off);
        }

        const ulong a_base = ulong(g * 64u);
        MOES_SK4_STEP(a_base, 0u, wv0.x & 0xffffu, wv1.x & 0xffffu, wv2.x & 0xffffu, wv3.x & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOES_SK4_STEP(a_base, 1u, wv0.x >> 16u,    wv1.x >> 16u,    wv2.x >> 16u,    wv3.x >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOES_SK4_STEP(a_base, 2u, wv0.y & 0xffffu, wv1.y & 0xffffu, wv2.y & 0xffffu, wv3.y & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOES_SK4_STEP(a_base, 3u, wv0.y >> 16u,    wv1.y >> 16u,    wv2.y >> 16u,    wv3.y >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef MOES_SK4_STEP

    float4 sum4;
    uint r_out;
    uint n0;
    if constexpr (HAS_UPPER_HALF) {
        const uint sg_base = uint(sg) * 128u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint r_local = r * 8u + cy;
            if (r_local < row_count) {
                #pragma unroll
                for (uint half_n = 0u; half_n < 2u; ++half_n) {
                    const uint c_vec = half_n * 4u + cx;
                    const int e0 = int(half_n * 8u + r * 4u);
                    part4[sg_base + r_local * 8u + c_vec] =
                        float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        r_out = tid >> 3u;
        n0 = col_base + (tid & 7u) * 4u;
        if (r_out >= row_count || n0 >= out_features) {
            return;
        }
        sum4 = (part4[tid] + part4[128u + tid]) + (part4[256u + tid] + part4[384u + tid]);
    } else {
        const uint sg_base = uint(sg) * 64u;
        if (cy < row_count) {
            #pragma unroll
            for (uint half_n = 0u; half_n < 2u; ++half_n) {
                const uint c_vec = half_n * 4u + cx;
                const int e0 = int(half_n * 8u);
                part4[sg_base + cy * 8u + c_vec] =
                    float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid >= 64u) {
            return;
        }
        r_out = tid >> 3u;
        n0 = col_base + (tid & 7u) * 4u;
        if (r_out >= row_count || n0 >= out_features) {
            return;
        }
        sum4 = (part4[tid] + part4[64u + tid]) + (part4[128u + tid] + part4[192u + tid]);
    }
    const uint gp = row_start + r_out;

    if constexpr (IS_W13) {
        if (n0 + 3u < out_features) {
            const float a0 = moes_eval_pair(
                sum4.x, sum4.y, p.act_kind, p.gate_softcap, p.up_softcap);
            const float a1 = moes_eval_pair(
                sum4.z, sum4.w, p.act_kind, p.gate_softcap, p.up_softcap);
            const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u);
            moes_store_half2(
                out + dst_off,
                half2(
                    half(clamp(a0, -65504.0f, 65504.0f)),
                    half(clamp(a1, -65504.0f, 65504.0f))));
        } else if (n0 + 1u < out_features) {
            const float a0 = moes_eval_pair(
                sum4.x, sum4.y, p.act_kind, p.gate_softcap, p.up_softcap);
            out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] =
                OutT(half(clamp(a0, -65504.0f, 65504.0f)));
        }
    } else {
        const float rw = grouped_weights[gp];
        const float4 scaled = sum4 * rw;
        if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
            moes_sg_store_w2_vec4(out + ulong(gp) * ulong(out_features) + ulong(n0), scaled);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (n0 + j < out_features) {
                    out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] = OutT(scaled[j]);
                }
            }
        }
    }
}

__attribute__((noinline)) static void moes_chained_w13_mma_r8(
    device const half* x_half,
    device const uchar* gate_packed,
    device const uchar* gate_scales,
    device const uchar* gate_biases,
    device const uchar* up_packed,
    device const uchar* up_scales,
    device const uchar* up_biases,
    device const uint4* tile_descs,
    device const uint* grouped_tokens,
    device coherent(device) half* inter_half,
    constant MoeSplitTensorExecParams& p,
    uint2 tile_xy,
    ushort lane,
    ushort sg,
    threadgroup float4* part4
) {
    moes_gemm_q4_tensor_sk4_m16_impl<
        true,
        half,
        true,
        false,
        true,
        device const half*,
        device coherent(device) half*>(
        x_half,
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        tile_descs,
        nullptr,
        inter_half,
        p,
        tile_xy,
        lane,
        sg,
        part4,
        grouped_tokens);
}

__attribute__((noinline)) static void moes_chained_w2_mma_r8(
    device coherent(device) const half* inter_half,
    device const uint* w2_packed,
    device const ushort* w2_scales,
    device const ushort* w2_biases,
    device const uint4* tile_descs,
    device const float* grouped_weights,
    device bfloat* expert_y_bf16,
    constant MoeSplitTensorExecParams& p,
    uint2 tile_xy,
    ushort lane,
    ushort sg,
    threadgroup float4* part4
) {
    moes_gemm_q4_tensor_sk4_m16_impl<
        false,
        bfloat,
        false,
        false,
        true,
        device coherent(device) const half*,
        device bfloat*>(
        inter_half,
        reinterpret_cast<device const uchar*>(w2_packed),
        reinterpret_cast<device const uchar*>(w2_scales),
        reinterpret_cast<device const uchar*>(w2_biases),
        nullptr,
        nullptr,
        nullptr,
        tile_descs,
        grouped_weights,
        expert_y_bf16,
        p,
        tile_xy,
        lane,
        sg,
        part4,
        nullptr);
}

static inline bool moes_chained_arrive_last(device atomic_uint* counter,
                                            uint splits,
                                            uint tid,
                                            threadgroup uint* arrival) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
        *arrival = prev;
        if (prev == splits - 1u) {
            // All `splits` W13 TGs for this expert tile have arrived; reset counter to 0 for the next layer.
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool is_last = (*arrival == splits - 1u);
    if (!is_last) {
        return false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

kernel void moe_gemm_split_gate_up_situ_q4_tensor_sk4_m16(
    device const half* x_grouped_half [[buffer(0)]],
    device const uchar* gate_packed [[buffer(1)]],
    device const uchar* gate_scales [[buffer(2)]],
    device const uchar* gate_biases [[buffer(3)]],
    device const uchar* up_packed [[buffer(4)]],
    device const uchar* up_scales [[buffer(5)]],
    device const uchar* up_biases [[buffer(6)]],
    device const uint4* tile_descs [[buffer(7)]],
    device half* inter_half [[buffer(8)]],
    constant MoeSplitTensorExecParams& p [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moes_gemm_q4_tensor_sk4_m16_impl<true, half, false, true, false>(
        x_grouped_half, gate_packed, gate_scales, gate_biases,
        up_packed, up_scales, up_biases, tile_descs, nullptr,
        inter_half, p, tgpig, lane, sg, part4);
}

kernel void moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_packed [[buffer(1)]],
    device const uchar* gate_scales [[buffer(2)]],
    device const uchar* gate_biases [[buffer(3)]],
    device const uchar* up_packed [[buffer(4)]],
    device const uchar* up_scales [[buffer(5)]],
    device const uchar* up_biases [[buffer(6)]],
    device const uint4* tile_descs [[buffer(7)]],
    device const uint* grouped_tokens [[buffer(8)]],
    device half* inter_half [[buffer(9)]],
    constant MoeSplitTensorExecParams& p [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moes_gemm_q4_tensor_sk4_m16_impl<true, half, true, true, false>(
        x_half, gate_packed, gate_scales, gate_biases,
        up_packed, up_scales, up_biases, tile_descs, nullptr,
        inter_half, p, tgpig, lane, sg, part4, grouped_tokens);
}

/// `_r8` (`HAS_UPPER_HALF = false`, `ALIGNED = true`, `4.0 KiB` `part4[4 * 64]` -> `8` TGs/core
/// on Apple10) specialization of `moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16` for
/// `num_tokens in 2..=8` with 8-byte-aligned packed weights and 2-byte-aligned scales/biases.
/// Routes `row_count <= 2` active experts to the zero-SRAM quarter-warp register GEMV fast path.
kernel void moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_packed [[buffer(1)]],
    device const uchar* gate_scales [[buffer(2)]],
    device const uchar* gate_biases [[buffer(3)]],
    device const uchar* up_packed [[buffer(4)]],
    device const uchar* up_scales [[buffer(5)]],
    device const uchar* up_biases [[buffer(6)]],
    device const uint4* tile_descs [[buffer(7)]],
    device const uint* grouped_tokens [[buffer(8)]],
    device half* inter_half [[buffer(9)]],
    constant MoeSplitTensorExecParams& p [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 64u];
    const uint4 desc_row = tile_descs[tgpig.y];
    if (desc_row.z <= 2u && ((p.hidden_size & 63u) == 0u)) {
        moes_w13_q4_gemv_r2_impl<device half*>(
            x_half, gate_packed, gate_scales, gate_biases,
            up_packed, up_scales, up_biases, desc_row, grouped_tokens,
            inter_half, p, tgpig.x, uint(sg) * 32u + uint(lane));
        return;
    }
    moes_gemm_q4_tensor_sk4_m16_impl<true, half, true, false, true>(
        x_half, gate_packed, gate_scales, gate_biases,
        up_packed, up_scales, up_biases, tile_descs, nullptr,
        inter_half, p, tgpig, lane, sg, part4, grouped_tokens);
}

/// Single-dispatch chained `w13 -> w2` Apple10 `_r8` kernel (`4.0 KiB` TG SRAM -> `8` TGs/core,
/// `128` threads/TG) for aligned Split-Affine `Q4G64` `w13` + aligned `Q4G64` BF16-output `w2`
/// at `num_tokens in 2..=8`, `hidden_size % 64 == 0`, `hidden_size <= 4096`, `intermediate_size % 64 == 0`.
///
/// Dispatched indirectly with a strict 1D grid `((G + D) * live_tiles, 1, 1)` (emitted by the
/// 4-bucket planner when `pad0 & 8u` is set), where `G = intermediate_size / 16` and
/// `D = hidden_size / 32`. Using a strict 1D grid ensures Apple Silicon launches all `G * live`
/// W13 threadgroups (`lin < G * live`) strictly before any `D * live` W2 threadgroups
/// (`lin >= G * live`), avoiding 2D tile-block launch order that would start W2 concurrently with
/// early W13 waves and trigger `GivenUp`. W2 then overlaps W13's tail wave with zero inter-dispatch
/// GPU drain.
///
/// Deadlock-free `Ready / GivenUp` handoff with automatic self-reset:
/// - `counters[y * (1 + D) + 0]`: W13 arrival counter (`0..G`), reset to `0` by the last W13 arrival.
/// - `counters[y * (1 + D) + 1 + x]`: per-down-tile handoff word (`0` -> `Ready`/`GivenUp` -> `0`).
/// - Both W13 stores and W2 loads to `inter_half` use `device coherent(device) half*` bracketed
///   by device-scope `memory_order_seq_cst` fences.
/// - Every `row_count <= 2` active expert runs the zero-SRAM quarter-warp register GEMV fast path;
///   `row_count in 3..=8` runs the `4.0 KiB` `_sk4_r8` Metal 4 `matmul2d` path.
kernel void moe_gemm_split_q4_chained_tensor_sk4_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_packed [[buffer(1)]],
    device const uchar* gate_scales [[buffer(2)]],
    device const uchar* gate_biases [[buffer(3)]],
    device const uchar* up_packed [[buffer(4)]],
    device const uchar* up_scales [[buffer(5)]],
    device const uchar* up_biases [[buffer(6)]],
    device const uint* w2_packed [[buffer(7)]],
    device const ushort* w2_scales [[buffer(8)]],
    device const ushort* w2_biases [[buffer(9)]],
    device const uint4* tile_descs [[buffer(10)]],
    device const uint* grouped_tokens [[buffer(11)]],
    device const float* grouped_weights [[buffer(12)]],
    device coherent(device) half* inter_half [[buffer(13)]],
    device bfloat* expert_y_bf16 [[buffer(14)]],
    device atomic_uint* counters [[buffer(15)]],
    constant MoeSplitTensorExecParams& p [[buffer(16)]],
    uint tgpig_x [[threadgroup_position_in_grid]],
    uint num_groups_x [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 64u];
    threadgroup uint* sh_u32 = reinterpret_cast<threadgroup uint*>(part4);

    const uint G = p.intermediate_size >> 4u;
    const uint D = p.hidden_size >> 5u;
    const uint stride_gd = G + D;
    const uint tid = uint(sg) * 32u + uint(lane);
    if (sg >= 4u || G == 0u || D == 0u || D > 128u || num_groups_x == 0u) {
        return;
    }

    const uint live = num_groups_x / stride_gd;
    if (live == 0u) {
        return;
    }

    const uint lin = tgpig_x;
    const uint w13_total = G * live;
    const ulong tile_stride = ulong(1u + D);

    if (lin < w13_total) {
        const uint y = lin / G;
        const uint x = lin % G;
        const uint4 desc_row = tile_descs[y];
        if (desc_row.z > 0u) {
            if (desc_row.z <= 2u) {
                moes_w13_q4_gemv_r2_impl<device coherent(device) half*>(
                    x_half, gate_packed, gate_scales, gate_biases,
                    up_packed, up_scales, up_biases, desc_row, grouped_tokens,
                    inter_half, p, x, tid);
            } else {
                moes_chained_w13_mma_r8(
                    x_half, gate_packed, gate_scales, gate_biases,
                    up_packed, up_scales, up_biases, tile_descs, grouped_tokens,
                    inter_half, p, uint2(x, y), lane, sg, part4);
            }
        }

        device atomic_uint* tile_ctrs = counters + ulong(y) * tile_stride;
        if (!moes_chained_arrive_last(tile_ctrs, G, tid, &sh_u32[0])) {
            return;
        }

        bool gave_up = false;
        if (tid < D) {
            device atomic_uint* mark = tile_ctrs + 1u + tid;
            const uint old =
                atomic_exchange_explicit(mark, MOES_CHAINED_READY, memory_order_relaxed);
            if (old == MOES_CHAINED_GIVEN_UP) {
                atomic_store_explicit(mark, 0u, memory_order_relaxed);
                gave_up = true;
            }
        }
        const uint sg_mask = uint(simd_vote::vote_t(simd_ballot(gave_up)));
        if (lane == 0u) {
            sh_u32[sg] = sg_mask;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 masks = uint4(sh_u32[0], sh_u32[1], sh_u32[2], sh_u32[3]);
        if ((masks.x | masks.y | masks.z | masks.w) == 0u) {
            return;
        }

        for (uint w = 0u; w < 4u; ++w) {
            uint mask = masks[w];
            while (mask != 0u) {
                const uint bit = ctz(mask);
                mask &= (mask - 1u);
                const uint dx = w * 32u + bit;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (desc_row.z > 0u) {
                    if (desc_row.z <= 2u) {
                        moes_w2_q4_gemv_r2_impl<device coherent(device) const half*>(
                            inter_half, w2_packed, w2_scales, w2_biases,
                            desc_row, grouped_weights, expert_y_bf16, p, dx, tid);
                    } else {
                        moes_chained_w2_mma_r8(
                            inter_half, w2_packed, w2_scales, w2_biases,
                            tile_descs, grouped_weights, expert_y_bf16,
                            p, uint2(dx, y), lane, sg, part4);
                    }
                }
            }
        }
        return;
    }

    const uint j = lin - w13_total;
    const uint y = j / D;
    const uint x = j % D;
    const uint polls = (p.pad0 != 0u) ? (p.pad0 - 1u) : MOES_CHAINED_DEFAULT_POLLS;
    device atomic_uint* mark = counters + ulong(y) * tile_stride + 1ul + ulong(x);
    if (tid == 0u) {
        bool ready = false;
        for (uint poll = 0u; poll < polls && !ready; ++poll) {
            ready = (atomic_load_explicit(mark, memory_order_relaxed) == MOES_CHAINED_READY);
        }
        if (!ready) {
            ready = (atomic_exchange_explicit(mark, MOES_CHAINED_GIVEN_UP, memory_order_relaxed)
                     == MOES_CHAINED_READY);
        }
        if (ready) {
            atomic_store_explicit(mark, 0u, memory_order_relaxed);
        }
        sh_u32[0] = ready ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint go = sh_u32[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (go == 0u) {
        return;
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint4 desc_row = tile_descs[y];
    if (desc_row.z > 0u) {
        if (desc_row.z <= 2u) {
            moes_w2_q4_gemv_r2_impl<device coherent(device) const half*>(
                inter_half, w2_packed, w2_scales, w2_biases,
                desc_row, grouped_weights, expert_y_bf16, p, x, tid);
        } else {
            moes_chained_w2_mma_r8(
                inter_half, w2_packed, w2_scales, w2_biases,
                tile_descs, grouped_weights, expert_y_bf16,
                p, uint2(x, y), lane, sg, part4);
        }
    }
}

kernel void moe_gemm_w2_u8_q4_tensor_sk4_m16(
    device const half* inter_half [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* biases [[buffer(3)]],
    device const uint4* tile_descs [[buffer(4)]],
    device const float* grouped_weights [[buffer(5)]],
    device float* expert_y [[buffer(6)]],
    constant MoeSplitTensorExecParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moes_gemm_q4_tensor_sk4_m16_impl<false, float, false, true, false>(
        inter_half, packed, scales, biases, nullptr, nullptr, nullptr,
        tile_descs, grouped_weights, expert_y, p, tgpig, lane, sg, part4);
}

kernel void moe_gemm_w2_u8_q4_tensor_bf16_sk4_m16(
    device const half* inter_half [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* biases [[buffer(3)]],
    device const uint4* tile_descs [[buffer(4)]],
    device const float* grouped_weights [[buffer(5)]],
    device bfloat* expert_y_bf16 [[buffer(6)]],
    constant MoeSplitTensorExecParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moes_gemm_q4_tensor_sk4_m16_impl<false, bfloat, false, true, false>(
        inter_half, packed, scales, biases, nullptr, nullptr, nullptr,
        tile_descs, grouped_weights, expert_y_bf16, p, tgpig, lane, sg, part4);
}
