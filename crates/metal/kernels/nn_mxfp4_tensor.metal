// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` OCP MXFP4 (`E2M1` + per-32
// `UE8M0`) dense prefill/verify GEMM and grouped 512-expert MoE GEMM kernels
// (`genie-tensor.metallib`).
//
// Design invariants:
// - Activations stream directly from device memory (`half` with exact dynamic
//   extent `M`) so hardware DMA clamps at `M` and `0x7E00` NaN-poisoned padded
//   rows never contaminate valid rows `0..M-1`.
// - Only `4 KiB` (`64 x 32` half) weight tile is staged in threadgroup SRAM,
//   keeping VGPR count `< 104` on Apple10 (`execution_simdgroups<4>`).
// - Normal scales (`115 <= e <= 138`) dequantize bit-exactly into `half` with
//   single-accumulator `multiply_accumulate`; any extreme `(n, g)` scale
//   (`e < 115 || e > 138`, including `e == 0 -> 2^-127`, `e == 254 -> 2^127`,
//   `e == 255 -> NaN`) is zero-masked in `w_tile` and added back in exact FP32
//   in the cold epilogue without affecting normal columns in the same tile.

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

#define MXFP4T_INLINE inline __attribute__((always_inline))

constant uint MXFP4T_BK = 32u;
constant uint MXFP4T_BN = 64u;

constant half MXFP4T_E2M1_F16[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

struct Mxfp4TensorLinearParams {
    uint rows;
    uint out_features;
    uint in_features;
    uint flags;
};

struct Mxfp4TensorMoeParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;
    float clamp_scale;
    uint flags;
    uint pad0;
    uint pad1;
};

MXFP4T_INLINE uint mxfp4t_u32(device const uchar* p) {
    return as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4*>(p)));
}

MXFP4T_INLINE ushort mxfp4t_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

MXFP4T_INLINE float mxfp4t_scale_f32(float val, uchar e) {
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

MXFP4T_INLINE float mxfp4t_clamped_sq_relu(float x, float clamp_scale) {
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

MXFP4T_INLINE float mxfp4t_eval_single_act(float x, uint act_kind, float clamp_scale) {
    if (act_kind == 6u) {
        return mxfp4t_clamped_sq_relu(x, clamp_scale);
    }
    if (act_kind == 4u) {
        float r = max(x, 0.0f);
        return r * r;
    }
    return x;
}

// ---------------------------------------------------------------------------
// 1. Dense Apple10 Metal 4 MXFP4 GEMM (`BM = 32` or `BM = 64`, `BN = 64`, `BK = 32`)
// ---------------------------------------------------------------------------

template <uint BM, bool BF16_OUT, uint TAG = 0u>
kernel void mxfp4_matmul_tensor_impl(device const half* x [[buffer(0)]],
                                     device const uchar* packed [[buffer(1)]],
                                     device const uchar* scales [[buffer(2)]],
                                     device uchar* out [[buffer(3)]],
                                     constant Mxfp4TensorLinearParams& p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint n_base = tg.x * MXFP4T_BN;
    uint m_base = tg.y * BM;
    if (n_base >= p.out_features || m_base >= p.rows) {
        return;
    }
    uint tile_rows = min(BM, p.rows - m_base);

    threadgroup half w_tile[MXFP4T_BN * MXFP4T_BK]; // 4 KiB
    threadgroup uint tg_had_extreme[1];
    if (tid == 0u) {
        tg_had_extreme[0] = 0u;
    }

    constexpr auto desc = matmul2d_descriptor(
        int(BM),
        int(MXFP4T_BN),
        int(MXFP4T_BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Exact dynamic extent `(BK, tile_rows)`: hardware DMA clamps strictly at `p.rows`,
    // so `0x7E00` NaN-poisoned rows at `>= p.rows` are never read.
    device half* x_tile = const_cast<device half*>(x) + ulong(m_base) * ulong(p.in_features);
    auto tA0 = tensor(x_tile,
                      dextents<int32_t, 2>(int(MXFP4T_BK), int(tile_rows)),
                      array<int, 2>({1, int(p.in_features)}));
    auto tW = tensor(w_tile,
                     dextents<int32_t, 2>(int(MXFP4T_BK), int(MXFP4T_BN)),
                     array<int, 2>({1, int(MXFP4T_BK)}));

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    uint num_groups = p.in_features / MXFP4T_BK;
    ulong packed_row_stride = ulong(p.in_features >> 1u);
    ulong scale_row_stride = ulong(num_groups);
    bool lane_saw_extreme = false;

    for (uint g = 0u; g < num_groups; ++g) {
        uint b_row = tid >> 1u;
        uint b_half = tid & 1u;
        uint k_off = b_half * 16u;
        uint global_n = n_base + b_row;
        if (global_n < p.out_features) {
            uchar e = scales[ulong(global_n) * scale_row_stride + ulong(g)];
            bool row_extreme = (e < 115u || e > 138u);
            lane_saw_extreme = lane_saw_extreme || row_extreme;
            if (!row_extreme) {
                device const uchar* wp = packed + ulong(global_n) * packed_row_stride
                                       + ulong(g) * 16ul + ulong(b_half) * 8ul;
                uint w0 = mxfp4t_u32(wp);
                uint w1 = mxfp4t_u32(wp + 4ul);
                half sc = half(as_type<float>(uint(e) << 23u));
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    w_tile[b_row * MXFP4T_BK + k_off + i] = MXFP4T_E2M1_F16[(w0 >> (i * 4u)) & 0xFu] * sc;
                    w_tile[b_row * MXFP4T_BK + k_off + 8u + i] = MXFP4T_E2M1_F16[(w1 >> (i * 4u)) & 0xFu] * sc;
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    w_tile[b_row * MXFP4T_BK + k_off + i] = 0.0h;
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                w_tile[b_row * MXFP4T_BK + k_off + i] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + ulong(g * MXFP4T_BK),
                          dextents<int32_t, 2>(int(MXFP4T_BK), int(tile_rows)),
                          array<int, 2>({1, int(p.in_features)}));
        auto rop = tensor(w_tile,
                          dextents<int32_t, 2>(int(MXFP4T_BK), int(MXFP4T_BN)),
                          array<int, 2>({1, int(MXFP4T_BK)}));
        op.run(lop, rop, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_any(lane_saw_extreme) && (tid & 31u) == 0u) {
        tg_had_extreme[0] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool had_extreme = (tg_had_extreme[0] != 0u);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = m_base + uint(idx[1]);
            uint gn = n_base + uint(idx[0]);
            if (gm < p.rows && gn < p.out_features) {
                float sum = acc[i];
                if (had_extreme) {
                    for (uint g = 0u; g < num_groups; ++g) {
                        uchar e = scales[ulong(gn) * scale_row_stride + ulong(g)];
                        if (e < 115u || e > 138u) {
                            device const uchar* wp = packed + ulong(gn) * packed_row_stride + ulong(g) * 16ul;
                            device const half* xr = x + ulong(gm) * ulong(p.in_features) + ulong(g * MXFP4T_BK);
                            float d = 0.0f;
                            for (uint b = 0u; b < 16u; ++b) {
                                uchar byte = wp[b];
                                d = fma(float(xr[2u * b]), float(MXFP4T_E2M1_F16[byte & 0xFu]), d);
                                d = fma(float(xr[2u * b + 1u]), float(MXFP4T_E2M1_F16[byte >> 4u]), d);
                            }
                            sum += mxfp4t_scale_f32(d, e);
                        }
                    }
                }
                ulong out_idx = ulong(gm) * ulong(p.out_features) + ulong(gn);
                if constexpr (BF16_OUT) {
                    reinterpret_cast<device ushort*>(out)[out_idx] = mxfp4t_f32_to_bf16(sum);
                } else {
                    reinterpret_cast<device float*>(out)[out_idx] = sum;
                }
            }
        }
    }
}

template [[host_name("mxfp4_matmul_tensor_m32")]]
kernel void mxfp4_matmul_tensor_impl<32u, false, 0u>(
    device const half*, device const uchar*, device const uchar*, device uchar*,
    constant Mxfp4TensorLinearParams&, uint2, uint);

template [[host_name("mxfp4_matmul_tensor_m64")]]
kernel void mxfp4_matmul_tensor_impl<64u, false, 0u>(
    device const half*, device const uchar*, device const uchar*, device uchar*,
    constant Mxfp4TensorLinearParams&, uint2, uint);

template [[host_name("mxfp4_matmul_tensor")]]
kernel void mxfp4_matmul_tensor_impl<64u, false, 1u>(
    device const half*, device const uchar*, device const uchar*, device uchar*,
    constant Mxfp4TensorLinearParams&, uint2, uint);

template [[host_name("mxfp4_matmul_tensor_bf16_m32")]]
kernel void mxfp4_matmul_tensor_impl<32u, true, 0u>(
    device const half*, device const uchar*, device const uchar*, device uchar*,
    constant Mxfp4TensorLinearParams&, uint2, uint);

template [[host_name("mxfp4_matmul_tensor_bf16_m64")]]
kernel void mxfp4_matmul_tensor_impl<64u, true, 0u>(
    device const half*, device const uchar*, device const uchar*, device uchar*,
    constant Mxfp4TensorLinearParams&, uint2, uint);

template [[host_name("mxfp4_matmul_tensor_bf16")]]
kernel void mxfp4_matmul_tensor_impl<64u, true, 1u>(
    device const half*, device const uchar*, device const uchar*, device uchar*,
    constant Mxfp4TensorLinearParams&, uint2, uint);

// ---------------------------------------------------------------------------
// 2. Grouped 512-Expert Single-Matrix MXFP4 Metal 4 MoE GEMM (`{64, 32, 16}`)
// ---------------------------------------------------------------------------

template <uint BM, bool IS_W1>
kernel void moe_gemm_mxfp4_tensor_impl(device const half* x_gathered [[buffer(0)]],
                                       device const uchar* packed [[buffer(1)]],
                                       device const uchar* scales [[buffer(2)]],
                                       device const uint4* tiles [[buffer(3)]],
                                       device const float* grouped_weights [[buffer(4)]],
                                       device uchar* out [[buffer(5)]],
                                       constant Mxfp4TensorMoeParams& p [[buffer(6)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile = tiles[tg.y];
    uint expert_id = tile.x;
    uint row_start = tile.y;
    uint row_count = min(tile.z, BM);
    uint n_base = tg.x * MXFP4T_BN;
    uint out_dim = IS_W1 ? p.intermediate_size : p.hidden_size;
    uint in_dim = IS_W1 ? p.hidden_size : p.intermediate_size;
    if (n_base >= out_dim || row_count == 0u) {
        return;
    }

    threadgroup half w_tile[MXFP4T_BN * MXFP4T_BK];
    threadgroup uint tg_had_extreme[1];
    if (tid == 0u) {
        tg_had_extreme[0] = 0u;
    }

    constexpr auto desc = matmul2d_descriptor(
        int(BM),
        int(MXFP4T_BN),
        int(MXFP4T_BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    device half* x_tile = const_cast<device half*>(x_gathered) + ulong(row_start) * ulong(in_dim);
    auto tA0 = tensor(x_tile,
                      dextents<int32_t, 2>(int(MXFP4T_BK), int(row_count)),
                      array<int, 2>({1, int(in_dim)}));
    auto tW = tensor(w_tile,
                     dextents<int32_t, 2>(int(MXFP4T_BK), int(MXFP4T_BN)),
                     array<int, 2>({1, int(MXFP4T_BK)}));

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    uint num_groups = in_dim / MXFP4T_BK;
    ulong packed_row_stride = ulong(in_dim >> 1u);
    ulong scale_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(out_dim) * packed_row_stride;
    ulong expert_scale_base = ulong(expert_id) * ulong(out_dim) * scale_row_stride;
    bool lane_saw_extreme = false;

    for (uint g = 0u; g < num_groups; ++g) {
        uint b_row = tid >> 1u;
        uint b_half = tid & 1u;
        uint k_off = b_half * 16u;
        uint global_n = n_base + b_row;
        if (global_n < out_dim) {
            uchar e = scales[expert_scale_base + ulong(global_n) * scale_row_stride + ulong(g)];
            bool row_extreme = (e < 115u || e > 138u);
            lane_saw_extreme = lane_saw_extreme || row_extreme;
            if (!row_extreme) {
                device const uchar* wp = packed + expert_packed_base
                                       + ulong(global_n) * packed_row_stride
                                       + ulong(g) * 16ul + ulong(b_half) * 8ul;
                uint w0 = mxfp4t_u32(wp);
                uint w1 = mxfp4t_u32(wp + 4ul);
                half sc = half(as_type<float>(uint(e) << 23u));
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    w_tile[b_row * MXFP4T_BK + k_off + i] = MXFP4T_E2M1_F16[(w0 >> (i * 4u)) & 0xFu] * sc;
                    w_tile[b_row * MXFP4T_BK + k_off + 8u + i] = MXFP4T_E2M1_F16[(w1 >> (i * 4u)) & 0xFu] * sc;
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    w_tile[b_row * MXFP4T_BK + k_off + i] = 0.0h;
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                w_tile[b_row * MXFP4T_BK + k_off + i] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + ulong(g * MXFP4T_BK),
                          dextents<int32_t, 2>(int(MXFP4T_BK), int(row_count)),
                          array<int, 2>({1, int(in_dim)}));
        auto rop = tensor(w_tile,
                          dextents<int32_t, 2>(int(MXFP4T_BK), int(MXFP4T_BN)),
                          array<int, 2>({1, int(MXFP4T_BK)}));
        op.run(lop, rop, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_any(lane_saw_extreme) && (tid & 31u) == 0u) {
        tg_had_extreme[0] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool had_extreme = (tg_had_extreme[0] != 0u);

    bool f16_out = IS_W1 && ((p.flags & 2u) != 0u);
    bool bf16_out = (!IS_W1) && ((p.flags & 1u) != 0u);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint lm = uint(idx[1]);
            uint gn = n_base + uint(idx[0]);
            if (lm < row_count && gn < out_dim) {
                float sum = acc[i];
                if (had_extreme) {
                    for (uint g = 0u; g < num_groups; ++g) {
                        uchar e = scales[expert_scale_base + ulong(gn) * scale_row_stride + ulong(g)];
                        if (e < 115u || e > 138u) {
                            device const uchar* wp = packed + expert_packed_base
                                                   + ulong(gn) * packed_row_stride + ulong(g) * 16ul;
                            device const half* xr = x_gathered + ulong(row_start + lm) * ulong(in_dim)
                                                  + ulong(g * MXFP4T_BK);
                            float d = 0.0f;
                            for (uint b = 0u; b < 16u; ++b) {
                                uchar byte = wp[b];
                                d = fma(float(xr[2u * b]), float(MXFP4T_E2M1_F16[byte & 0xFu]), d);
                                d = fma(float(xr[2u * b + 1u]), float(MXFP4T_E2M1_F16[byte >> 4u]), d);
                            }
                            sum += mxfp4t_scale_f32(d, e);
                        }
                    }
                }
                if constexpr (IS_W1) {
                    sum = mxfp4t_eval_single_act(sum, p.act_kind, p.clamp_scale);
                } else {
                    sum *= grouped_weights[row_start + lm];
                }
                ulong out_idx = ulong(row_start + lm) * ulong(out_dim) + ulong(gn);
                if (f16_out) {
                    reinterpret_cast<device half*>(out)[out_idx] =
                        isnan(sum) ? half(sum) : half(clamp(sum, -65504.0f, 65504.0f));
                } else if (bf16_out) {
                    reinterpret_cast<device ushort*>(out)[out_idx] = mxfp4t_f32_to_bf16(sum);
                } else {
                    reinterpret_cast<device float*>(out)[out_idx] = sum;
                }
            }
        }
    }
}

template [[host_name("moe_gemm_w1_single_mxfp4_tensor_m64")]]
kernel void moe_gemm_mxfp4_tensor_impl<64u, true>(
    device const half*, device const uchar*, device const uchar*, device const uint4*,
    device const float*, device uchar*, constant Mxfp4TensorMoeParams&, uint2, uint);

template [[host_name("moe_gemm_w1_single_mxfp4_tensor_m32")]]
kernel void moe_gemm_mxfp4_tensor_impl<32u, true>(
    device const half*, device const uchar*, device const uchar*, device const uint4*,
    device const float*, device uchar*, constant Mxfp4TensorMoeParams&, uint2, uint);

template [[host_name("moe_gemm_w1_single_mxfp4_tensor_m16")]]
kernel void moe_gemm_mxfp4_tensor_impl<16u, true>(
    device const half*, device const uchar*, device const uchar*, device const uint4*,
    device const float*, device uchar*, constant Mxfp4TensorMoeParams&, uint2, uint);

template [[host_name("moe_gemm_w2_mxfp4_tensor_m64")]]
kernel void moe_gemm_mxfp4_tensor_impl<64u, false>(
    device const half*, device const uchar*, device const uchar*, device const uint4*,
    device const float*, device uchar*, constant Mxfp4TensorMoeParams&, uint2, uint);

template [[host_name("moe_gemm_w2_mxfp4_tensor_m32")]]
kernel void moe_gemm_mxfp4_tensor_impl<32u, false>(
    device const half*, device const uchar*, device const uchar*, device const uint4*,
    device const float*, device uchar*, constant Mxfp4TensorMoeParams&, uint2, uint);

template [[host_name("moe_gemm_w2_mxfp4_tensor_m16")]]
kernel void moe_gemm_mxfp4_tensor_impl<16u, false>(
    device const half*, device const uchar*, device const uchar*, device const uint4*,
    device const float*, device uchar*, constant Mxfp4TensorMoeParams&, uint2, uint);
