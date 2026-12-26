// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` affine Q3G64 grouped 512-expert
// single-matrix MoE GEMM kernels (`genie-tensor.metallib`, `{64, 32, 16}` buckets).
//
// Design invariants:
// - `BK = 64` matches the exact Q3G64 quantization group size (`64` weights =
//   `6` `uint32_t` words + `BF16` scale & bias): each of the `128` threads
//   unpacks one exact half-group (`32` weights = `3` `uint32_t` words -> `8 x half4`)
//   with zero duplicate word loads and half the threadgroup barriers vs `BK = 32`.
// - Weight tile is `64 x 64 x 2 B = 8 KiB` TG SRAM (allows 4 concurrent TGs/core
//   on Apple10's 32 KiB TG SRAM).
// - Activations stream directly from device memory (`half` with exact dynamic
//   extent `row_count`) so hardware DMA clamps at `row_count` and `0x7E00`
//   NaN-poisoned padded rows never contaminate valid rows `0..row_count - 1`.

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

#define Q3MOET_INLINE inline __attribute__((always_inline))

constant uint Q3MOET_BK = 64u;
constant uint Q3MOET_BN = 64u;
constant uint Q3MOET_WORDS_PER_GROUP = 6u;

struct Q3MoeTensorExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;
    float clamp_scale;
    uint flags;
    uint pad0;
    uint pad1;
};

Q3MOET_INLINE float q3t_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

Q3MOET_INLINE ushort q3t_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

Q3MOET_INLINE float q3t_clamped_sq_relu(float x, float clamp_scale) {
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

Q3MOET_INLINE float q3t_silu(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x < -80.0f) {
        return 0.0f;
    }
    if (x > 80.0f) {
        return x;
    }
    return x / (1.0f + precise::exp(-x));
}

Q3MOET_INLINE float q3t_eval_single_act(float x, uint act_kind, float clamp_scale) {
    if (act_kind == 6u) {
        return q3t_clamped_sq_relu(x, clamp_scale);
    }
    if (act_kind == 4u) {
        float r = max(x, 0.0f);
        return r * r;
    }
    if (act_kind == 5u) {
        return q3t_silu(x);
    }
    return x;
}

Q3MOET_INLINE void q3t_unpack32_to_half4(threadgroup half4* dst4,
                                         uint u0,
                                         uint u1,
                                         uint u2,
                                         float sc,
                                         float bi) {
    const float4 lo = float4(-65504.0f);
    const float4 hi = float4(65504.0f);
    const float4 s4 = float4(sc);
    const float4 b4 = float4(bi);

    float4 q0 = float4(float((u0 >>  0u) & 7u),
                       float((u0 >>  3u) & 7u),
                       float((u0 >>  6u) & 7u),
                       float((u0 >>  9u) & 7u));
    float4 q1 = float4(float((u0 >> 12u) & 7u),
                       float((u0 >> 15u) & 7u),
                       float((u0 >> 18u) & 7u),
                       float((u0 >> 21u) & 7u));
    float4 q2 = float4(float((u0 >> 24u) & 7u),
                       float((u0 >> 27u) & 7u),
                       float(((u0 >> 30u) & 3u) | ((u1 & 1u) << 2u)),
                       float((u1 >>  1u) & 7u));
    float4 q3 = float4(float((u1 >>  4u) & 7u),
                       float((u1 >>  7u) & 7u),
                       float((u1 >> 10u) & 7u),
                       float((u1 >> 13u) & 7u));
    float4 q4 = float4(float((u1 >> 16u) & 7u),
                       float((u1 >> 19u) & 7u),
                       float((u1 >> 22u) & 7u),
                       float((u1 >> 25u) & 7u));
    float4 q5 = float4(float((u1 >> 28u) & 7u),
                       float(((u1 >> 31u) & 1u) | ((u2 & 3u) << 1u)),
                       float((u2 >>  2u) & 7u),
                       float((u2 >>  5u) & 7u));
    float4 q6 = float4(float((u2 >>  8u) & 7u),
                       float((u2 >> 11u) & 7u),
                       float((u2 >> 14u) & 7u),
                       float((u2 >> 17u) & 7u));
    float4 q7 = float4(float((u2 >> 20u) & 7u),
                       float((u2 >> 23u) & 7u),
                       float((u2 >> 26u) & 7u),
                       float((u2 >> 29u) & 7u));

    dst4[0] = half4(clamp(fma(s4, q0, b4), lo, hi));
    dst4[1] = half4(clamp(fma(s4, q1, b4), lo, hi));
    dst4[2] = half4(clamp(fma(s4, q2, b4), lo, hi));
    dst4[3] = half4(clamp(fma(s4, q3, b4), lo, hi));
    dst4[4] = half4(clamp(fma(s4, q4, b4), lo, hi));
    dst4[5] = half4(clamp(fma(s4, q5, b4), lo, hi));
    dst4[6] = half4(clamp(fma(s4, q6, b4), lo, hi));
    dst4[7] = half4(clamp(fma(s4, q7, b4), lo, hi));
}

template <uint BM, bool IS_W1>
kernel void moe_gemm_q3_g64_tensor_impl(device const half* x_gathered [[buffer(0)]],
                                        device const uint* packed [[buffer(1)]],
                                        device const ushort* scales [[buffer(2)]],
                                        device const ushort* biases [[buffer(3)]],
                                        device const uint4* tiles [[buffer(4)]],
                                        device const float* grouped_weights [[buffer(5)]],
                                        device uchar* out [[buffer(6)]],
                                        constant Q3MoeTensorExecParams& p [[buffer(7)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile = tiles[tg.y];
    uint expert_id = tile.x;
    uint row_start = tile.y;
    uint row_count = min(tile.z, BM);
    uint n_base = tg.x * Q3MOET_BN;
    uint out_dim = IS_W1 ? p.intermediate_size : p.hidden_size;
    uint in_dim = IS_W1 ? p.hidden_size : p.intermediate_size;
    if (n_base >= out_dim || row_count == 0u) {
        return;
    }

    threadgroup half w_tile[Q3MOET_BN * Q3MOET_BK]; // 8 KiB

    constexpr auto desc_set = matmul2d_descriptor(
        int(BM),
        int(Q3MOET_BN),
        int(Q3MOET_BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        int(BM),
        int(Q3MOET_BN),
        int(Q3MOET_BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroups<4>> op_set;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

    device half* x_tile = const_cast<device half*>(x_gathered) + ulong(row_start) * ulong(in_dim);
    auto tA0 = tensor(x_tile,
                      dextents<int32_t, 2>(int(Q3MOET_BK), int(row_count)),
                      array<int, 2>({1, int(in_dim)}));
    auto tW = tensor(w_tile,
                     dextents<int32_t, 2>(int(Q3MOET_BK), int(Q3MOET_BN)),
                     array<int, 2>({1, int(Q3MOET_BK)}));
    auto acc = op_acc.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();

    uint num_groups = in_dim / Q3MOET_BK;
    ulong packed_row_u32 = ulong(num_groups) * ulong(Q3MOET_WORDS_PER_GROUP);
    ulong sb_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(out_dim) * packed_row_u32;
    ulong expert_sb_base = ulong(expert_id) * ulong(out_dim) * sb_row_stride;

    uint b_row = tid >> 1u;
    uint b_half = tid & 1u;
    uint global_n = n_base + b_row;
    bool valid_n = (global_n < out_dim);
    threadgroup half4* dst4 =
        reinterpret_cast<threadgroup half4*>(w_tile + b_row * Q3MOET_BK + b_half * 32u);

    device const uint* w_row_base =
        valid_n ? (packed + expert_packed_base + ulong(global_n) * packed_row_u32) : packed;
    device const ushort* s_row_base =
        valid_n ? (scales + expert_sb_base + ulong(global_n) * sb_row_stride) : scales;
    device const ushort* b_row_base =
        valid_n ? (biases + expert_sb_base + ulong(global_n) * sb_row_stride) : biases;

    for (uint g = 0u; g < num_groups; ++g) {
        if (valid_n) {
            device const uint* wp = w_row_base + ulong(g) * 6ul + ulong(b_half) * 3ul;
            float sc = q3t_bf16_to_f32(s_row_base[g]);
            float bi = q3t_bf16_to_f32(b_row_base[g]);
            q3t_unpack32_to_half4(dst4, wp[0], wp[1], wp[2], sc, bi);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                dst4[i] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + ulong(g * Q3MOET_BK),
                          dextents<int32_t, 2>(int(Q3MOET_BK), int(row_count)),
                          array<int, 2>({1, int(in_dim)}));
        auto rop = tensor(w_tile,
                          dextents<int32_t, 2>(int(Q3MOET_BK), int(Q3MOET_BN)),
                          array<int, 2>({1, int(Q3MOET_BK)}));
        if (g == 0u) {
            op_set.run(lop, rop, acc);
        } else {
            op_acc.run(lop, rop, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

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
                if constexpr (IS_W1) {
                    sum = q3t_eval_single_act(sum, p.act_kind, p.clamp_scale);
                } else {
                    sum *= grouped_weights[row_start + lm];
                }
                ulong out_idx = ulong(row_start + lm) * ulong(out_dim) + ulong(gn);
                if (f16_out) {
                    reinterpret_cast<device half*>(out)[out_idx] =
                        isnan(sum) ? half(sum) : half(clamp(sum, -65504.0f, 65504.0f));
                } else if (bf16_out) {
                    reinterpret_cast<device ushort*>(out)[out_idx] = q3t_f32_to_bf16(sum);
                } else {
                    reinterpret_cast<device float*>(out)[out_idx] = sum;
                }
            }
        }
    }
}

template [[host_name("moe_gemm_w1_single_q3_g64_tensor_m64")]]
kernel void moe_gemm_q3_g64_tensor_impl<64u, true>(
    device const half*, device const uint*, device const ushort*, device const ushort*,
    device const uint4*, device const float*, device uchar*, constant Q3MoeTensorExecParams&,
    uint2, uint);

template [[host_name("moe_gemm_w1_single_q3_g64_tensor_m32")]]
kernel void moe_gemm_q3_g64_tensor_impl<32u, true>(
    device const half*, device const uint*, device const ushort*, device const ushort*,
    device const uint4*, device const float*, device uchar*, constant Q3MoeTensorExecParams&,
    uint2, uint);

template [[host_name("moe_gemm_w1_single_q3_g64_tensor_m16")]]
kernel void moe_gemm_q3_g64_tensor_impl<16u, true>(
    device const half*, device const uint*, device const ushort*, device const ushort*,
    device const uint4*, device const float*, device uchar*, constant Q3MoeTensorExecParams&,
    uint2, uint);

template [[host_name("moe_gemm_w2_q3_g64_tensor_m64")]]
kernel void moe_gemm_q3_g64_tensor_impl<64u, false>(
    device const half*, device const uint*, device const ushort*, device const ushort*,
    device const uint4*, device const float*, device uchar*, constant Q3MoeTensorExecParams&,
    uint2, uint);

template [[host_name("moe_gemm_w2_q3_g64_tensor_m32")]]
kernel void moe_gemm_q3_g64_tensor_impl<32u, false>(
    device const half*, device const uint*, device const ushort*, device const ushort*,
    device const uint4*, device const float*, device uchar*, constant Q3MoeTensorExecParams&,
    uint2, uint);

template [[host_name("moe_gemm_w2_q3_g64_tensor_m16")]]
kernel void moe_gemm_q3_g64_tensor_impl<16u, false>(
    device const half*, device const uint*, device const ushort*, device const ushort*,
    device const uint4*, device const float*, device uchar*, constant Q3MoeTensorExecParams&,
    uint2, uint);
