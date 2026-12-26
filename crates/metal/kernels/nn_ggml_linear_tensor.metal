// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense GGML (`Q8_0`, `Q5_K`)
// linear projection kernels (`genie-tensor.metallib`).
//
// Design invariants:
// - Zero-copy GGUF residency: raw quantized weights reside in whole-shard
//   buffers addressed via `device const uchar*` and 64-bit `ulong` byte offsets
//   (`byte_offset_lo/hi`). All weight reads use 2-byte-safe `half` loads and
//   1-byte-aligned `packed_char4`/`packed_uchar4` loads so `% 4 == 2` row
//   strides (`Q8_0` `K = 288 -> 306 B/row`) and `> 4 GiB` offsets execute
//   cleanly under `MTL_DEBUG_LAYER=1`.
// - Exact dynamic extent activation DMA: `half` activations stream directly
//   from device memory with `dextents<int32_t, 2>(32, tile_rows)` so hardware
//   DMA clamps strictly at `params.rows` and `0x7E00` NaN-poisoned tail rows
//   never contaminate valid outputs.
// - Single-pass `4 KiB` (`64 x 32` half) `w_tile` TG SRAM staging with
//   `execution_simdgroups<4>` (`128` threads/TG), eliminating the two-pass
//   `<= 160 MiB` FP16 DRAM dequantization round-trip on Apple10+.
// - `Q5_K` hoists super-block `d`, `dmin`, unpacked 6-bit scales/mins, and
//   `qh` high-bit bytes in registers across all 8 contiguous `BK = 32`
//   sub-blocks, and reuses `qs` across each low/high-nibble pair.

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

#define GGML_LINT_INLINE inline __attribute__((always_inline))

constant uint GGML_LINT_BN = 64u;
constant uint GGML_LINT_BK = 32u;
constant uint GGML_LINT_SWIZZLE_M = 8u;
constant ulong GGML_LINT_Q8_0_BLOCK_BYTES = 34ul;
constant ulong GGML_LINT_Q5_K_BLOCK_BYTES = 176ul;

struct GgmlLinearParams {
    uint byte_offset_lo;
    uint byte_offset_hi;
    uint rows;
    uint out_features;
    uint in_features;
    uint start_row;
    uint out_stride;
    uint reserved0;
};

GGML_LINT_INLINE ulong ggml_lint_byte_offset(uint lo, uint hi) {
    return (ulong(hi) << 32ul) | ulong(lo);
}

GGML_LINT_INLINE float ggml_lint_load_f16(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

GGML_LINT_INLINE uint2 ggml_lint_swizzle_tile(uint2 gid, uint grid_cols, uint grid_rows) {
    const uint m_block = gid.y / GGML_LINT_SWIZZLE_M;
    const uint m_rem = grid_rows - m_block * GGML_LINT_SWIZZLE_M;
    const uint swizzle = (m_rem < GGML_LINT_SWIZZLE_M) ? m_rem : GGML_LINT_SWIZZLE_M;
    const uint flat = (gid.y % GGML_LINT_SWIZZLE_M) * grid_cols + gid.x;
    const uint col_tile = flat / swizzle;
    const uint row_tile = m_block * GGML_LINT_SWIZZLE_M + (flat % swizzle);
    return uint2(col_tile, row_tile);
}

GGML_LINT_INLINE void ggml_lint_q5k_stage_sub32(
    packed_uchar4 qs0,
    packed_uchar4 qs1,
    packed_uchar4 qs2,
    packed_uchar4 qs3,
    packed_uchar4 qh0,
    packed_uchar4 qh1,
    packed_uchar4 qh2,
    packed_uchar4 qh3,
    bool is_hi,
    uchar qh_mask,
    float dl,
    float ml,
    threadgroup half4* w_dst
) {
    const float4 vdl = float4(dl);
    const float4 vneg_ml = float4(-ml);

    #define GGML_Q5K_STAGE_QUAD(IDX, QS, QH) \
        { \
            const uint q0 = (is_hi ? uint((QS)[0] >> 4u) : uint((QS)[0] & 0x0Fu)) \
                          + (((QH)[0] & qh_mask) != 0u ? 16u : 0u); \
            const uint q1 = (is_hi ? uint((QS)[1] >> 4u) : uint((QS)[1] & 0x0Fu)) \
                          + (((QH)[1] & qh_mask) != 0u ? 16u : 0u); \
            const uint q2 = (is_hi ? uint((QS)[2] >> 4u) : uint((QS)[2] & 0x0Fu)) \
                          + (((QH)[2] & qh_mask) != 0u ? 16u : 0u); \
            const uint q3 = (is_hi ? uint((QS)[3] >> 4u) : uint((QS)[3] & 0x0Fu)) \
                          + (((QH)[3] & qh_mask) != 0u ? 16u : 0u); \
            w_dst[(IDX)] = half4(fma(vdl, float4(float(q0), float(q1), float(q2), float(q3)), vneg_ml)); \
        }

    GGML_Q5K_STAGE_QUAD(0u, qs0, qh0)
    GGML_Q5K_STAGE_QUAD(1u, qs1, qh1)
    GGML_Q5K_STAGE_QUAD(2u, qs2, qh2)
    GGML_Q5K_STAGE_QUAD(3u, qs3, qh3)
    #undef GGML_Q5K_STAGE_QUAD
}

// ===========================================================================
// 1. Dense `Q8_0` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_q8_0_f16_matmul_tensor_impl(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;

    const uint grid_cols = (out_features + GGML_LINT_BN - 1u) / GGML_LINT_BN;
    const uint grid_rows = (rows + BM - 1u) / BM;
    const uint2 swizzled = ggml_lint_swizzle_tile(tg, grid_cols, grid_rows);
    const uint n_base = swizzled.x * GGML_LINT_BN;
    const uint m_base = swizzled.y * BM;
    if (n_base >= out_features || m_base >= rows) {
        return;
    }
    const uint tile_rows = min(BM, rows - m_base);

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK]; // 4,096 B (4 KiB)

    constexpr auto desc = matmul2d_descriptor(
        int(BM),
        int(GGML_LINT_BN),
        int(GGML_LINT_BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    device half* x_tile = const_cast<device half*>(x_half) + ulong(m_base) * ulong(in_features);
    auto tA0 = tensor(x_tile,
                      dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                      array<int, 2>({1, int(in_features)}));
    auto tW = tensor(w_tile,
                     dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                     array<int, 2>({1, int(GGML_LINT_BK)}));

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const uint b_row = tid >> 1u;        // 0..63
    const uint wk = (tid & 1u) * 16u;    // 0 or 16
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_blocks = in_features >> 5u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_LINT_Q8_0_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint b = 0u; b < num_blocks; ++b) {
        if (valid_col) {
            device const uchar* blk_ptr = w_col_base + ulong(b) * GGML_LINT_Q8_0_BLOCK_BYTES;
            const float d = ggml_lint_load_f16(blk_ptr);
            device const packed_char4* qp =
                reinterpret_cast<device const packed_char4*>(blk_ptr + 2ul + ulong(wk));
            const packed_char4 q0 = qp[0];
            const packed_char4 q1 = qp[1];
            const packed_char4 q2 = qp[2];
            const packed_char4 q3 = qp[3];
            w_dst[0] = half4(float4(float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])) * d);
            w_dst[1] = half4(float4(float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])) * d);
            w_dst[2] = half4(float4(float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])) * d);
            w_dst[3] = half4(float4(float(q3[0]), float(q3[1]), float(q3[2]), float(q3[3])) * d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + ulong(b * GGML_LINT_BK),
                          dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                          array<int, 2>({1, int(in_features)}));
        auto rop = tensor(w_tile,
                          dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                          array<int, 2>({1, int(GGML_LINT_BK)}));
        op.run(lop, rop, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint gm = m_base + uint(idx[1]);
            const uint gn = n_base + uint(idx[0]);
            if (gm < rows && gn < out_features) {
                out[ulong(gm) * ulong(out_stride) + ulong(gn)] = acc[i];
            }
        }
    }
}

template [[host_name("ggml_q8_0_f16_matmul_tensor_m16")]]
kernel void ggml_q8_0_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q8_0_f16_matmul_tensor_m32")]]
kernel void ggml_q8_0_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q8_0_f16_matmul_tensor_m64")]]
kernel void ggml_q8_0_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 2. Dense `Q5_K` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_q5_k_f16_matmul_tensor_impl(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;

    const uint grid_cols = (out_features + GGML_LINT_BN - 1u) / GGML_LINT_BN;
    const uint grid_rows = (rows + BM - 1u) / BM;
    const uint2 swizzled = ggml_lint_swizzle_tile(tg, grid_cols, grid_rows);
    const uint n_base = swizzled.x * GGML_LINT_BN;
    const uint m_base = swizzled.y * BM;
    if (n_base >= out_features || m_base >= rows) {
        return;
    }
    const uint tile_rows = min(BM, rows - m_base);

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK]; // 4,096 B (4 KiB)

    constexpr auto desc = matmul2d_descriptor(
        int(BM),
        int(GGML_LINT_BN),
        int(GGML_LINT_BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    device half* x_tile = const_cast<device half*>(x_half) + ulong(m_base) * ulong(in_features);
    auto tA0 = tensor(x_tile,
                      dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                      array<int, 2>({1, int(in_features)}));
    auto tW = tensor(w_tile,
                     dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                     array<int, 2>({1, int(GGML_LINT_BK)}));

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const uint b_row = tid >> 1u;        // 0..63
    const uint wk = (tid & 1u) * 16u;    // 0 or 16
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_LINT_Q5_K_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_LINT_Q5_K_BLOCK_BYTES;
        float d = 0.0f;
        float dmin = 0.0f;
        uchar4 sc_03 = uchar4(0u);
        uchar4 mn_03 = uchar4(0u);
        uchar4 sc_47 = uchar4(0u);
        uchar4 mn_47 = uchar4(0u);
        packed_uchar4 qh0 = packed_uchar4(0u);
        packed_uchar4 qh1 = packed_uchar4(0u);
        packed_uchar4 qh2 = packed_uchar4(0u);
        packed_uchar4 qh3 = packed_uchar4(0u);

        if (valid_col) {
            d = ggml_lint_load_f16(blk_ptr);
            dmin = ggml_lint_load_f16(blk_ptr + 2ul);
            const uchar4 sc_lo = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk_ptr + 4ul));
            const uchar4 mn_lo = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk_ptr + 8ul));
            const uchar4 hi_pk = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk_ptr + 12ul));
            sc_03 = sc_lo & uchar4(63u);
            mn_03 = mn_lo & uchar4(63u);
            sc_47 = (hi_pk & uchar4(0x0Fu)) | ((sc_lo >> 6u) << 4u);
            mn_47 = (hi_pk >> 4u) | ((mn_lo >> 6u) << 4u);

            device const packed_uchar4* qhp =
                reinterpret_cast<device const packed_uchar4*>(blk_ptr + 16ul + ulong(wk));
            qh0 = qhp[0];
            qh1 = qhp[1];
            qh2 = qhp[2];
            qh3 = qhp[3];
        }

        const ulong sb_k_base = ulong(sb) * 256ul;

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            const uint is0 = p * 2u;
            const uint is1 = is0 + 1u;

            packed_uchar4 qs0 = packed_uchar4(0u);
            packed_uchar4 qs1 = packed_uchar4(0u);
            packed_uchar4 qs2 = packed_uchar4(0u);
            packed_uchar4 qs3 = packed_uchar4(0u);
            if (valid_col) {
                device const packed_uchar4* qsp = reinterpret_cast<device const packed_uchar4*>(
                    blk_ptr + 48ul + ulong(p) * 32ul + ulong(wk));
                qs0 = qsp[0];
                qs1 = qsp[1];
                qs2 = qsp[2];
                qs3 = qsp[3];
            }

            uchar sc_a = 0u, mn_a = 0u, sc_b = 0u, mn_b = 0u;
            if (p == 0u) {
                sc_a = sc_03.x; mn_a = mn_03.x;
                sc_b = sc_03.y; mn_b = mn_03.y;
            } else if (p == 1u) {
                sc_a = sc_03.z; mn_a = mn_03.z;
                sc_b = sc_03.w; mn_b = mn_03.w;
            } else if (p == 2u) {
                sc_a = sc_47.x; mn_a = mn_47.x;
                sc_b = sc_47.y; mn_b = mn_47.y;
            } else {
                sc_a = sc_47.z; mn_a = mn_47.z;
                sc_b = sc_47.w; mn_b = mn_47.w;
            }

            // Sub-block `is0` (low nibbles of `qs`)
            if (valid_col) {
                ggml_lint_q5k_stage_sub32(
                    qs0, qs1, qs2, qs3,
                    qh0, qh1, qh2, qh3,
                    false, uchar(1u << is0),
                    d * float(sc_a), dmin * float(mn_a),
                    w_dst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto lop = tensor(x_tile + sb_k_base + ulong(is0 * GGML_LINT_BK),
                                  dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                                  array<int, 2>({1, int(in_features)}));
                auto rop = tensor(w_tile,
                                  dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                                  array<int, 2>({1, int(GGML_LINT_BK)}));
                op.run(lop, rop, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Sub-block `is1` (high nibbles of `qs`)
            if (valid_col) {
                ggml_lint_q5k_stage_sub32(
                    qs0, qs1, qs2, qs3,
                    qh0, qh1, qh2, qh3,
                    true, uchar(1u << is1),
                    d * float(sc_b), dmin * float(mn_b),
                    w_dst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto lop = tensor(x_tile + sb_k_base + ulong(is1 * GGML_LINT_BK),
                                  dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                                  array<int, 2>({1, int(in_features)}));
                auto rop = tensor(w_tile,
                                  dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                                  array<int, 2>({1, int(GGML_LINT_BK)}));
                op.run(lop, rop, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint gm = m_base + uint(idx[1]);
            const uint gn = n_base + uint(idx[0]);
            if (gm < rows && gn < out_features) {
                out[ulong(gm) * ulong(out_stride) + ulong(gn)] = acc[i];
            }
        }
    }
}

template [[host_name("ggml_q5_k_f16_matmul_tensor_m16")]]
kernel void ggml_q5_k_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q5_k_f16_matmul_tensor_m32")]]
kernel void ggml_q5_k_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q5_k_f16_matmul_tensor_m64")]]
kernel void ggml_q5_k_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);
