// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense GGML (`Q8_0`, `Q5_K`,
// `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`) linear projection
// kernels (`genie-tensor.metallib`).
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
#include "nn_ggml_dequant_tables.h"

using namespace metal;
using namespace mpp::tensor_ops;

#define GGML_LINT_INLINE inline __attribute__((always_inline))

constant uint GGML_LINT_BN = 64u;
constant uint GGML_LINT_BK = 32u;
constant uint GGML_LINT_SWIZZLE_M = 8u;
constant ulong GGML_LINT_Q8_0_BLOCK_BYTES = 34ul;
constant ulong GGML_LINT_Q5_K_BLOCK_BYTES = 176ul;
constant ulong GGML_LINT_Q6_K_BLOCK_BYTES = 210ul;
constant ulong GGML_LINT_Q4_K_BLOCK_BYTES = 144ul;
constant ulong GGML_LINT_IQ4_XS_BLOCK_BYTES = 136ul;
constant ulong GGML_LINT_IQ4_NL_BLOCK_BYTES = 18ul;
constant ulong GGML_LINT_IQ3_S_BLOCK_BYTES = 110ul;
constant ulong GGML_LINT_Q2_0_BLOCK_BYTES = 18ul;

static constant char GGML_LINT_KVALUES_IQ4_NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static constant ushort GGML_LINT_IQ3_S_GRID[512] = {
    0x1111u, 0x1113u, 0x1115u, 0x111Bu, 0x111Fu, 0x1131u, 0x1133u, 0x1135u, 0x1139u, 0x113Du, 0x1151u, 0x1153u,
    0x115Bu, 0x1177u, 0x1191u, 0x1195u, 0x119Bu, 0x119Fu, 0x11B3u, 0x11B7u, 0x11D1u, 0x11D5u, 0x11F3u, 0x11F9u,
    0x11FFu, 0x1311u, 0x1313u, 0x1315u, 0x1319u, 0x1331u, 0x1333u, 0x133Bu, 0x1351u, 0x1357u, 0x135Fu, 0x1373u,
    0x137Bu, 0x1399u, 0x13D3u, 0x13DBu, 0x13F5u, 0x1511u, 0x1513u, 0x151Bu, 0x151Fu, 0x1531u, 0x1537u, 0x153Du,
    0x1553u, 0x155Bu, 0x1571u, 0x1579u, 0x1595u, 0x159Bu, 0x159Fu, 0x15B3u, 0x15B7u, 0x15F1u, 0x15F7u, 0x1717u,
    0x1733u, 0x173Bu, 0x1751u, 0x1755u, 0x1773u, 0x1777u, 0x177Du, 0x1799u, 0x17B1u, 0x17B5u, 0x17DFu, 0x17F3u,
    0x17FBu, 0x1911u, 0x1937u, 0x193Fu, 0x1953u, 0x1959u, 0x1975u, 0x1991u, 0x1997u, 0x19B3u, 0x19F1u, 0x1B15u,
    0x1B19u, 0x1B51u, 0x1B55u, 0x1B5Du, 0x1B77u, 0x1B93u, 0x1B9Bu, 0x1B9Fu, 0x1BDDu, 0x1BF7u, 0x1D1Du, 0x1D33u,
    0x1D37u, 0x1D73u, 0x1DB5u, 0x1DF3u, 0x1F11u, 0x1F15u, 0x1F19u, 0x1F51u, 0x1F55u, 0x1F5Du, 0x1F77u, 0x1FB1u,
    0x1FB9u, 0x3111u, 0x3113u, 0x3115u, 0x3119u, 0x3131u, 0x3133u, 0x3137u, 0x313Bu, 0x313Fu, 0x3151u, 0x3155u,
    0x3173u, 0x3179u, 0x317Du, 0x31B9u, 0x31BDu, 0x31D3u, 0x31F5u, 0x3311u, 0x3313u, 0x3317u, 0x331Du, 0x3331u,
    0x3339u, 0x3353u, 0x3371u, 0x3377u, 0x3393u, 0x33B1u, 0x33B5u, 0x33F1u, 0x33FDu, 0x3511u, 0x3535u, 0x353Bu,
    0x353Fu, 0x3551u, 0x3559u, 0x3575u, 0x3591u, 0x3597u, 0x35BBu, 0x35D1u, 0x35F5u, 0x3713u, 0x3719u, 0x371Fu,
    0x3731u, 0x3737u, 0x3753u, 0x375Fu, 0x3771u, 0x3779u, 0x3793u, 0x37D5u, 0x37F1u, 0x3917u, 0x391Bu, 0x3935u,
    0x3939u, 0x3973u, 0x3977u, 0x3995u, 0x399Du, 0x39B1u, 0x39B9u, 0x3B13u, 0x3B31u, 0x3B37u, 0x3B53u, 0x3B71u,
    0x3B75u, 0x3BB3u, 0x3D51u, 0x3D59u, 0x3D5Fu, 0x3D99u, 0x3D9Du, 0x3F13u, 0x3F17u, 0x3F31u, 0x3F35u, 0x3F53u,
    0x3F7Bu, 0x3F93u, 0x3FD5u, 0x3FF1u, 0x5111u, 0x5113u, 0x5117u, 0x511Bu, 0x511Fu, 0x5131u, 0x5135u, 0x5139u,
    0x513Du, 0x5153u, 0x5157u, 0x515Fu, 0x5171u, 0x5175u, 0x5193u, 0x5197u, 0x519Bu, 0x51B1u, 0x51B5u, 0x51DFu,
    0x51F1u, 0x51F7u, 0x51FBu, 0x5311u, 0x5315u, 0x5331u, 0x5337u, 0x533Fu, 0x5355u, 0x535Bu, 0x5373u, 0x5379u,
    0x5395u, 0x53B3u, 0x5513u, 0x5519u, 0x551Fu, 0x5553u, 0x5557u, 0x5571u, 0x557Fu, 0x5593u, 0x55B7u, 0x55BFu,
    0x55F3u, 0x55F9u, 0x5711u, 0x5715u, 0x571Bu, 0x5733u, 0x5755u, 0x5759u, 0x5773u, 0x5777u, 0x5795u, 0x57B1u,
    0x57DDu, 0x5913u, 0x591Fu, 0x5951u, 0x5957u, 0x5975u, 0x597Bu, 0x5993u, 0x59F5u, 0x59FBu, 0x5B19u, 0x5B33u,
    0x5B55u, 0x5B7Fu, 0x5B91u, 0x5BB7u, 0x5BF1u, 0x5D11u, 0x5D15u, 0x5D1Fu, 0x5D53u, 0x5DBBu, 0x5DD3u, 0x5F1Bu,
    0x5F33u, 0x5F5Du, 0x5F71u, 0x5F97u, 0x5FB1u, 0x7115u, 0x7133u, 0x7137u, 0x713Bu, 0x713Fu, 0x7155u, 0x7173u,
    0x7177u, 0x717Bu, 0x7195u, 0x7199u, 0x719Fu, 0x71B3u, 0x71D7u, 0x71F3u, 0x7313u, 0x7317u, 0x731Bu, 0x7339u,
    0x7353u, 0x7357u, 0x7391u, 0x73D1u, 0x73F5u, 0x73FDu, 0x7511u, 0x7535u, 0x7551u, 0x7575u, 0x7579u, 0x75B1u,
    0x7713u, 0x7731u, 0x7739u, 0x7753u, 0x7757u, 0x775Fu, 0x7771u, 0x7793u, 0x7797u, 0x779Fu, 0x77BBu, 0x77F7u,
    0x7917u, 0x7933u, 0x793Du, 0x7955u, 0x7973u, 0x79B5u, 0x79D1u, 0x79D9u, 0x7B13u, 0x7B31u, 0x7B35u, 0x7B5Bu,
    0x7B75u, 0x7B99u, 0x7BBDu, 0x7BF7u, 0x7D3Du, 0x7D93u, 0x7F13u, 0x7F17u, 0x7F51u, 0x7F55u, 0x7F7Bu, 0x9111u,
    0x9119u, 0x9135u, 0x9151u, 0x9159u, 0x915Fu, 0x9175u, 0x9193u, 0x91B1u, 0x91F1u, 0x9315u, 0x931Fu, 0x9333u,
    0x9337u, 0x9355u, 0x9371u, 0x937Bu, 0x9397u, 0x93B3u, 0x93BBu, 0x9513u, 0x9517u, 0x9531u, 0x953Bu, 0x9553u,
    0x9577u, 0x9591u, 0x95BFu, 0x95D5u, 0x95F1u, 0x9719u, 0x9733u, 0x9737u, 0x9751u, 0x9755u, 0x9773u, 0x977Bu,
    0x9911u, 0x9915u, 0x9959u, 0x997Fu, 0x9991u, 0x99F3u, 0x9B1Bu, 0x9B1Fu, 0x9B53u, 0x9BD5u, 0x9D37u, 0x9D79u,
    0x9DD1u, 0x9F31u, 0x9F3Bu, 0x9F71u, 0x9F97u, 0x9FB3u, 0xB115u, 0xB131u, 0xB139u, 0xB155u, 0xB191u, 0xB199u,
    0xB19Fu, 0xB1B5u, 0xB1DDu, 0xB1F9u, 0xB313u, 0xB317u, 0xB31Bu, 0xB335u, 0xB353u, 0xB375u, 0xB3F5u, 0xB511u,
    0xB533u, 0xB557u, 0xB571u, 0xB57Du, 0xB5B7u, 0xB715u, 0xB71Fu, 0xB731u, 0xB75Fu, 0xB799u, 0xB7B3u, 0xB7DBu,
    0xB7F7u, 0xB913u, 0xB919u, 0xB951u, 0xB975u, 0xB99Du, 0xBB35u, 0xBB5Du, 0xBBB3u, 0xBBB7u, 0xBD95u, 0xBF15u,
    0xBF19u, 0xBF55u, 0xD133u, 0xD137u, 0xD13Bu, 0xD173u, 0xD177u, 0xD1D1u, 0xD311u, 0xD351u, 0xD35Fu, 0xD3D9u,
    0xD535u, 0xD579u, 0xD595u, 0xD5BBu, 0xD5D5u, 0xD5F1u, 0xD711u, 0xD739u, 0xD753u, 0xD791u, 0xD95Bu, 0xD997u,
    0xD9D5u, 0xDB11u, 0xDB17u, 0xDB79u, 0xDBD1u, 0xDD1Bu, 0xDD91u, 0xDF33u, 0xDF37u, 0xF111u, 0xF119u, 0xF11Fu,
    0xF151u, 0xF155u, 0xF17Du, 0xF191u, 0xF1B9u, 0xF1D5u, 0xF315u, 0xF333u, 0xF359u, 0xF397u, 0xF39Bu, 0xF513u,
    0xF519u, 0xF531u, 0xF53Du, 0xF553u, 0xF571u, 0xF5B3u, 0xF715u, 0xF775u, 0xF77Bu, 0xF7B7u, 0xF913u, 0xF91Bu,
    0xF937u, 0xF951u, 0xF9B1u, 0xFB55u, 0xFB95u, 0xFD15u, 0xFD73u, 0xFF11u
};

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

// ===========================================================================
// 3. Dense `Q6_K` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_q6_k_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const uint sc_half = wk >> 4u;
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_LINT_Q6_K_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_LINT_Q6_K_BLOCK_BYTES;
        const float d = valid_col ? ggml_lint_load_f16(blk_ptr + 208ul) : 0.0f;
        const ulong sb_k_base = ulong(sb) * 256ul;

        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            packed_uchar4 qh0 = packed_uchar4(0u);
            packed_uchar4 qh1 = packed_uchar4(0u);
            packed_uchar4 qh2 = packed_uchar4(0u);
            packed_uchar4 qh3 = packed_uchar4(0u);
            if (valid_col) {
                device const packed_uchar4* qhp =
                    reinterpret_cast<device const packed_uchar4*>(blk_ptr + 128ul + ulong(h * 32u + wk));
                qh0 = qhp[0];
                qh1 = qhp[1];
                qh2 = qhp[2];
                qh3 = qhp[3];
            }

            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                if (valid_col) {
                    const float sc = float(*reinterpret_cast<device const char*>(
                        blk_ptr + 192ul + ulong(h * 8u + q * 2u + sc_half)));
                    const float ds = d * sc;
                    const uint qh_shift = q * 2u;
                    const bool is_hi = (q >> 1u) != 0u;
                    device const packed_uchar4* qlp = reinterpret_cast<device const packed_uchar4*>(
                        blk_ptr + ulong(h * 64u + (q & 1u) * 32u + wk));

                    #define GGML_Q6K_TENSOR_QUAD(U, QH) \
                        { \
                            const packed_uchar4 vl = qlp[(U)]; \
                            const int v0 = int((is_hi ? uint(vl[0] >> 4u) : uint(vl[0] & 0x0Fu)) | (((uint((QH)[0]) >> qh_shift) & 3u) << 4u)) - 32; \
                            const int v1 = int((is_hi ? uint(vl[1] >> 4u) : uint(vl[1] & 0x0Fu)) | (((uint((QH)[1]) >> qh_shift) & 3u) << 4u)) - 32; \
                            const int v2 = int((is_hi ? uint(vl[2] >> 4u) : uint(vl[2] & 0x0Fu)) | (((uint((QH)[2]) >> qh_shift) & 3u) << 4u)) - 32; \
                            const int v3 = int((is_hi ? uint(vl[3] >> 4u) : uint(vl[3] & 0x0Fu)) | (((uint((QH)[3]) >> qh_shift) & 3u) << 4u)) - 32; \
                            w_dst[(U)] = half4(float4(float(v0), float(v1), float(v2), float(v3)) * ds); \
                        }
                    GGML_Q6K_TENSOR_QUAD(0u, qh0)
                    GGML_Q6K_TENSOR_QUAD(1u, qh1)
                    GGML_Q6K_TENSOR_QUAD(2u, qh2)
                    GGML_Q6K_TENSOR_QUAD(3u, qh3)
                    #undef GGML_Q6K_TENSOR_QUAD
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint sub_idx = h * 4u + q;
                    auto lop = tensor(x_tile + sb_k_base + ulong(sub_idx * GGML_LINT_BK),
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

template [[host_name("ggml_q6_k_f16_matmul_tensor_m16")]]
kernel void ggml_q6_k_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q6_k_f16_matmul_tensor_m32")]]
kernel void ggml_q6_k_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q6_k_f16_matmul_tensor_m64")]]
kernel void ggml_q6_k_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 4. Dense `Q4_K` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

GGML_LINT_INLINE void ggml_lint_q4k_stage_sub32(
    packed_uchar4 qs0,
    packed_uchar4 qs1,
    packed_uchar4 qs2,
    packed_uchar4 qs3,
    bool is_hi,
    float dl,
    float ml,
    threadgroup half4* w_dst
) {
    const float4 vdl = float4(dl);
    const float4 vneg_ml = float4(-ml);
    #define GGML_Q4K_STAGE_QUAD(IDX, QS) \
        { \
            const float4 qf = is_hi \
                ? float4(float((QS)[0] >> 4u), float((QS)[1] >> 4u), float((QS)[2] >> 4u), float((QS)[3] >> 4u)) \
                : float4(float((QS)[0] & 0x0Fu), float((QS)[1] & 0x0Fu), float((QS)[2] & 0x0Fu), float((QS)[3] & 0x0Fu)); \
            w_dst[(IDX)] = half4(fma(vdl, qf, vneg_ml)); \
        }
    GGML_Q4K_STAGE_QUAD(0u, qs0)
    GGML_Q4K_STAGE_QUAD(1u, qs1)
    GGML_Q4K_STAGE_QUAD(2u, qs2)
    GGML_Q4K_STAGE_QUAD(3u, qs3)
    #undef GGML_Q4K_STAGE_QUAD
}

template <uint BM>
kernel void ggml_q4_k_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_LINT_Q4_K_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_LINT_Q4_K_BLOCK_BYTES;
        float d = 0.0f;
        float dmin = 0.0f;
        uchar4 sc_03 = uchar4(0u);
        uchar4 mn_03 = uchar4(0u);
        uchar4 sc_47 = uchar4(0u);
        uchar4 mn_47 = uchar4(0u);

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
                    blk_ptr + 16ul + ulong(p) * 32ul + ulong(wk));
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

            if (valid_col) {
                ggml_lint_q4k_stage_sub32(qs0, qs1, qs2, qs3, false, d * float(sc_a), dmin * float(mn_a), w_dst);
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

            if (valid_col) {
                ggml_lint_q4k_stage_sub32(qs0, qs1, qs2, qs3, true, d * float(sc_b), dmin * float(mn_b), w_dst);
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

template [[host_name("ggml_q4_k_f16_matmul_tensor_m16")]]
kernel void ggml_q4_k_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q4_k_f16_matmul_tensor_m32")]]
kernel void ggml_q4_k_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q4_k_f16_matmul_tensor_m64")]]
kernel void ggml_q4_k_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 5. Dense `IQ4_XS` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_iq4_xs_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const bool is_hi = (wk != 0u);
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_LINT_IQ4_XS_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_LINT_IQ4_XS_BLOCK_BYTES;
        float d = 0.0f;
        ushort scales_h = 0u;
        packed_uchar4 scales_l = packed_uchar4(0u);
        if (valid_col) {
            d = ggml_lint_load_f16(blk_ptr);
            scales_h = *reinterpret_cast<device const ushort*>(blk_ptr + 2ul);
            scales_l = *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 4ul);
        }
        const ulong sb_k_base = ulong(sb) * 256ul;

        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            if (valid_col) {
                const uchar sc_l_byte = scales_l[ib >> 1u];
                const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu)
                    | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
                const float dl = d * float(int(ls) - 32);
                device const packed_uchar4* qs4 =
                    reinterpret_cast<device const packed_uchar4*>(blk_ptr + 8ul + ulong(ib) * 16ul);
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const packed_uchar4 v = qs4[u];
                    const float4 qf = is_hi
                        ? float4(
                            float(GGML_LINT_KVALUES_IQ4_NL[v[0] >> 4u]),
                            float(GGML_LINT_KVALUES_IQ4_NL[v[1] >> 4u]),
                            float(GGML_LINT_KVALUES_IQ4_NL[v[2] >> 4u]),
                            float(GGML_LINT_KVALUES_IQ4_NL[v[3] >> 4u]))
                        : float4(
                            float(GGML_LINT_KVALUES_IQ4_NL[v[0] & 0x0Fu]),
                            float(GGML_LINT_KVALUES_IQ4_NL[v[1] & 0x0Fu]),
                            float(GGML_LINT_KVALUES_IQ4_NL[v[2] & 0x0Fu]),
                            float(GGML_LINT_KVALUES_IQ4_NL[v[3] & 0x0Fu]));
                    w_dst[u] = half4(qf * dl);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto lop = tensor(x_tile + sb_k_base + ulong(ib * GGML_LINT_BK),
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

template [[host_name("ggml_iq4_xs_f16_matmul_tensor_m16")]]
kernel void ggml_iq4_xs_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_iq4_xs_f16_matmul_tensor_m32")]]
kernel void ggml_iq4_xs_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_iq4_xs_f16_matmul_tensor_m64")]]
kernel void ggml_iq4_xs_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 6. Dense `IQ4_NL` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_iq4_nl_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const bool is_hi = (wk != 0u);
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_blocks = in_features >> 5u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_LINT_IQ4_NL_BLOCK_BYTES;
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
            device const uchar* blk_ptr = w_col_base + ulong(b) * GGML_LINT_IQ4_NL_BLOCK_BYTES;
            const float d = ggml_lint_load_f16(blk_ptr);
            device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(blk_ptr + 2ul);
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const packed_uchar4 v = qs4[u];
                const float4 qf = is_hi
                    ? float4(
                        float(GGML_LINT_KVALUES_IQ4_NL[v[0] >> 4u]),
                        float(GGML_LINT_KVALUES_IQ4_NL[v[1] >> 4u]),
                        float(GGML_LINT_KVALUES_IQ4_NL[v[2] >> 4u]),
                        float(GGML_LINT_KVALUES_IQ4_NL[v[3] >> 4u]))
                    : float4(
                        float(GGML_LINT_KVALUES_IQ4_NL[v[0] & 0x0Fu]),
                        float(GGML_LINT_KVALUES_IQ4_NL[v[1] & 0x0Fu]),
                        float(GGML_LINT_KVALUES_IQ4_NL[v[2] & 0x0Fu]),
                        float(GGML_LINT_KVALUES_IQ4_NL[v[3] & 0x0Fu]));
                w_dst[u] = half4(qf * d);
            }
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

template [[host_name("ggml_iq4_nl_f16_matmul_tensor_m16")]]
kernel void ggml_iq4_nl_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_iq4_nl_f16_matmul_tensor_m32")]]
kernel void ggml_iq4_nl_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_iq4_nl_f16_matmul_tensor_m64")]]
kernel void ggml_iq4_nl_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 7. Dense `IQ3_S` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_iq3_s_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const uint q_base = wk >> 2u; // 0 or 4
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_LINT_IQ3_S_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_LINT_IQ3_S_BLOCK_BYTES;
        float d = 0.0f;
        packed_uchar4 qh_lo = packed_uchar4(0u);
        packed_uchar4 qh_hi = packed_uchar4(0u);
        packed_uchar4 sc_all = packed_uchar4(0u);
        if (valid_col) {
            d = ggml_lint_load_f16(blk_ptr);
            qh_lo = *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 66ul);
            qh_hi = *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 70ul);
            sc_all = *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 106ul);
        }
        const ulong sb_k_base = ulong(sb) * 256ul;

        #pragma unroll
        for (uint ib32 = 0u; ib32 < 8u; ++ib32) {
            if (valid_col) {
                const uchar sc_byte = sc_all[ib32 >> 1u];
                const uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_byte & 0x0Fu) : uint(sc_byte >> 4u);
                const float db = d * float(1u + 2u * sc4);
                const uchar qh_b = (ib32 < 4u) ? qh_lo[ib32] : qh_hi[ib32 - 4u];
                const packed_uchar4 qsv = *reinterpret_cast<device const packed_uchar4*>(
                    blk_ptr + 2ul + ulong(ib32 * 8u + q_base));
                device const uchar* sp = blk_ptr + 74ul + ulong(ib32 * 4u + (q_base >> 1u));
                const uchar s0 = sp[0];
                const uchar s1 = sp[1];

                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const uint q = q_base + u;
                    const uint idx = uint(qsv[u]) | (((uint(qh_b) >> q) & 1u) << 8u);
                    const ushort g = GGML_LINT_IQ3_S_GRID[idx];
                    const uchar sbyte = (u < 2u) ? s0 : s1;
                    const uint sh = (u & 1u) * 4u;
                    const float v0 = float((g >> 0u) & 0x0Fu) * ((((sbyte >> (sh + 0u)) & 1u) != 0u) ? -1.0f : 1.0f);
                    const float v1 = float((g >> 4u) & 0x0Fu) * ((((sbyte >> (sh + 1u)) & 1u) != 0u) ? -1.0f : 1.0f);
                    const float v2 = float((g >> 8u) & 0x0Fu) * ((((sbyte >> (sh + 2u)) & 1u) != 0u) ? -1.0f : 1.0f);
                    const float v3 = float((g >> 12u) & 0x0Fu) * ((((sbyte >> (sh + 3u)) & 1u) != 0u) ? -1.0f : 1.0f);
                    w_dst[u] = half4(float4(v0, v1, v2, v3) * db);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto lop = tensor(x_tile + sb_k_base + ulong(ib32 * GGML_LINT_BK),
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

template [[host_name("ggml_iq3_s_f16_matmul_tensor_m16")]]
kernel void ggml_iq3_s_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_iq3_s_f16_matmul_tensor_m32")]]
kernel void ggml_iq3_s_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_iq3_s_f16_matmul_tensor_m64")]]
kernel void ggml_iq3_s_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 8. Dense `Q2_0` Apple10 Metal 4 `matmul2d` (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`)
// ===========================================================================

template <uint BM>
kernel void ggml_q2_0_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const uint qs_half_off = wk >> 2u; // 0 or 4 bytes within each 8-byte sub-step
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_blocks = in_features >> 6u;
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_LINT_Q2_0_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint b = 0u; b < num_blocks; ++b) {
        float d = 0.0f;
        packed_uchar4 q_sub0 = packed_uchar4(0u);
        packed_uchar4 q_sub1 = packed_uchar4(0u);
        if (valid_col) {
            device const uchar* blk_ptr = w_col_base + ulong(b) * GGML_LINT_Q2_0_BLOCK_BYTES;
            d = ggml_lint_load_f16(blk_ptr);
            q_sub0 = *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 2ul + ulong(qs_half_off));
            q_sub1 = *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 10ul + ulong(qs_half_off));
        }

        // Sub-step 0: elements 0..31 of 64-element Q2_0 block
        if (valid_col) {
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const uchar v = q_sub0[u];
                w_dst[u] = half4(float4(
                    float(int((v >> 0u) & 3u) - 1),
                    float(int((v >> 2u) & 3u) - 1),
                    float(int((v >> 4u) & 3u) - 1),
                    float(int((v >> 6u) & 3u) - 1)) * d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto lop = tensor(x_tile + ulong(b) * 64ul,
                              dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                              array<int, 2>({1, int(in_features)}));
            auto rop = tensor(w_tile,
                              dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                              array<int, 2>({1, int(GGML_LINT_BK)}));
            op.run(lop, rop, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-step 1: elements 32..63 of 64-element Q2_0 block
        if (valid_col) {
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const uchar v = q_sub1[u];
                w_dst[u] = half4(float4(
                    float(int((v >> 0u) & 3u) - 1),
                    float(int((v >> 2u) & 3u) - 1),
                    float(int((v >> 4u) & 3u) - 1),
                    float(int((v >> 6u) & 3u) - 1)) * d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto lop = tensor(x_tile + ulong(b) * 64ul + 32ul,
                              dextents<int32_t, 2>(int(GGML_LINT_BK), int(tile_rows)),
                              array<int, 2>({1, int(in_features)}));
            auto rop = tensor(w_tile,
                              dextents<int32_t, 2>(int(GGML_LINT_BK), int(GGML_LINT_BN)),
                              array<int, 2>({1, int(GGML_LINT_BK)}));
            op.run(lop, rop, acc);
        }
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

template [[host_name("ggml_q2_0_f16_matmul_tensor_m16")]]
kernel void ggml_q2_0_f16_matmul_tensor_impl<16u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q2_0_f16_matmul_tensor_m32")]]
kernel void ggml_q2_0_f16_matmul_tensor_impl<32u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

template [[host_name("ggml_q2_0_f16_matmul_tensor_m64")]]
kernel void ggml_q2_0_f16_matmul_tensor_impl<64u>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint2, uint);

// ===========================================================================
// 9-16. Low-Bit 256-Elem Super-Block Apple10 Metal 4 `matmul2d` (+24)
//       (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`)
//       Tile: `BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 32`, `w_tile = 4,096 B`.
// ===========================================================================

template <uint BM, uint FMT>
kernel void ggml_sb256_new8_f16_matmul_tensor_impl(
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

    alignas(16) threadgroup half w_tile[GGML_LINT_BN * GGML_LINT_BK];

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

    const uint b_row = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const uint half16 = wk >> 4u;
    const bool valid_col = (n_base + b_row) < out_features;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + b_row * GGML_LINT_BK + wk);

    const uint num_sb = in_features >> 8u;
    const ulong blk_bytes = ggml_sb256_lowbit_block_bytes<FMT>();
    const ulong base_off = ggml_lint_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * blk_bytes;
    const ulong global_col = ulong(params.start_row) + ulong(n_base + b_row);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * blk_bytes;
        GgmlSb256LowbitHeader hdr{};
        if (valid_col) {
            hdr = ggml_sb256_lowbit_load_sb_header<FMT>(blk_ptr);
        }
        const ulong sb_k_base = ulong(sb) * 256ul;

        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            if (valid_col) {
                const uint sub16 = ib * 2u + half16;
                float4 w4[4];
                ggml_sb256_lowbit_decode_sub16_hdr<FMT>(blk_ptr, hdr, sub16, w4);
                w_dst[0] = half4(w4[0]);
                w_dst[1] = half4(w4[1]);
                w_dst[2] = half4(w4[2]);
                w_dst[3] = half4(w4[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto lop = tensor(x_tile + sb_k_base + ulong(ib * GGML_LINT_BK),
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

#define GGML_SB256_LOWBIT_TENSOR_INST(STEM, TAG) \
    template [[host_name("ggml_" #STEM "_f16_matmul_tensor_m16")]] \
    kernel void ggml_sb256_new8_f16_matmul_tensor_impl<16u, TAG>( \
        device const half*, device const uchar*, device float*, \
        constant GgmlLinearParams&, uint2, uint); \
    template [[host_name("ggml_" #STEM "_f16_matmul_tensor_m32")]] \
    kernel void ggml_sb256_new8_f16_matmul_tensor_impl<32u, TAG>( \
        device const half*, device const uchar*, device float*, \
        constant GgmlLinearParams&, uint2, uint); \
    template [[host_name("ggml_" #STEM "_f16_matmul_tensor_m64")]] \
    kernel void ggml_sb256_new8_f16_matmul_tensor_impl<64u, TAG>( \
        device const half*, device const uchar*, device float*, \
        constant GgmlLinearParams&, uint2, uint);

GGML_SB256_LOWBIT_TENSOR_INST(iq3_xxs, GGML_SB256_LOWBIT_IQ3_XXS)
GGML_SB256_LOWBIT_TENSOR_INST(iq2_s,   GGML_SB256_LOWBIT_IQ2_S)
GGML_SB256_LOWBIT_TENSOR_INST(iq2_xs,  GGML_SB256_LOWBIT_IQ2_XS)
GGML_SB256_LOWBIT_TENSOR_INST(iq2_xxs, GGML_SB256_LOWBIT_IQ2_XXS)
GGML_SB256_LOWBIT_TENSOR_INST(iq1_m,   GGML_SB256_LOWBIT_IQ1_M)
GGML_SB256_LOWBIT_TENSOR_INST(iq1_s,   GGML_SB256_LOWBIT_IQ1_S)
GGML_SB256_LOWBIT_TENSOR_INST(q2_k,    GGML_SB256_LOWBIT_Q2_K)
GGML_SB256_LOWBIT_TENSOR_INST(q3_k,    GGML_SB256_LOWBIT_Q3_K)

#undef GGML_SB256_LOWBIT_TENSOR_INST
