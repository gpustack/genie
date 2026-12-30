// GGML dense linear projection and embedding gather kernels (`Q8_0`, `Q5_K`,
// `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`).
//
// Zero-copy 2-byte alignment contract:
// - Weights reside in whole-shard buffers addressed via `device const uchar*`
//   and 64-bit `ulong` byte offsets (`byte_offset_lo/hi`).
// - All weight accesses use 2-byte-safe `half` loads (`alignof(half) == 2`)
//   and 1-byte `uchar`/`char` loads so `% 4 == 2` row strides (e.g. `Q8_0`
//   `K = 288 -> 306 B/row`) and non-zero offsets run cleanly under
//   `MTL_DEBUG_LAYER=1`.
//
// Activation precision contract (matches `ggml-metal`):
// - Decode GEMV (`_r1`): FP32 activations (`float`) + FP32 dequant + FP32 `simd_sum`.
// - Skinny HMMA (`_r8`, `2 <= M <= 8`) and direct `64x64x32` HMMA (`_m64`,
//   `9 <= M < 320` and unaligned `N % 64 != 0`): FP16 (`half`) activations +
//   FP16 staged weights -> `simdgroup_half8x8` x `simdgroup_half8x8` ->
//   `simdgroup_float8x8` FP32 accumulators.
// - Embedding gather: FP32 output rows `[token_count, hidden_size]`.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "nn_ggml_dequant_tables.h"

using namespace metal;

#define GGML_LIN_INLINE inline __attribute__((always_inline))

static constant uint GGML_Q8_0_BLOCK_ELEMS = 32u;
static constant ulong GGML_Q8_0_BLOCK_BYTES = 34ul;

static constant uint GGML_Q5_K_BLOCK_ELEMS = 256u;
static constant ulong GGML_Q5_K_BLOCK_BYTES = 176ul;

static constant uint GGML_Q6_K_BLOCK_ELEMS = 256u;
static constant ulong GGML_Q6_K_BLOCK_BYTES = 210ul;

static constant uint GGML_Q4_K_BLOCK_ELEMS = 256u;
static constant ulong GGML_Q4_K_BLOCK_BYTES = 144ul;

static constant uint GGML_IQ4_XS_BLOCK_ELEMS = 256u;
static constant ulong GGML_IQ4_XS_BLOCK_BYTES = 136ul;

static constant ulong GGML_IQ4_NL_BLOCK_BYTES = 18ul;

static constant uint GGML_IQ3_S_BLOCK_ELEMS = 256u;
static constant ulong GGML_IQ3_S_BLOCK_BYTES = 110ul;

static constant ulong GGML_Q2_0_BLOCK_BYTES = 18ul;

static constant char GGML_LIN_KVALUES_IQ4_NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Packed `iq3s_grid` (512 x ushort = 1 KiB): 4 odd nibbles `{1..15}` per entry.
static constant ushort GGML_LIN_IQ3_S_GRID[512] = {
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

static constant uint GGML_SKINNY_BM = 8u;
static constant uint GGML_SKINNY_BN = 16u;
static constant uint GGML_SKINNY_BK = 32u;
static constant uint GGML_SKINNY_STRIDE = 36u;
static constant uint GGML_SKINNY_SGS = 4u;

static constant uint GGML_SKINNY_SB_BM = 8u;
static constant uint GGML_SKINNY_SB_BN = 8u;
static constant uint GGML_SKINNY_SB_BK = 256u;
static constant uint GGML_SKINNY_SB_STRIDE = 264u; // 264 halfs = 528 B (16B aligned, 4-bank shift/row)

static constant uint GGML_M64_BM = 64u;
static constant uint GGML_M64_BN = 64u;
static constant uint GGML_M64_BK = 32u;
static constant uint GGML_M64_ACT_STRIDE = 40u; // 64*40*2 = 5,120 B (16B aligned rows)
static constant uint GGML_M64_W_STRIDE = 36u;   // 64*36*2 = 4,608 B (8B aligned rows)
// Total M64 TG SRAM = 9,728 B (9.50 KiB) -> 3 TGs/core on Apple8 (32 KiB).
static constant uint GGML_M64_SWIZZLE_M = 8u;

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

struct GgmlEmbedParams {
    uint byte_offset_lo;
    uint byte_offset_hi;
    uint token_count;
    uint hidden_size;
    uint vocab_size;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};

struct GgmlGateUpSwigluParams {
    uint out_features;
    uint in_features;
    uint rows;
    uint act_kind;
    uint gate_offset_lo;
    uint gate_offset_hi;
    uint up_offset_lo;
    uint up_offset_hi;
    float swiglu_limit;
    uint gate_fmt;
    uint up_fmt;
    uint _pad2;
};

GGML_LIN_INLINE float ggml_lin_sigmoid(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x >= 0.0f) {
        const float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = precise::exp(x);
    return e / (1.0f + e);
}

GGML_LIN_INLINE float ggml_lin_eval_swiglu(float gate, float up, uint act_kind, float limit) {
    if (act_kind == 3u) {
        const float g = (gate > limit) ? limit : gate;
        const float u = (up < -limit) ? -limit : ((up > limit) ? limit : up);
        return (g * ggml_lin_sigmoid(g)) * u;
    }
    const float sg = gate * ggml_lin_sigmoid(gate);
    if (act_kind == 2u) {
        const float g_c = (sg > limit) ? limit : sg;
        const float u_c = (up < -limit) ? -limit : ((up > limit) ? limit : up);
        return g_c * u_c;
    }
    return sg * up;
}

GGML_LIN_INLINE ulong ggml_lin_byte_offset(uint lo, uint hi) {
    return (ulong(hi) << 32ul) | ulong(lo);
}

GGML_LIN_INLINE float ggml_lin_load_f16(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

GGML_LIN_INLINE uchar2 ggml_lin_scale_min_k4(uint j, device const uchar* q) {
    if (j < 4u) {
        return uchar2(uchar(q[j] & 63u), uchar(q[j + 4u] & 63u));
    }
    return uchar2(
        uchar((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6u) << 4u)),
        uchar((q[j + 4u] >> 4u) | ((q[j] >> 6u) << 4u))
    );
}

GGML_LIN_INLINE uint2 ggml_m64_swizzle_tile(uint2 gid, uint grid_cols, uint grid_rows) {
    const uint m_block = gid.y / GGML_M64_SWIZZLE_M;
    const uint m_rem = grid_rows - m_block * GGML_M64_SWIZZLE_M;
    const uint swizzle = (m_rem < GGML_M64_SWIZZLE_M) ? m_rem : GGML_M64_SWIZZLE_M;
    const uint flat = (gid.y % GGML_M64_SWIZZLE_M) * grid_cols + gid.x;
    const uint col_tile = flat / swizzle;
    const uint row_tile = m_block * GGML_M64_SWIZZLE_M + (flat % swizzle);
    return uint2(col_tile, row_tile);
}

// ===========================================================================
// 1. Decode GEMV (`_r1`, FP32 activations + FP32 dequant + FP32 `simd_sum`)
// ===========================================================================

/// `Q8_0` decode GEMV (`M = 1`, supports arbitrary `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Each simdgroup computes two adjacent output columns sharing `x` in registers,
/// with 4 lanes per 32-weight block (8 weights/lane = 256 weights/warp step).
kernel void ggml_q8_0_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q8_0_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_row0 = weights + base_off + global_col0 * row_bytes;
    device const uchar* w_row1 = has_col1 ? (w_row0 + row_bytes) : w_row0;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 2u;   // 0..7
    const uint elem_off = (slid & 3u) * 8u; // 0, 8, 16, 24

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        device const float* xp = x_row + ulong(b) * 32ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const ulong boff = ulong(b) * GGML_Q8_0_BLOCK_BYTES;

        {
            device const uchar* bp = w_row0 + boff;
            const float d = ggml_lin_load_f16(bp);
            const packed_char4 q0 = *reinterpret_cast<device const packed_char4*>(bp + 2ul + ulong(elem_off));
            const packed_char4 q1 = *reinterpret_cast<device const packed_char4*>(bp + 6ul + ulong(elem_off));
            float dot = fma(float(q0[0]), x0.x, 0.0f);
            dot = fma(float(q0[1]), x0.y, dot);
            dot = fma(float(q0[2]), x0.z, dot);
            dot = fma(float(q0[3]), x0.w, dot);
            dot = fma(float(q1[0]), x1.x, dot);
            dot = fma(float(q1[1]), x1.y, dot);
            dot = fma(float(q1[2]), x1.z, dot);
            dot = fma(float(q1[3]), x1.w, dot);
            acc0 = fma(d, dot, acc0);
        }
        if (has_col1) {
            device const uchar* bp = w_row1 + boff;
            const float d = ggml_lin_load_f16(bp);
            const packed_char4 q0 = *reinterpret_cast<device const packed_char4*>(bp + 2ul + ulong(elem_off));
            const packed_char4 q1 = *reinterpret_cast<device const packed_char4*>(bp + 6ul + ulong(elem_off));
            float dot = fma(float(q0[0]), x0.x, 0.0f);
            dot = fma(float(q0[1]), x0.y, dot);
            dot = fma(float(q0[2]), x0.z, dot);
            dot = fma(float(q0[3]), x0.w, dot);
            dot = fma(float(q1[0]), x1.x, dot);
            dot = fma(float(q1[1]), x1.y, dot);
            dot = fma(float(q1[2]), x1.z, dot);
            dot = fma(float(q1[3]), x1.w, dot);
            acc1 = fma(d, dot, acc1);
        }
    }

    const float sum0 = simd_sum(acc0);
    const float sum1 = has_col1 ? simd_sum(acc1) : 0.0f;
    if (slid == 0u) {
        const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
        const ulong base_out = ulong(row) * out_stride + ulong(col0);
        out[base_out] = sum0;
        if (has_col1) {
            out[base_out + 1ul] = sum1;
        }
    }
}

/// `Q5_K` decode GEMV (`M = 1`, supports arbitrary `rows` via `grid.y` and optional
/// batched groups via `grid.z` when `params.reserved0 > 1u`).
/// Grid: `(ceil(out_features / 16), rows, max(1, groups))`, threadgroup: `128` threads (`4` simdgroups).
///
/// 4-super-block-per-warp layout: `ix = slid & 3` processes 4 super-blocks in parallel
/// (`4 x 176 B = 704 B` per step) while `tid8 = slid >> 2` maps 8 lanes across each
/// 256-weight super-block (each lane reads `qh`, `q1`, `q2` once for 4 sub-blocks),
/// computing 4 adjacent output rows per simdgroup sharing `x` in registers.
kernel void ggml_q5_k_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint group_idx = grid.z;
    const uint col0 = grid.x * 16u + sgi * 4u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q5_K_BLOCK_BYTES;
    const ulong group_w_off = ulong(group_idx) * ulong(params.out_features) * row_bytes;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + group_w_off + global_col0 * row_bytes;

    const uint num_groups = (params.reserved0 > 1u) ? params.reserved0 : 1u;
    const ulong x_row_off = (ulong(row) * ulong(num_groups) + ulong(group_idx)) * ulong(k);
    device const float* x_row = x + x_row_off;

    const uint ix = slid & 3u;           // 0..3 parallel super-blocks
    const uint tid8 = slid >> 2u;        // 0..7 lanes within a super-block
    const uint iq = tid8 >> 2u;          // 0..1 pair of 64-weight blocks
    const uint ir = tid8 & 3u;           // 0..3 octet within 32-weight sub-block
    const uint l0 = 8u * ir;             // 0, 8, 16, 24
    const uint q_off = 32u * iq + l0;
    const uint y_off = 64u * iq + l0;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    const uint valid_rows = min(4u, params.out_features - col0);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 4u) {
        device const float* y1 = x_row + ulong(sb) * 256ul + ulong(y_off);
        device const float* y2 = y1 + 128ul;

        const float4 yl0_a = *reinterpret_cast<device const float4*>(y1 + 0u);
        const float4 yl0_b = *reinterpret_cast<device const float4*>(y1 + 4u);
        const float4 yl1_a = *reinterpret_cast<device const float4*>(y1 + 32u);
        const float4 yl1_b = *reinterpret_cast<device const float4*>(y1 + 36u);
        const float4 yh0_a = *reinterpret_cast<device const float4*>(y2 + 0u);
        const float4 yh0_b = *reinterpret_cast<device const float4*>(y2 + 4u);
        const float4 yh1_a = *reinterpret_cast<device const float4*>(y2 + 32u);
        const float4 yh1_b = *reinterpret_cast<device const float4*>(y2 + 36u);

        const float4 s0 = yl0_a + yl0_b;
        const float4 s1 = yl1_a + yl1_b;
        const float4 s2 = yh0_a + yh0_b;
        const float4 s3 = yh1_a + yh1_b;
        const float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        const float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        const float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        const float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        const ulong sb_off = ulong(sb) * GGML_Q5_K_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= valid_rows) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            const float d = ggml_lin_load_f16(blk);
            const float dmin = ggml_lin_load_f16(blk + 2ul);
            device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4ul) + iq;
            const ushort sc0 = a[0] & 0x3f3fu;
            const ushort sc1 = a[2] & 0x3f3fu;
            const ushort sc2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u);
            const ushort sc3 = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u);

            const float s_l0 = float(sc0 & 0xffu);
            const float s_l1 = float(sc0 >> 8u);
            const float m_l0 = float(sc1 & 0xffu);
            const float m_l1 = float(sc1 >> 8u);
            const float s_h0 = float(sc2 & 0xffu);
            const float s_h1 = float(sc2 >> 8u);
            const float m_h0 = float(sc3 & 0xffu);
            const float m_h1 = float(sc3 >> 8u);

            device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(l0));
            device const packed_uchar4* q1_4 = reinterpret_cast<device const packed_uchar4*>(blk + 48ul + ulong(q_off));
            device const packed_uchar4* q2_4 = reinterpret_cast<device const packed_uchar4*>(blk + 112ul + ulong(q_off));
            const packed_uchar4 ha = qh4[0];
            const packed_uchar4 hb = qh4[1];
            const packed_uchar4 v1a = q1_4[0];
            const packed_uchar4 v1b = q1_4[1];
            const packed_uchar4 v2a = q2_4[0];
            const packed_uchar4 v2b = q2_4[1];

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

            #define Q5K_STEP(H, V1, V2, YL0, YL1, YH0, YH1) \
                { \
                    a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                    a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                    a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                    a3 = fma(YH1, float((V2) & 0xF0u), a3); \
                    b0 += (((H) & hm1) != 0u) ? YL0 : 0.0f; \
                    b1 += (((H) & hm2) != 0u) ? YL1 : 0.0f; \
                    b2 += (((H) & hm3) != 0u) ? YH0 : 0.0f; \
                    b3 += (((H) & hm4) != 0u) ? YH1 : 0.0f; \
                }

            Q5K_STEP(ha[0], v1a[0], v2a[0], yl0_a.x, yl1_a.x, yh0_a.x, yh1_a.x)
            Q5K_STEP(ha[1], v1a[1], v2a[1], yl0_a.y, yl1_a.y, yh0_a.y, yh1_a.y)
            Q5K_STEP(ha[2], v1a[2], v2a[2], yl0_a.z, yl1_a.z, yh0_a.z, yh1_a.z)
            Q5K_STEP(ha[3], v1a[3], v2a[3], yl0_a.w, yl1_a.w, yh0_a.w, yh1_a.w)
            Q5K_STEP(hb[0], v1b[0], v2b[0], yl0_b.x, yl1_b.x, yh0_b.x, yh1_b.x)
            Q5K_STEP(hb[1], v1b[1], v2b[1], yl0_b.y, yl1_b.y, yh0_b.y, yh1_b.y)
            Q5K_STEP(hb[2], v1b[2], v2b[2], yl0_b.z, yl1_b.z, yh0_b.z, yh1_b.z)
            Q5K_STEP(hb[3], v1b[3], v2b[3], yl0_b.w, yl1_b.w, yh0_b.w, yh1_b.w)
            #undef Q5K_STEP

            const float pos = s_l0 * fma(16.0f, b0, a0)
                            + s_l1 * fma(16.0f, b1, a1 * 0.0625f)
                            + s_h0 * fma(16.0f, b2, a2)
                            + s_h1 * fma(16.0f, b3, a3 * 0.0625f);
            const float neg = sumy0 * m_l0 + sumy1 * m_l1 + sumy2 * m_h0 + sumy3 * m_h1;
            sumf[r] = fma(d, pos, fma(-dmin, neg, sumf[r]));
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = (ulong(row) * ulong(num_groups) + ulong(group_idx)) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < valid_rows) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `Q8_0` small-batch weight-sharing FP32 GEMV (`2 <= rows <= 4`).
/// Grid: `(ceil(out_features / 8), 1, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Reads each `Q8_0` weight block once across all `rows` tokens (1.0x weight bandwidth)
/// with 2 adjacent output columns per simdgroup.
kernel void ggml_q8_0_f32_gemv_r4(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (rows == 0u || rows > 4u || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q8_0_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_row0 = weights + base_off + global_col0 * row_bytes;
    device const uchar* w_row1 = has_col1 ? (w_row0 + row_bytes) : w_row0;

    const uint blk_in_step = slid >> 2u;     // 0..7
    const uint elem_off = (slid & 3u) * 8u;  // 0, 8, 16, 24

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        const ulong boff = ulong(b) * GGML_Q8_0_BLOCK_BYTES;
        device const uchar* bp0 = w_row0 + boff;
        const float d0 = ggml_lin_load_f16(bp0);
        const packed_char4 q0a = *reinterpret_cast<device const packed_char4*>(bp0 + 2ul + ulong(elem_off));
        const packed_char4 q0b = *reinterpret_cast<device const packed_char4*>(bp0 + 6ul + ulong(elem_off));
        const float4 w0a = float4(float(q0a[0]), float(q0a[1]), float(q0a[2]), float(q0a[3])) * d0;
        const float4 w0b = float4(float(q0b[0]), float(q0b[1]), float(q0b[2]), float(q0b[3])) * d0;

        float4 w1a = float4(0.0f);
        float4 w1b = float4(0.0f);
        if (has_col1) {
            device const uchar* bp1 = w_row1 + boff;
            const float d1 = ggml_lin_load_f16(bp1);
            const packed_char4 q1a = *reinterpret_cast<device const packed_char4*>(bp1 + 2ul + ulong(elem_off));
            const packed_char4 q1b = *reinterpret_cast<device const packed_char4*>(bp1 + 6ul + ulong(elem_off));
            w1a = float4(float(q1a[0]), float(q1a[1]), float(q1a[2]), float(q1a[3])) * d1;
            w1b = float4(float(q1b[0]), float(q1b[1]), float(q1b[2]), float(q1b[3])) * d1;
        }

        const ulong x_blk_off = ulong(b) * 32ul + ulong(elem_off);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= rows) {
                break;
            }
            device const float* xp = x + ulong(r) * ulong(k) + x_blk_off;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            acc0[r] += dot(w0a, x0) + dot(w0b, x1);
            if (has_col1) {
                acc1[r] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r >= rows) {
            break;
        }
        const float sum0 = simd_sum(acc0[r]);
        const float sum1 = has_col1 ? simd_sum(acc1[r]) : 0.0f;
        if (slid == 0u) {
            const ulong base_out = ulong(r) * out_stride + ulong(col0);
            out[base_out] = sum0;
            if (has_col1) {
                out[base_out + 1ul] = sum1;
            }
        }
    }
}

/// `Q5_K` small-batch weight-sharing FP32 GEMV (`2 <= rows <= 4`), with optional
/// batched groups along `grid.z` when `params.reserved0 > 1u`.
/// Grid: `(ceil(out_features / 16), 1, max(1, groups))`, threadgroup: `128` threads (`4` simdgroups).
/// Computes 4 adjacent output columns per simdgroup using factored scale/min math
/// and packed 4-byte weight loads, sharing each `Q5_K` super-block across pairs
/// of rows (`r_base`, `r_base + 1`) at low VGPR pressure.
kernel void ggml_q5_k_f32_gemv_r4(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint group_idx = grid.z;
    const uint col0 = grid.x * 16u + sgi * 4u;
    if (rows == 0u || rows > 4u || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q5_K_BLOCK_BYTES;
    const ulong group_w_off = ulong(group_idx) * ulong(params.out_features) * row_bytes;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + group_w_off + global_col0 * row_bytes;

    const uint num_groups = (params.reserved0 > 1u) ? params.reserved0 : 1u;
    const ulong x_group_off = ulong(group_idx) * ulong(k);
    const ulong x_row_stride = ulong(num_groups) * ulong(k);
    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);

    const uint ix = slid & 3u;           // 0..3 parallel super-blocks
    const uint tid8 = slid >> 2u;        // 0..7 lanes within a super-block
    const uint iq = tid8 >> 2u;          // 0..1 pair of 64-weight blocks
    const uint ir = tid8 & 3u;           // 0..3 octet within 32-weight sub-block
    const uint l0 = 8u * ir;             // 0, 8, 16, 24
    const uint q_off = 32u * iq + l0;
    const uint y_off = 64u * iq + l0;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    const uint valid_cols = min(4u, params.out_features - col0);

    for (uint r_base = 0u; r_base < rows; r_base += 2u) {
        const bool has_r1 = (r_base + 1u) < rows;
        float sumf0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sumf1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint sb = ix; sb < num_sb; sb += 4u) {
            const ulong sb_off = ulong(sb) * GGML_Q5_K_BLOCK_BYTES;
            const ulong sb_y_off = ulong(sb) * 256ul + ulong(y_off);

            device const float* y1_0 = x + ulong(r_base) * x_row_stride + x_group_off + sb_y_off;
            device const float* y2_0 = y1_0 + 128ul;
            const float4 y0_l0a = *reinterpret_cast<device const float4*>(y1_0 + 0u);
            const float4 y0_l0b = *reinterpret_cast<device const float4*>(y1_0 + 4u);
            const float4 y0_l1a = *reinterpret_cast<device const float4*>(y1_0 + 32u);
            const float4 y0_l1b = *reinterpret_cast<device const float4*>(y1_0 + 36u);
            const float4 y0_h0a = *reinterpret_cast<device const float4*>(y2_0 + 0u);
            const float4 y0_h0b = *reinterpret_cast<device const float4*>(y2_0 + 4u);
            const float4 y0_h1a = *reinterpret_cast<device const float4*>(y2_0 + 32u);
            const float4 y0_h1b = *reinterpret_cast<device const float4*>(y2_0 + 36u);

            const float4 s0_0 = y0_l0a + y0_l0b;
            const float4 s0_1 = y0_l1a + y0_l1b;
            const float4 s0_2 = y0_h0a + y0_h0b;
            const float4 s0_3 = y0_h1a + y0_h1b;
            const float sumy0_0 = (s0_0.x + s0_0.y) + (s0_0.z + s0_0.w);
            const float sumy0_1 = (s0_1.x + s0_1.y) + (s0_1.z + s0_1.w);
            const float sumy0_2 = (s0_2.x + s0_2.y) + (s0_2.z + s0_2.w);
            const float sumy0_3 = (s0_3.x + s0_3.y) + (s0_3.z + s0_3.w);

            device const float* y1_1 = has_r1 ? (y1_0 + x_row_stride) : y1_0;
            device const float* y2_1 = y1_1 + 128ul;
            float sumy1_0 = 0.0f, sumy1_1 = 0.0f, sumy1_2 = 0.0f, sumy1_3 = 0.0f;
            if (has_r1) {
                const float4 t0 = *reinterpret_cast<device const float4*>(y1_1 + 0u)
                                + *reinterpret_cast<device const float4*>(y1_1 + 4u);
                const float4 t1 = *reinterpret_cast<device const float4*>(y1_1 + 32u)
                                + *reinterpret_cast<device const float4*>(y1_1 + 36u);
                const float4 t2 = *reinterpret_cast<device const float4*>(y2_1 + 0u)
                                + *reinterpret_cast<device const float4*>(y2_1 + 4u);
                const float4 t3 = *reinterpret_cast<device const float4*>(y2_1 + 32u)
                                + *reinterpret_cast<device const float4*>(y2_1 + 36u);
                sumy1_0 = (t0.x + t0.y) + (t0.z + t0.w);
                sumy1_1 = (t1.x + t1.y) + (t1.z + t1.w);
                sumy1_2 = (t2.x + t2.y) + (t2.z + t2.w);
                sumy1_3 = (t3.x + t3.y) + (t3.z + t3.w);
            }

            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                if (c >= valid_cols) {
                    break;
                }
                device const uchar* blk = w_base + ulong(c) * row_bytes + sb_off;
                const float d = ggml_lin_load_f16(blk);
                const float dmin = ggml_lin_load_f16(blk + 2ul);
                device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4ul) + iq;
                const ushort sc0 = a[0] & 0x3f3fu;
                const ushort sc1 = a[2] & 0x3f3fu;
                const ushort sc2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u);
                const ushort sc3 = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u);

                const float s_l0 = float(sc0 & 0xffu);
                const float s_l1 = float(sc0 >> 8u);
                const float m_l0 = float(sc1 & 0xffu);
                const float m_l1 = float(sc1 >> 8u);
                const float s_h0 = float(sc2 & 0xffu);
                const float s_h1 = float(sc2 >> 8u);
                const float m_h0 = float(sc3 & 0xffu);
                const float m_h1 = float(sc3 >> 8u);

                device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(l0));
                device const packed_uchar4* q1_4 = reinterpret_cast<device const packed_uchar4*>(blk + 48ul + ulong(q_off));
                device const packed_uchar4* q2_4 = reinterpret_cast<device const packed_uchar4*>(blk + 112ul + ulong(q_off));
                const packed_uchar4 ha = qh4[0];
                const packed_uchar4 hb = qh4[1];
                const packed_uchar4 v1a = q1_4[0];
                const packed_uchar4 v1b = q1_4[1];
                const packed_uchar4 v2a = q2_4[0];
                const packed_uchar4 v2b = q2_4[1];

                // Row `r_base`: factored low-nibble + high-bit accumulation using cached y0 registers.
                {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                    #define Q5K_R4_STEP(H, V1, V2, YL0, YL1, YH0, YH1) \
                        { \
                            a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                            a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                            a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                            a3 = fma(YH1, float((V2) & 0xF0u), a3); \
                            b0 += (((H) & hm1) != 0u) ? YL0 : 0.0f; \
                            b1 += (((H) & hm2) != 0u) ? YL1 : 0.0f; \
                            b2 += (((H) & hm3) != 0u) ? YH0 : 0.0f; \
                            b3 += (((H) & hm4) != 0u) ? YH1 : 0.0f; \
                        }
                    Q5K_R4_STEP(ha[0], v1a[0], v2a[0], y0_l0a.x, y0_l1a.x, y0_h0a.x, y0_h1a.x)
                    Q5K_R4_STEP(ha[1], v1a[1], v2a[1], y0_l0a.y, y0_l1a.y, y0_h0a.y, y0_h1a.y)
                    Q5K_R4_STEP(ha[2], v1a[2], v2a[2], y0_l0a.z, y0_l1a.z, y0_h0a.z, y0_h1a.z)
                    Q5K_R4_STEP(ha[3], v1a[3], v2a[3], y0_l0a.w, y0_l1a.w, y0_h0a.w, y0_h1a.w)
                    Q5K_R4_STEP(hb[0], v1b[0], v2b[0], y0_l0b.x, y0_l1b.x, y0_h0b.x, y0_h1b.x)
                    Q5K_R4_STEP(hb[1], v1b[1], v2b[1], y0_l0b.y, y0_l1b.y, y0_h0b.y, y0_h1b.y)
                    Q5K_R4_STEP(hb[2], v1b[2], v2b[2], y0_l0b.z, y0_l1b.z, y0_h0b.z, y0_h1b.z)
                    Q5K_R4_STEP(hb[3], v1b[3], v2b[3], y0_l0b.w, y0_l1b.w, y0_h0b.w, y0_h1b.w)
                    const float pos = s_l0 * fma(16.0f, b0, a0)
                                    + s_l1 * fma(16.0f, b1, a1 * 0.0625f)
                                    + s_h0 * fma(16.0f, b2, a2)
                                    + s_h1 * fma(16.0f, b3, a3 * 0.0625f);
                    const float neg = sumy0_0 * m_l0 + sumy0_1 * m_l1 + sumy0_2 * m_h0 + sumy0_3 * m_h1;
                    sumf0[c] = fma(d, pos, fma(-dmin, neg, sumf0[c]));

                    // Row `r_base + 1`: reuse `ha/hb/v1/v2` and scales/mins already in registers!
                    if (has_r1) {
                        const float4 y1_l0a = *reinterpret_cast<device const float4*>(y1_1 + 0u);
                        const float4 y1_l0b = *reinterpret_cast<device const float4*>(y1_1 + 4u);
                        const float4 y1_l1a = *reinterpret_cast<device const float4*>(y1_1 + 32u);
                        const float4 y1_l1b = *reinterpret_cast<device const float4*>(y1_1 + 36u);
                        const float4 y1_h0a = *reinterpret_cast<device const float4*>(y2_1 + 0u);
                        const float4 y1_h0b = *reinterpret_cast<device const float4*>(y2_1 + 4u);
                        const float4 y1_h1a = *reinterpret_cast<device const float4*>(y2_1 + 32u);
                        const float4 y1_h1b = *reinterpret_cast<device const float4*>(y2_1 + 36u);
                        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
                        b0 = 0.0f; b1 = 0.0f; b2 = 0.0f; b3 = 0.0f;
                        Q5K_R4_STEP(ha[0], v1a[0], v2a[0], y1_l0a.x, y1_l1a.x, y1_h0a.x, y1_h1a.x)
                        Q5K_R4_STEP(ha[1], v1a[1], v2a[1], y1_l0a.y, y1_l1a.y, y1_h0a.y, y1_h1a.y)
                        Q5K_R4_STEP(ha[2], v1a[2], v2a[2], y1_l0a.z, y1_l1a.z, y1_h0a.z, y1_h1a.z)
                        Q5K_R4_STEP(ha[3], v1a[3], v2a[3], y1_l0a.w, y1_l1a.w, y1_h0a.w, y1_h1a.w)
                        Q5K_R4_STEP(hb[0], v1b[0], v2b[0], y1_l0b.x, y1_l1b.x, y1_h0b.x, y1_h1b.x)
                        Q5K_R4_STEP(hb[1], v1b[1], v2b[1], y1_l0b.y, y1_l1b.y, y1_h0b.y, y1_h1b.y)
                        Q5K_R4_STEP(hb[2], v1b[2], v2b[2], y1_l0b.z, y1_l1b.z, y1_h0b.z, y1_h1b.z)
                        Q5K_R4_STEP(hb[3], v1b[3], v2b[3], y1_l0b.w, y1_l1b.w, y1_h0b.w, y1_h1b.w)
                        const float pos1 = s_l0 * fma(16.0f, b0, a0)
                                         + s_l1 * fma(16.0f, b1, a1 * 0.0625f)
                                         + s_h0 * fma(16.0f, b2, a2)
                                         + s_h1 * fma(16.0f, b3, a3 * 0.0625f);
                        const float neg1 = sumy1_0 * m_l0 + sumy1_1 * m_l1 + sumy1_2 * m_h0 + sumy1_3 * m_h1;
                        sumf1[c] = fma(d, pos1, fma(-dmin, neg1, sumf1[c]));
                    }
                    #undef Q5K_R4_STEP
                }
            }
        }

        const ulong base_out0 = (ulong(r_base) * ulong(num_groups) + ulong(group_idx)) * out_stride + ulong(col0);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            if (c < valid_cols) {
                const float tot0 = simd_sum(sumf0[c]);
                if (slid == 0u) {
                    out[base_out0 + ulong(c)] = tot0;
                }
            }
        }
        if (has_r1) {
            const ulong base_out1 = (ulong(r_base + 1u) * ulong(num_groups) + ulong(group_idx)) * out_stride + ulong(col0);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                if (c < valid_cols) {
                    const float tot1 = simd_sum(sumf1[c]);
                    if (slid == 0u) {
                        out[base_out1 + ulong(c)] = tot1;
                    }
                }
            }
        }
    }
}

// ===========================================================================
// 2. Small-Batch Skinny HMMA (`_r8`, `2 <= M <= 8`, FP16 x FP16 -> FP32)
// ===========================================================================

GGML_LIN_INLINE void ggml_skinny_stage_x(
    device const half* x_half,
    uint rows,
    uint in_features,
    uint m0,
    uint k_base,
    uint slid,
    threadgroup half* x_sg
) {
    const uint xr = slid >> 2u;          // 0..7
    const uint xk = (slid & 3u) * 8u;    // 0, 8, 16, 24
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(x_sg + xr * GGML_SKINNY_STRIDE + xk);
    if (m0 + xr < rows) {
        device const half* src = x_half + ulong(m0 + xr) * ulong(in_features) + ulong(k_base + xk);
        dst[0] = *reinterpret_cast<device const half4*>(src);
        dst[1] = *reinterpret_cast<device const half4*>(src + 4u);
    } else {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
    }
}

GGML_LIN_INLINE void ggml_skinny_fold_k32(
    const threadgroup half* x_sg,
    const threadgroup half* w_sg,
    thread simdgroup_matrix<float, 8, 8>& acc0,
    thread simdgroup_matrix<float, 8, 8>& acc1
) {
    #pragma unroll
    for (uint ks = 0u; ks < GGML_SKINNY_BK; ks += 8u) {
        simdgroup_half8x8 ma;
        simdgroup_half8x8 mb0;
        simdgroup_half8x8 mb1;
        simdgroup_load(ma, x_sg + ks, GGML_SKINNY_STRIDE, ulong2(0, 0), false);
        simdgroup_load(mb0, w_sg + ks, GGML_SKINNY_STRIDE, ulong2(0, 0), true);
        simdgroup_load(mb1, w_sg + 8u * GGML_SKINNY_STRIDE + ks, GGML_SKINNY_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
        simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }
}

GGML_LIN_INLINE void ggml_skinny_reduce_store(
    thread simdgroup_matrix<float, 8, 8>& acc0,
    thread simdgroup_matrix<float, 8, 8>& acc1,
    threadgroup float* part,
    device float* out,
    uint rows,
    uint out_features,
    uint out_stride,
    uint m0,
    uint n0,
    uint sgi,
    uint lane
) {
    simdgroup_store(acc0, part + sgi * 128u + 0u, 16u);
    simdgroup_store(acc1, part + sgi * 128u + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_loc = lane >> 4u;
    const uint c_loc = lane & 15u;
    if (m0 + r_loc < rows && n0 + c_loc < out_features) {
        const float sum = (part[0u * 128u + lane] + part[1u * 128u + lane])
            + (part[2u * 128u + lane] + part[3u * 128u + lane]);
        out[ulong(m0 + r_loc) * ulong(out_stride) + ulong(n0 + c_loc)] = sum;
    }
}

/// `Q8_0` small-batch skinny HMMA (`2 <= M <= 8`, supports arbitrary `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 16), ceil(rows / 8), 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `4 * (8*36 + 16*36) * 2 + 4*8*16*4 = 8,960 B` (`8.75 KiB`).
kernel void ggml_q8_0_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint n0 = grid.x * GGML_SKINNY_BN;
    const uint m0 = grid.y * GGML_SKINNY_BM;
    if (n0 >= out_features || m0 >= rows) {
        return;
    }

    alignas(16) threadgroup half x_tiles[GGML_SKINNY_SGS * GGML_SKINNY_BM * GGML_SKINNY_STRIDE];
    alignas(16) threadgroup half w_tiles[GGML_SKINNY_SGS * GGML_SKINNY_BN * GGML_SKINNY_STRIDE];
    alignas(16) threadgroup float part[GGML_SKINNY_SGS * GGML_SKINNY_BM * GGML_SKINNY_BN];

    threadgroup half* x_sg = x_tiles + sgi * (GGML_SKINNY_BM * GGML_SKINNY_STRIDE);
    threadgroup half* w_sg = w_tiles + sgi * (GGML_SKINNY_BN * GGML_SKINNY_STRIDE);

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const uint num_blocks = in_features >> 5u;
    const ulong row_bytes = ulong(num_blocks) * GGML_Q8_0_BLOCK_BYTES;

    const uint wc = slid >> 1u;         // 0..15
    const uint wk = (slid & 1u) * 16u;  // 0 or 16
    const bool valid_col = (n0 + wc) < out_features;
    const ulong global_col = ulong(params.start_row) + ulong(n0 + wc);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_sg + wc * GGML_SKINNY_STRIDE + wk);

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = sgi; b < num_blocks; b += GGML_SKINNY_SGS) {
        ggml_skinny_stage_x(x_half, rows, in_features, m0, b * GGML_Q8_0_BLOCK_ELEMS, slid, x_sg);
        if (valid_col) {
            device const uchar* blk_ptr = w_col_base + ulong(b) * GGML_Q8_0_BLOCK_BYTES;
            const float d = ggml_lin_load_f16(blk_ptr);
            device const char* q = reinterpret_cast<device const char*>(blk_ptr + 2ul + ulong(wk));
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const uint o = u * 4u;
                w_dst[u] = half4(
                    half(d * float(q[o + 0u])),
                    half(d * float(q[o + 1u])),
                    half(d * float(q[o + 2u])),
                    half(d * float(q[o + 3u]))
                );
            }
        } else {
            w_dst[0] = half4(0.0h);
            w_dst[1] = half4(0.0h);
            w_dst[2] = half4(0.0h);
            w_dst[3] = half4(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        ggml_skinny_fold_k32(x_sg, w_sg, acc0, acc1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;
    ggml_skinny_reduce_store(acc0, acc1, part, out, rows, out_features, out_stride, m0, n0, sgi, tid.x);
}

enum GgmlSbFmt : uint {
    GGML_SB_Q5_K = 0u,
    GGML_SB_Q6_K = 1u,
    GGML_SB_Q4_K = 2u,
    GGML_SB_IQ4_XS = 3u,
    GGML_SB_IQ3_S = 4u,
    GGML_SB_IQ3_XXS = 5u,
    GGML_SB_IQ2_S = 6u,
    GGML_SB_IQ2_XS = 7u,
    GGML_SB_IQ2_XXS = 8u,
    GGML_SB_IQ1_M = 9u,
    GGML_SB_IQ1_S = 10u,
    GGML_SB_Q2_K = 11u,
    GGML_SB_Q3_K = 12u,
};

template <uint FMT>
GGML_LIN_INLINE ulong ggml_sb_block_bytes() {
    if constexpr (FMT == GGML_SB_Q5_K) {
        return GGML_Q5_K_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_SB_Q6_K) {
        return GGML_Q6_K_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_SB_Q4_K) {
        return GGML_Q4_K_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_SB_IQ4_XS) {
        return GGML_IQ4_XS_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_SB_IQ3_S) {
        return GGML_IQ3_S_BLOCK_BYTES;
    } else {
        constexpr uint new_fmt = FMT - GGML_SB_IQ3_XXS;
        return ggml_sb256_lowbit_block_bytes<new_fmt>();
    }
}

GGML_LIN_INLINE void ggml_skinny_sb_stage_x(
    device const half* x_half,
    uint rows,
    uint in_features,
    uint m0,
    uint sb,
    uint lane,
    threadgroup half* x_tile
) {
    const uint xr = lane >> 4u;          // 0..7
    const uint xk = (lane & 15u) * 16u;  // 0, 16, ..., 240
    threadgroup uint4* x_dst =
        reinterpret_cast<threadgroup uint4*>(x_tile + xr * GGML_SKINNY_SB_STRIDE + xk);
    if (m0 + xr < rows) {
        device const uint4* x_src = reinterpret_cast<device const uint4*>(
            x_half + ulong(m0 + xr) * ulong(in_features) + ulong(sb) * ulong(GGML_SKINNY_SB_BK) + ulong(xk)
        );
        x_dst[0] = x_src[0];
        x_dst[1] = x_src[1];
    } else {
        x_dst[0] = uint4(0u);
        x_dst[1] = uint4(0u);
    }
}

template <uint FMT>
GGML_LIN_INLINE void ggml_skinny_sb_stage_w(
    device const uchar* weights,
    ulong base_off,
    ulong row_bytes,
    uint out_features,
    uint start_row,
    uint n0,
    uint sb,
    uint lane,
    threadgroup half* w_tile,
    threadgroup const float* s_lut16,
    threadgroup const ushort* s_iq3s_grid
) {
    const uint wc = lane >> 4u;      // 0..7 output column within tile
    const uint lane16 = lane & 15u;  // 0..15 lane within 256-elem super-block
    const uint col = n0 + wc;
    threadgroup half* w_row = w_tile + wc * GGML_SKINNY_SB_STRIDE;

    if (col >= out_features) {
        threadgroup uint4* z_dst = reinterpret_cast<threadgroup uint4*>(w_row + lane16 * 16u);
        z_dst[0] = uint4(0u);
        z_dst[1] = uint4(0u);
        return;
    }

    const ulong global_col = ulong(start_row) + ulong(col);
    device const uchar* sb_ptr =
        weights + base_off + global_col * row_bytes + ulong(sb) * ggml_sb_block_bytes<FMT>();

    if constexpr (FMT == GGML_SB_Q5_K) {
        const float d = ggml_lin_load_f16(sb_ptr);
        const float dmin = ggml_lin_load_f16(sb_ptr + 2ul);
        const uint pair = lane16 >> 2u;         // 0..3
        const uint off = (lane16 & 3u) * 8u;    // 0, 8, 16, 24
        const uchar2 sc_lo = ggml_lin_scale_min_k4(2u * pair, sb_ptr + 4ul);
        const uchar2 sc_hi = ggml_lin_scale_min_k4(2u * pair + 1u, sb_ptr + 4ul);
        const float4 dl_lo = float4(d * float(sc_lo.x));
        const float4 neg_ml_lo = float4(-(dmin * float(sc_lo.y)));
        const float4 dl_hi = float4(d * float(sc_hi.x));
        const float4 neg_ml_hi = float4(-(dmin * float(sc_hi.y)));
        const uchar bit_lo = uchar(1u << (2u * pair));
        const uchar bit_hi = uchar(1u << (2u * pair + 1u));

        const packed_uchar4 qh0 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 16ul + ulong(off));
        const packed_uchar4 qh1 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 20ul + ulong(off));
        const packed_uchar4 qs0 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 48ul + ulong(32u * pair + off));
        const packed_uchar4 qs1 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 52ul + ulong(32u * pair + off));

        threadgroup half4* dst_lo = reinterpret_cast<threadgroup half4*>(w_row + 64u * pair + off);
        threadgroup half4* dst_hi = reinterpret_cast<threadgroup half4*>(w_row + 64u * pair + 32u + off);

        dst_lo[0] = half4(fma(dl_lo, float4(
            float(uint(qs0[0] & 0x0Fu) + ((qh0[0] & bit_lo) != 0u ? 16u : 0u)),
            float(uint(qs0[1] & 0x0Fu) + ((qh0[1] & bit_lo) != 0u ? 16u : 0u)),
            float(uint(qs0[2] & 0x0Fu) + ((qh0[2] & bit_lo) != 0u ? 16u : 0u)),
            float(uint(qs0[3] & 0x0Fu) + ((qh0[3] & bit_lo) != 0u ? 16u : 0u))
        ), neg_ml_lo));
        dst_lo[1] = half4(fma(dl_lo, float4(
            float(uint(qs1[0] & 0x0Fu) + ((qh1[0] & bit_lo) != 0u ? 16u : 0u)),
            float(uint(qs1[1] & 0x0Fu) + ((qh1[1] & bit_lo) != 0u ? 16u : 0u)),
            float(uint(qs1[2] & 0x0Fu) + ((qh1[2] & bit_lo) != 0u ? 16u : 0u)),
            float(uint(qs1[3] & 0x0Fu) + ((qh1[3] & bit_lo) != 0u ? 16u : 0u))
        ), neg_ml_lo));

        dst_hi[0] = half4(fma(dl_hi, float4(
            float(uint(qs0[0] >> 4u) + ((qh0[0] & bit_hi) != 0u ? 16u : 0u)),
            float(uint(qs0[1] >> 4u) + ((qh0[1] & bit_hi) != 0u ? 16u : 0u)),
            float(uint(qs0[2] >> 4u) + ((qh0[2] & bit_hi) != 0u ? 16u : 0u)),
            float(uint(qs0[3] >> 4u) + ((qh0[3] & bit_hi) != 0u ? 16u : 0u))
        ), neg_ml_hi));
        dst_hi[1] = half4(fma(dl_hi, float4(
            float(uint(qs1[0] >> 4u) + ((qh1[0] & bit_hi) != 0u ? 16u : 0u)),
            float(uint(qs1[1] >> 4u) + ((qh1[1] & bit_hi) != 0u ? 16u : 0u)),
            float(uint(qs1[2] >> 4u) + ((qh1[2] & bit_hi) != 0u ? 16u : 0u)),
            float(uint(qs1[3] >> 4u) + ((qh1[3] & bit_hi) != 0u ? 16u : 0u))
        ), neg_ml_hi));
    } else if constexpr (FMT == GGML_SB_Q6_K) {
        const float d = ggml_lin_load_f16(sb_ptr + 208ul);
        const uint ip = lane16 >> 3u;           // 0..1
        const uint in_h = lane16 & 7u;          // 0..7
        const uint l = in_h * 4u;               // 0, 4, ..., 28
        const uint is = 8u * ip + (in_h >> 2u);
        const float ds0 = d * float(*reinterpret_cast<device const char*>(sb_ptr + 192ul + ulong(is)));
        const float ds1 = d * float(*reinterpret_cast<device const char*>(sb_ptr + 192ul + ulong(is + 2u)));
        const float ds2 = d * float(*reinterpret_cast<device const char*>(sb_ptr + 192ul + ulong(is + 4u)));
        const float ds3 = d * float(*reinterpret_cast<device const char*>(sb_ptr + 192ul + ulong(is + 6u)));

        const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + ulong(64u * ip + l));
        const packed_uchar4 q2 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + ulong(64u * ip + 32u + l));
        const packed_uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 128ul + ulong(32u * ip + l));

        threadgroup half* base = w_row + 128u * ip + l;
        *reinterpret_cast<threadgroup half4*>(base + 0u) = half4(float4(
            float(int((uint(q1[0]) & 0x0Fu) | ((uint(qh[0]) & 0x03u) << 4u)) - 32),
            float(int((uint(q1[1]) & 0x0Fu) | ((uint(qh[1]) & 0x03u) << 4u)) - 32),
            float(int((uint(q1[2]) & 0x0Fu) | ((uint(qh[2]) & 0x03u) << 4u)) - 32),
            float(int((uint(q1[3]) & 0x0Fu) | ((uint(qh[3]) & 0x03u) << 4u)) - 32)
        ) * ds0);
        *reinterpret_cast<threadgroup half4*>(base + 32u) = half4(float4(
            float(int((uint(q2[0]) & 0x0Fu) | ((uint(qh[0]) & 0x0Cu) << 2u)) - 32),
            float(int((uint(q2[1]) & 0x0Fu) | ((uint(qh[1]) & 0x0Cu) << 2u)) - 32),
            float(int((uint(q2[2]) & 0x0Fu) | ((uint(qh[2]) & 0x0Cu) << 2u)) - 32),
            float(int((uint(q2[3]) & 0x0Fu) | ((uint(qh[3]) & 0x0Cu) << 2u)) - 32)
        ) * ds1);
        *reinterpret_cast<threadgroup half4*>(base + 64u) = half4(float4(
            float(int((uint(q1[0]) >> 4u) | (uint(qh[0]) & 0x30u)) - 32),
            float(int((uint(q1[1]) >> 4u) | (uint(qh[1]) & 0x30u)) - 32),
            float(int((uint(q1[2]) >> 4u) | (uint(qh[2]) & 0x30u)) - 32),
            float(int((uint(q1[3]) >> 4u) | (uint(qh[3]) & 0x30u)) - 32)
        ) * ds2);
        *reinterpret_cast<threadgroup half4*>(base + 96u) = half4(float4(
            float(int((uint(q2[0]) >> 4u) | ((uint(qh[0]) & 0xC0u) >> 2u)) - 32),
            float(int((uint(q2[1]) >> 4u) | ((uint(qh[1]) & 0xC0u) >> 2u)) - 32),
            float(int((uint(q2[2]) >> 4u) | ((uint(qh[2]) & 0xC0u) >> 2u)) - 32),
            float(int((uint(q2[3]) >> 4u) | ((uint(qh[3]) & 0xC0u) >> 2u)) - 32)
        ) * ds3);
    } else if constexpr (FMT == GGML_SB_Q4_K) {
        const float d = ggml_lin_load_f16(sb_ptr);
        const float dmin = ggml_lin_load_f16(sb_ptr + 2ul);
        const uint pair = lane16 >> 2u;         // 0..3
        const uint off = (lane16 & 3u) * 8u;    // 0, 8, 16, 24
        const uchar2 sc_lo = ggml_lin_scale_min_k4(2u * pair, sb_ptr + 4ul);
        const uchar2 sc_hi = ggml_lin_scale_min_k4(2u * pair + 1u, sb_ptr + 4ul);
        const float4 dl_lo = float4(d * float(sc_lo.x));
        const float4 neg_ml_lo = float4(-(dmin * float(sc_lo.y)));
        const float4 dl_hi = float4(d * float(sc_hi.x));
        const float4 neg_ml_hi = float4(-(dmin * float(sc_hi.y)));

        const packed_uchar4 qs0 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 16ul + ulong(32u * pair + off));
        const packed_uchar4 qs1 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 20ul + ulong(32u * pair + off));

        threadgroup half4* dst_lo = reinterpret_cast<threadgroup half4*>(w_row + 64u * pair + off);
        threadgroup half4* dst_hi = reinterpret_cast<threadgroup half4*>(w_row + 64u * pair + 32u + off);

        dst_lo[0] = half4(fma(dl_lo, float4(float(qs0[0] & 0x0Fu), float(qs0[1] & 0x0Fu), float(qs0[2] & 0x0Fu), float(qs0[3] & 0x0Fu)), neg_ml_lo));
        dst_lo[1] = half4(fma(dl_lo, float4(float(qs1[0] & 0x0Fu), float(qs1[1] & 0x0Fu), float(qs1[2] & 0x0Fu), float(qs1[3] & 0x0Fu)), neg_ml_lo));
        dst_hi[0] = half4(fma(dl_hi, float4(float(qs0[0] >> 4u), float(qs0[1] >> 4u), float(qs0[2] >> 4u), float(qs0[3] >> 4u)), neg_ml_hi));
        dst_hi[1] = half4(fma(dl_hi, float4(float(qs1[0] >> 4u), float(qs1[1] >> 4u), float(qs1[2] >> 4u), float(qs1[3] >> 4u)), neg_ml_hi));
    } else if constexpr (FMT == GGML_SB_IQ4_XS) {
        const float d = ggml_lin_load_f16(sb_ptr);
        const uint scales_h = uint(*reinterpret_cast<device const ushort*>(sb_ptr + 2ul));
        const uint ib32 = lane16 >> 1u;         // 0..7
        const uint half16 = lane16 & 1u;        // 0..1
        const uchar sc_l_byte = sb_ptr[4ul + ulong(ib32 >> 1u)];
        const uint ls = ((uint(sc_l_byte) >> (4u * (ib32 & 1u))) & 0x0Fu)
            | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const float dl = d * float(int(ls) - 32);

        const packed_uchar4 v0 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 8ul + ulong(16u * ib32 + 8u * half16));
        const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 12ul + ulong(16u * ib32 + 8u * half16));

        threadgroup half4* dst_lo = reinterpret_cast<threadgroup half4*>(w_row + 32u * ib32 + 8u * half16);
        threadgroup half4* dst_hi = reinterpret_cast<threadgroup half4*>(w_row + 32u * ib32 + 16u + 8u * half16);

        dst_lo[0] = half4(float4(s_lut16[v0[0] & 0x0Fu], s_lut16[v0[1] & 0x0Fu], s_lut16[v0[2] & 0x0Fu], s_lut16[v0[3] & 0x0Fu]) * dl);
        dst_lo[1] = half4(float4(s_lut16[v1[0] & 0x0Fu], s_lut16[v1[1] & 0x0Fu], s_lut16[v1[2] & 0x0Fu], s_lut16[v1[3] & 0x0Fu]) * dl);
        dst_hi[0] = half4(float4(s_lut16[v0[0] >> 4u], s_lut16[v0[1] >> 4u], s_lut16[v0[2] >> 4u], s_lut16[v0[3] >> 4u]) * dl);
        dst_hi[1] = half4(float4(s_lut16[v1[0] >> 4u], s_lut16[v1[1] >> 4u], s_lut16[v1[2] >> 4u], s_lut16[v1[3] >> 4u]) * dl);
    } else if constexpr (FMT == GGML_SB_IQ3_S) {
        const float d = ggml_lin_load_f16(sb_ptr);
        const uint ib32 = lane16 >> 1u;         // 0..7
        const uint half16 = lane16 & 1u;        // 0..1
        const uchar sc_byte = sb_ptr[106ul + ulong(ib32 >> 1u)];
        const uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_byte & 0x0Fu) : uint(sc_byte >> 4u);
        const float db = d * float(1u + 2u * sc4);
        const uchar qh_b = sb_ptr[66ul + ulong(ib32)];
        const uint q_base = half16 * 4u;
        const packed_uchar4 qsv =
            *reinterpret_cast<device const packed_uchar4*>(sb_ptr + 2ul + ulong(8u * ib32 + 4u * half16));
        const uint signs16 =
            uint(*reinterpret_cast<device const ushort*>(sb_ptr + 74ul + ulong(4u * ib32 + 2u * half16)));

        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(w_row + 32u * ib32 + 16u * half16);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint idx = uint(qsv[u]) | (((uint(qh_b) >> (q_base + u)) & 1u) << 8u);
            const ushort g = s_iq3s_grid[idx];
            const uint sh = u * 4u;
            const float v0 = float((g >> 0u) & 0x0Fu) * ((((signs16 >> (sh + 0u)) & 1u) != 0u) ? -1.0f : 1.0f);
            const float v1 = float((g >> 4u) & 0x0Fu) * ((((signs16 >> (sh + 1u)) & 1u) != 0u) ? -1.0f : 1.0f);
            const float v2 = float((g >> 8u) & 0x0Fu) * ((((signs16 >> (sh + 2u)) & 1u) != 0u) ? -1.0f : 1.0f);
            const float v3 = float((g >> 12u) & 0x0Fu) * ((((signs16 >> (sh + 3u)) & 1u) != 0u) ? -1.0f : 1.0f);
            dst[u] = half4(float4(v0, v1, v2, v3) * db);
        }
    } else {
        constexpr uint new_fmt = FMT - GGML_SB_IQ3_XXS;
        float4 w4[4];
        ggml_sb256_lowbit_decode_sub16<new_fmt>(sb_ptr, lane16, w4);
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(w_row + lane16 * 16u);
        dst[0] = half4(w4[0]);
        dst[1] = half4(w4[1]);
        dst[2] = half4(w4[2]);
        dst[3] = half4(w4[3]);
    }
}

template <uint FMT>
GGML_LIN_INLINE void ggml_skinny_sb_run(
    device const half* x_half,
    device const uchar* weights,
    device float* out,
    constant GgmlLinearParams& params,
    uint3 grid,
    uint lane,
    uint sgi,
    threadgroup uint4* x_storage,
    threadgroup uint4* w_storage,
    threadgroup const float* s_lut16,
    threadgroup const ushort* s_iq3s_grid
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint n0 = grid.x * GGML_SKINNY_SB_BN;
    const uint m0 = grid.y * GGML_SKINNY_SB_BM;
    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * ggml_sb_block_bytes<FMT>();

    threadgroup half* x_tile = reinterpret_cast<threadgroup half*>(x_storage);
    threadgroup half* w_tile = reinterpret_cast<threadgroup half*>(w_storage);

    simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
    const uint k_sg = sgi * 64u;

    for (uint sb = 0u; sb < num_sb; ++sb) {
        ggml_skinny_sb_stage_x(x_half, rows, in_features, m0, sb, lane, x_tile);
        ggml_skinny_sb_stage_w<FMT>(
            weights, base_off, row_bytes, out_features, params.start_row, n0, sb, lane,
            w_tile, s_lut16, s_iq3s_grid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* part = reinterpret_cast<threadgroup float*>(w_storage);
    simdgroup_store(acc, part + sgi * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 64u) {
        const uint r_loc = lane >> 3u;
        const uint c_loc = lane & 7u;
        if (m0 + r_loc < rows && n0 + c_loc < out_features) {
            const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;
            const float sum = (part[lane] + part[64u + lane])
                + (part[128u + lane] + part[192u + lane]);
            out[ulong(m0 + r_loc) * ulong(out_stride) + ulong(n0 + c_loc)] = sum;
        }
    }
}

/// `Q5_K` small-batch coalesced super-block skinny HMMA (`2 <= M <= 8`, `BM=8, BN=8, BK=256`).
/// Grid: `(ceil(out_features / 8), ceil(rows / 8), 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `8,448 B` (`8.25 KiB`, `3` TGs/core on Apple8).
kernel void ggml_q5_k_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_skinny_sb_run<GGML_SB_Q5_K>(
        x_half, weights, out, params, grid, tid.x, sgi, x_storage, w_storage, nullptr, nullptr
    );
}

// ===========================================================================
// 3. Direct `64x64x32` HMMA (`_m64`, `9 <= M < 320` and unaligned `N % 64 != 0`)
// ===========================================================================

GGML_LIN_INLINE void ggml_m64_hmma_step_4x4(
    thread simdgroup_matrix<float, 8, 8>* acc,
    const thread simdgroup_half8x8* ma,
    const thread simdgroup_half8x8* mb
) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint n = 0u; n < 4u; ++n) {
            const uint ns = (m & 1u) ? (3u - n) : n;
            simdgroup_multiply_accumulate(acc[m * 4u + ns], ma[m], mb[ns], acc[m * 4u + ns]);
        }
    }
}

GGML_LIN_INLINE void ggml_m64_fold_k32(
    const threadgroup half* act_tile,
    const threadgroup half* w_tile,
    uint sg_m,
    uint sg_n,
    thread simdgroup_matrix<float, 8, 8>* acc
) {
    const threadgroup half* a_sg = act_tile + sg_m * 32u * GGML_M64_ACT_STRIDE;
    const threadgroup half* b_sg = w_tile + sg_n * 32u * GGML_M64_W_STRIDE;

    simdgroup_half8x8 ma0[4], mb0[4];
    simdgroup_half8x8 ma1[4], mb1[4];

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(ma0[m], a_sg + m * 8u * GGML_M64_ACT_STRIDE, GGML_M64_ACT_STRIDE, ulong2(0, 0), false);
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(mb0[n], b_sg + n * 8u * GGML_M64_W_STRIDE, GGML_M64_W_STRIDE, ulong2(0, 0), true);
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(ma1[m], a_sg + m * 8u * GGML_M64_ACT_STRIDE + 8u, GGML_M64_ACT_STRIDE, ulong2(0, 0), false);
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(mb1[n], b_sg + n * 8u * GGML_M64_W_STRIDE + 8u, GGML_M64_W_STRIDE, ulong2(0, 0), true);
    }
    ggml_m64_hmma_step_4x4(acc, ma0, mb0);

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(ma0[m], a_sg + m * 8u * GGML_M64_ACT_STRIDE + 16u, GGML_M64_ACT_STRIDE, ulong2(0, 0), false);
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(mb0[n], b_sg + n * 8u * GGML_M64_W_STRIDE + 16u, GGML_M64_W_STRIDE, ulong2(0, 0), true);
    }
    ggml_m64_hmma_step_4x4(acc, ma1, mb1);

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(ma1[m], a_sg + m * 8u * GGML_M64_ACT_STRIDE + 24u, GGML_M64_ACT_STRIDE, ulong2(0, 0), false);
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(mb1[n], b_sg + n * 8u * GGML_M64_W_STRIDE + 24u, GGML_M64_W_STRIDE, ulong2(0, 0), true);
    }
    ggml_m64_hmma_step_4x4(acc, ma0, mb0);
    ggml_m64_hmma_step_4x4(acc, ma1, mb1);
}

GGML_LIN_INLINE void ggml_m64_store_out(
    device float* out,
    uint rows,
    uint out_features,
    uint out_stride,
    uint row_base,
    uint col_base,
    bool full_m,
    bool full_n,
    uint sg_m,
    uint sg_n,
    uint slid,
    thread simdgroup_matrix<float, 8, 8>* acc
) {
    const short qid = short(slid) / 4;
    const short fm = (qid & 4) + ((short(slid) / 2) % 4);
    const short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    const bool can_vec_store = full_m && full_n && ((out_stride & 1u) == 0u);

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r0 = row_base + sg_m * 32u + m * 8u + uint(fm);
            const uint c0 = col_base + sg_n * 32u + j * 8u + uint(fn);
            const float2 frag =
                reinterpret_cast<thread float2&>(acc[m * 4u + j].thread_elements());
            if (can_vec_store) {
                *reinterpret_cast<device float2*>(out + ulong(r0) * ulong(out_stride) + ulong(c0)) = frag;
            } else if (r0 < rows) {
                if (c0 < out_features) {
                    out[ulong(r0) * ulong(out_stride) + ulong(c0)] = frag.x;
                }
                if (c0 + 1u < out_features) {
                    out[ulong(r0) * ulong(out_stride) + ulong(c0 + 1u)] = frag.y;
                }
            }
        }
    }
}

/// `Q8_0` direct `64x64x32` HMMA (`9 <= M < 320` and any unaligned `N % 64 != 0`).
/// Grid: `(ceil(out_features / 64), ceil(rows / 64), 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64*40*2 + 64*36*2 = 9,728 B` (`9.50 KiB` -> `3` TGs/core on Apple8).
kernel void ggml_q8_0_f16_matmul_m64(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;

    const uint grid_cols = (out_features + GGML_M64_BN - 1u) / GGML_M64_BN;
    const uint grid_rows = (rows + GGML_M64_BM - 1u) / GGML_M64_BM;
    const uint2 swizzled = ggml_m64_swizzle_tile(grid.xy, grid_cols, grid_rows);
    const uint col_base = swizzled.x * GGML_M64_BN;
    const uint row_base = swizzled.y * GGML_M64_BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    const bool full_m = row_base + GGML_M64_BM <= rows;
    const bool full_n = col_base + GGML_M64_BN <= out_features;

    alignas(16) threadgroup half act_tile[GGML_M64_BM * GGML_M64_ACT_STRIDE];
    alignas(16) threadgroup half w_tile[GGML_M64_BN * GGML_M64_W_STRIDE];

    const uint lane = tid.x;
    const uint sg_m = sgi >> 1u;
    const uint sg_n = sgi & 1u;

    const uint ar0 = lane >> 2u;         // 0..31
    const uint ak = (lane & 3u) * 8u;    // 0, 8, 16, 24
    threadgroup uint4* act_dst0 = reinterpret_cast<threadgroup uint4*>(act_tile + ar0 * GGML_M64_ACT_STRIDE + ak);
    threadgroup uint4* act_dst1 = reinterpret_cast<threadgroup uint4*>(act_tile + (ar0 + 32u) * GGML_M64_ACT_STRIDE + ak);

    const uint wbi = lane >> 1u;         // 0..63
    const uint wk = (lane & 1u) * 16u;   // 0 or 16
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + wbi * GGML_M64_W_STRIDE + wk);

    const uint num_blocks = in_features >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q8_0_BLOCK_BYTES;
    const bool valid_col = full_n || ((col_base + wbi) < out_features);
    const ulong global_col = ulong(params.start_row) + ulong(col_base + wbi);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const bool r0_ok = full_m || ((row_base + ar0) < rows);
    const bool r1_ok = full_m || ((row_base + ar0 + 32u) < rows);
    if (!r0_ok) {
        *act_dst0 = uint4(0u);
    }
    if (!r1_ok) {
        *act_dst1 = uint4(0u);
    }
    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    device const half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
    device const half* x_row1 = x_row0 + 32ul * ulong(in_features);

    for (uint b = 0u; b < num_blocks; ++b) {
        if (r0_ok) {
            *act_dst0 = *reinterpret_cast<device const uint4*>(x_row0);
        }
        if (r1_ok) {
            *act_dst1 = *reinterpret_cast<device const uint4*>(x_row1);
        }
        if (valid_col) {
            device const uchar* blk_ptr = w_col_base + ulong(b) * GGML_Q8_0_BLOCK_BYTES;
            const float d = ggml_lin_load_f16(blk_ptr);
            device const char* q = reinterpret_cast<device const char*>(blk_ptr + 2ul + ulong(wk));
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const uint o = u * 4u;
                w_dst[u] = half4(
                    half(d * float(q[o + 0u])),
                    half(d * float(q[o + 1u])),
                    half(d * float(q[o + 2u])),
                    half(d * float(q[o + 3u]))
                );
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ggml_m64_fold_k32(act_tile, w_tile, sg_m, sg_n, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        x_row0 += GGML_M64_BK;
        x_row1 += GGML_M64_BK;
    }

    ggml_m64_store_out(out, rows, out_features, out_stride, row_base, col_base, full_m, full_n, sg_m, sg_n, slid, acc);
}

/// `Q5_K` direct `64x64x32` HMMA (`9 <= M < 320` and any unaligned `N % 64 != 0`).
/// Grid: `(ceil(out_features / 64), ceil(rows / 64), 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `9,728 B` (`9.50 KiB` -> `3` TGs/core on Apple8).
kernel void ggml_q5_k_f16_matmul_m64(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;

    const uint grid_cols = (out_features + GGML_M64_BN - 1u) / GGML_M64_BN;
    const uint grid_rows = (rows + GGML_M64_BM - 1u) / GGML_M64_BM;
    const uint2 swizzled = ggml_m64_swizzle_tile(grid.xy, grid_cols, grid_rows);
    const uint col_base = swizzled.x * GGML_M64_BN;
    const uint row_base = swizzled.y * GGML_M64_BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    const bool full_m = row_base + GGML_M64_BM <= rows;
    const bool full_n = col_base + GGML_M64_BN <= out_features;

    alignas(16) threadgroup half act_tile[GGML_M64_BM * GGML_M64_ACT_STRIDE];
    alignas(16) threadgroup half w_tile[GGML_M64_BN * GGML_M64_W_STRIDE];

    const uint lane = tid.x;
    const uint sg_m = sgi >> 1u;
    const uint sg_n = sgi & 1u;

    const uint ar0 = lane >> 2u;         // 0..31
    const uint ak = (lane & 3u) * 8u;    // 0, 8, 16, 24
    threadgroup uint4* act_dst0 = reinterpret_cast<threadgroup uint4*>(act_tile + ar0 * GGML_M64_ACT_STRIDE + ak);
    threadgroup uint4* act_dst1 = reinterpret_cast<threadgroup uint4*>(act_tile + (ar0 + 32u) * GGML_M64_ACT_STRIDE + ak);

    const uint wbi = lane >> 1u;         // 0..63
    const uint wk = (lane & 1u) * 16u;   // 0 or 16
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + wbi * GGML_M64_W_STRIDE + wk);

    const uint num_sb = in_features >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q5_K_BLOCK_BYTES;
    const bool valid_col = full_n || ((col_base + wbi) < out_features);
    const ulong global_col = ulong(params.start_row) + ulong(col_base + wbi);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const bool r0_ok = full_m || ((row_base + ar0) < rows);
    const bool r1_ok = full_m || ((row_base + ar0 + 32u) < rows);
    if (!r0_ok) {
        *act_dst0 = uint4(0u);
    }
    if (!r1_ok) {
        *act_dst1 = uint4(0u);
    }
    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    device const half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
    device const half* x_row1 = x_row0 + 32ul * ulong(in_features);

    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_Q5_K_BLOCK_BYTES;
        const float d = valid_col ? ggml_lin_load_f16(blk_ptr) : 0.0f;
        const float dmin = valid_col ? ggml_lin_load_f16(blk_ptr + 2ul) : 0.0f;
        device const uchar* scales = blk_ptr + 4ul;
        device const uchar* qh = blk_ptr + 16ul + ulong(wk);

        for (uint is = 0u; is < 8u; ++is) {
            if (r0_ok) {
                *act_dst0 = *reinterpret_cast<device const uint4*>(x_row0);
            }
            if (r1_ok) {
                *act_dst1 = *reinterpret_cast<device const uint4*>(x_row1);
            }
            if (valid_col) {
                const uint p = is >> 1u;
                const uint is_hi = is & 1u;
                const uchar qh_mask = uchar(1u << is);
                const uchar2 sc_m = ggml_lin_scale_min_k4(is, scales);
                const float dl = d * float(sc_m.x);
                const float ml = dmin * float(sc_m.y);
                device const uchar* qs = blk_ptr + 48ul + ulong(p) * 32ul + ulong(wk);

                if (is_hi == 0u) {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint o = u * 4u;
                        const float4 qf = float4(
                            float(uint(qs[o + 0u] & 0x0Fu) + ((qh[o + 0u] & qh_mask) != 0u ? 16u : 0u)),
                            float(uint(qs[o + 1u] & 0x0Fu) + ((qh[o + 1u] & qh_mask) != 0u ? 16u : 0u)),
                            float(uint(qs[o + 2u] & 0x0Fu) + ((qh[o + 2u] & qh_mask) != 0u ? 16u : 0u)),
                            float(uint(qs[o + 3u] & 0x0Fu) + ((qh[o + 3u] & qh_mask) != 0u ? 16u : 0u))
                        );
                        w_dst[u] = half4(fma(float4(dl), qf, float4(-ml)));
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint o = u * 4u;
                        const float4 qf = float4(
                            float(uint(qs[o + 0u] >> 4u) + ((qh[o + 0u] & qh_mask) != 0u ? 16u : 0u)),
                            float(uint(qs[o + 1u] >> 4u) + ((qh[o + 1u] & qh_mask) != 0u ? 16u : 0u)),
                            float(uint(qs[o + 2u] >> 4u) + ((qh[o + 2u] & qh_mask) != 0u ? 16u : 0u)),
                            float(uint(qs[o + 3u] >> 4u) + ((qh[o + 3u] & qh_mask) != 0u ? 16u : 0u))
                        );
                        w_dst[u] = half4(fma(float4(dl), qf, float4(-ml)));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ggml_m64_fold_k32(act_tile, w_tile, sg_m, sg_n, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_row0 += GGML_M64_BK;
            x_row1 += GGML_M64_BK;
        }
    }

    ggml_m64_store_out(out, rows, out_features, out_stride, row_base, col_base, full_m, full_n, sg_m, sg_n, slid, acc);
}

// ===========================================================================
// 4. Embedding Gather (`Q8_0`, `Q5_K` -> FP32 rows `[token_count, hidden_size]`)
// ===========================================================================

/// `Q8_0` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(ceil(hidden_size / 128), token_count, 1)`, threadgroup: `128` threads.
kernel void ggml_q8_0_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint elem = grid.x * 128u + tid.x;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_blocks = ulong(params.hidden_size >> 5u);
    const ulong row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    const uint blk = elem >> 5u;
    const uint in_blk = elem & 31u;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(blk) * GGML_Q8_0_BLOCK_BYTES;

    const float d = ggml_lin_load_f16(blk_ptr);
    const char q = *reinterpret_cast<device const char*>(blk_ptr + 2ul + ulong(in_blk));
    out[out_idx] = d * float(q);
}

/// `Q5_K` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(hidden_size / 256, token_count, 1)`, threadgroup: `256` threads.
kernel void ggml_q5_k_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint sb = grid.x;
    const uint elem_in_sb = tid.x;
    const uint elem = sb * GGML_Q5_K_BLOCK_ELEMS + elem_in_sb;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb = ulong(params.hidden_size >> 8u);
    const ulong row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(sb) * GGML_Q5_K_BLOCK_BYTES;

    const uint is = elem_in_sb >> 5u;
    const uint l = elem_in_sb & 31u;
    const uint p = is >> 1u;
    const uint is_hi = is & 1u;
    const uchar qh_mask = uchar(1u << is);

    const float d = ggml_lin_load_f16(blk_ptr);
    const float dmin = ggml_lin_load_f16(blk_ptr + 2ul);
    const uchar2 sc_m = ggml_lin_scale_min_k4(is, blk_ptr + 4ul);
    const float dl = d * float(sc_m.x);
    const float ml = dmin * float(sc_m.y);

    const uchar qs_b = blk_ptr[48ul + ulong(p) * 32ul + ulong(l)];
    const uchar qh_b = blk_ptr[16ul + ulong(l)];
    const uint q5 = ((is_hi == 0u) ? uint(qs_b & 0x0Fu) : uint(qs_b >> 4u))
        + ((qh_b & qh_mask) != 0u ? 16u : 0u);
    out[out_idx] = fma(dl, float(q5), -ml);
}

// ===========================================================================
// 5. Additional GGML Formats (`Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`)
// ===========================================================================

// ---------------------------------------------------------------------------
// 5a. Shared BK=32 weight-half (`wk ∈ {0, 16}` -> `w_dst[0..3]`) staging helpers
// ---------------------------------------------------------------------------

GGML_LIN_INLINE void ggml_lin_stage_q6_k_sub32(
    device const uchar* blk_ptr,
    uint s,
    uint wk,
    threadgroup half4* w_dst
) {
    const uint h = s >> 2u;
    const uint q = s & 3u;
    const float d = ggml_lin_load_f16(blk_ptr + 208ul);
    const float sc = float(*reinterpret_cast<device const char*>(
        blk_ptr + 192ul + ulong(h * 8u + q * 2u + (wk >> 4u))
    ));
    const float ds = d * sc;
    const uint qh_shift = q * 2u;
    const bool is_hi = (q >> 1u) != 0u;
    device const packed_uchar4* ql4 =
        reinterpret_cast<device const packed_uchar4*>(blk_ptr + ulong(h * 64u + (q & 1u) * 32u + wk));
    device const packed_uchar4* qh4 =
        reinterpret_cast<device const packed_uchar4*>(blk_ptr + 128ul + ulong(h * 32u + wk));

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const packed_uchar4 vl = ql4[u];
        const packed_uchar4 vh = qh4[u];
        const int q0 = int((is_hi ? uint(vl[0] >> 4u) : uint(vl[0] & 0x0Fu)) | (((uint(vh[0]) >> qh_shift) & 3u) << 4u)) - 32;
        const int q1 = int((is_hi ? uint(vl[1] >> 4u) : uint(vl[1] & 0x0Fu)) | (((uint(vh[1]) >> qh_shift) & 3u) << 4u)) - 32;
        const int q2 = int((is_hi ? uint(vl[2] >> 4u) : uint(vl[2] & 0x0Fu)) | (((uint(vh[2]) >> qh_shift) & 3u) << 4u)) - 32;
        const int q3 = int((is_hi ? uint(vl[3] >> 4u) : uint(vl[3] & 0x0Fu)) | (((uint(vh[3]) >> qh_shift) & 3u) << 4u)) - 32;
        w_dst[u] = half4(float4(float(q0), float(q1), float(q2), float(q3)) * ds);
    }
}

GGML_LIN_INLINE void ggml_lin_stage_q4_k_sub32(
    device const uchar* blk_ptr,
    uint is,
    uint wk,
    threadgroup half4* w_dst
) {
    const uint p = is >> 1u;
    const bool is_hi = (is & 1u) != 0u;
    const float d = ggml_lin_load_f16(blk_ptr);
    const float dmin = ggml_lin_load_f16(blk_ptr + 2ul);
    const uchar2 sc_m = ggml_lin_scale_min_k4(is, blk_ptr + 4ul);
    const float4 vdl = float4(d * float(sc_m.x));
    const float4 vneg_ml = float4(-(dmin * float(sc_m.y)));
    device const packed_uchar4* qs4 =
        reinterpret_cast<device const packed_uchar4*>(blk_ptr + 16ul + ulong(p * 32u + wk));

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const packed_uchar4 v = qs4[u];
        const float4 qf = is_hi
            ? float4(float(v[0] >> 4u), float(v[1] >> 4u), float(v[2] >> 4u), float(v[3] >> 4u))
            : float4(float(v[0] & 0x0Fu), float(v[1] & 0x0Fu), float(v[2] & 0x0Fu), float(v[3] & 0x0Fu));
        w_dst[u] = half4(fma(vdl, qf, vneg_ml));
    }
}

GGML_LIN_INLINE void ggml_lin_stage_iq4_xs_sub32(
    device const uchar* blk_ptr,
    uint ib,
    uint wk,
    threadgroup half4* w_dst
) {
    const float d = ggml_lin_load_f16(blk_ptr);
    const ushort scales_h = *reinterpret_cast<device const ushort*>(blk_ptr + 2ul);
    const uchar sc_l_byte = blk_ptr[4ul + ulong(ib >> 1u)];
    const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu)
        | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
    const float dl = d * float(int(ls) - 32);
    const bool is_hi = (wk != 0u);
    device const packed_uchar4* qs4 =
        reinterpret_cast<device const packed_uchar4*>(blk_ptr + 8ul + ulong(ib) * 16ul);

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const packed_uchar4 v = qs4[u];
        const float4 qf = is_hi
            ? float4(
                float(GGML_LIN_KVALUES_IQ4_NL[v[0] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[1] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[2] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[3] >> 4u]))
            : float4(
                float(GGML_LIN_KVALUES_IQ4_NL[v[0] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[1] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[2] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[3] & 0x0Fu]));
        w_dst[u] = half4(qf * dl);
    }
}

GGML_LIN_INLINE void ggml_lin_stage_iq4_nl_blk32(
    device const uchar* blk_ptr,
    uint wk,
    threadgroup half4* w_dst
) {
    const float d = ggml_lin_load_f16(blk_ptr);
    const bool is_hi = (wk != 0u);
    device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(blk_ptr + 2ul);

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const packed_uchar4 v = qs4[u];
        const float4 qf = is_hi
            ? float4(
                float(GGML_LIN_KVALUES_IQ4_NL[v[0] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[1] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[2] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[3] >> 4u]))
            : float4(
                float(GGML_LIN_KVALUES_IQ4_NL[v[0] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[1] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[2] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[v[3] & 0x0Fu]));
        w_dst[u] = half4(qf * d);
    }
}

GGML_LIN_INLINE void ggml_lin_stage_iq3_s_sub32(
    device const uchar* blk_ptr,
    uint ib32,
    uint wk,
    threadgroup half4* w_dst
) {
    const float d = ggml_lin_load_f16(blk_ptr);
    const uchar sc_byte = blk_ptr[106ul + ulong(ib32 >> 1u)];
    const uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_byte & 0x0Fu) : uint(sc_byte >> 4u);
    const float db = d * float(1u + 2u * sc4);
    const uchar qh_b = blk_ptr[66ul + ulong(ib32)];
    const uint q_base = wk >> 2u; // 0 or 4
    const packed_uchar4 qsv =
        *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 2ul + ulong(ib32 * 8u + q_base));
    device const uchar* sp = blk_ptr + 74ul + ulong(ib32 * 4u + (q_base >> 1u));
    const uchar s0 = sp[0];
    const uchar s1 = sp[1];

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const uint q = q_base + u;
        const uint idx = uint(qsv[u]) | (((uint(qh_b) >> q) & 1u) << 8u);
        const ushort g = GGML_LIN_IQ3_S_GRID[idx];
        const uchar sb = (u < 2u) ? s0 : s1;
        const uint sh = (u & 1u) * 4u;
        const float v0 = float((g >> 0u) & 0x0Fu) * ((((sb >> (sh + 0u)) & 1u) != 0u) ? -1.0f : 1.0f);
        const float v1 = float((g >> 4u) & 0x0Fu) * ((((sb >> (sh + 1u)) & 1u) != 0u) ? -1.0f : 1.0f);
        const float v2 = float((g >> 8u) & 0x0Fu) * ((((sb >> (sh + 2u)) & 1u) != 0u) ? -1.0f : 1.0f);
        const float v3 = float((g >> 12u) & 0x0Fu) * ((((sb >> (sh + 3u)) & 1u) != 0u) ? -1.0f : 1.0f);
        w_dst[u] = half4(float4(v0, v1, v2, v3) * db);
    }
}

GGML_LIN_INLINE void ggml_lin_stage_q2_0_sub32(
    device const uchar* blk_ptr,
    uint sub,
    uint wk,
    threadgroup half4* w_dst
) {
    const float d = ggml_lin_load_f16(blk_ptr);
    const packed_uchar4 qsv =
        *reinterpret_cast<device const packed_uchar4*>(blk_ptr + 2ul + ulong(sub * 8u + (wk >> 2u)));
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const uchar b = qsv[u];
        w_dst[u] = half4(float4(
            float(int((b >> 0u) & 3u) - 1),
            float(int((b >> 2u) & 3u) - 1),
            float(int((b >> 4u) & 3u) - 1),
            float(int((b >> 6u) & 3u) - 1)
        ) * d);
    }
}

// ---------------------------------------------------------------------------
// 5b. Decode GEMV (`_r1`, plus `_r4` for `IQ4_NL` & `Q2_0`)
// ---------------------------------------------------------------------------

/// `Q6_K` decode GEMV (`M = 1`, also serves `x_half: None` `2 <= M <= 4` fallback via `grid.y = rows`).
/// 16-lane/SB (`2`-SB/warp) zero-redundancy `12 B/lane` weight reads, `nr0 = 2` (`8` cols/TG).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_q6_k_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q6_K_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + global_col0 * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;       // 0..1 parallel super-blocks per warp
    const uint tid = slid & 15u;      // 0..15 lanes per super-block
    const uint ip = tid >> 3u;        // 0..1 128-element half
    const uint il = tid & 7u;         // 0..7 4-element quad within 0..31
    const uint l0 = 4u * il;          // 0, 4, ..., 28
    const uint is = 8u * ip + (il >> 2u);
    const uint y_off = 128u * ip + l0;
    const ulong ql_off = 64ul * ulong(ip) + ulong(l0);
    const ulong qh_off = 128ul + 32ul * ulong(ip) + ulong(l0);
    const ulong sc_off = 192ul + ulong(is);

    const uint valid_cols = min(2u, params.out_features - col0);
    float sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(y_off);
        const float4 y0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 y1 = *reinterpret_cast<device const float4*>(xp + 32u);
        const float4 y2 = *reinterpret_cast<device const float4*>(xp + 64u);
        const float4 y3 = *reinterpret_cast<device const float4*>(xp + 96u);

        const ulong sb_off = ulong(sb) * GGML_Q6_K_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            const float d = ggml_lin_load_f16(blk + 208ul);
            const float sc0 = float(*reinterpret_cast<device const char*>(blk + sc_off));
            const float sc2 = float(*reinterpret_cast<device const char*>(blk + sc_off + 2ul));
            const float sc4 = float(*reinterpret_cast<device const char*>(blk + sc_off + 4ul));
            const float sc6 = float(*reinterpret_cast<device const char*>(blk + sc_off + 6ul));

            const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(blk + ql_off);
            const packed_uchar4 q2 = *reinterpret_cast<device const packed_uchar4*>(blk + ql_off + 32ul);
            const packed_uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qh_off);

            const float4 w0 = float4(
                float(int((uint(q1[0]) & 0x0Fu) | ((uint(qh[0]) & 0x03u) << 4u)) - 32),
                float(int((uint(q1[1]) & 0x0Fu) | ((uint(qh[1]) & 0x03u) << 4u)) - 32),
                float(int((uint(q1[2]) & 0x0Fu) | ((uint(qh[2]) & 0x03u) << 4u)) - 32),
                float(int((uint(q1[3]) & 0x0Fu) | ((uint(qh[3]) & 0x03u) << 4u)) - 32)
            );
            const float4 w1 = float4(
                float(int((uint(q2[0]) & 0x0Fu) | ((uint(qh[0]) & 0x0Cu) << 2u)) - 32),
                float(int((uint(q2[1]) & 0x0Fu) | ((uint(qh[1]) & 0x0Cu) << 2u)) - 32),
                float(int((uint(q2[2]) & 0x0Fu) | ((uint(qh[2]) & 0x0Cu) << 2u)) - 32),
                float(int((uint(q2[3]) & 0x0Fu) | ((uint(qh[3]) & 0x0Cu) << 2u)) - 32)
            );
            const float4 w2 = float4(
                float(int((uint(q1[0]) >> 4u) | (uint(qh[0]) & 0x30u)) - 32),
                float(int((uint(q1[1]) >> 4u) | (uint(qh[1]) & 0x30u)) - 32),
                float(int((uint(q1[2]) >> 4u) | (uint(qh[2]) & 0x30u)) - 32),
                float(int((uint(q1[3]) >> 4u) | (uint(qh[3]) & 0x30u)) - 32)
            );
            const float4 w3 = float4(
                float(int((uint(q2[0]) >> 4u) | ((uint(qh[0]) & 0xC0u) >> 2u)) - 32),
                float(int((uint(q2[1]) >> 4u) | ((uint(qh[1]) & 0xC0u) >> 2u)) - 32),
                float(int((uint(q2[2]) >> 4u) | ((uint(qh[2]) & 0xC0u) >> 2u)) - 32),
                float(int((uint(q2[3]) >> 4u) | ((uint(qh[3]) & 0xC0u) >> 2u)) - 32)
            );

            const float sums0 = dot(w0, y0);
            const float sums1 = dot(w1, y1);
            const float sums2 = dot(w2, y2);
            const float sums3 = dot(w3, y3);
            sumf[r] = fma(
                d,
                fma(sums0, sc0, fma(sums1, sc2, fma(sums2, sc4, sums3 * sc6))),
                sumf[r]
            );
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `Q4_K` decode GEMV (`M = 1`, also serves `x_half: None` `2 <= M <= 4` fallback via `grid.y = rows`).
/// 16-lane/SB (`2`-SB/warp) `8 B/lane` weight reads, `nr0 = 2` (`8` cols/TG).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_q4_k_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q4_K_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + global_col0 * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;       // 0..1 parallel super-blocks per warp
    const uint tid16 = slid & 15u;    // 0..15 lanes per super-block
    const uint iq = tid16 >> 3u;      // 0..1 64-element half-pair
    const uint ir = tid16 & 7u;       // 0..7 4-element quad
    const uint l0 = 4u * ir;          // 0, 4, ..., 28
    const uint q_off = 32u * iq + l0;
    const uint y_off = 64u * iq + l0;

    const uint valid_cols = min(2u, params.out_features - col0);
    float sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* y1 = x_row + ulong(sb) * 256ul + ulong(y_off);
        device const float* y2 = y1 + 128ul;

        const float4 yl0 = *reinterpret_cast<device const float4*>(y1 + 0u);
        const float4 yl1 = *reinterpret_cast<device const float4*>(y1 + 32u);
        const float4 yh0 = *reinterpret_cast<device const float4*>(y2 + 0u);
        const float4 yh1 = *reinterpret_cast<device const float4*>(y2 + 32u);

        const float sumy0 = (yl0.x + yl0.y) + (yl0.z + yl0.w);
        const float sumy1 = (yl1.x + yl1.y) + (yl1.z + yl1.w);
        const float sumy2 = (yh0.x + yh0.y) + (yh0.z + yh0.w);
        const float sumy3 = (yh1.x + yh1.y) + (yh1.z + yh1.w);

        const ulong sb_off = ulong(sb) * GGML_Q4_K_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            const float d = ggml_lin_load_f16(blk);
            const float dmin = ggml_lin_load_f16(blk + 2ul);
            device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4ul) + iq;
            const ushort sc0 = a[0] & 0x3f3fu;
            const ushort sc1 = a[2] & 0x3f3fu;
            const ushort sc2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u);
            const ushort sc3 = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u);

            const float s_l0 = float(sc0 & 0xffu);
            const float s_l1 = float(sc0 >> 8u);
            const float m_l0 = float(sc1 & 0xffu);
            const float m_l1 = float(sc1 >> 8u);
            const float s_h0 = float(sc2 & 0xffu);
            const float s_h1 = float(sc2 >> 8u);
            const float m_h0 = float(sc3 & 0xffu);
            const float m_h1 = float(sc3 >> 8u);

            const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(q_off));
            const packed_uchar4 v2 = *reinterpret_cast<device const packed_uchar4*>(blk + 80ul + ulong(q_off));

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #define Q4K_STEP(V1, V2, YL0, YL1, YH0, YH1) \
                { \
                    a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                    a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                    a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                    a3 = fma(YH1, float((V2) & 0xF0u), a3); \
                }

            Q4K_STEP(v1[0], v2[0], yl0.x, yl1.x, yh0.x, yh1.x)
            Q4K_STEP(v1[1], v2[1], yl0.y, yl1.y, yh0.y, yh1.y)
            Q4K_STEP(v1[2], v2[2], yl0.z, yl1.z, yh0.z, yh1.z)
            Q4K_STEP(v1[3], v2[3], yl0.w, yl1.w, yh0.w, yh1.w)
            #undef Q4K_STEP

            const float pos = s_l0 * a0 + s_l1 * (a1 * 0.0625f) + s_h0 * a2 + s_h1 * (a3 * 0.0625f);
            const float neg = sumy0 * m_l0 + sumy1 * m_l1 + sumy2 * m_h0 + sumy3 * m_h1;
            sumf[r] = fma(d, pos, fma(-dmin, neg, sumf[r]));
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `IQ4_XS` decode GEMV (`M = 1`, also serves `x_half: None` `2 <= M <= 4` fallback via `grid.y = rows`).
/// 16-lane/SB (`2`-SB/warp) with `64 B` TG-SRAM LUT, `8 B/lane` weight reads, `nr0 = 2` (`8` cols/TG).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_iq4_xs_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid.x < 16u) {
        lut[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_IQ4_XS_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + global_col0 * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;       // 0..1 parallel super-blocks per warp
    const uint it = slid & 15u;       // 0..15 lanes per super-block
    const uint ib = it >> 1u;         // 0..7 sub-block of 32 weights
    const uint il = it & 1u;          // 0..1 8-byte half of qs sub-block
    const ulong qs_off = 8ul + ulong(ib) * 16ul + ulong(il) * 8ul;

    const uint valid_cols = min(2u, params.out_features - col0);
    float sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(ib * 32u + il * 8u);
        const float4 xl0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 xl1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 xh0 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 xh1 = *reinterpret_cast<device const float4*>(xp + 20u);

        const ulong sb_off = ulong(sb) * GGML_IQ4_XS_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            const float d = ggml_lin_load_f16(blk);
            const ushort scales_h = *reinterpret_cast<device const ushort*>(blk + 2ul);
            const uchar sc_l_byte = blk[4ul + ulong(ib >> 1u)];
            const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu)
                | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            const float dl = d * float(int(ls) - 32);

            const packed_uchar4 v0 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off);
            const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off + 4ul);

            const float4 wl0 = float4(
                lut[v0[0] & 0x0Fu], lut[v0[1] & 0x0Fu], lut[v0[2] & 0x0Fu], lut[v0[3] & 0x0Fu]
            );
            const float4 wh0 = float4(
                lut[v0[0] >> 4u], lut[v0[1] >> 4u], lut[v0[2] >> 4u], lut[v0[3] >> 4u]
            );
            const float4 wl1 = float4(
                lut[v1[0] & 0x0Fu], lut[v1[1] & 0x0Fu], lut[v1[2] & 0x0Fu], lut[v1[3] & 0x0Fu]
            );
            const float4 wh1 = float4(
                lut[v1[0] >> 4u], lut[v1[1] >> 4u], lut[v1[2] >> 4u], lut[v1[3] >> 4u]
            );

            const float dot_acc = (dot(wl0, xl0) + dot(wh0, xh0)) + (dot(wl1, xl1) + dot(wh1, xh1));
            sumf[r] = fma(dl, dot_acc, sumf[r]);
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `IQ4_NL` decode GEMV (`M = 1`, supports arbitrary `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_iq4_nl_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_IQ4_NL_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_row0 = weights + base_off + global_col0 * row_bytes;
    device const uchar* w_row1 = has_col1 ? (w_row0 + row_bytes) : w_row0;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 2u;     // 0..7
    const uint lane_in_blk = slid & 3u;      // 0..3
    const bool is_hi = (lane_in_blk >> 1u) != 0u;
    const uint qs_off = (lane_in_blk & 1u) * 8u;
    const uint elem_off = lane_in_blk * 8u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        device const float* xp = x_row + ulong(b) * 32ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const ulong boff = ulong(b) * GGML_IQ4_NL_BLOCK_BYTES;

        {
            device const uchar* bp = w_row0 + boff;
            const float d = ggml_lin_load_f16(bp);
            const packed_uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(bp + 2ul + ulong(qs_off));
            const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(bp + 6ul + ulong(qs_off));
            const float4 w0 = is_hi
                ? float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[0] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[1] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[2] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[3] >> 4u]))
                : float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[0] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[1] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[2] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[3] & 0x0Fu]));
            const float4 w1 = is_hi
                ? float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[0] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[1] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[2] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[3] >> 4u]))
                : float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[0] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[1] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[2] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[3] & 0x0Fu]));
            acc0 = fma(d, dot(w0, x0) + dot(w1, x1), acc0);
        }
        if (has_col1) {
            device const uchar* bp = w_row1 + boff;
            const float d = ggml_lin_load_f16(bp);
            const packed_uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(bp + 2ul + ulong(qs_off));
            const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(bp + 6ul + ulong(qs_off));
            const float4 w0 = is_hi
                ? float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[0] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[1] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[2] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[3] >> 4u]))
                : float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[0] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[1] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[2] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q0[3] & 0x0Fu]));
            const float4 w1 = is_hi
                ? float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[0] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[1] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[2] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[3] >> 4u]))
                : float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[0] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[1] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[2] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1[3] & 0x0Fu]));
            acc1 = fma(d, dot(w0, x0) + dot(w1, x1), acc1);
        }
    }

    const float sum0 = simd_sum(acc0);
    const float sum1 = has_col1 ? simd_sum(acc1) : 0.0f;
    if (slid == 0u) {
        const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
        const ulong base_out = ulong(row) * out_stride + ulong(col0);
        out[base_out] = sum0;
        if (has_col1) {
            out[base_out + 1ul] = sum1;
        }
    }
}

/// `IQ4_NL` small-batch weight-sharing FP32 GEMV (`2 <= rows <= 4`).
/// Grid: `(ceil(out_features / 8), 1, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_iq4_nl_f32_gemv_r4(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (rows == 0u || rows > 4u || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_IQ4_NL_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_row0 = weights + base_off + global_col0 * row_bytes;
    device const uchar* w_row1 = has_col1 ? (w_row0 + row_bytes) : w_row0;

    const uint blk_in_step = slid >> 2u;
    const uint lane_in_blk = slid & 3u;
    const bool is_hi = (lane_in_blk >> 1u) != 0u;
    const uint qs_off = (lane_in_blk & 1u) * 8u;
    const uint elem_off = lane_in_blk * 8u;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        const ulong boff = ulong(b) * GGML_IQ4_NL_BLOCK_BYTES;
        device const uchar* bp0 = w_row0 + boff;
        const float d0 = ggml_lin_load_f16(bp0);
        const packed_uchar4 q0a = *reinterpret_cast<device const packed_uchar4*>(bp0 + 2ul + ulong(qs_off));
        const packed_uchar4 q0b = *reinterpret_cast<device const packed_uchar4*>(bp0 + 6ul + ulong(qs_off));
        const float4 w0a = (is_hi
            ? float4(
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[0] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[1] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[2] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[3] >> 4u]))
            : float4(
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[0] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[1] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[2] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0a[3] & 0x0Fu]))) * d0;
        const float4 w0b = (is_hi
            ? float4(
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[0] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[1] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[2] >> 4u]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[3] >> 4u]))
            : float4(
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[0] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[1] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[2] & 0x0Fu]),
                float(GGML_LIN_KVALUES_IQ4_NL[q0b[3] & 0x0Fu]))) * d0;

        float4 w1a = float4(0.0f);
        float4 w1b = float4(0.0f);
        if (has_col1) {
            device const uchar* bp1 = w_row1 + boff;
            const float d1 = ggml_lin_load_f16(bp1);
            const packed_uchar4 q1a = *reinterpret_cast<device const packed_uchar4*>(bp1 + 2ul + ulong(qs_off));
            const packed_uchar4 q1b = *reinterpret_cast<device const packed_uchar4*>(bp1 + 6ul + ulong(qs_off));
            w1a = (is_hi
                ? float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[0] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[1] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[2] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[3] >> 4u]))
                : float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[0] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[1] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[2] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1a[3] & 0x0Fu]))) * d1;
            w1b = (is_hi
                ? float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[0] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[1] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[2] >> 4u]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[3] >> 4u]))
                : float4(
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[0] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[1] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[2] & 0x0Fu]),
                    float(GGML_LIN_KVALUES_IQ4_NL[q1b[3] & 0x0Fu]))) * d1;
        }

        const ulong x_blk_off = ulong(b) * 32ul + ulong(elem_off);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= rows) {
                break;
            }
            device const float* xp = x + ulong(r) * ulong(k) + x_blk_off;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            acc0[r] += dot(w0a, x0) + dot(w0b, x1);
            if (has_col1) {
                acc1[r] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r >= rows) {
            break;
        }
        const float sum0 = simd_sum(acc0[r]);
        const float sum1 = has_col1 ? simd_sum(acc1[r]) : 0.0f;
        if (slid == 0u) {
            const ulong base_out = ulong(r) * out_stride + ulong(col0);
            out[base_out] = sum0;
            if (has_col1) {
                out[base_out + 1ul] = sum1;
            }
        }
    }
}

/// `IQ3_S` decode GEMV (`M = 1`, also serves `x_half: None` `2 <= M <= 4` fallback via `grid.y = rows`).
/// 16-lane/SB (`2`-SB/warp) with `1,024 B` TG-SRAM `s_grid[512]`, `nr0 = 2` (`8` cols/TG).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_iq3_s_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup ushort s_grid[512];
    for (uint i = tid.x; i < 512u; i += 128u) {
        s_grid[i] = GGML_LIN_IQ3_S_GRID[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_IQ3_S_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + global_col0 * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;       // 0..1 parallel super-blocks per warp
    const uint tid16 = slid & 15u;    // 0..15 lanes per super-block
    const uint ib32 = tid16 >> 1u;    // 0..7 sub-block of 32 weights
    const uint half_sub = tid16 & 1u; // 0..1 16-weight half
    const ulong qs_off = 2ul + ulong(ib32) * 8ul + ulong(half_sub) * 4ul;
    const ulong qh_off = 66ul + ulong(ib32);
    const ulong signs_off = 74ul + ulong(ib32) * 4ul + ulong(half_sub) * 2ul;
    const ulong sc_off = 106ul + ulong(ib32 >> 1u);
    const bool sc_hi = (ib32 & 1u) != 0u;
    const uint qh_shift_base = half_sub * 4u;

    const uint valid_cols = min(2u, params.out_features - col0);
    float sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(ib32 * 32u + half_sub * 16u);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);

        const ulong sb_off = ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            const float d = ggml_lin_load_f16(blk);
            const uchar sc_byte = blk[sc_off];
            const uint sc4 = sc_hi ? uint(sc_byte >> 4u) : uint(sc_byte & 0x0Fu);
            const float db = d * float(1u + 2u * sc4);
            const uchar qh_b = blk[qh_off];
            const packed_uchar4 qa = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off);
            const uchar s0 = blk[signs_off];
            const uchar s1 = blk[signs_off + 1ul];

            float dot_acc = 0.0f;
            #define IQ3S_QUAD(QIDX, QB, SBYTE, SSHIFT, XV) \
                { \
                    const uint idx = uint(QB) | (((uint(qh_b) >> (QIDX)) & 1u) << 8u); \
                    const ushort g = s_grid[idx]; \
                    const float4 wv = float4( \
                        float((g >> 0u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 0u)) & 1u) != 0u ? -1.0f : 1.0f), \
                        float((g >> 4u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 1u)) & 1u) != 0u ? -1.0f : 1.0f), \
                        float((g >> 8u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 2u)) & 1u) != 0u ? -1.0f : 1.0f), \
                        float((g >> 12u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 3u)) & 1u) != 0u ? -1.0f : 1.0f) \
                    ); \
                    dot_acc += dot(wv, (XV)); \
                }

            IQ3S_QUAD(qh_shift_base + 0u, qa[0], s0, 0u, x0)
            IQ3S_QUAD(qh_shift_base + 1u, qa[1], s0, 4u, x1)
            IQ3S_QUAD(qh_shift_base + 2u, qa[2], s1, 0u, x2)
            IQ3S_QUAD(qh_shift_base + 3u, qa[3], s1, 4u, x3)
            #undef IQ3S_QUAD

            sumf[r] = fma(db, dot_acc, sumf[r]);
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `Q2_0` decode GEMV (`M = 1`, supports arbitrary `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_q2_0_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 6u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q2_0_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_row0 = weights + base_off + global_col0 * row_bytes;
    device const uchar* w_row1 = has_col1 ? (w_row0 + row_bytes) : w_row0;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 3u;     // 0..3
    const uint lane_in_blk = slid & 7u;      // 0..7 -> 8 weights = 2 bytes
    const uint elem_off = lane_in_blk * 8u;
    const uint qs_off = lane_in_blk * 2u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 4u) {
        device const float* xp = x_row + ulong(b) * 64ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const ulong boff = ulong(b) * GGML_Q2_0_BLOCK_BYTES;

        {
            device const uchar* bp = w_row0 + boff;
            const float d = ggml_lin_load_f16(bp);
            const uchar b0 = bp[2ul + ulong(qs_off)];
            const uchar b1 = bp[3ul + ulong(qs_off)];
            const float4 w0 = float4(
                float(int((b0 >> 0u) & 3u) - 1),
                float(int((b0 >> 2u) & 3u) - 1),
                float(int((b0 >> 4u) & 3u) - 1),
                float(int((b0 >> 6u) & 3u) - 1));
            const float4 w1 = float4(
                float(int((b1 >> 0u) & 3u) - 1),
                float(int((b1 >> 2u) & 3u) - 1),
                float(int((b1 >> 4u) & 3u) - 1),
                float(int((b1 >> 6u) & 3u) - 1));
            acc0 = fma(d, dot(w0, x0) + dot(w1, x1), acc0);
        }
        if (has_col1) {
            device const uchar* bp = w_row1 + boff;
            const float d = ggml_lin_load_f16(bp);
            const uchar b0 = bp[2ul + ulong(qs_off)];
            const uchar b1 = bp[3ul + ulong(qs_off)];
            const float4 w0 = float4(
                float(int((b0 >> 0u) & 3u) - 1),
                float(int((b0 >> 2u) & 3u) - 1),
                float(int((b0 >> 4u) & 3u) - 1),
                float(int((b0 >> 6u) & 3u) - 1));
            const float4 w1 = float4(
                float(int((b1 >> 0u) & 3u) - 1),
                float(int((b1 >> 2u) & 3u) - 1),
                float(int((b1 >> 4u) & 3u) - 1),
                float(int((b1 >> 6u) & 3u) - 1));
            acc1 = fma(d, dot(w0, x0) + dot(w1, x1), acc1);
        }
    }

    const float sum0 = simd_sum(acc0);
    const float sum1 = has_col1 ? simd_sum(acc1) : 0.0f;
    if (slid == 0u) {
        const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
        const ulong base_out = ulong(row) * out_stride + ulong(col0);
        out[base_out] = sum0;
        if (has_col1) {
            out[base_out + 1ul] = sum1;
        }
    }
}

/// `Q2_0` small-batch weight-sharing FP32 GEMV (`2 <= rows <= 4`).
/// Grid: `(ceil(out_features / 8), 1, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_q2_0_f32_gemv_r4(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (rows == 0u || rows > 4u || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 6u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q2_0_BLOCK_BYTES;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_row0 = weights + base_off + global_col0 * row_bytes;
    device const uchar* w_row1 = has_col1 ? (w_row0 + row_bytes) : w_row0;

    const uint blk_in_step = slid >> 3u;
    const uint lane_in_blk = slid & 7u;
    const uint elem_off = lane_in_blk * 8u;
    const uint qs_off = lane_in_blk * 2u;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = blk_in_step; b < num_blocks; b += 4u) {
        const ulong boff = ulong(b) * GGML_Q2_0_BLOCK_BYTES;
        device const uchar* bp0 = w_row0 + boff;
        const float d0 = ggml_lin_load_f16(bp0);
        const uchar b0a = bp0[2ul + ulong(qs_off)];
        const uchar b0b = bp0[3ul + ulong(qs_off)];
        const float4 w0a = float4(
            float(int((b0a >> 0u) & 3u) - 1),
            float(int((b0a >> 2u) & 3u) - 1),
            float(int((b0a >> 4u) & 3u) - 1),
            float(int((b0a >> 6u) & 3u) - 1)) * d0;
        const float4 w0b = float4(
            float(int((b0b >> 0u) & 3u) - 1),
            float(int((b0b >> 2u) & 3u) - 1),
            float(int((b0b >> 4u) & 3u) - 1),
            float(int((b0b >> 6u) & 3u) - 1)) * d0;

        float4 w1a = float4(0.0f);
        float4 w1b = float4(0.0f);
        if (has_col1) {
            device const uchar* bp1 = w_row1 + boff;
            const float d1 = ggml_lin_load_f16(bp1);
            const uchar b1a = bp1[2ul + ulong(qs_off)];
            const uchar b1b = bp1[3ul + ulong(qs_off)];
            w1a = float4(
                float(int((b1a >> 0u) & 3u) - 1),
                float(int((b1a >> 2u) & 3u) - 1),
                float(int((b1a >> 4u) & 3u) - 1),
                float(int((b1a >> 6u) & 3u) - 1)) * d1;
            w1b = float4(
                float(int((b1b >> 0u) & 3u) - 1),
                float(int((b1b >> 2u) & 3u) - 1),
                float(int((b1b >> 4u) & 3u) - 1),
                float(int((b1b >> 6u) & 3u) - 1)) * d1;
        }

        const ulong x_blk_off = ulong(b) * 64ul + ulong(elem_off);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= rows) {
                break;
            }
            device const float* xp = x + ulong(r) * ulong(k) + x_blk_off;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            acc0[r] += dot(w0a, x0) + dot(w0b, x1);
            if (has_col1) {
                acc1[r] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r >= rows) {
            break;
        }
        const float sum0 = simd_sum(acc0[r]);
        const float sum1 = has_col1 ? simd_sum(acc1[r]) : 0.0f;
        if (slid == 0u) {
            const ulong base_out = ulong(r) * out_stride + ulong(col0);
            out[base_out] = sum0;
            if (has_col1) {
                out[base_out + 1ul] = sum1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5c. Small-Batch Skinny HMMA (`_r8`, `5 <= M <= 8`, `8,960 B` TG SRAM)
// ---------------------------------------------------------------------------

// Format tags for templated `_f16_skinny_r8` and `_f16_matmul_m64` instantiations.
enum GgmlExtFmt : uint {
    GGML_EXT_Q6_K = 0u,
    GGML_EXT_Q4_K = 1u,
    GGML_EXT_IQ4_XS = 2u,
    GGML_EXT_IQ4_NL = 3u,
    GGML_EXT_IQ3_S = 4u,
    GGML_EXT_Q2_0 = 5u,
    GGML_EXT_IQ3_XXS = 6u,
    GGML_EXT_IQ2_S = 7u,
    GGML_EXT_IQ2_XS = 8u,
    GGML_EXT_IQ2_XXS = 9u,
    GGML_EXT_IQ1_M = 10u,
    GGML_EXT_IQ1_S = 11u,
    GGML_EXT_Q2_K = 12u,
    GGML_EXT_Q3_K = 13u,
};

template <uint FMT>
GGML_LIN_INLINE ulong ggml_ext_row_bytes(uint in_features) {
    if constexpr (FMT == GGML_EXT_Q6_K) {
        return ulong(in_features >> 8u) * GGML_Q6_K_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_EXT_Q4_K) {
        return ulong(in_features >> 8u) * GGML_Q4_K_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_EXT_IQ4_XS) {
        return ulong(in_features >> 8u) * GGML_IQ4_XS_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_EXT_IQ4_NL) {
        return ulong(in_features >> 5u) * GGML_IQ4_NL_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_EXT_IQ3_S) {
        return ulong(in_features >> 8u) * GGML_IQ3_S_BLOCK_BYTES;
    } else if constexpr (FMT == GGML_EXT_Q2_0) {
        return ulong(in_features >> 6u) * GGML_Q2_0_BLOCK_BYTES;
    } else {
        constexpr uint new_fmt = FMT - GGML_EXT_IQ3_XXS;
        return ulong(in_features >> 8u) * ggml_sb256_lowbit_block_bytes<new_fmt>();
    }
}

template <uint FMT>
GGML_LIN_INLINE void ggml_ext_stage_sub32(
    device const uchar* w_col_base,
    uint sub32,
    uint wk,
    threadgroup half4* w_dst
) {
    if constexpr (FMT == GGML_EXT_Q6_K) {
        ggml_lin_stage_q6_k_sub32(w_col_base + ulong(sub32 >> 3u) * GGML_Q6_K_BLOCK_BYTES, sub32 & 7u, wk, w_dst);
    } else if constexpr (FMT == GGML_EXT_Q4_K) {
        ggml_lin_stage_q4_k_sub32(w_col_base + ulong(sub32 >> 3u) * GGML_Q4_K_BLOCK_BYTES, sub32 & 7u, wk, w_dst);
    } else if constexpr (FMT == GGML_EXT_IQ4_XS) {
        ggml_lin_stage_iq4_xs_sub32(w_col_base + ulong(sub32 >> 3u) * GGML_IQ4_XS_BLOCK_BYTES, sub32 & 7u, wk, w_dst);
    } else if constexpr (FMT == GGML_EXT_IQ4_NL) {
        ggml_lin_stage_iq4_nl_blk32(w_col_base + ulong(sub32) * GGML_IQ4_NL_BLOCK_BYTES, wk, w_dst);
    } else if constexpr (FMT == GGML_EXT_IQ3_S) {
        ggml_lin_stage_iq3_s_sub32(w_col_base + ulong(sub32 >> 3u) * GGML_IQ3_S_BLOCK_BYTES, sub32 & 7u, wk, w_dst);
    } else if constexpr (FMT == GGML_EXT_Q2_0) {
        ggml_lin_stage_q2_0_sub32(w_col_base + ulong(sub32 >> 1u) * GGML_Q2_0_BLOCK_BYTES, sub32 & 1u, wk, w_dst);
    } else {
        constexpr uint new_fmt = FMT - GGML_EXT_IQ3_XXS;
        device const uchar* blk = w_col_base + ulong(sub32 >> 3u) * ggml_sb256_lowbit_block_bytes<new_fmt>();
        const uint sub16 = (sub32 & 7u) * 2u + (wk >> 4u);
        float4 w4[4];
        ggml_sb256_lowbit_decode_sub16<new_fmt>(blk, sub16, w4);
        w_dst[0] = half4(w4[0]);
        w_dst[1] = half4(w4[1]);
        w_dst[2] = half4(w4[2]);
        w_dst[3] = half4(w4[3]);
    }
}

template <uint FMT>
kernel void ggml_ext_f16_skinny_r8_impl(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint n0 = grid.x * GGML_SKINNY_BN;
    const uint m0 = grid.y * GGML_SKINNY_BM;
    if (n0 >= out_features || m0 >= rows) {
        return;
    }

    alignas(16) threadgroup half x_tiles[GGML_SKINNY_SGS * GGML_SKINNY_BM * GGML_SKINNY_STRIDE];
    alignas(16) threadgroup half w_tiles[GGML_SKINNY_SGS * GGML_SKINNY_BN * GGML_SKINNY_STRIDE];
    alignas(16) threadgroup float part[GGML_SKINNY_SGS * GGML_SKINNY_BM * GGML_SKINNY_BN];

    threadgroup half* x_sg = x_tiles + sgi * (GGML_SKINNY_BM * GGML_SKINNY_STRIDE);
    threadgroup half* w_sg = w_tiles + sgi * (GGML_SKINNY_BN * GGML_SKINNY_STRIDE);

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const uint num_sub32 = in_features >> 5u;
    const ulong row_bytes = ggml_ext_row_bytes<FMT>(in_features);

    const uint wc = slid >> 1u;
    const uint wk = (slid & 1u) * 16u;
    const bool valid_col = (n0 + wc) < out_features;
    const ulong global_col = ulong(params.start_row) + ulong(n0 + wc);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_sg + wc * GGML_SKINNY_STRIDE + wk);

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sub32 = sgi; sub32 < num_sub32; sub32 += GGML_SKINNY_SGS) {
        ggml_skinny_stage_x(x_half, rows, in_features, m0, sub32 * 32u, slid, x_sg);
        if (valid_col) {
            ggml_ext_stage_sub32<FMT>(w_col_base, sub32, wk, w_dst);
        } else {
            w_dst[0] = half4(0.0h);
            w_dst[1] = half4(0.0h);
            w_dst[2] = half4(0.0h);
            w_dst[3] = half4(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        ggml_skinny_fold_k32(x_sg, w_sg, acc0, acc1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;
    ggml_skinny_reduce_store(acc0, acc1, part, out, rows, out_features, out_stride, m0, n0, sgi, tid.x);
}

kernel void ggml_q6_k_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_skinny_sb_run<GGML_SB_Q6_K>(
        x_half, weights, out, params, grid, tid.x, sgi, x_storage, w_storage, nullptr, nullptr
    );
}

kernel void ggml_q4_k_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_skinny_sb_run<GGML_SB_Q4_K>(
        x_half, weights, out, params, grid, tid.x, sgi, x_storage, w_storage, nullptr, nullptr
    );
}

kernel void ggml_iq4_xs_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    threadgroup float s_lut16[16];
    if (tid.x < 16u) {
        s_lut16[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ggml_skinny_sb_run<GGML_SB_IQ4_XS>(
        x_half, weights, out, params, grid, tid.x, sgi, x_storage, w_storage, s_lut16, nullptr
    );
}

template [[host_name("ggml_iq4_nl_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_IQ4_NL>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

kernel void ggml_iq3_s_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    threadgroup ushort s_iq3s_grid[512];
    for (uint i = tid.x; i < 512u; i += 128u) {
        s_iq3s_grid[i] = GGML_LIN_IQ3_S_GRID[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ggml_skinny_sb_run<GGML_SB_IQ3_S>(
        x_half, weights, out, params, grid, tid.x, sgi, x_storage, w_storage, nullptr, s_iq3s_grid
    );
}

template [[host_name("ggml_q2_0_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_Q2_0>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

// ---------------------------------------------------------------------------
// 5d. Direct `64x64x32` HMMA (`_m64`, `9,728 B` TG SRAM)
// ---------------------------------------------------------------------------

template <uint FMT>
kernel void ggml_ext_f16_matmul_m64_impl(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint out_stride = (params.out_stride == 0u) ? out_features : params.out_stride;

    const uint grid_cols = (out_features + GGML_M64_BN - 1u) / GGML_M64_BN;
    const uint grid_rows = (rows + GGML_M64_BM - 1u) / GGML_M64_BM;
    const uint2 swizzled = ggml_m64_swizzle_tile(grid.xy, grid_cols, grid_rows);
    const uint col_base = swizzled.x * GGML_M64_BN;
    const uint row_base = swizzled.y * GGML_M64_BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    const bool full_m = row_base + GGML_M64_BM <= rows;
    const bool full_n = col_base + GGML_M64_BN <= out_features;

    alignas(16) threadgroup half act_tile[GGML_M64_BM * GGML_M64_ACT_STRIDE];
    alignas(16) threadgroup half w_tile[GGML_M64_BN * GGML_M64_W_STRIDE];

    const uint lane = tid.x;
    const uint sg_m = sgi >> 1u;
    const uint sg_n = sgi & 1u;

    const uint ar0 = lane >> 2u;
    const uint ak = (lane & 3u) * 8u;
    threadgroup uint4* act_dst0 = reinterpret_cast<threadgroup uint4*>(act_tile + ar0 * GGML_M64_ACT_STRIDE + ak);
    threadgroup uint4* act_dst1 = reinterpret_cast<threadgroup uint4*>(act_tile + (ar0 + 32u) * GGML_M64_ACT_STRIDE + ak);

    const uint wbi = lane >> 1u;
    const uint wk = (lane & 1u) * 16u;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_tile + wbi * GGML_M64_W_STRIDE + wk);

    const uint num_sub32 = in_features >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ggml_ext_row_bytes<FMT>(in_features);
    const bool valid_col = full_n || ((col_base + wbi) < out_features);
    const ulong global_col = ulong(params.start_row) + ulong(col_base + wbi);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const bool r0_ok = full_m || ((row_base + ar0) < rows);
    const bool r1_ok = full_m || ((row_base + ar0 + 32u) < rows);
    if (!r0_ok) {
        *act_dst0 = uint4(0u);
    }
    if (!r1_ok) {
        *act_dst1 = uint4(0u);
    }
    if (!valid_col) {
        w_dst[0] = half4(0.0h);
        w_dst[1] = half4(0.0h);
        w_dst[2] = half4(0.0h);
        w_dst[3] = half4(0.0h);
    }

    device const half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
    device const half* x_row1 = x_row0 + 32ul * ulong(in_features);

    for (uint sub32 = 0u; sub32 < num_sub32; ++sub32) {
        if (r0_ok) {
            *act_dst0 = *reinterpret_cast<device const uint4*>(x_row0);
        }
        if (r1_ok) {
            *act_dst1 = *reinterpret_cast<device const uint4*>(x_row1);
        }
        if (valid_col) {
            ggml_ext_stage_sub32<FMT>(w_col_base, sub32, wk, w_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ggml_m64_fold_k32(act_tile, w_tile, sg_m, sg_n, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        x_row0 += GGML_M64_BK;
        x_row1 += GGML_M64_BK;
    }

    ggml_m64_store_out(out, rows, out_features, out_stride, row_base, col_base, full_m, full_n, sg_m, sg_n, slid, acc);
}

template [[host_name("ggml_q6_k_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_Q6_K>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_q4_k_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_Q4_K>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq4_xs_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ4_XS>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq4_nl_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ4_NL>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq3_s_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ3_S>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_q2_0_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_Q2_0>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

// ---------------------------------------------------------------------------
// 5e. Embedding Gather (`Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`)
// ---------------------------------------------------------------------------

/// `Q6_K` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(hidden_size / 256, token_count, 1)`, threadgroup: `256` threads.
kernel void ggml_q6_k_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint sb = grid.x;
    const uint elem_in_sb = tid.x;
    const uint elem = sb * GGML_Q6_K_BLOCK_ELEMS + elem_in_sb;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb = ulong(params.hidden_size >> 8u);
    const ulong row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(sb) * GGML_Q6_K_BLOCK_BYTES;

    const uint s = elem_in_sb >> 5u;
    const uint l = elem_in_sb & 31u;
    const uint h = s >> 2u;
    const uint q = s & 3u;
    const bool is_hi = (q >> 1u) != 0u;
    const uint qh_shift = q * 2u;

    const float d = ggml_lin_load_f16(blk_ptr + 208ul);
    const float sc = float(*reinterpret_cast<device const char*>(
        blk_ptr + 192ul + ulong(h * 8u + q * 2u + (l >> 4u))
    ));
    const uchar ql_b = blk_ptr[ulong(h * 64u + (q & 1u) * 32u + l)];
    const uchar qh_b = blk_ptr[128ul + ulong(h * 32u + l)];
    const uint lo4 = is_hi ? uint(ql_b >> 4u) : uint(ql_b & 0x0Fu);
    const uint hi2 = (uint(qh_b) >> qh_shift) & 3u;
    const int q6 = int(lo4 | (hi2 << 4u)) - 32;
    out[out_idx] = d * sc * float(q6);
}

/// `Q4_K` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(hidden_size / 256, token_count, 1)`, threadgroup: `256` threads.
kernel void ggml_q4_k_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint sb = grid.x;
    const uint elem_in_sb = tid.x;
    const uint elem = sb * GGML_Q4_K_BLOCK_ELEMS + elem_in_sb;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb = ulong(params.hidden_size >> 8u);
    const ulong row_bytes = num_sb * GGML_Q4_K_BLOCK_BYTES;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(sb) * GGML_Q4_K_BLOCK_BYTES;

    const uint is = elem_in_sb >> 5u;
    const uint l = elem_in_sb & 31u;
    const uint p = is >> 1u;
    const bool is_hi = (is & 1u) != 0u;

    const float d = ggml_lin_load_f16(blk_ptr);
    const float dmin = ggml_lin_load_f16(blk_ptr + 2ul);
    const uchar2 sc_m = ggml_lin_scale_min_k4(is, blk_ptr + 4ul);
    const float dl = d * float(sc_m.x);
    const float ml = dmin * float(sc_m.y);
    const uchar qs_b = blk_ptr[16ul + ulong(p * 32u + l)];
    const uint q4 = is_hi ? uint(qs_b >> 4u) : uint(qs_b & 0x0Fu);
    out[out_idx] = fma(dl, float(q4), -ml);
}

/// `IQ4_XS` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(hidden_size / 256, token_count, 1)`, threadgroup: `256` threads.
kernel void ggml_iq4_xs_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint sb = grid.x;
    const uint elem_in_sb = tid.x;
    const uint elem = sb * GGML_IQ4_XS_BLOCK_ELEMS + elem_in_sb;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb = ulong(params.hidden_size >> 8u);
    const ulong row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(sb) * GGML_IQ4_XS_BLOCK_BYTES;

    const uint ib = elem_in_sb >> 5u;
    const uint in_sub = elem_in_sb & 31u;
    const uint j = in_sub & 15u;
    const bool is_hi = (in_sub >> 4u) != 0u;

    const float d = ggml_lin_load_f16(blk_ptr);
    const ushort scales_h = *reinterpret_cast<device const ushort*>(blk_ptr + 2ul);
    const uchar sc_l_byte = blk_ptr[4ul + ulong(ib >> 1u)];
    const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu)
        | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
    const float dl = d * float(int(ls) - 32);

    const uchar qs_b = blk_ptr[8ul + ulong(ib * 16u + j)];
    const uint nib = is_hi ? uint(qs_b >> 4u) : uint(qs_b & 0x0Fu);
    out[out_idx] = dl * float(GGML_LIN_KVALUES_IQ4_NL[nib]);
}

/// `IQ4_NL` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(ceil(hidden_size / 128), token_count, 1)`, threadgroup: `128` threads.
kernel void ggml_iq4_nl_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint elem = grid.x * 128u + tid.x;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_blocks = ulong(params.hidden_size >> 5u);
    const ulong row_bytes = num_blocks * GGML_IQ4_NL_BLOCK_BYTES;
    const uint blk = elem >> 5u;
    const uint in_blk = elem & 31u;
    const uint j = in_blk & 15u;
    const bool is_hi = (in_blk >> 4u) != 0u;

    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(blk) * GGML_IQ4_NL_BLOCK_BYTES;
    const float d = ggml_lin_load_f16(blk_ptr);
    const uchar qs_b = blk_ptr[2ul + ulong(j)];
    const uint nib = is_hi ? uint(qs_b >> 4u) : uint(qs_b & 0x0Fu);
    out[out_idx] = d * float(GGML_LIN_KVALUES_IQ4_NL[nib]);
}

/// `IQ3_S` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(hidden_size / 256, token_count, 1)`, threadgroup: `256` threads.
kernel void ggml_iq3_s_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint sb = grid.x;
    const uint elem_in_sb = tid.x;
    const uint elem = sb * GGML_IQ3_S_BLOCK_ELEMS + elem_in_sb;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb = ulong(params.hidden_size >> 8u);
    const ulong row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;

    const uint ib32 = elem_in_sb >> 5u;
    const uint in_sub = elem_in_sb & 31u;
    const uint q = in_sub >> 2u;
    const uint j = in_sub & 3u;

    const float d = ggml_lin_load_f16(blk_ptr);
    const uchar sc_byte = blk_ptr[106ul + ulong(ib32 >> 1u)];
    const uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_byte & 0x0Fu) : uint(sc_byte >> 4u);
    const float db = d * float(1u + 2u * sc4);
    const uchar qh_b = blk_ptr[66ul + ulong(ib32)];
    const uchar qs_b = blk_ptr[2ul + ulong(ib32 * 8u + q)];
    const uint idx = uint(qs_b) | (((uint(qh_b) >> q) & 1u) << 8u);
    const ushort g = GGML_LIN_IQ3_S_GRID[idx];
    const uchar sbyte = blk_ptr[74ul + ulong(ib32 * 4u + (q >> 1u))];
    const uint s_bit = (sbyte >> ((q & 1u) * 4u + j)) & 1u;
    const float val = float((g >> (4u * j)) & 0x0Fu);
    out[out_idx] = db * val * (s_bit != 0u ? -1.0f : 1.0f);
}

/// `Q2_0` embedding gather writing FP32 rows `[token_count, hidden_size]`.
/// Grid: `(ceil(hidden_size / 128), token_count, 1)`, threadgroup: `128` threads.
kernel void ggml_q2_0_embed_gather_f32(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint elem = grid.x * 128u + tid.x;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_blocks = ulong(params.hidden_size >> 6u);
    const ulong row_bytes = num_blocks * GGML_Q2_0_BLOCK_BYTES;
    const uint blk = elem >> 6u;
    const uint in_blk = elem & 63u;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(blk) * GGML_Q2_0_BLOCK_BYTES;

    const float d = ggml_lin_load_f16(blk_ptr);
    const uchar b = blk_ptr[2ul + ulong(in_blk >> 2u)];
    const uint q = (uint(b) >> ((in_blk & 3u) * 2u)) & 3u;
    out[out_idx] = float(int(q) - 1) * d;
}

// ===========================================================================
// 6. Fused Dense `gate + up + SwiGLU` (`M = 1` `_r1` + `2 <= M <= 8` `skinny_r8`)
// ===========================================================================

/// `Q8_0` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_q8_0_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q8_0_BLOCK_BYTES;
    const ulong col_off0 = ulong(col0) * row_bytes;
    device const uchar* g_row0 = gate_weights + gate_off + col_off0;
    device const uchar* u_row0 = up_weights + up_off + col_off0;
    device const uchar* g_row1 = has_col1 ? (g_row0 + row_bytes) : g_row0;
    device const uchar* u_row1 = has_col1 ? (u_row0 + row_bytes) : u_row0;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 2u;
    const uint elem_off = (slid & 3u) * 8u;

    float g_acc0 = 0.0f, u_acc0 = 0.0f;
    float g_acc1 = 0.0f, u_acc1 = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        device const float* xp = x_row + ulong(b) * 32ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const ulong boff = ulong(b) * GGML_Q8_0_BLOCK_BYTES;

        #define Q8_0_DOT_ACC(BP, ACC) \
            { \
                const float d = ggml_lin_load_f16(BP); \
                const packed_char4 q0 = *reinterpret_cast<device const packed_char4*>((BP) + 2ul + ulong(elem_off)); \
                const packed_char4 q1 = *reinterpret_cast<device const packed_char4*>((BP) + 6ul + ulong(elem_off)); \
                float dot = fma(float(q0[0]), x0.x, 0.0f); \
                dot = fma(float(q0[1]), x0.y, dot); \
                dot = fma(float(q0[2]), x0.z, dot); \
                dot = fma(float(q0[3]), x0.w, dot); \
                dot = fma(float(q1[0]), x1.x, dot); \
                dot = fma(float(q1[1]), x1.y, dot); \
                dot = fma(float(q1[2]), x1.z, dot); \
                dot = fma(float(q1[3]), x1.w, dot); \
                (ACC) = fma(d, dot, (ACC)); \
            }
        Q8_0_DOT_ACC(g_row0 + boff, g_acc0)
        Q8_0_DOT_ACC(u_row0 + boff, u_acc0)
        if (has_col1) {
            Q8_0_DOT_ACC(g_row1 + boff, g_acc1)
            Q8_0_DOT_ACC(u_row1 + boff, u_acc1)
        }
        #undef Q8_0_DOT_ACC
    }

    const float g_sum0 = simd_sum(g_acc0);
    const float u_sum0 = simd_sum(u_acc0);
    const float g_sum1 = has_col1 ? simd_sum(g_acc1) : 0.0f;
    const float u_sum1 = has_col1 ? simd_sum(u_acc1) : 0.0f;
    if (slid == 0u) {
        const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
        out[base_out] = ggml_lin_eval_swiglu(g_sum0, u_sum0, params.act_kind, params.swiglu_limit);
        if (has_col1) {
            out[base_out + 1ul] = ggml_lin_eval_swiglu(g_sum1, u_sum1, params.act_kind, params.swiglu_limit);
        }
    }
}

/// `Q5_K` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_q5_k_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q5_K_BLOCK_BYTES;
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid & 3u;
    const uint tid8 = slid >> 2u;
    const uint iq = tid8 >> 2u;
    const uint ir = tid8 & 3u;
    const uint l0 = 8u * ir;
    const uint q_off = 32u * iq + l0;
    const uint y_off = 64u * iq + l0;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    float g_sumf[2] = {0.0f, 0.0f};
    float u_sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 4u) {
        device const float* y1 = x_row + ulong(sb) * 256ul + ulong(y_off);
        device const float* y2 = y1 + 128ul;

        const float4 yl0_a = *reinterpret_cast<device const float4*>(y1 + 0u);
        const float4 yl0_b = *reinterpret_cast<device const float4*>(y1 + 4u);
        const float4 yl1_a = *reinterpret_cast<device const float4*>(y1 + 32u);
        const float4 yl1_b = *reinterpret_cast<device const float4*>(y1 + 36u);
        const float4 yh0_a = *reinterpret_cast<device const float4*>(y2 + 0u);
        const float4 yh0_b = *reinterpret_cast<device const float4*>(y2 + 4u);
        const float4 yh1_a = *reinterpret_cast<device const float4*>(y2 + 32u);
        const float4 yh1_b = *reinterpret_cast<device const float4*>(y2 + 36u);

        const float4 s0 = yl0_a + yl0_b;
        const float4 s1 = yl1_a + yl1_b;
        const float4 s2 = yh0_a + yh0_b;
        const float4 s3 = yh1_a + yh1_b;
        const float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        const float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        const float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        const float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        const ulong sb_off = ulong(sb) * GGML_Q5_K_BLOCK_BYTES;

        #define Q5K_FUSED_DOT(BLK, ACC) \
            { \
                device const uchar* blk = (BLK); \
                const float d = ggml_lin_load_f16(blk); \
                const float dmin = ggml_lin_load_f16(blk + 2ul); \
                device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4ul) + iq; \
                const ushort sc0 = a[0] & 0x3f3fu; \
                const ushort sc1 = a[2] & 0x3f3fu; \
                const ushort sc2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u); \
                const ushort sc3 = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u); \
                const float s_l0 = float(sc0 & 0xffu); \
                const float s_l1 = float(sc0 >> 8u); \
                const float m_l0 = float(sc1 & 0xffu); \
                const float m_l1 = float(sc1 >> 8u); \
                const float s_h0 = float(sc2 & 0xffu); \
                const float s_h1 = float(sc2 >> 8u); \
                const float m_h0 = float(sc3 & 0xffu); \
                const float m_h1 = float(sc3 >> 8u); \
                device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(l0)); \
                device const packed_uchar4* q1_4 = reinterpret_cast<device const packed_uchar4*>(blk + 48ul + ulong(q_off)); \
                device const packed_uchar4* q2_4 = reinterpret_cast<device const packed_uchar4*>(blk + 112ul + ulong(q_off)); \
                const packed_uchar4 ha = qh4[0]; \
                const packed_uchar4 hb = qh4[1]; \
                const packed_uchar4 v1a = q1_4[0]; \
                const packed_uchar4 v1b = q1_4[1]; \
                const packed_uchar4 v2a = q2_4[0]; \
                const packed_uchar4 v2b = q2_4[1]; \
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f; \
                Q5K_FSTEP(ha[0], v1a[0], v2a[0], yl0_a.x, yl1_a.x, yh0_a.x, yh1_a.x) \
                Q5K_FSTEP(ha[1], v1a[1], v2a[1], yl0_a.y, yl1_a.y, yh0_a.y, yh1_a.y) \
                Q5K_FSTEP(ha[2], v1a[2], v2a[2], yl0_a.z, yl1_a.z, yh0_a.z, yh1_a.z) \
                Q5K_FSTEP(ha[3], v1a[3], v2a[3], yl0_a.w, yl1_a.w, yh0_a.w, yh1_a.w) \
                Q5K_FSTEP(hb[0], v1b[0], v2b[0], yl0_b.x, yl1_b.x, yh0_b.x, yh1_b.x) \
                Q5K_FSTEP(hb[1], v1b[1], v2b[1], yl0_b.y, yl1_b.y, yh0_b.y, yh1_b.y) \
                Q5K_FSTEP(hb[2], v1b[2], v2b[2], yl0_b.z, yl1_b.z, yh0_b.z, yh1_b.z) \
                Q5K_FSTEP(hb[3], v1b[3], v2b[3], yl0_b.w, yl1_b.w, yh0_b.w, yh1_b.w) \
                const float pos = s_l0 * fma(16.0f, b0, a0) \
                                + s_l1 * fma(16.0f, b1, a1 * 0.0625f) \
                                + s_h0 * fma(16.0f, b2, a2) \
                                + s_h1 * fma(16.0f, b3, a3 * 0.0625f); \
                const float neg = sumy0 * m_l0 + sumy1 * m_l1 + sumy2 * m_h0 + sumy3 * m_h1; \
                (ACC) = fma(d, pos, fma(-dmin, neg, (ACC))); \
            }
        #define Q5K_FSTEP(H, V1, V2, YL0, YL1, YH0, YH1) \
            { \
                a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                a3 = fma(YH1, float((V2) & 0xF0u), a3); \
                b0 += (((H) & hm1) != 0u) ? YL0 : 0.0f; \
                b1 += (((H) & hm2) != 0u) ? YL1 : 0.0f; \
                b2 += (((H) & hm3) != 0u) ? YH0 : 0.0f; \
                b3 += (((H) & hm4) != 0u) ? YH1 : 0.0f; \
            }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            Q5K_FUSED_DOT(g_base + ulong(r) * row_bytes + sb_off, g_sumf[r])
            Q5K_FUSED_DOT(u_base + ulong(r) * row_bytes + sb_off, u_sumf[r])
        }
        #undef Q5K_FSTEP
        #undef Q5K_FUSED_DOT
    }

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float gt = simd_sum(g_sumf[r]);
            const float ut = simd_sum(u_sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = ggml_lin_eval_swiglu(gt, ut, params.act_kind, params.swiglu_limit);
            }
        }
    }
}

/// `Q6_K` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_q6_k_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q6_K_BLOCK_BYTES;
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint tid = slid & 15u;
    const uint ip = tid >> 3u;
    const uint il = tid & 7u;
    const uint l0 = 4u * il;
    const uint is = 8u * ip + (il >> 2u);
    const uint y_off = 128u * ip + l0;
    const ulong ql_off = 64ul * ulong(ip) + ulong(l0);
    const ulong qh_off = 128ul + 32ul * ulong(ip) + ulong(l0);
    const ulong sc_off = 192ul + ulong(is);

    float g_sumf[2] = {0.0f, 0.0f};
    float u_sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(y_off);
        const float4 y0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 y1 = *reinterpret_cast<device const float4*>(xp + 32u);
        const float4 y2 = *reinterpret_cast<device const float4*>(xp + 64u);
        const float4 y3 = *reinterpret_cast<device const float4*>(xp + 96u);
        const ulong sb_off = ulong(sb) * GGML_Q6_K_BLOCK_BYTES;

        #define Q6K_FUSED_DOT(BLK, ACC) \
            { \
                device const uchar* blk = (BLK); \
                const float d = ggml_lin_load_f16(blk + 208ul); \
                const float sc0 = float(*reinterpret_cast<device const char*>(blk + sc_off)); \
                const float sc2 = float(*reinterpret_cast<device const char*>(blk + sc_off + 2ul)); \
                const float sc4 = float(*reinterpret_cast<device const char*>(blk + sc_off + 4ul)); \
                const float sc6 = float(*reinterpret_cast<device const char*>(blk + sc_off + 6ul)); \
                const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(blk + ql_off); \
                const packed_uchar4 q2 = *reinterpret_cast<device const packed_uchar4*>(blk + ql_off + 32ul); \
                const packed_uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qh_off); \
                const float4 w0 = float4( \
                    float(int((uint(q1[0]) & 0x0Fu) | ((uint(qh[0]) & 0x03u) << 4u)) - 32), \
                    float(int((uint(q1[1]) & 0x0Fu) | ((uint(qh[1]) & 0x03u) << 4u)) - 32), \
                    float(int((uint(q1[2]) & 0x0Fu) | ((uint(qh[2]) & 0x03u) << 4u)) - 32), \
                    float(int((uint(q1[3]) & 0x0Fu) | ((uint(qh[3]) & 0x03u) << 4u)) - 32)); \
                const float4 w1 = float4( \
                    float(int((uint(q2[0]) & 0x0Fu) | ((uint(qh[0]) & 0x0Cu) << 2u)) - 32), \
                    float(int((uint(q2[1]) & 0x0Fu) | ((uint(qh[1]) & 0x0Cu) << 2u)) - 32), \
                    float(int((uint(q2[2]) & 0x0Fu) | ((uint(qh[2]) & 0x0Cu) << 2u)) - 32), \
                    float(int((uint(q2[3]) & 0x0Fu) | ((uint(qh[3]) & 0x0Cu) << 2u)) - 32)); \
                const float4 w2 = float4( \
                    float(int((uint(q1[0]) >> 4u) | (uint(qh[0]) & 0x30u)) - 32), \
                    float(int((uint(q1[1]) >> 4u) | (uint(qh[1]) & 0x30u)) - 32), \
                    float(int((uint(q1[2]) >> 4u) | (uint(qh[2]) & 0x30u)) - 32), \
                    float(int((uint(q1[3]) >> 4u) | (uint(qh[3]) & 0x30u)) - 32)); \
                const float4 w3 = float4( \
                    float(int((uint(q2[0]) >> 4u) | ((uint(qh[0]) & 0xC0u) >> 2u)) - 32), \
                    float(int((uint(q2[1]) >> 4u) | ((uint(qh[1]) & 0xC0u) >> 2u)) - 32), \
                    float(int((uint(q2[2]) >> 4u) | ((uint(qh[2]) & 0xC0u) >> 2u)) - 32), \
                    float(int((uint(q2[3]) >> 4u) | ((uint(qh[3]) & 0xC0u) >> 2u)) - 32)); \
                (ACC) = fma( \
                    d, \
                    fma(dot(w0, y0), sc0, fma(dot(w1, y1), sc2, fma(dot(w2, y2), sc4, dot(w3, y3) * sc6))), \
                    (ACC) \
                ); \
            }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            Q6K_FUSED_DOT(g_base + ulong(r) * row_bytes + sb_off, g_sumf[r])
            Q6K_FUSED_DOT(u_base + ulong(r) * row_bytes + sb_off, u_sumf[r])
        }
        #undef Q6K_FUSED_DOT
    }

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float gt = simd_sum(g_sumf[r]);
            const float ut = simd_sum(u_sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = ggml_lin_eval_swiglu(gt, ut, params.act_kind, params.swiglu_limit);
            }
        }
    }
}

/// `Q4_K` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_q4_k_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q4_K_BLOCK_BYTES;
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint tid16 = slid & 15u;
    const uint iq = tid16 >> 3u;
    const uint ir = tid16 & 7u;
    const uint l0 = 4u * ir;
    const uint q_off = 32u * iq + l0;
    const uint y_off = 64u * iq + l0;

    float g_sumf[2] = {0.0f, 0.0f};
    float u_sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* y1 = x_row + ulong(sb) * 256ul + ulong(y_off);
        device const float* y2 = y1 + 128ul;

        const float4 yl0 = *reinterpret_cast<device const float4*>(y1 + 0u);
        const float4 yl1 = *reinterpret_cast<device const float4*>(y1 + 32u);
        const float4 yh0 = *reinterpret_cast<device const float4*>(y2 + 0u);
        const float4 yh1 = *reinterpret_cast<device const float4*>(y2 + 32u);

        const float sumy0 = (yl0.x + yl0.y) + (yl0.z + yl0.w);
        const float sumy1 = (yl1.x + yl1.y) + (yl1.z + yl1.w);
        const float sumy2 = (yh0.x + yh0.y) + (yh0.z + yh0.w);
        const float sumy3 = (yh1.x + yh1.y) + (yh1.z + yh1.w);

        const ulong sb_off = ulong(sb) * GGML_Q4_K_BLOCK_BYTES;

        #define Q4K_FUSED_DOT(BLK, ACC) \
            { \
                device const uchar* blk = (BLK); \
                const float d = ggml_lin_load_f16(blk); \
                const float dmin = ggml_lin_load_f16(blk + 2ul); \
                device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4ul) + iq; \
                const ushort sc0 = a[0] & 0x3f3fu; \
                const ushort sc1 = a[2] & 0x3f3fu; \
                const ushort sc2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u); \
                const ushort sc3 = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u); \
                const float s_l0 = float(sc0 & 0xffu); \
                const float s_l1 = float(sc0 >> 8u); \
                const float m_l0 = float(sc1 & 0xffu); \
                const float m_l1 = float(sc1 >> 8u); \
                const float s_h0 = float(sc2 & 0xffu); \
                const float s_h1 = float(sc2 >> 8u); \
                const float m_h0 = float(sc3 & 0xffu); \
                const float m_h1 = float(sc3 >> 8u); \
                const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(q_off)); \
                const packed_uchar4 v2 = *reinterpret_cast<device const packed_uchar4*>(blk + 80ul + ulong(q_off)); \
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
                Q4K_FSTEP(v1[0], v2[0], yl0.x, yl1.x, yh0.x, yh1.x) \
                Q4K_FSTEP(v1[1], v2[1], yl0.y, yl1.y, yh0.y, yh1.y) \
                Q4K_FSTEP(v1[2], v2[2], yl0.z, yl1.z, yh0.z, yh1.z) \
                Q4K_FSTEP(v1[3], v2[3], yl0.w, yl1.w, yh0.w, yh1.w) \
                const float pos = s_l0 * a0 + s_l1 * (a1 * 0.0625f) + s_h0 * a2 + s_h1 * (a3 * 0.0625f); \
                const float neg = sumy0 * m_l0 + sumy1 * m_l1 + sumy2 * m_h0 + sumy3 * m_h1; \
                (ACC) = fma(d, pos, fma(-dmin, neg, (ACC))); \
            }
        #define Q4K_FSTEP(V1, V2, YL0, YL1, YH0, YH1) \
            { \
                a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                a3 = fma(YH1, float((V2) & 0xF0u), a3); \
            }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            Q4K_FUSED_DOT(g_base + ulong(r) * row_bytes + sb_off, g_sumf[r])
            Q4K_FUSED_DOT(u_base + ulong(r) * row_bytes + sb_off, u_sumf[r])
        }
        #undef Q4K_FSTEP
        #undef Q4K_FUSED_DOT
    }

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float gt = simd_sum(g_sumf[r]);
            const float ut = simd_sum(u_sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = ggml_lin_eval_swiglu(gt, ut, params.act_kind, params.swiglu_limit);
            }
        }
    }
}

/// `IQ4_XS` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_iq4_xs_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid.x < 16u) {
        lut[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_IQ4_XS_BLOCK_BYTES;
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint it = slid & 15u;
    const uint ib = it >> 1u;
    const uint il = it & 1u;
    const ulong qs_off = 8ul + ulong(ib) * 16ul + ulong(il) * 8ul;

    float g_sumf[2] = {0.0f, 0.0f};
    float u_sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(ib * 32u + il * 8u);
        const float4 xl0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 xl1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 xh0 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 xh1 = *reinterpret_cast<device const float4*>(xp + 20u);
        const ulong sb_off = ulong(sb) * GGML_IQ4_XS_BLOCK_BYTES;

        #define IQ4XS_FUSED_DOT(BLK, ACC) \
            { \
                device const uchar* blk = (BLK); \
                const float d = ggml_lin_load_f16(blk); \
                const ushort scales_h = *reinterpret_cast<device const ushort*>(blk + 2ul); \
                const uchar sc_l_byte = blk[4ul + ulong(ib >> 1u)]; \
                const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu) \
                    | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u); \
                const float dl = d * float(int(ls) - 32); \
                const packed_uchar4 v0 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off); \
                const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off + 4ul); \
                const float4 wl0 = float4(lut[v0[0] & 0x0Fu], lut[v0[1] & 0x0Fu], lut[v0[2] & 0x0Fu], lut[v0[3] & 0x0Fu]); \
                const float4 wh0 = float4(lut[v0[0] >> 4u], lut[v0[1] >> 4u], lut[v0[2] >> 4u], lut[v0[3] >> 4u]); \
                const float4 wl1 = float4(lut[v1[0] & 0x0Fu], lut[v1[1] & 0x0Fu], lut[v1[2] & 0x0Fu], lut[v1[3] & 0x0Fu]); \
                const float4 wh1 = float4(lut[v1[0] >> 4u], lut[v1[1] >> 4u], lut[v1[2] >> 4u], lut[v1[3] >> 4u]); \
                const float dot_acc = (dot(wl0, xl0) + dot(wh0, xh0)) + (dot(wl1, xl1) + dot(wh1, xh1)); \
                (ACC) = fma(dl, dot_acc, (ACC)); \
            }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            IQ4XS_FUSED_DOT(g_base + ulong(r) * row_bytes + sb_off, g_sumf[r])
            IQ4XS_FUSED_DOT(u_base + ulong(r) * row_bytes + sb_off, u_sumf[r])
        }
        #undef IQ4XS_FUSED_DOT
    }

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float gt = simd_sum(g_sumf[r]);
            const float ut = simd_sum(u_sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = ggml_lin_eval_swiglu(gt, ut, params.act_kind, params.swiglu_limit);
            }
        }
    }
}

/// `IQ4_NL` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_iq4_nl_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid.x < 16u) {
        lut[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_IQ4_NL_BLOCK_BYTES;
    device const uchar* g_row0 = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_row0 = up_weights + up_off + ulong(col0) * row_bytes;
    device const uchar* g_row1 = has_col1 ? (g_row0 + row_bytes) : g_row0;
    device const uchar* u_row1 = has_col1 ? (u_row0 + row_bytes) : u_row0;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 2u;
    const uint lane_in_blk = slid & 3u;
    const bool is_hi = (lane_in_blk >> 1u) != 0u;
    const uint qs_off = (lane_in_blk & 1u) * 8u;
    const uint elem_off = lane_in_blk * 8u;

    float g_acc0 = 0.0f, u_acc0 = 0.0f;
    float g_acc1 = 0.0f, u_acc1 = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        device const float* xp = x_row + ulong(b) * 32ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const ulong boff = ulong(b) * GGML_IQ4_NL_BLOCK_BYTES;

        #define IQ4NL_FUSED_DOT(BP, ACC) \
            { \
                device const uchar* bp = (BP); \
                const float d = ggml_lin_load_f16(bp); \
                const packed_uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(bp + 2ul + ulong(qs_off)); \
                const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(bp + 6ul + ulong(qs_off)); \
                const float4 w0 = is_hi \
                    ? float4(lut[q0[0] >> 4u], lut[q0[1] >> 4u], lut[q0[2] >> 4u], lut[q0[3] >> 4u]) \
                    : float4(lut[q0[0] & 0x0Fu], lut[q0[1] & 0x0Fu], lut[q0[2] & 0x0Fu], lut[q0[3] & 0x0Fu]); \
                const float4 w1 = is_hi \
                    ? float4(lut[q1[0] >> 4u], lut[q1[1] >> 4u], lut[q1[2] >> 4u], lut[q1[3] >> 4u]) \
                    : float4(lut[q1[0] & 0x0Fu], lut[q1[1] & 0x0Fu], lut[q1[2] & 0x0Fu], lut[q1[3] & 0x0Fu]); \
                (ACC) = fma(d, dot(w0, x0) + dot(w1, x1), (ACC)); \
            }
        IQ4NL_FUSED_DOT(g_row0 + boff, g_acc0)
        IQ4NL_FUSED_DOT(u_row0 + boff, u_acc0)
        if (has_col1) {
            IQ4NL_FUSED_DOT(g_row1 + boff, g_acc1)
            IQ4NL_FUSED_DOT(u_row1 + boff, u_acc1)
        }
        #undef IQ4NL_FUSED_DOT
    }

    const float g_sum0 = simd_sum(g_acc0);
    const float u_sum0 = simd_sum(u_acc0);
    const float g_sum1 = has_col1 ? simd_sum(g_acc1) : 0.0f;
    const float u_sum1 = has_col1 ? simd_sum(u_acc1) : 0.0f;
    if (slid == 0u) {
        const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
        out[base_out] = ggml_lin_eval_swiglu(g_sum0, u_sum0, params.act_kind, params.swiglu_limit);
        if (has_col1) {
            out[base_out + 1ul] = ggml_lin_eval_swiglu(g_sum1, u_sum1, params.act_kind, params.swiglu_limit);
        }
    }
}

/// `IQ3_S` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_iq3_s_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup ushort s_grid[512];
    for (uint i = tid.x; i < 512u; i += 128u) {
        s_grid[i] = GGML_LIN_IQ3_S_GRID[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_IQ3_S_BLOCK_BYTES;
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint tid16 = slid & 15u;
    const uint ib32 = tid16 >> 1u;
    const uint half_sub = tid16 & 1u;
    const ulong qs_off = 2ul + ulong(ib32) * 8ul + ulong(half_sub) * 4ul;
    const ulong qh_off = 66ul + ulong(ib32);
    const ulong signs_off = 74ul + ulong(ib32) * 4ul + ulong(half_sub) * 2ul;
    const ulong sc_off = 106ul + ulong(ib32 >> 1u);
    const bool sc_hi = (ib32 & 1u) != 0u;
    const uint qh_shift_base = half_sub * 4u;

    float g_sumf[2] = {0.0f, 0.0f};
    float u_sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(ib32 * 32u + half_sub * 16u);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
        const ulong sb_off = ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;

        #define IQ3S_FQUAD(QIDX, QB, S16, SSHIFT, XV) \
            { \
                const uint idx = uint(QB) | (((uint(qh_b) >> (QIDX)) & 1u) << 8u); \
                const ushort g = s_grid[idx]; \
                const float4 wv = float4( \
                    float((g >> 0u) & 0x0Fu) * ((((S16) >> ((SSHIFT) + 0u)) & 1u) != 0u ? -1.0f : 1.0f), \
                    float((g >> 4u) & 0x0Fu) * ((((S16) >> ((SSHIFT) + 1u)) & 1u) != 0u ? -1.0f : 1.0f), \
                    float((g >> 8u) & 0x0Fu) * ((((S16) >> ((SSHIFT) + 2u)) & 1u) != 0u ? -1.0f : 1.0f), \
                    float((g >> 12u) & 0x0Fu) * ((((S16) >> ((SSHIFT) + 3u)) & 1u) != 0u ? -1.0f : 1.0f)); \
                dot_acc += dot(wv, (XV)); \
            }
        #define IQ3S_FUSED_DOT(BLK, ACC) \
            { \
                device const uchar* blk = (BLK); \
                const float d = ggml_lin_load_f16(blk); \
                const uchar sc_byte = blk[sc_off]; \
                const uint sc4 = sc_hi ? uint(sc_byte >> 4u) : uint(sc_byte & 0x0Fu); \
                const float db = d * float(1u + 2u * sc4); \
                const uchar qh_b = blk[qh_off]; \
                const packed_uchar4 qa = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off); \
                const uint s16 = uint(*reinterpret_cast<device const ushort*>(blk + signs_off)); \
                float dot_acc = 0.0f; \
                IQ3S_FQUAD(qh_shift_base + 0u, qa[0], s16, 0u, x0) \
                IQ3S_FQUAD(qh_shift_base + 1u, qa[1], s16, 4u, x1) \
                IQ3S_FQUAD(qh_shift_base + 2u, qa[2], s16, 8u, x2) \
                IQ3S_FQUAD(qh_shift_base + 3u, qa[3], s16, 12u, x3) \
                (ACC) = fma(db, dot_acc, (ACC)); \
            }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            IQ3S_FUSED_DOT(g_base + ulong(r) * row_bytes + sb_off, g_sumf[r])
            IQ3S_FUSED_DOT(u_base + ulong(r) * row_bytes + sb_off, u_sumf[r])
        }
        #undef IQ3S_FUSED_DOT
        #undef IQ3S_FQUAD
    }

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float gt = simd_sum(g_sumf[r]);
            const float ut = simd_sum(u_sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = ggml_lin_eval_swiglu(gt, ut, params.act_kind, params.swiglu_limit);
            }
        }
    }
}

/// `Q2_0` fused `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_gate_up_swiglu_q2_0_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < params.out_features;

    const uint k = params.in_features;
    const uint num_blocks = k >> 6u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q2_0_BLOCK_BYTES;
    device const uchar* g_row0 = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_row0 = up_weights + up_off + ulong(col0) * row_bytes;
    device const uchar* g_row1 = has_col1 ? (g_row0 + row_bytes) : g_row0;
    device const uchar* u_row1 = has_col1 ? (u_row0 + row_bytes) : u_row0;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 3u;
    const uint lane_in_blk = slid & 7u;
    const uint elem_off = lane_in_blk * 8u;
    const uint qs_off = lane_in_blk * 2u;

    float g_acc0 = 0.0f, u_acc0 = 0.0f;
    float g_acc1 = 0.0f, u_acc1 = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 4u) {
        device const float* xp = x_row + ulong(b) * 64ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const ulong boff = ulong(b) * GGML_Q2_0_BLOCK_BYTES;

        #define Q2_0_FUSED_DOT(BP, ACC) \
            { \
                device const uchar* bp = (BP); \
                const float d = ggml_lin_load_f16(bp); \
                const uchar b0 = bp[2ul + ulong(qs_off)]; \
                const uchar b1 = bp[3ul + ulong(qs_off)]; \
                const float4 w0 = float4( \
                    float(int((b0 >> 0u) & 3u) - 1), float(int((b0 >> 2u) & 3u) - 1), \
                    float(int((b0 >> 4u) & 3u) - 1), float(int((b0 >> 6u) & 3u) - 1)); \
                const float4 w1 = float4( \
                    float(int((b1 >> 0u) & 3u) - 1), float(int((b1 >> 2u) & 3u) - 1), \
                    float(int((b1 >> 4u) & 3u) - 1), float(int((b1 >> 6u) & 3u) - 1)); \
                (ACC) = fma(d, dot(w0, x0) + dot(w1, x1), (ACC)); \
            }
        Q2_0_FUSED_DOT(g_row0 + boff, g_acc0)
        Q2_0_FUSED_DOT(u_row0 + boff, u_acc0)
        if (has_col1) {
            Q2_0_FUSED_DOT(g_row1 + boff, g_acc1)
            Q2_0_FUSED_DOT(u_row1 + boff, u_acc1)
        }
        #undef Q2_0_FUSED_DOT
    }

    const float g_sum0 = simd_sum(g_acc0);
    const float u_sum0 = simd_sum(u_acc0);
    const float g_sum1 = has_col1 ? simd_sum(g_acc1) : 0.0f;
    const float u_sum1 = has_col1 ? simd_sum(u_acc1) : 0.0f;
    if (slid == 0u) {
        const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
        out[base_out] = ggml_lin_eval_swiglu(g_sum0, u_sum0, params.act_kind, params.swiglu_limit);
        if (has_col1) {
            out[base_out + 1ul] = ggml_lin_eval_swiglu(g_sum1, u_sum1, params.act_kind, params.swiglu_limit);
        }
    }
}

template <uint FMT>
GGML_LIN_INLINE void ggml_gate_up_swiglu_skinny_sb_run(
    device const half* x_half,
    device const uchar* gate_weights,
    device const uchar* up_weights,
    device float* out,
    constant GgmlGateUpSwigluParams& params,
    uint3 grid,
    uint lane,
    uint sgi,
    threadgroup uint4* x_storage,
    threadgroup uint4* w_storage,
    threadgroup const float* s_lut16,
    threadgroup const ushort* s_iq3s_grid
) {
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint n0 = grid.x * GGML_SKINNY_SB_BN;
    const uint m0 = grid.y * GGML_SKINNY_SB_BM;
    const uint num_sb = in_features >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * ggml_sb_block_bytes<FMT>();

    threadgroup half* x_tile = reinterpret_cast<threadgroup half*>(x_storage);
    threadgroup half* w_tile = reinterpret_cast<threadgroup half*>(w_storage);

    simdgroup_matrix<float, 8, 8> acc_gate = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_up = simdgroup_matrix<float, 8, 8>(0.0f);
    const uint k_sg = sgi * 64u;

    for (uint sb = 0u; sb < num_sb; ++sb) {
        ggml_skinny_sb_stage_x(x_half, rows, in_features, m0, sb, lane, x_tile);
        ggml_skinny_sb_stage_w<FMT>(
            gate_weights, gate_off, row_bytes, out_features, 0u, n0, sb, lane,
            w_tile, s_lut16, s_iq3s_grid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_gate, a_frag, b_frag, acc_gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ggml_skinny_sb_stage_w<FMT>(
            up_weights, up_off, row_bytes, out_features, 0u, n0, sb, lane,
            w_tile, s_lut16, s_iq3s_grid
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_up, a_frag, b_frag, acc_up);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* part = reinterpret_cast<threadgroup float*>(w_storage);
    simdgroup_store(acc_gate, part + sgi * 64u, 8u);
    simdgroup_store(acc_up, part + 256u + sgi * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 64u) {
        const uint r_loc = lane >> 3u;
        const uint c_loc = lane & 7u;
        if (m0 + r_loc < rows && n0 + c_loc < out_features) {
            const float g = (part[lane] + part[64u + lane])
                + (part[128u + lane] + part[192u + lane]);
            const float u = (part[256u + lane] + part[320u + lane])
                + (part[384u + lane] + part[448u + lane]);
            out[ulong(m0 + r_loc) * ulong(out_features) + ulong(n0 + c_loc)] =
                ggml_lin_eval_swiglu(g, u, params.act_kind, params.swiglu_limit);
        }
    }
}

kernel void ggml_gate_up_swiglu_q5_k_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_gate_up_swiglu_skinny_sb_run<GGML_SB_Q5_K>(
        x_half, gate_weights, up_weights, out, params, grid, tid.x, sgi,
        x_storage, w_storage, nullptr, nullptr
    );
}

kernel void ggml_gate_up_swiglu_q6_k_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_gate_up_swiglu_skinny_sb_run<GGML_SB_Q6_K>(
        x_half, gate_weights, up_weights, out, params, grid, tid.x, sgi,
        x_storage, w_storage, nullptr, nullptr
    );
}

kernel void ggml_gate_up_swiglu_q4_k_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_gate_up_swiglu_skinny_sb_run<GGML_SB_Q4_K>(
        x_half, gate_weights, up_weights, out, params, grid, tid.x, sgi,
        x_storage, w_storage, nullptr, nullptr
    );
}

kernel void ggml_gate_up_swiglu_iq4_xs_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    threadgroup float s_lut16[16];
    if (tid.x < 16u) {
        s_lut16[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ggml_gate_up_swiglu_skinny_sb_run<GGML_SB_IQ4_XS>(
        x_half, gate_weights, up_weights, out, params, grid, tid.x, sgi,
        x_storage, w_storage, s_lut16, nullptr
    );
}

kernel void ggml_gate_up_swiglu_iq3_s_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    threadgroup ushort s_iq3s_grid[512];
    for (uint i = tid.x; i < 512u; i += 128u) {
        s_iq3s_grid[i] = GGML_LIN_IQ3_S_GRID[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ggml_gate_up_swiglu_skinny_sb_run<GGML_SB_IQ3_S>(
        x_half, gate_weights, up_weights, out, params, grid, tid.x, sgi,
        x_storage, w_storage, nullptr, s_iq3s_grid
    );
}

GGML_LIN_INLINE ulong ggml_sb_block_bytes_mixed4(uint fmt) {
    switch (fmt) {
        case GGML_SB_Q5_K:
            return GGML_Q5_K_BLOCK_BYTES;
        case GGML_SB_Q6_K:
            return GGML_Q6_K_BLOCK_BYTES;
        case GGML_SB_Q4_K:
            return GGML_Q4_K_BLOCK_BYTES;
        default:
            return GGML_IQ4_XS_BLOCK_BYTES;
    }
}

GGML_LIN_INLINE void ggml_sb256_mixed_gemv_proj(
    uint fmt,
    device const float* x_row,
    device const uchar* w_base,
    ulong row_bytes,
    uint num_sb,
    uint valid_cols,
    uint ix,
    uint tid16,
    threadgroup const float* lut,
    thread float& out0,
    thread float& out1
) {
    float sumf[2] = {0.0f, 0.0f};
    switch (fmt) {
        case GGML_SB_Q5_K: {
            const uint pair = tid16 >> 2u;
            const uint off = (tid16 & 3u) * 8u;
            const uchar hm_lo = uchar(1u << (2u * pair));
            const uchar hm_hi = uchar(hm_lo << 1u);
            const uint x_off = 64u * pair + off;
            const ulong qs_off = 48ul + ulong(32u * pair + off);
            const ulong qh_off = 16ul + ulong(off);

            for (uint sb = ix; sb < num_sb; sb += 2u) {
                device const float* xp = x_row + ulong(sb) * 256ul + ulong(x_off);
                const float4 yl0 = *reinterpret_cast<device const float4*>(xp + 0u);
                const float4 yl1 = *reinterpret_cast<device const float4*>(xp + 4u);
                const float4 yh0 = *reinterpret_cast<device const float4*>(xp + 32u);
                const float4 yh1 = *reinterpret_cast<device const float4*>(xp + 36u);
                const float4 sl = yl0 + yl1;
                const float4 sh = yh0 + yh1;
                const float sum_yl = (sl.x + sl.y) + (sl.z + sl.w);
                const float sum_yh = (sh.x + sh.y) + (sh.z + sh.w);
                const ulong sb_off = ulong(sb) * GGML_Q5_K_BLOCK_BYTES;

                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    if (r >= valid_cols) {
                        break;
                    }
                    device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
                    const float d = ggml_lin_load_f16(blk);
                    const float dmin = ggml_lin_load_f16(blk + 2ul);
                    const uchar2 sc_lo = ggml_lin_scale_min_k4(2u * pair, blk + 4ul);
                    const uchar2 sc_hi = ggml_lin_scale_min_k4(2u * pair + 1u, blk + 4ul);
                    const float s_lo = float(sc_lo.x);
                    const float m_lo = float(sc_lo.y);
                    const float s_hi = float(sc_hi.x);
                    const float m_hi = float(sc_hi.y);
                    const packed_uchar4 h0 = *reinterpret_cast<device const packed_uchar4*>(blk + qh_off);
                    const packed_uchar4 h1 = *reinterpret_cast<device const packed_uchar4*>(blk + qh_off + 4ul);
                    const packed_uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off);
                    const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off + 4ul);
                    float a_lo = 0.0f, a_hi = 0.0f, b_lo = 0.0f, b_hi = 0.0f;
                    #define MIXED_Q5K_STEP(H, Q, YL, YH) \
                        { \
                            a_lo = fma(YL, float((Q) & 0x0Fu), a_lo); \
                            a_hi = fma(YH, float((Q) >> 4u), a_hi); \
                            b_lo += (((H) & hm_lo) != 0u) ? (YL) : 0.0f; \
                            b_hi += (((H) & hm_hi) != 0u) ? (YH) : 0.0f; \
                        }
                    MIXED_Q5K_STEP(h0[0], q0[0], yl0.x, yh0.x)
                    MIXED_Q5K_STEP(h0[1], q0[1], yl0.y, yh0.y)
                    MIXED_Q5K_STEP(h0[2], q0[2], yl0.z, yh0.z)
                    MIXED_Q5K_STEP(h0[3], q0[3], yl0.w, yh0.w)
                    MIXED_Q5K_STEP(h1[0], q1[0], yl1.x, yh1.x)
                    MIXED_Q5K_STEP(h1[1], q1[1], yl1.y, yh1.y)
                    MIXED_Q5K_STEP(h1[2], q1[2], yl1.z, yh1.z)
                    MIXED_Q5K_STEP(h1[3], q1[3], yl1.w, yh1.w)
                    #undef MIXED_Q5K_STEP
                    const float pos = s_lo * fma(16.0f, b_lo, a_lo) + s_hi * fma(16.0f, b_hi, a_hi);
                    const float neg = sum_yl * m_lo + sum_yh * m_hi;
                    sumf[r] = fma(d, pos, fma(-dmin, neg, sumf[r]));
                }
            }
            break;
        }
        case GGML_SB_Q6_K: {
            const uint ip = tid16 >> 3u;
            const uint il = tid16 & 7u;
            const uint l0 = 4u * il;
            const uint is = 8u * ip + (il >> 2u);
            const uint y_off = 128u * ip + l0;
            const ulong ql_off = 64ul * ulong(ip) + ulong(l0);
            const ulong qh_off = 128ul + 32ul * ulong(ip) + ulong(l0);
            const ulong sc_off = 192ul + ulong(is);

            for (uint sb = ix; sb < num_sb; sb += 2u) {
                device const float* xp = x_row + ulong(sb) * 256ul + ulong(y_off);
                const float4 y0 = *reinterpret_cast<device const float4*>(xp + 0u);
                const float4 y1 = *reinterpret_cast<device const float4*>(xp + 32u);
                const float4 y2 = *reinterpret_cast<device const float4*>(xp + 64u);
                const float4 y3 = *reinterpret_cast<device const float4*>(xp + 96u);
                const ulong sb_off = ulong(sb) * GGML_Q6_K_BLOCK_BYTES;

                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    if (r >= valid_cols) {
                        break;
                    }
                    device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
                    const float d = ggml_lin_load_f16(blk + 208ul);
                    const float sc0 = float(*reinterpret_cast<device const char*>(blk + sc_off));
                    const float sc2 = float(*reinterpret_cast<device const char*>(blk + sc_off + 2ul));
                    const float sc4 = float(*reinterpret_cast<device const char*>(blk + sc_off + 4ul));
                    const float sc6 = float(*reinterpret_cast<device const char*>(blk + sc_off + 6ul));
                    const packed_uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(blk + ql_off);
                    const packed_uchar4 q2 = *reinterpret_cast<device const packed_uchar4*>(blk + ql_off + 32ul);
                    const packed_uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qh_off);
                    const float4 w0 = float4(
                        float(int((uint(q1[0]) & 0x0Fu) | ((uint(qh[0]) & 0x03u) << 4u)) - 32),
                        float(int((uint(q1[1]) & 0x0Fu) | ((uint(qh[1]) & 0x03u) << 4u)) - 32),
                        float(int((uint(q1[2]) & 0x0Fu) | ((uint(qh[2]) & 0x03u) << 4u)) - 32),
                        float(int((uint(q1[3]) & 0x0Fu) | ((uint(qh[3]) & 0x03u) << 4u)) - 32));
                    const float4 w1 = float4(
                        float(int((uint(q2[0]) & 0x0Fu) | ((uint(qh[0]) & 0x0Cu) << 2u)) - 32),
                        float(int((uint(q2[1]) & 0x0Fu) | ((uint(qh[1]) & 0x0Cu) << 2u)) - 32),
                        float(int((uint(q2[2]) & 0x0Fu) | ((uint(qh[2]) & 0x0Cu) << 2u)) - 32),
                        float(int((uint(q2[3]) & 0x0Fu) | ((uint(qh[3]) & 0x0Cu) << 2u)) - 32));
                    const float4 w2 = float4(
                        float(int((uint(q1[0]) >> 4u) | (uint(qh[0]) & 0x30u)) - 32),
                        float(int((uint(q1[1]) >> 4u) | (uint(qh[1]) & 0x30u)) - 32),
                        float(int((uint(q1[2]) >> 4u) | (uint(qh[2]) & 0x30u)) - 32),
                        float(int((uint(q1[3]) >> 4u) | (uint(qh[3]) & 0x30u)) - 32));
                    const float4 w3 = float4(
                        float(int((uint(q2[0]) >> 4u) | ((uint(qh[0]) & 0xC0u) >> 2u)) - 32),
                        float(int((uint(q2[1]) >> 4u) | ((uint(qh[1]) & 0xC0u) >> 2u)) - 32),
                        float(int((uint(q2[2]) >> 4u) | ((uint(qh[2]) & 0xC0u) >> 2u)) - 32),
                        float(int((uint(q2[3]) >> 4u) | ((uint(qh[3]) & 0xC0u) >> 2u)) - 32));
                    sumf[r] = fma(
                        d,
                        fma(dot(w0, y0), sc0, fma(dot(w1, y1), sc2, fma(dot(w2, y2), sc4, dot(w3, y3) * sc6))),
                        sumf[r]
                    );
                }
            }
            break;
        }
        case GGML_SB_Q4_K: {
            const uint iq = tid16 >> 3u;
            const uint ir = tid16 & 7u;
            const uint l0 = 4u * ir;
            const uint q_off = 32u * iq + l0;
            const uint y_off = 64u * iq + l0;

            for (uint sb = ix; sb < num_sb; sb += 2u) {
                device const float* y1 = x_row + ulong(sb) * 256ul + ulong(y_off);
                device const float* y2 = y1 + 128ul;
                const float4 yl0 = *reinterpret_cast<device const float4*>(y1 + 0u);
                const float4 yl1 = *reinterpret_cast<device const float4*>(y1 + 32u);
                const float4 yh0 = *reinterpret_cast<device const float4*>(y2 + 0u);
                const float4 yh1 = *reinterpret_cast<device const float4*>(y2 + 32u);
                const float sumy0 = (yl0.x + yl0.y) + (yl0.z + yl0.w);
                const float sumy1 = (yl1.x + yl1.y) + (yl1.z + yl1.w);
                const float sumy2 = (yh0.x + yh0.y) + (yh0.z + yh0.w);
                const float sumy3 = (yh1.x + yh1.y) + (yh1.z + yh1.w);
                const ulong sb_off = ulong(sb) * GGML_Q4_K_BLOCK_BYTES;

                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    if (r >= valid_cols) {
                        break;
                    }
                    device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
                    const float d = ggml_lin_load_f16(blk);
                    const float dmin = ggml_lin_load_f16(blk + 2ul);
                    device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4ul) + iq;
                    const ushort sc0 = a[0] & 0x3f3fu;
                    const ushort sc1 = a[2] & 0x3f3fu;
                    const ushort sc2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u);
                    const ushort sc3 = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u);
                    const float s_l0 = float(sc0 & 0xffu);
                    const float s_l1 = float(sc0 >> 8u);
                    const float m_l0 = float(sc1 & 0xffu);
                    const float m_l1 = float(sc1 >> 8u);
                    const float s_h0 = float(sc2 & 0xffu);
                    const float s_h1 = float(sc2 >> 8u);
                    const float m_h0 = float(sc3 & 0xffu);
                    const float m_h1 = float(sc3 >> 8u);
                    const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(q_off));
                    const packed_uchar4 v2 = *reinterpret_cast<device const packed_uchar4*>(blk + 80ul + ulong(q_off));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    #define MIXED_Q4K_STEP(V1, V2, YL0, YL1, YH0, YH1) \
                        { \
                            a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                            a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                            a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                            a3 = fma(YH1, float((V2) & 0xF0u), a3); \
                        }
                    MIXED_Q4K_STEP(v1[0], v2[0], yl0.x, yl1.x, yh0.x, yh1.x)
                    MIXED_Q4K_STEP(v1[1], v2[1], yl0.y, yl1.y, yh0.y, yh1.y)
                    MIXED_Q4K_STEP(v1[2], v2[2], yl0.z, yl1.z, yh0.z, yh1.z)
                    MIXED_Q4K_STEP(v1[3], v2[3], yl0.w, yl1.w, yh0.w, yh1.w)
                    #undef MIXED_Q4K_STEP
                    const float pos = s_l0 * a0 + s_l1 * (a1 * 0.0625f) + s_h0 * a2 + s_h1 * (a3 * 0.0625f);
                    const float neg = sumy0 * m_l0 + sumy1 * m_l1 + sumy2 * m_h0 + sumy3 * m_h1;
                    sumf[r] = fma(d, pos, fma(-dmin, neg, sumf[r]));
                }
            }
            break;
        }
        default: {
            // GGML_SB_IQ4_XS
            const uint ib = tid16 >> 1u;
            const uint il = tid16 & 1u;
            const ulong qs_off = 8ul + ulong(ib) * 16ul + ulong(il) * 8ul;
            const uint x_off = ib * 32u + il * 8u;

            for (uint sb = ix; sb < num_sb; sb += 2u) {
                device const float* xp = x_row + ulong(sb) * 256ul + ulong(x_off);
                const float4 xl0 = *reinterpret_cast<device const float4*>(xp + 0u);
                const float4 xl1 = *reinterpret_cast<device const float4*>(xp + 4u);
                const float4 xh0 = *reinterpret_cast<device const float4*>(xp + 16u);
                const float4 xh1 = *reinterpret_cast<device const float4*>(xp + 20u);
                const ulong sb_off = ulong(sb) * GGML_IQ4_XS_BLOCK_BYTES;

                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    if (r >= valid_cols) {
                        break;
                    }
                    device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
                    const float d = ggml_lin_load_f16(blk);
                    const ushort scales_h = *reinterpret_cast<device const ushort*>(blk + 2ul);
                    const uchar sc_l_byte = blk[4ul + ulong(ib >> 1u)];
                    const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu)
                        | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
                    const float dl = d * float(int(ls) - 32);
                    const packed_uchar4 v0 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off);
                    const packed_uchar4 v1 = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off + 4ul);
                    const float4 wl0 = float4(lut[v0[0] & 0x0Fu], lut[v0[1] & 0x0Fu], lut[v0[2] & 0x0Fu], lut[v0[3] & 0x0Fu]);
                    const float4 wh0 = float4(lut[v0[0] >> 4u], lut[v0[1] >> 4u], lut[v0[2] >> 4u], lut[v0[3] >> 4u]);
                    const float4 wl1 = float4(lut[v1[0] & 0x0Fu], lut[v1[1] & 0x0Fu], lut[v1[2] & 0x0Fu], lut[v1[3] & 0x0Fu]);
                    const float4 wh1 = float4(lut[v1[0] >> 4u], lut[v1[1] >> 4u], lut[v1[2] >> 4u], lut[v1[3] >> 4u]);
                    const float dot_acc = (dot(wl0, xl0) + dot(wh0, xh0)) + (dot(wl1, xl1) + dot(wh1, xh1));
                    sumf[r] = fma(dl, dot_acc, sumf[r]);
                }
            }
            break;
        }
    }
    out0 = sumf[0];
    out1 = sumf[1];
}

/// Mixed-format 256-elem super-block (`Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`) fused
/// `gate + up + SwiGLU` FP32 GEMV (`_r1`, supports `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 B` (`lut[16]` for `IQ4_XS`).
kernel void ggml_gate_up_swiglu_sb256_mixed_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid.x < 16u) {
        lut[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (params.gate_fmt > GGML_SB_IQ4_XS
        || params.up_fmt > GGML_SB_IQ4_XS
        || row >= params.rows
        || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);
    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong gate_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_mixed4(params.gate_fmt);
    const ulong up_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_mixed4(params.up_fmt);
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * gate_row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * up_row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint tid16 = slid & 15u;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;
    ggml_sb256_mixed_gemv_proj(
        params.gate_fmt, x_row, g_base, gate_row_bytes, num_sb, valid_cols, ix, tid16, lut, g0, g1
    );
    ggml_sb256_mixed_gemv_proj(
        params.up_fmt, x_row, u_base, up_row_bytes, num_sb, valid_cols, ix, tid16, lut, u0, u1
    );

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    const float gt0 = simd_sum(g0);
    const float ut0 = simd_sum(u0);
    if (slid == 0u) {
        out[base_out] = ggml_lin_eval_swiglu(gt0, ut0, params.act_kind, params.swiglu_limit);
    }
    if (valid_cols > 1u) {
        const float gt1 = simd_sum(g1);
        const float ut1 = simd_sum(u1);
        if (slid == 0u) {
            out[base_out + 1ul] = ggml_lin_eval_swiglu(gt1, ut1, params.act_kind, params.swiglu_limit);
        }
    }
}

GGML_LIN_INLINE void ggml_skinny_sb_stage_w_mixed4(
    uint fmt,
    device const uchar* weights,
    ulong base_off,
    ulong row_bytes,
    uint out_features,
    uint n0,
    uint sb,
    uint lane,
    threadgroup half* w_tile,
    threadgroup const float* s_lut16
) {
    switch (fmt) {
        case GGML_SB_Q5_K:
            ggml_skinny_sb_stage_w<GGML_SB_Q5_K>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, s_lut16, nullptr
            );
            break;
        case GGML_SB_Q6_K:
            ggml_skinny_sb_stage_w<GGML_SB_Q6_K>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, s_lut16, nullptr
            );
            break;
        case GGML_SB_Q4_K:
            ggml_skinny_sb_stage_w<GGML_SB_Q4_K>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, s_lut16, nullptr
            );
            break;
        default:
            ggml_skinny_sb_stage_w<GGML_SB_IQ4_XS>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, s_lut16, nullptr
            );
            break;
    }
}

/// Mixed-format 256-elem super-block (`Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`) fused
/// `gate + up + SwiGLU` Option 1A coalesced skinny HMMA (`2 <= M <= 8`).
/// Static TG SRAM: `8,512 B` (`x_storage[264]` + `w_storage[264]` + `s_lut16[16]`) -> `3` TGs/core on Apple8.
kernel void ggml_gate_up_swiglu_sb256_mixed_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    threadgroup float s_lut16[16];
    if (tid.x < 16u) {
        s_lut16[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (params.gate_fmt > GGML_SB_IQ4_XS || params.up_fmt > GGML_SB_IQ4_XS) {
        return;
    }
    const uint lane = tid.x;
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint n0 = grid.x * GGML_SKINNY_SB_BN;
    const uint m0 = grid.y * GGML_SKINNY_SB_BM;
    const uint num_sb = in_features >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong gate_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_mixed4(params.gate_fmt);
    const ulong up_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_mixed4(params.up_fmt);

    threadgroup half* x_tile = reinterpret_cast<threadgroup half*>(x_storage);
    threadgroup half* w_tile = reinterpret_cast<threadgroup half*>(w_storage);

    simdgroup_matrix<float, 8, 8> acc_gate = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_up = simdgroup_matrix<float, 8, 8>(0.0f);
    const uint k_sg = sgi * 64u;

    for (uint sb = 0u; sb < num_sb; ++sb) {
        ggml_skinny_sb_stage_x(x_half, rows, in_features, m0, sb, lane, x_tile);
        ggml_skinny_sb_stage_w_mixed4(
            params.gate_fmt, gate_weights, gate_off, gate_row_bytes, out_features, n0, sb, lane,
            w_tile, s_lut16
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_gate, a_frag, b_frag, acc_gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ggml_skinny_sb_stage_w_mixed4(
            params.up_fmt, up_weights, up_off, up_row_bytes, out_features, n0, sb, lane,
            w_tile, s_lut16
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_up, a_frag, b_frag, acc_up);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* part = reinterpret_cast<threadgroup float*>(w_storage);
    simdgroup_store(acc_gate, part + sgi * 64u, 8u);
    simdgroup_store(acc_up, part + 256u + sgi * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 64u) {
        const uint r_loc = lane >> 3u;
        const uint c_loc = lane & 7u;
        if (m0 + r_loc < rows && n0 + c_loc < out_features) {
            const float g = (part[lane] + part[64u + lane])
                + (part[128u + lane] + part[192u + lane]);
            const float u = (part[256u + lane] + part[320u + lane])
                + (part[384u + lane] + part[448u + lane]);
            out[ulong(m0 + r_loc) * ulong(out_features) + ulong(n0 + c_loc)] =
                ggml_lin_eval_swiglu(g, u, params.act_kind, params.swiglu_limit);
        }
    }
}

// ===========================================================================
// 9. Low-Bit 256-Elem Super-Block Dense Linear & Embed Kernels (+32)
//    (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`)
// ===========================================================================

// 9a. FP32 GEMV (`M = 1`, supports arbitrary `rows` via `grid.y`; `0 B` TG SRAM)
//     Grid: `(ceil(out_features / 8), rows, 1)`, threadgroup: `128` threads.
template <uint FMT>
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong blk_bytes = ggml_sb256_lowbit_block_bytes<FMT>();
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * blk_bytes;
    const ulong global_col0 = ulong(params.start_row) + ulong(col0);
    device const uchar* w_base = weights + base_off + global_col0 * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;  // 0..1 super-blocks per warp step
    const uint it = slid & 15u;  // 0..15 `sub16` slice of 16 weights
    const uint valid_cols = min(2u, params.out_features - col0);
    float sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(it) * 16ul;
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);

        const ulong sb_off = ulong(sb) * blk_bytes;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            float4 w4[4];
            ggml_sb256_lowbit_decode_sub16<FMT>(blk, it, w4);
            const float dot_acc = (dot(w4[0], x0) + dot(w4[1], x1))
                + (dot(w4[2], x2) + dot(w4[3], x3));
            sumf[r] += dot_acc;
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

template [[host_name("ggml_iq3_xxs_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ3_XXS>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_iq2_s_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ2_S>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_iq2_xs_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ2_XS>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_iq2_xxs_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ2_XXS>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_iq1_m_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ1_M>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_iq1_s_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ1_S>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_q2_k_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_Q2_K>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

template [[host_name("ggml_q3_k_f32_gemv_r1")]]
kernel void ggml_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_Q3_K>(
    device const float*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint, uint);

// 9b. Small-Batch Coalesced `skinny_r8` (`BM=8, BN=8, BK=256, STRIDE=264`, `8,448 B` SRAM)
template <uint SB_FMT>
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl(
    device const half* x_half [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_skinny_sb_run<SB_FMT>(
        x_half, weights, out, params, grid, tid.x, sgi, x_storage, w_storage, nullptr, nullptr
    );
}

template [[host_name("ggml_iq3_xxs_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ3_XXS>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_iq2_s_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ2_S>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_iq2_xs_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ2_XS>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_iq2_xxs_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ2_XXS>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_iq1_m_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ1_M>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_iq1_s_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ1_S>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_q2_k_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_Q2_K>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

template [[host_name("ggml_q3_k_f16_skinny_r8")]]
kernel void ggml_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_Q3_K>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint);

// 9c. Direct `64x64x32` HMMA (`_m64`, `9,728 B` SRAM)
template [[host_name("ggml_iq3_xxs_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ3_XXS>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq2_s_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ2_S>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq2_xs_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ2_XS>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq2_xxs_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ2_XXS>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq1_m_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ1_M>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq1_s_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_IQ1_S>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_q2_k_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_Q2_K>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_q3_k_f16_matmul_m64")]]
kernel void ggml_ext_f16_matmul_m64_impl<GGML_EXT_Q3_K>(
    device const half*, device const uchar*, device float*,
    constant GgmlLinearParams&, uint3, uint3, uint, uint);

// 9d. Embedding Gather (`0 B` TG SRAM)
//     Grid: `(hidden_size / 256, token_count, 1)`, threadgroup: `256` threads.
template <uint FMT>
kernel void ggml_sb256_lowbit_embed_gather_f32_impl(
    device const uchar* weights [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlEmbedParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint t = grid.y;
    const uint sb = grid.x;
    const uint elem_in_sb = tid.x;
    const uint elem = sb * GGML_SB256_LOWBIT_BLOCK_ELEMS + elem_in_sb;
    if (t >= params.token_count || elem >= params.hidden_size) {
        return;
    }

    const ulong out_idx = ulong(t) * ulong(params.hidden_size) + ulong(elem);
    const uint tok = token_ids[t];
    if (tok >= params.vocab_size) {
        out[out_idx] = 0.0f;
        return;
    }

    const ulong blk_bytes = ggml_sb256_lowbit_block_bytes<FMT>();
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb = ulong(params.hidden_size >> 8u);
    const ulong row_bytes = num_sb * blk_bytes;
    device const uchar* blk_ptr =
        weights + base_off + ulong(tok) * row_bytes + ulong(sb) * blk_bytes;
    out[out_idx] = ggml_sb256_lowbit_decode_elem<FMT>(blk_ptr, elem_in_sb);
}

template [[host_name("ggml_iq3_xxs_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_IQ3_XXS>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_iq2_s_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_IQ2_S>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_iq2_xs_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_IQ2_XS>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_iq2_xxs_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_IQ2_XXS>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_iq1_m_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_IQ1_M>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_iq1_s_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_IQ1_S>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_q2_k_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_Q2_K>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

template [[host_name("ggml_q3_k_embed_gather_f32")]]
kernel void ggml_sb256_lowbit_embed_gather_f32_impl<GGML_SB256_LOWBIT_Q3_K>(
    device const uchar*, device const uint*, device float*,
    constant GgmlEmbedParams&, uint3, uint3);

// ===========================================================================
// 10. Low-Bit 256-Elem Super-Block Fused `gate + up + SwiGLU` Kernels (+18)
//     (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`
//      + general 13-format `sb256_lowbit_mixed` for mixed GSQ-RCO pairs)
// ===========================================================================

// 10a. Same-format low-bit fused `gate + up + SwiGLU` FP32 GEMV (`_r1`; `0 B` TG SRAM)
template <uint FMT>
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (row >= params.rows || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);
    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong blk_bytes = ggml_sb256_lowbit_block_bytes<FMT>();
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong row_bytes = ulong(num_sb) * blk_bytes;
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint it = slid & 15u;
    float g_sumf[2] = {0.0f, 0.0f};
    float u_sumf[2] = {0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(it) * 16ul;
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
        const ulong sb_off = ulong(sb) * blk_bytes;

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            const ulong col_off = ulong(r) * row_bytes + sb_off;
            float4 w4[4];
            ggml_sb256_lowbit_decode_sub16<FMT>(g_base + col_off, it, w4);
            g_sumf[r] += (dot(w4[0], x0) + dot(w4[1], x1)) + (dot(w4[2], x2) + dot(w4[3], x3));
            ggml_sb256_lowbit_decode_sub16<FMT>(u_base + col_off, it, w4);
            u_sumf[r] += (dot(w4[0], x0) + dot(w4[1], x1)) + (dot(w4[2], x2) + dot(w4[3], x3));
        }
    }

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (r < valid_cols) {
            const float gt = simd_sum(g_sumf[r]);
            const float ut = simd_sum(u_sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] =
                    ggml_lin_eval_swiglu(gt, ut, params.act_kind, params.swiglu_limit);
            }
        }
    }
}

template [[host_name("ggml_gate_up_swiglu_iq3_xxs_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ3_XXS>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_iq2_s_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ2_S>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_iq2_xs_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ2_XS>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_iq2_xxs_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ2_XXS>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_iq1_m_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ1_M>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_iq1_s_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_IQ1_S>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_q2_k_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_Q2_K>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

template [[host_name("ggml_gate_up_swiglu_q3_k_f32_gemv_r1")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f32_gemv_r1_impl<GGML_SB256_LOWBIT_Q3_K>(
    device const float*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint, uint);

// 10b. Same-format low-bit fused `gate + up + SwiGLU` skinny HMMA (`2 <= M <= 8`; `8,448 B` TG SRAM)
template <uint SB_FMT>
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    ggml_gate_up_swiglu_skinny_sb_run<SB_FMT>(
        x_half, gate_weights, up_weights, out, params, grid, tid.x, sgi,
        x_storage, w_storage, nullptr, nullptr
    );
}

template [[host_name("ggml_gate_up_swiglu_iq3_xxs_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ3_XXS>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_iq2_s_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ2_S>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_iq2_xs_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ2_XS>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_iq2_xxs_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ2_XXS>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_iq1_m_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ1_M>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_iq1_s_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_IQ1_S>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_q2_k_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_Q2_K>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

template [[host_name("ggml_gate_up_swiglu_q3_k_f16_skinny_r8")]]
kernel void ggml_gate_up_swiglu_sb256_lowbit_f16_skinny_r8_impl<GGML_SB_Q3_K>(
    device const half*, device const uchar*, device const uchar*, device float*,
    constant GgmlGateUpSwigluParams&, uint3, uint3, uint);

// 10c. Mixed-format 13-way 256-elem super-block fused `gate + up + SwiGLU`
//      covering any pair where at least one side is in `{IQ3_S, IQ3_XXS, IQ2_S,
//      IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, Q2_K, Q3_K}`. Leaves the 4-way `sb256_mixed`
//      kernels (`Q5_K`/`Q6_K`/`Q4_K`/`IQ4_XS`) completely untouched.
GGML_LIN_INLINE ulong ggml_sb_block_bytes_all13(uint fmt) {
    switch (fmt) {
        case GGML_SB_Q5_K: return GGML_Q5_K_BLOCK_BYTES;
        case GGML_SB_Q6_K: return GGML_Q6_K_BLOCK_BYTES;
        case GGML_SB_Q4_K: return GGML_Q4_K_BLOCK_BYTES;
        case GGML_SB_IQ4_XS: return GGML_IQ4_XS_BLOCK_BYTES;
        case GGML_SB_IQ3_S: return GGML_IQ3_S_BLOCK_BYTES;
        case GGML_SB_IQ3_XXS: return GGML_IQ3_XXS_BLOCK_BYTES;
        case GGML_SB_IQ2_S: return GGML_IQ2_S_BLOCK_BYTES;
        case GGML_SB_IQ2_XS: return GGML_IQ2_XS_BLOCK_BYTES;
        case GGML_SB_IQ2_XXS: return GGML_IQ2_XXS_BLOCK_BYTES;
        case GGML_SB_IQ1_M: return GGML_IQ1_M_BLOCK_BYTES;
        case GGML_SB_IQ1_S: return GGML_IQ1_S_BLOCK_BYTES;
        case GGML_SB_Q2_K: return GGML_Q2_K_BLOCK_BYTES;
        default: return GGML_Q3_K_BLOCK_BYTES;
    }
}

template <uint LOWBIT_FMT>
GGML_LIN_INLINE void ggml_sb256_lowbit_gemv_proj_impl(
    device const float* x_row,
    device const uchar* w_base,
    ulong row_bytes,
    uint num_sb,
    uint valid_cols,
    uint ix,
    uint it,
    thread float& out0,
    thread float& out1
) {
    const ulong blk_bytes = ggml_sb256_lowbit_block_bytes<LOWBIT_FMT>();
    float sumf[2] = {0.0f, 0.0f};
    for (uint sb = ix; sb < num_sb; sb += 2u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(it) * 16ul;
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
        const ulong sb_off = ulong(sb) * blk_bytes;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            float4 w4[4];
            ggml_sb256_lowbit_decode_sub16<LOWBIT_FMT>(w_base + ulong(r) * row_bytes + sb_off, it, w4);
            sumf[r] += (dot(w4[0], x0) + dot(w4[1], x1)) + (dot(w4[2], x2) + dot(w4[3], x3));
        }
    }
    out0 = sumf[0];
    out1 = sumf[1];
}

GGML_LIN_INLINE void ggml_sb256_all13_gemv_proj(
    uint fmt,
    device const float* x_row,
    device const uchar* w_base,
    ulong row_bytes,
    uint num_sb,
    uint valid_cols,
    uint ix,
    uint tid16,
    threadgroup const float* lut,
    thread float& out0,
    thread float& out1
) {
    if (fmt <= GGML_SB_IQ4_XS) {
        ggml_sb256_mixed_gemv_proj(
            fmt, x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, lut, out0, out1
        );
        return;
    }
    switch (fmt) {
        case GGML_SB_IQ3_S: {
            const uint ib32 = tid16 >> 1u;
            const uint half_sub = tid16 & 1u;
            const ulong qs_off = 2ul + ulong(ib32) * 8ul + ulong(half_sub) * 4ul;
            const ulong qh_off = 66ul + ulong(ib32);
            const ulong signs_off = 74ul + ulong(ib32) * 4ul + ulong(half_sub) * 2ul;
            const ulong sc_off = 106ul + ulong(ib32 >> 1u);
            const bool sc_hi = (ib32 & 1u) != 0u;
            const uint qh_shift_base = half_sub * 4u;
            float sumf[2] = {0.0f, 0.0f};
            for (uint sb = ix; sb < num_sb; sb += 2u) {
                device const float* xp =
                    x_row + ulong(sb) * 256ul + ulong(ib32 * 32u + half_sub * 16u);
                const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
                const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
                const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
                const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
                const ulong sb_off = ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    if (r >= valid_cols) {
                        break;
                    }
                    device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
                    const float d = ggml_lin_load_f16(blk);
                    const uchar sc_byte = blk[sc_off];
                    const uint sc4 = sc_hi ? uint(sc_byte >> 4u) : uint(sc_byte & 0x0Fu);
                    const float db = d * float(1u + 2u * sc4);
                    const uchar qh_b = blk[qh_off];
                    const packed_uchar4 qa =
                        *reinterpret_cast<device const packed_uchar4*>(blk + qs_off);
                    const uint s16 = uint(*reinterpret_cast<device const ushort*>(blk + signs_off));
                    float dot_acc = 0.0f;
                    const float4 x_arr[4] = {x0, x1, x2, x3};
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint idx = uint(qa[u]) | (((uint(qh_b) >> (qh_shift_base + u)) & 1u) << 8u);
                        const ushort g = GGML_LIN_IQ3_S_GRID[idx];
                        const uint sh = u * 4u;
                        const float4 wv = float4(
                            float((g >> 0u) & 0x0Fu) * ((((s16 >> (sh + 0u)) & 1u) != 0u) ? -1.0f : 1.0f),
                            float((g >> 4u) & 0x0Fu) * ((((s16 >> (sh + 1u)) & 1u) != 0u) ? -1.0f : 1.0f),
                            float((g >> 8u) & 0x0Fu) * ((((s16 >> (sh + 2u)) & 1u) != 0u) ? -1.0f : 1.0f),
                            float((g >> 12u) & 0x0Fu) * ((((s16 >> (sh + 3u)) & 1u) != 0u) ? -1.0f : 1.0f)
                        );
                        dot_acc += dot(wv, x_arr[u]);
                    }
                    sumf[r] = fma(db, dot_acc, sumf[r]);
                }
            }
            out0 = sumf[0];
            out1 = sumf[1];
            break;
        }
        case GGML_SB_IQ3_XXS:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_IQ3_XXS>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        case GGML_SB_IQ2_S:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_IQ2_S>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        case GGML_SB_IQ2_XS:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_IQ2_XS>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        case GGML_SB_IQ2_XXS:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_IQ2_XXS>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        case GGML_SB_IQ1_M:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_IQ1_M>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        case GGML_SB_IQ1_S:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_IQ1_S>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        case GGML_SB_Q2_K:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_Q2_K>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
        default:
            ggml_sb256_lowbit_gemv_proj_impl<GGML_SB256_LOWBIT_Q3_K>(
                x_row, w_base, row_bytes, num_sb, valid_cols, ix, tid16, out0, out1);
            break;
    }
}

/// General 13-format 256-elem super-block mixed fused `gate + up + SwiGLU` FP32 GEMV (`_r1`).
/// Static TG SRAM: `64 B` (`lut[16]` for `IQ4_XS`).
kernel void ggml_gate_up_swiglu_sb256_lowbit_mixed_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid.x < 16u) {
        lut[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = grid.y;
    const uint col0 = grid.x * 8u + sgi * 2u;
    if (params.gate_fmt > GGML_SB_Q3_K
        || params.up_fmt > GGML_SB_Q3_K
        || row >= params.rows
        || col0 >= params.out_features) {
        return;
    }
    const uint valid_cols = min(2u, params.out_features - col0);
    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong gate_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_all13(params.gate_fmt);
    const ulong up_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_all13(params.up_fmt);
    device const uchar* g_base = gate_weights + gate_off + ulong(col0) * gate_row_bytes;
    device const uchar* u_base = up_weights + up_off + ulong(col0) * up_row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint ix = slid >> 4u;
    const uint tid16 = slid & 15u;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;
    ggml_sb256_all13_gemv_proj(
        params.gate_fmt, x_row, g_base, gate_row_bytes, num_sb, valid_cols, ix, tid16, lut, g0, g1
    );
    ggml_sb256_all13_gemv_proj(
        params.up_fmt, x_row, u_base, up_row_bytes, num_sb, valid_cols, ix, tid16, lut, u0, u1
    );

    const ulong base_out = ulong(row) * ulong(params.out_features) + ulong(col0);
    const float gt0 = simd_sum(g0);
    const float ut0 = simd_sum(u0);
    if (slid == 0u) {
        out[base_out] = ggml_lin_eval_swiglu(gt0, ut0, params.act_kind, params.swiglu_limit);
    }
    if (valid_cols > 1u) {
        const float gt1 = simd_sum(g1);
        const float ut1 = simd_sum(u1);
        if (slid == 0u) {
            out[base_out + 1ul] =
                ggml_lin_eval_swiglu(gt1, ut1, params.act_kind, params.swiglu_limit);
        }
    }
}

GGML_LIN_INLINE void ggml_skinny_sb_stage_w_all13(
    uint fmt,
    device const uchar* weights,
    ulong base_off,
    ulong row_bytes,
    uint out_features,
    uint n0,
    uint sb,
    uint lane,
    threadgroup half* w_tile,
    threadgroup const float* s_lut16
) {
    if (fmt <= GGML_SB_IQ4_XS) {
        ggml_skinny_sb_stage_w_mixed4(
            fmt, weights, base_off, row_bytes, out_features, n0, sb, lane, w_tile, s_lut16
        );
        return;
    }
    if (fmt == GGML_SB_IQ3_S) {
        const uint wr = lane >> 4u;
        const uint lane16 = lane & 15u;
        threadgroup half* w_row = w_tile + wr * GGML_SKINNY_SB_STRIDE;
        if (n0 + wr >= out_features) {
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(w_row + lane16 * 16u);
            dst[0] = uint4(0u);
            dst[1] = uint4(0u);
            return;
        }
        device const uchar* sb_ptr =
            weights + base_off + ulong(n0 + wr) * row_bytes + ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;
        const uint ib32 = lane16 >> 1u;
        const uint half16 = lane16 & 1u;
        const float d = ggml_lin_load_f16(sb_ptr);
        const uchar sc_b = sb_ptr[106ul + ulong(ib32 >> 1u)];
        const uint sc = ((ib32 & 1u) != 0u) ? uint(sc_b >> 4u) : uint(sc_b & 0x0Fu);
        const float db = d * float(1u + 2u * sc);
        const uchar qh_b = sb_ptr[66ul + ulong(ib32)];
        const uint q_base = half16 * 4u;
        const packed_uchar4 qsv = *reinterpret_cast<device const packed_uchar4*>(
            sb_ptr + 2ul + ulong(8u * ib32 + 4u * half16)
        );
        const uint signs16 =
            uint(*reinterpret_cast<device const ushort*>(sb_ptr + 74ul + ulong(4u * ib32 + 2u * half16)));
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(w_row + 32u * ib32 + 16u * half16);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint idx = uint(qsv[u]) | (((uint(qh_b) >> (q_base + u)) & 1u) << 8u);
            const ushort g = GGML_LIN_IQ3_S_GRID[idx];
            const uint sh = u * 4u;
            const float v0 = float((g >> 0u) & 0x0Fu) * ((((signs16 >> (sh + 0u)) & 1u) != 0u) ? -1.0f : 1.0f);
            const float v1 = float((g >> 4u) & 0x0Fu) * ((((signs16 >> (sh + 1u)) & 1u) != 0u) ? -1.0f : 1.0f);
            const float v2 = float((g >> 8u) & 0x0Fu) * ((((signs16 >> (sh + 2u)) & 1u) != 0u) ? -1.0f : 1.0f);
            const float v3 = float((g >> 12u) & 0x0Fu) * ((((signs16 >> (sh + 3u)) & 1u) != 0u) ? -1.0f : 1.0f);
            dst[u] = half4(float4(v0, v1, v2, v3) * db);
        }
        return;
    }
    switch (fmt) {
        case GGML_SB_IQ3_XXS:
            ggml_skinny_sb_stage_w<GGML_SB_IQ3_XXS>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        case GGML_SB_IQ2_S:
            ggml_skinny_sb_stage_w<GGML_SB_IQ2_S>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        case GGML_SB_IQ2_XS:
            ggml_skinny_sb_stage_w<GGML_SB_IQ2_XS>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        case GGML_SB_IQ2_XXS:
            ggml_skinny_sb_stage_w<GGML_SB_IQ2_XXS>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        case GGML_SB_IQ1_M:
            ggml_skinny_sb_stage_w<GGML_SB_IQ1_M>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        case GGML_SB_IQ1_S:
            ggml_skinny_sb_stage_w<GGML_SB_IQ1_S>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        case GGML_SB_Q2_K:
            ggml_skinny_sb_stage_w<GGML_SB_Q2_K>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
        default:
            ggml_skinny_sb_stage_w<GGML_SB_Q3_K>(
                weights, base_off, row_bytes, out_features, 0u, n0, sb, lane, w_tile, nullptr, nullptr);
            break;
    }
}

/// General 13-format 256-elem super-block mixed fused `gate + up + SwiGLU` coalesced
/// skinny HMMA (`2 <= M <= 8`). Static TG SRAM: `8,512 B` -> `3` TGs/core on Apple8/9/10.
kernel void ggml_gate_up_swiglu_sb256_lowbit_mixed_f16_skinny_r8(
    device const half* x_half [[buffer(0)]],
    device const uchar* gate_weights [[buffer(1)]],
    device const uchar* up_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GgmlGateUpSwigluParams& params [[buffer(4)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 x_storage[264];
    threadgroup uint4 w_storage[264];
    threadgroup float s_lut16[16];
    if (tid.x < 16u) {
        s_lut16[tid.x] = float(GGML_LIN_KVALUES_IQ4_NL[tid.x]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (params.gate_fmt > GGML_SB_Q3_K || params.up_fmt > GGML_SB_Q3_K) {
        return;
    }
    const uint lane = tid.x;
    const uint rows = params.rows;
    const uint out_features = params.out_features;
    const uint in_features = params.in_features;
    const uint n0 = grid.x * GGML_SKINNY_SB_BN;
    const uint m0 = grid.y * GGML_SKINNY_SB_BM;
    const uint num_sb = in_features >> 8u;
    const ulong gate_off = ggml_lin_byte_offset(params.gate_offset_lo, params.gate_offset_hi);
    const ulong up_off = ggml_lin_byte_offset(params.up_offset_lo, params.up_offset_hi);
    const ulong gate_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_all13(params.gate_fmt);
    const ulong up_row_bytes = ulong(num_sb) * ggml_sb_block_bytes_all13(params.up_fmt);

    threadgroup half* x_tile = reinterpret_cast<threadgroup half*>(x_storage);
    threadgroup half* w_tile = reinterpret_cast<threadgroup half*>(w_storage);

    simdgroup_matrix<float, 8, 8> acc_gate = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_up = simdgroup_matrix<float, 8, 8>(0.0f);
    const uint k_sg = sgi * 64u;

    for (uint sb = 0u; sb < num_sb; ++sb) {
        ggml_skinny_sb_stage_x(x_half, rows, in_features, m0, sb, lane, x_tile);
        ggml_skinny_sb_stage_w_all13(
            params.gate_fmt, gate_weights, gate_off, gate_row_bytes, out_features, n0, sb, lane,
            w_tile, s_lut16
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_gate, a_frag, b_frag, acc_gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ggml_skinny_sb_stage_w_all13(
            params.up_fmt, up_weights, up_off, up_row_bytes, out_features, n0, sb, lane,
            w_tile, s_lut16
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, x_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag, w_tile + k_sg + sub, GGML_SKINNY_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_up, a_frag, b_frag, acc_up);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* part = reinterpret_cast<threadgroup float*>(w_storage);
    simdgroup_store(acc_gate, part + sgi * 64u, 8u);
    simdgroup_store(acc_up, part + 256u + sgi * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 64u) {
        const uint r_loc = lane >> 3u;
        const uint c_loc = lane & 7u;
        if (m0 + r_loc < rows && n0 + c_loc < out_features) {
            const float g = (part[lane] + part[64u + lane])
                + (part[128u + lane] + part[192u + lane]);
            const float u = (part[256u + lane] + part[320u + lane])
                + (part[384u + lane] + part[448u + lane]);
            out[ulong(m0 + r_loc) * ulong(out_features) + ulong(n0 + c_loc)] =
                ggml_lin_eval_swiglu(g, u, params.act_kind, params.swiglu_limit);
        }
    }
}
