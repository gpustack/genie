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

/// `Q5_K` small-batch skinny HMMA (`2 <= M <= 8`, supports arbitrary `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 16), ceil(rows / 8), 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `8,960 B` (`8.75 KiB`).
kernel void ggml_q5_k_f16_skinny_r8(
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
    const ulong num_sb = ulong(in_features >> 8u);
    const ulong row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;

    const uint wc = slid >> 1u;         // 0..15
    const uint wk = (slid & 1u) * 16u;  // 0 or 16
    const bool valid_col = (n0 + wc) < out_features;
    const ulong global_col = ulong(params.start_row) + ulong(n0 + wc);
    device const uchar* w_col_base = valid_col ? (weights + base_off + global_col * row_bytes) : weights;
    threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(w_sg + wc * GGML_SKINNY_STRIDE + wk);

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sub32 = sgi; sub32 < num_sub32; sub32 += GGML_SKINNY_SGS) {
        ggml_skinny_stage_x(x_half, rows, in_features, m0, sub32 * 32u, slid, x_sg);
        if (valid_col) {
            const uint sb = sub32 >> 3u;
            const uint is = sub32 & 7u;
            const uint p = is >> 1u;
            const uint is_hi = is & 1u;
            const uchar qh_mask = uchar(1u << is);
            device const uchar* blk_ptr = w_col_base + ulong(sb) * GGML_Q5_K_BLOCK_BYTES;
            const float d = ggml_lin_load_f16(blk_ptr);
            const float dmin = ggml_lin_load_f16(blk_ptr + 2ul);
            const uchar2 sc_m = ggml_lin_scale_min_k4(is, blk_ptr + 4ul);
            const float dl = d * float(sc_m.x);
            const float ml = dmin * float(sc_m.y);
            device const uchar* qh = blk_ptr + 16ul + ulong(wk);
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

/// `Q6_K` decode GEMV (`M = 1`, also serves `2 <= M <= 4` via `grid.y = rows`).
/// Grid: `(ceil(out_features / 16), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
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
    const uint col0 = grid.x * 16u + sgi * 4u;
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

    const uint ix = slid & 3u;     // 0..3 parallel super-blocks
    const uint s = slid >> 2u;     // 0..7 sub-block of 32 weights
    const uint h = s >> 2u;
    const uint q = s & 3u;
    const uint qh_shift = q * 2u;
    const bool is_hi = (q >> 1u) != 0u;
    const ulong ql_off = ulong(h * 64u + (q & 1u) * 32u);
    const ulong qh_off = 128ul + ulong(h * 32u);
    const ulong sc_off = 192ul + ulong(h * 8u + q * 2u);

    const uint valid_cols = min(4u, params.out_features - col0);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 4u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(s * 32u);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
        const float4 x4 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 x5 = *reinterpret_cast<device const float4*>(xp + 20u);
        const float4 x6 = *reinterpret_cast<device const float4*>(xp + 24u);
        const float4 x7 = *reinterpret_cast<device const float4*>(xp + 28u);

        const ulong sb_off = ulong(sb) * GGML_Q6_K_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= valid_cols) {
                break;
            }
            device const uchar* blk = w_base + ulong(r) * row_bytes + sb_off;
            const float d = ggml_lin_load_f16(blk + 208ul);
            const float sc0 = float(*reinterpret_cast<device const char*>(blk + sc_off));
            const float sc1 = float(*reinterpret_cast<device const char*>(blk + sc_off + 1ul));
            device const packed_uchar4* ql4 = reinterpret_cast<device const packed_uchar4*>(blk + ql_off);
            device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(blk + qh_off);

            #define Q6K_DOT4(U, XV, ACC) \
                { \
                    const packed_uchar4 vl = ql4[(U)]; \
                    const packed_uchar4 vh = qh4[(U)]; \
                    const float4 qv = float4( \
                        float(int((is_hi ? uint(vl[0] >> 4u) : uint(vl[0] & 0x0Fu)) | (((uint(vh[0]) >> qh_shift) & 3u) << 4u)) - 32), \
                        float(int((is_hi ? uint(vl[1] >> 4u) : uint(vl[1] & 0x0Fu)) | (((uint(vh[1]) >> qh_shift) & 3u) << 4u)) - 32), \
                        float(int((is_hi ? uint(vl[2] >> 4u) : uint(vl[2] & 0x0Fu)) | (((uint(vh[2]) >> qh_shift) & 3u) << 4u)) - 32), \
                        float(int((is_hi ? uint(vl[3] >> 4u) : uint(vl[3] & 0x0Fu)) | (((uint(vh[3]) >> qh_shift) & 3u) << 4u)) - 32) \
                    ); \
                    (ACC) += dot(qv, (XV)); \
                }

            float dot0 = 0.0f;
            float dot1 = 0.0f;
            Q6K_DOT4(0u, x0, dot0)
            Q6K_DOT4(1u, x1, dot0)
            Q6K_DOT4(2u, x2, dot0)
            Q6K_DOT4(3u, x3, dot0)
            Q6K_DOT4(4u, x4, dot1)
            Q6K_DOT4(5u, x5, dot1)
            Q6K_DOT4(6u, x6, dot1)
            Q6K_DOT4(7u, x7, dot1)
            #undef Q6K_DOT4

            sumf[r] = fma(d, fma(sc0, dot0, sc1 * dot1), sumf[r]);
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `Q4_K` decode GEMV (`M = 1`, also serves `2 <= M <= 4` via `grid.y = rows`).
/// Grid: `(ceil(out_features / 16), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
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
    const uint col0 = grid.x * 16u + sgi * 4u;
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

    const uint ix = slid & 3u;
    const uint tid8 = slid >> 2u;
    const uint iq = tid8 >> 2u;
    const uint ir = tid8 & 3u;
    const uint l0 = 8u * ir;
    const uint q_off = 32u * iq + l0;
    const uint y_off = 64u * iq + l0;

    const uint valid_cols = min(4u, params.out_features - col0);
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

        const ulong sb_off = ulong(sb) * GGML_Q4_K_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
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

            device const packed_uchar4* q1_4 = reinterpret_cast<device const packed_uchar4*>(blk + 16ul + ulong(q_off));
            device const packed_uchar4* q2_4 = reinterpret_cast<device const packed_uchar4*>(blk + 80ul + ulong(q_off));
            const packed_uchar4 v1a = q1_4[0];
            const packed_uchar4 v1b = q1_4[1];
            const packed_uchar4 v2a = q2_4[0];
            const packed_uchar4 v2b = q2_4[1];

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #define Q4K_STEP(V1, V2, YL0, YL1, YH0, YH1) \
                { \
                    a0 = fma(YL0, float((V1) & 0x0Fu), a0); \
                    a1 = fma(YL1, float((V1) & 0xF0u), a1); \
                    a2 = fma(YH0, float((V2) & 0x0Fu), a2); \
                    a3 = fma(YH1, float((V2) & 0xF0u), a3); \
                }

            Q4K_STEP(v1a[0], v2a[0], yl0_a.x, yl1_a.x, yh0_a.x, yh1_a.x)
            Q4K_STEP(v1a[1], v2a[1], yl0_a.y, yl1_a.y, yh0_a.y, yh1_a.y)
            Q4K_STEP(v1a[2], v2a[2], yl0_a.z, yl1_a.z, yh0_a.z, yh1_a.z)
            Q4K_STEP(v1a[3], v2a[3], yl0_a.w, yl1_a.w, yh0_a.w, yh1_a.w)
            Q4K_STEP(v1b[0], v2b[0], yl0_b.x, yl1_b.x, yh0_b.x, yh1_b.x)
            Q4K_STEP(v1b[1], v2b[1], yl0_b.y, yl1_b.y, yh0_b.y, yh1_b.y)
            Q4K_STEP(v1b[2], v2b[2], yl0_b.z, yl1_b.z, yh0_b.z, yh1_b.z)
            Q4K_STEP(v1b[3], v2b[3], yl0_b.w, yl1_b.w, yh0_b.w, yh1_b.w)
            #undef Q4K_STEP

            const float pos = s_l0 * a0 + s_l1 * (a1 * 0.0625f) + s_h0 * a2 + s_h1 * (a3 * 0.0625f);
            const float neg = sumy0 * m_l0 + sumy1 * m_l1 + sumy2 * m_h0 + sumy3 * m_h1;
            sumf[r] = fma(d, pos, fma(-dmin, neg, sumf[r]));
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < valid_cols) {
            const float tot = simd_sum(sumf[r]);
            if (slid == 0u) {
                out[base_out + ulong(r)] = tot;
            }
        }
    }
}

/// `IQ4_XS` decode GEMV (`M = 1`, also serves `2 <= M <= 4` via `grid.y = rows`).
/// Grid: `(ceil(out_features / 16), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_iq4_xs_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 16u + sgi * 4u;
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

    const uint ix = slid & 3u;
    const uint ib = slid >> 2u; // 0..7 sub-block of 32 weights
    const ulong qs_off = 8ul + ulong(ib) * 16ul;

    const uint valid_cols = min(4u, params.out_features - col0);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 4u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(ib * 32u);
        const float4 xl0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 xl1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 xl2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 xl3 = *reinterpret_cast<device const float4*>(xp + 12u);
        const float4 xh0 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 xh1 = *reinterpret_cast<device const float4*>(xp + 20u);
        const float4 xh2 = *reinterpret_cast<device const float4*>(xp + 24u);
        const float4 xh3 = *reinterpret_cast<device const float4*>(xp + 28u);

        const ulong sb_off = ulong(sb) * GGML_IQ4_XS_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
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

            device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(blk + qs_off);
            float dot_acc = 0.0f;
            #define IQ4XS_DOT4(U, XL, XH) \
                { \
                    const packed_uchar4 v = qs4[(U)]; \
                    const float4 wl = float4( \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[0] & 0x0Fu]), \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[1] & 0x0Fu]), \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[2] & 0x0Fu]), \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[3] & 0x0Fu])); \
                    const float4 wh = float4( \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[0] >> 4u]), \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[1] >> 4u]), \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[2] >> 4u]), \
                        float(GGML_LIN_KVALUES_IQ4_NL[v[3] >> 4u])); \
                    dot_acc += dot(wl, (XL)) + dot(wh, (XH)); \
                }
            IQ4XS_DOT4(0u, xl0, xh0)
            IQ4XS_DOT4(1u, xl1, xh1)
            IQ4XS_DOT4(2u, xl2, xh2)
            IQ4XS_DOT4(3u, xl3, xh3)
            #undef IQ4XS_DOT4

            sumf[r] = fma(dl, dot_acc, sumf[r]);
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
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

/// `IQ3_S` decode GEMV (`M = 1`, also serves `2 <= M <= 4` via `grid.y = rows`).
/// Grid: `(ceil(out_features / 16), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
kernel void ggml_iq3_s_f32_gemv_r1(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GgmlLinearParams& params [[buffer(3)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    const uint row = grid.y;
    const uint col0 = grid.x * 16u + sgi * 4u;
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

    const uint ix = slid & 3u;
    const uint ib32 = slid >> 2u; // 0..7 sub-block of 32 weights
    const ulong qs_off = 2ul + ulong(ib32) * 8ul;
    const ulong qh_off = 66ul + ulong(ib32);
    const ulong signs_off = 74ul + ulong(ib32) * 4ul;
    const ulong sc_off = 106ul + ulong(ib32 >> 1u);
    const bool sc_hi = (ib32 & 1u) != 0u;

    const uint valid_cols = min(4u, params.out_features - col0);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint sb = ix; sb < num_sb; sb += 4u) {
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(ib32 * 32u);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        const float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
        const float4 x4 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 x5 = *reinterpret_cast<device const float4*>(xp + 20u);
        const float4 x6 = *reinterpret_cast<device const float4*>(xp + 24u);
        const float4 x7 = *reinterpret_cast<device const float4*>(xp + 28u);

        const ulong sb_off = ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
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
            const packed_uchar4 qb = *reinterpret_cast<device const packed_uchar4*>(blk + qs_off + 4ul);
            const packed_uchar4 sv = *reinterpret_cast<device const packed_uchar4*>(blk + signs_off);

            float dot_acc = 0.0f;
            #define IQ3S_QUAD(QIDX, QB, SBYTE, SSHIFT, XV) \
                { \
                    const uint idx = uint(QB) | (((uint(qh_b) >> (QIDX)) & 1u) << 8u); \
                    const ushort g = GGML_LIN_IQ3_S_GRID[idx]; \
                    const float4 wv = float4( \
                        float((g >> 0u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 0u)) & 1u) != 0u ? -1.0f : 1.0f), \
                        float((g >> 4u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 1u)) & 1u) != 0u ? -1.0f : 1.0f), \
                        float((g >> 8u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 2u)) & 1u) != 0u ? -1.0f : 1.0f), \
                        float((g >> 12u) & 0x0Fu) * ((((SBYTE) >> ((SSHIFT) + 3u)) & 1u) != 0u ? -1.0f : 1.0f) \
                    ); \
                    dot_acc += dot(wv, (XV)); \
                }

            IQ3S_QUAD(0u, qa[0], sv[0], 0u, x0)
            IQ3S_QUAD(1u, qa[1], sv[0], 4u, x1)
            IQ3S_QUAD(2u, qa[2], sv[1], 0u, x2)
            IQ3S_QUAD(3u, qa[3], sv[1], 4u, x3)
            IQ3S_QUAD(4u, qb[0], sv[2], 0u, x4)
            IQ3S_QUAD(5u, qb[1], sv[2], 4u, x5)
            IQ3S_QUAD(6u, qb[2], sv[3], 0u, x6)
            IQ3S_QUAD(7u, qb[3], sv[3], 4u, x7)
            #undef IQ3S_QUAD

            sumf[r] = fma(db, dot_acc, sumf[r]);
        }
    }

    const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
    const ulong base_out = ulong(row) * out_stride + ulong(col0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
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
    } else {
        return ulong(in_features >> 6u) * GGML_Q2_0_BLOCK_BYTES;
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
    } else {
        ggml_lin_stage_q2_0_sub32(w_col_base + ulong(sub32 >> 1u) * GGML_Q2_0_BLOCK_BYTES, sub32 & 1u, wk, w_dst);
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

template [[host_name("ggml_q6_k_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_Q6_K>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_q4_k_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_Q4_K>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq4_xs_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_IQ4_XS>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq4_nl_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_IQ4_NL>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

template [[host_name("ggml_iq3_s_f16_skinny_r8")]]
kernel void ggml_ext_f16_skinny_r8_impl<GGML_EXT_IQ3_S>(
    device const half*, device const uchar*, device float*, constant GgmlLinearParams&, uint3, uint3, uint, uint);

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
