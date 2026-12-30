// GGML dense block dequantization kernels (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`,
// `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`) writing column-tiled
// `[N_panel / 64, K, 64]` FP16 weight panels consumed by `f16_matmul_mma_tiled`.
//
// Zero-copy 2-byte alignment contract:
// - Weights live inside whole-shard buffers addressed via `device const uchar*`
//   and 64-bit `ulong` byte offsets (`byte_offset_lo/hi`).
// - `Q8_0` (`34 B / 32` weights, e.g. `K = 288 -> 306 B`, `% 4 == 2`) and
//   `Q5_K` (`176 B / 256` weights) only ever issue 2-byte-aligned `half` loads
//   and 1-byte `uchar`/`char` loads.
//
// Block layouts (MIT-derived from ggml):
// - `Q8_0` (`QK = 32`, `34 B`):
//     [0..2]   half d
//     [2..34]  char qs[32]
//     w[i] = float(d) * float(qs[i])
// - `Q5_K` (`QK = 256`, `176 B`):
//     [0..2]    half d
//     [2..4]    half dmin
//     [4..16]   uchar scales[12]  (6-bit sc, m via get_scale_min_k4)
//     [16..48]  uchar qh[32]
//     [48..176] uchar qs[128]
//     8 sub-blocks of 32 weights (`is = 0..7`, `p = is / 2`, `hi = is & 1`):
//     w[is*32 + l] = float(d)*sc * (nibble(qs[p*32 + l]) + ((qh[l] & (1 << is)) ? 16 : 0)) - float(dmin)*m

#include <metal_stdlib>
#include "nn_ggml_dequant_tables.h"

using namespace metal;

#define GGML_DEQ_INLINE inline __attribute__((always_inline))

static constant uint GGML_Q8_0_BLOCK_ELEMS = 32u;
static constant ulong GGML_Q8_0_BLOCK_BYTES = 34ul;

static constant ulong GGML_Q5_K_BLOCK_BYTES = 176ul;

static constant ulong GGML_Q6_K_BLOCK_BYTES = 210ul;
static constant ulong GGML_Q4_K_BLOCK_BYTES = 144ul;
static constant ulong GGML_IQ4_XS_BLOCK_BYTES = 136ul;
static constant uint GGML_IQ4_NL_BLOCK_ELEMS = 32u;
static constant ulong GGML_IQ4_NL_BLOCK_BYTES = 18ul;
static constant ulong GGML_IQ3_S_BLOCK_BYTES = 110ul;
static constant uint GGML_Q2_0_BLOCK_ELEMS = 64u;
static constant ulong GGML_Q2_0_BLOCK_BYTES = 18ul;

static constant char GGML_DEQ_KVALUES_IQ4_NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Packed `iq3s_grid` (512 x ushort = 1 KiB): each entry holds 4 odd nibbles
// `{1, 3, 5, 7, 9, 11, 13, 15}` in little-endian element order `j = 0..3`:
// `grid[j] = (GGML_DEQ_IQ3_S_GRID[idx] >> (4u * j)) & 0x0Fu`.
static constant ushort GGML_DEQ_IQ3_S_GRID[512] = {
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

struct GgmlDequantParams {
    uint byte_offset_lo;
    uint byte_offset_hi;
    uint n_panel;
    uint k;
    uint start_row;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};

GGML_DEQ_INLINE ulong ggml_deq_byte_offset(uint lo, uint hi) {
    return (ulong(hi) << 32ul) | ulong(lo);
}

GGML_DEQ_INLINE float ggml_deq_load_f16(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

GGML_DEQ_INLINE uchar2 ggml_deq_scale_min_k4(uint j, device const uchar* q) {
    if (j < 4u) {
        return uchar2(uchar(q[j] & 63u), uchar(q[j + 4u] & 63u));
    }
    return uchar2(
        uchar((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6u) << 4u)),
        uchar((q[j + 4u] >> 4u) | ((q[j] >> 6u) << 4u))
    );
}

/// Dequantize a `Q8_0` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 32, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `32 * 64 * 2 B = 4,096 B` (`4.00 KiB`).
kernel void ggml_q8_0_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint blk_k = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || blk_k * GGML_Q8_0_BLOCK_ELEMS >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_blocks_k = ulong(k >> 5u);
    const ulong row_bytes = num_blocks_k * GGML_Q8_0_BLOCK_BYTES;

    alignas(16) threadgroup half tile[32u * 64u];

    const uint c = lane & 63u;
    const uint half_blk = lane >> 6u;
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(blk_k) * GGML_Q8_0_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    device const char* qs = reinterpret_cast<device const char*>(blk_ptr + 2ul + ulong(half_blk) * 16ul);

    threadgroup half* dst = tile + ulong(half_blk * 16u) * 64ul + ulong(c);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        dst[i * 64u] = half(d * float(qs[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(blk_k) * 32ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    out4[0u * 128u + lane] = src4[0u * 128u + lane];
    out4[1u * 128u + lane] = src4[1u * 128u + lane];
}

/// Dequantize a `Q5_K` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 64, 1)` (`4` K-pairs per `256`-element super-block),
/// threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
kernel void ggml_q5_k_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint pair_idx = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || pair_idx * 64u >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb_k = ulong(k >> 8u);
    const ulong row_bytes = num_sb_k * GGML_Q5_K_BLOCK_BYTES;

    const uint sb = pair_idx >> 2u;
    const uint p = pair_idx & 3u;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u; // 0: low nibble (is = 2*p), 1: high nibble (is = 2*p + 1)
    const uint is = p * 2u + sub;
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(sb) * GGML_Q5_K_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    const float dmin = ggml_deq_load_f16(blk_ptr + 2ul);
    const uchar2 sc_m = ggml_deq_scale_min_k4(is, blk_ptr + 4ul);
    const float dl = d * float(sc_m.x);
    const float ml = dmin * float(sc_m.y);
    const uchar qh_mask = uchar(1u << is);

    device const uchar* qh = blk_ptr + 16ul;
    device const uchar* qs = blk_ptr + 48ul + ulong(p) * 32ul;

    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    if (sub == 0u) {
        #pragma unroll
        for (uint l = 0u; l < 32u; ++l) {
            const uint q5 = uint(qs[l] & 0x0Fu) + ((qh[l] & qh_mask) != 0u ? 16u : 0u);
            dst[l * 64u] = half(fma(dl, float(q5), -ml));
        }
    } else {
        #pragma unroll
        for (uint l = 0u; l < 32u; ++l) {
            const uint q5 = uint(qs[l] >> 4u) + ((qh[l] & qh_mask) != 0u ? 16u : 0u);
            dst[l * 64u] = half(fma(dl, float(q5), -ml));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(pair_idx) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

/// Dequantize a `Q6_K` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 64, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
kernel void ggml_q6_k_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint pair_idx = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || pair_idx * 64u >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb_k = ulong(k >> 8u);
    const ulong row_bytes = num_sb_k * GGML_Q6_K_BLOCK_BYTES;

    const uint sb = pair_idx >> 2u;
    const uint p = pair_idx & 3u;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u;
    const uint s = p * 2u + sub; // 0..7 sub-block of 32 weights
    const uint h = s >> 2u;      // 0..1 128-element half
    const uint q = s & 3u;       // 0..3 quarter within 128-element half
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(sb) * GGML_Q6_K_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr + 208ul);
    const float sc0 = float(*reinterpret_cast<device const char*>(blk_ptr + 192ul + ulong(h * 8u + q * 2u)));
    const float sc1 = float(*reinterpret_cast<device const char*>(blk_ptr + 192ul + ulong(h * 8u + q * 2u + 1u)));
    const float d0 = d * sc0;
    const float d1 = d * sc1;

    device const uchar* ql = blk_ptr + ulong(h * 64u + (q & 1u) * 32u);
    device const uchar* qh = blk_ptr + 128ul + ulong(h * 32u);
    const uint qh_shift = q * 2u;
    const bool is_hi = (q >> 1u) != 0u;

    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    #pragma unroll
    for (uint l = 0u; l < 16u; ++l) {
        const uint lo4 = is_hi ? uint(ql[l] >> 4u) : uint(ql[l] & 0x0Fu);
        const uint hi2 = (uint(qh[l]) >> qh_shift) & 3u;
        const int q6 = int(lo4 | (hi2 << 4u)) - 32;
        dst[l * 64u] = half(d0 * float(q6));
    }
    #pragma unroll
    for (uint l = 16u; l < 32u; ++l) {
        const uint lo4 = is_hi ? uint(ql[l] >> 4u) : uint(ql[l] & 0x0Fu);
        const uint hi2 = (uint(qh[l]) >> qh_shift) & 3u;
        const int q6 = int(lo4 | (hi2 << 4u)) - 32;
        dst[l * 64u] = half(d1 * float(q6));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(pair_idx) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

/// Dequantize a `Q4_K` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 64, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
kernel void ggml_q4_k_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint pair_idx = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || pair_idx * 64u >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb_k = ulong(k >> 8u);
    const ulong row_bytes = num_sb_k * GGML_Q4_K_BLOCK_BYTES;

    const uint sb = pair_idx >> 2u;
    const uint p = pair_idx & 3u;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u;
    const uint is = p * 2u + sub;
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(sb) * GGML_Q4_K_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    const float dmin = ggml_deq_load_f16(blk_ptr + 2ul);
    const uchar2 sc_m = ggml_deq_scale_min_k4(is, blk_ptr + 4ul);
    const float dl = d * float(sc_m.x);
    const float ml = dmin * float(sc_m.y);

    device const uchar* qs = blk_ptr + 16ul + ulong(p) * 32ul;
    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    if (sub == 0u) {
        #pragma unroll
        for (uint l = 0u; l < 32u; ++l) {
            dst[l * 64u] = half(fma(dl, float(qs[l] & 0x0Fu), -ml));
        }
    } else {
        #pragma unroll
        for (uint l = 0u; l < 32u; ++l) {
            dst[l * 64u] = half(fma(dl, float(qs[l] >> 4u), -ml));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(pair_idx) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

/// Dequantize an `IQ4_XS` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 64, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
kernel void ggml_iq4_xs_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint pair_idx = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || pair_idx * 64u >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb_k = ulong(k >> 8u);
    const ulong row_bytes = num_sb_k * GGML_IQ4_XS_BLOCK_BYTES;

    const uint sb = pair_idx >> 2u;
    const uint p = pair_idx & 3u;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u;
    const uint ib = p * 2u + sub;
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(sb) * GGML_IQ4_XS_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    const ushort scales_h = *reinterpret_cast<device const ushort*>(blk_ptr + 2ul);
    const uchar sc_l_byte = blk_ptr[4ul + ulong(ib >> 1u)];
    const uint ls = ((uint(sc_l_byte) >> (4u * (ib & 1u))) & 0x0Fu)
        | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
    const float dl = d * float(int(ls) - 32);

    device const uchar* qs = blk_ptr + 8ul + ulong(ib) * 16ul;
    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const uchar b = qs[j];
        dst[j * 64u] = half(dl * float(GGML_DEQ_KVALUES_IQ4_NL[b & 0x0Fu]));
        dst[(j + 16u) * 64u] = half(dl * float(GGML_DEQ_KVALUES_IQ4_NL[b >> 4u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(pair_idx) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

/// Dequantize an `IQ4_NL` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 32, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `32 * 64 * 2 B = 4,096 B` (`4.00 KiB`).
kernel void ggml_iq4_nl_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint blk_k = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || blk_k * GGML_IQ4_NL_BLOCK_ELEMS >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_blocks_k = ulong(k >> 5u);
    const ulong row_bytes = num_blocks_k * GGML_IQ4_NL_BLOCK_BYTES;

    alignas(16) threadgroup half tile[32u * 64u];

    const uint c = lane & 63u;
    const uint half_blk = lane >> 6u; // 0: low nibbles 0..15, 1: high nibbles 16..31
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(blk_k) * GGML_IQ4_NL_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    device const uchar* qs = blk_ptr + 2ul;

    threadgroup half* dst = tile + ulong(half_blk * 16u) * 64ul + ulong(c);
    if (half_blk == 0u) {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            dst[j * 64u] = half(d * float(GGML_DEQ_KVALUES_IQ4_NL[qs[j] & 0x0Fu]));
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            dst[j * 64u] = half(d * float(GGML_DEQ_KVALUES_IQ4_NL[qs[j] >> 4u]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(blk_k) * 32ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    out4[0u * 128u + lane] = src4[0u * 128u + lane];
    out4[1u * 128u + lane] = src4[1u * 128u + lane];
}

/// Dequantize an `IQ3_S` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 64, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
kernel void ggml_iq3_s_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint pair_idx = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || pair_idx * 64u >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb_k = ulong(k >> 8u);
    const ulong row_bytes = num_sb_k * GGML_IQ3_S_BLOCK_BYTES;

    const uint sb = pair_idx >> 2u;
    const uint p = pair_idx & 3u;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u;
    const uint ib32 = p * 2u + sub;
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(sb) * GGML_IQ3_S_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    const uchar sc_byte = blk_ptr[106ul + ulong(ib32 >> 1u)];
    const uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_byte & 0x0Fu) : uint(sc_byte >> 4u);
    const float db = d * float(1u + 2u * sc4);
    const uchar qh_b = blk_ptr[66ul + ulong(ib32)];
    device const uchar* qs_sub = blk_ptr + 2ul + ulong(ib32) * 8ul;
    device const uchar* signs_sub = blk_ptr + 74ul + ulong(ib32) * 4ul;

    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        const uint idx = uint(qs_sub[q]) | (((uint(qh_b) >> q) & 1u) << 8u);
        const ushort g = GGML_DEQ_IQ3_S_GRID[idx];
        const uchar sbyte = signs_sub[q >> 1u];
        const uint s_shift = (q & 1u) * 4u;
        const uint base_k = q * 4u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float val = float((g >> (4u * j)) & 0x0Fu);
            const float sgn = (((sbyte >> (s_shift + j)) & 1u) != 0u) ? -1.0f : 1.0f;
            dst[(base_k + j) * 64u] = half(db * val * sgn);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(pair_idx) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

/// Dequantize a `Q2_0` output-column panel `[start_row .. start_row + n_panel, k]`
/// into column-tiled `[n_panel / 64, k, 64]` FP16 consumed by `f16_matmul_mma_tiled`.
///
/// Grid: `(n_panel / 64, k / 64, 1)` (`1` 64-elem block per `grid.y`),
/// threadgroup: `128` threads (`4` simdgroups).
/// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
kernel void ggml_q2_0_dequant_f16_tiled(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint blk_k = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || blk_k * GGML_Q2_0_BLOCK_ELEMS >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_blocks_k = ulong(k >> 6u);
    const ulong row_bytes = num_blocks_k * GGML_Q2_0_BLOCK_BYTES;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u; // 0: elems 0..31 (qs[0..8]), 1: elems 32..63 (qs[8..16])
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(blk_k) * GGML_Q2_0_BLOCK_BYTES;

    const float d = ggml_deq_load_f16(blk_ptr);
    device const uchar* qs = blk_ptr + 2ul + ulong(sub) * 8ul;
    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        const uchar v = qs[b];
        const uint base_k = b * 4u;
        dst[(base_k + 0u) * 64u] = half(float(int((v >> 0u) & 3u) - 1) * d);
        dst[(base_k + 1u) * 64u] = half(float(int((v >> 2u) & 3u) - 1) * d);
        dst[(base_k + 2u) * 64u] = half(float(int((v >> 4u) & 3u) - 1) * d);
        dst[(base_k + 3u) * 64u] = half(float(int((v >> 6u) & 3u) - 1) * d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(blk_k) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

// ===========================================================================
// 9-16. Low-Bit 256-Elem Super-Block Dequantization (`IQ3_XXS`, `IQ2_S`,
//       `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`)
// Grid: `(n_panel / 64, k / 64, 1)`, threadgroup: `128` threads (`4` simdgroups).
// Static TG SRAM: `64 * 64 * 2 B = 8,192 B` (`8.00 KiB`).
// ===========================================================================

template <uint FMT>
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl(
    device const uchar* weights [[buffer(0)]],
    device half* out_tiled [[buffer(1)]],
    constant GgmlDequantParams& params [[buffer(2)]],
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint n_panel = params.n_panel;
    const uint k = params.k;
    const uint col_tile = grid.x;
    const uint pair_idx = grid.y;
    const uint lane = tid.x;

    if (col_tile * 64u >= n_panel || pair_idx * 64u >= k) {
        return;
    }

    const ulong base_off = ggml_deq_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong num_sb_k = ulong(k >> 8u);
    const ulong blk_bytes = ggml_sb256_lowbit_block_bytes<FMT>();
    const ulong row_bytes = num_sb_k * blk_bytes;

    const uint sb = pair_idx >> 2u;
    const uint p = pair_idx & 3u;

    alignas(16) threadgroup half tile[64u * 64u];

    const uint c = lane & 63u;
    const uint sub = lane >> 6u;
    const uint ib32 = p * 2u + sub;
    const ulong global_row = ulong(params.start_row) + ulong(col_tile) * 64ul + ulong(c);
    device const uchar* blk_ptr =
        weights + base_off + global_row * row_bytes + ulong(sb) * blk_bytes;

    const GgmlSb256LowbitHeader hdr = ggml_sb256_lowbit_load_sb_header<FMT>(blk_ptr);
    threadgroup half* dst = tile + ulong(sub * 32u) * 64ul + ulong(c);
    #pragma unroll
    for (uint g16 = 0u; g16 < 2u; ++g16) {
        const uint sub16 = ib32 * 2u + g16;
        float4 w4[4];
        ggml_sb256_lowbit_decode_sub16_hdr<FMT>(blk_ptr, hdr, sub16, w4);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint base_k = g16 * 16u + u * 4u;
            dst[(base_k + 0u) * 64u] = half(w4[u].x);
            dst[(base_k + 1u) * 64u] = half(w4[u].y);
            dst[(base_k + 2u) * 64u] = half(w4[u].z);
            dst[(base_k + 3u) * 64u] = half(w4[u].w);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 = reinterpret_cast<device uint4*>(
        out_tiled + (ulong(col_tile) * ulong(k) + ulong(pair_idx) * 64ul) * 64ul
    );
    const threadgroup uint4* src4 = reinterpret_cast<const threadgroup uint4*>(tile);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

template [[host_name("ggml_iq3_xxs_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_IQ3_XXS>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_iq2_s_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_IQ2_S>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_iq2_xs_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_IQ2_XS>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_iq2_xxs_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_IQ2_XXS>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_iq1_m_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_IQ1_M>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_iq1_s_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_IQ1_S>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_q2_k_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_Q2_K>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);

template [[host_name("ggml_q3_k_dequant_f16_tiled")]]
kernel void ggml_sb256_lowbit_dequant_f16_tiled_impl<GGML_SB256_LOWBIT_Q3_K>(
    device const uchar*, device half*, constant GgmlDequantParams&, uint3, uint3);
