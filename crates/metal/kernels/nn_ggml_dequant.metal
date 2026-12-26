// GGML dense block dequantization kernels (`Q8_0`, `Q5_K`) writing column-tiled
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

using namespace metal;

#define GGML_DEQ_INLINE inline __attribute__((always_inline))

static constant uint GGML_Q8_0_BLOCK_ELEMS = 32u;
static constant ulong GGML_Q8_0_BLOCK_BYTES = 34ul;

static constant ulong GGML_Q5_K_BLOCK_BYTES = 176ul;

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
