// GGML dense linear projection and embedding gather kernels (`Q8_0`, `Q5_K`).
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
/// Grid: `(ceil(out_features / 4), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Each simdgroup computes one output column with 4 lanes per 32-weight block
/// (8 weights/lane = 256 weights/warp step).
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
    const uint col_local = grid.x * 4u + sgi;
    if (row >= params.rows || col_local >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_blocks = k >> 5u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_blocks) * GGML_Q8_0_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(col_local);
    device const uchar* w_row = weights + base_off + global_col * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint blk_in_step = slid >> 2u;   // 0..7
    const uint elem_off = (slid & 3u) * 8u; // 0, 8, 16, 24

    float acc = 0.0f;
    for (uint b = blk_in_step; b < num_blocks; b += 8u) {
        device const uchar* blk_ptr = w_row + ulong(b) * GGML_Q8_0_BLOCK_BYTES;
        const float d = ggml_lin_load_f16(blk_ptr);
        device const char* q = reinterpret_cast<device const char*>(blk_ptr + 2ul + ulong(elem_off));
        device const float* xp = x_row + ulong(b) * 32ul + ulong(elem_off);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);

        float dot = 0.0f;
        dot = fma(float(q[0]), x0.x, dot);
        dot = fma(float(q[1]), x0.y, dot);
        dot = fma(float(q[2]), x0.z, dot);
        dot = fma(float(q[3]), x0.w, dot);
        dot = fma(float(q[4]), x1.x, dot);
        dot = fma(float(q[5]), x1.y, dot);
        dot = fma(float(q[6]), x1.z, dot);
        dot = fma(float(q[7]), x1.w, dot);
        acc = fma(d, dot, acc);
    }

    const float sum = simd_sum(acc);
    if (slid == 0u) {
        const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
        out[ulong(row) * out_stride + ulong(col_local)] = sum;
    }
}

/// `Q5_K` decode GEMV (`M = 1`, supports arbitrary `rows` via `grid.y`).
/// Grid: `(ceil(out_features / 4), rows, 1)`, threadgroup: `128` threads (`4` simdgroups).
/// Each simdgroup maps all 32 lanes 1:1 across the 8 sub-blocks x 4 octets
/// of every 256-weight `Q5_K` super-block (100% warp utilization).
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
    const uint col_local = grid.x * 4u + sgi;
    if (row >= params.rows || col_local >= params.out_features) {
        return;
    }

    const uint k = params.in_features;
    const uint num_sb = k >> 8u;
    const ulong base_off = ggml_lin_byte_offset(params.byte_offset_lo, params.byte_offset_hi);
    const ulong row_bytes = ulong(num_sb) * GGML_Q5_K_BLOCK_BYTES;
    const ulong global_col = ulong(params.start_row) + ulong(col_local);
    device const uchar* w_row = weights + base_off + global_col * row_bytes;
    device const float* x_row = x + ulong(row) * ulong(k);

    const uint is = slid >> 2u;             // 0..7 sub-block of 32 weights
    const uint p = is >> 1u;                // 0..3 pair of 64 weights
    const uint is_hi = is & 1u;             // 0 = low nibble, 1 = high nibble
    const uint l0 = (slid & 3u) * 8u;       // 0, 8, 16, 24 within 32-weight sub-block
    const uchar qh_mask = uchar(1u << is);

    float acc = 0.0f;
    for (uint sb = 0u; sb < num_sb; ++sb) {
        device const uchar* blk_ptr = w_row + ulong(sb) * GGML_Q5_K_BLOCK_BYTES;
        const float d = ggml_lin_load_f16(blk_ptr);
        const float dmin = ggml_lin_load_f16(blk_ptr + 2ul);
        const uchar2 sc_m = ggml_lin_scale_min_k4(is, blk_ptr + 4ul);
        const float dl = d * float(sc_m.x);
        const float ml = dmin * float(sc_m.y);

        device const uchar* qh = blk_ptr + 16ul + ulong(l0);
        device const uchar* qs = blk_ptr + 48ul + ulong(p) * 32ul + ulong(l0);
        device const float* xp = x_row + ulong(sb) * 256ul + ulong(is) * 32ul + ulong(l0);
        const float4 x0 = *reinterpret_cast<device const float4*>(xp);
        const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);

        float dot = 0.0f;
        if (is_hi == 0u) {
            dot = fma(float(uint(qs[0] & 0x0Fu) + ((qh[0] & qh_mask) != 0u ? 16u : 0u)), x0.x, dot);
            dot = fma(float(uint(qs[1] & 0x0Fu) + ((qh[1] & qh_mask) != 0u ? 16u : 0u)), x0.y, dot);
            dot = fma(float(uint(qs[2] & 0x0Fu) + ((qh[2] & qh_mask) != 0u ? 16u : 0u)), x0.z, dot);
            dot = fma(float(uint(qs[3] & 0x0Fu) + ((qh[3] & qh_mask) != 0u ? 16u : 0u)), x0.w, dot);
            dot = fma(float(uint(qs[4] & 0x0Fu) + ((qh[4] & qh_mask) != 0u ? 16u : 0u)), x1.x, dot);
            dot = fma(float(uint(qs[5] & 0x0Fu) + ((qh[5] & qh_mask) != 0u ? 16u : 0u)), x1.y, dot);
            dot = fma(float(uint(qs[6] & 0x0Fu) + ((qh[6] & qh_mask) != 0u ? 16u : 0u)), x1.z, dot);
            dot = fma(float(uint(qs[7] & 0x0Fu) + ((qh[7] & qh_mask) != 0u ? 16u : 0u)), x1.w, dot);
        } else {
            dot = fma(float(uint(qs[0] >> 4u) + ((qh[0] & qh_mask) != 0u ? 16u : 0u)), x0.x, dot);
            dot = fma(float(uint(qs[1] >> 4u) + ((qh[1] & qh_mask) != 0u ? 16u : 0u)), x0.y, dot);
            dot = fma(float(uint(qs[2] >> 4u) + ((qh[2] & qh_mask) != 0u ? 16u : 0u)), x0.z, dot);
            dot = fma(float(uint(qs[3] >> 4u) + ((qh[3] & qh_mask) != 0u ? 16u : 0u)), x0.w, dot);
            dot = fma(float(uint(qs[4] >> 4u) + ((qh[4] & qh_mask) != 0u ? 16u : 0u)), x1.x, dot);
            dot = fma(float(uint(qs[5] >> 4u) + ((qh[5] & qh_mask) != 0u ? 16u : 0u)), x1.y, dot);
            dot = fma(float(uint(qs[6] >> 4u) + ((qh[6] & qh_mask) != 0u ? 16u : 0u)), x1.z, dot);
            dot = fma(float(uint(qs[7] >> 4u) + ((qh[7] & qh_mask) != 0u ? 16u : 0u)), x1.w, dot);
        }
        const float4 sx = x0 + x1;
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        acc = fma(dl, dot, fma(-ml, sum_x, acc));
    }

    const float sum = simd_sum(acc);
    if (slid == 0u) {
        const ulong out_stride = ulong((params.out_stride == 0u) ? params.out_features : params.out_stride);
        out[ulong(row) * out_stride + ulong(col_local)] = sum;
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
