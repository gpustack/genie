// Drafter kernels: the FP8 blockwise projection, the bfloat16 projection, the
// two stages of the draft convolution, the draft attention, and the candidate
// selector.
//
// The drafter checkpoint is a mixed one. Its quantized linears are FP8 E4M3
// with float32 block scales stored as `weight_scale_inv`; everything else is
// bfloat16. Both representations are read as published. Nothing here is
// re-quantized to fit an existing kernel, and neither projection delegates to
// the other.
//
// # The reconstruction is a multiply
//
// FP8 E4M3 weights are paired with a block scale stored under `<weight>_scale_inv`
// and dequantized as `weight.float() * scale`, repeat-interleaved to the
// weight's block size. The name ends in `_inv` but the value is not a factor to
// invert — it is already the reciprocal the multiply needs. Taking a second
// reciprocal would be wrong in a way that still produces finite numbers, so
// `dflash_e4m3_to_f32` reproduces the host decoder exactly rather than
// approximating it.
//
// # Geometry is passed, not divided out
//
// The block edges come from the checkpoint's `weight_block_size` and the scale
// grid is `ceil(dim / block)` per dimension. A shape whose edge is not a whole
// number of blocks still has a full trailing tile. Stopping each tile's inner
// loop at the real dimension trims the trailing tile cleanly and reads the
// exact same elements. Only a shape that cannot be tiled at all is refused, and that
// refusal is on the host.

#include <metal_stdlib>

using namespace metal;

// The pinned decode, written out rather than approximated.
//
// E4M3FN is one sign bit, a four-bit exponent biased by seven and three
// mantissa bits, with no infinities and one reserved NaN code. Every finite
// code is exactly representable in f32, so this is an exact widening: the
// subnormal branch multiplies a multiple of 1/8 by 2^-6, the normal branch
// multiplies `1 + m/8` by a power of two, and both products are exact because
// scaling by a power of two only moves the exponent.
// Exact 256-entry IEEE-754 float32 bit LUT for E4M3FN decode (0-ULP bit-exact
// for signed zero, subnormals, normals, and the two reserved NaN codes).
constant uint DFLASH_E4M3_BITS[256] = {
    0x00000000u, 0x3B000000u, 0x3B800000u, 0x3BC00000u, 0x3C000000u, 0x3C200000u, 0x3C400000u, 0x3C600000u,
    0x3C800000u, 0x3C900000u, 0x3CA00000u, 0x3CB00000u, 0x3CC00000u, 0x3CD00000u, 0x3CE00000u, 0x3CF00000u,
    0x3D000000u, 0x3D100000u, 0x3D200000u, 0x3D300000u, 0x3D400000u, 0x3D500000u, 0x3D600000u, 0x3D700000u,
    0x3D800000u, 0x3D900000u, 0x3DA00000u, 0x3DB00000u, 0x3DC00000u, 0x3DD00000u, 0x3DE00000u, 0x3DF00000u,
    0x3E000000u, 0x3E100000u, 0x3E200000u, 0x3E300000u, 0x3E400000u, 0x3E500000u, 0x3E600000u, 0x3E700000u,
    0x3E800000u, 0x3E900000u, 0x3EA00000u, 0x3EB00000u, 0x3EC00000u, 0x3ED00000u, 0x3EE00000u, 0x3EF00000u,
    0x3F000000u, 0x3F100000u, 0x3F200000u, 0x3F300000u, 0x3F400000u, 0x3F500000u, 0x3F600000u, 0x3F700000u,
    0x3F800000u, 0x3F900000u, 0x3FA00000u, 0x3FB00000u, 0x3FC00000u, 0x3FD00000u, 0x3FE00000u, 0x3FF00000u,
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
    0x40800000u, 0x40900000u, 0x40A00000u, 0x40B00000u, 0x40C00000u, 0x40D00000u, 0x40E00000u, 0x40F00000u,
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
    0x41800000u, 0x41900000u, 0x41A00000u, 0x41B00000u, 0x41C00000u, 0x41D00000u, 0x41E00000u, 0x41F00000u,
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
    0x42800000u, 0x42900000u, 0x42A00000u, 0x42B00000u, 0x42C00000u, 0x42D00000u, 0x42E00000u, 0x42F00000u,
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
    0x43800000u, 0x43900000u, 0x43A00000u, 0x43B00000u, 0x43C00000u, 0x43D00000u, 0x43E00000u, 0x7FC00000u,
    0x80000000u, 0xBB000000u, 0xBB800000u, 0xBBC00000u, 0xBC000000u, 0xBC200000u, 0xBC400000u, 0xBC600000u,
    0xBC800000u, 0xBC900000u, 0xBCA00000u, 0xBCB00000u, 0xBCC00000u, 0xBCD00000u, 0xBCE00000u, 0xBCF00000u,
    0xBD000000u, 0xBD100000u, 0xBD200000u, 0xBD300000u, 0xBD400000u, 0xBD500000u, 0xBD600000u, 0xBD700000u,
    0xBD800000u, 0xBD900000u, 0xBDA00000u, 0xBDB00000u, 0xBDC00000u, 0xBDD00000u, 0xBDE00000u, 0xBDF00000u,
    0xBE000000u, 0xBE100000u, 0xBE200000u, 0xBE300000u, 0xBE400000u, 0xBE500000u, 0xBE600000u, 0xBE700000u,
    0xBE800000u, 0xBE900000u, 0xBEA00000u, 0xBEB00000u, 0xBEC00000u, 0xBED00000u, 0xBEE00000u, 0xBEF00000u,
    0xBF000000u, 0xBF100000u, 0xBF200000u, 0xBF300000u, 0xBF400000u, 0xBF500000u, 0xBF600000u, 0xBF700000u,
    0xBF800000u, 0xBF900000u, 0xBFA00000u, 0xBFB00000u, 0xBFC00000u, 0xBFD00000u, 0xBFE00000u, 0xBFF00000u,
    0xC0000000u, 0xC0100000u, 0xC0200000u, 0xC0300000u, 0xC0400000u, 0xC0500000u, 0xC0600000u, 0xC0700000u,
    0xC0800000u, 0xC0900000u, 0xC0A00000u, 0xC0B00000u, 0xC0C00000u, 0xC0D00000u, 0xC0E00000u, 0xC0F00000u,
    0xC1000000u, 0xC1100000u, 0xC1200000u, 0xC1300000u, 0xC1400000u, 0xC1500000u, 0xC1600000u, 0xC1700000u,
    0xC1800000u, 0xC1900000u, 0xC1A00000u, 0xC1B00000u, 0xC1C00000u, 0xC1D00000u, 0xC1E00000u, 0xC1F00000u,
    0xC2000000u, 0xC2100000u, 0xC2200000u, 0xC2300000u, 0xC2400000u, 0xC2500000u, 0xC2600000u, 0xC2700000u,
    0xC2800000u, 0xC2900000u, 0xC2A00000u, 0xC2B00000u, 0xC2C00000u, 0xC2D00000u, 0xC2E00000u, 0xC2F00000u,
    0xC3000000u, 0xC3100000u, 0xC3200000u, 0xC3300000u, 0xC3400000u, 0xC3500000u, 0xC3600000u, 0xC3700000u,
    0xC3800000u, 0xC3900000u, 0xC3A00000u, 0xC3B00000u, 0xC3C00000u, 0xC3D00000u, 0xC3E00000u, 0xFFC00000u,
};

inline float dflash_e4m3_to_f32(uchar byte) {
    return as_type<float>(DFLASH_E4M3_BITS[byte]);
}

inline float dflash_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort dflash_f32_to_bf16_rne(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | (((bits & 0x007FFFFFu) != 0u) ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

// The FP8 blockwise projection: out = x @ dequant(weight)^T.
//
// `weight` is `[out, in]` with one byte per element, exactly as the checkpoint
// stores it. `scales` is the `[scale_rows, scale_cols]` float32 block grid, and
// `grid` is `[scale_cols, block_rows, block_cols, out_stride]`.
//
// Four simdgroups per threadgroup (`128` lanes), one simdgroup per output
// feature, tiling up to eight activation rows simultaneously in registers so
// each weight row is read once with coalesced warp-wide `uchar4` loads across a
// whole draft block.
constant uint DFLASH_MATMUL_SIMDGROUPS = 4;
constant uint DFLASH_MATMUL_ROW_TILE = 8;
// 8x8 FP32 simdgroup_matrix fast path for multi-row drafter projections
// (`rows >= 4`, `out_features >= 32`, `in_features % 32 == 0`, and for FP8
// `block_cols % 32 == 0`): 8 simdgroups (`256` threads) cover `NT = 4` (32
// output cols) x 8 activation rows per threadgroup (`8 KiB` TG scratch),
// cutting activation L2 reads by 8x while preserving exact FP32 accuracy.
constant uint DFLASH_MMA_NT = 4;
constant uint DFLASH_MMA_SK = 8;
constant uint DFLASH_MMA_COLS = 8u * DFLASH_MMA_NT;

kernel void f8e4m3_block_matmul(device const float* x [[buffer(0)]],       // [rows, in]
                               device const uchar* weight [[buffer(1)]],   // [out, in]
                               device const float* scales [[buffer(2)]],    // [scale_rows, scale_cols]
                               device float* out [[buffer(3)]],             // [rows, out_stride]
                               constant uint4& dims [[buffer(4)]],          // (rows, out, in, scale_rows)
                               constant uint4& grid [[buffer(5)]],          // (scale_cols, block_rows, block_cols, out_stride)
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint scale_rows = dims.w;
    uint scale_cols = grid.x;
    uint block_rows = grid.y;
    uint block_cols = grid.z;
    uint out_stride = grid.w != 0u ? grid.w : out_features;

    uint sg = lane / 32u;
    uint l = lane % 32u;
    uint r0 = group.y * DFLASH_MATMUL_ROW_TILE;
    if (r0 >= rows) {
        return;
    }

    threadgroup float shared_part[DFLASH_MMA_SK * DFLASH_MMA_NT * 64u];

    bool use_mma = (rows >= 4u) && (out_features >= DFLASH_MMA_COLS)
        && ((in_features & 31u) == 0u) && ((block_cols & 31u) == 0u);
    if (use_mma) {
        uint n0 = group.x * DFLASH_MMA_COLS;
        if (n0 >= out_features) {
            return;
        }
        const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
        const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);

        device const uchar* wptr[DFLASH_MMA_NT];
        uint sbase[DFLASH_MMA_NT];
        #pragma unroll
        for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
            uint nr = min(n0 + 8u * t + fm, out_features - 1u);
            wptr[t] = weight + ulong(nr) * ulong(in_features) + ulong(4u * fn);
            sbase[t] = min(nr / block_rows, scale_rows - 1u) * scale_cols;
        }
        device const float* x0 = x + ulong(min(r0 + fn, rows - 1u)) * ulong(in_features) + ulong(4u * fm);
        device const float* x1 = x + ulong(min(r0 + fn + 1u, rows - 1u)) * ulong(in_features) + ulong(4u * fm);

        float2 acc[DFLASH_MMA_NT];
        #pragma unroll
        for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
            acc[t] = float2(0.0f);
        }

        uint tiles = (in_features + block_cols - 1u) / block_cols;
        uint max_scale_index = scale_rows * scale_cols - 1u;
        for (uint tile = sg; tile < tiles; tile += DFLASH_MMA_SK) {
            simdgroup_matrix<float, 8, 8> P[DFLASH_MMA_NT];
            #pragma unroll
            for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
                P[t] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
            uint k_begin = tile * block_cols;
            uint k_end = min(k_begin + block_cols, in_features);
            for (uint k0 = k_begin; k0 < k_end; k0 += 32u) {
                float4 xa = *reinterpret_cast<const device float4*>(x0 + ulong(k0));
                float4 xb = *reinterpret_cast<const device float4*>(x1 + ulong(k0));
                simdgroup_matrix<float, 8, 8> b0, b1, b2, b3;
                reinterpret_cast<thread float2&>(b0.thread_elements()) = float2(xa.x, xb.x);
                reinterpret_cast<thread float2&>(b1.thread_elements()) = float2(xa.y, xb.y);
                reinterpret_cast<thread float2&>(b2.thread_elements()) = float2(xa.z, xb.z);
                reinterpret_cast<thread float2&>(b3.thread_elements()) = float2(xa.w, xb.w);
                #pragma unroll
                for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
                    device const uchar* wp = wptr[t] + ulong(k0);
                    uchar4 w0 = *reinterpret_cast<const device uchar4*>(wp);
                    uchar4 w1 = *reinterpret_cast<const device uchar4*>(wp + 4u);
                    simdgroup_matrix<float, 8, 8> a0, a1, a2, a3;
                    reinterpret_cast<thread float2&>(a0.thread_elements()) =
                        float2(dflash_e4m3_to_f32(w0.x), dflash_e4m3_to_f32(w1.x));
                    reinterpret_cast<thread float2&>(a1.thread_elements()) =
                        float2(dflash_e4m3_to_f32(w0.y), dflash_e4m3_to_f32(w1.y));
                    reinterpret_cast<thread float2&>(a2.thread_elements()) =
                        float2(dflash_e4m3_to_f32(w0.z), dflash_e4m3_to_f32(w1.z));
                    reinterpret_cast<thread float2&>(a3.thread_elements()) =
                        float2(dflash_e4m3_to_f32(w0.w), dflash_e4m3_to_f32(w1.w));
                    simdgroup_multiply_accumulate(P[t], a0, b0, P[t]);
                    simdgroup_multiply_accumulate(P[t], a1, b1, P[t]);
                    simdgroup_multiply_accumulate(P[t], a2, b2, P[t]);
                    simdgroup_multiply_accumulate(P[t], a3, b3, P[t]);
                }
            }
            #pragma unroll
            for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
                float sc = scales[min(sbase[t] + tile, max_scale_index)];
                float2 p = reinterpret_cast<thread float2&>(P[t].thread_elements());
                acc[t] = fma(float2(sc), p, acc[t]);
            }
        }

        const uint tg_base = sg * (DFLASH_MMA_NT * 64u);
        #pragma unroll
        for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
            const uint c_local = 8u * t + fm;
            shared_part[tg_base + fn * DFLASH_MMA_COLS + c_local] = acc[t].x;
            shared_part[tg_base + (fn + 1u) * DFLASH_MMA_COLS + c_local] = acc[t].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < DFLASH_MMA_NT * 64u; i += DFLASH_MMA_SK * 32u) {
            float v = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < DFLASH_MMA_SK; ++q) {
                v += shared_part[q * (DFLASH_MMA_NT * 64u) + i];
            }
            uint row = r0 + i / DFLASH_MMA_COLS;
            uint n = n0 + i % DFLASH_MMA_COLS;
            if (row < rows && n < out_features) {
                out[ulong(row) * out_stride + ulong(n)] = v;
            }
        }
        return;
    }

    uint n0 = group.x * DFLASH_MATMUL_SIMDGROUPS;
    uint n = n0 + sg;
    if (n0 >= out_features) {
        return;
    }

    uint tile_rows = min(rows - r0, DFLASH_MATMUL_ROW_TILE);
    uint tiles = (in_features + block_cols - 1u) / block_cols;
    bool in_vec4 = (in_features & 3u) == 0u;
    uint max_scale_index = scale_rows * scale_cols - 1u;

    // Fast path for full 4-output x 8-activation tiles (DFlash2 draft blocks):
    // 4-way split-K across the threadgroup's 4 simdgroups, each folding all 4
    // output rows against one shared read of the 8 activation rows (4x less
    // L1/L2 activation traffic than 1 output row per simdgroup).
    if (tile_rows == 8u && in_vec4 && ((block_cols & 3u) == 0u) && (n0 + 3u) < out_features) {
        device const uchar4* wvec0 = reinterpret_cast<device const uchar4*>(weight + ulong(n0 + 0u) * in_features);
        device const uchar4* wvec1 = reinterpret_cast<device const uchar4*>(weight + ulong(n0 + 1u) * in_features);
        device const uchar4* wvec2 = reinterpret_cast<device const uchar4*>(weight + ulong(n0 + 2u) * in_features);
        device const uchar4* wvec3 = reinterpret_cast<device const uchar4*>(weight + ulong(n0 + 3u) * in_features);

        uint sb0 = min((n0 + 0u) / grid.y, scale_rows - 1u) * scale_cols;
        uint sb1 = min((n0 + 1u) / grid.y, scale_rows - 1u) * scale_cols;
        uint sb2 = min((n0 + 2u) / grid.y, scale_rows - 1u) * scale_cols;
        uint sb3 = min((n0 + 3u) / grid.y, scale_rows - 1u) * scale_cols;

        uint q_stride = in_features >> 2;
        device const float4* x0 = reinterpret_cast<device const float4*>(x + ulong(r0 + 0u) * in_features);
        device const float4* x1 = x0 + q_stride;
        device const float4* x2 = x1 + q_stride;
        device const float4* x3 = x2 + q_stride;
        device const float4* x4 = x3 + q_stride;
        device const float4* x5 = x4 + q_stride;
        device const float4* x6 = x5 + q_stride;
        device const float4* x7 = x6 + q_stride;

        float acc[4][8];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint t = 0u; t < 8u; ++t) {
                acc[r][t] = 0.0f;
            }
        }

        for (uint tile = sg; tile < tiles; tile += DFLASH_MATMUL_SIMDGROUPS) {
            float sc0 = scales[min(sb0 + tile, max_scale_index)];
            float sc1 = scales[min(sb1 + tile, max_scale_index)];
            float sc2 = scales[min(sb2 + tile, max_scale_index)];
            float sc3 = scales[min(sb3 + tile, max_scale_index)];
            uint q_begin = (tile * block_cols) >> 2;
            uint q_end = min((tile + 1u) * block_cols, in_features) >> 2;
            for (uint q = q_begin + l; q < q_end; q += 32u) {
                uchar4 wb0 = wvec0[q];
                uchar4 wb1 = wvec1[q];
                uchar4 wb2 = wvec2[q];
                uchar4 wb3 = wvec3[q];
                float4 w0 = float4(dflash_e4m3_to_f32(wb0.x), dflash_e4m3_to_f32(wb0.y), dflash_e4m3_to_f32(wb0.z), dflash_e4m3_to_f32(wb0.w)) * sc0;
                float4 w1 = float4(dflash_e4m3_to_f32(wb1.x), dflash_e4m3_to_f32(wb1.y), dflash_e4m3_to_f32(wb1.z), dflash_e4m3_to_f32(wb1.w)) * sc1;
                float4 w2 = float4(dflash_e4m3_to_f32(wb2.x), dflash_e4m3_to_f32(wb2.y), dflash_e4m3_to_f32(wb2.z), dflash_e4m3_to_f32(wb2.w)) * sc2;
                float4 w3 = float4(dflash_e4m3_to_f32(wb3.x), dflash_e4m3_to_f32(wb3.y), dflash_e4m3_to_f32(wb3.z), dflash_e4m3_to_f32(wb3.w)) * sc3;

                float4 v0 = x0[q];
                acc[0][0] = fma(v0.x, w0.x, fma(v0.y, w0.y, fma(v0.z, w0.z, fma(v0.w, w0.w, acc[0][0]))));
                acc[1][0] = fma(v0.x, w1.x, fma(v0.y, w1.y, fma(v0.z, w1.z, fma(v0.w, w1.w, acc[1][0]))));
                acc[2][0] = fma(v0.x, w2.x, fma(v0.y, w2.y, fma(v0.z, w2.z, fma(v0.w, w2.w, acc[2][0]))));
                acc[3][0] = fma(v0.x, w3.x, fma(v0.y, w3.y, fma(v0.z, w3.z, fma(v0.w, w3.w, acc[3][0]))));

                float4 v1 = x1[q];
                acc[0][1] = fma(v1.x, w0.x, fma(v1.y, w0.y, fma(v1.z, w0.z, fma(v1.w, w0.w, acc[0][1]))));
                acc[1][1] = fma(v1.x, w1.x, fma(v1.y, w1.y, fma(v1.z, w1.z, fma(v1.w, w1.w, acc[1][1]))));
                acc[2][1] = fma(v1.x, w2.x, fma(v1.y, w2.y, fma(v1.z, w2.z, fma(v1.w, w2.w, acc[2][1]))));
                acc[3][1] = fma(v1.x, w3.x, fma(v1.y, w3.y, fma(v1.z, w3.z, fma(v1.w, w3.w, acc[3][1]))));

                float4 v2 = x2[q];
                acc[0][2] = fma(v2.x, w0.x, fma(v2.y, w0.y, fma(v2.z, w0.z, fma(v2.w, w0.w, acc[0][2]))));
                acc[1][2] = fma(v2.x, w1.x, fma(v2.y, w1.y, fma(v2.z, w1.z, fma(v2.w, w1.w, acc[1][2]))));
                acc[2][2] = fma(v2.x, w2.x, fma(v2.y, w2.y, fma(v2.z, w2.z, fma(v2.w, w2.w, acc[2][2]))));
                acc[3][2] = fma(v2.x, w3.x, fma(v2.y, w3.y, fma(v2.z, w3.z, fma(v2.w, w3.w, acc[3][2]))));

                float4 v3 = x3[q];
                acc[0][3] = fma(v3.x, w0.x, fma(v3.y, w0.y, fma(v3.z, w0.z, fma(v3.w, w0.w, acc[0][3]))));
                acc[1][3] = fma(v3.x, w1.x, fma(v3.y, w1.y, fma(v3.z, w1.z, fma(v3.w, w1.w, acc[1][3]))));
                acc[2][3] = fma(v3.x, w2.x, fma(v3.y, w2.y, fma(v3.z, w2.z, fma(v3.w, w2.w, acc[2][3]))));
                acc[3][3] = fma(v3.x, w3.x, fma(v3.y, w3.y, fma(v3.z, w3.z, fma(v3.w, w3.w, acc[3][3]))));

                float4 v4 = x4[q];
                acc[0][4] = fma(v4.x, w0.x, fma(v4.y, w0.y, fma(v4.z, w0.z, fma(v4.w, w0.w, acc[0][4]))));
                acc[1][4] = fma(v4.x, w1.x, fma(v4.y, w1.y, fma(v4.z, w1.z, fma(v4.w, w1.w, acc[1][4]))));
                acc[2][4] = fma(v4.x, w2.x, fma(v4.y, w2.y, fma(v4.z, w2.z, fma(v4.w, w2.w, acc[2][4]))));
                acc[3][4] = fma(v4.x, w3.x, fma(v4.y, w3.y, fma(v4.z, w3.z, fma(v4.w, w3.w, acc[3][4]))));

                float4 v5 = x5[q];
                acc[0][5] = fma(v5.x, w0.x, fma(v5.y, w0.y, fma(v5.z, w0.z, fma(v5.w, w0.w, acc[0][5]))));
                acc[1][5] = fma(v5.x, w1.x, fma(v5.y, w1.y, fma(v5.z, w1.z, fma(v5.w, w1.w, acc[1][5]))));
                acc[2][5] = fma(v5.x, w2.x, fma(v5.y, w2.y, fma(v5.z, w2.z, fma(v5.w, w2.w, acc[2][5]))));
                acc[3][5] = fma(v5.x, w3.x, fma(v5.y, w3.y, fma(v5.z, w3.z, fma(v5.w, w3.w, acc[3][5]))));

                float4 v6 = x6[q];
                acc[0][6] = fma(v6.x, w0.x, fma(v6.y, w0.y, fma(v6.z, w0.z, fma(v6.w, w0.w, acc[0][6]))));
                acc[1][6] = fma(v6.x, w1.x, fma(v6.y, w1.y, fma(v6.z, w1.z, fma(v6.w, w1.w, acc[1][6]))));
                acc[2][6] = fma(v6.x, w2.x, fma(v6.y, w2.y, fma(v6.z, w2.z, fma(v6.w, w2.w, acc[2][6]))));
                acc[3][6] = fma(v6.x, w3.x, fma(v6.y, w3.y, fma(v6.z, w3.z, fma(v6.w, w3.w, acc[3][6]))));

                float4 v7 = x7[q];
                acc[0][7] = fma(v7.x, w0.x, fma(v7.y, w0.y, fma(v7.z, w0.z, fma(v7.w, w0.w, acc[0][7]))));
                acc[1][7] = fma(v7.x, w1.x, fma(v7.y, w1.y, fma(v7.z, w1.z, fma(v7.w, w1.w, acc[1][7]))));
                acc[2][7] = fma(v7.x, w2.x, fma(v7.y, w2.y, fma(v7.z, w2.z, fma(v7.w, w2.w, acc[2][7]))));
                acc[3][7] = fma(v7.x, w3.x, fma(v7.y, w3.y, fma(v7.z, w3.z, fma(v7.w, w3.w, acc[3][7]))));
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint t = 0u; t < 8u; ++t) {
                float s = simd_sum(acc[r][t]);
                if (l == 0u) {
                    shared_part[(sg * 4u + r) * 8u + t] = s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 32u) {
            uint r = lane >> 3u;
            uint t = lane & 7u;
            float sum = (shared_part[(0u * 4u + r) * 8u + t] + shared_part[(1u * 4u + r) * 8u + t])
                + (shared_part[(2u * 4u + r) * 8u + t] + shared_part[(3u * 4u + r) * 8u + t]);
            out[ulong(r0 + t) * out_stride + (n0 + r)] = sum;
        }
        return;
    }

    if (n >= out_features) {
        return;
    }

    device const uchar* wrow = weight + ulong(n) * in_features;
    uint scale_base = min(n / grid.y, scale_rows - 1u) * scale_cols;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    for (uint tile = 0; tile < tiles; ++tile) {
        uint scale_index = min(scale_base + tile, max_scale_index);
        float scale = scales[scale_index];
        uint begin = tile * block_cols;
        uint end = min(begin + block_cols, in_features);

        if (in_vec4 && ((begin & 3u) == 0u) && ((end & 3u) == 0u)) {
            device const uchar4* wvec = reinterpret_cast<device const uchar4*>(wrow);
            uint q_begin = begin >> 2;
            uint q_end = end >> 2;
            if (tile_rows == 8u) {
                uint q_stride = in_features >> 2;
                device const float4* x0 = reinterpret_cast<device const float4*>(x + ulong(r0 + 0u) * in_features);
                device const float4* x1 = x0 + q_stride;
                device const float4* x2 = x1 + q_stride;
                device const float4* x3 = x2 + q_stride;
                device const float4* x4 = x3 + q_stride;
                device const float4* x5 = x4 + q_stride;
                device const float4* x6 = x5 + q_stride;
                device const float4* x7 = x6 + q_stride;
                for (uint q = q_begin + l; q < q_end; q += 32u) {
                    uchar4 wb = wvec[q];
                    float4 w4 = float4(
                        dflash_e4m3_to_f32(wb.x),
                        dflash_e4m3_to_f32(wb.y),
                        dflash_e4m3_to_f32(wb.z),
                        dflash_e4m3_to_f32(wb.w)
                    ) * scale;
                    float4 v0 = x0[q]; acc0 = fma(v0.x, w4.x, fma(v0.y, w4.y, fma(v0.z, w4.z, fma(v0.w, w4.w, acc0))));
                    float4 v1 = x1[q]; acc1 = fma(v1.x, w4.x, fma(v1.y, w4.y, fma(v1.z, w4.z, fma(v1.w, w4.w, acc1))));
                    float4 v2 = x2[q]; acc2 = fma(v2.x, w4.x, fma(v2.y, w4.y, fma(v2.z, w4.z, fma(v2.w, w4.w, acc2))));
                    float4 v3 = x3[q]; acc3 = fma(v3.x, w4.x, fma(v3.y, w4.y, fma(v3.z, w4.z, fma(v3.w, w4.w, acc3))));
                    float4 v4 = x4[q]; acc4 = fma(v4.x, w4.x, fma(v4.y, w4.y, fma(v4.z, w4.z, fma(v4.w, w4.w, acc4))));
                    float4 v5 = x5[q]; acc5 = fma(v5.x, w4.x, fma(v5.y, w4.y, fma(v5.z, w4.z, fma(v5.w, w4.w, acc5))));
                    float4 v6 = x6[q]; acc6 = fma(v6.x, w4.x, fma(v6.y, w4.y, fma(v6.z, w4.z, fma(v6.w, w4.w, acc6))));
                    float4 v7 = x7[q]; acc7 = fma(v7.x, w4.x, fma(v7.y, w4.y, fma(v7.z, w4.z, fma(v7.w, w4.w, acc7))));
                }
            } else {
                uint q_stride = in_features >> 2;
                device const float4* xb = reinterpret_cast<device const float4*>(x + ulong(r0) * in_features);
                for (uint q = q_begin + l; q < q_end; q += 32u) {
                    uchar4 wb = wvec[q];
                    float4 w4 = float4(
                        dflash_e4m3_to_f32(wb.x),
                        dflash_e4m3_to_f32(wb.y),
                        dflash_e4m3_to_f32(wb.z),
                        dflash_e4m3_to_f32(wb.w)
                    ) * scale;
                    float4 v0 = xb[0u * q_stride + q]; acc0 = fma(v0.x, w4.x, fma(v0.y, w4.y, fma(v0.z, w4.z, fma(v0.w, w4.w, acc0))));
                    if (tile_rows > 1u) { float4 v1 = xb[1u * q_stride + q]; acc1 = fma(v1.x, w4.x, fma(v1.y, w4.y, fma(v1.z, w4.z, fma(v1.w, w4.w, acc1)))); }
                    if (tile_rows > 2u) { float4 v2 = xb[2u * q_stride + q]; acc2 = fma(v2.x, w4.x, fma(v2.y, w4.y, fma(v2.z, w4.z, fma(v2.w, w4.w, acc2)))); }
                    if (tile_rows > 3u) { float4 v3 = xb[3u * q_stride + q]; acc3 = fma(v3.x, w4.x, fma(v3.y, w4.y, fma(v3.z, w4.z, fma(v3.w, w4.w, acc3)))); }
                    if (tile_rows > 4u) { float4 v4 = xb[4u * q_stride + q]; acc4 = fma(v4.x, w4.x, fma(v4.y, w4.y, fma(v4.z, w4.z, fma(v4.w, w4.w, acc4)))); }
                    if (tile_rows > 5u) { float4 v5 = xb[5u * q_stride + q]; acc5 = fma(v5.x, w4.x, fma(v5.y, w4.y, fma(v5.z, w4.z, fma(v5.w, w4.w, acc5)))); }
                    if (tile_rows > 6u) { float4 v6 = xb[6u * q_stride + q]; acc6 = fma(v6.x, w4.x, fma(v6.y, w4.y, fma(v6.z, w4.z, fma(v6.w, w4.w, acc6)))); }
                }
            }
        } else {
            device const float* xb = x + ulong(r0) * in_features;
            for (uint j = begin + l; j < end; j += 32u) {
                float w = dflash_e4m3_to_f32(wrow[j]) * scale;
                acc0 = fma(xb[0u * in_features + j], w, acc0);
                if (tile_rows > 1u) acc1 = fma(xb[1u * in_features + j], w, acc1);
                if (tile_rows > 2u) acc2 = fma(xb[2u * in_features + j], w, acc2);
                if (tile_rows > 3u) acc3 = fma(xb[3u * in_features + j], w, acc3);
                if (tile_rows > 4u) acc4 = fma(xb[4u * in_features + j], w, acc4);
                if (tile_rows > 5u) acc5 = fma(xb[5u * in_features + j], w, acc5);
                if (tile_rows > 6u) acc6 = fma(xb[6u * in_features + j], w, acc6);
                if (tile_rows > 7u) acc7 = fma(xb[7u * in_features + j], w, acc7);
            }
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    float s4 = simd_sum(acc4);
    float s5 = simd_sum(acc5);
    float s6 = simd_sum(acc6);
    float s7 = simd_sum(acc7);
    if (l == 0u) {
        out[ulong(r0 + 0u) * out_stride + n] = s0;
        if (tile_rows > 1u) out[ulong(r0 + 1u) * out_stride + n] = s1;
        if (tile_rows > 2u) out[ulong(r0 + 2u) * out_stride + n] = s2;
        if (tile_rows > 3u) out[ulong(r0 + 3u) * out_stride + n] = s3;
        if (tile_rows > 4u) out[ulong(r0 + 4u) * out_stride + n] = s4;
        if (tile_rows > 5u) out[ulong(r0 + 5u) * out_stride + n] = s5;
        if (tile_rows > 6u) out[ulong(r0 + 6u) * out_stride + n] = s6;
        if (tile_rows > 7u) out[ulong(r0 + 7u) * out_stride + n] = s7;
    }
}

// The bfloat16 projection, for the drafter's retained linears.
//
// Same four-simdgroup coalesced row-tiled schedule as `f8e4m3_block_matmul`,
// reading bfloat16 directly without re-encoding.
kernel void bf16_matmul(device const float* x [[buffer(0)]],       // [rows, in]
                        device const ushort* weight [[buffer(1)]], // [out, in]
                        device float* out [[buffer(2)]],           // [rows, out_stride]
                        constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint out_stride = dims.w != 0u ? dims.w : out_features;

    uint sg = lane / 32u;
    uint l = lane % 32u;
    uint r0 = group.y * DFLASH_MATMUL_ROW_TILE;
    if (r0 >= rows) {
        return;
    }

    threadgroup float shared_part[DFLASH_MMA_SK * DFLASH_MMA_NT * 64u];

    bool use_mma = (rows >= 4u) && (out_features >= DFLASH_MMA_COLS)
        && ((in_features & 31u) == 0u);
    if (use_mma) {
        uint n0 = group.x * DFLASH_MMA_COLS;
        if (n0 >= out_features) {
            return;
        }
        const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
        const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);

        device const ushort* wptr[DFLASH_MMA_NT];
        #pragma unroll
        for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
            uint nr = min(n0 + 8u * t + fm, out_features - 1u);
            wptr[t] = weight + ulong(nr) * ulong(in_features) + ulong(4u * fn);
        }
        device const float* x0 = x + ulong(min(r0 + fn, rows - 1u)) * ulong(in_features) + ulong(4u * fm);
        device const float* x1 = x + ulong(min(r0 + fn + 1u, rows - 1u)) * ulong(in_features) + ulong(4u * fm);

        simdgroup_matrix<float, 8, 8> P[DFLASH_MMA_NT];
        #pragma unroll
        for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
            P[t] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k0 = sg * 32u; k0 < in_features; k0 += DFLASH_MMA_SK * 32u) {
            float4 xa = *reinterpret_cast<const device float4*>(x0 + ulong(k0));
            float4 xb = *reinterpret_cast<const device float4*>(x1 + ulong(k0));
            simdgroup_matrix<float, 8, 8> b0, b1, b2, b3;
            reinterpret_cast<thread float2&>(b0.thread_elements()) = float2(xa.x, xb.x);
            reinterpret_cast<thread float2&>(b1.thread_elements()) = float2(xa.y, xb.y);
            reinterpret_cast<thread float2&>(b2.thread_elements()) = float2(xa.z, xb.z);
            reinterpret_cast<thread float2&>(b3.thread_elements()) = float2(xa.w, xb.w);
            #pragma unroll
            for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
                device const ushort* wp = wptr[t] + ulong(k0);
                ushort4 w0 = *reinterpret_cast<const device ushort4*>(wp);
                ushort4 w1 = *reinterpret_cast<const device ushort4*>(wp + 4u);
                simdgroup_matrix<float, 8, 8> a0, a1, a2, a3;
                reinterpret_cast<thread float2&>(a0.thread_elements()) =
                    float2(dflash_bf16_to_f32(w0.x), dflash_bf16_to_f32(w1.x));
                reinterpret_cast<thread float2&>(a1.thread_elements()) =
                    float2(dflash_bf16_to_f32(w0.y), dflash_bf16_to_f32(w1.y));
                reinterpret_cast<thread float2&>(a2.thread_elements()) =
                    float2(dflash_bf16_to_f32(w0.z), dflash_bf16_to_f32(w1.z));
                reinterpret_cast<thread float2&>(a3.thread_elements()) =
                    float2(dflash_bf16_to_f32(w0.w), dflash_bf16_to_f32(w1.w));
                simdgroup_multiply_accumulate(P[t], a0, b0, P[t]);
                simdgroup_multiply_accumulate(P[t], a1, b1, P[t]);
                simdgroup_multiply_accumulate(P[t], a2, b2, P[t]);
                simdgroup_multiply_accumulate(P[t], a3, b3, P[t]);
            }
        }

        const uint tg_base = sg * (DFLASH_MMA_NT * 64u);
        #pragma unroll
        for (uint t = 0u; t < DFLASH_MMA_NT; ++t) {
            const float2 p = reinterpret_cast<thread float2&>(P[t].thread_elements());
            const uint c_local = 8u * t + fm;
            shared_part[tg_base + fn * DFLASH_MMA_COLS + c_local] = p.x;
            shared_part[tg_base + (fn + 1u) * DFLASH_MMA_COLS + c_local] = p.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < DFLASH_MMA_NT * 64u; i += DFLASH_MMA_SK * 32u) {
            float v = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < DFLASH_MMA_SK; ++q) {
                v += shared_part[q * (DFLASH_MMA_NT * 64u) + i];
            }
            uint row = r0 + i / DFLASH_MMA_COLS;
            uint n = n0 + i % DFLASH_MMA_COLS;
            if (row < rows && n < out_features) {
                out[ulong(row) * out_stride + ulong(n)] = v;
            }
        }
        return;
    }

    uint n0 = group.x * DFLASH_MATMUL_SIMDGROUPS;
    uint n = n0 + sg;
    if (n0 >= out_features) {
        return;
    }

    uint tile_rows = min(rows - r0, DFLASH_MATMUL_ROW_TILE);

    // Fast path for full 4-output x 8-activation tiles: 4-way split-K across
    // the threadgroup's 4 simdgroups sharing one read of the 8 activation rows.
    if (tile_rows == 8u && ((in_features & 3u) == 0u) && (n0 + 3u) < out_features) {
        device const ushort4* wvec0 = reinterpret_cast<device const ushort4*>(weight + ulong(n0 + 0u) * in_features);
        device const ushort4* wvec1 = reinterpret_cast<device const ushort4*>(weight + ulong(n0 + 1u) * in_features);
        device const ushort4* wvec2 = reinterpret_cast<device const ushort4*>(weight + ulong(n0 + 2u) * in_features);
        device const ushort4* wvec3 = reinterpret_cast<device const ushort4*>(weight + ulong(n0 + 3u) * in_features);

        uint quads = in_features >> 2;
        device const float4* x0 = reinterpret_cast<device const float4*>(x + ulong(r0 + 0u) * in_features);
        device const float4* x1 = x0 + quads;
        device const float4* x2 = x1 + quads;
        device const float4* x3 = x2 + quads;
        device const float4* x4 = x3 + quads;
        device const float4* x5 = x4 + quads;
        device const float4* x6 = x5 + quads;
        device const float4* x7 = x6 + quads;

        float acc[4][8];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint t = 0u; t < 8u; ++t) {
                acc[r][t] = 0.0f;
            }
        }

        for (uint q = sg * 32u + l; q < quads; q += DFLASH_MATMUL_SIMDGROUPS * 32u) {
            ushort4 wb0 = wvec0[q];
            ushort4 wb1 = wvec1[q];
            ushort4 wb2 = wvec2[q];
            ushort4 wb3 = wvec3[q];
            float4 w0 = float4(dflash_bf16_to_f32(wb0.x), dflash_bf16_to_f32(wb0.y), dflash_bf16_to_f32(wb0.z), dflash_bf16_to_f32(wb0.w));
            float4 w1 = float4(dflash_bf16_to_f32(wb1.x), dflash_bf16_to_f32(wb1.y), dflash_bf16_to_f32(wb1.z), dflash_bf16_to_f32(wb1.w));
            float4 w2 = float4(dflash_bf16_to_f32(wb2.x), dflash_bf16_to_f32(wb2.y), dflash_bf16_to_f32(wb2.z), dflash_bf16_to_f32(wb2.w));
            float4 w3 = float4(dflash_bf16_to_f32(wb3.x), dflash_bf16_to_f32(wb3.y), dflash_bf16_to_f32(wb3.z), dflash_bf16_to_f32(wb3.w));

            float4 v0 = x0[q];
            acc[0][0] = fma(v0.x, w0.x, fma(v0.y, w0.y, fma(v0.z, w0.z, fma(v0.w, w0.w, acc[0][0]))));
            acc[1][0] = fma(v0.x, w1.x, fma(v0.y, w1.y, fma(v0.z, w1.z, fma(v0.w, w1.w, acc[1][0]))));
            acc[2][0] = fma(v0.x, w2.x, fma(v0.y, w2.y, fma(v0.z, w2.z, fma(v0.w, w2.w, acc[2][0]))));
            acc[3][0] = fma(v0.x, w3.x, fma(v0.y, w3.y, fma(v0.z, w3.z, fma(v0.w, w3.w, acc[3][0]))));

            float4 v1 = x1[q];
            acc[0][1] = fma(v1.x, w0.x, fma(v1.y, w0.y, fma(v1.z, w0.z, fma(v1.w, w0.w, acc[0][1]))));
            acc[1][1] = fma(v1.x, w1.x, fma(v1.y, w1.y, fma(v1.z, w1.z, fma(v1.w, w1.w, acc[1][1]))));
            acc[2][1] = fma(v1.x, w2.x, fma(v1.y, w2.y, fma(v1.z, w2.z, fma(v1.w, w2.w, acc[2][1]))));
            acc[3][1] = fma(v1.x, w3.x, fma(v1.y, w3.y, fma(v1.z, w3.z, fma(v1.w, w3.w, acc[3][1]))));

            float4 v2 = x2[q];
            acc[0][2] = fma(v2.x, w0.x, fma(v2.y, w0.y, fma(v2.z, w0.z, fma(v2.w, w0.w, acc[0][2]))));
            acc[1][2] = fma(v2.x, w1.x, fma(v2.y, w1.y, fma(v2.z, w1.z, fma(v2.w, w1.w, acc[1][2]))));
            acc[2][2] = fma(v2.x, w2.x, fma(v2.y, w2.y, fma(v2.z, w2.z, fma(v2.w, w2.w, acc[2][2]))));
            acc[3][2] = fma(v2.x, w3.x, fma(v2.y, w3.y, fma(v2.z, w3.z, fma(v2.w, w3.w, acc[3][2]))));

            float4 v3 = x3[q];
            acc[0][3] = fma(v3.x, w0.x, fma(v3.y, w0.y, fma(v3.z, w0.z, fma(v3.w, w0.w, acc[0][3]))));
            acc[1][3] = fma(v3.x, w1.x, fma(v3.y, w1.y, fma(v3.z, w1.z, fma(v3.w, w1.w, acc[1][3]))));
            acc[2][3] = fma(v3.x, w2.x, fma(v3.y, w2.y, fma(v3.z, w2.z, fma(v3.w, w2.w, acc[2][3]))));
            acc[3][3] = fma(v3.x, w3.x, fma(v3.y, w3.y, fma(v3.z, w3.z, fma(v3.w, w3.w, acc[3][3]))));

            float4 v4 = x4[q];
            acc[0][4] = fma(v4.x, w0.x, fma(v4.y, w0.y, fma(v4.z, w0.z, fma(v4.w, w0.w, acc[0][4]))));
            acc[1][4] = fma(v4.x, w1.x, fma(v4.y, w1.y, fma(v4.z, w1.z, fma(v4.w, w1.w, acc[1][4]))));
            acc[2][4] = fma(v4.x, w2.x, fma(v4.y, w2.y, fma(v4.z, w2.z, fma(v4.w, w2.w, acc[2][4]))));
            acc[3][4] = fma(v4.x, w3.x, fma(v4.y, w3.y, fma(v4.z, w3.z, fma(v4.w, w3.w, acc[3][4]))));

            float4 v5 = x5[q];
            acc[0][5] = fma(v5.x, w0.x, fma(v5.y, w0.y, fma(v5.z, w0.z, fma(v5.w, w0.w, acc[0][5]))));
            acc[1][5] = fma(v5.x, w1.x, fma(v5.y, w1.y, fma(v5.z, w1.z, fma(v5.w, w1.w, acc[1][5]))));
            acc[2][5] = fma(v5.x, w2.x, fma(v5.y, w2.y, fma(v5.z, w2.z, fma(v5.w, w2.w, acc[2][5]))));
            acc[3][5] = fma(v5.x, w3.x, fma(v5.y, w3.y, fma(v5.z, w3.z, fma(v5.w, w3.w, acc[3][5]))));

            float4 v6 = x6[q];
            acc[0][6] = fma(v6.x, w0.x, fma(v6.y, w0.y, fma(v6.z, w0.z, fma(v6.w, w0.w, acc[0][6]))));
            acc[1][6] = fma(v6.x, w1.x, fma(v6.y, w1.y, fma(v6.z, w1.z, fma(v6.w, w1.w, acc[1][6]))));
            acc[2][6] = fma(v6.x, w2.x, fma(v6.y, w2.y, fma(v6.z, w2.z, fma(v6.w, w2.w, acc[2][6]))));
            acc[3][6] = fma(v6.x, w3.x, fma(v6.y, w3.y, fma(v6.z, w3.z, fma(v6.w, w3.w, acc[3][6]))));

            float4 v7 = x7[q];
            acc[0][7] = fma(v7.x, w0.x, fma(v7.y, w0.y, fma(v7.z, w0.z, fma(v7.w, w0.w, acc[0][7]))));
            acc[1][7] = fma(v7.x, w1.x, fma(v7.y, w1.y, fma(v7.z, w1.z, fma(v7.w, w1.w, acc[1][7]))));
            acc[2][7] = fma(v7.x, w2.x, fma(v7.y, w2.y, fma(v7.z, w2.z, fma(v7.w, w2.w, acc[2][7]))));
            acc[3][7] = fma(v7.x, w3.x, fma(v7.y, w3.y, fma(v7.z, w3.z, fma(v7.w, w3.w, acc[3][7]))));
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint t = 0u; t < 8u; ++t) {
                float s = simd_sum(acc[r][t]);
                if (l == 0u) {
                    shared_part[(sg * 4u + r) * 8u + t] = s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 32u) {
            uint r = lane >> 3u;
            uint t = lane & 7u;
            float sum = (shared_part[(0u * 4u + r) * 8u + t] + shared_part[(1u * 4u + r) * 8u + t])
                + (shared_part[(2u * 4u + r) * 8u + t] + shared_part[(3u * 4u + r) * 8u + t]);
            out[ulong(r0 + t) * out_stride + (n0 + r)] = sum;
        }
        return;
    }

    if (n >= out_features) {
        return;
    }

    device const ushort* wrow = weight + ulong(n) * in_features;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;

    if ((in_features & 3u) == 0u) {
        device const ushort4* wvec = reinterpret_cast<device const ushort4*>(wrow);
        uint quads = in_features >> 2;
        if (tile_rows == 8u) {
            device const float4* x0 = reinterpret_cast<device const float4*>(x + ulong(r0 + 0u) * in_features);
            device const float4* x1 = x0 + quads;
            device const float4* x2 = x1 + quads;
            device const float4* x3 = x2 + quads;
            device const float4* x4 = x3 + quads;
            device const float4* x5 = x4 + quads;
            device const float4* x6 = x5 + quads;
            device const float4* x7 = x6 + quads;
            for (uint q = l; q < quads; q += 32u) {
                ushort4 wb = wvec[q];
                float4 w4 = float4(
                    dflash_bf16_to_f32(wb.x),
                    dflash_bf16_to_f32(wb.y),
                    dflash_bf16_to_f32(wb.z),
                    dflash_bf16_to_f32(wb.w)
                );
                float4 v0 = x0[q]; acc0 = fma(v0.x, w4.x, fma(v0.y, w4.y, fma(v0.z, w4.z, fma(v0.w, w4.w, acc0))));
                float4 v1 = x1[q]; acc1 = fma(v1.x, w4.x, fma(v1.y, w4.y, fma(v1.z, w4.z, fma(v1.w, w4.w, acc1))));
                float4 v2 = x2[q]; acc2 = fma(v2.x, w4.x, fma(v2.y, w4.y, fma(v2.z, w4.z, fma(v2.w, w4.w, acc2))));
                float4 v3 = x3[q]; acc3 = fma(v3.x, w4.x, fma(v3.y, w4.y, fma(v3.z, w4.z, fma(v3.w, w4.w, acc3))));
                float4 v4 = x4[q]; acc4 = fma(v4.x, w4.x, fma(v4.y, w4.y, fma(v4.z, w4.z, fma(v4.w, w4.w, acc4))));
                float4 v5 = x5[q]; acc5 = fma(v5.x, w4.x, fma(v5.y, w4.y, fma(v5.z, w4.z, fma(v5.w, w4.w, acc5))));
                float4 v6 = x6[q]; acc6 = fma(v6.x, w4.x, fma(v6.y, w4.y, fma(v6.z, w4.z, fma(v6.w, w4.w, acc6))));
                float4 v7 = x7[q]; acc7 = fma(v7.x, w4.x, fma(v7.y, w4.y, fma(v7.z, w4.z, fma(v7.w, w4.w, acc7))));
            }
        } else {
            device const float4* xb = reinterpret_cast<device const float4*>(x + ulong(r0) * in_features);
            for (uint q = l; q < quads; q += 32u) {
                ushort4 wb = wvec[q];
                float4 w4 = float4(
                    dflash_bf16_to_f32(wb.x),
                    dflash_bf16_to_f32(wb.y),
                    dflash_bf16_to_f32(wb.z),
                    dflash_bf16_to_f32(wb.w)
                );
                float4 v0 = xb[0u * quads + q]; acc0 = fma(v0.x, w4.x, fma(v0.y, w4.y, fma(v0.z, w4.z, fma(v0.w, w4.w, acc0))));
                if (tile_rows > 1u) { float4 v1 = xb[1u * quads + q]; acc1 = fma(v1.x, w4.x, fma(v1.y, w4.y, fma(v1.z, w4.z, fma(v1.w, w4.w, acc1)))); }
                if (tile_rows > 2u) { float4 v2 = xb[2u * quads + q]; acc2 = fma(v2.x, w4.x, fma(v2.y, w4.y, fma(v2.z, w4.z, fma(v2.w, w4.w, acc2)))); }
                if (tile_rows > 3u) { float4 v3 = xb[3u * quads + q]; acc3 = fma(v3.x, w4.x, fma(v3.y, w4.y, fma(v3.z, w4.z, fma(v3.w, w4.w, acc3)))); }
                if (tile_rows > 4u) { float4 v4 = xb[4u * quads + q]; acc4 = fma(v4.x, w4.x, fma(v4.y, w4.y, fma(v4.z, w4.z, fma(v4.w, w4.w, acc4)))); }
                if (tile_rows > 5u) { float4 v5 = xb[5u * quads + q]; acc5 = fma(v5.x, w4.x, fma(v5.y, w4.y, fma(v5.z, w4.z, fma(v5.w, w4.w, acc5)))); }
                if (tile_rows > 6u) { float4 v6 = xb[6u * quads + q]; acc6 = fma(v6.x, w4.x, fma(v6.y, w4.y, fma(v6.z, w4.z, fma(v6.w, w4.w, acc6)))); }
            }
        }
    } else {
        device const float* xb = x + ulong(r0) * in_features;
        for (uint j = l; j < in_features; j += 32u) {
            float w = dflash_bf16_to_f32(wrow[j]);
            acc0 = fma(xb[0u * in_features + j], w, acc0);
            if (tile_rows > 1u) acc1 = fma(xb[1u * in_features + j], w, acc1);
            if (tile_rows > 2u) acc2 = fma(xb[2u * in_features + j], w, acc2);
            if (tile_rows > 3u) acc3 = fma(xb[3u * in_features + j], w, acc3);
            if (tile_rows > 4u) acc4 = fma(xb[4u * in_features + j], w, acc4);
            if (tile_rows > 5u) acc5 = fma(xb[5u * in_features + j], w, acc5);
            if (tile_rows > 6u) acc6 = fma(xb[6u * in_features + j], w, acc6);
            if (tile_rows > 7u) acc7 = fma(xb[7u * in_features + j], w, acc7);
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    float s4 = simd_sum(acc4);
    float s5 = simd_sum(acc5);
    float s6 = simd_sum(acc6);
    float s7 = simd_sum(acc7);
    if (l == 0u) {
        out[ulong(r0 + 0u) * out_stride + n] = s0;
        if (tile_rows > 1u) out[ulong(r0 + 1u) * out_stride + n] = s1;
        if (tile_rows > 2u) out[ulong(r0 + 2u) * out_stride + n] = s2;
        if (tile_rows > 3u) out[ulong(r0 + 3u) * out_stride + n] = s3;
        if (tile_rows > 4u) out[ulong(r0 + 4u) * out_stride + n] = s4;
        if (tile_rows > 5u) out[ulong(r0 + 5u) * out_stride + n] = s5;
        if (tile_rows > 6u) out[ulong(r0 + 6u) * out_stride + n] = s6;
        if (tile_rows > 7u) out[ulong(r0 + 7u) * out_stride + n] = s7;
    }
}

// `BM = 16` BF16-weight x FP32-activation `simdgroup_matrix<float, 8, 8>` matmul
// (`MR = 2` 8-row halves, `NT = 2` 8-col tiles -> `16 x 16` output tile per TG,
// `SK = 4` -> `128` threads/TG, `4 KiB` TG SRAM).
//
// Designed for `rows = 9..=16` (`groups_y = 1`) so every BF16 weight matrix is
// read strictly ONCE from DRAM instead of twice under `DFLASH_MATMUL_ROW_TILE = 8`,
// while preserving exact FP32 activation precision and full Apple7-Apple10+ portability.
constant uint DFLASH_BF16_M16_ROWS = 16u;
constant uint DFLASH_BF16_M16_COLS = 16u;
constant uint DFLASH_BF16_M16_MR = 2u;
constant uint DFLASH_BF16_M16_NT = 2u;
constant uint DFLASH_BF16_M16_SK = 4u;

kernel void bf16_matmul_mma_m16(device const float* x [[buffer(0)]],       // [rows, in]
                                device const ushort* weight [[buffer(1)]], // [out, in] bf16
                                device float* out [[buffer(2)]],           // [rows, out_stride]
                                constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;

    const uint sg = lane >> 5u;
    const uint l = lane & 31u;
    const uint n0 = group.x * DFLASH_BF16_M16_COLS;
    const uint r0 = group.y * DFLASH_BF16_M16_ROWS;
    if (n0 >= out_features || r0 >= rows || sg >= DFLASH_BF16_M16_SK) {
        return;
    }

    const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
    const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);

    device const ushort* wptr[DFLASH_BF16_M16_NT];
    #pragma unroll
    for (uint t = 0u; t < DFLASH_BF16_M16_NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, out_features - 1u);
        wptr[t] = weight + ulong(nr) * ulong(in_features) + ulong(4u * fn);
    }

    device const float* x0[DFLASH_BF16_M16_MR];
    device const float* x1[DFLASH_BF16_M16_MR];
    #pragma unroll
    for (uint r = 0u; r < DFLASH_BF16_M16_MR; ++r) {
        const uint rr0 = min(r0 + 8u * r + fn, rows - 1u);
        const uint rr1 = min(r0 + 8u * r + fn + 1u, rows - 1u);
        x0[r] = x + ulong(rr0) * ulong(in_features) + ulong(4u * fm);
        x1[r] = x + ulong(rr1) * ulong(in_features) + ulong(4u * fm);
    }

    simdgroup_matrix<float, 8, 8> P[DFLASH_BF16_M16_MR][DFLASH_BF16_M16_NT];
    #pragma unroll
    for (uint r = 0u; r < DFLASH_BF16_M16_MR; ++r) {
        #pragma unroll
        for (uint t = 0u; t < DFLASH_BF16_M16_NT; ++t) {
            P[r][t] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = sg * 32u; k0 < in_features; k0 += DFLASH_BF16_M16_SK * 32u) {
        simdgroup_matrix<float, 8, 8> b0[DFLASH_BF16_M16_MR];
        simdgroup_matrix<float, 8, 8> b1[DFLASH_BF16_M16_MR];
        simdgroup_matrix<float, 8, 8> b2[DFLASH_BF16_M16_MR];
        simdgroup_matrix<float, 8, 8> b3[DFLASH_BF16_M16_MR];
        #pragma unroll
        for (uint r = 0u; r < DFLASH_BF16_M16_MR; ++r) {
            const float4 xa = *reinterpret_cast<const device float4*>(x0[r] + ulong(k0));
            const float4 xb = *reinterpret_cast<const device float4*>(x1[r] + ulong(k0));
            reinterpret_cast<thread float2&>(b0[r].thread_elements()) = float2(xa.x, xb.x);
            reinterpret_cast<thread float2&>(b1[r].thread_elements()) = float2(xa.y, xb.y);
            reinterpret_cast<thread float2&>(b2[r].thread_elements()) = float2(xa.z, xb.z);
            reinterpret_cast<thread float2&>(b3[r].thread_elements()) = float2(xa.w, xb.w);
        }
        #pragma unroll
        for (uint t = 0u; t < DFLASH_BF16_M16_NT; ++t) {
            device const ushort* wp = wptr[t] + ulong(k0);
            const ushort4 w0 = *reinterpret_cast<const device ushort4*>(wp);
            const ushort4 w1 = *reinterpret_cast<const device ushort4*>(wp + 4u);
            simdgroup_matrix<float, 8, 8> a0, a1, a2, a3;
            reinterpret_cast<thread float2&>(a0.thread_elements()) =
                float2(dflash_bf16_to_f32(w0.x), dflash_bf16_to_f32(w1.x));
            reinterpret_cast<thread float2&>(a1.thread_elements()) =
                float2(dflash_bf16_to_f32(w0.y), dflash_bf16_to_f32(w1.y));
            reinterpret_cast<thread float2&>(a2.thread_elements()) =
                float2(dflash_bf16_to_f32(w0.z), dflash_bf16_to_f32(w1.z));
            reinterpret_cast<thread float2&>(a3.thread_elements()) =
                float2(dflash_bf16_to_f32(w0.w), dflash_bf16_to_f32(w1.w));
            #pragma unroll
            for (uint r = 0u; r < DFLASH_BF16_M16_MR; ++r) {
                simdgroup_multiply_accumulate(P[r][t], a0, b0[r], P[r][t]);
                simdgroup_multiply_accumulate(P[r][t], a1, b1[r], P[r][t]);
                simdgroup_multiply_accumulate(P[r][t], a2, b2[r], P[r][t]);
                simdgroup_multiply_accumulate(P[r][t], a3, b3[r], P[r][t]);
            }
        }
    }

    constexpr uint TILE_ELEMS = DFLASH_BF16_M16_ROWS * DFLASH_BF16_M16_COLS;
    threadgroup float shared_part[DFLASH_BF16_M16_SK * TILE_ELEMS];
    const uint tg_base = sg * TILE_ELEMS;
    #pragma unroll
    for (uint r = 0u; r < DFLASH_BF16_M16_MR; ++r) {
        #pragma unroll
        for (uint t = 0u; t < DFLASH_BF16_M16_NT; ++t) {
            const float2 p = reinterpret_cast<thread float2&>(P[r][t].thread_elements());
            const uint c_local = 8u * t + fm;
            shared_part[tg_base + (8u * r + fn) * DFLASH_BF16_M16_COLS + c_local] = p.x;
            shared_part[tg_base + (8u * r + fn + 1u) * DFLASH_BF16_M16_COLS + c_local] = p.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < TILE_ELEMS; i += DFLASH_BF16_M16_SK * 32u) {
        const float v = (shared_part[0u * TILE_ELEMS + i] + shared_part[1u * TILE_ELEMS + i])
            + (shared_part[2u * TILE_ELEMS + i] + shared_part[3u * TILE_ELEMS + i]);
        const uint row = r0 + (i >> 4u);
        const uint n = n0 + (i & 15u);
        if (row < rows && n < out_features) {
            out[ulong(row) * out_stride + ulong(n)] = v;
        }
    }
}

// One stage of the draft convolution, the stage that adds no residual.
//
// The two stages are not chained. Each convolves a different tensor, and only
// the second adds a residual: the residual is the sublayer's input, not the
// other stage's output, so adding it here would apply it before the projection
// it is meant to skip. `stage` therefore selects this stage's slice of the base
// weight and of the projected dynamic weight, which is how one kernel serves
// both. The kernel reads no residual buffer at all; the residual stage is a
// separate kernel rather than a flag on this one, so the difference is a fact in
// the library rather than a branch a caller may forget to take.
//
// A tap weighs a per-channel base weight **plus** a dynamic weight that is
// shared across each group of `group_size` channels and projected per block row.
// `dynamic` is that projection with layout `[row][stage][tap][group]`, so a row
// is `stages * taps * groups` wide.
//
// Tap 0 weighs row `t` and is always applied. Tap 1 weighs row `t - 1` and is
// applied only when `t > 0`. There is no convolution state in this kernel at
// all, so row 0 of a block takes one tap no matter what the previous block ended
// with, and the previous block's last row is not reachable from here.
kernel void dflash_conv_stage(device const float* input [[buffer(0)]],   // [rows, hidden]
                              device const ushort* base [[buffer(1)]],   // [stages, taps, hidden]
                              device const float* dynamic [[buffer(2)]], // [rows, stages * taps * groups]
                              device float* out [[buffer(3)]],           // [rows, hidden]
                              constant uint4& shape [[buffer(4)]],       // (rows, hidden, stage, taps)
                              constant uint4& grouping [[buffer(5)]],    // (groups, group_size, stages, block_rows)
                              device half* out_half [[buffer(6)]],       // [padded_rows, hidden] (when epilogue.x >= 2)
                              device float* row_sums [[buffer(7)]],      // [hidden/64 * 16] (when epilogue.x >= 2)
                              constant uint2& epilogue [[buffer(8)]],    // (mode: 0=scalar,1=vec4,2=f16_only,3=f32+f16; padded_rows)
                              uint2 gid [[thread_position_in_grid]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    uint rows = shape.x;
    uint hidden = shape.y;
    uint stage = shape.z;
    uint taps = shape.w;
    uint groups = grouping.x;
    uint group_size = grouping.y;
    uint mode = epilogue.x;

    if (mode >= 2u) {
        uint padded_rows = epilogue.y;
        uint row = tgpig.y;
        uint g64_count = hidden >> 6u;
        uint g64 = tgpig.x * 4u + (lane >> 4u);
        uint sub = lane & 15u;
        if (row >= padded_rows) {
            return;
        }
        float4 total = float4(0.0f);
        if (row < rows && g64 < g64_count) {
            uint local_t = grouping.w > 0u ? (row % grouping.w) : row;
            uint c = g64 * 64u + sub * 4u;
            uint row_stride = grouping.z * taps * groups;
            uint slice = stage * taps * groups;
            uint group = c / group_size;
            for (uint tap = 0u; tap < taps; ++tap) {
                if (tap > local_t) {
                    continue;
                }
                ushort4 b16 = *reinterpret_cast<device const ushort4*>(
                    base + ulong(stage * taps + tap) * hidden + c);
                float4 bw = float4(
                    dflash_bf16_to_f32(b16.x),
                    dflash_bf16_to_f32(b16.y),
                    dflash_bf16_to_f32(b16.z),
                    dflash_bf16_to_f32(b16.w));
                float dyn = dynamic[ulong(row) * row_stride + slice + tap * groups + group];
                float4 w = bw + float4(dyn);
                float4 x = *reinterpret_cast<device const float4*>(
                    input + ulong(row - tap) * hidden + c);
                total = fma(w, x, total);
            }
            if (mode == 3u) {
                *reinterpret_cast<device float4*>(out + ulong(row) * hidden + c) = total;
            }
        }
        float gsum = (total.x + total.y) + (total.z + total.w);
        gsum += simd_shuffle_xor(gsum, ushort(1));
        gsum += simd_shuffle_xor(gsum, ushort(2));
        gsum += simd_shuffle_xor(gsum, ushort(4));
        gsum += simd_shuffle_xor(gsum, ushort(8));
        if (g64 < g64_count) {
            ulong hbase = ulong(row) * ulong(hidden) + ulong(g64 * 64u + sub * 4u);
            *reinterpret_cast<device half4*>(out_half + hbase) =
                (row < rows) ? half4(clamp(total, float4(-65504.0f), float4(65504.0f))) : half4(0.0h);
            if (sub == 0u) {
                row_sums[g64 * 16u + row] = (row < rows) ? gsum : 0.0f;
            }
        }
        return;
    }

    if (mode == 1u) {
        uint vec_cols = hidden >> 2u;
        uint vec_col = gid.x;
        uint t = gid.y;
        if (vec_col >= vec_cols || t >= rows) {
            return;
        }
        uint local_t = grouping.w > 0u ? (t % grouping.w) : t;
        uint c = vec_col * 4u;
        uint row_stride = grouping.z * taps * groups;
        uint slice = stage * taps * groups;
        uint group = c / group_size;
        float4 total = float4(0.0f);
        for (uint tap = 0u; tap < taps; ++tap) {
            if (tap > local_t) {
                continue;
            }
            ushort4 b16 = *reinterpret_cast<device const ushort4*>(
                base + ulong(stage * taps + tap) * hidden + c);
            float4 bw = float4(
                dflash_bf16_to_f32(b16.x),
                dflash_bf16_to_f32(b16.y),
                dflash_bf16_to_f32(b16.z),
                dflash_bf16_to_f32(b16.w));
            float dyn = dynamic[ulong(t) * row_stride + slice + tap * groups + group];
            float4 w = bw + float4(dyn);
            float4 x = *reinterpret_cast<device const float4*>(
                input + ulong(t - tap) * hidden + c);
            total = fma(w, x, total);
        }
        *reinterpret_cast<device float4*>(out + ulong(t) * hidden + c) = total;
        return;
    }

    uint index = gid.x;
    if (index >= rows * hidden) {
        return;
    }

    uint t = index / hidden;
    uint local_t = grouping.w > 0u ? (t % grouping.w) : t;
    uint c = index % hidden;
    uint row_stride = grouping.z * taps * groups;
    uint slice = stage * taps * groups;
    uint group = c / group_size;

    float total = 0.0f;
    for (uint tap = 0; tap < taps; ++tap) {
        if (tap > local_t) {
            continue;
        }
        float weight = dflash_bf16_to_f32(base[(stage * taps + tap) * hidden + c])
            + dynamic[t * row_stride + slice + tap * groups + group];
        total = fma(weight, input[(t - tap) * hidden + c], total);
    }
    out[index] = total;
}

// The residual stage, which adds the residual stream back.
//
// Same arithmetic as `dflash_conv_stage` over the same `base` and `dynamic`,
// plus the sublayer's residual. It is a separate kernel rather than a flag so
// that the residual is present in the library as a fact the build can be checked
// against, instead of being a branch a caller may forget to take.
kernel void dflash_conv_stage_residual(device const float* input [[buffer(0)]],    // [rows, hidden]
                                       device const ushort* base [[buffer(1)]],    // [stages, taps, hidden]
                                       device const float* dynamic [[buffer(2)]],  // [rows, stages * taps * groups]
                                       device const float* residual [[buffer(3)]], // [rows, hidden]
                                       device float* out [[buffer(4)]],            // [rows, hidden]
                                       constant uint4& shape [[buffer(5)]],        // (rows, hidden, stage, taps)
                                       constant uint4& grouping [[buffer(6)]],     // (groups, group_size, stages, block_rows)
                                       constant uint& vec_mode [[buffer(7)]],      // 0=scalar, 1=vec4
                                       uint2 gid [[thread_position_in_grid]]) {
    uint rows = shape.x;
    uint hidden = shape.y;
    uint stage = shape.z;
    uint taps = shape.w;
    uint groups = grouping.x;
    uint group_size = grouping.y;

    if (vec_mode == 1u) {
        uint vec_cols = hidden >> 2u;
        uint vec_col = gid.x;
        uint t = gid.y;
        if (vec_col >= vec_cols || t >= rows) {
            return;
        }
        uint local_t = grouping.w > 0u ? (t % grouping.w) : t;
        uint c = vec_col * 4u;
        uint row_stride = grouping.z * taps * groups;
        uint slice = stage * taps * groups;
        uint group = c / group_size;
        float4 total = float4(0.0f);
        for (uint tap = 0u; tap < taps; ++tap) {
            if (tap > local_t) {
                continue;
            }
            ushort4 b16 = *reinterpret_cast<device const ushort4*>(
                base + ulong(stage * taps + tap) * hidden + c);
            float4 bw = float4(
                dflash_bf16_to_f32(b16.x),
                dflash_bf16_to_f32(b16.y),
                dflash_bf16_to_f32(b16.z),
                dflash_bf16_to_f32(b16.w));
            float dyn = dynamic[ulong(t) * row_stride + slice + tap * groups + group];
            float4 w = bw + float4(dyn);
            float4 x = *reinterpret_cast<device const float4*>(
                input + ulong(t - tap) * hidden + c);
            total = fma(w, x, total);
        }
        ulong off = ulong(t) * hidden + c;
        float4 res = *reinterpret_cast<device const float4*>(residual + off);
        *reinterpret_cast<device float4*>(out + off) = res + total;
        return;
    }

    uint index = gid.x;
    if (index >= rows * hidden) {
        return;
    }

    uint t = index / hidden;
    uint local_t = grouping.w > 0u ? (t % grouping.w) : t;
    uint c = index % hidden;
    uint row_stride = grouping.z * taps * groups;
    uint slice = stage * taps * groups;
    uint group = c / group_size;

    float total = 0.0f;
    for (uint tap = 0; tap < taps; ++tap) {
        if (tap > local_t) {
            continue;
        }
        float weight = dflash_bf16_to_f32(base[(stage * taps + tap) * hidden + c])
            + dynamic[t * row_stride + slice + tap * groups + group];
        total = fma(weight, input[(t - tap) * hidden + c], total);
    }
    out[index] = residual[index] + total;
}

// ---------------------------------------------------------------------------
// The draft attention
// ---------------------------------------------------------------------------
//
// The drafter's block is non-causal: `config.json` sets `is_causal: false`, and
// all eight rows of a block see all eight rows. The reference keeps the parallel
// block self-consistent through the selector's in-order walk, not through a
// causal mask, so a mask here would change what the drafter proposes rather
// than merely making it cheaper.
//
// Each row's context is a ring of `window` slots per key-value head, plus the
// block's own eight rows. The ring slot a token occupies is its position modulo
// the window, so a long run keeps exactly one window of history rather than
// growing. A slot is written by the context commit, never by the block forward,
// which keeps this kernel read-only over both its context and its block rows.

// The rotary rotation of one row's query or key, in place.
//
// The drafter's rope rotates **neighbouring pairs** of head dimensions, not the
// two halves of a head: pair `p` is `(d[2p], d[2p+1])`, and the host has already
// filled the cosine and sine tables for every row and pair from the checkpoint's
// `rope_parameters.rope_theta`. The tables are passed rather than recomputed
// because the reference builds them once per block and shares them across layers,
// and recomputing a transcendental per lane per layer is the one cost here that
// a decode block cannot amortize.
kernel void dflash_draft_rope(device const float* x [[buffer(0)]],       // [rows, heads, head_dim]
                              device float* out [[buffer(1)]],           // [rows, heads, head_dim]
                              device const float* cos [[buffer(2)]],     // [rows, pairs]
                              device const float* sin [[buffer(3)]],     // [rows, pairs]
                              constant uint4& dims [[buffer(4)]],         // (rows, heads, head_dim, pairs)
                              uint index [[thread_position_in_grid]]) {
    uint rows = dims.x;
    uint heads = dims.y;
    uint head_dim = dims.z;
    uint pairs = dims.w;
    uint per_row = heads * head_dim;
    if (index >= rows * per_row || head_dim == 0u) {
        return;
    }

    uint row = index / per_row;
    uint rest = index % per_row;
    uint dim = rest % head_dim;
    // Qwen3 `rotate_half`: pair `d` (`0 <= d < pairs`) rotates `(d, d + pairs)`.
    if (dim < pairs && (dim + pairs) < head_dim) {
        float c = cos[row * pairs + dim];
        float s = sin[row * pairs + dim];
        float x0 = x[index];
        float x1 = x[index + pairs];
        out[index] = x0 * c - x1 * s;
        out[index + pairs] = x1 * c + x0 * s;
    } else if (dim >= 2u * pairs) {
        out[index] = x[index];
    }
}

// The draft block attention, non-causal over the block and over the ring.
//
// `q` is `[rows, query_heads, head_dim]` after its per-head norm and rotary.
// `keys` and `values` are `[window, kv_heads, head_dim]` rings holding the
// committed context, and `block_keys`/`block_values` are `[rows, kv_heads,
// head_dim]` holding this block's own rows, which the ring does not yet.
//
// A row sees the live ring slots and all eight of its own block's rows. Key
// heads are shared by `query_heads / kv_heads` query heads, so one query head's
// key head is resolved once and reused across the group.
//
// The softmax is the two-pass form the reference uses: a maximum pass then an
// accumulate pass, over the same visible set, so a row whose scores are all
// finite and large does not overflow and one whose scores are all `-inf`
// produces zeros rather than a NaN.
constant uint DRAFT_ATTENTION_LANES = 32;
constant uint DRAFT_NORM_LANES = 256;

kernel void dflash_draft_attention(device const float* q [[buffer(0)]],            // [rows, qheads, head_dim]
                                   device const float* keys [[buffer(1)]],         // [window, kheads, head_dim] (float or ushort bf16)
                                   device const float* values [[buffer(2)]],       // [window, kheads, head_dim] (float or ushort bf16)
                                   device const float* block_keys [[buffer(3)]],   // [rows, kheads, head_dim]
                                   device const float* block_values [[buffer(4)]], // [rows, kheads, head_dim]
                                   device float* out [[buffer(5)]],                // [rows, qheads, head_dim]
                                   constant uint4& dims [[buffer(6)]],             // (rows, qheads, head_dim, window)
                                   constant uint2& shape [[buffer(7)]],            // (kheads, context_rows)
                                   constant float& scale [[buffer(8)]],
                                   constant uint& flags [[buffer(9)]],             // bits[0..1]: 0=fp32 ring, 1=bf16 2-row/tg, 2=bf16 1-row/head; bit[2]: causal block
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint qheads = dims.y;
    uint head_dim = dims.z;
    uint kheads = shape.x;
    uint context = shape.y;
    if (kheads == 0u) {
        return;
    }

    uint ring_mode = flags & 3u;
    bool is_causal = (flags & 4u) != 0u;
    uint repeat = qheads / kheads;
    uint visible = context + rows;

    // Shared-KV GQA repeat == 3 fast paths (`head_dim == 128`, e.g., `24 Q / 8 KV`):
    // 8-simdgroup (`256`-thread) Split-KV online softmax streaming each KV slot once
    // across all 3 query heads of a KV group instead of dropping onto the 1-warp loop.
    if (ring_mode == 1u && head_dim == 128u && repeat == 3u && qheads == kheads * 3u) {
        constexpr uint GQA3_SG = 8u;
        uint t0 = group.x * 2u;
        uint t1 = t0 + 1u;
        bool has_t1 = t1 < rows;
        uint kvh = group.y;
        uint sg = lane >> 5u;
        uint sl = lane & 31u;
        if (t0 >= rows || kvh >= kheads || sg >= GQA3_SG) {
            return;
        }
        uint h0 = kvh * 3u;
        uint vis0 = is_causal ? (context + t0 + 1u) : visible;
        uint vis1 = is_causal ? (context + t1 + 1u) : visible;
        uint vis_max = has_t1 ? vis1 : vis0;
        if (vis_max == 0u) {
            if (sg == 0u) {
                #pragma unroll
                for (uint qi = 0u; qi < 3u; ++qi) {
                    device float* orow = out + (ulong(t0) * qheads + (h0 + qi)) * 128ul;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            } else if (sg == 1u && has_t1) {
                #pragma unroll
                for (uint qi = 0u; qi < 3u; ++qi) {
                    device float* orow = out + (ulong(t1) * qheads + (h0 + qi)) * 128ul;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            }
            return;
        }
        device const ushort* ring_k_bf16 = reinterpret_cast<device const ushort*>(keys);
        device const ushort* ring_v_bf16 = reinterpret_cast<device const ushort*>(values);
        const float scale_log2e = scale * 1.4426950408889634f;
        float4 qv0[3];
        float4 acc0[3];
        float rmax0[3];
        float denom0[3];
        float4 qv1[3];
        float4 acc1[3];
        float rmax1[3];
        float denom1[3];
        #pragma unroll
        for (uint qi = 0u; qi < 3u; ++qi) {
            device const float* qrow0 = q + (ulong(t0) * qheads + (h0 + qi)) * 128ul;
            qv0[qi] = reinterpret_cast<device const float4*>(qrow0)[sl] * scale_log2e;
            acc0[qi] = float4(0.0f);
            rmax0[qi] = -INFINITY;
            denom0[qi] = 0.0f;
            if (has_t1) {
                device const float* qrow1 = q + (ulong(t1) * qheads + (h0 + qi)) * 128ul;
                qv1[qi] = reinterpret_cast<device const float4*>(qrow1)[sl] * scale_log2e;
            } else {
                qv1[qi] = float4(0.0f);
            }
            acc1[qi] = float4(0.0f);
            rmax1[qi] = -INFINITY;
            denom1[qi] = 0.0f;
        }
        for (uint j = sg; j < vis_max; j += GQA3_SG) {
            float4 kv;
            float4 vv;
            if (j < context) {
                ulong off = (ulong(j) * kheads + kvh) * 128ul;
                ushort4 kb = reinterpret_cast<device const ushort4*>(ring_k_bf16 + off)[sl];
                ushort4 vb = reinterpret_cast<device const ushort4*>(ring_v_bf16 + off)[sl];
                kv = float4(
                    dflash_bf16_to_f32(kb.x),
                    dflash_bf16_to_f32(kb.y),
                    dflash_bf16_to_f32(kb.z),
                    dflash_bf16_to_f32(kb.w));
                vv = float4(
                    dflash_bf16_to_f32(vb.x),
                    dflash_bf16_to_f32(vb.y),
                    dflash_bf16_to_f32(vb.z),
                    dflash_bf16_to_f32(vb.w));
            } else {
                ulong boff = (ulong(j - context) * kheads + kvh) * 128ul;
                kv = reinterpret_cast<device const float4*>(block_keys + boff)[sl];
                vv = reinterpret_cast<device const float4*>(block_values + boff)[sl];
            }
            if (j < vis0) {
                #pragma unroll
                for (uint qi = 0u; qi < 3u; ++qi) {
                    float partial = fma(qv0[qi].x, kv.x, fma(qv0[qi].y, kv.y, fma(qv0[qi].z, kv.z, qv0[qi].w * kv.w)));
                    float score = simd_sum(partial);
                    if (score > rmax0[qi]) {
                        float rescale = (denom0[qi] > 0.0f) ? fast::exp2(rmax0[qi] - score) : 0.0f;
                        denom0[qi] = fma(denom0[qi], rescale, 1.0f);
                        acc0[qi] = fma(acc0[qi], float4(rescale), vv);
                        rmax0[qi] = score;
                    } else {
                        float weight = fast::exp2(score - rmax0[qi]);
                        denom0[qi] += weight;
                        acc0[qi] = fma(float4(weight), vv, acc0[qi]);
                    }
                }
            }
            if (has_t1 && j < vis1) {
                #pragma unroll
                for (uint qi = 0u; qi < 3u; ++qi) {
                    float partial = fma(qv1[qi].x, kv.x, fma(qv1[qi].y, kv.y, fma(qv1[qi].z, kv.z, qv1[qi].w * kv.w)));
                    float score = simd_sum(partial);
                    if (score > rmax1[qi]) {
                        float rescale = (denom1[qi] > 0.0f) ? fast::exp2(rmax1[qi] - score) : 0.0f;
                        denom1[qi] = fma(denom1[qi], rescale, 1.0f);
                        acc1[qi] = fma(acc1[qi], float4(rescale), vv);
                        rmax1[qi] = score;
                    } else {
                        float weight = fast::exp2(score - rmax1[qi]);
                        denom1[qi] += weight;
                        acc1[qi] = fma(float4(weight), vv, acc1[qi]);
                    }
                }
            }
        }
        threadgroup float4 sm_acc[2][GQA3_SG][32];
        threadgroup float sm_max[2][GQA3_SG];
        threadgroup float sm_den[2][GQA3_SG];
        #pragma unroll
        for (uint qi = 0u; qi < 3u; ++qi) {
            sm_acc[0][sg][sl] = acc0[qi];
            sm_acc[1][sg][sl] = acc1[qi];
            if (sl == 0u) {
                sm_max[0][sg] = rmax0[qi];
                sm_den[0][sg] = denom0[qi];
                sm_max[1][sg] = rmax1[qi];
                sm_den[1][sg] = denom1[qi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u || (sg == 1u && has_t1)) {
                uint r_idx = sg;
                uint row_out = t0 + r_idx;
                float gmax = -INFINITY;
                #pragma unroll
                for (uint s = 0u; s < GQA3_SG; ++s) {
                    if (sm_den[r_idx][s] > 0.0f) {
                        gmax = max(gmax, sm_max[r_idx][s]);
                    }
                }
                float gden = 0.0f;
                float4 gacc = float4(0.0f);
                #pragma unroll
                for (uint s = 0u; s < GQA3_SG; ++s) {
                    if (sm_den[r_idx][s] > 0.0f) {
                        float w = fast::exp2(sm_max[r_idx][s] - gmax);
                        gden = fma(sm_den[r_idx][s], w, gden);
                        gacc = fma(sm_acc[r_idx][s][sl], float4(w), gacc);
                    }
                }
                float inv = gden > 0.0f ? 1.0f / gden : 0.0f;
                device float* orow = out + (ulong(row_out) * qheads + (h0 + qi)) * 128ul;
                reinterpret_cast<device float4*>(orow)[sl] = gacc * inv;
            }
            if (qi < 2u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    if ((ring_mode == 3u || ring_mode == 0u) && head_dim == 128u && repeat == 3u && qheads == kheads * 3u) {
        constexpr uint GQA3_SG = 8u;
        uint t = group.x;
        uint kvh = group.y;
        uint sg = lane >> 5u;
        uint sl = lane & 31u;
        if (t >= rows || kvh >= kheads || sg >= GQA3_SG) {
            return;
        }
        uint h0 = kvh * 3u;
        uint row_vis = is_causal ? (context + t + 1u) : visible;
        if (row_vis == 0u) {
            if (sg == 0u) {
                #pragma unroll
                for (uint qi = 0u; qi < 3u; ++qi) {
                    device float* orow = out + (ulong(t) * qheads + (h0 + qi)) * 128ul;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            }
            return;
        }
        device const ushort* ring_k_bf16 = reinterpret_cast<device const ushort*>(keys);
        device const ushort* ring_v_bf16 = reinterpret_cast<device const ushort*>(values);
        const float scale_log2e = scale * 1.4426950408889634f;
        float4 qv[3];
        float4 acc[3];
        float rmax[3];
        float denom[3];
        #pragma unroll
        for (uint qi = 0u; qi < 3u; ++qi) {
            device const float* qrow = q + (ulong(t) * qheads + (h0 + qi)) * 128ul;
            qv[qi] = reinterpret_cast<device const float4*>(qrow)[sl] * scale_log2e;
            acc[qi] = float4(0.0f);
            rmax[qi] = -INFINITY;
            denom[qi] = 0.0f;
        }
        for (uint j = sg; j < row_vis; j += GQA3_SG) {
            float4 kv;
            float4 vv;
            if (j < context && ring_mode == 3u) {
                ulong off = (ulong(j) * kheads + kvh) * 128ul;
                ushort4 kb = reinterpret_cast<device const ushort4*>(ring_k_bf16 + off)[sl];
                ushort4 vb = reinterpret_cast<device const ushort4*>(ring_v_bf16 + off)[sl];
                kv = float4(
                    dflash_bf16_to_f32(kb.x),
                    dflash_bf16_to_f32(kb.y),
                    dflash_bf16_to_f32(kb.z),
                    dflash_bf16_to_f32(kb.w));
                vv = float4(
                    dflash_bf16_to_f32(vb.x),
                    dflash_bf16_to_f32(vb.y),
                    dflash_bf16_to_f32(vb.z),
                    dflash_bf16_to_f32(vb.w));
            } else {
                device const float* krow = (j < context)
                    ? keys + (ulong(j) * kheads + kvh) * 128ul
                    : block_keys + (ulong(j - context) * kheads + kvh) * 128ul;
                device const float* vrow = (j < context)
                    ? values + (ulong(j) * kheads + kvh) * 128ul
                    : block_values + (ulong(j - context) * kheads + kvh) * 128ul;
                kv = reinterpret_cast<device const float4*>(krow)[sl];
                vv = reinterpret_cast<device const float4*>(vrow)[sl];
            }
            #pragma unroll
            for (uint qi = 0u; qi < 3u; ++qi) {
                float partial = fma(qv[qi].x, kv.x, fma(qv[qi].y, kv.y, fma(qv[qi].z, kv.z, qv[qi].w * kv.w)));
                float score = simd_sum(partial);
                if (score > rmax[qi]) {
                    float rescale = (denom[qi] > 0.0f) ? fast::exp2(rmax[qi] - score) : 0.0f;
                    denom[qi] = fma(denom[qi], rescale, 1.0f);
                    acc[qi] = fma(acc[qi], float4(rescale), vv);
                    rmax[qi] = score;
                } else {
                    float weight = fast::exp2(score - rmax[qi]);
                    denom[qi] += weight;
                    acc[qi] = fma(float4(weight), vv, acc[qi]);
                }
            }
        }
        threadgroup float4 sm_acc[GQA3_SG][32];
        threadgroup float sm_max[GQA3_SG];
        threadgroup float sm_den[GQA3_SG];
        #pragma unroll
        for (uint qi = 0u; qi < 3u; ++qi) {
            sm_acc[sg][sl] = acc[qi];
            if (sl == 0u) {
                sm_max[sg] = rmax[qi];
                sm_den[sg] = denom[qi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float gmax = -INFINITY;
                #pragma unroll
                for (uint s = 0u; s < GQA3_SG; ++s) {
                    if (sm_den[s] > 0.0f) {
                        gmax = max(gmax, sm_max[s]);
                    }
                }
                float gden = 0.0f;
                float4 gacc = float4(0.0f);
                #pragma unroll
                for (uint s = 0u; s < GQA3_SG; ++s) {
                    if (sm_den[s] > 0.0f) {
                        float w = fast::exp2(sm_max[s] - gmax);
                        gden = fma(sm_den[s], w, gden);
                        gacc = fma(sm_acc[s][sl], float4(w), gacc);
                    }
                }
                float inv = gden > 0.0f ? 1.0f / gden : 0.0f;
                device float* orow = out + (ulong(t) * qheads + (h0 + qi)) * 128ul;
                reinterpret_cast<device float4*>(orow)[sl] = gacc * inv;
            }
            if (qi < 2u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Shared-KV 2-row-per-threadgroup + BF16 ring fast path (`ring_mode == 1u`):
    // Dispatched as `(ceil_div(rows, 2), qheads / 4, 256)` for any GQA ratio that is
    // a multiple of 4 (`repeat = 4, 8, 16, ...`). Each threadgroup streams the compact
    // BF16 ring (`ushort4`) once across 2 query rows x 4 query heads = 8 query vectors.
    if (ring_mode == 1u && head_dim == 128u && repeat >= 4u && (repeat & 3u) == 0u && qheads == kheads * repeat) {
        constexpr uint GQA4_SG = 8u;
        uint head_groups = qheads >> 2u;
        uint t0 = group.x * 2u;
        uint t1 = t0 + 1u;
        bool has_t1 = t1 < rows;
        uint hg = group.y;
        uint sg = lane >> 5u;
        uint sl = lane & 31u;
        if (t0 >= rows || hg >= head_groups || sg >= GQA4_SG) {
            return;
        }
        uint h0 = hg * 4u;
        uint kvh = h0 / repeat;
        uint vis0 = is_causal ? (context + t0 + 1u) : visible;
        uint vis1 = is_causal ? (context + t1 + 1u) : visible;
        uint vis_max = has_t1 ? vis1 : vis0;
        if (vis_max == 0u) {
            if (sg == 0u) {
                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    device float* orow = out + (ulong(t0) * qheads + (h0 + qi)) * 128ul;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            } else if (sg == 1u && has_t1) {
                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    device float* orow = out + (ulong(t1) * qheads + (h0 + qi)) * 128ul;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            }
            return;
        }

        device const ushort* ring_k_bf16 = reinterpret_cast<device const ushort*>(keys);
        device const ushort* ring_v_bf16 = reinterpret_cast<device const ushort*>(values);
        const float scale_log2e = scale * 1.4426950408889634f;

        float4 qv0[4];
        float4 acc0[4];
        float rmax0[4];
        float denom0[4];
        float4 qv1[4];
        float4 acc1[4];
        float rmax1[4];
        float denom1[4];
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            device const float* qrow0 = q + (ulong(t0) * qheads + (h0 + qi)) * 128ul;
            qv0[qi] = reinterpret_cast<device const float4*>(qrow0)[sl] * scale_log2e;
            acc0[qi] = float4(0.0f);
            rmax0[qi] = -INFINITY;
            denom0[qi] = 0.0f;
            if (has_t1) {
                device const float* qrow1 = q + (ulong(t1) * qheads + (h0 + qi)) * 128ul;
                qv1[qi] = reinterpret_cast<device const float4*>(qrow1)[sl] * scale_log2e;
            } else {
                qv1[qi] = float4(0.0f);
            }
            acc1[qi] = float4(0.0f);
            rmax1[qi] = -INFINITY;
            denom1[qi] = 0.0f;
        }

        for (uint j = sg; j < vis_max; j += GQA4_SG) {
            float4 kv;
            float4 vv;
            if (j < context) {
                ulong off = (ulong(j) * kheads + kvh) * 128ul;
                ushort4 kb = reinterpret_cast<device const ushort4*>(ring_k_bf16 + off)[sl];
                ushort4 vb = reinterpret_cast<device const ushort4*>(ring_v_bf16 + off)[sl];
                kv = float4(
                    dflash_bf16_to_f32(kb.x),
                    dflash_bf16_to_f32(kb.y),
                    dflash_bf16_to_f32(kb.z),
                    dflash_bf16_to_f32(kb.w));
                vv = float4(
                    dflash_bf16_to_f32(vb.x),
                    dflash_bf16_to_f32(vb.y),
                    dflash_bf16_to_f32(vb.z),
                    dflash_bf16_to_f32(vb.w));
            } else {
                ulong boff = (ulong(j - context) * kheads + kvh) * 128ul;
                kv = reinterpret_cast<device const float4*>(block_keys + boff)[sl];
                vv = reinterpret_cast<device const float4*>(block_values + boff)[sl];
            }

            // `score` is uniform across all 32 lanes of the simdgroup, so lazy-max
            // rescaling is warp-uniform and avoids ~98% of rescale exp2 + vector muls.
            if (j < vis0) {
                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    float partial = fma(qv0[qi].x, kv.x, fma(qv0[qi].y, kv.y, fma(qv0[qi].z, kv.z, qv0[qi].w * kv.w)));
                    float score = simd_sum(partial);
                    if (score > rmax0[qi]) {
                        float rescale = (denom0[qi] > 0.0f) ? fast::exp2(rmax0[qi] - score) : 0.0f;
                        denom0[qi] = fma(denom0[qi], rescale, 1.0f);
                        acc0[qi] = fma(acc0[qi], float4(rescale), vv);
                        rmax0[qi] = score;
                    } else {
                        float weight = fast::exp2(score - rmax0[qi]);
                        denom0[qi] += weight;
                        acc0[qi] = fma(float4(weight), vv, acc0[qi]);
                    }
                }
            }
            if (has_t1 && j < vis1) {
                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    float partial = fma(qv1[qi].x, kv.x, fma(qv1[qi].y, kv.y, fma(qv1[qi].z, kv.z, qv1[qi].w * kv.w)));
                    float score = simd_sum(partial);
                    if (score > rmax1[qi]) {
                        float rescale = (denom1[qi] > 0.0f) ? fast::exp2(rmax1[qi] - score) : 0.0f;
                        denom1[qi] = fma(denom1[qi], rescale, 1.0f);
                        acc1[qi] = fma(acc1[qi], float4(rescale), vv);
                        rmax1[qi] = score;
                    } else {
                        float weight = fast::exp2(score - rmax1[qi]);
                        denom1[qi] += weight;
                        acc1[qi] = fma(float4(weight), vv, acc1[qi]);
                    }
                }
            }
        }

        threadgroup float4 sm_acc[2][GQA4_SG][32];
        threadgroup float sm_max[2][GQA4_SG];
        threadgroup float sm_den[2][GQA4_SG];
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            sm_acc[0][sg][sl] = acc0[qi];
            sm_acc[1][sg][sl] = acc1[qi];
            if (sl == 0u) {
                sm_max[0][sg] = rmax0[qi];
                sm_den[0][sg] = denom0[qi];
                sm_max[1][sg] = rmax1[qi];
                sm_den[1][sg] = denom1[qi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u || (sg == 1u && has_t1)) {
                uint r_idx = sg;
                uint row_out = t0 + r_idx;
                float gmax = -INFINITY;
                #pragma unroll
                for (uint s = 0u; s < GQA4_SG; ++s) {
                    if (sm_den[r_idx][s] > 0.0f) {
                        gmax = max(gmax, sm_max[r_idx][s]);
                    }
                }
                float gden = 0.0f;
                float4 gacc = float4(0.0f);
                #pragma unroll
                for (uint s = 0u; s < GQA4_SG; ++s) {
                    if (sm_den[r_idx][s] > 0.0f) {
                        float w = fast::exp2(sm_max[r_idx][s] - gmax);
                        gden = fma(sm_den[r_idx][s], w, gden);
                        gacc = fma(sm_acc[r_idx][s][sl], float4(w), gacc);
                    }
                }
                float inv = gden > 0.0f ? 1.0f / gden : 0.0f;
                device float* orow = out + (ulong(row_out) * qheads + (h0 + qi)) * 128ul;
                reinterpret_cast<device float4*>(orow)[sl] = gacc * inv;
            }
            if (qi < 3u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // High-occupancy 1-row-per-threadgroup + BF16 ring fast path (`ring_mode == 3u`):
    // Dispatched as `(rows, qheads / 4, 256)` for long rings (`context >= 512`) so
    // `rows = 8, qheads = 16` launches `32` TGs instead of `16` (filling wide 40c GPUs)
    // at half the VGPR and SRAM footprint (`4 KiB` vs `8 KiB`).
    if (ring_mode == 3u && head_dim == 128u && repeat >= 4u && (repeat & 3u) == 0u && qheads == kheads * repeat) {
        constexpr uint GQA4_SG = 8u;
        uint head_groups = qheads >> 2u;
        uint t = group.x;
        uint hg = group.y;
        uint sg = lane >> 5u;
        uint sl = lane & 31u;
        if (t >= rows || hg >= head_groups || sg >= GQA4_SG) {
            return;
        }
        uint h0 = hg * 4u;
        uint kvh = h0 / repeat;
        uint row_vis = is_causal ? (context + t + 1u) : visible;
        if (row_vis == 0u) {
            if (sg == 0u) {
                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    device float* orow = out + (ulong(t) * qheads + (h0 + qi)) * 128ul;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            }
            return;
        }
        device const ushort* ring_k_bf16 = reinterpret_cast<device const ushort*>(keys);
        device const ushort* ring_v_bf16 = reinterpret_cast<device const ushort*>(values);
        const float scale_log2e = scale * 1.4426950408889634f;
        float4 qv[4];
        float4 acc[4];
        float rmax[4];
        float denom[4];
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            device const float* qrow = q + (ulong(t) * qheads + (h0 + qi)) * 128ul;
            qv[qi] = reinterpret_cast<device const float4*>(qrow)[sl] * scale_log2e;
            acc[qi] = float4(0.0f);
            rmax[qi] = -INFINITY;
            denom[qi] = 0.0f;
        }
        for (uint j = sg; j < row_vis; j += GQA4_SG) {
            float4 kv;
            float4 vv;
            if (j < context) {
                ulong off = (ulong(j) * kheads + kvh) * 128ul;
                ushort4 kb = reinterpret_cast<device const ushort4*>(ring_k_bf16 + off)[sl];
                ushort4 vb = reinterpret_cast<device const ushort4*>(ring_v_bf16 + off)[sl];
                kv = float4(
                    dflash_bf16_to_f32(kb.x),
                    dflash_bf16_to_f32(kb.y),
                    dflash_bf16_to_f32(kb.z),
                    dflash_bf16_to_f32(kb.w));
                vv = float4(
                    dflash_bf16_to_f32(vb.x),
                    dflash_bf16_to_f32(vb.y),
                    dflash_bf16_to_f32(vb.z),
                    dflash_bf16_to_f32(vb.w));
            } else {
                ulong boff = (ulong(j - context) * kheads + kvh) * 128ul;
                kv = reinterpret_cast<device const float4*>(block_keys + boff)[sl];
                vv = reinterpret_cast<device const float4*>(block_values + boff)[sl];
            }
            #pragma unroll
            for (uint qi = 0u; qi < 4u; ++qi) {
                float partial = fma(qv[qi].x, kv.x, fma(qv[qi].y, kv.y, fma(qv[qi].z, kv.z, qv[qi].w * kv.w)));
                float score = simd_sum(partial);
                if (score > rmax[qi]) {
                    float rescale = (denom[qi] > 0.0f) ? fast::exp2(rmax[qi] - score) : 0.0f;
                    denom[qi] = fma(denom[qi], rescale, 1.0f);
                    acc[qi] = fma(acc[qi], float4(rescale), vv);
                    rmax[qi] = score;
                } else {
                    float weight = fast::exp2(score - rmax[qi]);
                    denom[qi] += weight;
                    acc[qi] = fma(float4(weight), vv, acc[qi]);
                }
            }
        }
        threadgroup float4 sm_acc[GQA4_SG][32];
        threadgroup float sm_max[GQA4_SG];
        threadgroup float sm_den[GQA4_SG];
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            sm_acc[sg][sl] = acc[qi];
            if (sl == 0u) {
                sm_max[sg] = rmax[qi];
                sm_den[sg] = denom[qi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float gmax = -INFINITY;
                #pragma unroll
                for (uint s = 0u; s < GQA4_SG; ++s) {
                    if (sm_den[s] > 0.0f) {
                        gmax = max(gmax, sm_max[s]);
                    }
                }
                float gden = 0.0f;
                float4 gacc = float4(0.0f);
                #pragma unroll
                for (uint s = 0u; s < GQA4_SG; ++s) {
                    if (sm_den[s] > 0.0f) {
                        float w = fast::exp2(sm_max[s] - gmax);
                        gden = fma(sm_den[s], w, gden);
                        gacc = fma(sm_acc[s][sl], float4(w), gacc);
                    }
                }
                float inv = gden > 0.0f ? 1.0f / gden : 0.0f;
                device float* orow = out + (ulong(t) * qheads + (h0 + qi)) * 128ul;
                reinterpret_cast<device float4*>(orow)[sl] = gacc * inv;
            }
            if (qi < 3u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    uint t = group.x;
    uint h = group.y;
    if (t >= rows) {
        return;
    }

    // Fast path: 8-simdgroup split-K 1-pass online softmax + 4-way GQA sharing
    // in registers for `head_dim == 128, repeat % 4 == 0` with FP32 rings
    // (dispatched as `(rows, qheads / 4, 256)`).
    if (ring_mode == 0u && head_dim == 128u && repeat >= 4u && (repeat & 3u) == 0u && qheads == kheads * repeat) {
        constexpr uint GQA4_SG = 8u;
        uint head_groups = qheads >> 2u;
        uint hg = group.y;
        uint sg = lane >> 5u;
        uint sl = lane & 31u;
        if (t >= rows || hg >= head_groups || sg >= GQA4_SG) {
            return;
        }
        uint h0 = hg * 4u;
        uint kvh = h0 / repeat;
        uint row_vis = is_causal ? (context + t + 1u) : visible;
        if (row_vis == 0u) {
            if (sg == 0u) {
                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    device float* orow = out + (ulong(t) * qheads + (h0 + qi)) * 128u;
                    reinterpret_cast<device float4*>(orow)[sl] = float4(0.0f);
                }
            }
            return;
        }
        const float scale_log2e = scale * 1.4426950408889634f;
        float4 qv[4];
        float4 acc[4];
        float rmax[4];
        float denom[4];
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            device const float* qrow = q + (ulong(t) * qheads + (h0 + qi)) * 128u;
            qv[qi] = reinterpret_cast<device const float4*>(qrow)[sl] * scale_log2e;
            acc[qi] = float4(0.0f);
            rmax[qi] = -INFINITY;
            denom[qi] = 0.0f;
        }
        for (uint j = sg; j < row_vis; j += GQA4_SG) {
            device const float* krow = (j < context)
                ? keys + (ulong(j) * kheads + kvh) * 128u
                : block_keys + (ulong(j - context) * kheads + kvh) * 128u;
            device const float* vrow = (j < context)
                ? values + (ulong(j) * kheads + kvh) * 128u
                : block_values + (ulong(j - context) * kheads + kvh) * 128u;
            float4 kv = reinterpret_cast<device const float4*>(krow)[sl];
            float4 vv = reinterpret_cast<device const float4*>(vrow)[sl];
            #pragma unroll
            for (uint qi = 0u; qi < 4u; ++qi) {
                float partial = fma(qv[qi].x, kv.x, fma(qv[qi].y, kv.y, fma(qv[qi].z, kv.z, qv[qi].w * kv.w)));
                float score = simd_sum(partial);
                if (score > rmax[qi]) {
                    float rescale = (denom[qi] > 0.0f) ? fast::exp2(rmax[qi] - score) : 0.0f;
                    denom[qi] = fma(denom[qi], rescale, 1.0f);
                    acc[qi] = fma(acc[qi], float4(rescale), vv);
                    rmax[qi] = score;
                } else {
                    float weight = fast::exp2(score - rmax[qi]);
                    denom[qi] += weight;
                    acc[qi] = fma(float4(weight), vv, acc[qi]);
                }
            }
        }
        threadgroup float4 sm_acc[GQA4_SG][32];
        threadgroup float sm_max[GQA4_SG];
        threadgroup float sm_den[GQA4_SG];
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            sm_acc[sg][sl] = acc[qi];
            if (sl == 0u) {
                sm_max[sg] = rmax[qi];
                sm_den[sg] = denom[qi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float gmax = -INFINITY;
                #pragma unroll
                for (uint s = 0u; s < GQA4_SG; ++s) {
                    if (sm_den[s] > 0.0f) {
                        gmax = max(gmax, sm_max[s]);
                    }
                }
                float gden = 0.0f;
                float4 gacc = float4(0.0f);
                #pragma unroll
                for (uint s = 0u; s < GQA4_SG; ++s) {
                    if (sm_den[s] > 0.0f) {
                        float w = fast::exp2(sm_max[s] - gmax);
                        gden = fma(sm_den[s], w, gden);
                        gacc = fma(sm_acc[s][sl], float4(w), gacc);
                    }
                }
                float inv = gden > 0.0f ? 1.0f / gden : 0.0f;
                device float* orow = out + (ulong(t) * qheads + (h0 + qi)) * 128u;
                reinterpret_cast<device float4*>(orow)[sl] = gacc * inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (t >= rows || h >= qheads || kheads == 0u || lane >= DRAFT_ATTENTION_LANES) {
        return;
    }

    uint kvh = h / repeat;
    uint row_vis = is_causal ? (context + t + 1u) : visible;
    device float* orow = out + (ulong(t) * qheads + h) * head_dim;
    if (row_vis == 0u) {
        for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
            orow[d] = 0.0f;
        }
        return;
    }

    device const float* qrow = q + (ulong(t) * qheads + h) * head_dim;
    device const ushort* ring_k_bf16 = reinterpret_cast<device const ushort*>(keys);
    device const ushort* ring_v_bf16 = reinterpret_cast<device const ushort*>(values);
    if (head_dim == 128u) {
        float4 qv = reinterpret_cast<device const float4*>(qrow)[lane];
        float running_max = -INFINITY;
        for (uint j = 0; j < row_vis; ++j) {
            float4 kv;
            if (j < context && ring_mode == 2u) {
                ulong off = (ulong(j) * kheads + kvh) * 128ul;
                ushort4 kb = reinterpret_cast<device const ushort4*>(ring_k_bf16 + off)[lane];
                kv = float4(
                    dflash_bf16_to_f32(kb.x),
                    dflash_bf16_to_f32(kb.y),
                    dflash_bf16_to_f32(kb.z),
                    dflash_bf16_to_f32(kb.w));
            } else {
                device const float* krow = (j < context)
                    ? keys + (ulong(j) * kheads + kvh) * 128u
                    : block_keys + (ulong(j - context) * kheads + kvh) * 128u;
                kv = reinterpret_cast<device const float4*>(krow)[lane];
            }
            float partial = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            float dot = simd_sum(partial);
            running_max = max(running_max, dot * scale);
        }

        float4 acc = float4(0.0f);
        float denominator = 0.0f;
        for (uint j = 0; j < row_vis; ++j) {
            float4 kv;
            float4 vv;
            if (j < context && ring_mode == 2u) {
                ulong off = (ulong(j) * kheads + kvh) * 128ul;
                ushort4 kb = reinterpret_cast<device const ushort4*>(ring_k_bf16 + off)[lane];
                ushort4 vb = reinterpret_cast<device const ushort4*>(ring_v_bf16 + off)[lane];
                kv = float4(
                    dflash_bf16_to_f32(kb.x),
                    dflash_bf16_to_f32(kb.y),
                    dflash_bf16_to_f32(kb.z),
                    dflash_bf16_to_f32(kb.w));
                vv = float4(
                    dflash_bf16_to_f32(vb.x),
                    dflash_bf16_to_f32(vb.y),
                    dflash_bf16_to_f32(vb.z),
                    dflash_bf16_to_f32(vb.w));
            } else {
                device const float* krow = (j < context)
                    ? keys + (ulong(j) * kheads + kvh) * 128u
                    : block_keys + (ulong(j - context) * kheads + kvh) * 128u;
                device const float* vrow = (j < context)
                    ? values + (ulong(j) * kheads + kvh) * 128u
                    : block_values + (ulong(j - context) * kheads + kvh) * 128u;
                kv = reinterpret_cast<device const float4*>(krow)[lane];
                vv = reinterpret_cast<device const float4*>(vrow)[lane];
            }
            float partial = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            float dot = simd_sum(partial);
            float weight = exp(dot * scale - running_max);
            denominator += weight;
            acc = fma(float4(weight), vv, acc);
        }

        float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane] = acc * inverse;
        return;
    }

    float running_max = -INFINITY;
    for (uint j = 0; j < row_vis; ++j) {
        float partial = 0.0f;
        if (j < context && ring_mode == 2u) {
            ulong off = (ulong(j) * kheads + kvh) * head_dim;
            for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
                partial = fma(qrow[d], dflash_bf16_to_f32(ring_k_bf16[off + d]), partial);
            }
        } else {
            device const float* krow = (j < context)
                ? keys + (ulong(j) * kheads + kvh) * head_dim
                : block_keys + (ulong(j - context) * kheads + kvh) * head_dim;
            for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
                partial = fma(qrow[d], krow[d], partial);
            }
        }
        running_max = max(running_max, simd_sum(partial) * scale);
    }

    for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
        orow[d] = 0.0f;
    }

    float denominator = 0.0f;
    for (uint j = 0; j < row_vis; ++j) {
        float partial = 0.0f;
        if (j < context && ring_mode == 2u) {
            ulong off = (ulong(j) * kheads + kvh) * head_dim;
            for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
                partial = fma(qrow[d], dflash_bf16_to_f32(ring_k_bf16[off + d]), partial);
            }
            float weight = exp(simd_sum(partial) * scale - running_max);
            denominator += weight;
            for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
                orow[d] = fma(weight, dflash_bf16_to_f32(ring_v_bf16[off + d]), orow[d]);
            }
        } else {
            device const float* krow = (j < context)
                ? keys + (ulong(j) * kheads + kvh) * head_dim
                : block_keys + (ulong(j - context) * kheads + kvh) * head_dim;
            for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
                partial = fma(qrow[d], krow[d], partial);
            }
            float weight = exp(simd_sum(partial) * scale - running_max);
            denominator += weight;
            device const float* vrow = (j < context)
                ? values + (ulong(j) * kheads + kvh) * head_dim
                : block_values + (ulong(j - context) * kheads + kvh) * head_dim;
            for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
                orow[d] = fma(weight, vrow[d], orow[d]);
            }
        }
    }

    float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    for (uint d = lane; d < head_dim; d += DRAFT_ATTENTION_LANES) {
        orow[d] *= inverse;
    }
}

// Write a block's own key and value rows into their ring slots.
//
// The ring slot is the row's absolute position modulo the window, so a slot is
// overwritten once the window has moved past it and a run longer than the window
// keeps exactly one window rather than growing without bound. This is the only
// kernel that writes the drafter's rings, which is what makes the attention
// above read-only over them.
kernel void dflash_draft_ring_write(device const float* keys [[buffer(0)]],         // [rows, kheads, head_dim]
                                    device const float* values [[buffer(1)]],       // [rows, kheads, head_dim]
                                    device float* ring_keys [[buffer(2)]],          // [window, kheads, head_dim] (float or ushort bf16)
                                    device float* ring_values [[buffer(3)]],        // [window, kheads, head_dim] (float or ushort bf16)
                                    constant uint4& dims [[buffer(4)]],             // (rows, kheads, head_dim, window)
                                    constant uint& position [[buffer(5)]],
                                    constant uint& is_bf16 [[buffer(6)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    uint rows = dims.x;
    uint kheads = dims.y;
    uint head_dim = dims.z;
    uint window = dims.w;
    uint per_row = kheads * head_dim;
    if (window == 0u) {
        return;
    }

    if (is_bf16 != 0u && ((per_row & 3u) == 0u)) {
        uint vec_cols = per_row >> 2u;
        uint vec_col = gid.x;
        uint row = gid.y;
        if (vec_col >= vec_cols || row >= rows) {
            return;
        }
        uint slot = (position + row) % window;
        ulong src_off = ulong(row) * per_row + ulong(vec_col) * 4ul;
        ulong dst_off = ulong(slot) * per_row + ulong(vec_col) * 4ul;
        float4 kv = *reinterpret_cast<device const float4*>(keys + src_off);
        float4 vv = *reinterpret_cast<device const float4*>(values + src_off);
        device ushort* rk = reinterpret_cast<device ushort*>(ring_keys);
        device ushort* rv = reinterpret_cast<device ushort*>(ring_values);
        *reinterpret_cast<device ushort4*>(rk + dst_off) = ushort4(
            dflash_f32_to_bf16_rne(kv.x),
            dflash_f32_to_bf16_rne(kv.y),
            dflash_f32_to_bf16_rne(kv.z),
            dflash_f32_to_bf16_rne(kv.w));
        *reinterpret_cast<device ushort4*>(rv + dst_off) = ushort4(
            dflash_f32_to_bf16_rne(vv.x),
            dflash_f32_to_bf16_rne(vv.y),
            dflash_f32_to_bf16_rne(vv.z),
            dflash_f32_to_bf16_rne(vv.w));
        return;
    }

    uint index = gid.x;
    if (index >= rows * per_row) {
        return;
    }

    uint row = index / per_row;
    uint rest = index % per_row;
    uint slot = (position + row) % window;
    ulong dst = ulong(slot) * per_row + rest;

    if (is_bf16 != 0u) {
        device ushort* rk = reinterpret_cast<device ushort*>(ring_keys);
        device ushort* rv = reinterpret_cast<device ushort*>(ring_values);
        rk[dst] = dflash_f32_to_bf16_rne(keys[index]);
        rv[dst] = dflash_f32_to_bf16_rne(values[index]);
    } else {
        ring_keys[dst] = keys[index];
        ring_values[dst] = values[index];
    }
}

// The whole-row RMS norm a drafter sublayer starts with.
//
// Parallelized across one threadgroup (`256` threads = `8` simdgroups) per row
// with coalesced reads and writes over bfloat16 norm weights.
kernel void dflash_draft_norm(device const float* x [[buffer(0)]],
                              device const ushort* weight [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant uint2& shape [[buffer(3)]],
                              constant float& eps [[buffer(4)]],
                              device half* out_half [[buffer(5)]],
                              device float* row_sums [[buffer(6)]],
                              constant uint2& f16_cfg [[buffer(7)]], // (mode: 0=f32,1=both,2=f16_only; padded_rows)
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    uint width = shape.x;
    uint rows = shape.y;
    uint row = group.x;
    uint mode = f16_cfg.x;
    uint padded_rows = f16_cfg.y;

    if (mode != 0u && row >= rows) {
        if (row < padded_rows && (width & 63u) == 0u) {
            uint g64_count = width >> 6u;
            uint sub = lane & 15u;
            for (uint g = (lane >> 4u); g < g64_count; g += 16u) {
                ulong hbase = ulong(row) * ulong(width) + ulong(g * 64u + sub * 4u);
                *reinterpret_cast<device half4*>(out_half + hbase) = half4(0.0h);
                if (sub == 0u) {
                    row_sums[g * 16u + row] = 0.0f;
                }
            }
        }
        return;
    }

    if (row >= rows) {
        return;
    }
    device const float* src = x + ulong(row) * width;
    device float* dst = out + ulong(row) * width;

    // Register-cached float4 + ushort4 fast path for aligned drafter widths (`<= 8192`).
    if ((width & 63u) == 0u && width <= 8192u) {
        uint g64_count = width >> 6u;
        uint max_iters = (g64_count + 15u) >> 4u;
        uint g_init = lane >> 4u;
        uint sub = lane & 15u;
        float4 cached[8];
        float total = 0.0f;
        for (uint iter = 0u; iter < max_iters; ++iter) {
            uint g = g_init + iter * 16u;
            if (g < g64_count) {
                uint c = g * 64u + sub * 4u;
                float4 v = *reinterpret_cast<device const float4*>(src + c);
                cached[iter] = v;
                total = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, total))));
            } else {
                cached[iter] = float4(0.0f);
            }
        }
        total = simd_sum(total);
        threadgroup float totals[DRAFT_NORM_LANES / 32];
        if ((lane & 31u) == 0u) {
            totals[lane >> 5u] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((lane >> 5u) == 0u) {
            float s = (lane < (DRAFT_NORM_LANES / 32u)) ? totals[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                totals[0] = rsqrt(s / float(width) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inverse = totals[0];

        for (uint iter = 0u; iter < max_iters; ++iter) {
            uint g = g_init + iter * 16u;
            bool valid_g = g < g64_count;
            uint c = g * 64u + sub * 4u;
            float4 normed = float4(0.0f);
            if (valid_g) {
                ushort4 nw = *reinterpret_cast<device const ushort4*>(weight + c);
                float4 w = float4(
                    dflash_bf16_to_f32(nw.x),
                    dflash_bf16_to_f32(nw.y),
                    dflash_bf16_to_f32(nw.z),
                    dflash_bf16_to_f32(nw.w));
                normed = (cached[iter] * inverse) * w;
                if (mode != 2u) {
                    *reinterpret_cast<device float4*>(dst + c) = normed;
                }
            }
            if (mode != 0u) {
                float gsum = (normed.x + normed.y) + (normed.z + normed.w);
                gsum += simd_shuffle_xor(gsum, ushort(1));
                gsum += simd_shuffle_xor(gsum, ushort(2));
                gsum += simd_shuffle_xor(gsum, ushort(4));
                gsum += simd_shuffle_xor(gsum, ushort(8));
                if (valid_g) {
                    ulong hbase = ulong(row) * ulong(width) + ulong(c);
                    *reinterpret_cast<device half4*>(out_half + hbase) =
                        half4(clamp(normed, float4(-65504.0f), float4(65504.0f)));
                    if (sub == 0u) {
                        row_sums[g * 16u + row] = gsum;
                    }
                }
            }
        }
        return;
    }

    float total = 0.0f;
    for (uint i = lane; i < width; i += DRAFT_NORM_LANES) {
        float v = src[i];
        total = fma(v, v, total);
    }
    total = simd_sum(total);
    threadgroup float totals[DRAFT_NORM_LANES / 32];
    if ((lane % 32u) == 0u) {
        totals[lane / 32u] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float summed = 0.0f;
        for (uint i = 0; i < DRAFT_NORM_LANES / 32u; ++i) {
            summed += totals[i];
        }
        totals[0] = rsqrt(summed / float(width) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = totals[0];
    for (uint i = lane; i < width; i += DRAFT_NORM_LANES) {
        dst[i] = src[i] * inverse * dflash_bf16_to_f32(weight[i]);
    }
}

// Copy one captured target layer into its slice of the drafter's capture row.
//
// `dims` is `(rows, hidden, column_offset, stride)`, bound at `[[buffer(2)]]`
// where `stride = capture_layers * hidden` is the full destination row width.
kernel void dflash_capture_gather(device const float* slot [[buffer(0)]],   // [src_rows, hidden]
                                  device float* capture [[buffer(1)]],      // [rows, layers * hidden]
                                  constant uint4& dims [[buffer(2)]],       // (rows, hidden, column_offset, stride)
                                  constant uint2& block_step [[buffer(3)]], // (dst_block_rows, src_block_stride_rows)
                                  constant uint& vec_mode [[buffer(4)]],    // 0=scalar (row,col), 1=vec4 (col_vec4,row)
                                  uint2 position [[thread_position_in_grid]]) {
    if (vec_mode == 1u) {
        uint vec_cols = dims.y >> 2u;
        uint vec_col = position.x;
        uint row = position.y;
        if (vec_col >= vec_cols || row >= dims.x) {
            return;
        }
        uint src_row = block_step.x > 0u
            ? ((row / block_step.x) * block_step.y + (row % block_step.x))
            : row;
        uint col = vec_col * 4u;
        float4 v = *reinterpret_cast<device const float4*>(slot + ulong(src_row) * dims.y + col);
        *reinterpret_cast<device float4*>(capture + ulong(row) * dims.w + dims.z + col) = v;
        return;
    }

    uint row = position.x;
    uint column = position.y;
    if (row >= dims.x || column >= dims.y) {
        return;
    }
    uint src_row = block_step.x > 0u
        ? ((row / block_step.x) * block_step.y + (row % block_step.x))
        : row;
    uint stride = dims.w;
    capture[ulong(row) * stride + dims.z + column] = slot[ulong(src_row) * dims.y + column];
}

// One threadgroup per (row, head) for the context commit's key and value rows,
// and the epsilon every draft norm compiles with. Both are constants rather than
// per-checkpoint fields because the reference states them: a checkpoint that
// declared a different epsilon would be run at the wrong value rather than
// refused, so the host does not read it from the configuration.
constant uint DRAFT_CONTEXT_THREADS = 128;
constant float DRAFT_NORM_EPSILON = 1e-6;

// Prepare one context commit's key and value rows (optionally writing directly
// into compact BF16 modulo-window ring slots when `ring_cfg.x > 0`).
kernel void dflash_draft_context_kv(device const float* qkv [[buffer(0)]],        // [rows, qkv_width]
                                    device const ushort* key_norm [[buffer(1)]],  // [head_dim]
                                    device const float* rope_cosine [[buffer(2)]],
                                    device const float* rope_sine [[buffer(3)]],
                                    device float* keys [[buffer(4)]],             // [rows, kheads, head_dim] or bf16 ring
                                    device float* values [[buffer(5)]],           // [rows, kheads, head_dim] or bf16 ring
                                    constant uint4& dims [[buffer(6)]],           // (rows, kheads, head_dim, pairs)
                                    constant uint3& offsets [[buffer(7)]],        // (key_offset, value_offset, qkv_width)
                                    constant uint2& ring_cfg [[buffer(8)]],       // (window_if_bf16_ring, ring_position)
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint heads = dims.y;
    uint head_dim = dims.z;
    uint pairs = dims.w;
    uint key_offset = offsets.x;
    uint value_offset = offsets.y;
    uint qkv_width = offsets.z;
    if (group.x >= rows || group.y >= heads) {
        return;
    }
    uint row = group.x;
    uint head = group.y;
    device const float* source =
        qkv + ulong(row) * qkv_width + key_offset + head * head_dim;
    device const float* value_source =
        qkv + ulong(row) * qkv_width + value_offset + head * head_dim;

    // Fused zero-barrier 32-lane simdgroup path writing directly to BF16 rings
    // (supports both `pairs == 64` RoPE and `pairs == 0` NoPE per-layer mode):
    uint window = ring_cfg.x;
    if (window > 0u && head_dim == 128u && (pairs == 64u || pairs == 0u)
        && ((key_offset & 3u) == 0u) && ((value_offset & 3u) == 0u) && ((qkv_width & 3u) == 0u)) {
        if (lane >= 32u) {
            return;
        }
        float4 v = reinterpret_cast<device const float4*>(source)[lane];
        float partial = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
        float inv = rsqrt(simd_sum(partial) * (1.0f / 128.0f) + DRAFT_NORM_EPSILON);
        ushort4 nw = reinterpret_cast<device const ushort4*>(key_norm)[lane];
        float4 w = float4(
            dflash_bf16_to_f32(nw.x),
            dflash_bf16_to_f32(nw.y),
            dflash_bf16_to_f32(nw.z),
            dflash_bf16_to_f32(nw.w));
        float4 normed = (v * inv) * w;
        float4 rotated;
        if (pairs == 64u) {
            float4 partner = simd_shuffle_xor(normed, 16u);
            uint pair_vec = lane & 15u;
            float4 c = reinterpret_cast<device const float4*>(rope_cosine + ulong(row) * 64ul)[pair_vec];
            float4 s = reinterpret_cast<device const float4*>(rope_sine + ulong(row) * 64ul)[pair_vec];
            rotated = (lane < 16u) ? (normed * c - partner * s) : (normed * c + partner * s);
        } else {
            rotated = normed;
        }
        float4 val4 = reinterpret_cast<device const float4*>(value_source)[lane];

        uint slot = (ring_cfg.y + row) % window;
        ulong dst_off = (ulong(slot) * heads + head) * 128ul + ulong(lane) * 4ul;
        device ushort* rk = reinterpret_cast<device ushort*>(keys);
        device ushort* rv = reinterpret_cast<device ushort*>(values);
        *reinterpret_cast<device ushort4*>(rk + dst_off) = ushort4(
            dflash_f32_to_bf16_rne(rotated.x),
            dflash_f32_to_bf16_rne(rotated.y),
            dflash_f32_to_bf16_rne(rotated.z),
            dflash_f32_to_bf16_rne(rotated.w));
        *reinterpret_cast<device ushort4*>(rv + dst_off) = ushort4(
            dflash_f32_to_bf16_rne(val4.x),
            dflash_f32_to_bf16_rne(val4.y),
            dflash_f32_to_bf16_rne(val4.z),
            dflash_f32_to_bf16_rne(val4.w));
        return;
    }

    // The norm is over the head's raw components, before either the scale or the
    // rotation: this is the same order the block's own `dflash_draft_split_qkv`
    // uses, so a committed row and a block row normalize alike.
    float total = 0.0f;
    for (uint i = lane; i < head_dim; i += DRAFT_CONTEXT_THREADS) {
        float raw = source[i];
        total = fma(raw, raw, total);
    }
    total = simd_sum(total);
    threadgroup float totals[DRAFT_CONTEXT_THREADS / 32];
    if (lane % 32 == 0) {
        totals[lane / 32] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float summed = 0.0f;
        for (uint i = 0; i < DRAFT_CONTEXT_THREADS / 32; ++i) {
            summed += totals[i];
        }
        totals[0] = summed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = rsqrt(totals[0] / float(head_dim) + DRAFT_NORM_EPSILON);

    for (uint i = lane; i < head_dim; i += DRAFT_CONTEXT_THREADS) {
        float scale = dflash_bf16_to_f32(key_norm[i]);
        float raw = source[i];
        float rotated;
        // Qwen3 `rotate_half`: pair `d` (`0 <= d < pairs`) rotates `(d, d + pairs)`.
        if (i < pairs && (i + pairs) < head_dim) {
            float x0 = raw * inverse * scale;
            float x1 = source[i + pairs] * inverse * dflash_bf16_to_f32(key_norm[i + pairs]);
            float c = rope_cosine[row * pairs + i];
            float s = rope_sine[row * pairs + i];
            rotated = x0 * c - x1 * s;
        } else if (i >= pairs && (i - pairs) < pairs) {
            uint d = i - pairs;
            float x0 = source[d] * inverse * dflash_bf16_to_f32(key_norm[d]);
            float x1 = raw * inverse * scale;
            float c = rope_cosine[row * pairs + d];
            float s = rope_sine[row * pairs + d];
            rotated = x1 * c + x0 * s;
        } else {
            rotated = raw * inverse * scale;
        }
        keys[(ulong(row) * heads + head) * head_dim + i] = rotated;
        values[(ulong(row) * heads + head) * head_dim + i] = value_source[i];
    }
}

// Fused 2-lane context-commit key RMSNorm + `rotate_half` RoPE + value copy +
// direct modulo-window bfloat16 ring write in one zero-barrier simdgroup launch
// (`head_dim == 128`, `pairs == 64`). Eliminates intermediate FP32 `block_keys` /
// `block_values` round-trips and extra ring-write dispatches on multi-lane commits.
kernel void dflash_draft_context_kv_ring_bf16_pair(
    device const float* qkv [[buffer(0)]],         // [rows0 + rows1, qkv_width]
    device const ushort* key_norm [[buffer(1)]],   // [128]
    device const float* rope_cosine [[buffer(2)]], // [rows0 + rows1, 64]
    device const float* rope_sine [[buffer(3)]],   // [rows0 + rows1, 64]
    device ushort* ring_keys0 [[buffer(4)]],       // [window0, kheads, 128]
    device ushort* ring_values0 [[buffer(5)]],     // [window0, kheads, 128]
    device ushort* ring_keys1 [[buffer(6)]],       // [window1, kheads, 128]
    device ushort* ring_values1 [[buffer(7)]],     // [window1, kheads, 128]
    constant uint4& dims [[buffer(8)]],            // (rows0, rows1, kheads, head_dim)
    constant uint3& offsets [[buffer(9)]],         // (key_offset, value_offset, qkv_width)
    constant uint4& ring_cfg [[buffer(10)]],       // (window0, ring_pos0, window1, ring_pos1)
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint rows0 = dims.x;
    const uint rows1 = dims.y;
    const uint heads = dims.z;
    const uint total_rows = rows0 + rows1;
    const uint row = group.x;
    const uint head = group.y;
    if (row >= total_rows || head >= heads || lane >= 32u) {
        return;
    }

    const uint key_offset = offsets.x;
    const uint value_offset = offsets.y;
    const uint qkv_width = offsets.z;
    device const float* source =
        qkv + ulong(row) * qkv_width + key_offset + head * 128u;
    device const float* value_source =
        qkv + ulong(row) * qkv_width + value_offset + head * 128u;

    const float4 v = reinterpret_cast<device const float4*>(source)[lane];
    const float partial = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
    const float inv = rsqrt(simd_sum(partial) * (1.0f / 128.0f) + DRAFT_NORM_EPSILON);
    const ushort4 nw = reinterpret_cast<device const ushort4*>(key_norm)[lane];
    const float4 w = float4(
        dflash_bf16_to_f32(nw.x),
        dflash_bf16_to_f32(nw.y),
        dflash_bf16_to_f32(nw.z),
        dflash_bf16_to_f32(nw.w));
    const float4 normed = (v * inv) * w;
    const float4 partner = simd_shuffle_xor(normed, 16u);
    const uint pair_vec = lane & 15u;
    const float4 c = reinterpret_cast<device const float4*>(rope_cosine + ulong(row) * 64ul)[pair_vec];
    const float4 s = reinterpret_cast<device const float4*>(rope_sine + ulong(row) * 64ul)[pair_vec];
    const float4 rotated = (lane < 16u) ? (normed * c - partner * s) : (normed * c + partner * s);
    const float4 val4 = reinterpret_cast<device const float4*>(value_source)[lane];

    const bool second = (row >= rows0);
    const uint local_row = second ? (row - rows0) : row;
    const uint window = second ? ring_cfg.z : ring_cfg.x;
    const uint ring_pos = second ? ring_cfg.w : ring_cfg.y;
    const uint slot = (ring_pos + local_row) % window;
    const ulong dst_off = (ulong(slot) * heads + head) * 128ul + ulong(lane) * 4ul;
    device ushort* rk = second ? ring_keys1 : ring_keys0;
    device ushort* rv = second ? ring_values1 : ring_values0;
    *reinterpret_cast<device ushort4*>(rk + dst_off) = ushort4(
        dflash_f32_to_bf16_rne(rotated.x),
        dflash_f32_to_bf16_rne(rotated.y),
        dflash_f32_to_bf16_rne(rotated.z),
        dflash_f32_to_bf16_rne(rotated.w));
    *reinterpret_cast<device ushort4*>(rv + dst_off) = ushort4(
        dflash_f32_to_bf16_rne(val4.x),
        dflash_f32_to_bf16_rne(val4.y),
        dflash_f32_to_bf16_rne(val4.z),
        dflash_f32_to_bf16_rne(val4.w));
}

// Split a fused `[q, k, v]` row, normalize Q and K per head, and optionally
// apply `rotate_half` RoPE in the same zero-barrier simdgroup pass.
constant uint DRAFT_SPLIT_QKV_LANES = 32;

kernel void dflash_draft_split_qkv(device const float* qkv [[buffer(0)]],        // [rows, qkv_width]
                                   device const ushort* query_norm [[buffer(1)]], // [head_dim]
                                   device const ushort* key_norm [[buffer(2)]],   // [head_dim]
                                   device float* query [[buffer(3)]],            // [rows, qheads, head_dim]
                                   device float* keys [[buffer(4)]],             // [rows, kheads, head_dim]
                                   device float* values [[buffer(5)]],           // [rows, kheads, head_dim]
                                   constant uint4& dims [[buffer(6)]],           // (rows, qheads, kheads, head_dim)
                                   constant uint2& offsets [[buffer(7)]],        // (key_offset, value_offset)
                                   constant float& epsilon [[buffer(8)]],
                                   device const float* rope_cos [[buffer(9)]],   // [rows, pairs] (when rope_pairs > 0)
                                   device const float* rope_sin [[buffer(10)]],  // [rows, pairs] (when rope_pairs > 0)
                                   constant uint& rope_pairs [[buffer(11)]],     // 0=no rope, 64=fused rotate_half
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint qheads = dims.y;
    uint kheads = dims.z;
    uint head_dim = dims.w;

    uint t = group.x;
    uint head_idx = group.y;
    if (t >= rows || head_idx >= (qheads + kheads) || head_dim == 0u || lane >= DRAFT_SPLIT_QKV_LANES) {
        return;
    }

    ulong qkv_width = ulong(offsets.y) + ulong(kheads) * ulong(head_dim);
    device const float* row_base = qkv + ulong(t) * qkv_width;
    bool is_q = head_idx < qheads;
    uint h = is_q ? head_idx : (head_idx - qheads);

    device const float* src = is_q
        ? (row_base + ulong(h) * head_dim)
        : (row_base + ulong(offsets.x) + ulong(h) * head_dim);
    device const ushort* norm = is_q ? query_norm : key_norm;
    device float* dst = is_q
        ? (query + (ulong(t) * qheads + h) * head_dim)
        : (keys + (ulong(t) * kheads + h) * head_dim);

    if (head_dim == 128u && ((offsets.x & 3u) == 0u) && ((offsets.y & 3u) == 0u)) {
        float4 v = reinterpret_cast<device const float4*>(src)[lane];
        float partial = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
        float inv = rsqrt(simd_sum(partial) * (1.0f / 128.0f) + epsilon);
        ushort4 nw = reinterpret_cast<device const ushort4*>(norm)[lane];
        float4 w = float4(
            dflash_bf16_to_f32(nw.x),
            dflash_bf16_to_f32(nw.y),
            dflash_bf16_to_f32(nw.z),
            dflash_bf16_to_f32(nw.w)
        );
        float4 normed = (v * inv) * w;
        if (rope_pairs == 64u) {
            float4 partner = simd_shuffle_xor(normed, 16u);
            uint pair_vec = lane & 15u;
            float4 c = reinterpret_cast<device const float4*>(rope_cos + ulong(t) * 64ul)[pair_vec];
            float4 s = reinterpret_cast<device const float4*>(rope_sin + ulong(t) * 64ul)[pair_vec];
            normed = (lane < 16u) ? (normed * c - partner * s) : (normed * c + partner * s);
        }
        reinterpret_cast<device float4*>(dst)[lane] = normed;
        if (!is_q) {
            device const float* vsrc = row_base + ulong(offsets.y) + ulong(h) * 128ul;
            device float* vdst = values + (ulong(t) * kheads + h) * 128ul;
            reinterpret_cast<device float4*>(vdst)[lane] =
                reinterpret_cast<device const float4*>(vsrc)[lane];
        }
        return;
    }

    float partial = 0.0f;
    for (uint d = lane; d < head_dim; d += DRAFT_SPLIT_QKV_LANES) {
        float v = src[d];
        partial = fma(v, v, partial);
    }
    float inv = rsqrt(simd_sum(partial) / float(head_dim) + epsilon);
    for (uint d = lane; d < head_dim; d += DRAFT_SPLIT_QKV_LANES) {
        float val = src[d] * inv * dflash_bf16_to_f32(norm[d]);
        if (rope_pairs > 0u && d < rope_pairs && (d + rope_pairs) < head_dim) {
            float other = src[d + rope_pairs] * inv * dflash_bf16_to_f32(norm[d + rope_pairs]);
            float c = rope_cos[t * rope_pairs + d];
            float s = rope_sin[t * rope_pairs + d];
            val = val * c - other * s;
        } else if (rope_pairs > 0u && d >= rope_pairs && (d - rope_pairs) < rope_pairs) {
            uint p = d - rope_pairs;
            float first = src[p] * inv * dflash_bf16_to_f32(norm[p]);
            float c = rope_cos[t * rope_pairs + p];
            float s = rope_sin[t * rope_pairs + p];
            val = val * c + first * s;
        }
        dst[d] = val;
    }
    if (!is_q) {
        device const float* vsrc = row_base + ulong(offsets.y) + ulong(h) * head_dim;
        device float* vdst = values + (ulong(t) * kheads + h) * head_dim;
        for (uint d = lane; d < head_dim; d += DRAFT_SPLIT_QKV_LANES) {
            vdst[d] = vsrc[d];
        }
    }
}

// ---------------------------------------------------------------------------
// The candidate selector
// ---------------------------------------------------------------------------
//
// Three kernels, in the order the walk needs them: take the candidates from the
// drafter's own logits, score every ordered candidate pair against the two
// codebooks, then walk the lattice.
//
// The pair score is a dot product of two codebook rows selected by the two token
// ids, against the position's own hidden row:
//
//     edge(prev, cand) = sum_d  predecessor_codebook[prev][d] * hidden[d]
//                                 * successor_codebook[cand][d]
//
// so the same pair can score differently at two positions, and the walk cannot
// be replaced by a per-position argmax over the unary scores. The reference
// computes the product `predecessor_codebook[prev][d] * hidden[d]` once per
// dimension and reuses it across candidates, and this does the same.

// One threadgroup per position keeps the configured number of candidates.
//
// Each lane scans its strided slice of the vocabulary ONCE (4x unrolled
// coalesced loads) and keeps its exact sorted top-4 `(score, id)` pairs in
// registers. The threadgroup then pops `keep` global winners from those
// per-lane top-4 lists with exact lowest-id tie breaking and zero additional
// device reads. If an adversarial input ever causes a single lane to exhaust
// all 4 cached items while still holding unscanned vocabulary entries, the
// threadgroup automatically performs an exact refill scan below the last
// emitted `(score, id)`, guaranteeing 100% bit-exact top-K on all inputs.
constant uint SELECT_CANDIDATE_MAX_SIMDGROUPS = 32;

inline bool dflash_cand_better(float a_val, uint a_id, float b_val, uint b_id) {
    return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

template <uint CACHE_K>
inline void dflash_insert_topk(thread float tv[CACHE_K],
                               thread uint tid[CACHE_K],
                               float value,
                               uint index) {
    if (!dflash_cand_better(value, index, tv[CACHE_K - 1u], tid[CACHE_K - 1u])) {
        return;
    }
    uint pos = CACHE_K - 1u;
    #pragma unroll
    for (uint k = CACHE_K - 1u; k > 0u; --k) {
        if (dflash_cand_better(value, index, tv[k - 1u], tid[k - 1u])) {
            tv[k] = tv[k - 1u];
            tid[k] = tid[k - 1u];
            pos = k - 1u;
        }
    }
    tv[pos] = value;
    tid[pos] = index;
}

template <uint CACHE_K>
inline void dflash_scan_candidates_initial(device const float* row,
                                           device const float* row_tail,
                                           uint lead_vocab,
                                           uint trail_start,
                                           uint trail_vocab,
                                           uint shards,
                                           uint lane_index,
                                           uint sentinel_id,
                                           thread float tv[CACHE_K],
                                           thread uint tid[CACHE_K],
                                           thread bool& has_more) {
    #pragma unroll
    for (uint k = 0u; k < CACHE_K; ++k) {
        tv[k] = -INFINITY;
        tid[k] = sentinel_id;
    }
    has_more = false;
    if (lane_index >= shards) {
        return;
    }

    // Coalesced float4 scan when row pointers are 16-byte aligned (`lead_vocab % 4 == 0`).
    if ((lead_vocab & 3u) == 0u) {
        uint lead_quads = lead_vocab >> 2u;
        device const float4* row4 = reinterpret_cast<device const float4*>(row);
        ulong seen_cnt = 0ul;
        for (uint q = lane_index; q < lead_quads; q += shards) {
            float4 v = row4[q];
            seen_cnt += 4ul;
            float m4 = max(max(v.x, v.y), max(v.z, v.w));
            if (m4 >= tv[CACHE_K - 1u]) {
                uint base = q * 4u;
                if (v.x >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.x, base);
                if (v.y >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.y, base + 1u);
                if (v.z >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.z, base + 2u);
                if (v.w >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.w, base + 3u);
            }
        }
        if (trail_vocab > 0u) {
            if ((trail_vocab & 3u) == 0u) {
                uint trail_quads = trail_vocab >> 2u;
                device const float4* tail4 = reinterpret_cast<device const float4*>(row_tail);
                for (uint q = lane_index; q < trail_quads; q += shards) {
                    float4 v = tail4[q];
                    seen_cnt += 4ul;
                    float m4 = max(max(v.x, v.y), max(v.z, v.w));
                    if (m4 >= tv[CACHE_K - 1u]) {
                        uint base = trail_start + q * 4u;
                        if (v.x >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.x, base);
                        if (v.y >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.y, base + 1u);
                        if (v.z >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.z, base + 2u);
                        if (v.w >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.w, base + 3u);
                    }
                }
            } else {
                for (uint j = lane_index; j < trail_vocab; j += shards) {
                    float v = row_tail[j];
                    seen_cnt += 1ul;
                    if (v >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v, trail_start + j);
                }
            }
        }
        has_more = seen_cnt > ulong(CACHE_K);
    } else {
        uint stride4 = shards * 4u;
        uint index = lane_index;
        for (; index + 3u * shards < lead_vocab; index += stride4) {
            float v0 = row[index];
            float v1 = row[index + shards];
            float v2 = row[index + 2u * shards];
            float v3 = row[index + 3u * shards];
            if (v0 >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v0, index);
            if (v1 >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v1, index + shards);
            if (v2 >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v2, index + 2u * shards);
            if (v3 >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v3, index + 3u * shards);
        }
        for (; index < lead_vocab; index += shards) {
            float v = row[index];
            if (v >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v, index);
        }
        if (trail_vocab > 0u) {
            for (uint j = lane_index; j < trail_vocab; j += shards) {
                float v = row_tail[j];
                if (v >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v, trail_start + j);
            }
        }
        ulong lead_cnt = lane_index < lead_vocab
            ? (1ul + ulong(lead_vocab - 1u - lane_index) / ulong(shards))
            : 0ul;
        ulong tail_cnt = (trail_vocab > 0u && lane_index < trail_vocab)
            ? (1ul + ulong(trail_vocab - 1u - lane_index) / ulong(shards))
            : 0ul;
        has_more = (lead_cnt + tail_cnt) > ulong(CACHE_K);
    }
}

template <uint CACHE_K>
inline void dflash_refill_candidates(device const float* row,
                                     device const float* row_tail,
                                     uint lead_vocab,
                                     uint trail_start,
                                     uint trail_vocab,
                                     uint shards,
                                     uint lane_index,
                                     uint sentinel_id,
                                     float prev_score,
                                     uint prev_id,
                                     thread float tv[CACHE_K],
                                     thread uint tid[CACHE_K],
                                     thread uint& cursor,
                                     thread bool& has_more) {
    #pragma unroll
    for (uint k = 0u; k < CACHE_K; ++k) {
        tv[k] = -INFINITY;
        tid[k] = sentinel_id;
    }
    cursor = 0u;
    uint seen = 0u;
    if ((lead_vocab & 3u) == 0u) {
        uint lead_quads = lead_vocab >> 2u;
        device const float4* row4 = reinterpret_cast<device const float4*>(row);
        for (uint q = lane_index; q < lead_quads; q += shards) {
            uint base = q * 4u;
            float4 v = row4[q];
            if ((v.x < prev_score) || (v.x == prev_score && base > prev_id)) {
                seen += 1u;
                if (v.x >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.x, base);
            }
            if ((v.y < prev_score) || (v.y == prev_score && (base + 1u) > prev_id)) {
                seen += 1u;
                if (v.y >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.y, base + 1u);
            }
            if ((v.z < prev_score) || (v.z == prev_score && (base + 2u) > prev_id)) {
                seen += 1u;
                if (v.z >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.z, base + 2u);
            }
            if ((v.w < prev_score) || (v.w == prev_score && (base + 3u) > prev_id)) {
                seen += 1u;
                if (v.w >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.w, base + 3u);
            }
        }
        if (trail_vocab > 0u) {
            if ((trail_vocab & 3u) == 0u) {
                uint trail_quads = trail_vocab >> 2u;
                device const float4* tail4 = reinterpret_cast<device const float4*>(row_tail);
                for (uint q = lane_index; q < trail_quads; q += shards) {
                    uint base = q * 4u;
                    float4 v = tail4[q];
                    uint t0 = trail_start + base;
                    if ((v.x < prev_score) || (v.x == prev_score && t0 > prev_id)) {
                        seen += 1u;
                        if (v.x >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.x, t0);
                    }
                    if ((v.y < prev_score) || (v.y == prev_score && (t0 + 1u) > prev_id)) {
                        seen += 1u;
                        if (v.y >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.y, t0 + 1u);
                    }
                    if ((v.z < prev_score) || (v.z == prev_score && (t0 + 2u) > prev_id)) {
                        seen += 1u;
                        if (v.z >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.z, t0 + 2u);
                    }
                    if ((v.w < prev_score) || (v.w == prev_score && (t0 + 3u) > prev_id)) {
                        seen += 1u;
                        if (v.w >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, v.w, t0 + 3u);
                    }
                }
            } else {
                for (uint j = lane_index; j < trail_vocab; j += shards) {
                    float value = row_tail[j];
                    uint token_id = trail_start + j;
                    if ((value < prev_score) || (value == prev_score && token_id > prev_id)) {
                        seen += 1u;
                        if (value >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, value, token_id);
                    }
                }
            }
        }
    } else {
        for (uint idx = lane_index; idx < lead_vocab; idx += shards) {
            float value = row[idx];
            if ((value < prev_score) || (value == prev_score && idx > prev_id)) {
                seen += 1u;
                if (value >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, value, idx);
            }
        }
        if (trail_vocab > 0u) {
            for (uint j = lane_index; j < trail_vocab; j += shards) {
                float value = row_tail[j];
                uint token_id = trail_start + j;
                if ((value < prev_score) || (value == prev_score && token_id > prev_id)) {
                    seen += 1u;
                    if (value >= tv[CACHE_K - 1u]) dflash_insert_topk<CACHE_K>(tv, tid, value, token_id);
                }
            }
        }
    }
    has_more = seen > CACHE_K;
}

template <uint CACHE_K>
inline void dflash_select_candidates_fast(device const float* row,
                                          device const float* row_tail,
                                          device uint* id_row,
                                          device float* score_row,
                                          uint lead_vocab,
                                          uint trail_start,
                                          uint trail_vocab,
                                          uint keep,
                                          uint shards,
                                          uint active_sgs,
                                          uint lane_index,
                                          uint sentinel_id,
                                          threadgroup uint sg_top_ids[16][32],
                                          threadgroup float sg_top_scores[16][32]) {
    uint sg = lane_index / 32u;
    uint sg_lane = lane_index % 32u;

    float tv[CACHE_K];
    uint tid[CACHE_K];
    bool has_more = false;
    uint cursor = 0u;

    dflash_scan_candidates_initial<CACHE_K>(
        row, row_tail, lead_vocab, trail_start, trail_vocab,
        shards, lane_index, sentinel_id, tv, tid, has_more);

    if (sg < active_sgs) {
        for (uint slot = 0u; slot < keep; ++slot) {
            float best = (cursor < CACHE_K) ? tv[cursor] : -INFINITY;
            uint best_token = (cursor < CACHE_K) ? tid[cursor] : sentinel_id;
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float other_best = simd_shuffle_xor(best, offset);
                uint other_token = simd_shuffle_xor(best_token, offset);
                if (other_best > best
                    || (other_best == best && other_token < best_token)) {
                    best = other_best;
                    best_token = other_token;
                }
            }
            if (sg_lane == 0u) {
                sg_top_ids[sg][slot] = best_token;
                sg_top_scores[sg][slot] = best;
            }
            bool lane_need_refill = false;
            if (cursor < CACHE_K && tid[cursor] == best_token && best_token < sentinel_id) {
                cursor += 1u;
                if (cursor == CACHE_K && has_more) {
                    lane_need_refill = true;
                }
            }
            if (simd_any(lane_need_refill) && (slot + 1u) < keep) {
                if (lane_need_refill) {
                    dflash_refill_candidates<CACHE_K>(
                        row, row_tail, lead_vocab, trail_start, trail_vocab,
                        shards, lane_index, sentinel_id, best, best_token,
                        tv, tid, cursor, has_more);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint sg_cur = 0u;
        bool valid_sg = sg_lane < active_sgs;
        for (uint slot = 0u; slot < keep; ++slot) {
            float best = (valid_sg && sg_cur < keep) ? sg_top_scores[sg_lane][sg_cur] : -INFINITY;
            uint best_token = (valid_sg && sg_cur < keep) ? sg_top_ids[sg_lane][sg_cur] : sentinel_id;
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float other_best = simd_shuffle_xor(best, offset);
                uint other_token = simd_shuffle_xor(best_token, offset);
                if (other_best > best
                    || (other_best == best && other_token < best_token)) {
                    best = other_best;
                    best_token = other_token;
                }
            }
            if (sg_lane == 0u) {
                id_row[slot] = best_token;
                score_row[slot] = best_token < sentinel_id ? best : -INFINITY;
            }
            if (valid_sg && sg_cur < keep && sg_top_ids[sg_lane][sg_cur] == best_token && best_token < sentinel_id) {
                sg_cur += 1u;
            }
        }
    }
}

kernel void dflash_select_candidates(device const float* logits [[buffer(0)]],      // [batch_lanes * positions, lead_vocab]
                                     device uint* ids [[buffer(1)]],                // [batch_lanes, ids_stride]
                                     device float* unary [[buffer(2)]],             // [batch_lanes, unary_stride]
                                     constant uint4& dims [[buffer(3)]],            // (positions, lead_vocab, top_k, shards)
                                     device const float* logits_tail [[buffer(4)]], // [batch_lanes * positions, trail_vocab]
                                     constant uint4& subset [[buffer(5)]],          // (trail_start, trail_vocab, ids_stride, unary_stride)
                                     uint2 gid [[threadgroup_position_in_grid]],
                                     uint lane_index [[thread_index_in_threadgroup]]) {
    uint positions = dims.x;
    uint lead_vocab = dims.y;
    uint wanted = dims.z;
    uint shards = dims.w;
    uint trail_start = subset.x;
    uint trail_vocab = subset.y;
    uint total_cols = lead_vocab + trail_vocab;
    uint sentinel_id = trail_vocab > 0u ? (trail_start + trail_vocab) : lead_vocab;
    if (gid.x >= positions) {
        return;
    }
    if (wanted == 0u || shards == 0u || total_cols == 0u) {
        return;
    }

    ulong flat_pos = ulong(gid.y) * ulong(positions) + ulong(gid.x);
    device const float* row = logits + flat_pos * ulong(lead_vocab);
    device const float* row_tail = logits_tail + flat_pos * ulong(trail_vocab);
    ulong ids_off = subset.z > 0u
        ? (ulong(gid.y) * ulong(subset.z) + ulong(gid.x) * ulong(wanted))
        : (flat_pos * ulong(wanted));
    ulong unary_off = subset.w > 0u
        ? (ulong(gid.y) * ulong(subset.w) + ulong(gid.x) * ulong(wanted))
        : (flat_pos * ulong(wanted));
    device uint* id_row = ids + ids_off;
    device float* score_row = unary + unary_off;

    // 4 KiB TG SRAM for 1-barrier two-level reduction (`keep <= 32`, up to 16 SGs).
    threadgroup uint sg_top_ids[16][32];
    threadgroup float sg_top_scores[16][32];
    threadgroup uint sg_ids[SELECT_CANDIDATE_MAX_SIMDGROUPS];
    threadgroup float sg_scores[SELECT_CANDIDATE_MAX_SIMDGROUPS];
    threadgroup uint prev_id_shared;
    threadgroup float prev_score_shared;
    threadgroup uint need_refill_shared;

    uint keep = min(wanted, 64u);
    uint sg = lane_index / 32u;
    uint sg_lane = lane_index % 32u;
    uint active_sgs = max(min(shards / 32u, SELECT_CANDIDATE_MAX_SIMDGROUPS), 1u);

    // Single-barrier two-level simdgroup reduction for `keep <= 32` (`shards == 512`):
    // `keep <= 16` holds top-4 per lane; `16 < keep <= 32` holds top-8 per lane
    // (`8 * 32 = 256` per simdgroup, zero full-vocab DRAM re-scans on normal inputs).
    if (keep <= 16u && active_sgs <= 16u && (shards % 32u) == 0u) {
        dflash_select_candidates_fast<4u>(
            row, row_tail, id_row, score_row,
            lead_vocab, trail_start, trail_vocab,
            keep, shards, active_sgs, lane_index, sentinel_id,
            sg_top_ids, sg_top_scores);
        return;
    }
    if (keep <= 32u && active_sgs <= 16u && (shards % 32u) == 0u) {
        dflash_select_candidates_fast<8u>(
            row, row_tail, id_row, score_row,
            lead_vocab, trail_start, trail_vocab,
            keep, shards, active_sgs, lane_index, sentinel_id,
            sg_top_ids, sg_top_scores);
        return;
    }

    float tv[4];
    uint tid[4];
    bool has_more = false;
    uint cursor = 0u;
    dflash_scan_candidates_initial<4u>(
        row, row_tail, lead_vocab, trail_start, trail_vocab,
        shards, lane_index, sentinel_id, tv, tid, has_more);

    for (uint slot = 0u; slot < keep; ++slot) {
        float best = (cursor < 4u) ? tv[cursor] : -INFINITY;
        uint best_token = (cursor < 4u) ? tid[cursor] : sentinel_id;

        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float other_best = simd_shuffle_xor(best, offset);
            uint other_token = simd_shuffle_xor(best_token, offset);
            if (other_best > best
                || (other_best == best && other_token < best_token)) {
                best = other_best;
                best_token = other_token;
            }
        }

        if (sg_lane == 0u && sg < SELECT_CANDIDATE_MAX_SIMDGROUPS) {
            sg_ids[sg] = best_token;
            sg_scores[sg] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane_index == 0u) {
            float win_score = -INFINITY;
            uint win_id = sentinel_id;
            for (uint s = 0u; s < active_sgs; ++s) {
                float cand_score = sg_scores[s];
                uint cand_id = sg_ids[s];
                if (cand_id >= sentinel_id) {
                    continue;
                }
                if (cand_score > win_score
                    || (cand_score == win_score && cand_id < win_id)) {
                    win_score = cand_score;
                    win_id = cand_id;
                }
            }
            id_row[slot] = win_id;
            score_row[slot] = win_id < sentinel_id ? win_score : -INFINITY;
            prev_id_shared = win_id;
            prev_score_shared = win_score;
            need_refill_shared = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_id = prev_id_shared;
        if (cursor < 4u && tid[cursor] == win_id && win_id < sentinel_id) {
            cursor += 1u;
            if (cursor == 4u && has_more) {
                need_refill_shared = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_refill_shared != 0u && (slot + 1u) < keep) {
            float prev_score = prev_score_shared;
            uint prev_id = win_id;
            tv[0] = -INFINITY; tv[1] = -INFINITY; tv[2] = -INFINITY; tv[3] = -INFINITY;
            tid[0] = sentinel_id; tid[1] = sentinel_id; tid[2] = sentinel_id; tid[3] = sentinel_id;
            cursor = 0u;
            uint seen = 0u;
            if (lane_index < shards) {
                for (uint index = lane_index; index < lead_vocab; index += shards) {
                    float value = row[index];
                    bool eligible = (value < prev_score)
                        || (value == prev_score && index > prev_id);
                    if (eligible) {
                        seen += 1u;
                        if (value >= tv[3]) dflash_insert_topk<4u>(tv, tid, value, index);
                    }
                }
                if (trail_vocab > 0u) {
                    for (uint j = lane_index; j < trail_vocab; j += shards) {
                        float value = row_tail[j];
                        uint token_id = trail_start + j;
                        bool eligible = (value < prev_score)
                            || (value == prev_score && token_id > prev_id);
                        if (eligible) {
                            seen += 1u;
                            if (value >= tv[3]) dflash_insert_topk<4u>(tv, tid, value, token_id);
                        }
                    }
                }
            }
            has_more = seen > 4u;
        }
    }
}

// One threadgroup per `(position, pred_tile, batch_lane)` writes pair scores.
//
// When `candidates in [8..64]` (multiple of 8), `rank == 256`, and `lanes >= 256`:
// - `gid.x` = position (`0..positions - 1`)
// - `gid.y` = predecessor tile (`0..candidates/8 - 1`; at `pos == 0`, tile `0` writes all rows)
// - `gid.z` = `batch_lane` (`0..batch_lanes - 1`)
// Each 256-thread TG caches 8 predecessor contexts in registers (`1x` codebook load per
// predecessor across all `candidates` successors) and cooperatively stages 8-row successor
// tiles into `4 KiB` TG SRAM.
kernel void dflash_select_edges(device const uint* ids [[buffer(0)]],                    // [batch_lanes, ids_stride]
                                device const float* unary [[buffer(2)]],                 // [batch_lanes, unary_stride]
                                device const uint* anchor_tokens [[buffer(1)]],          // [batch_lanes, block_rows]
                                device float* pairs [[buffer(3)]],                       // [batch_lanes, pairs_stride]
                                device const float* hidden [[buffer(4)]],                // [batch_lanes, block_rows * rank]
                                device const ushort* predecessor_codebook [[buffer(5)]], // [vocab, rank]
                                device const ushort* successor_codebook [[buffer(6)]],   // [vocab, rank]
                                constant uint4& dims [[buffer(7)]],                      // (positions, top_k, rank, vocab)
                                constant uint& lanes [[buffer(8)]],                      // dispatched thread count
                                constant uint4& batch_strides [[buffer(9)]],             // (block_rows, ids_stride, pairs_stride, hidden_stride)
                                uint3 gid [[threadgroup_position_in_grid]],
                                uint3 lane [[thread_position_in_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    (void)unary;
    uint positions = dims.x;
    uint candidates = dims.y;
    uint rank = dims.z;
    uint vocabulary = dims.w;
    if (gid.x >= positions) {
        return;
    }
    if (candidates == 0u || rank == 0u || vocabulary == 0u) {
        return;
    }
    uint lane_index = lane.x & 31u;
    uint pred_tile = gid.y;
    uint batch_lane = gid.z;
    uint block_rows = batch_strides.x > 0u ? batch_strides.x : (positions + 1u);
    ulong ids_base = ulong(batch_lane)
        * ulong(batch_strides.y > 0u ? batch_strides.y : (positions * candidates));
    ulong pairs_base = ulong(batch_lane)
        * ulong(batch_strides.z > 0u ? batch_strides.z : (positions * candidates * candidates));
    ulong hidden_base = ulong(batch_lane)
        * ulong(batch_strides.w > 0u ? batch_strides.w : (block_rows * rank));

    device const uint* id_row = ids + ids_base + ulong(gid.x) * candidates;
    device const uint* previous_id_row = ids + ids_base + ulong(max(gid.x, 1u) - 1u) * candidates;
    device float* table = pairs + pairs_base + ulong(gid.x) * candidates * candidates;
    device const float* row_hidden = hidden + hidden_base + (ulong(gid.x) + 1ul) * rank;

    uint anchor = min(anchor_tokens[ulong(batch_lane) * ulong(block_rows)], vocabulary - 1u);
    bool at_anchor = gid.x == 0u;
    uint simdgroups = max(lanes / 32u, 1u);

    if (candidates >= 8u && candidates <= 64u && (candidates & 7u) == 0u
        && rank == 256u && lanes >= 256u && simdgroups >= 8u) {
        threadgroup uint shared_pred[64];
        threadgroup uint shared_succ[64];
        threadgroup float shared_row0[64];
        threadgroup ushort succ_tile[8][256];

        if (at_anchor) {
            if (pred_tile > 0u) {
                return;
            }
            if (lane.x < candidates) {
                shared_succ[lane.x] = min(id_row[lane.x], vocabulary - 1u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            constexpr uint DIMS = 8u;
            ulong anchor_off = ulong(anchor) * 256ul;
            float context[DIMS];
            #pragma unroll
            for (uint i = 0u; i < DIMS; ++i) {
                uint dim = lane_index + i * 32u;
                context[i] = dflash_bf16_to_f32(predecessor_codebook[anchor_off + dim]) * row_hidden[dim];
            }

            for (uint succ_base = 0u; succ_base < candidates; succ_base += 8u) {
                if (simdgroup < 8u) {
                    uint c_idx = succ_base + simdgroup;
                    ulong succ_off = ulong(shared_succ[c_idx]) * 256ul;
                    float partial = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < DIMS; ++i) {
                        partial = fma(
                            context[i],
                            dflash_bf16_to_f32(successor_codebook[succ_off + lane_index + i * 32u]),
                            partial);
                    }
                    float score = simd_sum(partial);
                    if (lane_index == 0u) {
                        shared_row0[c_idx] = score;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint full_elems = candidates * candidates;
            for (uint idx = lane.x; idx < full_elems; idx += lanes) {
                table[idx] = shared_row0[idx % candidates];
            }
            return;
        }

        uint pred_base = pred_tile * 8u;
        if (pred_base >= candidates) {
            return;
        }
        if (lane.x < candidates) {
            shared_succ[lane.x] = min(id_row[lane.x], vocabulary - 1u);
            shared_pred[lane.x] = min(previous_id_row[lane.x], vocabulary - 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint DIMS = 8u;
        float context[DIMS];
        if (simdgroup < 8u) {
            ulong pred_off = ulong(shared_pred[pred_base + simdgroup]) * 256ul;
            #pragma unroll
            for (uint i = 0u; i < DIMS; ++i) {
                uint dim = lane_index + i * 32u;
                context[i] = dflash_bf16_to_f32(predecessor_codebook[pred_off + dim]) * row_hidden[dim];
            }
        }

        for (uint succ_base = 0u; succ_base < candidates; succ_base += 8u) {
            if (simdgroup < 8u) {
                ulong succ_off = ulong(shared_succ[succ_base + simdgroup]) * 256ul;
                #pragma unroll
                for (uint i = 0u; i < DIMS; ++i) {
                    succ_tile[simdgroup][lane_index + i * 32u] =
                        successor_codebook[succ_off + lane_index + i * 32u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simdgroup < 8u) {
                ulong pred_idx = ulong(pred_base + simdgroup);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float partial = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < DIMS; ++i) {
                        partial = fma(
                            context[i],
                            dflash_bf16_to_f32(succ_tile[j][lane_index + i * 32u]),
                            partial);
                    }
                    float score = simd_sum(partial);
                    if (lane_index == 0u) {
                        table[pred_idx * candidates + succ_base + j] = score;
                    }
                }
            }
            if (succ_base + 8u < candidates) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    if (pred_tile > 0u) {
        return;
    }
    uint total_pairs = (at_anchor ? 1u : candidates) * candidates;
    for (uint pair_idx = simdgroup; pair_idx < total_pairs; pair_idx += simdgroups) {
        uint predecessor_index = pair_idx / candidates;
        uint candidate_index = pair_idx % candidates;
        uint predecessor = min(
            at_anchor ? anchor : previous_id_row[predecessor_index], vocabulary - 1u);
        uint candidate = min(id_row[candidate_index], vocabulary - 1u);
        device const ushort* pred_row = predecessor_codebook + ulong(predecessor) * rank;
        device const ushort* succ_row = successor_codebook + ulong(candidate) * rank;
        float partial = 0.0f;
        for (uint dim = lane_index; dim < rank; dim += 32u) {
            partial = fma(
                dflash_bf16_to_f32(pred_row[dim]) * row_hidden[dim],
                dflash_bf16_to_f32(succ_row[dim]),
                partial
            );
        }
        float score = simd_sum(partial);
        if (lane_index == 0u) {
            table[ulong(predecessor_index) * candidates + candidate_index] = score;
        }
    }
    if (at_anchor && candidates > 1u) {
        threadgroup_barrier(mem_flags::mem_device);
        uint full_elems = candidates * candidates;
        for (uint idx = lane.x + candidates; idx < full_elems; idx += lanes) {
            table[idx] = table[idx % candidates];
        }
    }
}

// One thread per block walks every position greedily.
//
// This is the reference walk: start from candidate zero, score each candidate
// as its unary score plus the pair score from the previously chosen candidate,
// take the largest, and carry that choice forward. `chosen` starts at zero
// because the pair table's row zero was built against the anchor.
//
// # The confidence gate only truncates
//
// The choice above is an argmax and uses nothing else. The confidence below is
// computed from the same scores *after* the token is fixed, and the loop can
// only stop. There is no path by which the threshold changes which token is
// chosen; it changes only how many chosen tokens survive, which is what a
// threshold is for.
inline float dflash_tanh_f32(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x >= 15.0f) {
        return 1.0f;
    }
    if (x <= -15.0f) {
        return -1.0f;
    }
    return precise::tanh(x);
}

inline float dflash_score_selector_edge(float u, float p, float softcap, uint softcap_mode) {
    if (!(softcap > 0.0f)) {
        return u + p;
    }
    if (softcap_mode == 0u) {
        return softcap * dflash_tanh_f32(u / softcap) + p;
    }
    float raw = u + p;
    return softcap * dflash_tanh_f32(raw / softcap);
}

kernel void dflash_select_walk(device const uint* ids [[buffer(0)]],        // [positions, top_k]
                               device const float* unary [[buffer(1)]],     // [positions, top_k]
                               device const float* pairs [[buffer(2)]],     // [positions, top_k, top_k]
                               device uint* tokens [[buffer(3)]],           // [positions]
                               device float* confidence_out [[buffer(4)]],  // [positions]
                               device uint* count_out [[buffer(5)]],        // [1]
                               constant uint4& dims [[buffer(6)]],          // (positions, top_k, gate_enabled, threshold_bits)
                               constant uint3& softcap_cfg [[buffer(7)]],   // (softcap_bits, softcap_mode, cumulative_gate)
                               uint index [[thread_position_in_grid]]) {
    uint positions = dims.x;
    uint candidates = dims.y;
    uint gated = dims.z;
    float threshold = as_type<float>(dims.w);
    float softcap = softcap_cfg.x != 0u ? as_type<float>(softcap_cfg.x) : 0.0f;
    uint softcap_mode = softcap_cfg.y;
    bool cumulative_gate = softcap_cfg.z != 0u;
    if (index > 0u || positions == 0u || candidates == 0u) {
        return;
    }

    uint chosen = 0;
    float cum_conf = 1.0f;
    for (uint position = 0; position < positions; ++position) {
        device const uint* id_row = ids + ulong(position) * candidates;
        device const float* unary_row = unary + ulong(position) * candidates;
        device const float* edge_row =
            pairs + (ulong(position) * candidates + chosen) * candidates;

        uint selected = 0;
        float largest = dflash_score_selector_edge(unary_row[0], edge_row[0], softcap, softcap_mode);
        for (uint index_of = 1; index_of < candidates; ++index_of) {
            float score = dflash_score_selector_edge(
                unary_row[index_of],
                edge_row[index_of],
                softcap,
                softcap_mode);
            // Strictly greater, so a tie keeps the lower candidate index, which
            // is the higher logit because the candidates are best-first.
            if (score > largest) {
                largest = score;
                selected = index_of;
            }
        }

        tokens[position] = id_row[selected];
        chosen = selected;

        // Softmax over the same scores, with the maximum subtracted so a row of
        // large values is a probability rather than an infinity.
        float total = 0.0f;
        float at_selected = 0.0f;
        for (uint index_of = 0; index_of < candidates; ++index_of) {
            float score = dflash_score_selector_edge(
                unary_row[index_of],
                edge_row[index_of],
                softcap,
                softcap_mode);
            float value = exp(score - largest);
            total += value;
            if (index_of == selected) {
                at_selected = value;
            }
        }
        float step_confidence = total > 0.0f ? at_selected / total : 0.0f;
        cum_conf *= step_confidence;
        float gate_metric = cumulative_gate ? cum_conf : step_confidence;
        confidence_out[position] = gate_metric;

        if (gated != 0 && gate_metric < threshold) {
            // Stop. `tokens` past this point keeps whatever the buffer held, so
            // the count is what says how far the walk got and the gate's length is
            // not inferred from the buffer. One thread runs the whole walk, so
            // this needs no atomic and no ordering between threads.
            count_out[0] = position;
            return;
        }
    }
    count_out[0] = positions;
}

// ============================================================================
// Universal Q4G32 + Block-32 FWHT + Tree-Weaver Speculator Primitives
// ============================================================================

inline float dflash_fwht32_lane(float v, uint sl) {
    #pragma unroll
    for (uint s = 0u; s < 5u; ++s) {
        uint mask = 1u << s;
        float partner = simd_shuffle_xor(v, mask);
        bool neg = (sl & mask) != 0u;
        v = neg ? (partner - v) : (v + partner);
    }
    return v * 0.17677669529663689f; // 1 / sqrt(32)
}

inline uint dflash_score_key_f32(float x) {
    if (isnan(x)) {
        return 0u;
    }
    uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

inline float dflash_score_from_key_f32(uint key) {
    uint bits = (key & 0x80000000u) != 0u ? (key & 0x7fffffffu) : ~key;
    return as_type<float>(bits);
}

// Whole-row FP32 RMSNorm with FP32 scales, optional FP32 biases, and optional
// shortcut residual update (`mode`: 0 = None, 1 = Copy `residual = x`, 2 = Add `residual += x`).
kernel void dflash_rmsnorm_affine_f32(device const float* x [[buffer(0)]],
                                      device float* residual [[buffer(1)]],
                                      device const float* scales [[buffer(2)]],
                                      device const float* biases [[buffer(3)]],
                                      device float* out [[buffer(4)]],
                                      constant uint4& cfg [[buffer(5)]], // (rows, width, mode, flags: bit0=has_bias)
                                      constant float& eps [[buffer(6)]],
                                      uint gid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sgitg [[simdgroup_index_in_threadgroup]],
                                      uint sl [[thread_index_in_simdgroup]]) {
    uint rows = cfg.x;
    uint width = cfg.y;
    uint mode = cfg.z;
    bool has_bias = (cfg.w & 1u) != 0u;
    if (gid >= rows || width == 0u) {
        return;
    }

    device const float* x_row = x + ulong(gid) * width;
    device float* res_row = residual + ulong(gid) * width;
    device float* out_row = out + ulong(gid) * width;

    float sum_sq = 0.0f;
    for (uint c = tid; c < width; c += 256u) {
        float v = x_row[c];
        if (mode == 2u) {
            v += res_row[c];
            res_row[c] = v;
        } else if (mode == 1u) {
            res_row[c] = v;
        }
        sum_sq = fma(v, v, sum_sq);
    }

    float sg_sum = simd_sum(sum_sq);
    threadgroup float sg_partials[8];
    if (sl == 0u && sgitg < 8u) {
        sg_partials[sgitg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms_shared[1];
    if (sgitg == 0u) {
        float val = sl < 8u ? sg_partials[sl] : 0.0f;
        float total = simd_sum(val);
        if (sl == 0u) {
            inv_rms_shared[0] = rsqrt(total / float(width) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = inv_rms_shared[0];
    device const float* norm_src = (mode == 1u || mode == 2u) ? res_row : x_row;
    for (uint c = tid; c < width; c += 256u) {
        float v = norm_src[c] * inv_rms * scales[c];
        if (has_bias) {
            v += biases[c];
        }
        out_row[c] = v;
    }
}

// Row-interleaved concatenated SwiGLU: `[rows, 2 * width]` (`[gate, up]`) -> `[rows, width]`.
kernel void dflash_swiglu_concat_f32(device const float* gate_up [[buffer(0)]],
                                     device float* out [[buffer(1)]],
                                     constant uint2& dims [[buffer(2)]], // (rows, width)
                                     uint2 gid [[thread_position_in_grid]]) {
    uint rows = dims.x;
    uint width = dims.y;
    uint col = gid.x;
    uint row = gid.y;
    if (row >= rows || col >= width) {
        return;
    }
    device const float* src = gate_up + ulong(row) * (2ul * width);
    float g = src[col];
    float u = src[width + col];
    float silu = g / (1.0f + exp(-g));
    out[ulong(row) * width + col] = silu * u;
}

// Universal SIMD-parallel Q4G32 projection with optional fused `fwht32_in`,
// `fwht32_out`, BF16 linear bias, and residual add.
// Dispatched as `(out_features / 32, ceil_div(rows, 8), 256)`.
kernel void dflash_q4g32_fwht_matmul(device const float* x [[buffer(0)]],
                                     device const uint* packed [[buffer(1)]],
                                     device const ushort* scales [[buffer(2)]],
                                     device const ushort* biases [[buffer(3)]],
                                     device const uint* in_signs [[buffer(4)]],
                                     device const uint* out_signs [[buffer(5)]],
                                     device const ushort* linear_bias [[buffer(6)]],
                                     device float* out [[buffer(7)]],
                                     constant uint4& cfg [[buffer(8)]], // (rows, out_features, in_features, out_stride)
                                     constant uint& flags [[buffer(9)]], // bit0=in_fwht, bit1=out_fwht, bit2=bias, bit4=add_res
                                     uint2 gid [[threadgroup_position_in_grid]],
                                     uint sgitg [[simdgroup_index_in_threadgroup]],
                                     uint sl [[thread_index_in_simdgroup]]) {
    uint rows = cfg.x;
    uint out_features = cfg.y;
    uint in_features = cfg.z;
    uint out_stride = cfg.w;
    uint group_col0 = gid.x * 32u;
    uint row0 = gid.y * 8u;
    if (group_col0 >= out_features || row0 >= rows || in_features == 0u || sgitg >= 8u) {
        return;
    }
    uint rows_in_tg = min(8u, rows - row0);
    bool has_in_fwht = (flags & 1u) != 0u;
    bool has_out_fwht = (flags & 2u) != 0u;
    bool has_bias = (flags & 4u) != 0u;
    bool add_residual = (flags & 16u) != 0u;

    ulong words_per_row = ulong(in_features >> 3u);
    ulong groups_per_row = ulong(in_features >> 5u);

    threadgroup float shared_x[8][256];
    threadgroup float shared_y[8][32];

    float acc[8][4];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (uint tile_base = 0u; tile_base < in_features; tile_base += 256u) {
        uint tile_cols = min(256u, in_features - tile_base);
        uint tile_blocks = tile_cols >> 5u;
        if (sgitg < tile_blocks) {
            uint col_in_tile = sgitg * 32u + sl;
            uint global_col = tile_base + col_in_tile;
            float sign_f = 1.0f;
            if (has_in_fwht) {
                uint mask = in_signs[global_col >> 5u];
                sign_f = ((mask >> sl) & 1u) != 0u ? -1.0f : 1.0f;
            }
            for (uint r = 0u; r < rows_in_tg; ++r) {
                float v = x[ulong(row0 + r) * in_features + global_col] * sign_f;
                if (has_in_fwht) {
                    v = dflash_fwht32_lane(v, sl);
                }
                shared_x[r][col_in_tile] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sl * 8u) < tile_cols) {
            uint word_idx = (tile_base >> 3u) + sl;
            uint group_idx = (tile_base >> 5u) + (sl >> 2u);
            float4 xv0[8];
            float4 xv1[8];
            float xsum[8];
            for (uint r = 0u; r < rows_in_tg; ++r) {
                threadgroup const float4* sx4 = reinterpret_cast<threadgroup const float4*>(shared_x[r]);
                xv0[r] = sx4[sl * 2u + 0u];
                xv1[r] = sx4[sl * 2u + 1u];
                xsum[r] = (xv0[r].x + xv0[r].y + xv0[r].z + xv0[r].w)
                    + (xv1[r].x + xv1[r].y + xv1[r].z + xv1[r].w);
            }

            #pragma unroll
            for (uint c_sub = 0u; c_sub < 4u; ++c_sub) {
                uint col = group_col0 + sgitg * 4u + c_sub;
                if (col < out_features) {
                    uint w = packed[ulong(col) * words_per_row + word_idx];
                    float sc = dflash_bf16_to_f32(scales[ulong(col) * groups_per_row + group_idx]);
                    float bi = dflash_bf16_to_f32(biases[ulong(col) * groups_per_row + group_idx]);
                    float4 n0 = float4(
                        float(w & 0xFu),
                        float((w >> 4u) & 0xFu),
                        float((w >> 8u) & 0xFu),
                        float((w >> 12u) & 0xFu));
                    float4 n1 = float4(
                        float((w >> 16u) & 0xFu),
                        float((w >> 20u) & 0xFu),
                        float((w >> 24u) & 0xFu),
                        float((w >> 28u) & 0xFu));
                    for (uint r = 0u; r < rows_in_tg; ++r) {
                        float dot8 = dot(n0, xv0[r]) + dot(n1, xv1[r]);
                        acc[r][c_sub] = fma(sc, dot8, fma(bi, xsum[r], acc[r][c_sub]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < rows_in_tg; ++r) {
        #pragma unroll
        for (uint c_sub = 0u; c_sub < 4u; ++c_sub) {
            float sum = simd_sum(acc[r][c_sub]);
            if (sl == 0u) {
                shared_y[r][sgitg * 4u + c_sub] = sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg < rows_in_tg) {
        uint out_col = group_col0 + sl;
        float v = shared_y[sgitg][sl];
        if (has_out_fwht) {
            v = dflash_fwht32_lane(v, sl);
            uint out_mask = out_signs[gid.x];
            if (((out_mask >> sl) & 1u) != 0u) {
                v = -v;
            }
        }
        if (out_col < out_features) {
            if (has_bias) {
                v += dflash_bf16_to_f32(linear_bias[out_col]);
            }
            ulong out_idx = ulong(row0 + sgitg) * out_stride + out_col;
            if (add_residual) {
                v += out[out_idx];
            }
            out[out_idx] = v;
        }
    }
}

// Exact 8-way simdgroup-striped radix top-K + SRAM candidate compaction + bitonic sort (`K <= 512`, `K` power of 2).
// Dispatched as `(rows, 1, 512)`.
kernel void dflash_top_k_pool(device const float* logits [[buffer(0)]],
                              device uint* ids [[buffer(1)]],
                              device float* scores [[buffer(2)]],
                              constant uint3& dims [[buffer(3)]], // (rows, vocab, pool_size)
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint vocab = dims.y;
    uint pool_size = dims.z;
    if (gid >= rows || vocab == 0u || pool_size == 0u || pool_size > 512u) {
        return;
    }

    device const float* row = logits + ulong(gid) * vocab;
    device uint* out_ids = ids + ulong(gid) * pool_size;
    device float* out_scores = scores + ulong(gid) * pool_size;

    uint target_k = min(pool_size, vocab);
    const uint lane_bank = tid & 7u;

    threadgroup atomic_uint hist[256][8];
    threadgroup uint cand_k[2048];
    threadgroup uint cand_i[2048];
    threadgroup uint prefix_shared[1];
    threadgroup uint rem_shared[1];
    threadgroup uint chosen_cnt_shared[1];
    threadgroup atomic_uint write_cursor;
    threadgroup uint sort_keys[512];
    threadgroup uint sort_ids[512];

    // Pass 0 (`shift = 24`): 1 vectorized DRAM scan into 8-way lane-bank-striped `hist[256][8]`
    // (spreads same-bucket intra-warp atomics across 8 distinct SRAM banks).
    for (uint i = tid; i < 2048u; i += 512u) {
        atomic_store_explicit(&hist[i >> 3u][i & 7u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vec_limit = vocab & ~3u;
    for (uint idx4 = tid * 4u; idx4 < vec_limit; idx4 += 2048u) {
        float4 rv = *reinterpret_cast<device const float4*>(row + idx4);
        #pragma unroll
        for (uint lane_j = 0u; lane_j < 4u; ++lane_j) {
            uint key = dflash_score_key_f32(rv[lane_j]);
            atomic_fetch_add_explicit(&hist[key >> 24u][lane_bank], 1u, memory_order_relaxed);
        }
    }
    for (uint idx = vec_limit + tid; idx < vocab; idx += 512u) {
        uint key = dflash_score_key_f32(row[idx]);
        atomic_fetch_add_explicit(&hist[key >> 24u][lane_bank], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        uint sum = 0u;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            sum += atomic_load_explicit(&hist[tid][r], memory_order_relaxed);
        }
        atomic_store_explicit(&hist[tid][0], sum, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint rem = target_k;
        uint chosen = 0u;
        uint chosen_cnt = 0u;
        for (int b = 255; b >= 0; --b) {
            uint cnt = atomic_load_explicit(&hist[uint(b)][0], memory_order_relaxed);
            if (cnt >= rem) {
                chosen = uint(b);
                chosen_cnt = cnt;
                break;
            }
            rem -= cnt;
        }
        prefix_shared[0] = chosen << 24u;
        rem_shared[0] = rem;
        chosen_cnt_shared[0] = chosen_cnt;
        atomic_store_explicit(&write_cursor, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0_prefix = prefix_shared[0];
    const uint b0_bucket = b0_prefix >> 24u;
    const uint gt0_cnt = target_k - rem_shared[0];
    const uint total_ge_b0 = gt0_cnt + chosen_cnt_shared[0];

    // Fast path (`>99.9%` of real logits): all `(key >> 24) >= b0_bucket` candidates fit in `cand_k[2048]`,
    // completing Passes 1..3 + exact tie-broken top-K in SRAM with ONLY 2 total DRAM scans!
    if (total_ge_b0 <= 2048u) {
        for (uint idx4 = tid * 4u; idx4 < vec_limit; idx4 += 2048u) {
            float4 rv = *reinterpret_cast<device const float4*>(row + idx4);
            #pragma unroll
            for (uint lane_j = 0u; lane_j < 4u; ++lane_j) {
                uint key = dflash_score_key_f32(rv[lane_j]);
                if ((key >> 24u) >= b0_bucket) {
                    uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < 2048u) {
                        cand_k[pos] = key;
                        cand_i[pos] = idx4 + lane_j;
                    }
                }
            }
        }
        for (uint idx = vec_limit + tid; idx < vocab; idx += 512u) {
            uint key = dflash_score_key_f32(row[idx]);
            if ((key >> 24u) >= b0_bucket) {
                uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                if (pos < 2048u) {
                    cand_k[pos] = key;
                    cand_i[pos] = idx;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_cand = min(2048u, atomic_load_explicit(&write_cursor, memory_order_relaxed));
        for (uint pass = 1u; pass < 4u; ++pass) {
            uint shift = (3u - pass) * 8u;
            if (tid < 256u) {
                atomic_store_explicit(&hist[tid][0], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint cur_prefix = prefix_shared[0];
            uint mask = ~0u << (32u - pass * 8u);
            for (uint c = tid; c < n_cand; c += 512u) {
                uint key = cand_k[c];
                if ((key & mask) == cur_prefix) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu][0], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = rem_shared[0];
                uint chosen = 0u;
                uint chosen_cnt = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint cnt = atomic_load_explicit(&hist[uint(b)][0], memory_order_relaxed);
                    if (cnt >= rem) {
                        chosen = uint(b);
                        chosen_cnt = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                prefix_shared[0] = cur_prefix | (chosen << shift);
                rem_shared[0] = rem;
                chosen_cnt_shared[0] = chosen_cnt;
                atomic_store_explicit(&write_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint kth_key = prefix_shared[0];
        const uint tie_needed = rem_shared[0];
        const uint kth_cnt = chosen_cnt_shared[0];
        sort_keys[tid] = 0u;
        sort_ids[tid] = 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kth_cnt <= tie_needed) {
            for (uint c = tid; c < n_cand; c += 512u) {
                uint key = cand_k[c];
                if (key >= kth_key) {
                    uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        sort_keys[pos] = key;
                        sort_ids[pos] = cand_i[c];
                    }
                }
            }
        } else {
            const uint gt_total = target_k - tie_needed;
            for (uint c = tid; c < n_cand; c += 512u) {
                uint key = cand_k[c];
                uint idx = cand_i[c];
                if (key > kth_key) {
                    uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        sort_keys[pos] = key;
                        sort_ids[pos] = idx;
                    }
                } else if (key == kth_key) {
                    uint tie_rank = 0u;
                    for (uint o = 0u; o < n_cand; ++o) {
                        tie_rank += (cand_k[o] == kth_key && cand_i[o] < idx) ? 1u : 0u;
                    }
                    if (tie_rank < tie_needed) {
                        uint pos = gt_total + tie_rank;
                        if (pos < pool_size) {
                            sort_keys[pos] = key;
                            sort_ids[pos] = idx;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // Fallback for dense ties (`total_ge_b0 > 2048`): finish Passes 1..3 over DRAM using 8-way lane-bank-striped `hist`.
        for (uint pass = 1u; pass < 4u; ++pass) {
            uint shift = (3u - pass) * 8u;
            for (uint i = tid; i < 2048u; i += 512u) {
                atomic_store_explicit(&hist[i >> 3u][i & 7u], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint cur_prefix = prefix_shared[0];
            uint mask = ~0u << (32u - pass * 8u);
            for (uint idx4 = tid * 4u; idx4 < vec_limit; idx4 += 2048u) {
                float4 rv = *reinterpret_cast<device const float4*>(row + idx4);
                #pragma unroll
                for (uint lane_j = 0u; lane_j < 4u; ++lane_j) {
                    uint key = dflash_score_key_f32(rv[lane_j]);
                    if ((key & mask) == cur_prefix) {
                        atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu][lane_bank], 1u, memory_order_relaxed);
                    }
                }
            }
            for (uint idx = vec_limit + tid; idx < vocab; idx += 512u) {
                uint key = dflash_score_key_f32(row[idx]);
                if ((key & mask) == cur_prefix) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu][lane_bank], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 256u) {
                uint sum = 0u;
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    sum += atomic_load_explicit(&hist[tid][r], memory_order_relaxed);
                }
                atomic_store_explicit(&hist[tid][0], sum, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = rem_shared[0];
                uint chosen = 0u;
                uint chosen_cnt = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint cnt = atomic_load_explicit(&hist[uint(b)][0], memory_order_relaxed);
                    if (cnt >= rem) {
                        chosen = uint(b);
                        chosen_cnt = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                prefix_shared[0] = cur_prefix | (chosen << shift);
                rem_shared[0] = rem;
                chosen_cnt_shared[0] = chosen_cnt;
                atomic_store_explicit(&write_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint kth_key = prefix_shared[0];
        sort_keys[tid] = 0u;
        sort_ids[tid] = 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (chosen_cnt_shared[0] <= rem_shared[0]) {
            for (uint idx = tid; idx < vocab; idx += 512u) {
                uint key = dflash_score_key_f32(row[idx]);
                if (key >= kth_key) {
                    uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        sort_keys[pos] = key;
                        sort_ids[pos] = idx;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint idx = tid; idx < vocab; idx += 512u) {
                uint key = dflash_score_key_f32(row[idx]);
                if (key > kth_key) {
                    uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        sort_keys[pos] = key;
                        sort_ids[pos] = idx;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup ushort eq_scan[512];
            threadgroup atomic_uint any_eq_flag;
            for (uint base = 0u; base < vocab; base += 512u) {
                uint cur_written = atomic_load_explicit(&write_cursor, memory_order_relaxed);
                if (cur_written >= target_k) {
                    break;
                }
                if (tid == 0u) {
                    atomic_store_explicit(&any_eq_flag, 0u, memory_order_relaxed);
                }
                uint idx = base + tid;
                bool match_eq = idx < vocab && dflash_score_key_f32(row[idx]) == kth_key;
                eq_scan[tid] = match_eq ? 1u : 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (match_eq) {
                    atomic_store_explicit(&any_eq_flag, 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (atomic_load_explicit(&any_eq_flag, memory_order_relaxed) == 0u) {
                    continue;
                }
                for (uint step = 1u; step < 512u; step <<= 1u) {
                    ushort add_v = tid >= step ? eq_scan[tid - step] : 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    eq_scan[tid] += add_v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (match_eq) {
                    uint rank = uint(eq_scan[tid]) - 1u;
                    uint pos = cur_written + rank;
                    if (pos < target_k) {
                        sort_keys[pos] = kth_key;
                        sort_ids[pos] = idx;
                    }
                }
                if (tid == 511u) {
                    uint total_eq = uint(eq_scan[511]);
                    uint next_written = min(target_k, cur_written + total_eq);
                    atomic_store_explicit(&write_cursor, next_written, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Full 512-element bitonic sort in descending `(key, -id)` order.
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                uint ka = sort_keys[tid];
                uint ia = sort_ids[tid];
                uint kb = sort_keys[ixj];
                uint ib = sort_ids[ixj];
                bool a_better = (ka > kb) || (ka == kb && ia < ib);
                bool dir_desc = (tid & k) == 0u;
                if (a_better != dir_desc) {
                    sort_keys[tid] = kb;
                    sort_ids[tid] = ib;
                    sort_keys[ixj] = ka;
                    sort_ids[ixj] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < pool_size) {
        uint win_id = sort_ids[tid];
        out_ids[tid] = win_id < vocab ? win_id : 0u;
        out_scores[tid] = win_id < vocab ? dflash_score_from_key_f32(sort_keys[tid]) : -INFINITY;
    }
}

// 2-stage parallel exact top-K Stage 1 (`(chunks, rows, 256)` -> `chunks * rows` TGs across all GPU cores):
// Extracts unsorted exact top-`pool_size` (`pool_size <= 512`) `(key, global_id)` pairs per vocabulary chunk
// into `chunk_pairs` (`uint2(key, id)` `[rows, chunks * pool_size]`).
kernel void dflash_top_k_chunk_stage1(device const float* logits [[buffer(0)]],
                                      device uint2* chunk_pairs [[buffer(1)]],
                                      constant uint4& dims [[buffer(2)]], // (rows, vocab, pool_size, chunks)
                                      uint2 gid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint vocab = dims.y;
    const uint pool_size = dims.z;
    const uint chunks = dims.w;
    const uint chunk_idx = gid.x;
    const uint row_idx = gid.y;
    if (row_idx >= rows || chunk_idx >= chunks || vocab == 0u || pool_size == 0u || pool_size > 512u) {
        return;
    }

    const uint chunk_stride = ((vocab + chunks - 1u) / chunks + 3u) & ~3u;
    const uint c_begin = chunk_idx * chunk_stride;
    const uint c_end = min(vocab, c_begin + chunk_stride);
    device uint2* out_pairs = chunk_pairs + ulong(row_idx * chunks + chunk_idx) * ulong(pool_size);
    if (c_begin >= c_end) {
        for (uint i = tid; i < pool_size; i += 256u) {
            out_pairs[i] = uint2(0u, 0xffffffffu);
        }
        return;
    }

    const uint chunk_len = c_end - c_begin;
    const uint target_k = min(pool_size, chunk_len);
    const uint lane_bank = tid & 7u;
    device const float* row = logits + ulong(row_idx) * ulong(vocab) + ulong(c_begin);

    threadgroup atomic_uint hist[256][8];
    threadgroup uint cand_k[2048];
    threadgroup uint cand_i[2048];
    threadgroup uint prefix_shared[1];
    threadgroup uint rem_shared[1];
    threadgroup uint chosen_cnt_shared[1];
    threadgroup atomic_uint write_cursor;

    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i >> 3u][i & 7u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vec_limit = chunk_len & ~3u;
    for (uint idx4 = tid * 4u; idx4 < vec_limit; idx4 += 1024u) {
        const float4 rv = *reinterpret_cast<device const float4*>(row + idx4);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = dflash_score_key_f32(rv[j]);
            atomic_fetch_add_explicit(&hist[key >> 24u][lane_bank], 1u, memory_order_relaxed);
        }
    }
    for (uint idx = vec_limit + tid; idx < chunk_len; idx += 256u) {
        const uint key = dflash_score_key_f32(row[idx]);
        atomic_fetch_add_explicit(&hist[key >> 24u][lane_bank], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint sum = 0u;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            sum += atomic_load_explicit(&hist[tid][r], memory_order_relaxed);
        }
        atomic_store_explicit(&hist[tid][0], sum, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint rem = target_k;
        uint chosen = 0u;
        uint chosen_cnt = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint cnt = atomic_load_explicit(&hist[uint(b)][0], memory_order_relaxed);
            if (cnt >= rem) {
                chosen = uint(b);
                chosen_cnt = cnt;
                break;
            }
            rem -= cnt;
        }
        prefix_shared[0] = chosen << 24u;
        rem_shared[0] = rem;
        chosen_cnt_shared[0] = chosen_cnt;
        atomic_store_explicit(&write_cursor, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < pool_size; i += 256u) {
        out_pairs[i] = uint2(0u, 0xffffffffu);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0_bucket = prefix_shared[0] >> 24u;
    const uint total_ge_b0 = (target_k - rem_shared[0]) + chosen_cnt_shared[0];

    if (total_ge_b0 <= 2048u) {
        for (uint idx4 = tid * 4u; idx4 < vec_limit; idx4 += 1024u) {
            const float4 rv = *reinterpret_cast<device const float4*>(row + idx4);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = dflash_score_key_f32(rv[j]);
                if ((key >> 24u) >= b0_bucket) {
                    const uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < 2048u) {
                        cand_k[pos] = key;
                        cand_i[pos] = c_begin + idx4 + j;
                    }
                }
            }
        }
        for (uint idx = vec_limit + tid; idx < chunk_len; idx += 256u) {
            const uint key = dflash_score_key_f32(row[idx]);
            if ((key >> 24u) >= b0_bucket) {
                const uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                if (pos < 2048u) {
                    cand_k[pos] = key;
                    cand_i[pos] = c_begin + idx;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_cand = min(2048u, atomic_load_explicit(&write_cursor, memory_order_relaxed));
        for (uint pass = 1u; pass < 4u; ++pass) {
            const uint shift = (3u - pass) * 8u;
            atomic_store_explicit(&hist[tid][0], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cur_prefix = prefix_shared[0];
            const uint mask = ~0u << (32u - pass * 8u);
            for (uint c = tid; c < n_cand; c += 256u) {
                const uint key = cand_k[c];
                if ((key & mask) == cur_prefix) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu][0], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = rem_shared[0];
                uint chosen = 0u;
                uint chosen_cnt = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint cnt = atomic_load_explicit(&hist[uint(b)][0], memory_order_relaxed);
                    if (cnt >= rem) {
                        chosen = uint(b);
                        chosen_cnt = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                prefix_shared[0] = cur_prefix | (chosen << shift);
                rem_shared[0] = rem;
                chosen_cnt_shared[0] = chosen_cnt;
                atomic_store_explicit(&write_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint kth_key = prefix_shared[0];
        const uint tie_needed = rem_shared[0];
        const uint kth_cnt = chosen_cnt_shared[0];
        if (kth_cnt <= tie_needed) {
            for (uint c = tid; c < n_cand; c += 256u) {
                const uint key = cand_k[c];
                if (key >= kth_key) {
                    const uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        out_pairs[pos] = uint2(key, cand_i[c]);
                    }
                }
            }
        } else {
            const uint gt_total = target_k - tie_needed;
            for (uint c = tid; c < n_cand; c += 256u) {
                const uint key = cand_k[c];
                const uint g_id = cand_i[c];
                if (key > kth_key) {
                    const uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        out_pairs[pos] = uint2(key, g_id);
                    }
                } else if (key == kth_key) {
                    uint tie_rank = 0u;
                    for (uint o = 0u; o < n_cand; ++o) {
                        tie_rank += (cand_k[o] == kth_key && cand_i[o] < g_id) ? 1u : 0u;
                    }
                    if (tie_rank < tie_needed) {
                        const uint pos = gt_total + tie_rank;
                        if (pos < pool_size) {
                            out_pairs[pos] = uint2(key, g_id);
                        }
                    }
                }
            }
        }
    } else {
        for (uint pass = 1u; pass < 4u; ++pass) {
            const uint shift = (3u - pass) * 8u;
            for (uint i = tid; i < 2048u; i += 256u) {
                atomic_store_explicit(&hist[i >> 3u][i & 7u], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cur_prefix = prefix_shared[0];
            const uint mask = ~0u << (32u - pass * 8u);
            for (uint idx4 = tid * 4u; idx4 < vec_limit; idx4 += 1024u) {
                const float4 rv = *reinterpret_cast<device const float4*>(row + idx4);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint key = dflash_score_key_f32(rv[j]);
                    if ((key & mask) == cur_prefix) {
                        atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu][lane_bank], 1u, memory_order_relaxed);
                    }
                }
            }
            for (uint idx = vec_limit + tid; idx < chunk_len; idx += 256u) {
                const uint key = dflash_score_key_f32(row[idx]);
                if ((key & mask) == cur_prefix) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu][lane_bank], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint sum = 0u;
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    sum += atomic_load_explicit(&hist[tid][r], memory_order_relaxed);
                }
                atomic_store_explicit(&hist[tid][0], sum, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = rem_shared[0];
                uint chosen = 0u;
                uint chosen_cnt = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint cnt = atomic_load_explicit(&hist[uint(b)][0], memory_order_relaxed);
                    if (cnt >= rem) {
                        chosen = uint(b);
                        chosen_cnt = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                prefix_shared[0] = cur_prefix | (chosen << shift);
                rem_shared[0] = rem;
                chosen_cnt_shared[0] = chosen_cnt;
                atomic_store_explicit(&write_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint kth_key = prefix_shared[0];
        if (chosen_cnt_shared[0] <= rem_shared[0]) {
            for (uint idx = tid; idx < chunk_len; idx += 256u) {
                const uint key = dflash_score_key_f32(row[idx]);
                if (key >= kth_key) {
                    const uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        out_pairs[pos] = uint2(key, c_begin + idx);
                    }
                }
            }
        } else {
            for (uint idx = tid; idx < chunk_len; idx += 256u) {
                const uint key = dflash_score_key_f32(row[idx]);
                if (key > kth_key) {
                    const uint pos = atomic_fetch_add_explicit(&write_cursor, 1u, memory_order_relaxed);
                    if (pos < pool_size) {
                        out_pairs[pos] = uint2(key, c_begin + idx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup ushort eq_scan[256];
            threadgroup atomic_uint any_eq_flag;
            for (uint base = 0u; base < chunk_len; base += 256u) {
                const uint cur_written = atomic_load_explicit(&write_cursor, memory_order_relaxed);
                if (cur_written >= target_k) {
                    break;
                }
                if (tid == 0u) {
                    atomic_store_explicit(&any_eq_flag, 0u, memory_order_relaxed);
                }
                const uint idx = base + tid;
                const bool match_eq = idx < chunk_len && dflash_score_key_f32(row[idx]) == kth_key;
                eq_scan[tid] = match_eq ? 1u : 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (match_eq) {
                    atomic_store_explicit(&any_eq_flag, 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (atomic_load_explicit(&any_eq_flag, memory_order_relaxed) == 0u) {
                    continue;
                }
                for (uint step = 1u; step < 256u; step <<= 1u) {
                    const ushort add_v = tid >= step ? eq_scan[tid - step] : 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    eq_scan[tid] += add_v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (match_eq) {
                    const uint pos = cur_written + uint(eq_scan[tid]) - 1u;
                    if (pos < target_k) {
                        out_pairs[pos] = uint2(kth_key, c_begin + idx);
                    }
                }
                if (tid == 255u) {
                    const uint next_written = min(target_k, cur_written + uint(eq_scan[255]));
                    atomic_store_explicit(&write_cursor, next_written, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// 2-stage parallel exact top-K Stage 2 (`(rows, 1, 512)`):
// Merges `total_cands = chunks * pool_size <= 2048` Stage-1 `(key, id)` pairs per row entirely in SRAM
// (`16 KiB` -> `2` TGs × `512` threads = `1024` threads/core = 100% Apple10 occupancy)!
kernel void dflash_top_k_chunk_stage2(device const uint2* chunk_pairs [[buffer(0)]],
                                      device uint* ids [[buffer(1)]],
                                      device float* scores [[buffer(2)]],
                                      constant uint4& dims [[buffer(3)]], // (rows, vocab, pool_size, total_cands)
                                      uint gid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint vocab = dims.y;
    const uint pool_size = dims.z;
    const uint total_cands = dims.w;
    if (gid >= rows || vocab == 0u || pool_size == 0u || pool_size > 512u || total_cands > 2048u) {
        return;
    }

    const uint n_sort = (total_cands <= 1024u) ? 1024u : 2048u;
    const uint num_pairs = n_sort >> 1u;
    device const uint2* in_pairs = chunk_pairs + ulong(gid) * ulong(total_cands);
    device uint* out_ids = ids + ulong(gid) * ulong(pool_size);
    device float* out_scores = scores + ulong(gid) * ulong(pool_size);

    threadgroup uint sort_keys[2048];
    threadgroup uint sort_ids[2048];

    for (uint i = tid; i < n_sort; i += 512u) {
        if (i < total_cands) {
            const uint2 p = in_pairs[i];
            const bool valid = p.y < vocab;
            sort_keys[i] = valid ? p.x : 0u;
            sort_ids[i] = valid ? p.y : 0xffffffffu;
        } else {
            sort_keys[i] = 0u;
            sort_ids[i] = 0xffffffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 1024/2048-element bitonic sort in descending `(key, -id)` order.
    for (uint k = 2u; k <= n_sort; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint pair_id = tid; pair_id < num_pairs; pair_id += 512u) {
                const uint low = pair_id & (j - 1u);
                const uint idx_a = ((pair_id - low) << 1u) + low;
                const uint idx_b = idx_a ^ j;
                const uint ka = sort_keys[idx_a];
                const uint ia = sort_ids[idx_a];
                const uint kb = sort_keys[idx_b];
                const uint ib = sort_ids[idx_b];
                const bool a_better = (ka > kb) || (ka == kb && ia < ib);
                const bool dir_desc = (idx_a & k) == 0u;
                if (a_better != dir_desc) {
                    sort_keys[idx_a] = kb;
                    sort_ids[idx_a] = ib;
                    sort_keys[idx_b] = ka;
                    sort_ids[idx_b] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < pool_size) {
        const uint win_id = sort_ids[tid];
        out_ids[tid] = win_id < vocab ? win_id : 0u;
        out_scores[tid] = win_id < vocab ? dflash_score_from_key_f32(sort_keys[tid]) : -INFINITY;
    }
}

// Indexed Q4G64 candidate readout: `out[r, c] = dot(fwht32_in(queries[r]), lm_head[candidate_ids[r, c]])`.
// Dispatched as `(ceil_div(pool_size, 8), rows, 256)`.
kernel void dflash_q4g64_indexed_readout(device const float* queries [[buffer(0)]],
                                         device const uint* candidate_ids [[buffer(1)]],
                                         device const uint* packed [[buffer(2)]],
                                         device const ushort* scales [[buffer(3)]],
                                         device const ushort* biases [[buffer(4)]],
                                         device const uint* in_signs [[buffer(5)]],
                                         device float* out [[buffer(6)]],
                                         constant uint4& cfg [[buffer(7)]], // (rows, pool_size, hidden, vocab)
                                         constant uint2& flags [[buffer(8)]], // (id_row_stride, has_in_fwht)
                                         uint2 gid [[threadgroup_position_in_grid]],
                                         uint sgitg [[simdgroup_index_in_threadgroup]],
                                         uint sl [[thread_index_in_simdgroup]]) {
    uint rows = cfg.x;
    uint pool_size = cfg.y;
    uint hidden = cfg.z;
    uint vocab = cfg.w;
    uint id_row_stride = flags.x;
    bool has_in_fwht = flags.y != 0u;

    uint row = gid.y;
    uint cand = gid.x * 8u + sgitg;
    if (row >= rows || hidden == 0u || vocab == 0u || sgitg >= 8u) {
        return;
    }

    bool cand_valid = cand < pool_size;
    uint token_id = 0u;
    if (cand_valid) {
        uint raw_id = candidate_ids[ulong(row) * id_row_stride + cand];
        token_id = min(raw_id, vocab - 1u);
    }

    ulong words_per_row = ulong(hidden >> 3u);
    ulong groups_per_row = ulong(hidden >> 6u);
    device const float* q_row = queries + ulong(row) * hidden;

    threadgroup float shared_q[2048];
    float acc = 0.0f;

    for (uint tile_base = 0u; tile_base < hidden; tile_base += 2048u) {
        uint tile_cols = min(2048u, hidden - tile_base);
        uint tile_blocks32 = tile_cols >> 5u;
        for (uint b = sgitg; b < tile_blocks32; b += 8u) {
            uint col_in_tile = b * 32u + sl;
            uint global_col = tile_base + col_in_tile;
            float v = q_row[global_col];
            if (has_in_fwht) {
                uint mask = in_signs[global_col >> 5u];
                if (((mask >> sl) & 1u) != 0u) {
                    v = -v;
                }
                v = dflash_fwht32_lane(v, sl);
            }
            shared_q[col_in_tile] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cand_valid) {
            for (uint sub = 0u; sub < tile_cols; sub += 256u) {
                if (sub + sl * 8u < tile_cols) {
                    uint global_col = tile_base + sub + sl * 8u;
                    uint word_idx = global_col >> 3u;
                    uint group_idx = global_col >> 6u;
                    uint w = packed[ulong(token_id) * words_per_row + word_idx];
                    float sc = dflash_bf16_to_f32(scales[ulong(token_id) * groups_per_row + group_idx]);
                    float bi = dflash_bf16_to_f32(biases[ulong(token_id) * groups_per_row + group_idx]);

                    threadgroup const float4* sq4 =
                        reinterpret_cast<threadgroup const float4*>(shared_q + sub);
                    float4 q0 = sq4[sl * 2u + 0u];
                    float4 q1 = sq4[sl * 2u + 1u];
                    float qsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
                    float4 n0 = float4(
                        float(w & 0xFu),
                        float((w >> 4u) & 0xFu),
                        float((w >> 8u) & 0xFu),
                        float((w >> 12u) & 0xFu));
                    float4 n1 = float4(
                        float((w >> 16u) & 0xFu),
                        float((w >> 20u) & 0xFu),
                        float((w >> 24u) & 0xFu),
                        float((w >> 28u) & 0xFu));
                    float dot8 = dot(n0, q0) + dot(n1, q1);
                    acc = fma(sc, dot8, fma(bi, qsum, acc));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (cand_valid) {
        float total = simd_sum(acc);
        if (sl == 0u) {
            out[ulong(row) * pool_size + cand] = total;
        }
    }
}

// Split Weaver prefix `qkv [prefix_len, 3 * model_dim]` into rotated BF16 `prefix_k` (`pos = 0..prefix_len`)
// and BF16 `prefix_v`. Dispatched as `(num_heads, prefix_len, 32)` for `head_dim == 128`.
kernel void dflash_weaver_prefix_kv(device const float* qkv [[buffer(0)]],
                                    device const float* inv_freq [[buffer(1)]],
                                    device ushort* prefix_k [[buffer(2)]],
                                    device ushort* prefix_v [[buffer(3)]],
                                    constant uint3& dims [[buffer(4)]], // (prefix_len, num_heads, head_dim)
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint sl [[thread_index_in_simdgroup]]) {
    uint prefix_len = dims.x;
    uint num_heads = dims.y;
    uint head_dim = dims.z;
    uint head = gid.x;
    uint row = gid.y;
    if (row >= prefix_len || head >= num_heads || head_dim != 128u) {
        return;
    }

    uint model_dim = num_heads * 128u;
    device const float* k_src = qkv + ulong(row) * (3ul * model_dim) + model_dim + head * 128u;
    device const float* v_src = qkv + ulong(row) * (3ul * model_dim) + 2ul * model_dim + head * 128u;
    ulong dst_off = (ulong(row) * num_heads + head) * 128ul;

    float pos = float(row);
    #pragma unroll
    for (uint half_sub = 0u; half_sub < 2u; ++half_sub) {
        uint d0 = half_sub * 32u + sl;
        uint d1 = d0 + 64u;
        float angle = pos * inv_freq[d0];
        float c_val = cos(angle);
        float s_val = sin(angle);
        float k0 = k_src[d0];
        float k1 = k_src[d1];
        prefix_k[dst_off + d0] = dflash_f32_to_bf16_rne(k0 * c_val - k1 * s_val);
        prefix_k[dst_off + d1] = dflash_f32_to_bf16_rne(k1 * c_val + k0 * s_val);
        prefix_v[dst_off + d0] = dflash_f32_to_bf16_rne(v_src[d0]);
        prefix_v[dst_off + d1] = dflash_f32_to_bf16_rne(v_src[d1]);
    }
}

// Weaver ancestor attention (`head_dim == 128`): rotates Q and K at `pos = depth + 1`,
// attends over `prefix_kv[0..prefix_len]` + `node_kv[ancestors[0..ancestors]]` + own `(K, V)`,
// and writes `(K, V)` into `node_kv[tree_slot]`. Dispatched as `(num_heads, rows, 32)`.
kernel void dflash_weaver_ancestor_attn(device const float* qkv [[buffer(0)]],
                                        device const ushort* prefix_k [[buffer(1)]],
                                        device const ushort* prefix_v [[buffer(2)]],
                                        device ushort* node_k [[buffer(3)]],
                                        device ushort* node_v [[buffer(4)]],
                                        device const float* inv_freq [[buffer(5)]],
                                        device const uint* node_metadata [[buffer(6)]],
                                        device const uint* ancestor_indices [[buffer(7)]],
                                        device const uint* node_valid [[buffer(8)]],
                                        device float* out [[buffer(9)]],
                                        constant uint4& dims [[buffer(10)]], // (rows, prefix_len, ancestor_stride, node_capacity)
                                        constant uint3& heads_cfg [[buffer(11)]], // (num_heads, head_dim, max_depth)
                                        constant float& scale [[buffer(12)]],
                                        uint2 gid [[threadgroup_position_in_grid]],
                                        uint sl [[thread_index_in_simdgroup]]) {
    uint rows = dims.x;
    uint prefix_len = dims.y;
    uint ancestor_stride = dims.z;
    uint node_capacity = dims.w;
    uint num_heads = heads_cfg.x;
    uint head_dim = heads_cfg.y;
    uint max_depth = heads_cfg.z;

    uint head = gid.x;
    uint row = gid.y;
    if (row >= rows || head >= num_heads || head_dim != 128u) {
        return;
    }

    uint depth = min(node_metadata[0u * rows + row], max_depth > 0u ? (max_depth - 1u) : 0u);
    uint ancestors = min(node_metadata[1u * rows + row], ancestor_stride);
    uint tree_slot = node_metadata[2u * rows + row];
    bool valid = node_valid[row] != 0u;

    uint model_dim = num_heads * 128u;
    device const float* q_src = qkv + ulong(row) * (3ul * model_dim) + head * 128u;
    device const float* k_src = q_src + model_dim;
    device const float* v_src = q_src + 2ul * model_dim;

    // Each lane `sl in 0..32` holds indices `(sl, sl+32, sl+64, sl+96)` so `rotate_half` is purely local!
    float pos = float(depth + 1u);
    float a0 = pos * inv_freq[sl];
    float a1 = pos * inv_freq[sl + 32u];
    float c0 = cos(a0), s0 = sin(a0);
    float c1 = cos(a1), s1 = sin(a1);

    float q_raw0 = q_src[sl], q_raw2 = q_src[sl + 64u];
    float q_raw1 = q_src[sl + 32u], q_raw3 = q_src[sl + 96u];
    float4 q_reg = float4(
        q_raw0 * c0 - q_raw2 * s0,
        q_raw1 * c1 - q_raw3 * s1,
        q_raw2 * c0 + q_raw0 * s0,
        q_raw3 * c1 + q_raw1 * s1);

    float k_raw0 = k_src[sl], k_raw2 = k_src[sl + 64u];
    float k_raw1 = k_src[sl + 32u], k_raw3 = k_src[sl + 96u];
    float4 k_own = float4(
        k_raw0 * c0 - k_raw2 * s0,
        k_raw1 * c1 - k_raw3 * s1,
        k_raw2 * c0 + k_raw0 * s0,
        k_raw3 * c1 + k_raw1 * s1);
    float4 v_own = float4(v_src[sl], v_src[sl + 32u], v_src[sl + 64u], v_src[sl + 96u]);

    // Quantize-match BF16 storage on own K/V so own-token attention matches stored BF16 representation.
    ushort4 k_own_bf16 = ushort4(
        dflash_f32_to_bf16_rne(k_own.x),
        dflash_f32_to_bf16_rne(k_own.y),
        dflash_f32_to_bf16_rne(k_own.z),
        dflash_f32_to_bf16_rne(k_own.w));
    ushort4 v_own_bf16 = ushort4(
        dflash_f32_to_bf16_rne(v_own.x),
        dflash_f32_to_bf16_rne(v_own.y),
        dflash_f32_to_bf16_rne(v_own.z),
        dflash_f32_to_bf16_rne(v_own.w));
    k_own = float4(
        dflash_bf16_to_f32(k_own_bf16.x),
        dflash_bf16_to_f32(k_own_bf16.y),
        dflash_bf16_to_f32(k_own_bf16.z),
        dflash_bf16_to_f32(k_own_bf16.w));
    v_own = float4(
        dflash_bf16_to_f32(v_own_bf16.x),
        dflash_bf16_to_f32(v_own_bf16.y),
        dflash_bf16_to_f32(v_own_bf16.z),
        dflash_bf16_to_f32(v_own_bf16.w));

    float4 acc = float4(0.0f);
    float rmax = -INFINITY;
    float denom = 0.0f;

    uint total_keys = prefix_len + ancestors + 1u;
    for (uint idx = 0u; idx < total_keys; ++idx) {
        float4 kv;
        float4 vv;
        if (idx < prefix_len) {
            ulong off = (ulong(idx) * num_heads + head) * 128ul;
            kv = float4(
                dflash_bf16_to_f32(prefix_k[off + sl]),
                dflash_bf16_to_f32(prefix_k[off + sl + 32u]),
                dflash_bf16_to_f32(prefix_k[off + sl + 64u]),
                dflash_bf16_to_f32(prefix_k[off + sl + 96u]));
            vv = float4(
                dflash_bf16_to_f32(prefix_v[off + sl]),
                dflash_bf16_to_f32(prefix_v[off + sl + 32u]),
                dflash_bf16_to_f32(prefix_v[off + sl + 64u]),
                dflash_bf16_to_f32(prefix_v[off + sl + 96u]));
        } else if (idx < prefix_len + ancestors) {
            uint anc_slot = ancestor_indices[ulong(row) * ancestor_stride + (idx - prefix_len)];
            anc_slot = node_capacity > 0u ? min(anc_slot, node_capacity - 1u) : 0u;
            ulong off = (ulong(anc_slot) * num_heads + head) * 128ul;
            kv = float4(
                dflash_bf16_to_f32(node_k[off + sl]),
                dflash_bf16_to_f32(node_k[off + sl + 32u]),
                dflash_bf16_to_f32(node_k[off + sl + 64u]),
                dflash_bf16_to_f32(node_k[off + sl + 96u]));
            vv = float4(
                dflash_bf16_to_f32(node_v[off + sl]),
                dflash_bf16_to_f32(node_v[off + sl + 32u]),
                dflash_bf16_to_f32(node_v[off + sl + 64u]),
                dflash_bf16_to_f32(node_v[off + sl + 96u]));
        } else {
            kv = k_own;
            vv = v_own;
        }

        float score = simd_sum(dot(q_reg, kv)) * scale;
        float new_max = max(rmax, score);
        float rescale = denom > 0.0f ? exp(rmax - new_max) : 0.0f;
        float weight = exp(score - new_max);
        denom = fma(denom, rescale, weight);
        acc = fma(float4(weight), vv, acc * rescale);
        rmax = new_max;
    }

    if (valid && tree_slot < node_capacity) {
        ulong store_off = (ulong(tree_slot) * num_heads + head) * 128ul;
        node_k[store_off + sl] = k_own_bf16.x;
        node_k[store_off + sl + 32u] = k_own_bf16.y;
        node_k[store_off + sl + 64u] = k_own_bf16.z;
        node_k[store_off + sl + 96u] = k_own_bf16.w;
        node_v[store_off + sl] = v_own_bf16.x;
        node_v[store_off + sl + 32u] = v_own_bf16.y;
        node_v[store_off + sl + 64u] = v_own_bf16.z;
        node_v[store_off + sl + 96u] = v_own_bf16.w;
    }

    float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
    ulong out_off = (ulong(row) * num_heads + head) * 128ul;
    out[out_off + sl] = acc.x * inv_d;
    out[out_off + sl + 32u] = acc.y * inv_d;
    out[out_off + sl + 64u] = acc.z * inv_d;
    out[out_off + sl + 96u] = acc.w * inv_d;
}

// Initialize Weaver `packed_tree`, `frontier`, `slot_ancestors`, and round-0 root batch metadata on GPU.
// Dispatched as `(1, 1, 256)`.
kernel void dflash_weaver_init(device const uint* tokens [[buffer(0)]],
                               device uint* packed_tree [[buffer(1)]],
                               device uint* frontier [[buffer(2)]],
                               device uint* slot_ancestors [[buffer(3)]],
                               device uint* node_token_ids [[buffer(4)]],
                               device uint* node_metadata [[buffer(5)]],
                               device uint* node_ancestor_indices [[buffer(6)]],
                               device uint* node_valid [[buffer(7)]],
                               constant uint4& dims [[buffer(8)]], // (tree_slot_count, frontier_capacity, ancestor_stride, expand_per_round)
                               uint tid [[thread_index_in_threadgroup]]) {
    uint tree_slots = dims.x;
    uint frontier_cap = dims.y;
    uint anc_stride = dims.z;
    uint expand_per_round = dims.w;
    uint root_token = tokens[0];

    uint total_tree_words = 6u * tree_slots;
    for (uint i = tid; i < total_tree_words; i += 256u) {
        uint field = i / tree_slots;
        packed_tree[i] = (field == 1u) ? 0xffffffffu : 0u;
    }
    uint total_frontier_words = 7u * frontier_cap;
    for (uint i = tid; i < total_frontier_words; i += 256u) {
        frontier[i] = 0u;
    }
    uint total_slot_anc = tree_slots * anc_stride;
    for (uint i = tid; i < total_slot_anc; i += 256u) {
        slot_ancestors[i] = 0u;
    }
    uint total_node_anc = expand_per_round * anc_stride;
    for (uint i = tid; i < total_node_anc; i += 256u) {
        node_ancestor_indices[i] = 0u;
    }
    for (uint i = tid; i < 3u * expand_per_round; i += 256u) {
        node_metadata[i] = 0u;
    }
    for (uint i = tid; i < expand_per_round; i += 256u) {
        node_token_ids[i] = (i == 0u) ? root_token : 0u;
        node_valid[i] = (i == 0u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u && tree_slots > 0u) {
        packed_tree[0u * tree_slots + 0u] = root_token; // TokenId
        packed_tree[5u * tree_slots + 0u] = 1u;         // Valid
    }
}

inline bool dflash_weaver_better(uint score, uint token, uint index, uint best_score, uint best_token, uint best_index) {
    return score > best_score
        || (score == best_score && (token < best_token || (token == best_token && index < best_index)));
}

// Fused Weaver child selection + next-round frontier expansion (`1` threadgroup of `256` threads).
// Dispatched as `(1, 1, 256)`.
kernel void dflash_weaver_select_fused(device const float* residual_logits [[buffer(0)]],
                                       device uint* frontier [[buffer(1)]],
                                       device uint* packed_tree [[buffer(2)]],
                                       device uint* slot_ancestors [[buffer(3)]],
                                       device uint* node_token_ids [[buffer(4)]],
                                       device uint* node_metadata [[buffer(5)]],
                                       device uint* node_ancestor_indices [[buffer(6)]],
                                       device uint* node_valid [[buffer(7)]],
                                       device const uint* candidate_pool_ids [[buffer(8)]],
                                       device const float* candidate_pool_logits [[buffer(9)]],
                                       device uint* node_candidate_ids [[buffer(10)]],
                                       device float* node_candidate_logits [[buffer(11)]],
                                       constant uint4& cfg0 [[buffer(12)]], // (children_rows, children_from_pool, pool_size, expand_width)
                                       constant uint4& cfg1 [[buffer(13)]], // (frontier_capacity, tree_slot_count, next_node_count, next_batch_start)
                                       constant uint3& cfg2 [[buffer(14)]], // (ancestor_stride, lookahead_count, candidate_depth_count)
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sgitg [[simdgroup_index_in_threadgroup]],
                                       uint sl [[thread_index_in_simdgroup]]) {
    uint children_rows = cfg0.x;
    bool children_from_pool = cfg0.y != 0u;
    uint candidates = cfg0.z;
    uint expand_width = cfg0.w;

    uint frontier_capacity = cfg1.x;
    uint tree_slot_count = cfg1.y;
    uint next_node_count = cfg1.z;
    uint next_batch_start = cfg1.w;

    uint ancestor_stride = cfg2.x;
    uint lookahead_count = cfg2.y;
    uint candidate_depth_count = cfg2.z;

    if (candidates == 0u || candidates > 512u || expand_width == 0u || expand_width > candidates
        || frontier_capacity == 0u || frontier_capacity > 2048u || tree_slot_count == 0u || sgitg >= 8u) {
        return;
    }

    threadgroup float reduce_float[8];
    threadgroup uint reduce_score[8];
    threadgroup uint reduce_token[8];
    threadgroup uint reduce_index[8];
    threadgroup float logit_max_shared[1];
    threadgroup float log_sum_shared[1];
    threadgroup uint winner_token_shared[1];
    threadgroup uint winner_index_shared[1];

    device const float* cand_logits_src = children_from_pool ? candidate_pool_logits : node_candidate_logits;
    device const uint* cand_ids_src = children_from_pool ? candidate_pool_ids : node_candidate_ids;

    // Part A: Top `expand_width` children for each active row in this round (`children_rows <= 4`).
    for (uint row = 0u; row < children_rows; ++row) {
        bool row_active = node_valid[row] != 0u && node_metadata[2u * children_rows + row] < tree_slot_count;
        uint tree_slot = row_active ? node_metadata[2u * children_rows + row] : 0u;
        uint frontier_base = tree_slot * expand_width;
        uint base = row * candidates;

        uint idx0 = tid;
        uint idx1 = tid + 256u;
        bool valid0 = row_active && idx0 < candidates;
        bool valid1 = row_active && idx1 < candidates;
        float logit0 = valid0 ? (cand_logits_src[base + idx0] + residual_logits[base + idx0]) : -INFINITY;
        float logit1 = valid1 ? (cand_logits_src[base + idx1] + residual_logits[base + idx1]) : -INFINITY;
        uint tok0 = valid0 ? cand_ids_src[base + idx0] : 0xffffffffu;
        uint tok1 = valid1 ? cand_ids_src[base + idx1] : 0xffffffffu;
        uint score0 = valid0 ? dflash_score_key_f32(logit0) : 0u;
        uint score1 = valid1 ? dflash_score_key_f32(logit1) : 0u;
        bool active0 = valid0;
        bool active1 = valid1;

        float sg_max = simd_max(fmax(logit0, logit1));
        if (sl == 0u) {
            reduce_float[sgitg] = sg_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            float gv = sl < 8u ? reduce_float[sl] : -INFINITY;
            float m = simd_max(gv);
            if (sl == 0u) {
                logit_max_shared[0] = m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float lmax = logit_max_shared[0];
        float lsum = (valid0 ? exp(logit0 - lmax) : 0.0f) + (valid1 ? exp(logit1 - lmax) : 0.0f);
        float sg_sum = simd_sum(lsum);
        if (sl == 0u) {
            reduce_float[sgitg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            float gv = sl < 8u ? reduce_float[sl] : 0.0f;
            float tot = simd_sum(gv);
            if (sl == 0u) {
                log_sum_shared[0] = log(tot) + lmax;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float log_sum = log_sum_shared[0];
        for (uint child = 0u; child < expand_width; ++child) {
            uint l_score = 0u;
            uint l_tok = 0xffffffffu;
            uint l_idx = 0xffffffffu;
            if (active0) {
                l_score = score0;
                l_tok = tok0;
                l_idx = idx0;
            }
            if (active1 && dflash_weaver_better(score1, tok1, idx1, l_score, l_tok, l_idx)) {
                l_score = score1;
                l_tok = tok1;
                l_idx = idx1;
            }

            uint sg_sc = simd_max(l_score);
            uint sg_tk = simd_min(l_score == sg_sc ? l_tok : 0xffffffffu);
            uint sg_ix = simd_min(l_score == sg_sc && l_tok == sg_tk ? l_idx : 0xffffffffu);
            if (sl == 0u) {
                reduce_score[sgitg] = sg_sc;
                reduce_token[sgitg] = sg_tk;
                reduce_index[sgitg] = sg_ix;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgitg == 0u) {
                bool lv = sl < 8u;
                uint g_sc = lv ? reduce_score[sl] : 0u;
                uint sel_sc = simd_max(g_sc);
                uint g_tk = (lv && g_sc == sel_sc) ? reduce_token[sl] : 0xffffffffu;
                uint sel_tk = simd_min(g_tk);
                uint g_ix = (lv && g_sc == sel_sc && g_tk == sel_tk) ? reduce_index[sl] : 0xffffffffu;
                uint sel_ix = simd_min(g_ix);
                if (sl == 0u) {
                    winner_token_shared[0] = sel_tk;
                    winner_index_shared[0] = sel_ix;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint win_tok = winner_token_shared[0];
            uint win_idx = winner_index_shared[0];
            if (row_active && tid == 0u && win_idx < candidates) {
                uint f_slot = frontier_base + child;
                if (f_slot < frontier_capacity) {
                    float win_logit = cand_logits_src[base + win_idx] + residual_logits[base + win_idx];
                    float edge_lp = win_logit - log_sum;
                    float parent_lp = as_type<float>(packed_tree[3u * tree_slot_count + tree_slot]);
                    float cum_lp = parent_lp + edge_lp;
                    uint child_depth = packed_tree[2u * tree_slot_count + tree_slot] + 1u;
                    frontier[0u * frontier_capacity + f_slot] = win_tok;
                    frontier[1u * frontier_capacity + f_slot] = tree_slot;
                    frontier[2u * frontier_capacity + f_slot] = child_depth;
                    frontier[3u * frontier_capacity + f_slot] = as_type<uint>(cum_lp);
                    frontier[4u * frontier_capacity + f_slot] = as_type<uint>(edge_lp);
                    frontier[5u * frontier_capacity + f_slot] = dflash_score_key_f32(cum_lp);
                    frontier[6u * frontier_capacity + f_slot] = 1u;
                }
            }
            active0 = active0 && idx0 != win_idx;
            active1 = active1 && idx1 != win_idx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Part B: Select top `next_node_count` expandable frontier nodes for the next Weaver round.
    if (next_node_count == 0u || next_node_count > 32u || ancestor_stride == 0u
        || next_batch_start + next_node_count > tree_slot_count || candidate_depth_count == 0u) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    threadgroup uint4 reduce4[8];
    threadgroup uint winner_slots[32];
    threadgroup uint node_cand_depths[32];

    bool entry_active[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        uint f_slot = tid + e * 256u;
        entry_active[e] = f_slot < frontier_capacity && frontier[6u * frontier_capacity + f_slot] != 0u;
    }

    for (uint child = 0u; child < next_node_count; ++child) {
        uint4 local = uint4(0u, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        #pragma unroll
        for (uint e = 0u; e < 8u; ++e) {
            uint f_slot = tid + e * 256u;
            if (entry_active[e]) {
                uint depth = frontier[2u * frontier_capacity + f_slot];
                uint key = frontier[5u * frontier_capacity + f_slot];
                uint parent = frontier[1u * frontier_capacity + f_slot];
                uint token = frontier[0u * frontier_capacity + f_slot];
                uint packed_key = ((depth < lookahead_count ? 1u : 0u) << 31u) | (key >> 1u);
                if (packed_key > local.x
                    || (packed_key == local.x && (parent < local.y || (parent == local.y && token < local.z)))) {
                    local = uint4(packed_key, parent, token, f_slot);
                }
            }
        }

        uint4 sg_best;
        sg_best.x = simd_max(local.x);
        sg_best.y = simd_min(local.x == sg_best.x ? local.y : 0xffffffffu);
        sg_best.z = simd_min(all(local.xy == sg_best.xy) ? local.z : 0xffffffffu);
        sg_best.w = simd_min(all(local.xyz == sg_best.xyz) ? local.w : 0xffffffffu);
        if (sl == 0u) {
            reduce4[sgitg] = sg_best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0u) {
            uint4 p = sl < 8u ? reduce4[sl] : uint4(0u, 0xffffffffu, 0xffffffffu, 0xffffffffu);
            uint4 sel;
            sel.x = simd_max(p.x);
            sel.y = simd_min(p.x == sel.x ? p.y : 0xffffffffu);
            sel.z = simd_min(all(p.xy == sel.xy) ? p.z : 0xffffffffu);
            sel.w = simd_min(all(p.xyz == sel.xyz) ? p.w : 0xffffffffu);
            if (sl == 0u) {
                winner_slots[child] = sel.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint chosen_f_slot = winner_slots[child];
        #pragma unroll
        for (uint e = 0u; e < 8u; ++e) {
            entry_active[e] = entry_active[e] && (tid + e * 256u) != chosen_f_slot;
        }
    }

    if (tid < next_node_count) {
        uint node = tid;
        uint f_slot = winner_slots[node];
        bool real = f_slot != 0xffffffffu;
        uint t_slot = next_batch_start + node;

        uint token = real ? frontier[0u * frontier_capacity + f_slot] : 0u;
        uint parent = real ? frontier[1u * frontier_capacity + f_slot] : 0xffffffffu;
        uint depth = real ? frontier[2u * frontier_capacity + f_slot] : 0u;
        uint cum_lp = real ? frontier[3u * frontier_capacity + f_slot] : 0u;
        uint edge_lp = real ? frontier[4u * frontier_capacity + f_slot] : 0u;

        packed_tree[0u * tree_slot_count + t_slot] = token;
        packed_tree[1u * tree_slot_count + t_slot] = parent;
        packed_tree[2u * tree_slot_count + t_slot] = depth;
        packed_tree[3u * tree_slot_count + t_slot] = cum_lp;
        packed_tree[4u * tree_slot_count + t_slot] = edge_lp;
        packed_tree[5u * tree_slot_count + t_slot] = real ? 1u : 0u;

        if (real) {
            frontier[6u * frontier_capacity + f_slot] = 0u;
        }

        uint p_slot = (real && parent < tree_slot_count) ? parent : 0u;
        for (uint idx = 0u; idx < ancestor_stride; ++idx) {
            uint anc = (real && idx + 1u <= depth)
                ? (idx + 1u == depth ? p_slot : slot_ancestors[p_slot * ancestor_stride + idx])
                : 0u;
            slot_ancestors[t_slot * ancestor_stride + idx] = anc;
            node_ancestor_indices[node * ancestor_stride + idx] = anc;
        }

        node_token_ids[node] = token;
        node_metadata[0u * next_node_count + node] = depth < lookahead_count ? depth : 0u;
        node_metadata[1u * next_node_count + node] = depth;
        node_metadata[2u * next_node_count + node] = t_slot;
        node_valid[node] = (real && depth < lookahead_count) ? 1u : 0u;
        node_cand_depths[node] = depth;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint node = 0u; node < next_node_count; ++node) {
        uint d = node_cand_depths[node];
        if (d >= candidate_depth_count) {
            continue;
        }
        uint src_off = d * candidates;
        uint dst_off = node * candidates;
        for (uint c = tid; c < candidates; c += 256u) {
            node_candidate_ids[dst_off + c] = candidate_pool_ids[src_off + c];
            node_candidate_logits[dst_off + c] = candidate_pool_logits[src_off + c];
        }
    }
}

// Stage `[rows, hidden]` FP32 target layer capture into `[window, stride]` BF16 ring
// at column slice `[col_offset .. col_offset + hidden)` starting at `ring_base`.
kernel void dflash_capture_stage_bf16_ring(device const float* slot [[buffer(0)]],
                                           device ushort* ring_bf16 [[buffer(1)]],
                                           constant uint4& dims [[buffer(2)]],     // (rows, hidden, col_offset, stride)
                                           constant uint4& ring_cfg [[buffer(3)]], // (window, ring_lo, ring_hi, vec4_mode)
                                           uint2 gid [[thread_position_in_grid]]) {
    const uint rows = dims.x;
    const uint hidden = dims.y;
    const uint col_offset = dims.z;
    const uint stride = dims.w;
    const uint window = ring_cfg.x;
    const ulong ring_base = ulong(ring_cfg.y) | (ulong(ring_cfg.z) << 32u);
    if (ring_cfg.w != 0u) {
        const uint gx = gid.x;
        const uint r = gid.y;
        if (r >= rows || (gx * 4u) >= hidden) {
            return;
        }
        const ulong ring_row = (ring_base + ulong(r)) % ulong(window);
        const float4 v = reinterpret_cast<device const float4*>(slot + ulong(r) * ulong(hidden))[gx];
        const ushort4 b4 = ushort4(
            dflash_f32_to_bf16_rne(v.x),
            dflash_f32_to_bf16_rne(v.y),
            dflash_f32_to_bf16_rne(v.z),
            dflash_f32_to_bf16_rne(v.w));
        reinterpret_cast<device ushort4*>(ring_bf16 + ring_row * ulong(stride) + ulong(col_offset))[gx] = b4;
    } else {
        const uint r = gid.x;
        const uint c = gid.y;
        if (r >= rows || c >= hidden) {
            return;
        }
        const ulong ring_row = (ring_base + ulong(r)) % ulong(window);
        ring_bf16[ring_row * ulong(stride) + ulong(col_offset + c)] =
            dflash_f32_to_bf16_rne(slot[ulong(r) * ulong(hidden) + ulong(c)]);
    }
}

// Unstage `[rows, stride]` rows from `[window, stride]` BF16 ring starting at `ring_base` into FP32 `dst`.
kernel void dflash_capture_unstage_bf16_ring(device const ushort* ring_bf16 [[buffer(0)]],
                                             device float* dst [[buffer(1)]],
                                             constant uint4& dims [[buffer(2)]],    // (rows, stride, window, vec4_mode)
                                             constant uint2& ring_lh [[buffer(3)]], // (ring_lo, ring_hi)
                                             uint2 gid [[thread_position_in_grid]]) {
    const uint rows = dims.x;
    const uint stride = dims.y;
    const uint window = dims.z;
    const ulong ring_base = ulong(ring_lh.x) | (ulong(ring_lh.y) << 32u);
    if (dims.w != 0u) {
        const uint gx = gid.x;
        const uint r = gid.y;
        if (r >= rows || (gx * 4u) >= stride) {
            return;
        }
        const ulong ring_row = (ring_base + ulong(r)) % ulong(window);
        const ushort4 b4 = reinterpret_cast<device const ushort4*>(ring_bf16 + ring_row * ulong(stride))[gx];
        reinterpret_cast<device float4*>(dst + ulong(r) * ulong(stride))[gx] =
            as_type<float4>(uint4(b4) << 16u);
    } else {
        const uint r = gid.x;
        const uint c = gid.y;
        if (r >= rows || c >= stride) {
            return;
        }
        const ulong ring_row = (ring_base + ulong(r)) % ulong(window);
        dst[ulong(r) * ulong(stride) + ulong(c)] =
            dflash_bf16_to_f32(ring_bf16[ring_row * ulong(stride) + ulong(c)]);
    }
}

inline void dflash_quantize_lane_g32(float xv,
                                     uint row,
                                     uint cols,
                                     uint storage_rows,
                                     uint g32,
                                     uint sl,
                                     device char* codes,
                                     device float2* scales) {
#pragma clang fp reassociate(off)
    uint non_finite = ((as_type<uint>(xv) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    float m = simd_max(fabs(xv));
    float sum_x = simd_sum(xv);
    non_finite = simd_or(non_finite);

    const bool coded = (m > 0x1p-100f) && (non_finite == 0u);
    const float inv = coded ? (127.0f / m) : 0.0f;
    const int q = int(clamp(rint(xv * inv), -127.0f, 127.0f));
    codes[ulong(row) * ulong(cols) + ulong(g32 * 32u + sl)] = char(q);
    if (sl == 0u) {
        const float s_x = coded ? (m * (1.0f / 127.0f)) : 0.0f;
        device uint2* dst = reinterpret_cast<device uint2*>(scales);
        dst[ulong(g32) * ulong(storage_rows) + ulong(row)] =
            (non_finite == 0u)
                ? uint2(as_type<uint>(s_x), as_type<uint>(sum_x))
                : uint2(0x7fc00000u, 0x7fc00000u);
    }
}

// Fused Weaver ancestor attention (`head_dim == 128`) + optional `fwht32_in` -> per-32-group INT8
// `(codes, scales)`, eliminating `weaver_attn_out` DRAM round-trip and `fwht32_in_to_i8_g32` launch.
// Dispatched as `(num_heads, rows, 32)`.
kernel void dflash_weaver_ancestor_attn_to_i8_g32(device const float* qkv [[buffer(0)]],
                                                  device const ushort* prefix_k [[buffer(1)]],
                                                  device const ushort* prefix_v [[buffer(2)]],
                                                  device ushort* node_k [[buffer(3)]],
                                                  device ushort* node_v [[buffer(4)]],
                                                  device const float* inv_freq [[buffer(5)]],
                                                  device const uint* node_metadata [[buffer(6)]],
                                                  device const uint* ancestor_indices [[buffer(7)]],
                                                  device const uint* node_valid [[buffer(8)]],
                                                  device const uint* in_signs [[buffer(9)]],
                                                  device char* codes [[buffer(10)]],
                                                  device float2* scales [[buffer(11)]],
                                                  constant uint4& dims [[buffer(12)]], // (rows, prefix_len, ancestor_stride, node_capacity)
                                                  constant uint4& heads_cfg [[buffer(13)]], // (num_heads, head_dim, max_depth, storage_rows | has_signs_bit31)
                                                  constant float& scale [[buffer(14)]],
                                                  uint2 gid [[threadgroup_position_in_grid]],
                                                  uint sl [[thread_index_in_simdgroup]]) {
    uint rows = dims.x;
    uint prefix_len = dims.y;
    uint ancestor_stride = dims.z;
    uint node_capacity = dims.w;
    uint num_heads = heads_cfg.x;
    uint head_dim = heads_cfg.y;
    uint max_depth = heads_cfg.z;
    bool has_signs = (heads_cfg.w & 0x80000000u) != 0u;
    uint storage_rows = heads_cfg.w & 0x7fffffffu;

    uint head = gid.x;
    uint row = gid.y;
    if (row >= rows || head >= num_heads || head_dim != 128u) {
        return;
    }

    uint depth = min(node_metadata[0u * rows + row], max_depth > 0u ? (max_depth - 1u) : 0u);
    uint ancestors = min(node_metadata[1u * rows + row], ancestor_stride);
    uint tree_slot = node_metadata[2u * rows + row];
    bool valid = node_valid[row] != 0u;

    uint model_dim = num_heads * 128u;
    device const float* q_src = qkv + ulong(row) * (3ul * model_dim) + head * 128u;
    device const float* k_src = q_src + model_dim;
    device const float* v_src = q_src + 2ul * model_dim;

    float pos = float(depth + 1u);
    float a0 = pos * inv_freq[sl];
    float a1 = pos * inv_freq[sl + 32u];
    float c0 = cos(a0), s0 = sin(a0);
    float c1 = cos(a1), s1 = sin(a1);

    float q_raw0 = q_src[sl], q_raw2 = q_src[sl + 64u];
    float q_raw1 = q_src[sl + 32u], q_raw3 = q_src[sl + 96u];
    float4 q_reg = float4(
        q_raw0 * c0 - q_raw2 * s0,
        q_raw1 * c1 - q_raw3 * s1,
        q_raw2 * c0 + q_raw0 * s0,
        q_raw3 * c1 + q_raw1 * s1);

    float k_raw0 = k_src[sl], k_raw2 = k_src[sl + 64u];
    float k_raw1 = k_src[sl + 32u], k_raw3 = k_src[sl + 96u];
    float4 k_own = float4(
        k_raw0 * c0 - k_raw2 * s0,
        k_raw1 * c1 - k_raw3 * s1,
        k_raw2 * c0 + k_raw0 * s0,
        k_raw3 * c1 + k_raw1 * s1);
    float4 v_own = float4(v_src[sl], v_src[sl + 32u], v_src[sl + 64u], v_src[sl + 96u]);

    ushort4 k_own_bf16 = ushort4(
        dflash_f32_to_bf16_rne(k_own.x),
        dflash_f32_to_bf16_rne(k_own.y),
        dflash_f32_to_bf16_rne(k_own.z),
        dflash_f32_to_bf16_rne(k_own.w));
    ushort4 v_own_bf16 = ushort4(
        dflash_f32_to_bf16_rne(v_own.x),
        dflash_f32_to_bf16_rne(v_own.y),
        dflash_f32_to_bf16_rne(v_own.z),
        dflash_f32_to_bf16_rne(v_own.w));
    k_own = float4(
        dflash_bf16_to_f32(k_own_bf16.x),
        dflash_bf16_to_f32(k_own_bf16.y),
        dflash_bf16_to_f32(k_own_bf16.z),
        dflash_bf16_to_f32(k_own_bf16.w));
    v_own = float4(
        dflash_bf16_to_f32(v_own_bf16.x),
        dflash_bf16_to_f32(v_own_bf16.y),
        dflash_bf16_to_f32(v_own_bf16.z),
        dflash_bf16_to_f32(v_own_bf16.w));

    float4 acc = float4(0.0f);
    float rmax = -INFINITY;
    float denom = 0.0f;

    uint total_keys = prefix_len + ancestors + 1u;
    for (uint idx = 0u; idx < total_keys; ++idx) {
        float4 kv;
        float4 vv;
        if (idx < prefix_len) {
            ulong off = (ulong(idx) * num_heads + head) * 128ul;
            kv = float4(
                dflash_bf16_to_f32(prefix_k[off + sl]),
                dflash_bf16_to_f32(prefix_k[off + sl + 32u]),
                dflash_bf16_to_f32(prefix_k[off + sl + 64u]),
                dflash_bf16_to_f32(prefix_k[off + sl + 96u]));
            vv = float4(
                dflash_bf16_to_f32(prefix_v[off + sl]),
                dflash_bf16_to_f32(prefix_v[off + sl + 32u]),
                dflash_bf16_to_f32(prefix_v[off + sl + 64u]),
                dflash_bf16_to_f32(prefix_v[off + sl + 96u]));
        } else if (idx < prefix_len + ancestors) {
            uint anc_slot = ancestor_indices[ulong(row) * ancestor_stride + (idx - prefix_len)];
            anc_slot = node_capacity > 0u ? min(anc_slot, node_capacity - 1u) : 0u;
            ulong off = (ulong(anc_slot) * num_heads + head) * 128ul;
            kv = float4(
                dflash_bf16_to_f32(node_k[off + sl]),
                dflash_bf16_to_f32(node_k[off + sl + 32u]),
                dflash_bf16_to_f32(node_k[off + sl + 64u]),
                dflash_bf16_to_f32(node_k[off + sl + 96u]));
            vv = float4(
                dflash_bf16_to_f32(node_v[off + sl]),
                dflash_bf16_to_f32(node_v[off + sl + 32u]),
                dflash_bf16_to_f32(node_v[off + sl + 64u]),
                dflash_bf16_to_f32(node_v[off + sl + 96u]));
        } else {
            kv = k_own;
            vv = v_own;
        }

        float score = simd_sum(dot(q_reg, kv)) * scale;
        float new_max = max(rmax, score);
        float rescale = denom > 0.0f ? exp(rmax - new_max) : 0.0f;
        float weight = exp(score - new_max);
        denom = fma(denom, rescale, weight);
        acc = fma(float4(weight), vv, acc * rescale);
        rmax = new_max;
    }

    if (valid && tree_slot < node_capacity) {
        ulong store_off = (ulong(tree_slot) * num_heads + head) * 128ul;
        node_k[store_off + sl] = k_own_bf16.x;
        node_k[store_off + sl + 32u] = k_own_bf16.y;
        node_k[store_off + sl + 64u] = k_own_bf16.z;
        node_k[store_off + sl + 96u] = k_own_bf16.w;
        node_v[store_off + sl] = v_own_bf16.x;
        node_v[store_off + sl + 32u] = v_own_bf16.y;
        node_v[store_off + sl + 64u] = v_own_bf16.z;
        node_v[store_off + sl + 96u] = v_own_bf16.w;
    }

    float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
    float4 out4 = acc * inv_d;
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        uint g32 = head * 4u + sub;
        float v = out4[sub];
        if (has_signs) {
            if ((in_signs[g32] >> sl) & 1u) {
                v = -v;
            }
            v = dflash_fwht32_lane(v, sl);
        }
        dflash_quantize_lane_g32(v, row, model_dim, storage_rows, g32, sl, codes, scales);
    }
}

// Fused Q4G64 token embedding gather + optional `fwht32_out` (`embed_out_signs`) + affine RMSNorm +
// optional `fwht32_in` (`proj_in_signs`) -> per-32-group INT8 `(codes, scales)`.
// Collapses `3` dispatches (`embed_q4` + `fwht32_out_f32` + `rmsnorm_affine_to_i8_g32`) into `1` launch!
// Dispatched as `(1, rows, 256)`.
kernel void dflash_embed_q4_fwht32_rmsnorm_to_i8_g32(device const uint* packed [[buffer(0)]],
                                                     device const ushort* emb_scales [[buffer(1)]],
                                                     device const ushort* emb_biases [[buffer(2)]],
                                                     device const uint* tokens [[buffer(3)]],
                                                     device const uint* embed_out_signs [[buffer(4)]],
                                                     device const float* norm_scales [[buffer(5)]],
                                                     device const float* norm_biases [[buffer(6)]],
                                                     device const uint* proj_in_signs [[buffer(7)]],
                                                     device float* tmp_row [[buffer(8)]],
                                                     device char* codes [[buffer(9)]],
                                                     device float2* out_scales [[buffer(10)]],
                                                     constant uint4& dims [[buffer(11)]], // (rows, hidden, storage_rows, flags)
                                                     constant float& eps [[buffer(12)]],
                                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                                     uint sg [[simdgroup_index_in_threadgroup]],
                                                     uint sl [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint hidden = dims.y;
    const uint storage_rows = dims.z;
    const uint flags = dims.w;
    const bool has_emb_out_signs = (flags & 1u) != 0u;
    const bool has_norm_bias = (flags & 2u) != 0u;
    const bool has_proj_in_signs = (flags & 4u) != 0u;
    const uint row = tgpig.y;
    if (row >= rows || hidden == 0u || (hidden & 63u) != 0u) {
        return;
    }

    const uint tok = tokens[row];
    const uint words_per_row = hidden >> 3u;
    const uint groups64_per_row = hidden >> 6u;
    const uint groups32 = hidden >> 5u;
    device const uint* p_row = packed + ulong(tok) * ulong(words_per_row);
    device const ushort* s_row = emb_scales + ulong(tok) * ulong(groups64_per_row);
    device const ushort* b_row = emb_biases + ulong(tok) * ulong(groups64_per_row);
    device float* x_row = tmp_row + ulong(row) * ulong(hidden);

    float sq_acc = 0.0f;
    for (uint g32 = sg; g32 < groups32; g32 += 8u) {
        const uint col = g32 * 32u + sl;
        const uint word = p_row[col >> 3u];
        const uint nibble = (word >> ((col & 7u) * 4u)) & 0xfu;
        const uint g64 = col >> 6u;
        float val = float(nibble) * dflash_bf16_to_f32(s_row[g64]) + dflash_bf16_to_f32(b_row[g64]);
        if (has_emb_out_signs) {
            val = dflash_fwht32_lane(val, sl);
            if ((embed_out_signs[g32] >> sl) & 1u) {
                val = -val;
            }
        }
        x_row[col] = val;
        sq_acc = fma(val, val, sq_acc);
    }

    threadgroup float sq_sh[8];
    sq_acc = simd_sum(sq_acc);
    if (sl == 0u) {
        sq_sh[sg] = sq_acc;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (sl < 8u) ? sq_sh[sl] : 0.0f;
        float tot = simd_sum(v);
        if (sl == 0u) {
            sq_sh[0] = rsqrt(tot / float(hidden) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_sh[0];

    for (uint g32 = sg; g32 < groups32; g32 += 8u) {
        const uint col = g32 * 32u + sl;
        float nv = (x_row[col] * inv_rms) * norm_scales[col];
        if (has_norm_bias) {
            nv += norm_biases[col];
        }
        if (has_proj_in_signs) {
            if ((proj_in_signs[g32] >> sl) & 1u) {
                nv = -nv;
            }
            nv = dflash_fwht32_lane(nv, sl);
        }
        dflash_quantize_lane_g32(nv, row, hidden, storage_rows, g32, sl, codes, out_scales);
    }
}

// =============================================================================
// Speculative `draft_ahead` command-buffer tail continuation (`S6`)
// =============================================================================

constant uint DFLASH_DRAFT_AHEAD_MAX_LANES = 8u;
constant uint DFLASH_DRAFT_AHEAD_MAX_WIDTH = 16u;
constant uint DFLASH_DRAFT_AHEAD_MAX_EOS = 8u;
constant uint DFLASH_SPEC_TREE_ALL_REJECTED = 0xFFFFFFFFu;
constant uint DFLASH_SPEC_TREE_NO_CANDIDATES = 0xFFFFFFFEu;
// `Sampler::batch_draw_output_buffer` uses a 256-byte (`64` uint) stride per row.
constant uint DFLASH_SAMPLER_ROW_STRIDE_U32 = 64u;

// Per-lane GPU-populated metadata written by `dflash_draft_ahead_prepare`.
// Bytes `[16..24]` (`attn_shape_kheads, attn_shape_context_rows`) sit at a
// 16-byte-aligned offset so `dflash_draft_attention` can bind them directly at
// `[[buffer(7)]]` (`uint2(kheads, context_rows)`).
struct DraftAheadLaneMeta {
    uint kept_count;
    uint next_anchor_token;
    uint aborted_or_eos;
    uint draft_cache_length;
    uint attn_shape_kheads;
    uint attn_shape_context_rows;
    uint snap_pos;
    uint ring_window;
    uint accepted_capture_rows[DFLASH_DRAFT_AHEAD_MAX_WIDTH];
    uint _reserved[8];
};

struct DflashDraftAheadPrepareParams {
    uint num_lanes;
    uint block_size;
    uint max_commit_rows;
    uint sliding_window;
    uint kv_heads;
    uint rope_pairs;
    uint mask_token_id;
    uint vocab_size;
    uint eos_count;
    uint is_stochastic_mask;
    uint is_tree_mask;
    uint ignore_eos_mask;
    uint eos_ids[DFLASH_DRAFT_AHEAD_MAX_EOS];
    uint fixed_width[DFLASH_DRAFT_AHEAD_MAX_LANES];
    uint max_retained[DFLASH_DRAFT_AHEAD_MAX_LANES];
    uint snap_pos[DFLASH_DRAFT_AHEAD_MAX_LANES];
    uint verify_row_offset[DFLASH_DRAFT_AHEAD_MAX_LANES];
    uint verify_token_offset[DFLASH_DRAFT_AHEAD_MAX_LANES];
    uint _pad[4];
    device const uint* sampler_chosen[DFLASH_DRAFT_AHEAD_MAX_LANES];
    device const uint* sampler_valid[DFLASH_DRAFT_AHEAD_MAX_LANES];
    device const uint* sampler_accepted[DFLASH_DRAFT_AHEAD_MAX_LANES];
};

inline bool dflash_ahead_is_eos(
    uint token,
    bool ignore_eos,
    uint eos_count,
    constant uint* eos_ids) {
    if (ignore_eos) {
        return false;
    }
    const uint n = min(eos_count, DFLASH_DRAFT_AHEAD_MAX_EOS);
    for (uint i = 0u; i < n; ++i) {
        if (eos_ids[i] == token) {
            return true;
        }
    }
    return false;
}

inline uint dflash_ahead_find_child(
    uint cur,
    uint want,
    uint width,
    bool is_tree,
    device const uint* lane_tokens,
    device const int* lane_parents) {
    for (uint c = cur + 1u; c < width; ++c) {
        const int par = is_tree ? lane_parents[c] : (int(c) - 1);
        if (par == int(cur) && lane_tokens[c] == want) {
            return c;
        }
    }
    return 0xFFFFFFFFu;
}

// One warp (`32` threads) per lane (`grid = (num_lanes, 1, 1)`).
// Walks `verify_tokens`, `verify_parent`, `verify_width`, and the sampler's GPU
// output buffers from root `0` to populate `DraftAheadLaneMeta`, next-cycle
// `draft_tokens`, commit RoPE `(cos, sin)`, and next-cycle draft RoPE `(cos, sin)`.
kernel void dflash_draft_ahead_prepare(
    device const uint* verify_tokens [[buffer(0)]],
    device const int* verify_parent [[buffer(1)]],
    device const uint* verify_width [[buffer(2)]],
    device const float* rope_inv_freq [[buffer(3)]],
    device DraftAheadLaneMeta* meta_out [[buffer(4)]],
    device uint* draft_tokens_out [[buffer(5)]],
    device float* commit_rope_cos_out [[buffer(6)]],
    device float* commit_rope_sin_out [[buffer(7)]],
    device float* draft_rope_cos_out [[buffer(8)]],
    device float* draft_rope_sin_out [[buffer(9)]],
    constant DflashDraftAheadPrepareParams& p [[buffer(10)]],
    uint lane [[threadgroup_position_in_grid]],
    uint sl [[thread_index_in_threadgroup]]) {
    if (lane >= p.num_lanes || lane >= DFLASH_DRAFT_AHEAD_MAX_LANES || sl >= 32u) {
        return;
    }

    uint kept = 1u;
    uint next_anchor = p.mask_token_id;
    uint aborted = 0u;
    const uint snap_pos = p.snap_pos[lane];
    const uint verify_row_off = p.verify_row_offset[lane];

    if (sl == 0u) {
        const uint tok_off = p.verify_token_offset[lane];
        device const uint* lane_tokens = verify_tokens + ulong(tok_off);
        device const int* lane_parents = verify_parent + ulong(tok_off);
        const uint fixed_w = clamp(p.fixed_width[lane], 1u, DFLASH_DRAFT_AHEAD_MAX_WIDTH);
        const uint actual_w = clamp(verify_width[lane], 1u, fixed_w);
        const uint max_ret = p.max_retained[lane];
        const bool is_stoch = ((p.is_stochastic_mask >> lane) & 1u) != 0u;
        const bool is_tree = ((p.is_tree_mask >> lane) & 1u) != 0u;
        const bool ignore_eos = ((p.ignore_eos_mask >> lane) & 1u) != 0u;
        device const uint* chosen_buf = p.sampler_chosen[lane];
        device const uint* valid_buf = p.sampler_valid[lane];
        device const uint* acc_buf = p.sampler_accepted[lane];

        uint accepted_rows[DFLASH_DRAFT_AHEAD_MAX_WIDTH];
        for (uint i = 0u; i < DFLASH_DRAFT_AHEAD_MAX_WIDTH; ++i) {
            accepted_rows[i] = verify_row_off;
        }
        accepted_rows[0] = verify_row_off;
        kept = 1u;
        uint cur = 0u;

        if (max_ret == 0u) {
            aborted |= 4u;
        } else {
            for (uint step = 0u; step < actual_w; ++step) {
                const ulong slot_off = ulong(cur) * ulong(DFLASH_SAMPLER_ROW_STRIDE_U32);
                if (!is_stoch) {
                    if (valid_buf[slot_off] == 0u) {
                        aborted |= 2u;
                        break;
                    }
                    const uint want = chosen_buf[slot_off];
                    next_anchor = want;
                    if (dflash_ahead_is_eos(want, ignore_eos, p.eos_count, p.eos_ids)) {
                        aborted |= 1u;
                        break;
                    }
                    if (kept >= max_ret) {
                        aborted |= 4u;
                        break;
                    }
                    const uint child =
                        dflash_ahead_find_child(cur, want, actual_w, is_tree, lane_tokens, lane_parents);
                    if (child != 0xFFFFFFFFu && kept < DFLASH_DRAFT_AHEAD_MAX_WIDTH) {
                        accepted_rows[kept] = verify_row_off + child;
                        kept += 1u;
                        cur = child;
                    } else {
                        break;
                    }
                } else {
                    const uint acc = acc_buf[slot_off];
                    if (acc == DFLASH_SPEC_TREE_NO_CANDIDATES) {
                        aborted |= 2u;
                        break;
                    } else if (acc == DFLASH_SPEC_TREE_ALL_REJECTED) {
                        if (valid_buf[slot_off] == 0u) {
                            aborted |= 2u;
                            break;
                        }
                        const uint bonus = chosen_buf[slot_off];
                        next_anchor = bonus;
                        if (dflash_ahead_is_eos(bonus, ignore_eos, p.eos_count, p.eos_ids)) {
                            aborted |= 1u;
                            break;
                        }
                        if (kept >= max_ret) {
                            aborted |= 4u;
                            break;
                        }
                        const uint child =
                            dflash_ahead_find_child(cur, bonus, actual_w, is_tree, lane_tokens, lane_parents);
                        if (child != 0xFFFFFFFFu && kept < DFLASH_DRAFT_AHEAD_MAX_WIDTH) {
                            accepted_rows[kept] = verify_row_off + child;
                            kept += 1u;
                            cur = child;
                        } else {
                            break;
                        }
                    } else {
                        const int par = is_tree ? lane_parents[acc] : (int(acc) - 1);
                        if (acc <= cur || acc >= actual_w || par != int(cur)) {
                            aborted |= 2u;
                            break;
                        }
                        const uint tok = lane_tokens[acc];
                        next_anchor = tok;
                        if (dflash_ahead_is_eos(tok, ignore_eos, p.eos_count, p.eos_ids)) {
                            aborted |= 1u;
                            break;
                        }
                        if (kept >= max_ret) {
                            aborted |= 4u;
                            break;
                        }
                        if (kept < DFLASH_DRAFT_AHEAD_MAX_WIDTH) {
                            accepted_rows[kept] = verify_row_off + acc;
                            kept += 1u;
                            cur = acc;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        const uint cache_len = snap_pos + kept;
        const uint ctx_rows = min(cache_len, p.sliding_window);
        device DraftAheadLaneMeta& dst = meta_out[lane];
        dst.kept_count = kept;
        dst.next_anchor_token = next_anchor;
        dst.aborted_or_eos = aborted;
        dst.draft_cache_length = cache_len;
        dst.attn_shape_kheads = p.kv_heads;
        dst.attn_shape_context_rows = ctx_rows;
        dst.snap_pos = snap_pos;
        dst.ring_window = p.sliding_window;
        for (uint i = 0u; i < DFLASH_DRAFT_AHEAD_MAX_WIDTH; ++i) {
            dst.accepted_capture_rows[i] = accepted_rows[i];
        }
        for (uint i = 0u; i < 8u; ++i) {
            dst._reserved[i] = 0u;
        }
    }

    kept = simd_broadcast_first(kept);
    next_anchor = simd_broadcast_first(next_anchor);
    aborted = simd_broadcast_first(aborted);

    const uint safe_anchor =
        ((aborted & 2u) == 0u && next_anchor < p.vocab_size) ? next_anchor : p.mask_token_id;
    const uint block_size = p.block_size;
    for (uint b = sl; b < block_size; b += 32u) {
        draft_tokens_out[ulong(lane) * ulong(block_size) + ulong(b)] =
            (b == 0u) ? safe_anchor : p.mask_token_id;
    }

    const uint pairs = p.rope_pairs;
    const uint max_commit = p.max_commit_rows;
    const ulong commit_base = ulong(lane) * ulong(max_commit) * ulong(pairs);
    for (uint d = 0u; d < max_commit; ++d) {
        const float pos = float(snap_pos + d);
        const ulong row_base = commit_base + ulong(d) * ulong(pairs);
        for (uint pair = sl; pair < pairs; pair += 32u) {
            const float angle = pos * rope_inv_freq[pair];
            commit_rope_cos_out[row_base + pair] = precise::cos(angle);
            commit_rope_sin_out[row_base + pair] = precise::sin(angle);
        }
    }

    const uint draft_pos_base = snap_pos + kept;
    const ulong draft_base = ulong(lane) * ulong(block_size) * ulong(pairs);
    for (uint b = 0u; b < block_size; ++b) {
        const float pos = float(draft_pos_base + b);
        const ulong row_base = draft_base + ulong(b) * ulong(pairs);
        for (uint pair = sl; pair < pairs; pair += 32u) {
            const float angle = pos * rope_inv_freq[pair];
            draft_rope_cos_out[row_base + pair] = precise::cos(angle);
            draft_rope_sin_out[row_base + pair] = precise::sin(angle);
        }
    }
}

// Indirectly gather accepted target hidden states for one captured layer using
// `meta[lane].kept_count` and `meta[lane].accepted_capture_rows[0..kept_count]`.
// Zero-fills unused tail rows `d >= kept_count` so downstream projections see clean
// finite inputs.
// Grid: `dispatch_threads(hidden / 4, num_lanes * max_commit_rows, 1)` (vec4).
kernel void dflash_capture_gather_indirect(
    device const float* slot [[buffer(0)]],
    device float* capture [[buffer(1)]],
    device const DraftAheadLaneMeta* meta [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],       // (num_lanes, max_commit_rows, hidden, column_offset)
    constant uint2& stride_cfg [[buffer(4)]], // (dst_stride, target_max_rows)
    uint2 pos [[thread_position_in_grid]]) {
    const uint num_lanes = dims.x;
    const uint max_commit = dims.y;
    const uint hidden = dims.z;
    const uint col_off = dims.w;
    const uint dst_stride = stride_cfg.x;
    const uint target_max_rows = stride_cfg.y;

    const uint vec_cols = hidden >> 2u;
    const uint vec_col = pos.x;
    const uint dst_row = pos.y;
    if (vec_col >= vec_cols || dst_row >= num_lanes * max_commit || max_commit == 0u) {
        return;
    }

    const uint lane = dst_row / max_commit;
    const uint d = dst_row % max_commit;
    const uint kept = meta[lane].kept_count;
    const uint col = vec_col * 4u;
    device float4* dst_ptr =
        reinterpret_cast<device float4*>(capture + ulong(dst_row) * ulong(dst_stride) + ulong(col_off + col));
    if (d < kept && d < DFLASH_DRAFT_AHEAD_MAX_WIDTH) {
        const uint src_row = meta[lane].accepted_capture_rows[d];
        if (src_row < target_max_rows) {
            *dst_ptr = *reinterpret_cast<device const float4*>(slot + ulong(src_row) * ulong(hidden) + ulong(col));
            return;
        }
    }
    *dst_ptr = float4(0.0f);
}

struct DflashContextKvRingAheadParams {
    uint num_lanes;
    uint max_commit_rows;
    uint kheads;
    uint head_dim;
    uint pairs;
    uint key_offset;
    uint value_offset;
    uint qkv_width;
    device ushort* ring_keys[DFLASH_DRAFT_AHEAD_MAX_LANES];
    device ushort* ring_values[DFLASH_DRAFT_AHEAD_MAX_LANES];
};

// Indirect multi-lane (`1..=8` lanes) context-commit key RMSNorm + `rotate_half`
// RoPE + value copy directly into each lane's BF16 KV ring at `(snap_pos + d) % window`.
// Rows with `d >= meta[lane].kept_count` are exact no-ops so unaccepted ring slots
// are never touched.
// Grid: `(num_lanes * max_commit_rows, kheads, 1)`, TG: `32` (`head_dim==128 && pairs==64`) or `128`.
kernel void dflash_draft_context_kv_ring_ahead(
    device const float* qkv [[buffer(0)]],
    device const ushort* key_norm [[buffer(1)]],
    device const float* rope_cosine [[buffer(2)]],
    device const float* rope_sine [[buffer(3)]],
    device const DraftAheadLaneMeta* meta [[buffer(4)]],
    constant DflashContextKvRingAheadParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane_tid [[thread_index_in_threadgroup]]) {
    const uint row = group.x;
    const uint head = group.y;
    const uint total_rows = p.num_lanes * p.max_commit_rows;
    if (row >= total_rows || head >= p.kheads || p.max_commit_rows == 0u) {
        return;
    }

    const uint lane = row / p.max_commit_rows;
    const uint d = row % p.max_commit_rows;
    if (lane >= DFLASH_DRAFT_AHEAD_MAX_LANES) {
        return;
    }
    const uint kept = meta[lane].kept_count;
    if (d >= kept) {
        return;
    }
    const uint window = meta[lane].ring_window;
    if (window == 0u) {
        return;
    }
    const uint slot = (meta[lane].snap_pos + d) % window;
    device ushort* rk = p.ring_keys[lane];
    device ushort* rv = p.ring_values[lane];

    device const float* source =
        qkv + ulong(row) * ulong(p.qkv_width) + ulong(p.key_offset) + ulong(head) * ulong(p.head_dim);
    device const float* value_source =
        qkv + ulong(row) * ulong(p.qkv_width) + ulong(p.value_offset) + ulong(head) * ulong(p.head_dim);

    // Zero-barrier 32-lane simdgroup fast path for `head_dim == 128, pairs in {64, 0}`.
    if (p.head_dim == 128u && (p.pairs == 64u || p.pairs == 0u)
        && ((p.key_offset & 3u) == 0u) && ((p.value_offset & 3u) == 0u) && ((p.qkv_width & 3u) == 0u)) {
        if (lane_tid >= 32u) {
            return;
        }
        const float4 v = reinterpret_cast<device const float4*>(source)[lane_tid];
        const float partial = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
        const float inv = rsqrt(simd_sum(partial) * (1.0f / 128.0f) + DRAFT_NORM_EPSILON);
        const ushort4 nw = reinterpret_cast<device const ushort4*>(key_norm)[lane_tid];
        const float4 w = float4(
            dflash_bf16_to_f32(nw.x),
            dflash_bf16_to_f32(nw.y),
            dflash_bf16_to_f32(nw.z),
            dflash_bf16_to_f32(nw.w));
        const float4 normed = (v * inv) * w;
        float4 rotated;
        if (p.pairs == 64u) {
            const float4 partner = simd_shuffle_xor(normed, 16u);
            const uint pair_vec = lane_tid & 15u;
            const float4 c = reinterpret_cast<device const float4*>(rope_cosine + ulong(row) * 64ul)[pair_vec];
            const float4 s = reinterpret_cast<device const float4*>(rope_sine + ulong(row) * 64ul)[pair_vec];
            rotated = (lane_tid < 16u) ? (normed * c - partner * s) : (normed * c + partner * s);
        } else {
            rotated = normed;
        }
        const float4 val4 = reinterpret_cast<device const float4*>(value_source)[lane_tid];

        const ulong dst_off = (ulong(slot) * ulong(p.kheads) + ulong(head)) * 128ul + ulong(lane_tid) * 4ul;
        *reinterpret_cast<device ushort4*>(rk + dst_off) = ushort4(
            dflash_f32_to_bf16_rne(rotated.x),
            dflash_f32_to_bf16_rne(rotated.y),
            dflash_f32_to_bf16_rne(rotated.z),
            dflash_f32_to_bf16_rne(rotated.w));
        *reinterpret_cast<device ushort4*>(rv + dst_off) = ushort4(
            dflash_f32_to_bf16_rne(val4.x),
            dflash_f32_to_bf16_rne(val4.y),
            dflash_f32_to_bf16_rne(val4.z),
            dflash_f32_to_bf16_rne(val4.w));
        return;
    }

    // General `head_dim` fallback (`128` threads/TG).
    float total = 0.0f;
    for (uint i = lane_tid; i < p.head_dim; i += DRAFT_CONTEXT_THREADS) {
        const float raw = source[i];
        total = fma(raw, raw, total);
    }
    total = simd_sum(total);
    threadgroup float totals[DRAFT_CONTEXT_THREADS / 32u];
    if ((lane_tid & 31u) == 0u) {
        totals[lane_tid >> 5u] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane_tid == 0u) {
        float summed = 0.0f;
        for (uint i = 0u; i < DRAFT_CONTEXT_THREADS / 32u; ++i) {
            summed += totals[i];
        }
        totals[0] = summed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = rsqrt(totals[0] / float(p.head_dim) + DRAFT_NORM_EPSILON);
    const ulong dst_base = (ulong(slot) * ulong(p.kheads) + ulong(head)) * ulong(p.head_dim);
    for (uint i = lane_tid; i < p.head_dim; i += DRAFT_CONTEXT_THREADS) {
        const float scale = dflash_bf16_to_f32(key_norm[i]);
        const float raw = source[i];
        float rotated;
        if (i < p.pairs && (i + p.pairs) < p.head_dim) {
            const float x0 = raw * inverse * scale;
            const float x1 = source[i + p.pairs] * inverse * dflash_bf16_to_f32(key_norm[i + p.pairs]);
            const float c = rope_cosine[ulong(row) * ulong(p.pairs) + i];
            const float s = rope_sine[ulong(row) * ulong(p.pairs) + i];
            rotated = x0 * c - x1 * s;
        } else if (i >= p.pairs && (i - p.pairs) < p.pairs) {
            const uint dp = i - p.pairs;
            const float x0 = source[dp] * inverse * dflash_bf16_to_f32(key_norm[dp]);
            const float x1 = raw * inverse * scale;
            const float c = rope_cosine[ulong(row) * ulong(p.pairs) + dp];
            const float s = rope_sine[ulong(row) * ulong(p.pairs) + dp];
            rotated = x1 * c + x0 * s;
        } else {
            rotated = raw * inverse * scale;
        }
        rk[dst_base + i] = dflash_f32_to_bf16_rne(rotated);
        rv[dst_base + i] = dflash_f32_to_bf16_rne(value_source[i]);
    }
}



