// Affine 5-bit group-64 (Q5G64) linear projection kernels matching
// `mlx.core.quantize(..., group_size=64, bits=5, mode="affine")` bit-for-bit.
//
// Wire layout (`in_features % 64 == 0`):
// - `scales` & `biases`: BF16 (`ushort`), shape `[out_features, in_features / 64]`.
// - `packed`: U32, shape `[out_features, (in_features / 64) * 10]` (10 `uint`
//   words = 40 bytes per 64-weight group).
// - Contiguous little-endian 5-bit bitstream:
//   - Every 8 weights `q[0..8]` (0..31) occupy 5 bytes (40 bits):
//       b0 = q0 | ((q1 & 0x07) << 5)
//       b1 = (q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7)
//       b2 = (q3 >> 1) | ((q4 & 0x0F) << 4)
//       b3 = (q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6)
//       b4 = (q6 >> 2) | (q7 << 3)
//   - Every 32-weight half-group occupies exactly 5 `uint` words (160 bits),
//     and every 64-weight group occupies 10 `uint` words (320 bits) with zero
//     cross-group bit splits when `BK = 64`.
// - Dequantization: `w = float(q) * float(scale) + float(bias)`.

#include <metal_stdlib>

using namespace metal;

#define Q5_INLINE inline __attribute__((always_inline))

Q5_INLINE float q5_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

Q5_INLINE ushort q5_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

// Unpack 8 contiguous 5-bit unsigned codes (0..31) from 40 bits split into:
// - `a`: low 32 bits (`q0..q5` at bit offsets 0, 5, 10, 15, 20, 25)
// - `b`: high 10 bits (`q6, q7` at bit offsets 0, 5)
// Uses exact IEEE-754 binary32 mantissa injection (`2^23 = 8388608.0f`).
Q5_INLINE void q5_unpack8_raw(uint a, uint b, thread float4& lo, thread float4& hi) {
    const uint4 mask = uint4(0x1Fu);
    const uint4 magic = uint4(0x4B000000u);
    const float4 bias = float4(8388608.0f);
    lo = as_type<float4>(((uint4(a) >> uint4(0u, 5u, 10u, 15u)) & mask) | magic) - bias;
    uint4 hi_u = uint4(a >> 20u, a >> 25u, b, b >> 5u) & mask;
    hi = as_type<float4>(hi_u | magic) - bias;
}

// ---------------------------------------------------------------------------
// Embedding Gather Kernel: Q5G64 (`10 uint` = 40 bytes per 64-weight group)
// ---------------------------------------------------------------------------

kernel void embed_gather_q5(device const uint* packed [[buffer(0)]],    // [vocab, (hidden / 64) * 10]
                            device const ushort* scales [[buffer(1)]],  // [vocab, hidden / 64]
                            device const ushort* biases [[buffer(2)]],  // [vocab, hidden / 64]
                            device const uint* tokens [[buffer(3)]],    // [count]
                            device float* out [[buffer(4)]],            // [count, hidden]
                            constant uint3& cfg [[buffer(5)]],          // (count, hidden, groups)
                            uint index [[thread_position_in_grid]]) {
    uint hidden = cfg.y;
    uint groups_per_row = cfg.z;
    if (index >= cfg.x * hidden) {
        return;
    }
    uint t = index / hidden;
    uint h = index % hidden;
    uint row = tokens[t];

    ulong row_bytes = ulong(groups_per_row) * 40ul;
    device const uchar* rbytes =
        reinterpret_cast<device const uchar*>(packed) + ulong(row) * row_bytes;
    ulong blk = ulong(h >> 3u) * 5ul;
    uint b0 = uint(rbytes[blk + 0ul]);
    uint b1 = uint(rbytes[blk + 1ul]);
    uint b2 = uint(rbytes[blk + 2ul]);
    uint b3 = uint(rbytes[blk + 3ul]);
    uint b4 = uint(rbytes[blk + 4ul]);

    uint sel = h & 7u;
    uint q = 0u;
    if (sel == 0u) {
        q = b0 & 0x1Fu;
    } else if (sel == 1u) {
        q = ((b0 >> 5u) & 0x07u) | ((b1 & 0x03u) << 3u);
    } else if (sel == 2u) {
        q = (b1 >> 2u) & 0x1Fu;
    } else if (sel == 3u) {
        q = ((b1 >> 7u) & 0x01u) | ((b2 & 0x0Fu) << 1u);
    } else if (sel == 4u) {
        q = ((b2 >> 4u) & 0x0Fu) | ((b3 & 0x01u) << 4u);
    } else if (sel == 5u) {
        q = (b3 >> 1u) & 0x1Fu;
    } else if (sel == 6u) {
        q = ((b3 >> 6u) & 0x03u) | ((b4 & 0x07u) << 2u);
    } else {
        q = (b4 >> 3u) & 0x1Fu;
    }

    ulong slot = ulong(row) * ulong(groups_per_row) + ulong(h / 64u);
    float scale = q5_bf16_to_f32(scales[slot]);
    float bias = q5_bf16_to_f32(biases[slot]);
    out[index] = float(q) * scale + bias;
}

// Fold one 32-weight half-group (5 `uint` words = 160 bits) against 32 FP32
// activations using the factored affine identity:
//   acc += scale * dot(q, x) + bias * sum(x)
Q5_INLINE float q5_fold_32_factored(device const float* x_base,
                                    uint u0,
                                    uint u1,
                                    uint u2,
                                    uint u3,
                                    uint u4,
                                    float scale,
                                    float bias,
                                    float acc) {
    device const float4* xv = reinterpret_cast<device const float4*>(x_base);
    float4 dq = float4(0.0f);
    float4 sx = float4(0.0f);
    float4 qlo;
    float4 qhi;

    // Chunk 0: weights 0..7 (bits 0..39)
    q5_unpack8_raw(u0, (u0 >> 30u) | (u1 << 2u), qlo, qhi);
    {
        float4 x0 = xv[0];
        float4 x1 = xv[1];
        dq = fma(qlo, x0, dq);
        dq = fma(qhi, x1, dq);
        sx += x0 + x1;
    }

    // Chunk 1: weights 8..15 (bits 40..79)
    q5_unpack8_raw((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qlo, qhi);
    {
        float4 x0 = xv[2];
        float4 x1 = xv[3];
        dq = fma(qlo, x0, dq);
        dq = fma(qhi, x1, dq);
        sx += x0 + x1;
    }

    // Chunk 2: weights 16..23 (bits 80..119)
    q5_unpack8_raw((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qlo, qhi);
    {
        float4 x0 = xv[4];
        float4 x1 = xv[5];
        dq = fma(qlo, x0, dq);
        dq = fma(qhi, x1, dq);
        sx += x0 + x1;
    }

    // Chunk 3: weights 24..31 (bits 120..159)
    q5_unpack8_raw((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qlo, qhi);
    {
        float4 x0 = xv[6];
        float4 x1 = xv[7];
        dq = fma(qlo, x0, dq);
        dq = fma(qhi, x1, dq);
        sx += x0 + x1;
    }

    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

// ---------------------------------------------------------------------------
// Decode (`M = 1`) & Skinny (`M = 2..=8`) Kernels:
// - `q5_matmul_row` (FP32 output) and `q5_matmul_row_bf16` (BF16 output)
// - `q5_matmul_skinny` (`simdgroup_half8x8` HMMA, `S = 8`, `256` threads)
// ---------------------------------------------------------------------------
//
// `q5_matmul_row{,_bf16}` uses an 8-weights-per-lane (`256` weights = `4`
// groups per 32-lane warp step) coalesced schedule so every `K` divisible by
// 256 (including `K = 2048, 2304, 5120, 6144, 17408`) keeps all 32 lanes 100%
// active on every step, loads a single `packed_uint2` per lane per row, and
// reuses `x` + `sum_x` across 1, 2, or 4 output rows with scalar registers.
//
// `q5_matmul_skinny` (`M = 2..=8`) reads each quantized weight group ONCE per
// threadgroup (`S = 8` simdgroups = 256 threads, `NT = 1` for `N < 1024` and
// `NT = 2` = 16 output cols/TG for `N >= 1024`), unpacking 5-bit codes via
// IEEE-754 binary16 exponent injection (`(q | 0x6400) - 1040.0h == q - 16`)
// directly into `simdgroup_half8x8` HMMA with FP32 accumulation.

constant uint Q5_ROW_SIMDGROUPS = 4u;
constant uint Q5_ROW_LEGACY_TILE = 8u;

Q5_INLINE float q5_dot8_stream(uint a, uint b, float4 x0, float4 x1, float dot) {
    float4 q0;
    float4 q1;
    q5_unpack8_raw(a, b, q0, q1);
    dot = fma(q0.x, x0.x, dot);
    dot = fma(q0.y, x0.y, dot);
    dot = fma(q0.z, x0.z, dot);
    dot = fma(q0.w, x0.w, dot);
    dot = fma(q1.x, x1.x, dot);
    dot = fma(q1.y, x1.y, dot);
    dot = fma(q1.z, x1.z, dot);
    dot = fma(q1.w, x1.w, dot);
    return dot;
}

Q5_INLINE uint3 q5_load_raw16(device const uint* wrow, uint c16) {
    uint wb = (c16 >> 1u) * 5u + (c16 & 1u) * 2u;
    return uint3(wrow[wb + 0u], wrow[wb + 1u], wrow[wb + 2u]);
}

Q5_INLINE float q5_fold16_stream(device const float* xb,
                                 uint k_base,
                                 uint3 u,
                                 bool odd,
                                 float scale,
                                 float bias,
                                 float acc) {
    device const float4* xv = reinterpret_cast<device const float4*>(xb + ulong(k_base));
    float4 x0 = xv[0];
    float4 x1 = xv[1];
    float4 x2 = xv[2];
    float4 x3 = xv[3];
    float4 sx = (x0 + x1) + (x2 + x3);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    float dot = 0.0f;
    if (!odd) {
        dot = q5_dot8_stream(u.x, (u.x >> 30u) | (u.y << 2u), x0, x1, dot);
        dot = q5_dot8_stream((u.y >> 8u) | (u.z << 24u), u.z >> 6u, x2, x3, dot);
    } else {
        dot = q5_dot8_stream((u.x >> 16u) | (u.y << 16u), u.y >> 14u, x0, x1, dot);
        dot = q5_dot8_stream((u.y >> 24u) | (u.z << 8u), u.z >> 22u, x2, x3, dot);
    }
    return fma(scale, dot, fma(bias, sum_x, acc));
}

template <bool OUT_BF16, typename OutT>
Q5_INLINE void q5_store_scalar(device OutT* out, ulong idx, float val) {
    if constexpr (OUT_BF16) {
        out[idx] = q5_f32_to_bf16(val);
    } else {
        out[idx] = val;
    }
}

template <bool OUT_BF16, typename OutT>
Q5_INLINE void q5_matmul_row_impl(device const float* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device OutT* out,
                                  uint3 dims,
                                  uint2 group,
                                  uint2 grid_groups,
                                  uint2 tg_threads,
                                  uint lane,
                                  threadgroup float* shared_part) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (rows == 0u || out_features == 0u || in_features == 0u) {
        return;
    }

    uint r_begin = (grid_groups.y >= rows) ? group.y : (group.y * Q5_ROW_LEGACY_TILE);
    if (r_begin >= rows) {
        return;
    }
    uint r_end = (grid_groups.y >= rows) ? (r_begin + 1u) : min(rows, r_begin + Q5_ROW_LEGACY_TILE);

    uint sg = lane >> 5u;
    uint l = lane & 31u;
    uint n_sgs = max(tg_threads.x >> 5u, 1u);
    uint groups_per_row = in_features / 64u;
    ulong words_per_row = ulong(groups_per_row) * 10ul;
    uint num_chunks = in_features / 16u;
    bool odd_lane = (l & 1u) != 0u;

    // 1. 4-way intra-TG split-K on 1 output row per TG (`N <= 512 && K >= 256`, 128 threads).
    if (in_features >= 256u
        && n_sgs == Q5_ROW_SIMDGROUPS
        && grid_groups.x == out_features
        && out_features <= 512u
        && (out_features < 64u || grid_groups.x > (out_features + 3u) / 4u)) {
        uint n = group.x;
        if (n >= out_features) {
            return;
        }
        device const uint* wrow = packed + ulong(n) * words_per_row;
        device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
        device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

        for (uint r = r_begin; r < r_end; ++r) {
            device const float* xb = x + ulong(r) * ulong(in_features);
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            uint c_base = 0u;
            for (; c_base + 256u <= num_chunks; c_base += 256u) {
                uint c0 = c_base + lane;
                uint c1 = c_base + 128u + lane;
                ushort s0_b = srow[c0 >> 2u];
                ushort b0_b = brow[c0 >> 2u];
                ushort s1_b = srow[c1 >> 2u];
                ushort b1_b = brow[c1 >> 2u];
                uint3 u0 = q5_load_raw16(wrow, c0);
                uint3 u1 = q5_load_raw16(wrow, c1);
                acc0 = q5_fold16_stream(
                    xb, c0 * 16u, u0, odd_lane,
                    q5_bf16_to_f32(s0_b), q5_bf16_to_f32(b0_b), acc0
                );
                acc1 = q5_fold16_stream(
                    xb, c1 * 16u, u1, odd_lane,
                    q5_bf16_to_f32(s1_b), q5_bf16_to_f32(b1_b), acc1
                );
            }
            uint c0 = c_base + lane;
            uint c1 = c_base + 128u + lane;
            if (c0 < num_chunks) {
                ushort s0_b = srow[c0 >> 2u];
                ushort b0_b = brow[c0 >> 2u];
                uint3 u0 = q5_load_raw16(wrow, c0);
                if (c1 < num_chunks) {
                    ushort s1_b = srow[c1 >> 2u];
                    ushort b1_b = brow[c1 >> 2u];
                    uint3 u1 = q5_load_raw16(wrow, c1);
                    acc1 = q5_fold16_stream(
                        xb, c1 * 16u, u1, odd_lane,
                        q5_bf16_to_f32(s1_b), q5_bf16_to_f32(b1_b), acc1
                    );
                }
                acc0 = q5_fold16_stream(
                    xb, c0 * 16u, u0, odd_lane,
                    q5_bf16_to_f32(s0_b), q5_bf16_to_f32(b0_b), acc0
                );
            }
            float s = simd_sum(acc0 + acc1);
            if (l == 0u) {
                shared_part[sg] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                float sum = (shared_part[0] + shared_part[1])
                    + (shared_part[2] + shared_part[3]);
                q5_store_scalar<OUT_BF16>(out, ulong(r) * ulong(out_features) + ulong(n), sum);
            }
            if (r + 1u < r_end) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // 2. Zero-barrier 4 output rows/TG (`groups_x == ceil(N / 4)`, 128 threads = 4 warps/TG):
    //    Use 32-weight half-groups (`5 uint`s/lane, zero duplicate word loads) when `K % 1024 == 0`,
    //    and 16-weight quarter-groups when `K % 1024 != 0` (e.g. `K = 2304`) to keep lanes active.
    uint n = group.x * Q5_ROW_SIMDGROUPS + sg;
    if (n >= out_features) {
        return;
    }
    device const uint* wrow = packed + ulong(n) * words_per_row;
    device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
    device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

    if ((in_features & 1023u) == 0u) {
        uint num_halves = groups_per_row * 2u;
        for (uint r = r_begin; r < r_end; ++r) {
            device const float* xb = x + ulong(r) * ulong(in_features);
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            uint h = l;
            for (; h + 32u < num_halves; h += 64u) {
                uint g0 = h >> 1u;
                uint g1 = (h + 32u) >> 1u;
                uint wb0 = h * 5u;
                uint wb1 = (h + 32u) * 5u;
                uint a0 = wrow[wb0 + 0u], a1 = wrow[wb0 + 1u], a2 = wrow[wb0 + 2u],
                     a3 = wrow[wb0 + 3u], a4 = wrow[wb0 + 4u];
                ushort s0_b = srow[g0], b0_b = brow[g0];
                uint c0 = wrow[wb1 + 0u], c1 = wrow[wb1 + 1u], c2 = wrow[wb1 + 2u],
                     c3 = wrow[wb1 + 3u], c4 = wrow[wb1 + 4u];
                ushort s1_b = srow[g1], b1_b = brow[g1];
                acc0 = q5_fold_32_factored(
                    xb + ulong(h) * 32ul, a0, a1, a2, a3, a4,
                    q5_bf16_to_f32(s0_b), q5_bf16_to_f32(b0_b), acc0
                );
                acc1 = q5_fold_32_factored(
                    xb + ulong(h + 32u) * 32ul, c0, c1, c2, c3, c4,
                    q5_bf16_to_f32(s1_b), q5_bf16_to_f32(b1_b), acc1
                );
            }
            if (h < num_halves) {
                uint g0 = h >> 1u;
                uint wb0 = h * 5u;
                acc0 = q5_fold_32_factored(
                    xb + ulong(h) * 32ul,
                    wrow[wb0 + 0u], wrow[wb0 + 1u], wrow[wb0 + 2u], wrow[wb0 + 3u], wrow[wb0 + 4u],
                    q5_bf16_to_f32(srow[g0]), q5_bf16_to_f32(brow[g0]), acc0
                );
            }
            float sum = simd_sum(acc0 + acc1);
            if (l == 0u) {
                q5_store_scalar<OUT_BF16>(out, ulong(r) * ulong(out_features) + ulong(n), sum);
            }
        }
        return;
    }

    for (uint r = r_begin; r < r_end; ++r) {
        device const float* xb = x + ulong(r) * ulong(in_features);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint c_base = 0u;
        for (; c_base + 64u <= num_chunks; c_base += 64u) {
            uint c0 = c_base + l;
            uint c1 = c_base + 32u + l;
            ushort s0_b = srow[c0 >> 2u];
            ushort b0_b = brow[c0 >> 2u];
            ushort s1_b = srow[c1 >> 2u];
            ushort b1_b = brow[c1 >> 2u];
            uint3 u0 = q5_load_raw16(wrow, c0);
            uint3 u1 = q5_load_raw16(wrow, c1);
            acc0 = q5_fold16_stream(
                xb, c0 * 16u, u0, odd_lane,
                q5_bf16_to_f32(s0_b), q5_bf16_to_f32(b0_b), acc0
            );
            acc1 = q5_fold16_stream(
                xb, c1 * 16u, u1, odd_lane,
                q5_bf16_to_f32(s1_b), q5_bf16_to_f32(b1_b), acc1
            );
        }
        uint c0 = c_base + l;
        if (c0 < num_chunks) {
            ushort s0_b = srow[c0 >> 2u];
            ushort b0_b = brow[c0 >> 2u];
            uint3 u0 = q5_load_raw16(wrow, c0);
            acc0 = q5_fold16_stream(
                xb, c0 * 16u, u0, odd_lane,
                q5_bf16_to_f32(s0_b), q5_bf16_to_f32(b0_b), acc0
            );
        }
        float sum = simd_sum(acc0 + acc1);
        if (l == 0u) {
            q5_store_scalar<OUT_BF16>(out, ulong(r) * ulong(out_features) + ulong(n), sum);
        }
    }
}

kernel void q5_matmul_row(device const float* x [[buffer(0)]],         // [rows, in]
                          device const uint* packed [[buffer(1)]],     // [out, (in / 64) * 10]
                          device const ushort* scales [[buffer(2)]],   // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],   // [out, in / 64]
                          device float* out [[buffer(4)]],             // [rows, out]
                          constant uint3& dims [[buffer(5)]],          // (rows, out, in)
                          uint2 group [[threadgroup_position_in_grid]],
                          uint2 grid_groups [[threadgroups_per_grid]],
                          uint2 tg_threads [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[Q5_ROW_SIMDGROUPS];
    q5_matmul_row_impl<false>(
        x, packed, scales, biases, out, dims, group, grid_groups, tg_threads, lane, shared_part
    );
}

kernel void q5_matmul_row_bf16(device const float* x [[buffer(0)]],         // [rows, in]
                               device const uint* packed [[buffer(1)]],     // [out, (in / 64) * 10]
                               device const ushort* scales [[buffer(2)]],   // [out, in / 64]
                               device const ushort* biases [[buffer(3)]],   // [out, in / 64]
                               device ushort* out [[buffer(4)]],            // [rows, out] BF16
                               constant uint3& dims [[buffer(5)]],          // (rows, out, in)
                               uint2 group [[threadgroup_position_in_grid]],
                               uint2 grid_groups [[threadgroups_per_grid]],
                               uint2 tg_threads [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[Q5_ROW_SIMDGROUPS];
    q5_matmul_row_impl<true>(
        x, packed, scales, biases, out, dims, group, grid_groups, tg_threads, lane, shared_part
    );
}

// Weight-reusing skinny (`M = 2..=8`) HMMA kernel:
// - `N < 1024`: 256-thread (`NT = 1, S = 8`) `simdgroup_half8x8` HMMA (`512` warps on `N = 512`).
// - `1024 <= N <= 4096`: 128-thread (`NT = 2, S = 4`) `simdgroup_half8x8` HMMA (`36 % 4 == 0`, 1-wave).
// - `N > 4096`: 256-thread (`NT = 2, S = 8`) `simdgroup_half8x8` HMMA.
template <uint NT, uint S>
Q5_INLINE void q5_matmul_skinny_tile(device const float* x,
                                     device const uint* packed,
                                     device const ushort* scales,
                                     device const ushort* biases,
                                     device float* out,
                                     uint3 dims,
                                     uint2 group,
                                     uint sgi,
                                     uint l,
                                     threadgroup float* part) {
    const uint R = dims.x;
    const uint N = dims.y;
    const uint K = dims.z;
    const uint n0 = group.x * (8u * NT);
    const uint m0 = group.y * 8u;
    if (R == 0u || N == 0u || K == 0u || n0 >= N || m0 >= R) {
        return;
    }

    const uint G = K >> 6u;
    const ulong K_ul = ulong(K);
    const ulong N_ul = ulong(N);
    const ulong words_per_row = ulong(G) * 10ul;
    const ulong groups_per_row = ulong(G);

    const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
    const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);
    const uint c16 = fn >> 1u;
    const bool hi16 = (c16 & 1u) != 0u;
    const uint w_chunk_off = (c16 >> 1u) * 5u + ((c16 & 1u) * 2u);

    const uint r0 = min(m0 + fn, R - 1u);
    const uint r1 = min(m0 + fn + 1u, R - 1u);
    device const float* x0_base = x + ulong(r0) * K_ul + ulong(8u * fm);
    device const float* x1_base = x + ulong(r1) * K_ul + ulong(8u * fm);

    device const uint* wptr[NT];
    device const ushort* sptr[NT];
    device const ushort* bptr[NT];
    float2 acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, N - 1u);
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(w_chunk_off);
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
        acc[t] = float2(0.0f);
    }

    for (uint g = sgi; g < G; g += S) {
        uint3 raw_w[NT];
        ushort raw_s[NT];
        ushort raw_b[NT];
        const ulong w_col = ulong(g) * 10ul;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const uint* wp = wptr[t] + w_col;
            raw_w[t] = uint3(wp[0], wp[1], wp[2]);
            raw_s[t] = sptr[t][g];
            raw_b[t] = bptr[t][g];
        }

        const ulong xo = ulong(64u * g);
        const float4 fa0 = *reinterpret_cast<device const float4*>(x0_base + xo);
        const float4 fb0 = *reinterpret_cast<device const float4*>(x1_base + xo);
        const float4 fa1 = *reinterpret_cast<device const float4*>(x0_base + xo + 4ul);
        const float4 fb1 = *reinterpret_cast<device const float4*>(x1_base + xo + 4ul);

        const half4 ha0 = half4(fa0);
        const half4 hb0 = half4(fb0);
        const half4 ha1 = half4(fa1);
        const half4 hb1 = half4(fb1);

        const float4 sfa = fa0 + fa1;
        const float4 sfb = fb0 + fb1;
        float2 sum_r = float2(
            (sfa.x + sfa.y) + (sfa.z + sfa.w),
            (sfb.x + sfb.y) + (sfb.z + sfb.w)
        );
        sum_r += simd_shuffle_xor(sum_r, ushort(2));
        sum_r += simd_shuffle_xor(sum_r, ushort(4));
        sum_r += simd_shuffle_xor(sum_r, ushort(16));

        simdgroup_matrix<float, 8, 8> P[NT];
        uint2 p0[NT];
        uint2 p1[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            P[t] = simdgroup_matrix<float, 8, 8>(0.0f);
            uint u0 = raw_w[t].x;
            uint u1 = raw_w[t].y;
            uint u2 = raw_w[t].z;
            if (!hi16) {
                p0[t] = uint2(u0, u1 >> 8u);
                p1[t] = uint2((u0 >> 20u) | (u1 << 12u), (u1 >> 28u) | (u2 << 4u));
            } else {
                p0[t] = uint2((u0 >> 16u) | (u1 << 16u), (u1 >> 24u) | (u2 << 8u));
                p1[t] = uint2(u1 >> 4u, u2 >> 12u);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b;
            reinterpret_cast<thread half2&>(b.thread_elements()) = half2(ha0[s], hb0[s]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                uint pair = (p0[t].x & 0x1Fu) | ((p0[t].y & 0x1Fu) << 16u) | 0x64006400u;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    as_type<half2>(pair) - half2(1040.0h);
                p0[t] >>= 5u;
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b;
            reinterpret_cast<thread half2&>(b.thread_elements()) = half2(ha1[s], hb1[s]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                uint pair = (p1[t].x & 0x1Fu) | ((p1[t].y & 0x1Fu) << 16u) | 0x64006400u;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    as_type<half2>(pair) - half2(1040.0h);
                p1[t] >>= 5u;
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float s_val = q5_bf16_to_f32(raw_s[t]);
            float bi_adj = fma(s_val, 16.0f, q5_bf16_to_f32(raw_b[t]));
            const float2 pv = reinterpret_cast<thread float2&>(P[t].thread_elements());
            acc[t] = fma(float2(bi_adj), sum_r, fma(float2(s_val), pv, acc[t]));
        }
    }

    const uint tg_base = sgi * (NT * 64u);
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint c_local = 8u * t + fm;
        part[tg_base + fn * (8u * NT) + c_local] = acc[t].x;
        part[tg_base + (fn + 1u) * (8u * NT) + c_local] = acc[t].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sgi * 32u + l; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            v += part[q * (NT * 64u) + i];
        }
        const uint row = m0 + i / (8u * NT);
        const uint col = n0 + i % (8u * NT);
        if (row < R && col < N) {
            out[ulong(row) * N_ul + ulong(col)] = v;
        }
    }
}

kernel void q5_matmul_skinny(device const float* x [[buffer(0)]],        // [rows, in]
                             device const uint* packed [[buffer(1)]],    // [out, (in / 64) * 10]
                             device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                             device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                             device float* out [[buffer(4)]],            // [rows, out]
                             constant uint3& dims [[buffer(5)]],         // (rows, out, in)
                             uint2 group [[threadgroup_position_in_grid]],
                             uint2 tg_threads [[threads_per_threadgroup]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8u * 2u * 64u];
    if (tg_threads.x >= 512u) {
        q5_matmul_skinny_tile<1u, 16u>(x, packed, scales, biases, out, dims, group, sgi, lane, part);
    } else {
        q5_matmul_skinny_tile<2u, 8u>(x, packed, scales, biases, out, dims, group, sgi, lane, part);
    }
}

// ---------------------------------------------------------------------------
// Tiled Half-Operand HMMA Prefill Kernels (`BK_GROUP = 64`, `2 x 32` staged):
// `q5_matmul_mma` (FP32 output) and `q5_matmul_mma_bf16` (BF16 output)
// ---------------------------------------------------------------------------
//
// `Q5_MMA_BM = 64` activation rows x `Q5_MMA_BN = 64` output columns per
// threadgroup (128 threads = 4 simdgroups, `SG_M = 2, SG_N = 2`), marching in
// full `BK = 64` quantization groups (`10 uint` words = 40 bytes, zero
// cross-group bit splits, scale/bias loaded once per group) staged as two
// `Q5_MMA_NK = 32` half-groups (`5 uint` words each):
// - Total TG SRAM = `64*40*2 + 32*72*2 = 9.5 KiB` (vs `18 KiB` for staging a
//   full `64x64` tile, which caused register/SRAM residency collapse on M5).
// - Across each 32-weight half-group (`5 uint` words per column), warp-uniform
//   `w_sub = lane >> 6` splits the 128 lanes cleanly across `k=0..15` (words
//   `0,1,2`) and `k=16..31` (words `2,3,4`) with zero branch divergence.
// - Uses baseline `simdgroup_half8x8` + `simdgroup_matrix<float, 8, 8>` so it
//   runs across all Apple7-Apple10+ devices.

constant uint Q5_MMA_BM = 64u;
constant uint Q5_MMA_BN = 64u;
constant uint Q5_MMA_NK = 32u;
constant uint Q5_MMA_BKP = Q5_MMA_NK + 8u;
constant uint Q5_MMA_BNP = Q5_MMA_BN + 8u;
constant uint Q5_MMA_SWIZZLE_M = 16u;

Q5_INLINE uint2 q5_swizzle_tile(uint2 grid_xy, uint grid_cols, uint grid_rows, uint swizzle_m) {
    uint row_group_base = (grid_xy.y / swizzle_m) * swizzle_m;
    uint group_m = min(swizzle_m, grid_rows - row_group_base);
    uint local_id = (grid_xy.y - row_group_base) * grid_cols + grid_xy.x;
    uint col_tile = local_id / group_m;
    uint row_tile = row_group_base + (local_id % group_m);
    return uint2(col_tile, row_tile);
}

Q5_INLINE void q5_mma_load_frag_4x4(const threadgroup half* act_tile,
                                    const threadgroup half* w_tile,
                                    uint as_off,
                                    uint bs_off,
                                    thread simdgroup_half8x8* ma,
                                    thread simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        reinterpret_cast<thread uint&>(ma[m].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&act_tile[as_off + m * 16u * Q5_MMA_BKP]);
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        reinterpret_cast<thread uint&>(mb[n].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&w_tile[bs_off + n * 16u]);
    }
}

Q5_INLINE void q5_mma_hmma_step_4x4(thread simdgroup_matrix<float, 8, 8>* acc,
                                    thread const simdgroup_half8x8* ma,
                                    thread const simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint n = 0u; n < 4u; ++n) {
            uint ns = ((m & 1u) != 0u) ? (3u - n) : n;
            simdgroup_multiply_accumulate(acc[m * 4u + ns], ma[m], mb[ns], acc[m * 4u + ns]);
        }
    }
}

Q5_INLINE void q5_mma_fold_subtile_64x64(const threadgroup half* act_tile,
                                         const threadgroup half* w_tile,
                                         uint as_base,
                                         uint bs_base,
                                         thread simdgroup_matrix<float, 8, 8>* acc) {
    simdgroup_half8x8 ma0[4], mb0[4];
    simdgroup_half8x8 ma1[4], mb1[4];
    q5_mma_load_frag_4x4(act_tile, w_tile, as_base, bs_base, ma0, mb0);
    q5_mma_load_frag_4x4(act_tile, w_tile, as_base + 8u, bs_base + 8u * Q5_MMA_BNP, ma1, mb1);
    q5_mma_hmma_step_4x4(acc, ma0, mb0);
    q5_mma_load_frag_4x4(act_tile, w_tile, as_base + 16u, bs_base + 16u * Q5_MMA_BNP, ma0, mb0);
    q5_mma_hmma_step_4x4(acc, ma1, mb1);
    q5_mma_load_frag_4x4(act_tile, w_tile, as_base + 24u, bs_base + 24u * Q5_MMA_BNP, ma1, mb1);
    q5_mma_hmma_step_4x4(acc, ma0, mb0);
    q5_mma_hmma_step_4x4(acc, ma1, mb1);
}

Q5_INLINE void q5_mma_store8_transposed(float4 qlo,
                                        float4 qhi,
                                        float scale,
                                        float bias,
                                        threadgroup half* wdst) {
    half4 d_lo = half4(fma(qlo, float4(scale), float4(bias)));
    half4 d_hi = half4(fma(qhi, float4(scale), float4(bias)));
    wdst[0u * Q5_MMA_BNP] = d_lo.x;
    wdst[1u * Q5_MMA_BNP] = d_lo.y;
    wdst[2u * Q5_MMA_BNP] = d_lo.z;
    wdst[3u * Q5_MMA_BNP] = d_lo.w;
    wdst[4u * Q5_MMA_BNP] = d_hi.x;
    wdst[5u * Q5_MMA_BNP] = d_hi.y;
    wdst[6u * Q5_MMA_BNP] = d_hi.z;
    wdst[7u * Q5_MMA_BNP] = d_hi.w;
}

// Unpack 16 contiguous 5-bit weights (either k=0..15 from words 0..2 or
// k=16..31 from words 2..4 of a 32-weight half-group) into transposed
// `w_tile[k, c]` with FP32 affine dequantization. `hi_half` is warp-uniform.
Q5_INLINE void q5_mma_unpack16_transposed(uint w0,
                                          uint w1,
                                          uint w2,
                                          bool hi_half,
                                          float scale,
                                          float bias,
                                          threadgroup half* wdst) {
    float4 qlo;
    float4 qhi;
    if (!hi_half) {
        q5_unpack8_raw(w0, (w0 >> 30u) | (w1 << 2u), qlo, qhi);
        q5_mma_store8_transposed(qlo, qhi, scale, bias, wdst + 0u * Q5_MMA_BNP);
        q5_unpack8_raw((w1 >> 8u) | (w2 << 24u), w2 >> 6u, qlo, qhi);
        q5_mma_store8_transposed(qlo, qhi, scale, bias, wdst + 8u * Q5_MMA_BNP);
    } else {
        q5_unpack8_raw((w0 >> 16u) | (w1 << 16u), w1 >> 14u, qlo, qhi);
        q5_mma_store8_transposed(qlo, qhi, scale, bias, wdst + 0u * Q5_MMA_BNP);
        q5_unpack8_raw((w1 >> 24u) | (w2 << 8u), w2 >> 22u, qlo, qhi);
        q5_mma_store8_transposed(qlo, qhi, scale, bias, wdst + 8u * Q5_MMA_BNP);
    }
}

template <bool OUT_BF16, typename OutT>
Q5_INLINE void q5_mma_store_64x64(device OutT* out,
                                  uint rows,
                                  uint out_features,
                                  uint row_base,
                                  uint col_base,
                                  bool full_m,
                                  bool full_n,
                                  short tm,
                                  short tn,
                                  short fm,
                                  short fn,
                                  thread simdgroup_matrix<float, 8, 8>* acc) {
    const ulong out_ul = ulong(out_features);
    if (full_m && full_n) {
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            uint r0 = row_base + uint(tm + fm) + m * 16u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint c0 = col_base + uint(tn + fn) + j * 16u;
                float2 frag =
                    reinterpret_cast<thread float2&>(acc[m * 4u + j].thread_elements());
                ulong dst_off = ulong(r0) * out_ul + ulong(c0);
                if constexpr (OUT_BF16) {
                    ushort2 b = ushort2(q5_f32_to_bf16(frag.x), q5_f32_to_bf16(frag.y));
                    *reinterpret_cast<device packed_ushort2*>(out + dst_off) = b;
                } else {
                    *reinterpret_cast<device packed_float2*>(out + dst_off) = frag;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        uint r0 = row_base + uint(tm + fm) + m * 16u;
        if (r0 < rows) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint c0 = col_base + uint(tn + fn) + j * 16u;
                float2 frag =
                    reinterpret_cast<thread float2&>(acc[m * 4u + j].thread_elements());
                ulong row_off = ulong(r0) * out_ul;
                if (c0 < out_features) {
                    q5_store_scalar<OUT_BF16>(out, row_off + ulong(c0), frag.x);
                }
                if (c0 + 1u < out_features) {
                    q5_store_scalar<OUT_BF16>(out, row_off + ulong(c0 + 1u), frag.y);
                }
            }
        }
    }
}

template <bool OUT_BF16, typename OutT>
Q5_INLINE void q5_matmul_mma_impl(device const float* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device OutT* out,
                                  uint4 dims,
                                  uint3 grid,
                                  uint3 tid,
                                  uint sgi,
                                  threadgroup half* act_tile,
                                  threadgroup half* w_tile) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint grid_cols = (out_features + Q5_MMA_BN - 1u) / Q5_MMA_BN;
    uint grid_rows = (rows + Q5_MMA_BM - 1u) / Q5_MMA_BM;
    uint2 swizzled = q5_swizzle_tile(grid.xy, grid_cols, grid_rows, Q5_MMA_SWIZZLE_M);

    uint lane = tid.x;
    uint slid = lane & 31u;
    uint col_base = swizzled.x * Q5_MMA_BN;
    uint row_base = swizzled.y * Q5_MMA_BM;

    bool full_m = row_base + Q5_MMA_BM <= rows;
    bool full_n = col_base + Q5_MMA_BN <= out_features;

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sgi >> 1u);
    short tn = 8 * short(sgi & 1u);

    uint as_base = uint(tm + fm) * Q5_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * Q5_MMA_BNP + uint(tn + fn);

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint num_groups = in_features / 64u;
    ulong groups_per_row = ulong(num_groups);
    ulong words_per_row = groups_per_row * 10ul;
    ulong in_ul = ulong(in_features);

    // 128 lanes stage `[64, 32]` activations via 4 `float4` loads per lane.
    uint ar0 = lane >> 3u;         // 0..15
    uint ak = (lane & 7u) * 4u;    // 0..28
    threadgroup half4* act_dst0 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 0u) * Q5_MMA_BKP + ak]);
    threadgroup half4* act_dst1 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 16u) * Q5_MMA_BKP + ak]);
    threadgroup half4* act_dst2 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 32u) * Q5_MMA_BKP + ak]);
    threadgroup half4* act_dst3 =
        reinterpret_cast<threadgroup half4*>(&act_tile[(ar0 + 48u) * Q5_MMA_BKP + ak]);

    // 128 lanes stage `[32, 64]` weights: `c = 0..63`, warp-uniform `w_sub = lane >> 6`
    // (0 -> k=0..15 words 0..2, 1 -> k=16..31 words 2..4 of each 32-weight half-group).
    uint c = lane & 63u;
    uint w_sub = lane >> 6u;
    bool hi_half = (w_sub != 0u);
    uint wcol = col_base + c;
    bool valid_col = full_n || (wcol < out_features);
    threadgroup half* wdst = w_tile + (w_sub * 16u) * Q5_MMA_BNP + c;

    if (full_m && full_n && num_groups > 0u) {
        device const float* x_r0 = x + ulong(row_base + ar0 + 0u) * in_ul + ulong(ak);
        device const float* x_r1 = x_r0 + 16ul * in_ul;
        device const float* x_r2 = x_r0 + 32ul * in_ul;
        device const float* x_r3 = x_r0 + 48ul * in_ul;
        device const uint* w_ptr = packed + ulong(wcol) * words_per_row + ulong(w_sub * 2u);
        device const ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        device const ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        ushort next_s = s_ptr[0];
        ushort next_b = b_ptr[0];
        float4 next_a0 = *reinterpret_cast<device const float4*>(x_r0);
        float4 next_a1 = *reinterpret_cast<device const float4*>(x_r1);
        float4 next_a2 = *reinterpret_cast<device const float4*>(x_r2);
        float4 next_a3 = *reinterpret_cast<device const float4*>(x_r3);
        uint next_w0 = w_ptr[0];
        uint next_w1 = w_ptr[1];
        uint next_w2 = w_ptr[2];

        for (uint g = 0u; g + 1u < num_groups; ++g) {
            float sc = q5_bf16_to_f32(next_s);
            float bi = q5_bf16_to_f32(next_b);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            q5_mma_unpack16_transposed(next_w0, next_w1, next_w2, hi_half, sc, bi, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            next_a0 = *reinterpret_cast<device const float4*>(x_r0 + 32u);
            next_a1 = *reinterpret_cast<device const float4*>(x_r1 + 32u);
            next_a2 = *reinterpret_cast<device const float4*>(x_r2 + 32u);
            next_a3 = *reinterpret_cast<device const float4*>(x_r3 + 32u);
            next_w0 = w_ptr[5];
            next_w1 = w_ptr[6];
            next_w2 = w_ptr[7];
            next_s = s_ptr[g + 1u];
            next_b = b_ptr[g + 1u];

            q5_mma_fold_subtile_64x64(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            q5_mma_unpack16_transposed(next_w0, next_w1, next_w2, hi_half, sc, bi, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 10u;
            next_a0 = *reinterpret_cast<device const float4*>(x_r0);
            next_a1 = *reinterpret_cast<device const float4*>(x_r1);
            next_a2 = *reinterpret_cast<device const float4*>(x_r2);
            next_a3 = *reinterpret_cast<device const float4*>(x_r3);
            next_w0 = w_ptr[0];
            next_w1 = w_ptr[1];
            next_w2 = w_ptr[2];

            q5_mma_fold_subtile_64x64(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float sc = q5_bf16_to_f32(next_s);
        float bi = q5_bf16_to_f32(next_b);
        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        q5_mma_unpack16_transposed(next_w0, next_w1, next_w2, hi_half, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        next_a0 = *reinterpret_cast<device const float4*>(x_r0 + 32u);
        next_a1 = *reinterpret_cast<device const float4*>(x_r1 + 32u);
        next_a2 = *reinterpret_cast<device const float4*>(x_r2 + 32u);
        next_a3 = *reinterpret_cast<device const float4*>(x_r3 + 32u);
        next_w0 = w_ptr[5];
        next_w1 = w_ptr[6];
        next_w2 = w_ptr[7];

        q5_mma_fold_subtile_64x64(act_tile, w_tile, as_base, bs_base, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        q5_mma_unpack16_transposed(next_w0, next_w1, next_w2, hi_half, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q5_mma_fold_subtile_64x64(act_tile, w_tile, as_base, bs_base, acc);
    } else if (num_groups > 0u) {
        bool r0_ok = (row_base + ar0 + 0u) < rows;
        bool r1_ok = (row_base + ar0 + 16u) < rows;
        bool r2_ok = (row_base + ar0 + 32u) < rows;
        bool r3_ok = (row_base + ar0 + 48u) < rows;
        if (!valid_col) {
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                wdst[e * Q5_MMA_BNP] = half(0.0h);
            }
        }
        device const float* x_r0 = x + ulong(row_base + ar0 + 0u) * in_ul + ulong(ak);
        device const float* x_r1 = x_r0 + 16ul * in_ul;
        device const float* x_r2 = x_r0 + 32ul * in_ul;
        device const float* x_r3 = x_r0 + 48ul * in_ul;
        device const uint* w_ptr =
            valid_col ? (packed + ulong(wcol) * words_per_row + ulong(w_sub * 2u)) : packed;
        device const ushort* s_ptr =
            valid_col ? (scales + ulong(wcol) * groups_per_row) : scales;
        device const ushort* b_ptr =
            valid_col ? (biases + ulong(wcol) * groups_per_row) : biases;

        for (uint g = 0u; g < num_groups; ++g) {
            float sc = valid_col ? q5_bf16_to_f32(s_ptr[g]) : 0.0f;
            float bi = valid_col ? q5_bf16_to_f32(b_ptr[g]) : 0.0f;

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                *act_dst0 =
                    r0_ok ? half4(*reinterpret_cast<device const float4*>(x_r0 + k_off)) : half4(0.0h);
                *act_dst1 =
                    r1_ok ? half4(*reinterpret_cast<device const float4*>(x_r1 + k_off)) : half4(0.0h);
                *act_dst2 =
                    r2_ok ? half4(*reinterpret_cast<device const float4*>(x_r2 + k_off)) : half4(0.0h);
                *act_dst3 =
                    r3_ok ? half4(*reinterpret_cast<device const float4*>(x_r3 + k_off)) : half4(0.0h);
                if (valid_col) {
                    uint w_off = sub * 5u;
                    q5_mma_unpack16_transposed(
                        w_ptr[w_off + 0u],
                        w_ptr[w_off + 1u],
                        w_ptr[w_off + 2u],
                        hi_half,
                        sc,
                        bi,
                        wdst
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                q5_mma_fold_subtile_64x64(act_tile, w_tile, as_base, bs_base, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            if (valid_col) {
                w_ptr += 10u;
            }
        }
    }

    q5_mma_store_64x64<OUT_BF16>(
        out, rows, out_features, row_base, col_base, full_m, full_n, tm, tn, fm, fn, acc
    );
}

kernel void q5_matmul_mma(device const float* x [[buffer(0)]],        // [rows, in]
                          device const uint* packed [[buffer(1)]],    // [out, (in / 64) * 10]
                          device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                          device float* out [[buffer(4)]],            // [rows, out]
                          constant uint4& dims [[buffer(5)]],         // (rows, out, in, 0)
                          uint3 grid [[threadgroup_position_in_grid]],
                          uint3 tid [[thread_position_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup half act_tile[Q5_MMA_BM * Q5_MMA_BKP];
    alignas(16) threadgroup half w_tile[Q5_MMA_NK * Q5_MMA_BNP];
    q5_matmul_mma_impl<false>(
        x, packed, scales, biases, out, dims, grid, tid, sgi, act_tile, w_tile
    );
}

kernel void q5_matmul_mma_bf16(device const float* x [[buffer(0)]],        // [rows, in]
                               device const uint* packed [[buffer(1)]],    // [out, (in / 64) * 10]
                               device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                               device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                               device ushort* out [[buffer(4)]],           // [rows, out] BF16
                               constant uint4& dims [[buffer(5)]],         // (rows, out, in, 0)
                               uint3 grid [[threadgroup_position_in_grid]],
                               uint3 tid [[thread_position_in_threadgroup]],
                               uint sgi [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup half act_tile[Q5_MMA_BM * Q5_MMA_BKP];
    alignas(16) threadgroup half w_tile[Q5_MMA_NK * Q5_MMA_BNP];
    q5_matmul_mma_impl<true>(
        x, packed, scales, biases, out, dims, grid, tid, sgi, act_tile, w_tile
    );
}
