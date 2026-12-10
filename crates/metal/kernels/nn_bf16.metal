// The tiled many-row bfloat16 projection: out = x @ weight^T.
//
// The ABI is the one `dflash::bf16_matmul` already uses, unchanged: activations
// f32 `[rows, in]`, weight bf16 `[out, in]`, output f32 `[rows, out]`, and a
// `uint4` of `(out, in, rows, tiles)`. Keeping the layout is the point: a caller
// can point at a checkpoint's tensor with no transpose, and the one-row and
// many-row paths read exactly the same bytes. There is no scale, no bias and no
// group here — bf16 is not quantized, and this is a projection, not the affine
// 4-bit one.
//
// # The reuse
//
// `bf16_matmul` runs one thread per (output row, token) and reads the whole
// weight row for every token, so its weight traffic grows with the token count.
// The visual tower does not have a handful of rows; it has a merged-token block,
// so that growth is exactly the wrong shape.
//
// Here one threadgroup owns one (output row, weight tile) pair. A lane loads its
// four values into registers **once, above the row loop**, and then uses them for
// every row in the pass. That single placement is the whole reuse claim, and the
// host's `bf16_tile_weight_reads` counts it.
//
// # The reduction is split, and split is the point
//
// A threadgroup of `BF16_TILE_LANES` threads is two simdgroups of 32. Each lane
// folds its own run, `simd_sum` folds a simdgroup, and a threadgroup-wide sum
// folds the two simdgroups. The partial for one (row, tile) is written by lane 0;
// `bf16_tile_matmul_reduce` adds the tiles together. The tiles of one output row
// live in different threadgroups and have to be brought together somewhere that
// cannot deadlock, which is why the second stage is its own kernel.
//
// # Why there is a barrier, and why the grid is sized in threadgroups
//
// The two barriers around `simd_totals` are why this kernel is dispatched with
// whole threadgroups and never with a thread grid: the last group of a thread
// grid may be short, and a barrier in a short group is undefined. `x` and
// `out_features` are exact in both grids, so the only ragged edge here is the
// input width, and that is handled *inside* the kernel by `count` rather than by
// shrinking the grid.
//
// `in_features` need not tile. 4304 is a real tower width and is a multiple of 16
// and nothing wider, so its last tile is short. A lane whose run starts past the
// row owns nothing and reads nothing; that is what keeps a short tile from
// reading the next row's values.

#include <metal_stdlib>

using namespace metal;

inline float bf16_tile_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

constant uint BF16_TILE_LANES = 64;
constant uint BF16_TILE_VALUES_PER_LANE = 4;
constant uint BF16_TILE_VALUES = BF16_TILE_LANES * BF16_TILE_VALUES_PER_LANE;

// The scratch is `[out_features, tiles, BF16_TILE_ROW_BUDGET]`, and the budget is
// the stride rather than this pass's row count, so the buffer is the same size for
// every pass and the two kernels cannot disagree about a stride. It is a
// host constant mirrored here; `Bf16TileShape::pass_plan` and the kernel's
// `rows_here` both derive from it.
constant uint BF16_TILE_ROW_BUDGET = 64;

kernel void bf16_tile_matmul_partial(device const float* x [[buffer(0)]],       // [rows, in]
                                     device const ushort* weight [[buffer(1)]], // [out, in]
                                     device float* partial [[buffer(2)]],         // [out, tiles, budget]
                                     constant uint4& dims [[buffer(3)]],         // (out, in, rows, tiles)
                                     constant uint& row_offset [[buffer(4)]],
                                     uint2 gid [[threadgroup_position_in_grid]],  // (n, tile)
                                     uint2 lane [[thread_position_in_threadgroup]]) {
    uint n = gid.x;
    uint tile = gid.y;
    uint out_features = dims.x;
    uint in_features = dims.y;
    uint rows = dims.z;
    uint tiles = dims.w;
    // The threadgroup is a row wide, so `lane.x` is the lane and `lane.y` is
    // always zero. Metal requires the attributed inputs to agree on their
    // shape, so the lane arrives as a `uint2` like the grid position does.
    uint lane_index = lane.x;
    // `gid` is uniform across the threadgroup, so this guard returns the whole
    // group together and never leaves a barrier behind.
    if (n >= out_features || tile >= tiles) {
        return;
    }
    if (lane_index >= BF16_TILE_LANES) {
        return;
    }

    uint rows_here = min(BF16_TILE_ROW_BUDGET, rows - row_offset);
    device const ushort* wrow = weight + n * in_features;

    // The tail. A run that starts past the row owns nothing; a run that
    // straddles the end owns only what is left. Both cases read nothing outside
    // the row, which a `count`-only guard on the contribution would not.
    uint j0 = tile * BF16_TILE_VALUES + lane_index * BF16_TILE_VALUES_PER_LANE;
    uint count = 0;
    if (j0 < in_features) {
        count = min(BF16_TILE_VALUES_PER_LANE, in_features - j0);
    }

    // The reuse: this lane's weights are read once and used by every row below.
    float wv[BF16_TILE_VALUES_PER_LANE];
    for (uint k = 0; k < count; ++k) {
        wv[k] = bf16_tile_to_f32(wrow[j0 + k]);
    }

    threadgroup float simd_totals[BF16_TILE_LANES / 32];

    for (uint i = 0; i < rows_here; ++i) {
        device const float* src = x + (row_offset + i) * in_features;
        float total = 0.0f;
        for (uint k = 0; k < count; ++k) {
            total = fma(src[j0 + k], wv[k], total);
        }

        float simd_total = simd_sum(total);
        if (lane_index % 32 == 0) {
            simd_totals[lane_index / 32] = simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane_index == 0) {
            float sum = simd_totals[0];
            for (uint s = 1; s < BF16_TILE_LANES / 32; ++s) {
                sum += simd_totals[s];
            }
            partial[(n * tiles + tile) * BF16_TILE_ROW_BUDGET + i] = sum;
        }
        // The next row overwrites `simd_totals`, and the read above has to be
        // finished before it does.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The tiled many-row bfloat16 matmul, pass two: add one output row's tiles.
//
// No barrier and no threadgroup memory here, so this one is a plain thread grid.
// `position.y` is the index *within the pass*, and `row_offset` lifts it to the
// absolute output row; the same offset selects the partial slots, so pass two of
// a 65-row block reads slot 0 and writes row 64.
kernel void bf16_tile_matmul_reduce(device const float* partial [[buffer(0)]], // [out, tiles, budget]
                                    device float* out [[buffer(1)]],           // [rows, out]
                                    constant uint4& dims [[buffer(2)]],        // (out, rows, tiles, budget)
                                    constant uint& row_offset [[buffer(3)]],
                                    uint2 position [[thread_position_in_grid]]) {
    uint n = position.x;
    uint i = position.y;
    uint out_features = dims.x;
    uint rows = dims.y;
    uint tiles = dims.z;
    uint budget = dims.w;
    if (n >= out_features || i >= budget) {
        return;
    }
    uint rows_here = min(budget, rows - row_offset);
    if (i >= rows_here) {
        return;
    }

    float total = 0.0f;
    for (uint tile = 0; tile < tiles; ++tile) {
        total += partial[(n * tiles + tile) * budget + i];
    }
    out[(row_offset + i) * out_features + n] = total;
}

// ---------------------------------------------------------------------------
// Many-row `simdgroup_matrix` BF16 projection (`bf16_matmul_mma`)
// ---------------------------------------------------------------------------
//
// Serves `rows >= 32` on non-TensorOps Apple Silicon families (`apple7`–`apple9`)
// and unaligned-stride fallback shapes without touching `partial` scratch.
// Stages `[64, 32]` FP16 activations (`5 KiB`) and `[32, 64]` transposed FP16
// weights (`4.5 KiB`, `9.5 KiB` total TG SRAM) across 4 simdgroups (128 lanes),
// folding 2-step ping-pong `simdgroup_half8x8` tiles into 16 FP32 accumulators
// per simdgroup. Interior tiles use vectorized `float4` / `ushort4` loads;
// ragged M, N (`4304 % 64 = 16`), and K (`4304 % 32 = 16` or odd K) tails zero-pad
// out-of-bounds elements in threadgroup memory before HMMA.

constant uint BF16_MMA_BM = 64u;
constant uint BF16_MMA_BN = 64u;
constant uint BF16_MMA_BK = 32u;
constant uint BF16_MMA_BKP = BF16_MMA_BK + 8u;
constant uint BF16_MMA_BNP = BF16_MMA_BN + 8u;
constant uint BF16_MMA_SWIZZLE_M = 8u;

inline void bf16_mma_load_frag_4x4(const threadgroup half* act_tile,
                                   const threadgroup half* w_tile,
                                   uint as_off,
                                   uint bs_off,
                                   thread simdgroup_half8x8* ma,
                                   thread simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        reinterpret_cast<thread uint&>(ma[m].thread_elements()) =
            *(const threadgroup uint*)&act_tile[as_off + m * 16u * BF16_MMA_BKP];
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        reinterpret_cast<thread uint&>(mb[n].thread_elements()) =
            *(const threadgroup uint*)&w_tile[bs_off + n * 16u];
    }
}

inline void bf16_mma_hmma_step_4x4(thread simdgroup_matrix<float, 8, 8>* acc,
                                   thread const simdgroup_half8x8* ma,
                                   thread const simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint n = 0u; n < 4u; ++n) {
            uint n_serp = (m % 2u) ? (3u - n) : n;
            simdgroup_multiply_accumulate(
                acc[m * 4u + n_serp], ma[m], mb[n_serp], acc[m * 4u + n_serp]
            );
        }
    }
}

inline void bf16_mma_fold_subtile_64x64(const threadgroup half* act_tile,
                                        const threadgroup half* w_tile,
                                        uint as_base,
                                        uint bs_base,
                                        thread simdgroup_matrix<float, 8, 8>* acc) {
    simdgroup_half8x8 ma0[4], mb0[4];
    simdgroup_half8x8 ma1[4], mb1[4];
    bf16_mma_load_frag_4x4(act_tile, w_tile, as_base, bs_base, ma0, mb0);
    bf16_mma_load_frag_4x4(act_tile, w_tile, as_base + 8u, bs_base + 8u * BF16_MMA_BNP, ma1, mb1);
    bf16_mma_hmma_step_4x4(acc, ma0, mb0);
    bf16_mma_load_frag_4x4(act_tile, w_tile, as_base + 16u, bs_base + 16u * BF16_MMA_BNP, ma0, mb0);
    bf16_mma_hmma_step_4x4(acc, ma1, mb1);
    bf16_mma_load_frag_4x4(act_tile, w_tile, as_base + 24u, bs_base + 24u * BF16_MMA_BNP, ma1, mb1);
    bf16_mma_hmma_step_4x4(acc, ma0, mb0);
    bf16_mma_hmma_step_4x4(acc, ma1, mb1);
}

kernel void bf16_matmul_mma(device const float* x [[buffer(0)]],       // [rows, in]
                            device const ushort* weight [[buffer(1)]], // [out, in] bf16
                            device float* out [[buffer(2)]],           // [rows, out_stride]
                            constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                            uint3 grid [[threadgroup_position_in_grid]],
                            uint3 tid [[thread_position_in_threadgroup]],
                            uint sgi [[simdgroup_index_in_threadgroup]],
                            uint slid [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;

    const uint grid_cols = (out_features + BF16_MMA_BN - 1u) / BF16_MMA_BN;
    const uint grid_rows = (rows + BF16_MMA_BM - 1u) / BF16_MMA_BM;
    if (grid.x >= grid_cols || grid.y >= grid_rows) {
        return;
    }

    const uint row_group_base = (grid.y / BF16_MMA_SWIZZLE_M) * BF16_MMA_SWIZZLE_M;
    const uint group_m = min(BF16_MMA_SWIZZLE_M, grid_rows - row_group_base);
    const uint local_id = (grid.y - row_group_base) * grid_cols + grid.x;
    const uint col_base = (local_id / group_m) * BF16_MMA_BN;
    const uint row_base = (row_group_base + (local_id % group_m)) * BF16_MMA_BM;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    const bool full_m = (row_base + BF16_MMA_BM) <= rows;
    const bool full_n = (col_base + BF16_MMA_BN) <= out_features;
    const bool vec_aligned = (in_features & 3u) == 0u;

    const uint lane = tid.x;
    const short qid = short(slid) / 4;
    const short fm = (qid & 4) + ((short(slid) / 2) % 4);
    const short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    const short tm = 8 * short(sgi / 2u);
    const short tn = 8 * short(sgi % 2u);

    const uint as_base = uint(tm + fm) * BF16_MMA_BKP + uint(fn);
    const uint bs_base = uint(fm) * BF16_MMA_BNP + uint(tn + fn);

    alignas(16) threadgroup half act_tile[BF16_MMA_BM * BF16_MMA_BKP];
    alignas(16) threadgroup half w_tile[BF16_MMA_BK * BF16_MMA_BNP];

    // Activation tile loader coordinates: 128 lanes -> 16 rows x 8 cols of float4 (`64 x 32`).
    const uint ar0 = lane / 8u;
    const uint ak = (lane % 8u) * 4u;

    // Weight tile loader coordinates: 128 lanes -> 64 output cols x 2 halves of 16 K (`32 x 64`).
    const uint wbi = lane % BF16_MMA_BN;
    const uint wk_base = (lane / BF16_MMA_BN) * 16u;
    const uint wcol = col_base + wbi;
    const bool valid_col = full_n || (wcol < out_features);

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k_base = 0u; k_base < in_features; k_base += BF16_MMA_BK) {
        if (vec_aligned && (k_base + BF16_MMA_BK <= in_features) && full_m && full_n) {
            const device float* x_ptr =
                x + ulong(row_base + ar0) * ulong(in_features) + ulong(k_base + ak);
            const ulong x_step = 16ul * ulong(in_features);
            *(threadgroup half4*)&act_tile[(ar0 + 0u) * BF16_MMA_BKP + ak] =
                half4(*(const device float4*)(x_ptr));
            *(threadgroup half4*)&act_tile[(ar0 + 16u) * BF16_MMA_BKP + ak] =
                half4(*(const device float4*)(x_ptr + x_step));
            *(threadgroup half4*)&act_tile[(ar0 + 32u) * BF16_MMA_BKP + ak] =
                half4(*(const device float4*)(x_ptr + 2ul * x_step));
            *(threadgroup half4*)&act_tile[(ar0 + 48u) * BF16_MMA_BKP + ak] =
                half4(*(const device float4*)(x_ptr + 3ul * x_step));

            const device ushort* w_ptr =
                weight + ulong(wcol) * ulong(in_features) + ulong(k_base + wk_base);
            threadgroup half* w_dst = w_tile + wk_base * BF16_MMA_BNP + wbi;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                ushort4 w4 = *(const device ushort4*)(w_ptr + g * 4u);
                w_dst[(g * 4u + 0u) * BF16_MMA_BNP] = half(bf16_tile_to_f32(w4.x));
                w_dst[(g * 4u + 1u) * BF16_MMA_BNP] = half(bf16_tile_to_f32(w4.y));
                w_dst[(g * 4u + 2u) * BF16_MMA_BNP] = half(bf16_tile_to_f32(w4.z));
                w_dst[(g * 4u + 3u) * BF16_MMA_BNP] = half(bf16_tile_to_f32(w4.w));
            }
        } else {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint r_local = ar0 + s * 16u;
                const uint r_global = row_base + r_local;
                threadgroup half* a_dst = &act_tile[r_local * BF16_MMA_BKP + ak];
                if (r_global < rows) {
                    const device float* x_row = x + ulong(r_global) * ulong(in_features);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint k = k_base + ak + i;
                        a_dst[i] = (k < in_features) ? half(x_row[k]) : half(0.0h);
                    }
                } else {
                    *(threadgroup half4*)a_dst = half4(0.0h);
                }
            }

            threadgroup half* w_dst = w_tile + wk_base * BF16_MMA_BNP + wbi;
            if (valid_col) {
                const device ushort* w_row = weight + ulong(wcol) * ulong(in_features);
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    const uint k = k_base + wk_base + j;
                    w_dst[j * BF16_MMA_BNP] =
                        (k < in_features) ? half(bf16_tile_to_f32(w_row[k])) : half(0.0h);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    w_dst[j * BF16_MMA_BNP] = half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma_fold_subtile_64x64(act_tile, w_tile, as_base, bs_base, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool can_vec_store = full_m && full_n && ((out_stride & 1u) == 0u);
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r0 = row_base + uint(tm + fm) + m * 16u;
            const uint c0 = col_base + uint(tn + fn) + j * 16u;
            const float2 frag =
                reinterpret_cast<thread const float2&>(acc[m * 4u + j].thread_elements());
            if (can_vec_store) {
                *(device float2*)(out + ulong(r0) * ulong(out_stride) + ulong(c0)) = frag;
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

// ---------------------------------------------------------------------------
// Split-K narrow-N, wide-K BF16 linear projection (`bf16_matmul_splitk_*`)
// ---------------------------------------------------------------------------
//
// Zero-barrier, zero-SRAM two-pass Split-K kernel for narrow-N, wide-K BF16
// projections (`rows <= 32, out_features <= 32, in_features >= 1024, in_features % 4 == 0`).
// Partitions `in_features / 4` quads across `k_splits` threadgroups so narrow-N
// projections saturate Apple Silicon GPU cores instead of stalling on 1 core.
// Each simdgroup (32 lanes) owns 1 output feature `n` and up to 8 rows (`r0..r0+tile_rows`),
// loading each `ushort4` weight quad once and reusing it across all `tile_rows` rows.

inline float4 bf16_splitk_unpack4(ushort4 wb) {
    return float4(bf16_tile_to_f32(wb.x),
                  bf16_tile_to_f32(wb.y),
                  bf16_tile_to_f32(wb.z),
                  bf16_tile_to_f32(wb.w));
}

inline float bf16_splitk_dot4(float4 v, float4 w, float acc) {
    return fma(v.x, w.x, fma(v.y, w.y, fma(v.z, w.z, fma(v.w, w.w, acc))));
}

template <uint TILE_ROWS>
inline void bf16_splitk_accum_tile(const device float4* xvec0,
                                   const device ushort4* wvec,
                                   device float* partials,
                                   ulong q_stride,
                                   uint q_start,
                                   uint q_end,
                                   uint l,
                                   ulong partial_base,
                                   ulong partial_row_stride) {
    float acc[TILE_ROWS];
    #pragma unroll
    for (uint t = 0u; t < TILE_ROWS; ++t) {
        acc[t] = 0.0f;
    }
    for (uint q = q_start + l; q < q_end; q += 32u) {
        const float4 w = bf16_splitk_unpack4(wvec[q]);
        #pragma unroll
        for (uint t = 0u; t < TILE_ROWS; ++t) {
            const float4 v = xvec0[ulong(t) * q_stride + ulong(q)];
            acc[t] = bf16_splitk_dot4(v, w, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TILE_ROWS; ++t) {
        const float s = simd_sum(acc[t]);
        if (l == 0u) {
            partials[partial_base + ulong(t) * partial_row_stride] = s;
        }
    }
}

kernel void bf16_matmul_splitk_partial(device const float* x [[buffer(0)]],        // [rows, in_features]
                                       device const ushort* weight [[buffer(1)]],  // [out_features, in_features]
                                       device float* partials [[buffer(2)]],       // [rows, out_features, k_splits]
                                       constant uint4& dims [[buffer(3)]],         // (rows, out_features, in_features, k_splits)
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint k_splits = dims.w;

    const uint sg = lane / 32u;
    const uint l = lane % 32u;
    const uint split = group.x;
    const uint n = group.y * 4u + sg;
    const uint r0 = group.z * 8u;
    if (n >= out_features || r0 >= rows || split >= k_splits || k_splits == 0u) {
        return;
    }

    const uint quads = in_features >> 2u;
    const uint q_per = (quads + k_splits - 1u) / k_splits;
    const uint q_start = split * q_per;
    const uint q_end = (q_start < quads) ? min(q_start + q_per, quads) : q_start;

    const device ushort4* wvec =
        reinterpret_cast<const device ushort4*>(weight + ulong(n) * ulong(in_features));
    const device float4* xvec0 =
        reinterpret_cast<const device float4*>(x + ulong(r0) * ulong(in_features));
    const ulong q_stride = ulong(quads);
    const ulong partial_row_stride = ulong(out_features) * ulong(k_splits);
    const ulong partial_base =
        (ulong(r0) * ulong(out_features) + ulong(n)) * ulong(k_splits) + ulong(split);
    const uint tile_rows = min(rows - r0, 8u);

    switch (tile_rows) {
        case 1u:
            bf16_splitk_accum_tile<1u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        case 2u:
            bf16_splitk_accum_tile<2u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        case 3u:
            bf16_splitk_accum_tile<3u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        case 4u:
            bf16_splitk_accum_tile<4u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        case 5u:
            bf16_splitk_accum_tile<5u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        case 6u:
            bf16_splitk_accum_tile<6u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        case 7u:
            bf16_splitk_accum_tile<7u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
        default:
            bf16_splitk_accum_tile<8u>(xvec0, wvec, partials, q_stride, q_start, q_end, l, partial_base, partial_row_stride);
            break;
    }
}

// Coalesced 1-simdgroup-per-output-element reduction over `[rows, out_features, k_splits]`.
// Grid: `(ceil_div(rows * out_features, 4), 1, 1)`, threadgroup: `(128, 1, 1)`.
kernel void bf16_matmul_splitk_reduce(device const float* partials [[buffer(0)]], // [rows, out_features, k_splits]
                                      device float* out [[buffer(1)]],            // [rows, out_stride]
                                      constant uint4& dims [[buffer(2)]],         // (rows, out_features, k_splits, out_stride)
                                      uint tg_idx [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort l [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint k_splits = dims.z;
    const uint out_stride = dims.w;
    const uint total = rows * out_features;
    const uint elem = tg_idx * 4u + uint(sg);
    if (elem >= total || out_features == 0u) {
        return;
    }

    const uint r = elem / out_features;
    const uint n = elem - r * out_features;
    const ulong base = ulong(elem) * ulong(k_splits);
    float acc = 0.0f;
    for (uint s = uint(l); s < k_splits; s += 32u) {
        acc += partials[base + ulong(s)];
    }
    const float sum = simd_sum(acc);
    if (l == 0u) {
        out[ulong(r) * ulong(out_stride) + ulong(n)] = sum;
    }
}
