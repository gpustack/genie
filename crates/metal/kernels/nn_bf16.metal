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

    const bool r0_ok = full_m || ((row_base + ar0 + 0u) < rows);
    const bool r1_ok = full_m || ((row_base + ar0 + 16u) < rows);
    const bool r2_ok = full_m || ((row_base + ar0 + 32u) < rows);
    const bool r3_ok = full_m || ((row_base + ar0 + 48u) < rows);
    if (!full_m) {
        if (!r0_ok) {
            *(threadgroup half4*)&act_tile[(ar0 + 0u) * BF16_MMA_BKP + ak] = half4(0.0h);
        }
        if (!r1_ok) {
            *(threadgroup half4*)&act_tile[(ar0 + 16u) * BF16_MMA_BKP + ak] = half4(0.0h);
        }
        if (!r2_ok) {
            *(threadgroup half4*)&act_tile[(ar0 + 32u) * BF16_MMA_BKP + ak] = half4(0.0h);
        }
        if (!r3_ok) {
            *(threadgroup half4*)&act_tile[(ar0 + 48u) * BF16_MMA_BKP + ak] = half4(0.0h);
        }
    }
    if (!valid_col) {
        threadgroup half* w_dst = w_tile + wk_base * BF16_MMA_BNP + wbi;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            w_dst[j * BF16_MMA_BNP] = half(0.0h);
        }
    }

    for (uint k_base = 0u; k_base < in_features; k_base += BF16_MMA_BK) {
        const bool k_full = (k_base + BF16_MMA_BK) <= in_features;
        if (vec_aligned && k_full) {
            const device float* x_ptr =
                x + ulong(row_base + ar0) * ulong(in_features) + ulong(k_base + ak);
            const ulong x_step = 16ul * ulong(in_features);
            if (full_m) {
                *(threadgroup half4*)&act_tile[(ar0 + 0u) * BF16_MMA_BKP + ak] =
                    half4(*(const device float4*)(x_ptr));
                *(threadgroup half4*)&act_tile[(ar0 + 16u) * BF16_MMA_BKP + ak] =
                    half4(*(const device float4*)(x_ptr + x_step));
                *(threadgroup half4*)&act_tile[(ar0 + 32u) * BF16_MMA_BKP + ak] =
                    half4(*(const device float4*)(x_ptr + 2ul * x_step));
                *(threadgroup half4*)&act_tile[(ar0 + 48u) * BF16_MMA_BKP + ak] =
                    half4(*(const device float4*)(x_ptr + 3ul * x_step));
            } else {
                if (r0_ok) {
                    *(threadgroup half4*)&act_tile[(ar0 + 0u) * BF16_MMA_BKP + ak] =
                        half4(*(const device float4*)(x_ptr));
                }
                if (r1_ok) {
                    *(threadgroup half4*)&act_tile[(ar0 + 16u) * BF16_MMA_BKP + ak] =
                        half4(*(const device float4*)(x_ptr + x_step));
                }
                if (r2_ok) {
                    *(threadgroup half4*)&act_tile[(ar0 + 32u) * BF16_MMA_BKP + ak] =
                        half4(*(const device float4*)(x_ptr + 2ul * x_step));
                }
                if (r3_ok) {
                    *(threadgroup half4*)&act_tile[(ar0 + 48u) * BF16_MMA_BKP + ak] =
                        half4(*(const device float4*)(x_ptr + 3ul * x_step));
                }
            }

            if (valid_col) {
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
                }
            }

            if (valid_col) {
                threadgroup half* w_dst = w_tile + wk_base * BF16_MMA_BNP + wbi;
                const device ushort* w_row = weight + ulong(wcol) * ulong(in_features);
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    const uint k = k_base + wk_base + j;
                    w_dst[j * BF16_MMA_BNP] =
                        (k < in_features) ? half(bf16_tile_to_f32(w_row[k])) : half(0.0h);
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

// ---------------------------------------------------------------------------
// Low-SRAM coalesced decode BF16 linear projection (`bf16_matmul_row{,_pair,_triple,_quad}`)
// ---------------------------------------------------------------------------
//
// Uses <= 16 B threadgroup SRAM (`threadgroup float shared_part[4]`) so Apple10
// sustains full 8 TGs/core (1024 threads/core) on single-token decode (`M = 1`),
// eliminating the dead 8 KiB TG SRAM cap of `dflash.metal::bf16_matmul`.
// - Wide path (`out_features > 512 || in_features < 256`, `groups_x = ceil(N / 8)`):
//   zero barriers, 4 simdgroups (128 threads), 2 output rows per simdgroup (8 rows/TG),
//   coalesced 16 B `uint4` loads (8 BF16 weights) sharing two L1 `float4` activations.
// - Narrow split-K path (`out_features <= 512 && in_features >= 256`, `groups_x = N`):
//   1 output row/TG with 4-way intra-TG split-K (`16 B` SRAM, 1 barrier) so standalone
//   `N in {128, 256, 512}` and fused `N = 1` scalar gate legs saturate GPU cores.

#define BF16_INLINE inline __attribute__((always_inline))

constant uint BF16_ROW_SIMDGROUPS = 4u;
constant uint BF16_ROW_SPLIT_MAX_OUT = 512u;

BF16_INLINE void bf16_row_unpack8(uint4 w, thread float4& lo, thread float4& hi) {
    lo = as_type<float4>(uint4(as_type<ushort4>(w.xy)) << 16u);
    hi = as_type<float4>(uint4(as_type<ushort4>(w.zw)) << 16u);
}

BF16_INLINE float4 bf16_row_unpack4(ushort4 w) {
    return as_type<float4>(uint4(w) << 16u);
}

BF16_INLINE float bf16_row_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

BF16_INLINE bool bf16_row_ptr_aligned16(const device void* ptr) {
    return (reinterpret_cast<ulong>(ptr) & 15ul) == 0ul;
}

BF16_INLINE bool bf16_row_ptr_aligned8(const device void* ptr) {
    return (reinterpret_cast<ulong>(ptr) & 7ul) == 0ul;
}

BF16_INLINE void bf16_matmul_row_impl(device const float* x,
                                      device const ushort* weight,
                                      device float* out,
                                      uint4 dims,
                                      uint2 group,
                                      uint2 grid_groups,
                                      uint2 tg_threads,
                                      uint lane,
                                      threadgroup float* shared_part) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint r = group.y;
    if (r >= rows || out_features == 0u || in_features == 0u) {
        return;
    }

    const uint sg = lane >> 5u;
    const uint l = lane & 31u;
    const uint n_sgs = max(tg_threads.x >> 5u, 1u);
    device const float* xb = x + ulong(r) * ulong(in_features);
    const ulong out_row = ulong(r) * ulong(out_stride);
    const bool x_aligned16 = bf16_row_ptr_aligned16(xb);

    // 1. Narrow 4-way intra-TG split-K on 1 output row per TG (`N <= 512 && K >= 256`).
    if (in_features >= 256u
        && n_sgs == BF16_ROW_SIMDGROUPS
        && grid_groups.x == out_features
        && out_features <= BF16_ROW_SPLIT_MAX_OUT) {
        const uint n = group.x;
        if (n >= out_features) {
            return;
        }
        device const ushort* wrow = weight + ulong(n) * ulong(in_features);
        float s;
        if ((in_features & 7u) == 0u && x_aligned16 && bf16_row_ptr_aligned16(wrow)) {
            const uint num_octs = in_features >> 3u;
            const device uint4* wv = reinterpret_cast<const device uint4*>(wrow);
            const device float4* xv = reinterpret_cast<const device float4*>(xb);
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            uint c_base = 0u;
            for (; c_base + 256u <= num_octs; c_base += 256u) {
                const uint c0 = c_base + lane;
                const uint c1 = c_base + 128u + lane;
                const uint4 w0 = wv[c0];
                const uint4 w1 = wv[c1];
                float4 w0_lo, w0_hi, w1_lo, w1_hi;
                bf16_row_unpack8(w0, w0_lo, w0_hi);
                bf16_row_unpack8(w1, w1_lo, w1_hi);
                acc0 = fma(xv[c0 * 2u], w0_lo, acc0);
                acc0 = fma(xv[c0 * 2u + 1u], w0_hi, acc0);
                acc1 = fma(xv[c1 * 2u], w1_lo, acc1);
                acc1 = fma(xv[c1 * 2u + 1u], w1_hi, acc1);
            }
            for (uint c = c_base + lane; c < num_octs; c += 128u) {
                float4 w0_lo, w0_hi;
                bf16_row_unpack8(wv[c], w0_lo, w0_hi);
                acc0 = fma(xv[c * 2u], w0_lo, acc0);
                acc0 = fma(xv[c * 2u + 1u], w0_hi, acc0);
            }
            s = simd_sum(bf16_row_hsum4(acc0 + acc1));
        } else if (x_aligned16 && bf16_row_ptr_aligned8(wrow)) {
            const uint quads = in_features >> 2u;
            const device ushort4* wv = reinterpret_cast<const device ushort4*>(wrow);
            const device float4* xv = reinterpret_cast<const device float4*>(xb);
            float4 acc = float4(0.0f);
            for (uint q = lane; q < quads; q += 128u) {
                acc = fma(xv[q], bf16_row_unpack4(wv[q]), acc);
            }
            float tail = 0.0f;
            for (uint k = (quads << 2u) + lane; k < in_features; k += 128u) {
                tail = fma(xb[k], bf16_tile_to_f32(wrow[k]), tail);
            }
            s = simd_sum(bf16_row_hsum4(acc) + tail);
        } else {
            float acc = 0.0f;
            for (uint k = lane; k < in_features; k += 128u) {
                acc = fma(xb[k], bf16_tile_to_f32(wrow[k]), acc);
            }
            s = simd_sum(acc);
        }
        if (l == 0u) {
            shared_part[sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            out[out_row + ulong(n)] =
                (shared_part[0] + shared_part[1]) + (shared_part[2] + shared_part[3]);
        }
        return;
    }

    // 2. Zero-barrier medium-width path: 4 output rows/TG (1 output row per simdgroup)
    // with 2x scoreboard-pipelined `uint4` K-unroll.
    if (n_sgs == BF16_ROW_SIMDGROUPS
        && out_features > 4u
        && grid_groups.x == ((out_features + 3u) >> 2u)) {
        const uint n = group.x * BF16_ROW_SIMDGROUPS + sg;
        if (n >= out_features) {
            return;
        }
        device const ushort* wrow = weight + ulong(n) * ulong(in_features);
        float sum;
        if ((in_features & 7u) == 0u && x_aligned16 && bf16_row_ptr_aligned16(wrow)) {
            const uint num_octs = in_features >> 3u;
            const device uint4* wv = reinterpret_cast<const device uint4*>(wrow);
            const device float4* xv = reinterpret_cast<const device float4*>(xb);
            float4 acc_a = float4(0.0f);
            float4 acc_b = float4(0.0f);
            uint c_base = 0u;
            for (; c_base + 64u <= num_octs; c_base += 64u) {
                const uint c0 = c_base + l;
                const uint c1 = c_base + 32u + l;
                const uint4 w0 = wv[c0];
                const uint4 w1 = wv[c1];
                const float4 x0_lo = xv[c0 * 2u];
                const float4 x0_hi = xv[c0 * 2u + 1u];
                const float4 x1_lo = xv[c1 * 2u];
                const float4 x1_hi = xv[c1 * 2u + 1u];
                float4 w0_lo, w0_hi, w1_lo, w1_hi;
                bf16_row_unpack8(w0, w0_lo, w0_hi);
                acc_a = fma(x0_lo, w0_lo, acc_a);
                acc_a = fma(x0_hi, w0_hi, acc_a);
                bf16_row_unpack8(w1, w1_lo, w1_hi);
                acc_b = fma(x1_lo, w1_lo, acc_b);
                acc_b = fma(x1_hi, w1_hi, acc_b);
            }
            for (uint c = c_base + l; c < num_octs; c += 32u) {
                const uint4 w0 = wv[c];
                const float4 x0_lo = xv[c * 2u];
                const float4 x0_hi = xv[c * 2u + 1u];
                float4 w0_lo, w0_hi;
                bf16_row_unpack8(w0, w0_lo, w0_hi);
                acc_a = fma(x0_lo, w0_lo, acc_a);
                acc_a = fma(x0_hi, w0_hi, acc_a);
            }
            sum = simd_sum(bf16_row_hsum4(acc_a + acc_b));
        } else if (x_aligned16 && bf16_row_ptr_aligned8(wrow)) {
            const uint quads = in_features >> 2u;
            const device ushort4* wv = reinterpret_cast<const device ushort4*>(wrow);
            const device float4* xv = reinterpret_cast<const device float4*>(xb);
            float4 acc = float4(0.0f);
            for (uint q = l; q < quads; q += 32u) {
                acc = fma(xv[q], bf16_row_unpack4(wv[q]), acc);
            }
            float tail = 0.0f;
            for (uint k = (quads << 2u) + l; k < in_features; k += 32u) {
                tail = fma(xb[k], bf16_tile_to_f32(wrow[k]), tail);
            }
            sum = simd_sum(bf16_row_hsum4(acc) + tail);
        } else {
            float acc = 0.0f;
            for (uint k = l; k < in_features; k += 32u) {
                acc = fma(xb[k], bf16_tile_to_f32(wrow[k]), acc);
            }
            sum = simd_sum(acc);
        }
        if (l == 0u) {
            out[out_row + ulong(n)] = sum;
        }
        return;
    }

    // 3. Zero-barrier wide path: 8 output rows/TG (2 output rows per simdgroup)
    // with 2x scoreboard-pipelined `uint4` K-unroll.
    const uint n0 = group.x * (BF16_ROW_SIMDGROUPS * 2u) + sg * 2u;
    if (n0 >= out_features) {
        return;
    }
    const uint n1 = n0 + 1u;
    device const ushort* wrow0 = weight + ulong(n0) * ulong(in_features);

    if (n1 < out_features) {
        device const ushort* wrow1 = weight + ulong(n1) * ulong(in_features);
        float sum0;
        float sum1;
        if ((in_features & 7u) == 0u && x_aligned16 && bf16_row_ptr_aligned16(wrow0)) {
            const uint num_octs = in_features >> 3u;
            const device uint4* wv0 = reinterpret_cast<const device uint4*>(wrow0);
            const device uint4* wv1 = reinterpret_cast<const device uint4*>(wrow1);
            const device float4* xv = reinterpret_cast<const device float4*>(xb);
            float4 acc0_a = float4(0.0f);
            float4 acc0_b = float4(0.0f);
            float4 acc1_a = float4(0.0f);
            float4 acc1_b = float4(0.0f);
            uint c_base = 0u;
            for (; c_base + 64u <= num_octs; c_base += 64u) {
                const uint c0 = c_base + l;
                const uint c1 = c_base + 32u + l;
                const uint4 w0a = wv0[c0];
                const uint4 w1a = wv1[c0];
                const uint4 w0b = wv0[c1];
                const uint4 w1b = wv1[c1];
                const float4 x0_lo = xv[c0 * 2u];
                const float4 x0_hi = xv[c0 * 2u + 1u];
                const float4 x1_lo = xv[c1 * 2u];
                const float4 x1_hi = xv[c1 * 2u + 1u];
                float4 w0a_lo, w0a_hi, w1a_lo, w1a_hi;
                bf16_row_unpack8(w0a, w0a_lo, w0a_hi);
                bf16_row_unpack8(w1a, w1a_lo, w1a_hi);
                acc0_a = fma(x0_lo, w0a_lo, acc0_a);
                acc0_a = fma(x0_hi, w0a_hi, acc0_a);
                acc1_a = fma(x0_lo, w1a_lo, acc1_a);
                acc1_a = fma(x0_hi, w1a_hi, acc1_a);
                float4 w0b_lo, w0b_hi, w1b_lo, w1b_hi;
                bf16_row_unpack8(w0b, w0b_lo, w0b_hi);
                bf16_row_unpack8(w1b, w1b_lo, w1b_hi);
                acc0_b = fma(x1_lo, w0b_lo, acc0_b);
                acc0_b = fma(x1_hi, w0b_hi, acc0_b);
                acc1_b = fma(x1_lo, w1b_lo, acc1_b);
                acc1_b = fma(x1_hi, w1b_hi, acc1_b);
            }
            for (uint c = c_base + l; c < num_octs; c += 32u) {
                const uint4 w0 = wv0[c];
                const uint4 w1 = wv1[c];
                const float4 x0 = xv[c * 2u];
                const float4 x1 = xv[c * 2u + 1u];
                float4 w0_lo, w0_hi, w1_lo, w1_hi;
                bf16_row_unpack8(w0, w0_lo, w0_hi);
                bf16_row_unpack8(w1, w1_lo, w1_hi);
                acc0_a = fma(x0, w0_lo, acc0_a);
                acc0_a = fma(x1, w0_hi, acc0_a);
                acc1_a = fma(x0, w1_lo, acc1_a);
                acc1_a = fma(x1, w1_hi, acc1_a);
            }
            sum0 = simd_sum(bf16_row_hsum4(acc0_a + acc0_b));
            sum1 = simd_sum(bf16_row_hsum4(acc1_a + acc1_b));
        } else if (x_aligned16 && bf16_row_ptr_aligned8(wrow0) && bf16_row_ptr_aligned8(wrow1)) {
            const uint quads = in_features >> 2u;
            const device ushort4* wv0 = reinterpret_cast<const device ushort4*>(wrow0);
            const device ushort4* wv1 = reinterpret_cast<const device ushort4*>(wrow1);
            const device float4* xv = reinterpret_cast<const device float4*>(xb);
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint q = l; q < quads; q += 32u) {
                const float4 xq = xv[q];
                acc0 = fma(xq, bf16_row_unpack4(wv0[q]), acc0);
                acc1 = fma(xq, bf16_row_unpack4(wv1[q]), acc1);
            }
            float tail0 = 0.0f;
            float tail1 = 0.0f;
            for (uint k = (quads << 2u) + l; k < in_features; k += 32u) {
                const float xk = xb[k];
                tail0 = fma(xk, bf16_tile_to_f32(wrow0[k]), tail0);
                tail1 = fma(xk, bf16_tile_to_f32(wrow1[k]), tail1);
            }
            sum0 = simd_sum(bf16_row_hsum4(acc0) + tail0);
            sum1 = simd_sum(bf16_row_hsum4(acc1) + tail1);
        } else {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint k = l; k < in_features; k += 32u) {
                const float xk = xb[k];
                acc0 = fma(xk, bf16_tile_to_f32(wrow0[k]), acc0);
                acc1 = fma(xk, bf16_tile_to_f32(wrow1[k]), acc1);
            }
            sum0 = simd_sum(acc0);
            sum1 = simd_sum(acc1);
        }
        if (l == 0u) {
            out[out_row + ulong(n0)] = sum0;
            out[out_row + ulong(n1)] = sum1;
        }
        return;
    }

    float sum0;
    if ((in_features & 7u) == 0u && x_aligned16 && bf16_row_ptr_aligned16(wrow0)) {
        const uint num_octs = in_features >> 3u;
        const device uint4* wv0 = reinterpret_cast<const device uint4*>(wrow0);
        const device float4* xv = reinterpret_cast<const device float4*>(xb);
        float4 acc0 = float4(0.0f);
        for (uint c = l; c < num_octs; c += 32u) {
            float4 w0_lo, w0_hi;
            bf16_row_unpack8(wv0[c], w0_lo, w0_hi);
            acc0 = fma(xv[c * 2u], w0_lo, acc0);
            acc0 = fma(xv[c * 2u + 1u], w0_hi, acc0);
        }
        sum0 = simd_sum(bf16_row_hsum4(acc0));
    } else if (x_aligned16 && bf16_row_ptr_aligned8(wrow0)) {
        const uint quads = in_features >> 2u;
        const device ushort4* wv0 = reinterpret_cast<const device ushort4*>(wrow0);
        const device float4* xv = reinterpret_cast<const device float4*>(xb);
        float4 acc0 = float4(0.0f);
        for (uint q = l; q < quads; q += 32u) {
            acc0 = fma(xv[q], bf16_row_unpack4(wv0[q]), acc0);
        }
        float tail0 = 0.0f;
        for (uint k = (quads << 2u) + l; k < in_features; k += 32u) {
            tail0 = fma(xb[k], bf16_tile_to_f32(wrow0[k]), tail0);
        }
        sum0 = simd_sum(bf16_row_hsum4(acc0) + tail0);
    } else {
        float acc0 = 0.0f;
        for (uint k = l; k < in_features; k += 32u) {
            acc0 = fma(xb[k], bf16_tile_to_f32(wrow0[k]), acc0);
        }
        sum0 = simd_sum(acc0);
    }
    if (l == 0u) {
        out[out_row + ulong(n0)] = sum0;
    }
}

kernel void bf16_matmul_row(device const float* x [[buffer(0)]],       // [rows, in]
                            device const ushort* weight [[buffer(1)]], // [out, in] bf16
                            device float* out [[buffer(2)]],           // [rows, out_stride]
                            constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid_groups [[threadgroups_per_grid]],
                            uint2 tg_threads [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[BF16_ROW_SIMDGROUPS];
    bf16_matmul_row_impl(
        x, weight, out, dims, group, grid_groups, tg_threads, lane, shared_part
    );
}

struct Bf16MultiProj2Params {
    uint rows;
    uint in_features;
    uint out0;
    uint out1;
    uint g0;
    uint g1;
    uint pad0;
    uint pad1;
};

struct Bf16MultiProj3Params {
    uint rows;
    uint in_features;
    uint out0;
    uint out1;
    uint out2;
    uint g0;
    uint g1;
    uint g2;
};

struct Bf16MultiProj4Params {
    uint rows;
    uint in_features;
    uint out0;
    uint out1;
    uint out2;
    uint out3;
    uint g0;
    uint g1;
    uint g2;
    uint g3;
    uint pad0;
    uint pad1;
};

kernel void bf16_matmul_row_pair(device const float* x [[buffer(0)]],
                                 device const ushort* w0 [[buffer(1)]],
                                 device float* o0 [[buffer(2)]],
                                 device const ushort* w1 [[buffer(3)]],
                                 device float* o1 [[buffer(4)]],
                                 constant Bf16MultiProj2Params& params [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint2 grid_groups [[threadgroups_per_grid]],
                                 uint2 tg_threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    uint local_gx = group.x;
    uint local_groups_x;
    uint out_features;
    device const ushort* weight;
    device float* out;
    if (local_gx < params.g0) {
        weight = w0;
        out = o0;
        out_features = params.out0;
        local_groups_x = params.g0;
    } else {
        local_gx -= params.g0;
        if (local_gx >= params.g1) {
            return;
        }
        weight = w1;
        out = o1;
        out_features = params.out1;
        local_groups_x = params.g1;
    }
    threadgroup float shared_part[BF16_ROW_SIMDGROUPS];
    bf16_matmul_row_impl(
        x,
        weight,
        out,
        uint4(params.rows, out_features, params.in_features, out_features),
        uint2(local_gx, group.y),
        uint2(local_groups_x, grid_groups.y),
        tg_threads,
        lane,
        shared_part
    );
}

kernel void bf16_matmul_row_triple(device const float* x [[buffer(0)]],
                                   device const ushort* w0 [[buffer(1)]],
                                   device float* o0 [[buffer(2)]],
                                   device const ushort* w1 [[buffer(3)]],
                                   device float* o1 [[buffer(4)]],
                                   device const ushort* w2 [[buffer(5)]],
                                   device float* o2 [[buffer(6)]],
                                   constant Bf16MultiProj3Params& params [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint2 grid_groups [[threadgroups_per_grid]],
                                   uint2 tg_threads [[threads_per_threadgroup]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    uint local_gx = group.x;
    uint local_groups_x;
    uint out_features;
    device const ushort* weight;
    device float* out;
    const uint g01 = params.g0 + params.g1;
    if (local_gx < params.g0) {
        weight = w0;
        out = o0;
        out_features = params.out0;
        local_groups_x = params.g0;
    } else if (local_gx < g01) {
        local_gx -= params.g0;
        weight = w1;
        out = o1;
        out_features = params.out1;
        local_groups_x = params.g1;
    } else {
        local_gx -= g01;
        if (local_gx >= params.g2) {
            return;
        }
        weight = w2;
        out = o2;
        out_features = params.out2;
        local_groups_x = params.g2;
    }
    threadgroup float shared_part[BF16_ROW_SIMDGROUPS];
    bf16_matmul_row_impl(
        x,
        weight,
        out,
        uint4(params.rows, out_features, params.in_features, out_features),
        uint2(local_gx, group.y),
        uint2(local_groups_x, grid_groups.y),
        tg_threads,
        lane,
        shared_part
    );
}

kernel void bf16_matmul_row_quad(device const float* x [[buffer(0)]],
                                 device const ushort* w0 [[buffer(1)]],
                                 device float* o0 [[buffer(2)]],
                                 device const ushort* w1 [[buffer(3)]],
                                 device float* o1 [[buffer(4)]],
                                 device const ushort* w2 [[buffer(5)]],
                                 device float* o2 [[buffer(6)]],
                                 device const ushort* w3 [[buffer(7)]],
                                 device float* o3 [[buffer(8)]],
                                 constant Bf16MultiProj4Params& params [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint2 grid_groups [[threadgroups_per_grid]],
                                 uint2 tg_threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    uint local_gx = group.x;
    uint local_groups_x;
    uint out_features;
    device const ushort* weight;
    device float* out;
    const uint g01 = params.g0 + params.g1;
    const uint g012 = g01 + params.g2;
    if (local_gx < params.g0) {
        weight = w0;
        out = o0;
        out_features = params.out0;
        local_groups_x = params.g0;
    } else if (local_gx < g01) {
        local_gx -= params.g0;
        weight = w1;
        out = o1;
        out_features = params.out1;
        local_groups_x = params.g1;
    } else if (local_gx < g012) {
        local_gx -= g01;
        weight = w2;
        out = o2;
        out_features = params.out2;
        local_groups_x = params.g2;
    } else {
        local_gx -= g012;
        if (local_gx >= params.g3) {
            return;
        }
        weight = w3;
        out = o3;
        out_features = params.out3;
        local_groups_x = params.g3;
    }
    threadgroup float shared_part[BF16_ROW_SIMDGROUPS];
    bf16_matmul_row_impl(
        x,
        weight,
        out,
        uint4(params.rows, out_features, params.in_features, out_features),
        uint2(local_gx, group.y),
        uint2(local_groups_x, grid_groups.y),
        tg_threads,
        lane,
        shared_part
    );
}
