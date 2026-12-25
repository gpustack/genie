#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// The half-operand affine 4-bit matmul (Apple8 prefill family)
// ---------------------------------------------------------------------------
//
// Direct-lane-load `simdgroup_matrix` schedule for Apple8 prefill projections:
// - `MMA_HALF_BK = 32` stages `[64, 40]` activations (`5.0 KiB`) and `[32, 72]`
//   transposed weights (`4.5 KiB`) in `9.5 KiB` total threadgroup SRAM, staying
//   strictly below the `10.6 KiB` threshold so Apple8 (32 KiB SRAM/core) fits
//   3 concurrent threadgroups (`12` simdgroups) per GPU core.
// - An outer 64-input Q4 group loop loads bf16 `scale` and `bias` once per
//   two `BK = 32` sub-tiles, while register software-pipelining issues the next
//   sub-tile's global `x` / `x_half` and `packed` loads (plus next group's
//   `scale`/`bias`) immediately after barrier 1 so DRAM/SLC latency overlaps
//   with all 64 HMMA instructions of the active sub-tile.
// - Inside each `BK = 32` sub-tile, 2-step ping-pong fragment buffers
//   (`ma0/ma1`, `mb0/mb1`) prefetch the next 8-input step's aligned `uint`
//   (`half2`) threadgroup loads across the 16 HMMA ops of the current step.
// - Each lane owns one column (`lane % BN`) and unpacks nibbles in packed
//   `half2` arithmetic via IEEE-754 binary16 exponent injection (`0x6400` =
//   `1024.0h`, `0x5400` = `64.0h`) + `half2` FMA, writing column-contiguously
//   into `w_tile`.
// - 2D tile-group swizzling (`MMA_HALF_SWIZZLE_M = 16`) groups up to 16 M-tiles
//   (`1024` rows) onto the same column tile simultaneously so concurrent
//   threadgroups share Q4 weights in L2/SLC across the prefill chunk.
// - `mma_f32_to_f16` + `q4_matmul_mma_half_wide` (`wide_gemm`) converts the
//   `[rows, in]` activation block to FP16 once per shared input in device
//   memory (`scratch.half_activation`), halving activation cache footprint and
//   memory bandwidth across all `N / 64` column tiles.

#ifndef NN_HALF_THREADS
#define NN_HALF_THREADS 128
#endif
#ifndef NN_HALF_COLS
#define NN_HALF_COLS 64
#endif
#ifndef NN_HALF_ROWS
#define NN_HALF_ROWS 64
#endif

#if NN_HALF_THREADS == 128 && NN_HALF_COLS == 64 && NN_HALF_ROWS == 32
#define NN_HALF_SG_COLS 2
#define NN_HALF_SG_ROWS 2
#elif NN_HALF_THREADS == 128 && NN_HALF_COLS == 32 && NN_HALF_ROWS == 32
#define NN_HALF_SG_COLS 2
#define NN_HALF_SG_ROWS 2
#elif NN_HALF_THREADS == 128 && NN_HALF_COLS == 128 && NN_HALF_ROWS == 32
#define NN_HALF_SG_COLS 2
#define NN_HALF_SG_ROWS 2
#elif NN_HALF_THREADS == 128 && NN_HALF_COLS == 64 && NN_HALF_ROWS == 64
#define NN_HALF_SG_COLS 2
#define NN_HALF_SG_ROWS 2
#elif NN_HALF_THREADS == 128 && NN_HALF_COLS == 64 && NN_HALF_ROWS == 16
#define NN_HALF_SG_COLS 2
#define NN_HALF_SG_ROWS 2
#elif NN_HALF_THREADS == 64 && NN_HALF_COLS == 64 && NN_HALF_ROWS == 32
#define NN_HALF_SG_COLS 2
#define NN_HALF_SG_ROWS 1
#elif NN_HALF_THREADS == 256 && NN_HALF_COLS == 64 && NN_HALF_ROWS == 32
#define NN_HALF_SG_COLS 4
#define NN_HALF_SG_ROWS 2
#elif NN_HALF_THREADS == 256 && NN_HALF_COLS == 128 && NN_HALF_ROWS == 32
#define NN_HALF_SG_COLS 4
#define NN_HALF_SG_ROWS 2
#else
#error "this tile shape is outside the committed tuning matrix"
#endif

#if ((NN_HALF_COLS / (8 * NN_HALF_SG_COLS)) * (8 * NN_HALF_SG_COLS)) != NN_HALF_COLS
#error "the simdgroups' column split does not cover the tile in whole eight-by-eight matrices"
#endif
#if ((NN_HALF_ROWS / (8 * NN_HALF_SG_ROWS)) * (8 * NN_HALF_SG_ROWS)) != NN_HALF_ROWS
#error "the simdgroups' row split does not cover the tile in whole eight-by-eight matrices"
#endif
#if ((NN_HALF_COLS * 16) % NN_HALF_THREADS) != 0
#error "the weight staging's byte run cannot cover the 32-input tile with every lane active"
#endif
#if (NN_HALF_THREADS % NN_HALF_COLS) != 0
#error "the threadgroup must cover whole multiples of NN_HALF_COLS lanes"
#endif

#define MMA_HALF_INLINE inline __attribute__((always_inline))

constant uint MMA_HALF_THREADS = NN_HALF_THREADS;
constant uint MMA_HALF_BM = NN_HALF_ROWS;
constant uint MMA_HALF_BN = NN_HALF_COLS;
constant uint MMA_HALF_BK = 32;
constant uint MMA_HALF_BKP = MMA_HALF_BK + 8;
constant uint MMA_HALF_BNP = MMA_HALF_BN + 8;
constant uint MMA_HALF_WN = NN_HALF_SG_COLS;
constant uint MMA_HALF_WM = NN_HALF_SG_ROWS;
constant uint MMA_HALF_TM = (MMA_HALF_BM / (8 * MMA_HALF_WM));
constant uint MMA_HALF_TN = (MMA_HALF_BN / (8 * MMA_HALF_WN));
constant uint MMA_HALF_BCP = MMA_HALF_BK / 2;
constant uint MMA_HALF_WBYTES = (MMA_HALF_BN * MMA_HALF_BCP) / MMA_HALF_THREADS;
constant uint MMA_HALF_SWIZZLE_M = 16;

MMA_HALF_INLINE float mma_half_bf16_to_f32(ushort bits) {
    uint32_t upper = uint32_t(bits) << 16;
    return as_type<float>(upper);
}

/// Unpack 8 affine 4-bit nibbles from `word` using IEEE-754 binary16 exponent
/// injection (`0x6400` = 1024.0h for low nibbles, `0x5400` = 64.0h for high
/// nibbles) and `half2` FMA, storing down a transposed `[BK, BNP]` column.
MMA_HALF_INLINE void mma_half_unpack_word_transposed(uint word,
                                                     half2 hs,
                                                     half2 hb,
                                                     threadgroup half* dst,
                                                     uint stride) {
    uint w_hi = word >> 8;
    half2 n04 = as_type<half2>((word & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n15 = as_type<half2>((word & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    half2 n26 = as_type<half2>((w_hi & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n37 = as_type<half2>((w_hi & 0x00f000f0u) | 0x54005400u) - half2(64.0h);

    half2 d04 = fma(n04, hs, hb);
    half2 d15 = fma(n15, hs, hb);
    half2 d26 = fma(n26, hs, hb);
    half2 d37 = fma(n37, hs, hb);

    dst[0 * stride] = d04.x;
    dst[1 * stride] = d15.x;
    dst[2 * stride] = d26.x;
    dst[3 * stride] = d37.x;
    dst[4 * stride] = d04.y;
    dst[5 * stride] = d15.y;
    dst[6 * stride] = d26.y;
    dst[7 * stride] = d37.y;
}

/// Bijective 2D tile-group swizzle so up to `swizzle_m` row tiles execute
/// concurrently on the same column tile, keeping Q4 weights hot in L2/SLC.
MMA_HALF_INLINE uint2 mma_half_swizzle_tile(uint2 grid_xy,
                                            uint grid_cols,
                                            uint grid_rows,
                                            uint swizzle_m) {
    uint row_group_base = (grid_xy.y / swizzle_m) * swizzle_m;
    uint group_m = min(swizzle_m, grid_rows - row_group_base);
    uint local_id = (grid_xy.y - row_group_base) * grid_cols + grid_xy.x;
    uint col_tile = local_id / group_m;
    uint row_tile = row_group_base + (local_id % group_m);
    return uint2(col_tile, row_tile);
}

MMA_HALF_INLINE void mma_half_hmma_step_4x4(thread simdgroup_matrix<float, 8, 8>* acc,
                                            thread const simdgroup_half8x8* ma,
                                            thread const simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
        #pragma unroll
        for (uint n = 0; n < 4u; ++n) {
            uint n_serp = (m % 2u) ? (3u - n) : n;
            simdgroup_multiply_accumulate(
                acc[m * 4u + n_serp], ma[m], mb[n_serp], acc[m * 4u + n_serp]
            );
        }
    }
}

MMA_HALF_INLINE void mma_half_load_frag_4x4(const threadgroup half* act_tile,
                                            const threadgroup half* w_tile,
                                            uint as_off,
                                            uint bs_off,
                                            uint bkp,
                                            thread simdgroup_half8x8* ma,
                                            thread simdgroup_half8x8* mb) {
    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
        reinterpret_cast<thread uint&>(ma[m].thread_elements()) =
            *(threadgroup const uint*)&act_tile[as_off + m * 16u * bkp];
    }
    #pragma unroll
    for (uint n = 0; n < 4u; ++n) {
        reinterpret_cast<thread uint&>(mb[n].thread_elements()) =
            *(threadgroup const uint*)&w_tile[bs_off + n * 16u];
    }
}

/// Fold one `BK = 32` sub-tile (`4` steps of `8`) for the `64x64` 4-simdgroup
/// geometry using 2-step ping-pong fragment registers to hide TG SRAM latency.
MMA_HALF_INLINE void mma_half_fold_subtile_64x64(const threadgroup half* act_tile,
                                                 const threadgroup half* w_tile,
                                                 uint as_base,
                                                 uint bs_base,
                                                 uint bkp,
                                                 uint bnp,
                                                 thread simdgroup_matrix<float, 8, 8>* acc) {
    simdgroup_half8x8 ma0[4], mb0[4];
    simdgroup_half8x8 ma1[4], mb1[4];
    mma_half_load_frag_4x4(act_tile, w_tile, as_base, bs_base, bkp, ma0, mb0);
    mma_half_load_frag_4x4(act_tile, w_tile, as_base + 8u, bs_base + 8u * bnp, bkp, ma1, mb1);
    mma_half_hmma_step_4x4(acc, ma0, mb0);
    mma_half_load_frag_4x4(act_tile, w_tile, as_base + 16u, bs_base + 16u * bnp, bkp, ma0, mb0);
    mma_half_hmma_step_4x4(acc, ma1, mb1);
    mma_half_load_frag_4x4(act_tile, w_tile, as_base + 24u, bs_base + 24u * bnp, bkp, ma1, mb1);
    mma_half_hmma_step_4x4(acc, ma0, mb0);
    mma_half_hmma_step_4x4(acc, ma1, mb1);
}

kernel void q4_matmul_mma_half(device const float* x [[buffer(0)]],       // [rows, in]
                               device const uint* packed [[buffer(1)]],   // [out, in / 8]
                               device const ushort* scales [[buffer(2)]], // [out, in / 64]
                               device const ushort* biases [[buffer(3)]], // [out, in / 64]
                               device float* out [[buffer(4)]],           // [rows, out]
                               constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                               uint3 grid [[threadgroup_position_in_grid]],
                               uint3 tid [[thread_position_in_threadgroup]],
                               uint sgi [[simdgroup_index_in_threadgroup]],
                               uint slid [[thread_index_in_simdgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint lane = tid.x;
    uint sg = sgi;

    uint grid_cols = (out_features + MMA_HALF_BN - 1u) / MMA_HALF_BN;
    uint grid_rows = (rows + MMA_HALF_BM - 1u) / MMA_HALF_BM;
    uint2 swizzled = mma_half_swizzle_tile(grid.xy, grid_cols, grid_rows, MMA_HALF_SWIZZLE_M);
    uint col_base = swizzled.x * MMA_HALF_BN;
    uint row_base = swizzled.y * MMA_HALF_BM;

    bool full_m = row_base + MMA_HALF_BM <= rows;
    bool full_n = col_base + MMA_HALF_BN <= out_features;

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sg / MMA_HALF_WN);
    short tn = 8 * short(sg % MMA_HALF_WN);

    uint as_base = uint(tm + fm) * MMA_HALF_BKP + uint(fn);
    uint bs_base = uint(fm) * MMA_HALF_BNP + uint(tn + fn);

    alignas(16) threadgroup half act_tile[MMA_HALF_BM * MMA_HALF_BKP];
    alignas(16) threadgroup half w_tile[MMA_HALF_BK * MMA_HALF_BNP];

    uint wbi = lane % MMA_HALF_BN;
    uint wbj = (lane / MMA_HALF_BN) * MMA_HALF_WBYTES;
    uint wk_base = wbj * 2u;
    threadgroup half* wdst = w_tile + wk_base * MMA_HALF_BNP + wbi;
    const device uchar* wsrc = (const device uchar*)packed;

    uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    ulong row_bytes = ulong(weight_in / 8u) * 4ul;
    ulong groups_per_row = ulong(weight_in / 64u);
    uint wcol = col_base + wbi;
    bool valid_col = full_n || (wcol < out_features);

    simdgroup_matrix<float, 8, 8> acc[MMA_HALF_TM * MMA_HALF_TN];
    #pragma unroll
    for (uint i = 0; i < MMA_HALF_TM * MMA_HALF_TN; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

#if NN_HALF_THREADS == 128 && NN_HALF_COLS == 64 && NN_HALF_ROWS == 64
    uint ar0 = lane / 8u;        // 0..15
    uint ak = (lane % 8u) * 4u;  // 0..28
    uint num_groups = in_features / 64u;

    threadgroup half4* act_dst0 = (threadgroup half4*)&act_tile[(ar0 + 0u) * MMA_HALF_BKP + ak];
    threadgroup half4* act_dst1 = (threadgroup half4*)&act_tile[(ar0 + 16u) * MMA_HALF_BKP + ak];
    threadgroup half4* act_dst2 = (threadgroup half4*)&act_tile[(ar0 + 32u) * MMA_HALF_BKP + ak];
    threadgroup half4* act_dst3 = (threadgroup half4*)&act_tile[(ar0 + 48u) * MMA_HALF_BKP + ak];

    if (full_m && full_n && num_groups > 0u) {
        const device float* x_r0 = x + ulong(row_base + ar0 + 0u) * ulong(in_features) + ulong(ak);
        const device float* x_r1 = x_r0 + 16ul * ulong(in_features);
        const device float* x_r2 = x_r0 + 32ul * ulong(in_features);
        const device float* x_r3 = x_r0 + 48ul * ulong(in_features);
        const device uchar* w_ptr = wsrc + ulong(wcol) * row_bytes + ulong(wbj);
        const device ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        const device ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        ushort next_s = s_ptr[0];
        ushort next_b = b_ptr[0];
        float4 next_a0 = *(const device float4*)x_r0;
        float4 next_a1 = *(const device float4*)x_r1;
        float4 next_a2 = *(const device float4*)x_r2;
        float4 next_a3 = *(const device float4*)x_r3;
        uint2 next_wp = *(const device uint2*)w_ptr;

        for (uint g = 0u; g + 1u < num_groups; ++g) {
            half2 hs = half2(half(mma_half_bf16_to_f32(next_s)));
            half2 hb = half2(half(mma_half_bf16_to_f32(next_b)));

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            mma_half_unpack_word_transposed(next_wp.x, hs, hb, wdst, MMA_HALF_BNP);
            mma_half_unpack_word_transposed(
                next_wp.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);

            next_a0 = *(const device float4*)(x_r0 + 32u);
            next_a1 = *(const device float4*)(x_r1 + 32u);
            next_a2 = *(const device float4*)(x_r2 + 32u);
            next_a3 = *(const device float4*)(x_r3 + 32u);
            next_wp = *(const device uint2*)(w_ptr + 16u);
            next_s = s_ptr[g + 1u];
            next_b = b_ptr[g + 1u];

            mma_half_fold_subtile_64x64(
                act_tile, w_tile, as_base, bs_base, MMA_HALF_BKP, MMA_HALF_BNP, acc
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *act_dst0 = half4(next_a0);
            *act_dst1 = half4(next_a1);
            *act_dst2 = half4(next_a2);
            *act_dst3 = half4(next_a3);
            mma_half_unpack_word_transposed(next_wp.x, hs, hb, wdst, MMA_HALF_BNP);
            mma_half_unpack_word_transposed(
                next_wp.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 32u;
            next_a0 = *(const device float4*)x_r0;
            next_a1 = *(const device float4*)x_r1;
            next_a2 = *(const device float4*)x_r2;
            next_a3 = *(const device float4*)x_r3;
            next_wp = *(const device uint2*)w_ptr;

            mma_half_fold_subtile_64x64(
                act_tile, w_tile, as_base, bs_base, MMA_HALF_BKP, MMA_HALF_BNP, acc
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        half2 hs = half2(half(mma_half_bf16_to_f32(next_s)));
        half2 hb = half2(half(mma_half_bf16_to_f32(next_b)));
        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        mma_half_unpack_word_transposed(next_wp.x, hs, hb, wdst, MMA_HALF_BNP);
        mma_half_unpack_word_transposed(
            next_wp.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        next_a0 = *(const device float4*)(x_r0 + 32u);
        next_a1 = *(const device float4*)(x_r1 + 32u);
        next_a2 = *(const device float4*)(x_r2 + 32u);
        next_a3 = *(const device float4*)(x_r3 + 32u);
        next_wp = *(const device uint2*)(w_ptr + 16u);

        mma_half_fold_subtile_64x64(
            act_tile, w_tile, as_base, bs_base, MMA_HALF_BKP, MMA_HALF_BNP, acc
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        *act_dst0 = half4(next_a0);
        *act_dst1 = half4(next_a1);
        *act_dst2 = half4(next_a2);
        *act_dst3 = half4(next_a3);
        mma_half_unpack_word_transposed(next_wp.x, hs, hb, wdst, MMA_HALF_BNP);
        mma_half_unpack_word_transposed(
            next_wp.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mma_half_fold_subtile_64x64(
            act_tile, w_tile, as_base, bs_base, MMA_HALF_BKP, MMA_HALF_BNP, acc
        );
    } else if (num_groups > 0u) {
        bool r0_ok = (row_base + ar0 + 0u) < rows;
        bool r1_ok = (row_base + ar0 + 16u) < rows;
        bool r2_ok = (row_base + ar0 + 32u) < rows;
        bool r3_ok = (row_base + ar0 + 48u) < rows;
        if (!valid_col) {
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                wdst[k * MMA_HALF_BNP] = half(0.0h);
            }
        }
        const device float* x_r0 = x + ulong(row_base + ar0 + 0u) * ulong(in_features) + ulong(ak);
        const device float* x_r1 = x_r0 + 16ul * ulong(in_features);
        const device float* x_r2 = x_r0 + 32ul * ulong(in_features);
        const device float* x_r3 = x_r0 + 48ul * ulong(in_features);
        const device uchar* w_ptr = wsrc + ulong(wcol) * row_bytes + ulong(wbj);
        const device ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        const device ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        for (uint g = 0u; g < num_groups; ++g) {
            half2 hs = valid_col ? half2(half(mma_half_bf16_to_f32(s_ptr[g]))) : half2(0.0h);
            half2 hb = valid_col ? half2(half(mma_half_bf16_to_f32(b_ptr[g]))) : half2(0.0h);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                *act_dst0 = r0_ok ? half4(*(const device float4*)(x_r0 + k_off)) : half4(0.0h);
                *act_dst1 = r1_ok ? half4(*(const device float4*)(x_r1 + k_off)) : half4(0.0h);
                *act_dst2 = r2_ok ? half4(*(const device float4*)(x_r2 + k_off)) : half4(0.0h);
                *act_dst3 = r3_ok ? half4(*(const device float4*)(x_r3 + k_off)) : half4(0.0h);

                if (valid_col) {
                    uint2 pair = *(const device uint2*)(w_ptr + sub * 16u);
                    mma_half_unpack_word_transposed(pair.x, hs, hb, wdst, MMA_HALF_BNP);
                    mma_half_unpack_word_transposed(
                        pair.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                mma_half_fold_subtile_64x64(
                    act_tile, w_tile, as_base, bs_base, MMA_HALF_BKP, MMA_HALF_BNP, acc
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_r0 += 64u;
            x_r1 += 64u;
            x_r2 += 64u;
            x_r3 += 64u;
            w_ptr += 32u;
        }
    }
#else
    for (uint chunk = 0; chunk < in_features; chunk += MMA_HALF_BK) {
        if (full_m) {
            #pragma unroll
            for (uint i = lane; i < MMA_HALF_BM * (MMA_HALF_BK / 4u); i += MMA_HALF_THREADS) {
                uint r = i / (MMA_HALF_BK / 4u);
                uint k = (i % (MMA_HALF_BK / 4u)) * 4u;
                float4 value = *(const device float4*)(
                    x + ulong(row_base + r) * ulong(in_features) + ulong(chunk + k)
                );
                *(threadgroup half4*)&act_tile[r * MMA_HALF_BKP + k] = half4(value);
            }
        } else {
            for (uint i = lane; i < MMA_HALF_BM * (MMA_HALF_BK / 4u); i += MMA_HALF_THREADS) {
                uint r = i / (MMA_HALF_BK / 4u);
                uint k = (i % (MMA_HALF_BK / 4u)) * 4u;
                uint row = row_base + r;
                float4 value = (row < rows)
                    ? *(const device float4*)(
                          x + ulong(row) * ulong(in_features) + ulong(chunk + k)
                      )
                    : float4(0.0f);
                *(threadgroup half4*)&act_tile[r * MMA_HALF_BKP + k] = half4(value);
            }
        }

        if (valid_col) {
            ulong sb_idx = ulong(wcol) * groups_per_row + ulong(chunk / 64u);
            half2 hs = half2(half(mma_half_bf16_to_f32(scales[sb_idx])));
            half2 hb = half2(half(mma_half_bf16_to_f32(biases[sb_idx])));
            const device uchar* src = wsrc + ulong(wcol) * row_bytes + ulong(chunk / 2u + wbj);
            if (MMA_HALF_WBYTES == 4u) {
                uint word = *(const device uint*)src;
                mma_half_unpack_word_transposed(word, hs, hb, wdst, MMA_HALF_BNP);
            } else if (MMA_HALF_WBYTES == 8u) {
                uint2 pair = *(const device uint2*)src;
                mma_half_unpack_word_transposed(pair.x, hs, hb, wdst, MMA_HALF_BNP);
                mma_half_unpack_word_transposed(
                    pair.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
                );
            } else if (MMA_HALF_WBYTES == 16u) {
                uint4 quad = *(const device uint4*)src;
                mma_half_unpack_word_transposed(quad.x, hs, hb, wdst, MMA_HALF_BNP);
                mma_half_unpack_word_transposed(
                    quad.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    quad.z, hs, hb, wdst + 16u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    quad.w, hs, hb, wdst + 24u * MMA_HALF_BNP, MMA_HALF_BNP
                );
            } else {
                const device uint4* src4 = (const device uint4*)src;
                uint4 q0 = src4[0];
                uint4 q1 = src4[1];
                mma_half_unpack_word_transposed(q0.x, hs, hb, wdst, MMA_HALF_BNP);
                mma_half_unpack_word_transposed(
                    q0.y, hs, hb, wdst + 8u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    q0.z, hs, hb, wdst + 16u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    q0.w, hs, hb, wdst + 24u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    q1.x, hs, hb, wdst + 32u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    q1.y, hs, hb, wdst + 40u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    q1.z, hs, hb, wdst + 48u * MMA_HALF_BNP, MMA_HALF_BNP
                );
                mma_half_unpack_word_transposed(
                    q1.w, hs, hb, wdst + 56u * MMA_HALF_BNP, MMA_HALF_BNP
                );
            }
        } else {
            #pragma unroll
            for (uint k = 0; k < MMA_HALF_WBYTES * 2u; ++k) {
                wdst[k * MMA_HALF_BNP] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint as_step = as_base;
        uint bs_step = bs_base;
        #pragma unroll
        for (uint step = 0; step < MMA_HALF_BK; step += 8u) {
            simdgroup_half8x8 ma[MMA_HALF_TM];
            simdgroup_half8x8 mb[MMA_HALF_TN];
            #pragma unroll
            for (uint m = 0; m < MMA_HALF_TM; ++m) {
                uint at = as_step + m * (8u * MMA_HALF_WM) * MMA_HALF_BKP;
                reinterpret_cast<thread uint&>(ma[m].thread_elements()) =
                    *(threadgroup const uint*)&act_tile[at];
            }
            #pragma unroll
            for (uint n = 0; n < MMA_HALF_TN; ++n) {
                uint bt = bs_step + n * (8u * MMA_HALF_WN);
                reinterpret_cast<thread uint&>(mb[n].thread_elements()) =
                    *(threadgroup const uint*)&w_tile[bt];
            }
            #pragma unroll
            for (uint m = 0; m < MMA_HALF_TM; ++m) {
                #pragma unroll
                for (uint n = 0; n < MMA_HALF_TN; ++n) {
                    uint n_serp = (m % 2u) ? (MMA_HALF_TN - 1u - n) : n;
                    simdgroup_multiply_accumulate(
                        acc[m * MMA_HALF_TN + n_serp],
                        ma[m],
                        mb[n_serp],
                        acc[m * MMA_HALF_TN + n_serp]
                    );
                }
            }
            as_step += 8u;
            bs_step += 8u * MMA_HALF_BNP;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    // ---- store ----
    #pragma unroll
    for (uint m = 0; m < MMA_HALF_TM; ++m) {
        #pragma unroll
        for (uint j = 0; j < MMA_HALF_TN; ++j) {
            uint r0 = row_base + uint(tm + fm) + m * (8u * MMA_HALF_WM);
            uint c0 = col_base + uint(tn + fn) + j * (8u * MMA_HALF_WN);
            float2 frag =
                reinterpret_cast<thread float2&>(acc[m * MMA_HALF_TN + j].thread_elements());
            if (full_m && full_n) {
                *(device float2*)(out + ulong(r0) * ulong(out_features) + ulong(c0)) = frag;
            } else if (r0 < rows) {
                if (c0 < out_features) {
                    out[ulong(r0) * ulong(out_features) + ulong(c0)] = frag.x;
                }
                if (c0 + 1u < out_features) {
                    out[ulong(r0) * ulong(out_features) + ulong(c0 + 1u)] = frag.y;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wide-M pre-converted FP16 activation + software-pipelined Q4 GEMM (`wide_gemm`)
// ---------------------------------------------------------------------------

constant uint WIDE_F16_CONVERT_LANES = 256;

/// Convert `count4` `float4` vectors (`[rows, in]`) into `half4` vectors once
/// before dispatching `q4_matmul_mma_half_wide` so every output-column tile
/// reads `half8` (`uint4`) activations at half the bandwidth and cache footprint.
kernel void mma_f32_to_f16(device const float4* x [[buffer(0)]],
                           device half4* out [[buffer(1)]],
                           constant uint& count4 [[buffer(2)]],
                           uint3 grid [[threadgroup_position_in_grid]],
                           uint3 tid [[thread_position_in_threadgroup]]) {
    uint idx = (grid.x * WIDE_F16_CONVERT_LANES + tid.x) * 2u;
    if (idx + 1u < count4) {
        float4 v0 = x[idx];
        float4 v1 = x[idx + 1u];
        out[idx] = half4(v0);
        out[idx + 1u] = half4(v1);
    } else if (idx < count4) {
        out[idx] = half4(x[idx]);
    }
}

constant uint WIDE_MMA_BM = 64;
constant uint WIDE_MMA_BN = 64;
constant uint WIDE_MMA_BK = 32;
constant uint WIDE_MMA_BKP = WIDE_MMA_BK + 8;
constant uint WIDE_MMA_BNP = WIDE_MMA_BN + 8;
constant uint WIDE_MMA_SWIZZLE_M = 8;

MMA_HALF_INLINE ushort mma_half_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

template <bool OUT_BF16, typename OutT>
MMA_HALF_INLINE void q4_matmul_mma_half_wide_impl(
    device const half* x_half,
    device const uint* packed,
    device const ushort* scales,
    device const ushort* biases,
    device OutT* out,
    constant uint4& dims,
    threadgroup half* act_tile,
    threadgroup half* w_tile,
    uint3 grid,
    uint3 tid,
    uint sgi,
    uint slid
) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint lane = tid.x;
    uint sg = sgi;

    uint grid_cols = (out_features + WIDE_MMA_BN - 1u) / WIDE_MMA_BN;
    uint grid_rows = (rows + WIDE_MMA_BM - 1u) / WIDE_MMA_BM;
    uint2 swizzled = mma_half_swizzle_tile(grid.xy, grid_cols, grid_rows, WIDE_MMA_SWIZZLE_M);
    uint col_base = swizzled.x * WIDE_MMA_BN;
    uint row_base = swizzled.y * WIDE_MMA_BM;

    bool full_m = row_base + WIDE_MMA_BM <= rows;
    bool full_n = col_base + WIDE_MMA_BN <= out_features;

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sg / 2u);
    short tn = 8 * short(sg % 2u);

    uint as_base = uint(tm + fm) * WIDE_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * WIDE_MMA_BNP + uint(tn + fn);

    // 9.5 KiB total TG SRAM (allocated in kernel entry) -> fits 3 threadgroups per Apple8 core.

    // 128 lanes stage `[64, 32]` halfs via 2 `uint4` (`half8`) loads per lane.
    uint ar0 = lane / 4u;        // 0..31
    uint ak = (lane % 4u) * 8u;  // 0..24

    // 128 lanes stage `[32, 64]` transposed weights via 1 `uint2` (`16` nibbles) per lane.
    uint wbi = lane % WIDE_MMA_BN;
    uint wbj = (lane / WIDE_MMA_BN) * 8u;
    threadgroup half* wdst = w_tile + (wbj * 2u) * WIDE_MMA_BNP + wbi;
    const device uchar* wsrc = (const device uchar*)packed;

    uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    ulong row_bytes = ulong(weight_in / 8u) * 4ul;
    ulong groups_per_row = ulong(weight_in / 64u);
    uint wcol = col_base + wbi;
    bool valid_col = full_n || (wcol < out_features);

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint num_groups = in_features / 64u;
    threadgroup uint4* act_dst0 = (threadgroup uint4*)&act_tile[ar0 * WIDE_MMA_BKP + ak];
    threadgroup uint4* act_dst1 = (threadgroup uint4*)&act_tile[(ar0 + 32u) * WIDE_MMA_BKP + ak];

    if (full_m && full_n && num_groups > 0u) {
        const device half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
        const device half* x_row1 = x_row0 + 32ul * ulong(in_features);
        const device uchar* w_ptr = wsrc + ulong(wcol) * row_bytes + ulong(wbj);
        const device ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        const device ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        // Avoid holding global prefetch vectors (`next_a0/a1/wp/s/b`) across the
        // HMMA inner loop: keeping register pressure low preserves Apple8
        // threadgroup occupancy (`maxThreads >= 704`) while 2-step fragment
        // ping-pong inside `mma_half_fold_subtile_64x64` hides TG SRAM latency.
        for (uint g = 0u; g < num_groups; ++g) {
            half2 hs = half2(half(mma_half_bf16_to_f32(s_ptr[g])));
            half2 hb = half2(half(mma_half_bf16_to_f32(b_ptr[g])));

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                *act_dst0 = *(const device uint4*)(x_row0 + k_off);
                *act_dst1 = *(const device uint4*)(x_row1 + k_off);
                uint2 wp = *(const device uint2*)(w_ptr + sub * 16u);
                mma_half_unpack_word_transposed(wp.x, hs, hb, wdst, WIDE_MMA_BNP);
                mma_half_unpack_word_transposed(
                    wp.y, hs, hb, wdst + 8u * WIDE_MMA_BNP, WIDE_MMA_BNP
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);

                mma_half_fold_subtile_64x64(
                    act_tile, w_tile, as_base, bs_base, WIDE_MMA_BKP, WIDE_MMA_BNP, acc
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_row0 += 64u;
            x_row1 += 64u;
            w_ptr += 32u;
        }
    } else if (num_groups > 0u) {
        bool r0_ok = (row_base + ar0) < rows;
        bool r1_ok = (row_base + ar0 + 32u) < rows;
        if (!r0_ok) {
            *act_dst0 = uint4(0u);
        }
        if (!r1_ok) {
            *act_dst1 = uint4(0u);
        }
        if (!valid_col) {
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                wdst[k * WIDE_MMA_BNP] = half(0.0h);
            }
        }
        const device half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
        const device half* x_row1 = x_row0 + 32ul * ulong(in_features);
        const device uchar* w_ptr = wsrc + ulong(wcol) * row_bytes + ulong(wbj);
        const device ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        const device ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        for (uint g = 0u; g < num_groups; ++g) {
            half2 hs = valid_col ? half2(half(mma_half_bf16_to_f32(s_ptr[g]))) : half2(0.0h);
            half2 hb = valid_col ? half2(half(mma_half_bf16_to_f32(b_ptr[g]))) : half2(0.0h);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k_off = sub * 32u;
                if (r0_ok) {
                    *act_dst0 = *(const device uint4*)(x_row0 + k_off);
                }
                if (r1_ok) {
                    *act_dst1 = *(const device uint4*)(x_row1 + k_off);
                }
                if (valid_col) {
                    uint2 wp = *(const device uint2*)(w_ptr + sub * 16u);
                    mma_half_unpack_word_transposed(wp.x, hs, hb, wdst, WIDE_MMA_BNP);
                    mma_half_unpack_word_transposed(
                        wp.y, hs, hb, wdst + 8u * WIDE_MMA_BNP, WIDE_MMA_BNP
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                mma_half_fold_subtile_64x64(
                    act_tile, w_tile, as_base, bs_base, WIDE_MMA_BKP, WIDE_MMA_BNP, acc
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_row0 += 64u;
            x_row1 += 64u;
            w_ptr += 32u;
        }
    }

    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint r0 = row_base + uint(tm + fm) + m * 16u;
            uint c0 = col_base + uint(tn + fn) + j * 16u;
            float2 frag = reinterpret_cast<thread float2&>(acc[m * 4u + j].thread_elements());
            if constexpr (OUT_BF16) {
                ushort b0 = mma_half_f32_to_bf16(frag.x);
                ushort b1 = mma_half_f32_to_bf16(frag.y);
                if (full_m && full_n) {
                    *(device ushort2*)(out + ulong(r0) * ulong(out_features) + ulong(c0)) =
                        ushort2(b0, b1);
                } else if (r0 < rows) {
                    if (c0 < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0)] = b0;
                    }
                    if (c0 + 1u < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0 + 1u)] = b1;
                    }
                }
            } else {
                if (full_m && full_n) {
                    *(device float2*)(out + ulong(r0) * ulong(out_features) + ulong(c0)) = frag;
                } else if (r0 < rows) {
                    if (c0 < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0)] = frag.x;
                    }
                    if (c0 + 1u < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0 + 1u)] = frag.y;
                    }
                }
            }
        }
    }
}

kernel void q4_matmul_mma_half_wide(device const half* x_half [[buffer(0)]],   // [rows, in]
                                    device const uint* packed [[buffer(1)]],   // [out, in / 8]
                                    device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                    device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                    device float* out [[buffer(4)]],           // [rows, out]
                                    constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                    uint3 grid [[threadgroup_position_in_grid]],
                                    uint3 tid [[thread_position_in_threadgroup]],
                                    uint sgi [[simdgroup_index_in_threadgroup]],
                                    uint slid [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half act_tile[WIDE_MMA_BM * WIDE_MMA_BKP];
    alignas(16) threadgroup half w_tile[WIDE_MMA_BK * WIDE_MMA_BNP];
    q4_matmul_mma_half_wide_impl<false>(
        x_half, packed, scales, biases, out, dims, act_tile, w_tile, grid, tid, sgi, slid
    );
}

kernel void q4_matmul_mma_half_wide_bf16(device const half* x_half [[buffer(0)]],   // [rows, in]
                                         device const uint* packed [[buffer(1)]],   // [out, in / 8]
                                         device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                         device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                         device ushort* out [[buffer(4)]],          // [rows, out], bf16
                                         constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                         uint3 grid [[threadgroup_position_in_grid]],
                                         uint3 tid [[thread_position_in_threadgroup]],
                                         uint sgi [[simdgroup_index_in_threadgroup]],
                                         uint slid [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half act_tile[WIDE_MMA_BM * WIDE_MMA_BKP];
    alignas(16) threadgroup half w_tile[WIDE_MMA_BK * WIDE_MMA_BNP];
    q4_matmul_mma_half_wide_impl<true>(
        x_half, packed, scales, biases, out, dims, act_tile, w_tile, grid, tid, sgi, slid
    );
}

// ---------------------------------------------------------------------------
// Pre-tiled Q4->FP16 dequantization + direct-lane-load dense FP16 GEMM
// ---------------------------------------------------------------------------
//
// For wide prefill blocks (`rows >= 320`), dequantizing a Q4G64 weight once
// into column-tiled `[out / 64, in, 64]` FP16 (`~750 GB/s`, `~0.30 ms` for
// `17408 x 5120`) eliminates redundant per-M-tile nibble unpacking and scalar
// threadgroup writes inside the K-loop. Using the exact same
// `mma_half_unpack_word_transposed` and `mma_half_fold_subtile_64x64` schedule
// preserves bitwise parity with `q4_matmul_mma_half` while pushing M2 Ultra
// end-to-end throughput to `~18.3 TFLOPS` (`+20%` over fused `wide_gemm`).

kernel void q4_dequant_f16_tiled(device const uint* packed [[buffer(0)]],   // [out, weight_in / 8]
                                 device const ushort* scales [[buffer(1)]], // [out, weight_in / 64]
                                 device const ushort* biases [[buffer(2)]], // [out, weight_in / 64]
                                 device half* out_tiled [[buffer(3)]],      // [out / 64, in, 64]
                                 constant uint4& dims [[buffer(4)]],        // (out, in, weight_in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    uint in_features = dims.y;
    uint weight_in = (dims.z == 0u) ? in_features : dims.z;
    uint col_tile = grid.x;
    uint grp = grid.y;
    uint lane = tid.x;

    alignas(16) threadgroup half tile[64u * 64u];
    uint wbi = lane % 64u;
    uint half_k = lane / 64u;
    uint col = col_tile * 64u + wbi;
    ulong groups_per_row = ulong(weight_in / 64u);
    ulong gidx = ulong(col) * groups_per_row + ulong(grp);
    half2 hs = half2(half(mma_half_bf16_to_f32(scales[gidx])));
    half2 hb = half2(half(mma_half_bf16_to_f32(biases[gidx])));

    ulong words_per_row = ulong(weight_in / 8u);
    uint4 w = *(const device uint4*)(
        packed + ulong(col) * words_per_row + ulong(grp) * 8ul + ulong(half_k) * 4ul
    );
    threadgroup half* dst = &tile[half_k * 32u * 64u + wbi];
    mma_half_unpack_word_transposed(w.x, hs, hb, dst + 0u * 64u, 64u);
    mma_half_unpack_word_transposed(w.y, hs, hb, dst + 8u * 64u, 64u);
    mma_half_unpack_word_transposed(w.z, hs, hb, dst + 16u * 64u, 64u);
    mma_half_unpack_word_transposed(w.w, hs, hb, dst + 24u * 64u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 =
        (device uint4*)(out_tiled + (ulong(col_tile) * ulong(in_features) + ulong(grp) * 64ul) * 64ul);
    const threadgroup uint4* src4 = (const threadgroup uint4*)tile;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}

template <bool OUT_BF16, typename OutT>
MMA_HALF_INLINE void f16_matmul_mma_tiled_impl(device const half* x_half,
                                               device const half* w_tiled,
                                               device OutT* out,
                                               constant uint4& dims,
                                               threadgroup half* act_tile,
                                               threadgroup half* w_tile,
                                               uint3 grid,
                                               uint3 tid,
                                               uint sgi,
                                               uint slid) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint out_stride = (dims.w == 0u) ? out_features : dims.w;

    uint lane = tid.x;
    uint sg = sgi;

    uint grid_cols = out_features / WIDE_MMA_BN;
    uint grid_rows = (rows + WIDE_MMA_BM - 1u) / WIDE_MMA_BM;
    uint2 swizzled = mma_half_swizzle_tile(grid.xy, grid_cols, grid_rows, WIDE_MMA_SWIZZLE_M);
    uint col_tile = swizzled.x;
    uint col_base = col_tile * WIDE_MMA_BN;
    uint row_base = swizzled.y * WIDE_MMA_BM;

    bool full_m = row_base + WIDE_MMA_BM <= rows;

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sg / 2u);
    short tn = 8 * short(sg % 2u);

    uint as_base = uint(tm + fm) * WIDE_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * WIDE_MMA_BNP + uint(tn + fn);

    uint ar0 = lane / 4u;        // 0..31
    uint ak = (lane % 4u) * 8u;  // 0..24
    uint br0 = lane / 8u;        // 0..15
    uint bn = (lane % 8u) * 8u;  // 0..56

    threadgroup uint4* act_dst0 = (threadgroup uint4*)&act_tile[ar0 * WIDE_MMA_BKP + ak];
    threadgroup uint4* act_dst1 = (threadgroup uint4*)&act_tile[(ar0 + 32u) * WIDE_MMA_BKP + ak];
    threadgroup uint4* w_dst0 = (threadgroup uint4*)&w_tile[br0 * WIDE_MMA_BNP + bn];
    threadgroup uint4* w_dst1 = (threadgroup uint4*)&w_tile[(br0 + 16u) * WIDE_MMA_BNP + bn];

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const device half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
    const device half* x_row1 = x_row0 + 32ul * ulong(in_features);
    const device half* w_row =
        w_tiled + ulong(col_tile) * ulong(in_features) * 64ul + ulong(br0) * 64ul + ulong(bn);

    if (full_m) {
        for (uint kk = 0u; kk < in_features; kk += WIDE_MMA_BK) {
            *act_dst0 = *(const device uint4*)x_row0;
            *act_dst1 = *(const device uint4*)x_row1;
            *w_dst0 = *(const device uint4*)w_row;
            *w_dst1 = *(const device uint4*)(w_row + 16u * 64u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            mma_half_fold_subtile_64x64(
                act_tile, w_tile, as_base, bs_base, WIDE_MMA_BKP, WIDE_MMA_BNP, acc
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_row0 += WIDE_MMA_BK;
            x_row1 += WIDE_MMA_BK;
            w_row += WIDE_MMA_BK * 64u;
        }
    } else {
        bool r0_ok = (row_base + ar0) < rows;
        bool r1_ok = (row_base + ar0 + 32u) < rows;
        if (!r0_ok) {
            *act_dst0 = uint4(0u);
        }
        if (!r1_ok) {
            *act_dst1 = uint4(0u);
        }
        for (uint kk = 0u; kk < in_features; kk += WIDE_MMA_BK) {
            if (r0_ok) {
                *act_dst0 = *(const device uint4*)x_row0;
            }
            if (r1_ok) {
                *act_dst1 = *(const device uint4*)x_row1;
            }
            *w_dst0 = *(const device uint4*)w_row;
            *w_dst1 = *(const device uint4*)(w_row + 16u * 64u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            mma_half_fold_subtile_64x64(
                act_tile, w_tile, as_base, bs_base, WIDE_MMA_BKP, WIDE_MMA_BNP, acc
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_row0 += WIDE_MMA_BK;
            x_row1 += WIDE_MMA_BK;
            w_row += WIDE_MMA_BK * 64u;
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint r0 = row_base + uint(tm + fm) + m * 16u;
            uint c0 = col_base + uint(tn + fn) + j * 16u;
            float2 frag = reinterpret_cast<thread float2&>(acc[m * 4u + j].thread_elements());
            if constexpr (OUT_BF16) {
                ushort2 pair = ushort2(mma_half_f32_to_bf16(frag.x), mma_half_f32_to_bf16(frag.y));
                if (full_m || r0 < rows) {
                    ulong out_idx = ulong(r0) * ulong(out_stride) + ulong(c0);
                    if ((out_stride & 1u) == 0u) {
                        *(device ushort2*)(out + out_idx) = pair;
                    } else {
                        out[out_idx] = pair.x;
                        out[out_idx + 1ul] = pair.y;
                    }
                }
            } else {
                if (full_m || r0 < rows) {
                    ulong out_idx = ulong(r0) * ulong(out_stride) + ulong(c0);
                    if ((out_stride & 1u) == 0u) {
                        *(device float2*)(out + out_idx) = frag;
                    } else {
                        out[out_idx] = frag.x;
                        out[out_idx + 1ul] = frag.y;
                    }
                }
            }
        }
    }
}

kernel void f16_matmul_mma_tiled(device const half* x_half [[buffer(0)]],   // [rows, in]
                                 device const half* w_tiled [[buffer(1)]],  // [out / 64, in, 64]
                                 device float* out [[buffer(2)]],           // [rows, out]
                                 constant uint4& dims [[buffer(3)]],        // (rows, out, in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]],
                                 uint sgi [[simdgroup_index_in_threadgroup]],
                                 uint slid [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half act_tile[WIDE_MMA_BM * WIDE_MMA_BKP];
    alignas(16) threadgroup half w_tile[WIDE_MMA_BK * WIDE_MMA_BNP];
    f16_matmul_mma_tiled_impl<false>(
        x_half, w_tiled, out, dims, act_tile, w_tile, grid, tid, sgi, slid
    );
}

kernel void f16_matmul_mma_tiled_bf16(device const half* x_half [[buffer(0)]],   // [rows, in]
                                      device const half* w_tiled [[buffer(1)]],  // [out / 64, in, 64]
                                      device ushort* out [[buffer(2)]],          // [rows, out], bf16
                                      constant uint4& dims [[buffer(3)]],        // (rows, out, in, 0)
                                      uint3 grid [[threadgroup_position_in_grid]],
                                      uint3 tid [[thread_position_in_threadgroup]],
                                      uint sgi [[simdgroup_index_in_threadgroup]],
                                      uint slid [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half act_tile[WIDE_MMA_BM * WIDE_MMA_BKP];
    alignas(16) threadgroup half w_tile[WIDE_MMA_BK * WIDE_MMA_BNP];
    f16_matmul_mma_tiled_impl<true>(
        x_half, w_tiled, out, dims, act_tile, w_tile, grid, tid, sgi, slid
    );
}

// ---------------------------------------------------------------------------
// Apple8 Q8G64 `64x64x32` Half-MMA (`q8_matmul_mma_half_wide{,_bf16}`) &
// Pre-tiled Q8->FP16 dequantization (`q8_dequant_f16_tiled`)
// ---------------------------------------------------------------------------

constant uint Q8_WIDE_MMA_W_STRIDE = 36u;

MMA_HALF_INLINE void q8_mma_half_fold_subtile_64x64(
    const threadgroup half* act_tile,
    const threadgroup half* w_tile,
    uint sg_m,
    uint sg_n,
    thread simdgroup_matrix<float, 8, 8>* acc
) {
    const threadgroup half* a_sg = act_tile + sg_m * 32u * WIDE_MMA_BKP;
    const threadgroup half* b_sg = w_tile + sg_n * 32u * Q8_WIDE_MMA_W_STRIDE;
    simdgroup_half8x8 ma0[4], mb0[4];
    simdgroup_half8x8 ma1[4], mb1[4];

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(ma0[m], a_sg + m * 8u * WIDE_MMA_BKP, WIDE_MMA_BKP, ulong2(0, 0), false);
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(
            mb0[n], b_sg + n * 8u * Q8_WIDE_MMA_W_STRIDE, Q8_WIDE_MMA_W_STRIDE, ulong2(0, 0), true
        );
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(
            ma1[m], a_sg + m * 8u * WIDE_MMA_BKP + 8u, WIDE_MMA_BKP, ulong2(0, 0), false
        );
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(
            mb1[n],
            b_sg + n * 8u * Q8_WIDE_MMA_W_STRIDE + 8u,
            Q8_WIDE_MMA_W_STRIDE,
            ulong2(0, 0),
            true
        );
    }
    mma_half_hmma_step_4x4(acc, ma0, mb0);

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(
            ma0[m], a_sg + m * 8u * WIDE_MMA_BKP + 16u, WIDE_MMA_BKP, ulong2(0, 0), false
        );
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(
            mb0[n],
            b_sg + n * 8u * Q8_WIDE_MMA_W_STRIDE + 16u,
            Q8_WIDE_MMA_W_STRIDE,
            ulong2(0, 0),
            true
        );
    }
    mma_half_hmma_step_4x4(acc, ma1, mb1);

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        simdgroup_load(
            ma1[m], a_sg + m * 8u * WIDE_MMA_BKP + 24u, WIDE_MMA_BKP, ulong2(0, 0), false
        );
    }
    #pragma unroll
    for (uint n = 0u; n < 4u; ++n) {
        simdgroup_load(
            mb1[n],
            b_sg + n * 8u * Q8_WIDE_MMA_W_STRIDE + 24u,
            Q8_WIDE_MMA_W_STRIDE,
            ulong2(0, 0),
            true
        );
    }
    mma_half_hmma_step_4x4(acc, ma0, mb0);
    mma_half_hmma_step_4x4(acc, ma1, mb1);
}

template <bool OUT_BF16, typename OutT>
MMA_HALF_INLINE void q8_matmul_mma_half_wide_impl(
    device const half* x_half,
    device const uint* packed,
    device const ushort* scales,
    device const ushort* biases,
    device OutT* out,
    constant uint4& dims,
    threadgroup half* act_tile,
    threadgroup half* w_tile,
    uint3 grid,
    uint3 tid,
    uint sgi,
    uint slid
) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;

    const uint lane = tid.x;
    const uint sg_m = sgi / 2u;
    const uint sg_n = sgi % 2u;

    const uint grid_cols = (out_features + WIDE_MMA_BN - 1u) / WIDE_MMA_BN;
    const uint grid_rows = (rows + WIDE_MMA_BM - 1u) / WIDE_MMA_BM;
    const uint2 swizzled = mma_half_swizzle_tile(grid.xy, grid_cols, grid_rows, WIDE_MMA_SWIZZLE_M);
    const uint col_base = swizzled.x * WIDE_MMA_BN;
    const uint row_base = swizzled.y * WIDE_MMA_BM;

    const bool full_m = row_base + WIDE_MMA_BM <= rows;
    const bool full_n = col_base + WIDE_MMA_BN <= out_features;

    const short qid = short(slid) / 4;
    const short fm = (qid & 4) + ((short(slid) / 2) % 4);
    const short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;

    // 128 lanes stage `[64, 32]` activations via 2 `uint4` (`half8`) loads per lane.
    const uint ar0 = lane / 4u;        // 0..31
    const uint ak = (lane % 4u) * 8u;  // 0..24
    threadgroup uint4* act_dst0 = (threadgroup uint4*)&act_tile[ar0 * WIDE_MMA_BKP + ak];
    threadgroup uint4* act_dst1 = (threadgroup uint4*)&act_tile[(ar0 + 32u) * WIDE_MMA_BKP + ak];

    // 128 lanes stage row-major `[64, 36]` weights via contiguous `half4` stores
    // (zero 8-way TG SRAM bank conflict; `simdgroup_load(..., transpose=true)` reads B^T).
    const uint wbi = lane >> 1u;          // 0..63
    const uint wk_half = (lane & 1u) * 16u; // 0 or 16
    threadgroup half4* w_dst =
        reinterpret_cast<threadgroup half4*>(w_tile + wbi * Q8_WIDE_MMA_W_STRIDE + wk_half);
    const device uchar* wsrc = reinterpret_cast<const device uchar*>(packed);

    const ulong row_bytes = ulong(weight_in);
    const ulong groups_per_row = ulong(weight_in >> 6u);
    const uint wcol = col_base + wbi;
    const bool valid_col = full_n || (wcol < out_features);

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint num_groups = in_features >> 6u;
    if (full_m && full_n && num_groups > 0u) {
        const device half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
        const device half* x_row1 = x_row0 + 32ul * ulong(in_features);
        const device uchar* w_ptr = wsrc + ulong(wcol) * row_bytes + ulong(wk_half);
        const device ushort* s_ptr = scales + ulong(wcol) * groups_per_row;
        const device ushort* b_ptr = biases + ulong(wcol) * groups_per_row;

        for (uint g = 0u; g < num_groups; ++g) {
            const float s = mma_half_bf16_to_f32(s_ptr[g]);
            const float b = mma_half_bf16_to_f32(b_ptr[g]);
            const float4 s4 = float4(s);
            const float4 b4 = float4(b);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint k_off = sub * 32u;
                *act_dst0 = *(const device uint4*)(x_row0 + k_off);
                *act_dst1 = *(const device uint4*)(x_row1 + k_off);
                const device uchar* wp = w_ptr + sub * 32u;
                w_dst[0] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 0u)), s4, b4));
                w_dst[1] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 4u)), s4, b4));
                w_dst[2] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 8u)), s4, b4));
                w_dst[3] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 12u)), s4, b4));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                q8_mma_half_fold_subtile_64x64(act_tile, w_tile, sg_m, sg_n, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_row0 += 64u;
            x_row1 += 64u;
            w_ptr += 64u;
        }
    } else if (num_groups > 0u) {
        const bool r0_ok = (row_base + ar0) < rows;
        const bool r1_ok = (row_base + ar0 + 32u) < rows;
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
        const device half* x_row0 = x_half + ulong(row_base + ar0) * ulong(in_features) + ulong(ak);
        const device half* x_row1 = x_row0 + 32ul * ulong(in_features);
        const uint wcol_safe = valid_col ? wcol : (out_features - 1u);
        const device uchar* w_ptr = wsrc + ulong(wcol_safe) * row_bytes + ulong(wk_half);
        const device ushort* s_ptr = scales + ulong(wcol_safe) * groups_per_row;
        const device ushort* b_ptr = biases + ulong(wcol_safe) * groups_per_row;

        for (uint g = 0u; g < num_groups; ++g) {
            const float s = valid_col ? mma_half_bf16_to_f32(s_ptr[g]) : 0.0f;
            const float b = valid_col ? mma_half_bf16_to_f32(b_ptr[g]) : 0.0f;
            const float4 s4 = float4(s);
            const float4 b4 = float4(b);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint k_off = sub * 32u;
                if (r0_ok) {
                    *act_dst0 = *(const device uint4*)(x_row0 + k_off);
                }
                if (r1_ok) {
                    *act_dst1 = *(const device uint4*)(x_row1 + k_off);
                }
                if (valid_col) {
                    const device uchar* wp = w_ptr + sub * 32u;
                    w_dst[0] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 0u)), s4, b4));
                    w_dst[1] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 4u)), s4, b4));
                    w_dst[2] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 8u)), s4, b4));
                    w_dst[3] = half4(fma(float4(*reinterpret_cast<const device uchar4*>(wp + 12u)), s4, b4));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                q8_mma_half_fold_subtile_64x64(act_tile, w_tile, sg_m, sg_n, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            x_row0 += 64u;
            x_row1 += 64u;
            w_ptr += 64u;
        }
    }

    const bool can_vec_store = full_m && full_n && ((out_features & 1u) == 0u);
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r0 = row_base + sg_m * 32u + m * 8u + uint(fm);
            const uint c0 = col_base + sg_n * 32u + j * 8u + uint(fn);
            const float2 frag =
                reinterpret_cast<thread const float2&>(acc[m * 4u + j].thread_elements());
            if constexpr (OUT_BF16) {
                const ushort b0 = mma_half_f32_to_bf16(frag.x);
                const ushort b1 = mma_half_f32_to_bf16(frag.y);
                if (can_vec_store) {
                    *(device ushort2*)(out + ulong(r0) * ulong(out_features) + ulong(c0)) =
                        ushort2(b0, b1);
                } else if (r0 < rows) {
                    if (c0 < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0)] = b0;
                    }
                    if (c0 + 1u < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0 + 1u)] = b1;
                    }
                }
            } else {
                if (can_vec_store) {
                    *(device float2*)(out + ulong(r0) * ulong(out_features) + ulong(c0)) = frag;
                } else if (r0 < rows) {
                    if (c0 < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0)] = frag.x;
                    }
                    if (c0 + 1u < out_features) {
                        out[ulong(r0) * ulong(out_features) + ulong(c0 + 1u)] = frag.y;
                    }
                }
            }
        }
    }
}

kernel void q8_matmul_mma_half_wide(device const half* x_half [[buffer(0)]],   // [rows, in]
                                    device const uint* packed [[buffer(1)]],   // [out, weight_in / 4]
                                    device const ushort* scales [[buffer(2)]], // [out, weight_in / 64]
                                    device const ushort* biases [[buffer(3)]], // [out, weight_in / 64]
                                    device float* out [[buffer(4)]],           // [rows, out]
                                    constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                    uint3 grid [[threadgroup_position_in_grid]],
                                    uint3 tid [[thread_position_in_threadgroup]],
                                    uint sgi [[simdgroup_index_in_threadgroup]],
                                    uint slid [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half act_tile[WIDE_MMA_BM * WIDE_MMA_BKP];
    alignas(16) threadgroup half w_tile[WIDE_MMA_BN * Q8_WIDE_MMA_W_STRIDE];
    q8_matmul_mma_half_wide_impl<false>(
        x_half, packed, scales, biases, out, dims, act_tile, w_tile, grid, tid, sgi, slid
    );
}

kernel void q8_matmul_mma_half_wide_bf16(device const half* x_half [[buffer(0)]],   // [rows, in]
                                         device const uint* packed [[buffer(1)]],   // [out, weight_in / 4]
                                         device const ushort* scales [[buffer(2)]], // [out, weight_in / 64]
                                         device const ushort* biases [[buffer(3)]], // [out, weight_in / 64]
                                         device ushort* out [[buffer(4)]],          // [rows, out], bf16
                                         constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                         uint3 grid [[threadgroup_position_in_grid]],
                                         uint3 tid [[thread_position_in_threadgroup]],
                                         uint sgi [[simdgroup_index_in_threadgroup]],
                                         uint slid [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half act_tile[WIDE_MMA_BM * WIDE_MMA_BKP];
    alignas(16) threadgroup half w_tile[WIDE_MMA_BN * Q8_WIDE_MMA_W_STRIDE];
    q8_matmul_mma_half_wide_impl<true>(
        x_half, packed, scales, biases, out, dims, act_tile, w_tile, grid, tid, sgi, slid
    );
}

/// Dequantize a whole-tile `Q8G64` weight `[out, weight_in / 4]` into column-tiled
/// `[out / 64, in, 64]` FP16 consumed by `f16_matmul_mma_tiled{,_bf16}`.
/// Uses exact FP32 `fma(float4(raw), float4(s), float4(b))` -> `half4` for
/// 0.0-ULP bitwise parity with `q8_matmul_mma`.
kernel void q8_dequant_f16_tiled(device const uint* packed [[buffer(0)]],   // [out, weight_in / 4]
                                 device const ushort* scales [[buffer(1)]], // [out, weight_in / 64]
                                 device const ushort* biases [[buffer(2)]], // [out, weight_in / 64]
                                 device half* out_tiled [[buffer(3)]],      // [out / 64, in, 64]
                                 constant uint4& dims [[buffer(4)]],        // (out, in, weight_in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    const uint in_features = dims.y;
    const uint weight_in = (dims.z == 0u) ? in_features : dims.z;
    const uint col_tile = grid.x;
    const uint grp = grid.y;
    const uint lane = tid.x;

    alignas(16) threadgroup half tile[64u * 64u];
    const uint wbi = lane % 64u;
    const uint half_k = lane / 64u;
    const uint col = col_tile * 64u + wbi;
    const ulong groups_per_row = ulong(weight_in >> 6u);
    const ulong gidx = ulong(col) * groups_per_row + ulong(grp);
    const float4 s4 = float4(mma_half_bf16_to_f32(scales[gidx]));
    const float4 b4 = float4(mma_half_bf16_to_f32(biases[gidx]));

    const device uchar* w_bytes = reinterpret_cast<const device uchar*>(packed)
        + ulong(col) * ulong(weight_in)
        + ulong(grp) * 64ul
        + ulong(half_k) * 32ul;
    threadgroup half* dst = &tile[half_k * 32u * 64u + wbi];
    #pragma unroll
    for (uint u = 0u; u < 8u; ++u) {
        const uchar4 raw = *reinterpret_cast<const device uchar4*>(w_bytes + u * 4u);
        const half4 h = half4(fma(float4(raw), s4, b4));
        dst[(u * 4u + 0u) * 64u] = h.x;
        dst[(u * 4u + 1u) * 64u] = h.y;
        dst[(u * 4u + 2u) * 64u] = h.z;
        dst[(u * 4u + 3u) * 64u] = h.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* out4 =
        (device uint4*)(out_tiled + (ulong(col_tile) * ulong(in_features) + ulong(grp) * 64ul) * 64ul);
    const threadgroup uint4* src4 = (const threadgroup uint4*)tile;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out4[i * 128u + lane] = src4[i * 128u + lane];
    }
}
