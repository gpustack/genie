// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense paged `HqK4V3` attention
// kernels (`genie-tensor.metallib`).
//
// Strictly model-agnostic and geometry-parameterized (`HD in {128, 256}`):
// - Decode (`_r1`, `128` threads = `4` SGs x `SliceD = HD / 4`):
//   Tiles `BM = 16` Q-heads sharing 1 KV-head per TG, amortizing `K4`/`V3`
//   codebook LUT dequantization across GQA head groups.
//   - `HD = 128, BK = 32`: `9,584 B` (`9.36 KiB <= 10.00 KiB`) TG SRAM -> `>= 3` TGs/core
//   - `HD = 256, BK = 16`: `8,704 B` (`8.50 KiB <= 10.00 KiB`) TG SRAM -> `>= 3` TGs/core
// - Chunked Prefill & Speculative Tree Verify (GQA-packed, `128` threads = `4` SGs,
//   100% stager utilization on 128 32-dim chunks):
//   Packs `total_q_rows = tokens * gqa` across `grid = (q_blocks, kv_heads, num_splits)`,
//   sharing each dequantized `[BK, HD]` `K4`/`V3` tile across all `gqa` Q-heads in a
//   KV-head group (`4x-16x` less KV bandwidth & LUT dequantization vs per-Q-head):
//   - `HD = 128` (`_m64`, `BM = 64`, `BK = 32`, `SliceD = 128`, `DepthSlices = 1`):
//     Zero `sc_exch`, in-register online softmax on `scores_ct`, 4 barriers/32 keys,
//     `12,800 B` (`12.50 KiB <= 13.00 KiB`) TG SRAM -> `4` TGs/core (`160` TGs/wave)
//   - `HD = 256` (`_m32`, `BM = 32`, `BK = 16`, `SliceD = 128`, `DepthSlices = 2`):
//     Aliased `kv_tile` / `sc_exch` union, `9,488 B` (`9.27 KiB <= 10.00 KiB`) TG SRAM
//     -> `4+` TGs/core (`160` TGs/wave)
// - Operands use exact IEEE-754 `half` (`10`-bit mantissa) matching the canonical
//   `half2` `K4` (`256`, `1 KiB`) and `V3` (`64`, `256 B`) codebooks with `FP32`
//   accumulation and `exp2` online softmax.
// - Safe under `0x7E00` NaN sentinel padding in unused page slots.

#include <metal_stdlib>
#include <metal_tensor>
#ifndef __MetalTensorOpsAvailability__
#define __MetalTensorOpsAvailability__
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 1
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270000)
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_3 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270300)
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr float HQ_LOG2E = 1.4426950408889634f;
constant constexpr uint HQ_TENSOR_TREE_MAX_WIDTH = 32u;

// ---------------------------------------------------------------------------
// 1:1 Parameter Structs (mirrored in `crates/metal/src/nn/hq_kv_tensor.rs`)
// ---------------------------------------------------------------------------

struct HqTensorDecodeParams {
    ulong slot_bytes;
    uint k_data_offset;
    uint k_scale_offset;
    uint v_data_offset;
    uint v_scale_offset;
    uint q_heads;
    uint kv_heads;
    uint group_size;
    uint groups_per_kv;
    uint q_stride;
    uint out_stride;
    uint page_size;
    uint offset;
    uint tokens;
    uint num_splits;
    uint split_keys;
    float scale;
};

struct HqTensorPrefillParams {
    ulong slot_bytes;
    uint k_data_offset;
    uint k_scale_offset;
    uint v_data_offset;
    uint v_scale_offset;
    uint q_heads;
    uint kv_heads;
    uint q_stride;
    uint out_stride;
    uint page_size;
    uint offset;
    uint tokens;
    uint num_splits;
    uint split_keys;
    float scale;
};

struct HqTensorTreePrefillParams {
    HqTensorPrefillParams base;
    uint anc_masks[HQ_TENSOR_TREE_MAX_WIDTH];
};

struct HqTensorCombineParams {
    uint q_heads;
    uint tokens;
    uint num_splits;
    uint out_stride;
    uint head_dim;
    uint _pad0;
};

// ---------------------------------------------------------------------------
// Threadgroup Memory Layouts (compile-time SRAM verified)
// ---------------------------------------------------------------------------

template <ushort HD, ushort BK>
struct alignas(16) HqDecodeTgMem {
    union Stage {
        half kv_tile[uint(BK) * uint(HD)];       // 8,192 B (HD=128 & HD=256)
        struct SoftmaxScratch {
            float sc_exch[4u * 16u * uint(BK)];  // 8,192 B (HD=128) or 4,096 B (HD=256)
            float row_alpha[16u];                //    64 B
            float k_scale[uint(BK)];             //   128 B or 64 B
            float v_scale[uint(BK)];             //   128 B or 64 B
            uchar key_valid[uint(BK)];           //    32 B or 16 B
            uint tile_has_valid;                 //     4 B
        } sm;
    } stage;
    half smem_p[16u * uint(BK)];                 // 1,024 B (HD=128) or 512 B (HD=256)
};

static_assert(sizeof(HqDecodeTgMem<128u, 32u>) <= 10240u,
              "HqK4V3 decode HD=128 TG SRAM must stay <= 10,240 B (10.00 KiB)");
static_assert(sizeof(HqDecodeTgMem<256u, 16u>) <= 10240u,
              "HqK4V3 decode HD=256 TG SRAM must stay <= 10,240 B (10.00 KiB)");

struct alignas(16) HqPrefillGqa128TgMem {
    alignas(16) half kv_tile[32u * 128u];          //  8,192 B
    alignas(16) half smem_p[64u * 32u];            //  4,096 B
    float row_alpha[64u];                          //    256 B
    float k_scale[32u];                            //    128 B
    float v_scale[32u];                            //    128 B
};

static_assert(sizeof(HqPrefillGqa128TgMem) <= 13312u,
              "HqK4V3 GQA prefill HD=128 TG SRAM must stay <= 13,312 B (13.00 KiB)");

struct alignas(16) HqPrefillGqa256TgMem {
    union Stage {
        half kv_tile[16u * 256u];                  //  8,192 B
        float sc_exch[2u * 2u * 16u * 16u];        //  4,096 B
    } stage;
    alignas(16) half smem_p[32u * 16u];            //  1,024 B
    float row_alpha[32u];                          //    128 B
    float k_scale[16u];                            //     64 B
    float v_scale[16u];                            //     64 B
    uint tg_any_rescale;                           //      4 B
};

static_assert(sizeof(HqPrefillGqa256TgMem) <= 10240u,
              "HqK4V3 GQA prefill HD=256 TG SRAM must stay <= 10,240 B (10.00 KiB)");

#define NN_HQ_CT8(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7)

#define NN_HQ_CT16(OP) \
    NN_HQ_CT8(OP) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define NN_HQ_CT32(OP) \
    NN_HQ_CT16(OP) \
    OP(16) OP(17) OP(18) OP(19) OP(20) OP(21) OP(22) OP(23) \
    OP(24) OP(25) OP(26) OP(27) OP(28) OP(29) OP(30) OP(31)

#define NN_HQ_CT64(OP) \
    NN_HQ_CT32(OP) \
    OP(32) OP(33) OP(34) OP(35) OP(36) OP(37) OP(38) OP(39) \
    OP(40) OP(41) OP(42) OP(43) OP(44) OP(45) OP(46) OP(47) \
    OP(48) OP(49) OP(50) OP(51) OP(52) OP(53) OP(54) OP(55) \
    OP(56) OP(57) OP(58) OP(59) OP(60) OP(61) OP(62) OP(63)

/// Lane `(x, y)` coordinate inside Apple10's `16x32` `matmul2d` output fragment.
/// `cx = coord.x >> 2` is `(bit3(lane) << 1) | bit0(lane)` in `0..3`.
/// `cy = coord.y`      is `(bit4(lane) << 2) | ((lane >> 1) & 3)` in `0..7`.
static inline short2 hq_mxu_coord(ushort lane) {
    const short qid = short(lane >> 2u);
    return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1u) & 3u));
}

// ---------------------------------------------------------------------------
// Coalesced 32-Dim Chunk Stagers (K4 128-bit load & V3 3x32-bit split-plane)
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) void hq_stage_k4_chunk32(
    device const uchar* pool,
    bool valid,
    ulong k_row_byte,
    uint d0,
    constant half2* k4_centroids,
    threadgroup half* dst_row) {
    threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(dst_row + d0);
    if (!valid) {
        dst4[0] = uint4(0u);
        dst4[1] = uint4(0u);
        dst4[2] = uint4(0u);
        dst4[3] = uint4(0u);
        return;
    }
    const uint4 raw = *reinterpret_cast<device const uint4*>(pool + k_row_byte + ulong(d0 >> 1u));
    const uchar4 b0 = as_type<uchar4>(raw.x);
    const uchar4 b1 = as_type<uchar4>(raw.y);
    const uchar4 b2 = as_type<uchar4>(raw.z);
    const uchar4 b3 = as_type<uchar4>(raw.w);
    threadgroup half2* dst2 = reinterpret_cast<threadgroup half2*>(dst_row + d0);
    dst2[0]  = k4_centroids[b0.x];
    dst2[1]  = k4_centroids[b0.y];
    dst2[2]  = k4_centroids[b0.z];
    dst2[3]  = k4_centroids[b0.w];
    dst2[4]  = k4_centroids[b1.x];
    dst2[5]  = k4_centroids[b1.y];
    dst2[6]  = k4_centroids[b1.z];
    dst2[7]  = k4_centroids[b1.w];
    dst2[8]  = k4_centroids[b2.x];
    dst2[9]  = k4_centroids[b2.y];
    dst2[10] = k4_centroids[b2.z];
    dst2[11] = k4_centroids[b2.w];
    dst2[12] = k4_centroids[b3.x];
    dst2[13] = k4_centroids[b3.y];
    dst2[14] = k4_centroids[b3.z];
    dst2[15] = k4_centroids[b3.w];
}

static inline __attribute__((always_inline)) void hq_stage_v3_chunk32(
    device const uchar* pool,
    bool valid,
    ulong v_row_byte,
    uint d0,
    constant half2* v3_centroids,
    threadgroup half* dst_row) {
    threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(dst_row + d0);
    if (!valid) {
        dst4[0] = uint4(0u);
        dst4[1] = uint4(0u);
        dst4[2] = uint4(0u);
        dst4[3] = uint4(0u);
        return;
    }
    const uint chunk = d0 >> 5u;
    device const uchar* cp = pool + v_row_byte + ulong(chunk) * 12ul;
    const uint lo0 = *reinterpret_cast<device const uint*>(cp + 0u);
    const uint lo1 = *reinterpret_cast<device const uint*>(cp + 4u);
    const uint hi  = *reinterpret_cast<device const uint*>(cp + 8u);
    threadgroup half2* dst2 = reinterpret_cast<threadgroup half2*>(dst_row + d0);
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        const uint idx = ((lo0 >> (p * 4u)) & 0x0fu) | (((hi >> (p * 2u)) & 0x03u) << 4u);
        dst2[p] = v3_centroids[idx];
    }
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        const uint idx = ((lo1 >> (p * 4u)) & 0x0fu) | (((hi >> ((p + 8u) * 2u)) & 0x03u) << 4u);
        dst2[8u + p] = v3_centroids[idx];
    }
}

// ---------------------------------------------------------------------------
// 1. Decode / Small-Batch Split-KV (`_r1`, BM=16 Q-heads/TG, 128 threads)
// ---------------------------------------------------------------------------

template <ushort HD>
kernel void attn_decode_tensor_paged_split_hqk4v3_r1_impl(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float2* partial_stats [[buffer(6)]],
    constant HqTensorDecodeParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    static_assert(HD == 128u || HD == 256u, "HD must be 128 or 256");

    constexpr ushort SliceD = HD / 4u;
    constexpr ushort BK = (HD == 128u) ? 32u : 16u;
    constexpr uint ChunksPerRow = uint(HD) / 32u;
    constexpr uint ScSliceElems = 16u * uint(BK);
    constexpr ulong KRowBytes = ulong(HD / 2u);
    constexpr ulong VRowBytes = ulong((uint(HD) / 32u) * 12u);

    const uint kv_head = gid.x / p.groups_per_kv;
    const uint g_sub = gid.x % p.groups_per_kv;
    const uint tok = gid.y;
    const uint split_idx = gid.z;

    if (kv_head >= p.kv_heads || tok >= p.tokens || split_idx >= p.num_splits) {
        return;
    }

    const uint q_head_base = kv_head * p.group_size + g_sub * 16u;
    const uint rem_group = (g_sub * 16u < p.group_size) ? (p.group_size - g_sub * 16u) : 0u;
    const uint valid_q_rows = min(16u, rem_group);
    if (valid_q_rows == 0u) {
        return;
    }

    const uint seq_len = p.offset + tok + 1u;
    const uint k_start = split_idx * p.split_keys;
    const uint k_end = min(k_start + p.split_keys, seq_len);
    const ulong split_head_base =
        (ulong(tok) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(q_head_base);

    if (k_start >= seq_len) {
        if (p.num_splits == 1u) {
            const uint total_elems = valid_q_rows * uint(HD);
            const ulong out_tok_base = ulong(tok) * ulong(p.out_stride);
            for (uint e = tid; e < total_elems; e += 128u) {
                const uint r = e / uint(HD);
                const uint d = e % uint(HD);
                out_or_partial[out_tok_base + ulong(q_head_base + r) * ulong(HD) + ulong(d)] = 0.0f;
            }
        } else if (tid < valid_q_rows) {
            partial_stats[split_head_base + ulong(tid)] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup HqDecodeTgMem<HD, BK> tg_mem;
    threadgroup auto& stage = tg_mem.stage;
    threadgroup half* smem_p = tg_mem.smem_p;

    const uint sg = tid >> 5u;
    const uint ch_d_start = sg * uint(SliceD);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, SliceD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, SliceD, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto kv_slice = tensor(
        &stage.kv_tile[ch_d_start],
        extents<int, SliceD, BK>{},
        array<int, 2>{1, int(HD)});
    auto sc_slice = tensor(
        &stage.sm.sc_exch[sg * ScSliceElems],
        extents<int, BK, 16>{},
        array<int, 2>{1, int(BK)});
    auto p_t = tensor(
        &smem_p[0],
        extents<int, BK, 16>{},
        array<int, 2>{1, int(BK)});

    const ulong q_tok_base = ulong(tok) * ulong(p.q_stride);
    auto ct_q = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
    #define NN_HQ_LOAD_Q(I) \
        { \
            auto idx = ct_q.get_multidimensional_index(ushort(I)); \
            const uint rq = uint(idx[1]); \
            if (rq < valid_q_rows) { \
                const uint dq = ch_d_start + uint(idx[0]); \
                const ulong q_off = q_tok_base + ulong(q_head_base + rq) * ulong(HD) + ulong(dq); \
                ct_q[ushort(I)] = half(q[q_off]); \
            } else { \
                ct_q[ushort(I)] = half(0.0f); \
            } \
        }
    if constexpr (HD == 128u) {
        NN_HQ_CT16(NN_HQ_LOAD_Q)
    } else {
        NN_HQ_CT32(NN_HQ_LOAD_Q)
    }
    #undef NN_HQ_LOAD_Q

    auto ct_o = pv_op.template get_destination_cooperative_tensor<decltype(p_t), decltype(kv_slice), float>();
    #define NN_HQ_ZERO_O(I) ct_o[ushort(I)] = 0.0f;
    if constexpr (HD == 128u) {
        NN_HQ_CT16(NN_HQ_ZERO_O)
    } else {
        NN_HQ_CT32(NN_HQ_ZERO_O)
    }
    #undef NN_HQ_ZERO_O

    const uint load_key = tid / ChunksPerRow;
    const uint load_chunk = tid % ChunksPerRow;
    const uint load_d0 = load_chunk * 32u;

    const uint sm_row = tid >> 3u;
    const uint sm_sub = tid & 7u;
    const float scale_log2 = p.scale * HQ_LOG2E;

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint k_tile = k_start; k_tile < k_end; k_tile += uint(BK)) {
        const uint k_pos = k_tile + load_key;
        const bool key_valid = (k_pos < k_end);

        ulong k_row_byte = 0ul;
        ulong v_row_byte = 0ul;
        float k_sc = 0.0f;
        float v_sc = 0.0f;
        if (key_valid) {
            const uint phys = page_table[k_pos / p.page_size];
            const uint in_page = k_pos % p.page_size;
            const ulong slot_base = ulong(phys) * p.slot_bytes;
            const ulong head_slot = ulong(in_page) * ulong(p.kv_heads) + ulong(kv_head);
            k_row_byte = slot_base + ulong(p.k_data_offset) + head_slot * KRowBytes;
            v_row_byte = slot_base + ulong(p.v_data_offset) + head_slot * VRowBytes;
            k_sc = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset) + head_slot * 2ul));
            v_sc = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset) + head_slot * 2ul));
        }

        // 1. Stage [BK, HD] K4 centroids into half TG tile.
        hq_stage_k4_chunk32(pool, key_valid, k_row_byte, load_d0, k4_centroids, stage.kv_tile + load_key * uint(HD));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute per-slice QK^T on Apple10 MXU.
        auto scores_ct =
            qk_op.template get_destination_cooperative_tensor<decltype(ct_q), decltype(kv_slice), float>();
        qk_op.run(ct_q, kv_slice, scores_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Store per-slice scores + scales into aliased stage.sm.
        scores_ct.store(sc_slice);
        if (load_chunk == 0u) {
            stage.sm.key_valid[load_key] = key_valid ? 1u : 0u;
            stage.sm.k_scale[load_key] = k_sc;
            stage.sm.v_scale[load_key] = v_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online softmax across 8 threads/Q-row.
        uint any_valid = 0u;
        float s0 = -INFINITY;
        float s1 = -INFINITY;
        float s2 = -INFINITY;
        float s3 = -INFINITY;

        #define NN_HQ_REDUCE_SCORE(J, SVAR) \
            { \
                const uint kk = sm_sub + uint(J) * 8u; \
                const uint kv = uint(stage.sm.key_valid[kk]); \
                any_valid |= kv; \
                const uint off = sm_row * uint(BK) + kk; \
                float sc_val = stage.sm.sc_exch[0u * ScSliceElems + off] \
                    + stage.sm.sc_exch[1u * ScSliceElems + off] \
                    + stage.sm.sc_exch[2u * ScSliceElems + off] \
                    + stage.sm.sc_exch[3u * ScSliceElems + off]; \
                sc_val *= stage.sm.k_scale[kk]; \
                (SVAR) = (kv != 0u) ? (sc_val * scale_log2) : -INFINITY; \
            }

        NN_HQ_REDUCE_SCORE(0, s0)
        NN_HQ_REDUCE_SCORE(1, s1)
        if constexpr (BK == 32u) {
            NN_HQ_REDUCE_SCORE(2, s2)
            NN_HQ_REDUCE_SCORE(3, s3)
        }
        #undef NN_HQ_REDUCE_SCORE

        any_valid |= simd_shuffle_xor(any_valid, ushort(1));
        any_valid |= simd_shuffle_xor(any_valid, ushort(2));
        any_valid |= simd_shuffle_xor(any_valid, ushort(4));
        if (sm_row == 0u && sm_sub == 0u) {
            stage.sm.tile_has_valid = any_valid;
        }

        if (sm_row < valid_q_rows && any_valid != 0u) {
            float m_tile = (BK == 32u) ? max(max(s0, s1), max(s2, s3)) : max(s0, s1);
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(1)));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(2)));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(4)));

            if (m_tile == -INFINITY) {
                smem_p[sm_row * uint(BK) + sm_sub] = half(0.0f);
                smem_p[sm_row * uint(BK) + sm_sub + 8u] = half(0.0f);
                if constexpr (BK == 32u) {
                    smem_p[sm_row * uint(BK) + sm_sub + 16u] = half(0.0f);
                    smem_p[sm_row * uint(BK) + sm_sub + 24u] = half(0.0f);
                }
                if (sm_sub == 0u) {
                    stage.sm.row_alpha[sm_row] = 1.0f;
                }
            } else {
                const float m_new = max(running_max, m_tile);
                const float alpha = (running_max == -INFINITY) ? 0.0f : exp2(running_max - m_new);
                float psum = 0.0f;

                #define NN_HQ_EMIT_P(J, SVAR) \
                    { \
                        const uint kk = sm_sub + uint(J) * 8u; \
                        const float pr = ((SVAR) == -INFINITY) ? 0.0f : exp2((SVAR) - m_new); \
                        psum += pr; \
                        smem_p[sm_row * uint(BK) + kk] = \
                            ((SVAR) == -INFINITY) ? half(0.0f) : half(pr * stage.sm.v_scale[kk]); \
                    }

                NN_HQ_EMIT_P(0, s0)
                NN_HQ_EMIT_P(1, s1)
                if constexpr (BK == 32u) {
                    NN_HQ_EMIT_P(2, s2)
                    NN_HQ_EMIT_P(3, s3)
                }
                #undef NN_HQ_EMIT_P

                psum += simd_shuffle_xor(psum, ushort(1));
                psum += simd_shuffle_xor(psum, ushort(2));
                psum += simd_shuffle_xor(psum, ushort(4));

                running_max = m_new;
                running_sum = running_sum * alpha + psum;
                if (sm_sub == 0u) {
                    stage.sm.row_alpha[sm_row] = alpha;
                }
            }
        } else {
            smem_p[sm_row * uint(BK) + sm_sub] = half(0.0f);
            smem_p[sm_row * uint(BK) + sm_sub + 8u] = half(0.0f);
            if constexpr (BK == 32u) {
                smem_p[sm_row * uint(BK) + sm_sub + 16u] = half(0.0f);
                smem_p[sm_row * uint(BK) + sm_sub + 24u] = half(0.0f);
            }
            if (sm_sub == 0u) {
                stage.sm.row_alpha[sm_row] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (stage.sm.tile_has_valid == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // 5. Rescale running FP32 ct_o.
        #define NN_HQ_RESCALE_O(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const float alpha = stage.sm.row_alpha[uint(idx[1])]; \
                if (alpha != 1.0f) { \
                    ct_o[ushort(I)] *= alpha; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_HQ_CT16(NN_HQ_RESCALE_O)
        } else {
            NN_HQ_CT32(NN_HQ_RESCALE_O)
        }
        #undef NN_HQ_RESCALE_O
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Stage [BK, HD] V3 split-plane 4+2 centroids into half TG tile.
        hq_stage_v3_chunk32(pool, key_valid, v_row_byte, load_d0, v3_centroids, stage.kv_tile + load_key * uint(HD));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. Accumulate P @ V in FP32 on Apple10 MXU.
        pv_op.run(p_t, kv_slice, ct_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 8. Epilogue
    if (p.num_splits == 1u) {
        if (sm_sub == 0u && sm_row < valid_q_rows) {
            stage.sm.row_alpha[sm_row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong out_tok_base = ulong(tok) * ulong(p.out_stride);
        #define NN_HQ_STORE_NORM(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const uint ro = uint(idx[1]); \
                if (ro < valid_q_rows) { \
                    const uint d_o = ch_d_start + uint(idx[0]); \
                    const ulong o_off = out_tok_base + ulong(q_head_base + ro) * ulong(HD) + ulong(d_o); \
                    out_or_partial[o_off] = ct_o[ushort(I)] * stage.sm.row_alpha[ro]; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_HQ_CT16(NN_HQ_STORE_NORM)
        } else {
            NN_HQ_CT32(NN_HQ_STORE_NORM)
        }
        #undef NN_HQ_STORE_NORM
    } else {
        if (sm_sub == 0u && sm_row < valid_q_rows) {
            partial_stats[split_head_base + ulong(sm_row)] = float2(running_max, running_sum);
        }

        #define NN_HQ_STORE_PART(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const uint ro = uint(idx[1]); \
                if (ro < valid_q_rows) { \
                    const uint d_o = ch_d_start + uint(idx[0]); \
                    const ulong p_off = (split_head_base + ulong(ro)) * ulong(HD) + ulong(d_o); \
                    out_or_partial[p_off] = ct_o[ushort(I)]; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_HQ_CT16(NN_HQ_STORE_PART)
        } else {
            NN_HQ_CT32(NN_HQ_STORE_PART)
        }
        #undef NN_HQ_STORE_PART
    }
}

// ---------------------------------------------------------------------------
// 2a. GQA-Packed Prefill & Tree Verify: HD = 128 (`_m64`, BM=64, BK=32, 128t)
// ---------------------------------------------------------------------------

template <bool IS_TREE>
static inline void attn_prefill_tensor_paged_split_hqk4v3_gqa128_core(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    constant half2* k4_centroids,
    constant half2* v3_centroids,
    device float* out_or_partial,
    device float2* partial_stats,
    const HqTensorPrefillParams p,
    constant uint* anc_masks,
    threadgroup HqPrefillGqa128TgMem& tg_mem,
    uint3 gid,
    uint tid) {
    constexpr uint HD = 128u;
    constexpr uint BM = 64u;
    constexpr uint BK = 32u;
    constexpr ulong KRowBytes = 64ul;
    constexpr ulong VRowBytes = 48ul;

    if (p.tokens == 0u || p.kv_heads == 0u || p.q_heads == 0u || p.num_splits == 0u) {
        return;
    }
    const uint gqa = p.q_heads / p.kv_heads;
    const uint total_q_rows = p.tokens * gqa;
    const uint num_q_blocks = (total_q_rows + BM - 1u) / BM;
    const uint kv_head = gid.y;
    const uint split_idx = gid.z;
    if (gid.x >= num_q_blocks || kv_head >= p.kv_heads || split_idx >= p.num_splits) {
        return;
    }
    if constexpr (!IS_TREE) {
        (void)anc_masks;
    }

    const uint qb = IS_TREE ? gid.x : (num_q_blocks - 1u - gid.x);
    const uint q_start = qb * BM;
    const uint valid_q_rows = min(BM, total_q_rows - q_start);
    const uint max_seq_len = IS_TREE
        ? (p.offset + p.tokens)
        : (p.offset + ((q_start + valid_q_rows - 1u) / gqa) + 1u);

    const uint k_start = split_idx * p.split_keys;
    const uint k_end = min(k_start + p.split_keys, max_seq_len);

    if (k_start >= k_end) {
        if (p.num_splits == 1u) {
            const uint total_elems = valid_q_rows * HD;
            for (uint e = tid; e < total_elems; e += 128u) {
                const uint r = e / HD;
                const uint d = e % HD;
                const uint q_flat = q_start + r;
                const uint qi = q_flat / gqa;
                const uint qh = kv_head * gqa + (q_flat % gqa);
                out_or_partial[ulong(qi) * ulong(p.out_stride) + ulong(qh) * ulong(HD) + ulong(d)] = 0.0f;
            }
        } else if (tid < valid_q_rows) {
            const uint q_flat = q_start + tid;
            const uint qi = q_flat / gqa;
            const uint qh = kv_head * gqa + (q_flat % gqa);
            const ulong s_off = (ulong(qi) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh);
            partial_stats[s_off] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const ushort sg = ushort(tid >> 5u);     // 0..3 (= band)
    const ushort lane = ushort(tid & 31u);   // 0..31
    const uint band_base = uint(sg) * 16u;
    const bool band_active = (band_base < valid_q_rows);
    const short2 mcoord = hq_mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);     // 0..3
    const uint cy = uint(mcoord.y);          // 0..7

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto kv_t = tensor(
        &tg_mem.kv_tile[0],
        extents<int, 128, 32>{},
        array<int, 2>{1, 128});
    auto p_band = tensor(
        &tg_mem.smem_p[band_base * BK],
        extents<int, 32, 16>{},
        array<int, 2>{1, 32});

    auto ct_q = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
    if (band_active) {
        #define NN_HQ_GQA128_LOAD_Q(I) \
            { \
                auto idx = ct_q.get_multidimensional_index(ushort(I)); \
                const uint rq = band_base + uint(idx[1]); \
                if (rq < valid_q_rows) { \
                    const uint q_flat = q_start + rq; \
                    const uint qi = q_flat / gqa; \
                    const uint qh = kv_head * gqa + (q_flat % gqa); \
                    const uint dq = uint(idx[0]); \
                    const ulong q_off = ulong(qi) * ulong(p.q_stride) + ulong(qh) * ulong(HD) + ulong(dq); \
                    ct_q[ushort(I)] = half(q[q_off]); \
                } else { \
                    ct_q[ushort(I)] = half(0.0f); \
                } \
            }
        NN_HQ_CT64(NN_HQ_GQA128_LOAD_Q)
        #undef NN_HQ_GQA128_LOAD_Q
    }

    auto ct_o = pv_op.template get_destination_cooperative_tensor<decltype(p_band), decltype(kv_t), float>();
    #define NN_HQ_GQA128_ZERO_O(I) ct_o[ushort(I)] = 0.0f;
    NN_HQ_CT64(NN_HQ_GQA128_ZERO_O)
    #undef NN_HQ_GQA128_ZERO_O

    // All 128 threads stage 32 keys x 4 chunks = 128 chunks (0 idle threads).
    const uint load_key = tid >> 2u;
    const uint load_chunk = tid & 3u;
    const uint load_d0 = load_chunk * 32u;

    const uint qr0 = band_base + cy;
    const uint qr1 = qr0 + 8u;
    const bool q_val0 = (qr0 < valid_q_rows);
    const bool q_val1 = (qr1 < valid_q_rows);
    const uint q_flat0 = q_start + qr0;
    const uint q_flat1 = q_start + qr1;
    const uint qi0 = q_val0 ? (q_flat0 / gqa) : 0u;
    const uint qi1 = q_val1 ? (q_flat1 / gqa) : 0u;
    const uint km0 = IS_TREE ? (q_val0 ? anc_masks[qi0] : 0u) : (p.offset + qi0);
    const uint km1 = IS_TREE ? (q_val1 ? anc_masks[qi1] : 0u) : (p.offset + qi1);

    float running_max[2] = {-INFINITY, -INFINITY};
    float running_sum[2] = {0.0f, 0.0f};

    const float scale_log2 = p.scale * HQ_LOG2E;
    const uint k_lo0 = cx * 4u;
    const uint k_hi0 = 16u + cx * 4u;
    threadgroup half4* smem_p4 = reinterpret_cast<threadgroup half4*>(tg_mem.smem_p);

    for (uint k_tile = k_start; k_tile < k_end; k_tile += BK) {
        const uint k_pos = k_tile + load_key;
        const bool key_valid = (k_pos < k_end);
        const uint in_page0 = k_tile % p.page_size;
        const bool same_page = (in_page0 + BK <= p.page_size);
        const uint phys0 = page_table[k_tile / p.page_size];
        ulong k_row_byte = 0ul;
        ulong v_row_byte = 0ul;
        float k_sc = 0.0f;
        float v_sc = 0.0f;
        if (key_valid) {
            const uint phys = same_page ? phys0 : page_table[k_pos / p.page_size];
            const uint in_page = same_page ? (in_page0 + load_key) : (k_pos % p.page_size);
            const ulong slot_base = ulong(phys) * p.slot_bytes;
            const ulong head_slot = ulong(in_page) * ulong(p.kv_heads) + ulong(kv_head);
            k_row_byte = slot_base + ulong(p.k_data_offset) + head_slot * KRowBytes;
            v_row_byte = slot_base + ulong(p.v_data_offset) + head_slot * VRowBytes;
            if (load_chunk == 0u) {
                k_sc = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset) + head_slot * 2ul));
                v_sc = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset) + head_slot * 2ul));
            }
        }

        // 1. Stage [32, 128] K4 centroids + scales (1 chunk/thread).
        hq_stage_k4_chunk32(pool, key_valid, k_row_byte, load_d0, k4_centroids, tg_mem.kv_tile + load_key * HD);
        if (load_chunk == 0u) {
            tg_mem.k_scale[load_key] = k_sc;
            tg_mem.v_scale[load_key] = v_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T on Apple10 MXU + in-register online softmax (zero sc_exch!).
        bool lane_any_rescale = false;
        if (band_active) {
            auto scores_ct =
                qk_op.template get_destination_cooperative_tensor<decltype(ct_q), decltype(kv_t), float>();
            qk_op.run(ct_q, kv_t, scores_ct);

            const float4 sc_quad[4] = {
                float4(scores_ct[0],  scores_ct[1],  scores_ct[2],  scores_ct[3]),
                float4(scores_ct[4],  scores_ct[5],  scores_ct[6],  scores_ct[7]),
                float4(scores_ct[8],  scores_ct[9],  scores_ct[10], scores_ct[11]),
                float4(scores_ct[12], scores_ct[13], scores_ct[14], scores_ct[15]),
            };
            const float4 k_sc_lo = *reinterpret_cast<threadgroup const float4*>(&tg_mem.k_scale[k_lo0]) * scale_log2;
            const float4 k_sc_hi = *reinterpret_cast<threadgroup const float4*>(&tg_mem.k_scale[k_hi0]) * scale_log2;
            const float4 v_sc_lo = *reinterpret_cast<threadgroup const float4*>(&tg_mem.v_scale[k_lo0]);
            const float4 v_sc_hi = *reinterpret_cast<threadgroup const float4*>(&tg_mem.v_scale[k_hi0]);

            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint qr = (r_sub == 0u) ? qr0 : qr1;
                const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                const uint km = (r_sub == 0u) ? km0 : km1;
                const bool row_all_valid = IS_TREE
                    ? (q_val && (k_tile + BK <= p.offset) && (k_tile + BK <= k_end))
                    : (q_val && (k_tile + BK - 1u <= km) && (k_tile + BK <= k_end));

                float4 lv_lo = sc_quad[r_sub] * k_sc_lo;
                float4 lv_hi = sc_quad[2u + r_sub] * k_sc_hi;
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = k_tile + k_lo0 + uint(j);
                        const uint key_hi = k_tile + k_hi0 + uint(j);
                        if constexpr (IS_TREE) {
                            const bool allow_lo = q_val && (key_lo < k_end)
                                && ((key_lo < p.offset)
                                    || ((key_lo - p.offset < p.tokens) && (((km >> (key_lo - p.offset)) & 1u) != 0u)));
                            const bool allow_hi = q_val && (key_hi < k_end)
                                && ((key_hi < p.offset)
                                    || ((key_hi - p.offset < p.tokens) && (((km >> (key_hi - p.offset)) & 1u) != 0u)));
                            if (!allow_lo) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!allow_hi) {
                                lv_hi[j] = -INFINITY;
                            }
                        } else {
                            if (!q_val || key_lo > km || key_lo >= k_end) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!q_val || key_hi > km || key_hi >= k_end) {
                                lv_hi[j] = -INFINITY;
                            }
                        }
                    }
                }

                float m_tile = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(1)));
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(8)));

                if (m_tile == -INFINITY) {
                    smem_p4[qr * 8u + cx] = half4(0.0f);
                    smem_p4[qr * 8u + 4u + cx] = half4(0.0f);
                    if ((lane & 9u) == 0u) {
                        tg_mem.row_alpha[qr] = 1.0f;
                    }
                } else {
                    const bool do_rescale = (running_max[r_sub] != -INFINITY) && (m_tile > running_max[r_sub]);
                    const float m_new = max(running_max[r_sub], m_tile);
                    const float alpha = (running_max[r_sub] == -INFINITY)
                        ? 0.0f
                        : (do_rescale ? exp2(running_max[r_sub] - m_new) : 1.0f);

                    float4 ex_lo;
                    float4 ex_hi;
                    half4 p_lo;
                    half4 p_hi;
                    if (row_all_valid) {
                        ex_lo = exp2(lv_lo - m_new);
                        ex_hi = exp2(lv_hi - m_new);
                        p_lo = half4(ex_lo * v_sc_lo);
                        p_hi = half4(ex_hi * v_sc_hi);
                    } else {
                        ex_lo = float4(
                            (lv_lo.x == -INFINITY) ? 0.0f : exp2(lv_lo.x - m_new),
                            (lv_lo.y == -INFINITY) ? 0.0f : exp2(lv_lo.y - m_new),
                            (lv_lo.z == -INFINITY) ? 0.0f : exp2(lv_lo.z - m_new),
                            (lv_lo.w == -INFINITY) ? 0.0f : exp2(lv_lo.w - m_new));
                        ex_hi = float4(
                            (lv_hi.x == -INFINITY) ? 0.0f : exp2(lv_hi.x - m_new),
                            (lv_hi.y == -INFINITY) ? 0.0f : exp2(lv_hi.y - m_new),
                            (lv_hi.z == -INFINITY) ? 0.0f : exp2(lv_hi.z - m_new),
                            (lv_hi.w == -INFINITY) ? 0.0f : exp2(lv_hi.w - m_new));
                        p_lo = half4(
                            (lv_lo.x == -INFINITY) ? half(0.0f) : half(ex_lo.x * v_sc_lo.x),
                            (lv_lo.y == -INFINITY) ? half(0.0f) : half(ex_lo.y * v_sc_lo.y),
                            (lv_lo.z == -INFINITY) ? half(0.0f) : half(ex_lo.z * v_sc_lo.z),
                            (lv_lo.w == -INFINITY) ? half(0.0f) : half(ex_lo.w * v_sc_lo.w));
                        p_hi = half4(
                            (lv_hi.x == -INFINITY) ? half(0.0f) : half(ex_hi.x * v_sc_hi.x),
                            (lv_hi.y == -INFINITY) ? half(0.0f) : half(ex_hi.y * v_sc_hi.y),
                            (lv_hi.z == -INFINITY) ? half(0.0f) : half(ex_hi.z * v_sc_hi.z),
                            (lv_hi.w == -INFINITY) ? half(0.0f) : half(ex_hi.w * v_sc_hi.w));
                    }
                    float psum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                    psum += simd_shuffle_xor(psum, ushort(1));
                    psum += simd_shuffle_xor(psum, ushort(8));

                    running_max[r_sub] = m_new;
                    running_sum[r_sub] = running_sum[r_sub] * alpha + psum;
                    smem_p4[qr * 8u + cx] = p_lo;
                    smem_p4[qr * 8u + 4u + cx] = p_hi;
                    if ((lane & 9u) == 0u) {
                        tg_mem.row_alpha[qr] = do_rescale ? alpha : 1.0f;
                    }
                    lane_any_rescale = lane_any_rescale || do_rescale;
                }
            }
        }
        const bool band_any_rescale = band_active && simd_any(lane_any_rescale);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Per-band conditional ct_o rescale + stage [32, 128] V3 centroids (1 chunk/thread).
        if (band_any_rescale) {
            #define NN_HQ_GQA128_RESCALE_O(I) \
                { \
                    auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                    const float alpha = tg_mem.row_alpha[band_base + uint(idx[1])]; \
                    if (alpha != 1.0f) { \
                        ct_o[ushort(I)] *= alpha; \
                    } \
                }
            NN_HQ_CT64(NN_HQ_GQA128_RESCALE_O)
            #undef NN_HQ_GQA128_RESCALE_O
        }
        hq_stage_v3_chunk32(pool, key_valid, v_row_byte, load_d0, v3_centroids, tg_mem.kv_tile + load_key * HD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Accumulate P @ V on Apple10 MXU.
        if (band_active) {
            pv_op.run(p_band, kv_t, ct_o);
        }
        if (k_tile + BK < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5. Epilogue
    if (p.num_splits == 1u) {
        if (band_active && (lane & 9u) == 0u) {
            if (q_val0) {
                tg_mem.row_alpha[qr0] = (running_sum[0] > 0.0f) ? (1.0f / running_sum[0]) : 0.0f;
            }
            if (q_val1) {
                tg_mem.row_alpha[qr1] = (running_sum[1] > 0.0f) ? (1.0f / running_sum[1]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (band_active) {
            #define NN_HQ_GQA128_STORE_NORM(I) \
                { \
                    auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                    const uint ro = band_base + uint(idx[1]); \
                    if (ro < valid_q_rows) { \
                        const uint q_flat = q_start + ro; \
                        const uint qi = q_flat / gqa; \
                        const uint qh = kv_head * gqa + (q_flat % gqa); \
                        const uint d_o = uint(idx[0]); \
                        const ulong o_off = ulong(qi) * ulong(p.out_stride) + ulong(qh) * ulong(HD) + ulong(d_o); \
                        out_or_partial[o_off] = ct_o[ushort(I)] * tg_mem.row_alpha[ro]; \
                    } \
                }
            NN_HQ_CT64(NN_HQ_GQA128_STORE_NORM)
            #undef NN_HQ_GQA128_STORE_NORM
        }
    } else {
        if (band_active && (lane & 9u) == 0u) {
            if (q_val0) {
                const uint qh0 = kv_head * gqa + (q_flat0 % gqa);
                const ulong s_off0 = (ulong(qi0) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh0);
                partial_stats[s_off0] = float2(running_max[0], running_sum[0]);
            }
            if (q_val1) {
                const uint qh1 = kv_head * gqa + (q_flat1 % gqa);
                const ulong s_off1 = (ulong(qi1) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh1);
                partial_stats[s_off1] = float2(running_max[1], running_sum[1]);
            }
        }

        if (band_active) {
            #define NN_HQ_GQA128_STORE_PART(I) \
                { \
                    auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                    const uint ro = band_base + uint(idx[1]); \
                    if (ro < valid_q_rows) { \
                        const uint q_flat = q_start + ro; \
                        const uint qi = q_flat / gqa; \
                        const uint qh = kv_head * gqa + (q_flat % gqa); \
                        const uint d_o = uint(idx[0]); \
                        const ulong p_off = ((ulong(qi) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh)) * ulong(HD) + ulong(d_o); \
                        out_or_partial[p_off] = ct_o[ushort(I)]; \
                    } \
                }
            NN_HQ_CT64(NN_HQ_GQA128_STORE_PART)
            #undef NN_HQ_GQA128_STORE_PART
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. GQA-Packed Prefill & Tree Verify: HD = 256 (`_m32`, BM=32, BK=16, 128t)
// ---------------------------------------------------------------------------

template <bool IS_TREE>
static inline void attn_prefill_tensor_paged_split_hqk4v3_gqa256_core(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    constant half2* k4_centroids,
    constant half2* v3_centroids,
    device float* out_or_partial,
    device float2* partial_stats,
    const HqTensorPrefillParams p,
    constant uint* anc_masks,
    threadgroup HqPrefillGqa256TgMem& tg_mem,
    uint3 gid,
    uint tid) {
    constexpr uint HD = 256u;
    constexpr uint BM = 32u;
    constexpr uint BK = 16u;
    constexpr uint SliceD = 128u;
    constexpr uint ScSliceElems = 16u * BK;
    constexpr ulong KRowBytes = 128ul;
    constexpr ulong VRowBytes = 96ul;

    if (p.tokens == 0u || p.kv_heads == 0u || p.q_heads == 0u || p.num_splits == 0u) {
        return;
    }
    const uint gqa = p.q_heads / p.kv_heads;
    const uint total_q_rows = p.tokens * gqa;
    const uint num_q_blocks = (total_q_rows + BM - 1u) / BM;
    const uint kv_head = gid.y;
    const uint split_idx = gid.z;
    if (gid.x >= num_q_blocks || kv_head >= p.kv_heads || split_idx >= p.num_splits) {
        return;
    }
    if constexpr (!IS_TREE) {
        (void)anc_masks;
    }

    const uint qb = IS_TREE ? gid.x : (num_q_blocks - 1u - gid.x);
    const uint q_start = qb * BM;
    const uint valid_q_rows = min(BM, total_q_rows - q_start);
    const uint max_seq_len = IS_TREE
        ? (p.offset + p.tokens)
        : (p.offset + ((q_start + valid_q_rows - 1u) / gqa) + 1u);

    const uint k_start = split_idx * p.split_keys;
    const uint k_end = min(k_start + p.split_keys, max_seq_len);

    if (k_start >= k_end) {
        if (p.num_splits == 1u) {
            const uint total_elems = valid_q_rows * HD;
            for (uint e = tid; e < total_elems; e += 128u) {
                const uint r = e / HD;
                const uint d = e % HD;
                const uint q_flat = q_start + r;
                const uint qi = q_flat / gqa;
                const uint qh = kv_head * gqa + (q_flat % gqa);
                out_or_partial[ulong(qi) * ulong(p.out_stride) + ulong(qh) * ulong(HD) + ulong(d)] = 0.0f;
            }
        } else if (tid < valid_q_rows) {
            const uint q_flat = q_start + tid;
            const uint qi = q_flat / gqa;
            const uint qh = kv_head * gqa + (q_flat % gqa);
            const ulong s_off = (ulong(qi) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh);
            partial_stats[s_off] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const uint sg = tid >> 5u;             // 0..3
    const uint band = sg >> 1u;            // 0 (rows 0..15) or 1 (rows 16..31)
    const uint ch = sg & 1u;               // 0 (dims 0..127) or 1 (dims 128..255)
    const uint band_base = band * 16u;
    const uint ch_d_start = ch * SliceD;
    const bool band_active = (band_base < valid_q_rows);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 128, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto kv_slice = tensor(
        &tg_mem.stage.kv_tile[ch_d_start],
        extents<int, 128, 16>{},
        array<int, 2>{1, 256});
    auto sc_slice = tensor(
        &tg_mem.stage.sc_exch[(band * 2u + ch) * ScSliceElems],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});
    auto p_band = tensor(
        &tg_mem.smem_p[band_base * BK],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});

    auto ct_q = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
    if (band_active) {
        #define NN_HQ_GQA256_LOAD_Q(I) \
            { \
                auto idx = ct_q.get_multidimensional_index(ushort(I)); \
                const uint rq = band_base + uint(idx[1]); \
                if (rq < valid_q_rows) { \
                    const uint q_flat = q_start + rq; \
                    const uint qi = q_flat / gqa; \
                    const uint qh = kv_head * gqa + (q_flat % gqa); \
                    const uint dq = ch_d_start + uint(idx[0]); \
                    const ulong q_off = ulong(qi) * ulong(p.q_stride) + ulong(qh) * ulong(HD) + ulong(dq); \
                    ct_q[ushort(I)] = half(q[q_off]); \
                } else { \
                    ct_q[ushort(I)] = half(0.0f); \
                } \
            }
        NN_HQ_CT64(NN_HQ_GQA256_LOAD_Q)
        #undef NN_HQ_GQA256_LOAD_Q
    }

    auto ct_o = pv_op.template get_destination_cooperative_tensor<decltype(p_band), decltype(kv_slice), float>();
    #define NN_HQ_GQA256_ZERO_O(I) ct_o[ushort(I)] = 0.0f;
    NN_HQ_CT64(NN_HQ_GQA256_ZERO_O)
    #undef NN_HQ_GQA256_ZERO_O

    // All 128 threads stage 16 keys x 8 chunks = 128 chunks (0 idle threads).
    const uint load_key = tid >> 3u;
    const uint load_chunk = tid & 7u;
    const uint load_d0 = load_chunk * 32u;

    // All 128 threads run online softmax: 32 Q-rows x 4 threads/row (contiguous float4/half4).
    const uint sm_row = tid >> 2u;         // 0..31
    const uint sm_sub = tid & 3u;          // 0..3
    const uint sm_band = sm_row >> 4u;     // 0..1
    const uint sm_local_r = sm_row & 15u;  // 0..15
    const uint sm_k0 = sm_sub * 4u;        // 0, 4, 8, 12
    const bool sm_valid_row = (sm_row < valid_q_rows);
    const uint sm_q_flat = q_start + sm_row;
    const uint sm_qi = sm_valid_row ? (sm_q_flat / gqa) : 0u;
    const uint sm_km = IS_TREE ? (sm_valid_row ? anc_masks[sm_qi] : 0u) : (p.offset + sm_qi);

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const float scale_log2 = p.scale * HQ_LOG2E;
    threadgroup half4* smem_p4 = reinterpret_cast<threadgroup half4*>(tg_mem.smem_p);

    for (uint k_tile = k_start; k_tile < k_end; k_tile += BK) {
        const uint k_pos = k_tile + load_key;
        const bool key_valid = (k_pos < k_end);
        const uint in_page0 = k_tile % p.page_size;
        const bool same_page = (in_page0 + BK <= p.page_size);
        const uint phys0 = page_table[k_tile / p.page_size];
        ulong k_row_byte = 0ul;
        ulong v_row_byte = 0ul;
        float k_sc = 0.0f;
        float v_sc = 0.0f;
        if (key_valid) {
            const uint phys = same_page ? phys0 : page_table[k_pos / p.page_size];
            const uint in_page = same_page ? (in_page0 + load_key) : (k_pos % p.page_size);
            const ulong slot_base = ulong(phys) * p.slot_bytes;
            const ulong head_slot = ulong(in_page) * ulong(p.kv_heads) + ulong(kv_head);
            k_row_byte = slot_base + ulong(p.k_data_offset) + head_slot * KRowBytes;
            v_row_byte = slot_base + ulong(p.v_data_offset) + head_slot * VRowBytes;
            if (load_chunk == 0u) {
                k_sc = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset) + head_slot * 2ul));
                v_sc = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset) + head_slot * 2ul));
            }
        }

        // 1. Stage [16, 256] K4 centroids + scales (1 chunk/thread).
        hq_stage_k4_chunk32(pool, key_valid, k_row_byte, load_d0, k4_centroids, tg_mem.stage.kv_tile + load_key * HD);
        if (load_chunk == 0u) {
            tg_mem.k_scale[load_key] = k_sc;
            tg_mem.v_scale[load_key] = v_sc;
        }
        if (tid == 0u) {
            tg_mem.tg_any_rescale = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute per-slice QK^T on Apple10 MXU (2 bands x 2 D-slices).
        auto scores_ct =
            qk_op.template get_destination_cooperative_tensor<decltype(ct_q), decltype(kv_slice), float>();
        if (band_active) {
            qk_op.run(ct_q, kv_slice, scores_ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Store per-slice scores into aliased stage.sc_exch.
        if (band_active) {
            scores_ct.store(sc_slice);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online softmax across 32 rows x 4 threads/row.
        if (sm_valid_row) {
            const uint sc_off0 = (sm_band * 2u + 0u) * ScSliceElems + sm_local_r * BK + sm_k0;
            const uint sc_off1 = (sm_band * 2u + 1u) * ScSliceElems + sm_local_r * BK + sm_k0;
            const float4 s0 = *reinterpret_cast<threadgroup const float4*>(&tg_mem.stage.sc_exch[sc_off0]);
            const float4 s1 = *reinterpret_cast<threadgroup const float4*>(&tg_mem.stage.sc_exch[sc_off1]);
            const float4 k_sc4 = *reinterpret_cast<threadgroup const float4*>(&tg_mem.k_scale[sm_k0]) * scale_log2;
            const float4 v_sc4 = *reinterpret_cast<threadgroup const float4*>(&tg_mem.v_scale[sm_k0]);

            const bool row_all_valid = IS_TREE
                ? ((k_tile + BK <= p.offset) && (k_tile + BK <= k_end))
                : ((k_tile + BK - 1u <= sm_km) && (k_tile + BK <= k_end));

            float4 lv = (s0 + s1) * k_sc4;
            if (!row_all_valid) {
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint key_pos = k_tile + sm_k0 + uint(j);
                    if constexpr (IS_TREE) {
                        const bool allow = (key_pos < k_end)
                            && ((key_pos < p.offset)
                                || ((key_pos - p.offset < p.tokens) && (((sm_km >> (key_pos - p.offset)) & 1u) != 0u)));
                        if (!allow) {
                            lv[j] = -INFINITY;
                        }
                    } else {
                        if (key_pos > sm_km || key_pos >= k_end) {
                            lv[j] = -INFINITY;
                        }
                    }
                }
            }

            float m_tile = max(max(lv.x, lv.y), max(lv.z, lv.w));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(1)));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, ushort(2)));

            if (m_tile == -INFINITY) {
                smem_p4[sm_row * 4u + sm_sub] = half4(0.0f);
                if (sm_sub == 0u) {
                    tg_mem.row_alpha[sm_row] = 1.0f;
                }
            } else {
                const bool do_rescale = (running_max != -INFINITY) && (m_tile > running_max);
                const float m_new = max(running_max, m_tile);
                const float alpha = (running_max == -INFINITY)
                    ? 0.0f
                    : (do_rescale ? exp2(running_max - m_new) : 1.0f);

                float4 ex;
                half4 p4;
                if (row_all_valid) {
                    ex = exp2(lv - m_new);
                    p4 = half4(ex * v_sc4);
                } else {
                    ex = float4(
                        (lv.x == -INFINITY) ? 0.0f : exp2(lv.x - m_new),
                        (lv.y == -INFINITY) ? 0.0f : exp2(lv.y - m_new),
                        (lv.z == -INFINITY) ? 0.0f : exp2(lv.z - m_new),
                        (lv.w == -INFINITY) ? 0.0f : exp2(lv.w - m_new));
                    p4 = half4(
                        (lv.x == -INFINITY) ? half(0.0f) : half(ex.x * v_sc4.x),
                        (lv.y == -INFINITY) ? half(0.0f) : half(ex.y * v_sc4.y),
                        (lv.z == -INFINITY) ? half(0.0f) : half(ex.z * v_sc4.z),
                        (lv.w == -INFINITY) ? half(0.0f) : half(ex.w * v_sc4.w));
                }
                float psum = (ex.x + ex.y) + (ex.z + ex.w);
                psum += simd_shuffle_xor(psum, ushort(1));
                psum += simd_shuffle_xor(psum, ushort(2));

                running_max = m_new;
                running_sum = running_sum * alpha + psum;
                smem_p4[sm_row * 4u + sm_sub] = p4;
                if (sm_sub == 0u) {
                    tg_mem.row_alpha[sm_row] = do_rescale ? alpha : 1.0f;
                    if (do_rescale) {
                        tg_mem.tg_any_rescale = 1u;
                    }
                }
            }
        } else {
            smem_p4[sm_row * 4u + sm_sub] = half4(0.0f);
            if (sm_sub == 0u) {
                tg_mem.row_alpha[sm_row] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Conditional ct_o rescale + stage [16, 256] V3 centroids (1 chunk/thread).
        if (band_active && tg_mem.tg_any_rescale != 0u) {
            #define NN_HQ_GQA256_RESCALE_O(I) \
                { \
                    auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                    const float alpha = tg_mem.row_alpha[band_base + uint(idx[1])]; \
                    if (alpha != 1.0f) { \
                        ct_o[ushort(I)] *= alpha; \
                    } \
                }
            NN_HQ_CT64(NN_HQ_GQA256_RESCALE_O)
            #undef NN_HQ_GQA256_RESCALE_O
        }
        hq_stage_v3_chunk32(pool, key_valid, v_row_byte, load_d0, v3_centroids, tg_mem.stage.kv_tile + load_key * HD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Accumulate P @ V on Apple10 MXU.
        if (band_active) {
            pv_op.run(p_band, kv_slice, ct_o);
        }
        if (k_tile + BK < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 7. Epilogue
    if (p.num_splits == 1u) {
        if (sm_sub == 0u && sm_valid_row) {
            tg_mem.row_alpha[sm_row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (band_active) {
            #define NN_HQ_GQA256_STORE_NORM(I) \
                { \
                    auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                    const uint ro = band_base + uint(idx[1]); \
                    if (ro < valid_q_rows) { \
                        const uint q_flat = q_start + ro; \
                        const uint qi = q_flat / gqa; \
                        const uint qh = kv_head * gqa + (q_flat % gqa); \
                        const uint d_o = ch_d_start + uint(idx[0]); \
                        const ulong o_off = ulong(qi) * ulong(p.out_stride) + ulong(qh) * ulong(HD) + ulong(d_o); \
                        out_or_partial[o_off] = ct_o[ushort(I)] * tg_mem.row_alpha[ro]; \
                    } \
                }
            NN_HQ_CT64(NN_HQ_GQA256_STORE_NORM)
            #undef NN_HQ_GQA256_STORE_NORM
        }
    } else {
        if (sm_sub == 0u && sm_valid_row) {
            const uint qh = kv_head * gqa + (sm_q_flat % gqa);
            const ulong s_off = (ulong(sm_qi) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh);
            partial_stats[s_off] = float2(running_max, running_sum);
        }

        if (band_active) {
            #define NN_HQ_GQA256_STORE_PART(I) \
                { \
                    auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                    const uint ro = band_base + uint(idx[1]); \
                    if (ro < valid_q_rows) { \
                        const uint q_flat = q_start + ro; \
                        const uint qi = q_flat / gqa; \
                        const uint qh = kv_head * gqa + (q_flat % gqa); \
                        const uint d_o = ch_d_start + uint(idx[0]); \
                        const ulong p_off = ((ulong(qi) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh)) * ulong(HD) + ulong(d_o); \
                        out_or_partial[p_off] = ct_o[ushort(I)]; \
                    } \
                }
            NN_HQ_CT64(NN_HQ_GQA256_STORE_PART)
            #undef NN_HQ_GQA256_STORE_PART
        }
    }
}

kernel void attn_prefill_tensor_paged_split_hqk4v3_hd128_m64(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float2* partial_stats [[buffer(6)]],
    constant HqTensorPrefillParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup HqPrefillGqa128TgMem tg_mem;
    attn_prefill_tensor_paged_split_hqk4v3_gqa128_core<false>(
        q, pool, page_table, k4_centroids, v3_centroids, out_or_partial, partial_stats, p, nullptr, tg_mem, gid, tid);
}

kernel void attn_prefill_tensor_paged_split_tree_hqk4v3_hd128_m64(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float2* partial_stats [[buffer(6)]],
    constant HqTensorTreePrefillParams& pt [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup HqPrefillGqa128TgMem tg_mem;
    attn_prefill_tensor_paged_split_hqk4v3_gqa128_core<true>(
        q, pool, page_table, k4_centroids, v3_centroids, out_or_partial, partial_stats, pt.base, pt.anc_masks, tg_mem, gid, tid);
}

kernel void attn_prefill_tensor_paged_split_hqk4v3_hd256_m32(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float2* partial_stats [[buffer(6)]],
    constant HqTensorPrefillParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup HqPrefillGqa256TgMem tg_mem;
    attn_prefill_tensor_paged_split_hqk4v3_gqa256_core<false>(
        q, pool, page_table, k4_centroids, v3_centroids, out_or_partial, partial_stats, p, nullptr, tg_mem, gid, tid);
}

kernel void attn_prefill_tensor_paged_split_tree_hqk4v3_hd256_m32(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float2* partial_stats [[buffer(6)]],
    constant HqTensorTreePrefillParams& pt [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup HqPrefillGqa256TgMem tg_mem;
    attn_prefill_tensor_paged_split_hqk4v3_gqa256_core<true>(
        q, pool, page_table, k4_centroids, v3_centroids, out_or_partial, partial_stats, pt.base, pt.anc_masks, tg_mem, gid, tid);
}

// ---------------------------------------------------------------------------
// 3. Base-2 Split-KV Combine (HD in {128, 256}, up to 64 splits, 128 threads)
// ---------------------------------------------------------------------------

kernel void attn_hqk4v3_tensor_split_combine_f32(
    device const float* partial_out [[buffer(0)]],
    device const float2* partial_stats [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant HqTensorCombineParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint qh = group.x;
    const uint tok = group.y;
    if (qh >= p.q_heads || tok >= p.tokens) {
        return;
    }

    threadgroup float sh_w[64];
    threadgroup float sh_inv_l[1];
    const uint ns = min(p.num_splits, 64u);
    const ulong tok_split_base = ulong(tok) * ulong(p.num_splits);

    if (tid < 32u) {
        const uint s0 = tid;
        const uint s1 = tid + 32u;
        float m0 = -INFINITY;
        float l0 = 0.0f;
        if (s0 < ns) {
            const float2 ml = partial_stats[(tok_split_base + ulong(s0)) * ulong(p.q_heads) + ulong(qh)];
            m0 = ml.x;
            l0 = ml.y;
        }
        float m1 = -INFINITY;
        float l1 = 0.0f;
        if (s1 < ns) {
            const float2 ml = partial_stats[(tok_split_base + ulong(s1)) * ulong(p.q_heads) + ulong(qh)];
            m1 = ml.x;
            l1 = ml.y;
        }
        float gm = max(m0, m1);
        gm = simd_max(gm);

        const float w0 = (s0 < ns && l0 > 0.0f && m0 > -INFINITY && gm > -INFINITY) ? exp2(m0 - gm) : 0.0f;
        const float w1 = (s1 < ns && l1 > 0.0f && m1 > -INFINITY && gm > -INFINITY) ? exp2(m1 - gm) : 0.0f;
        const float gl = simd_sum(l0 * w0 + l1 * w1);

        if (s0 < ns) {
            sh_w[s0] = w0;
        }
        if (s1 < ns) {
            sh_w[s1] = w1;
        }
        if (tid == 0u) {
            sh_inv_l[0] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_l = sh_inv_l[0];
    const ulong out_base = ulong(tok) * ulong(p.out_stride) + ulong(qh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < ns; ++s) {
            const float w = sh_w[s];
            if (w > 0.0f) {
                const ulong p_off = ((tok_split_base + ulong(s)) * ulong(p.q_heads) + ulong(qh)) * 128ul + ulong(tid);
                acc = fma(w, partial_out[p_off], acc);
            }
        }
        out[out_base + ulong(tid)] = acc * inv_l;
    } else {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint s = 0u; s < ns; ++s) {
            const float w = sh_w[s];
            if (w > 0.0f) {
                const ulong p_off = ((tok_split_base + ulong(s)) * ulong(p.q_heads) + ulong(qh)) * 256ul;
                acc0 = fma(w, partial_out[p_off + ulong(tid)], acc0);
                acc1 = fma(w, partial_out[p_off + ulong(tid + 128u)], acc1);
            }
        }
        out[out_base + ulong(tid)] = acc0 * inv_l;
        out[out_base + ulong(tid + 128u)] = acc1 * inv_l;
    }
}

// ---------------------------------------------------------------------------
// Explicit Host-Named Template Instantiations
// ---------------------------------------------------------------------------

using HqTensorDecodeFn = void(
    device const float*,
    device const uchar*,
    device const uint*,
    constant half2*,
    constant half2*,
    device float*,
    device float2*,
    constant HqTensorDecodeParams&,
    uint3,
    uint);

template [[host_name("attn_decode_tensor_paged_split_hqk4v3_hd128_r1")]]
kernel HqTensorDecodeFn attn_decode_tensor_paged_split_hqk4v3_r1_impl<128u>;

template [[host_name("attn_decode_tensor_paged_split_hqk4v3_hd256_r1")]]
kernel HqTensorDecodeFn attn_decode_tensor_paged_split_hqk4v3_r1_impl<256u>;
