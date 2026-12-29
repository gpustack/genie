// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense paged `HqK4V3` attention
// kernels (`genie-tensor.metallib`).
//
// Strictly model-agnostic and geometry-parameterized (`HD in {128, 256}`):
// - Decode (`_r1`, `128` threads = `4` SGs x `SliceD = HD / 4`):
//   Tiles `BM = 16` Q-heads sharing 1 KV-head per TG, amortizing `K4`/`V3`
//   codebook LUT dequantization across GQA head groups.
//   - `HD = 128, BK = 32`: `9,584 B` (`9.36 KiB <= 10.00 KiB`) TG SRAM -> `>= 3` TGs/core
//   - `HD = 256, BK = 16`: `8,704 B` (`8.50 KiB <= 10.00 KiB`) TG SRAM -> `>= 3` TGs/core
// - Chunked Prefill & Speculative Tree Verify (`_m32`, `256` threads = `8` SGs =
//   `2` Q-halves of `16` x `4` `SliceD = HD / 4` slices):
//   Tiles `BM = 32` Q-tokens per `(q_head, k_split)` TG sharing one `[BK, HD]`
//   `half` K/V tile (`0` stack spills, identical per-SG register budget to `_r1`).
//   - `HD = 128, BK = 32`: `18,864 B` (`18.42 KiB <= 32.00 KiB`) TG SRAM
//   - `HD = 256, BK = 16`: `9,504 B` (`9.28 KiB <= 10.00 KiB`) TG SRAM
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

template <ushort HD, ushort BK>
struct alignas(16) HqPrefillTgMem {
    union Stage {
        half kv_tile[uint(BK) * uint(HD)];           //  8,192 B
        struct SoftmaxScratch {
            float sc_exch[2u * 4u * 16u * uint(BK)]; // 16,384 B (HD=128) or 8,192 B (HD=256)
            float row_alpha[32u];                    //    128 B
            float k_scale[uint(BK)];                 //    128 B or 64 B
            float v_scale[uint(BK)];                 //    128 B or 64 B
            uchar key_valid[uint(BK)];               //     32 B or 16 B
            uint tile_has_valid;                     //      4 B
        } sm;
    } stage;
    half smem_p[32u * uint(BK)];                     //  2,048 B (HD=128) or 1,024 B (HD=256)
};

static_assert(sizeof(HqPrefillTgMem<128u, 32u>) <= 32768u,
              "HqK4V3 prefill HD=128 TG SRAM must stay <= 32,768 B");
static_assert(sizeof(HqPrefillTgMem<256u, 16u>) <= 10240u,
              "HqK4V3 prefill HD=256 TG SRAM must stay <= 10,240 B");

#define NN_HQ_CT8(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7)

#define NN_HQ_CT16(OP) \
    NN_HQ_CT8(OP) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define NN_HQ_CT32(OP) \
    NN_HQ_CT16(OP) \
    OP(16) OP(17) OP(18) OP(19) OP(20) OP(21) OP(22) OP(23) \
    OP(24) OP(25) OP(26) OP(27) OP(28) OP(29) OP(30) OP(31)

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
// 2. Chunked Prefill & Tree Verify (`_m32`, BM=32 Q-tokens/TG, 256 threads)
// ---------------------------------------------------------------------------

template <ushort HD, ushort BK, bool IS_TREE>
static inline void attn_prefill_tensor_paged_split_hqk4v3_m32_core(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    constant half2* k4_centroids,
    constant half2* v3_centroids,
    device float* out_or_partial,
    device float2* partial_stats,
    const HqTensorPrefillParams p,
    constant uint* anc_masks,
    threadgroup HqPrefillTgMem<HD, BK>& tg_mem,
    uint3 gid,
    uint tid) {
    static_assert(HD == 128u || HD == 256u, "HD must be 128 or 256");

    constexpr ushort SliceD = HD / 4u;
    constexpr uint ChunksPerRow = uint(HD) / 32u;
    constexpr uint ScSliceElems = 16u * uint(BK);
    constexpr ulong KRowBytes = ulong(HD / 2u);
    constexpr ulong VRowBytes = ulong((uint(HD) / 32u) * 12u);

    const uint q_tile = gid.x;
    const uint qh = gid.y;
    const uint split_idx = gid.z;
    const uint tok_base = q_tile * 32u;

    if (tok_base >= p.tokens || qh >= p.q_heads || split_idx >= p.num_splits) {
        return;
    }

    const uint valid_q_rows = min(32u, p.tokens - tok_base);
    const uint repeat = p.q_heads / p.kv_heads;
    const uint kv_head = qh / repeat;
    const uint max_seq_len = IS_TREE ? (p.offset + p.tokens) : (p.offset + tok_base + valid_q_rows);

    const uint k_start = split_idx * p.split_keys;
    const uint k_end = min(k_start + p.split_keys, max_seq_len);

    if (k_start >= max_seq_len) {
        if (p.num_splits == 1u) {
            for (uint r = 0u; r < valid_q_rows; ++r) {
                const ulong out_base = ulong(tok_base + r) * ulong(p.out_stride) + ulong(qh) * ulong(HD);
                for (uint d = tid; d < uint(HD); d += 256u) {
                    out_or_partial[out_base + ulong(d)] = 0.0f;
                }
            }
        } else if (tid < valid_q_rows) {
            const ulong s_off = (ulong(tok_base + tid) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh);
            partial_stats[s_off] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup auto& stage = tg_mem.stage;
    threadgroup half* smem_p = tg_mem.smem_p;

    const uint sg = tid >> 5u;      // 0..7
    const uint sg_m = sg >> 2u;     // 0 (rows 0..15) or 1 (rows 16..31)
    const uint sg_d = sg & 3u;      // 0..3
    const uint q_half_base = sg_m * 16u;
    const uint ch_d_start = sg_d * uint(SliceD);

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
        &stage.sm.sc_exch[(sg_m * 4u + sg_d) * ScSliceElems],
        extents<int, BK, 16>{},
        array<int, 2>{1, int(BK)});
    auto p_t = tensor(
        &smem_p[q_half_base * uint(BK)],
        extents<int, BK, 16>{},
        array<int, 2>{1, int(BK)});

    // Load 16 Q rows for this simdgroup's (sg_m, sg_d) tile.
    auto ct_q = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
    #define NN_HQ_PRE_LOAD_Q(I) \
        { \
            auto idx = ct_q.get_multidimensional_index(ushort(I)); \
            const uint rq = q_half_base + uint(idx[1]); \
            if (rq < valid_q_rows) { \
                const uint dq = ch_d_start + uint(idx[0]); \
                const ulong q_off = ulong(tok_base + rq) * ulong(p.q_stride) + ulong(qh) * ulong(HD) + ulong(dq); \
                ct_q[ushort(I)] = half(q[q_off]); \
            } else { \
                ct_q[ushort(I)] = half(0.0f); \
            } \
        }
    if constexpr (HD == 128u) {
        NN_HQ_CT16(NN_HQ_PRE_LOAD_Q)
    } else {
        NN_HQ_CT32(NN_HQ_PRE_LOAD_Q)
    }
    #undef NN_HQ_PRE_LOAD_Q

    auto ct_o = pv_op.template get_destination_cooperative_tensor<decltype(p_t), decltype(kv_slice), float>();
    #define NN_HQ_PRE_ZERO_O(I) ct_o[ushort(I)] = 0.0f;
    if constexpr (HD == 128u) {
        NN_HQ_CT16(NN_HQ_PRE_ZERO_O)
    } else {
        NN_HQ_CT32(NN_HQ_PRE_ZERO_O)
    }
    #undef NN_HQ_PRE_ZERO_O

    // First 128 threads stage the 128 32-dim chunks (BK * HD / 32 = 128).
    const bool is_stager = (tid < 128u);
    const uint load_key = is_stager ? (tid / ChunksPerRow) : 0u;
    const uint load_chunk = is_stager ? (tid % ChunksPerRow) : 0u;
    const uint load_d0 = load_chunk * 32u;

    // All 256 threads run online softmax: 32 Q-rows x 8 threads/row.
    const uint sm_row = tid >> 3u;  // 0..31
    const uint sm_sub = tid & 7u;   // 0..7
    const uint sm_half = sm_row >> 4u;
    const uint sm_local_r = sm_row & 15u;
    const uint row_causal_limit = p.offset + tok_base + sm_row;
    const uint row_tree_mask = (IS_TREE && sm_row < valid_q_rows) ? anc_masks[tok_base + sm_row] : 0u;
    const float scale_log2 = p.scale * HQ_LOG2E;

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint k_tile = k_start; k_tile < k_end; k_tile += uint(BK)) {
        ulong k_row_byte = 0ul;
        ulong v_row_byte = 0ul;
        float k_sc = 0.0f;
        float v_sc = 0.0f;
        bool key_valid = false;

        if (is_stager) {
            const uint k_pos = k_tile + load_key;
            key_valid = (k_pos < k_end);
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
            hq_stage_k4_chunk32(pool, key_valid, k_row_byte, load_d0, k4_centroids, stage.kv_tile + load_key * uint(HD));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute QK^T across all 8 simdgroups (2 Q-halves x 4 D-slices).
        auto scores_ct =
            qk_op.template get_destination_cooperative_tensor<decltype(ct_q), decltype(kv_slice), float>();
        qk_op.run(ct_q, kv_slice, scores_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Store per-slice scores + scales.
        scores_ct.store(sc_slice);
        if (is_stager && load_chunk == 0u) {
            stage.sm.key_valid[load_key] = key_valid ? 1u : 0u;
            stage.sm.k_scale[load_key] = k_sc;
            stage.sm.v_scale[load_key] = v_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online softmax with causal or tree ancestor masking.
        float s0 = -INFINITY;
        float s1 = -INFINITY;
        float s2 = -INFINITY;
        float s3 = -INFINITY;

        const uint half_base_sc = sm_half * 4u * ScSliceElems;
        #define NN_HQ_PRE_REDUCE(J, SVAR) \
            { \
                const uint kk = sm_sub + uint(J) * 8u; \
                const uint k_pos = k_tile + kk; \
                bool visible_key = (stage.sm.key_valid[kk] != 0u); \
                if constexpr (IS_TREE) { \
                    if (visible_key && k_pos >= p.offset) { \
                        const uint tree_s = k_pos - p.offset; \
                        visible_key = (tree_s < p.tokens) && (((row_tree_mask >> tree_s) & 1u) != 0u); \
                    } \
                } else { \
                    visible_key = visible_key && (k_pos <= row_causal_limit); \
                } \
                const uint off = sm_local_r * uint(BK) + kk; \
                float sc_val = stage.sm.sc_exch[half_base_sc + 0u * ScSliceElems + off] \
                    + stage.sm.sc_exch[half_base_sc + 1u * ScSliceElems + off] \
                    + stage.sm.sc_exch[half_base_sc + 2u * ScSliceElems + off] \
                    + stage.sm.sc_exch[half_base_sc + 3u * ScSliceElems + off]; \
                sc_val *= stage.sm.k_scale[kk]; \
                (SVAR) = visible_key ? (sc_val * scale_log2) : -INFINITY; \
            }

        NN_HQ_PRE_REDUCE(0, s0)
        NN_HQ_PRE_REDUCE(1, s1)
        if constexpr (BK == 32u) {
            NN_HQ_PRE_REDUCE(2, s2)
            NN_HQ_PRE_REDUCE(3, s3)
        }
        #undef NN_HQ_PRE_REDUCE

        if (sm_row < valid_q_rows) {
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

                #define NN_HQ_PRE_EMIT_P(J, SVAR) \
                    { \
                        const uint kk = sm_sub + uint(J) * 8u; \
                        const float pr = ((SVAR) == -INFINITY) ? 0.0f : exp2((SVAR) - m_new); \
                        psum += pr; \
                        smem_p[sm_row * uint(BK) + kk] = \
                            ((SVAR) == -INFINITY) ? half(0.0f) : half(pr * stage.sm.v_scale[kk]); \
                    }

                NN_HQ_PRE_EMIT_P(0, s0)
                NN_HQ_PRE_EMIT_P(1, s1)
                if constexpr (BK == 32u) {
                    NN_HQ_PRE_EMIT_P(2, s2)
                    NN_HQ_PRE_EMIT_P(3, s3)
                }
                #undef NN_HQ_PRE_EMIT_P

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

        // 5. Rescale running FP32 ct_o.
        #define NN_HQ_PRE_RESCALE_O(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const float alpha = stage.sm.row_alpha[q_half_base + uint(idx[1])]; \
                if (alpha != 1.0f) { \
                    ct_o[ushort(I)] *= alpha; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_HQ_CT16(NN_HQ_PRE_RESCALE_O)
        } else {
            NN_HQ_CT32(NN_HQ_PRE_RESCALE_O)
        }
        #undef NN_HQ_PRE_RESCALE_O
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Stage [BK, HD] V3 tile.
        if (is_stager) {
            hq_stage_v3_chunk32(pool, key_valid, v_row_byte, load_d0, v3_centroids, stage.kv_tile + load_key * uint(HD));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. Accumulate P @ V on Apple10 MXU across all 8 simdgroups.
        pv_op.run(p_t, kv_slice, ct_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 8. Epilogue
    if (p.num_splits == 1u) {
        if (sm_sub == 0u && sm_row < valid_q_rows) {
            stage.sm.row_alpha[sm_row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #define NN_HQ_PRE_STORE_NORM(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const uint ro = q_half_base + uint(idx[1]); \
                if (ro < valid_q_rows) { \
                    const uint d_o = ch_d_start + uint(idx[0]); \
                    const ulong o_off = ulong(tok_base + ro) * ulong(p.out_stride) + ulong(qh) * ulong(HD) + ulong(d_o); \
                    out_or_partial[o_off] = ct_o[ushort(I)] * stage.sm.row_alpha[ro]; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_HQ_CT16(NN_HQ_PRE_STORE_NORM)
        } else {
            NN_HQ_CT32(NN_HQ_PRE_STORE_NORM)
        }
        #undef NN_HQ_PRE_STORE_NORM
    } else {
        if (sm_sub == 0u && sm_row < valid_q_rows) {
            const ulong s_off = (ulong(tok_base + sm_row) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh);
            partial_stats[s_off] = float2(running_max, running_sum);
        }

        #define NN_HQ_PRE_STORE_PART(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const uint ro = q_half_base + uint(idx[1]); \
                if (ro < valid_q_rows) { \
                    const uint d_o = ch_d_start + uint(idx[0]); \
                    const ulong p_off = ((ulong(tok_base + ro) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(qh)) * ulong(HD) + ulong(d_o); \
                    out_or_partial[p_off] = ct_o[ushort(I)]; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_HQ_CT16(NN_HQ_PRE_STORE_PART)
        } else {
            NN_HQ_CT32(NN_HQ_PRE_STORE_PART)
        }
        #undef NN_HQ_PRE_STORE_PART
    }
}

template <ushort HD>
kernel void attn_prefill_tensor_paged_split_hqk4v3_m32_impl(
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
    constexpr ushort BK = (HD == 128u) ? 32u : 16u;
    threadgroup HqPrefillTgMem<HD, BK> tg_mem;
    attn_prefill_tensor_paged_split_hqk4v3_m32_core<HD, BK, false>(
        q, pool, page_table, k4_centroids, v3_centroids, out_or_partial, partial_stats, p, nullptr, tg_mem, gid, tid);
}

template <ushort HD>
kernel void attn_prefill_tensor_paged_split_tree_hqk4v3_m32_impl(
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
    constexpr ushort BK = (HD == 128u) ? 32u : 16u;
    threadgroup HqPrefillTgMem<HD, BK> tg_mem;
    attn_prefill_tensor_paged_split_hqk4v3_m32_core<HD, BK, true>(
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

using HqTensorPrefillFn = void(
    device const float*,
    device const uchar*,
    device const uint*,
    constant half2*,
    constant half2*,
    device float*,
    device float2*,
    constant HqTensorPrefillParams&,
    uint3,
    uint);

using HqTensorTreePrefillFn = void(
    device const float*,
    device const uchar*,
    device const uint*,
    constant half2*,
    constant half2*,
    device float*,
    device float2*,
    constant HqTensorTreePrefillParams&,
    uint3,
    uint);

template [[host_name("attn_decode_tensor_paged_split_hqk4v3_hd128_r1")]]
kernel HqTensorDecodeFn attn_decode_tensor_paged_split_hqk4v3_r1_impl<128u>;

template [[host_name("attn_decode_tensor_paged_split_hqk4v3_hd256_r1")]]
kernel HqTensorDecodeFn attn_decode_tensor_paged_split_hqk4v3_r1_impl<256u>;

template [[host_name("attn_prefill_tensor_paged_split_hqk4v3_hd128_m32")]]
kernel HqTensorPrefillFn attn_prefill_tensor_paged_split_hqk4v3_m32_impl<128u>;

template [[host_name("attn_prefill_tensor_paged_split_hqk4v3_hd256_m32")]]
kernel HqTensorPrefillFn attn_prefill_tensor_paged_split_hqk4v3_m32_impl<256u>;

template [[host_name("attn_prefill_tensor_paged_split_tree_hqk4v3_hd128_m32")]]
kernel HqTensorTreePrefillFn attn_prefill_tensor_paged_split_tree_hqk4v3_m32_impl<128u>;

template [[host_name("attn_prefill_tensor_paged_split_tree_hqk4v3_hd256_m32")]]
kernel HqTensorTreePrefillFn attn_prefill_tensor_paged_split_tree_hqk4v3_m32_impl<256u>;
