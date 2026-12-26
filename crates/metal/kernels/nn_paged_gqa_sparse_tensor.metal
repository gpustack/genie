// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` shape- and `group_size`-general
// paged GQA/MQA causal sparse+dense attention kernels (`genie-tensor.metallib`).
//
// Strictly model-agnostic and geometry-parameterized:
// - Arbitrary `kv_heads >= 1` and `group_size = q_heads / kv_heads >= 1`
//   (`groups_per_kv = ceil(group_size / 16)`, tiling `BM = 16` Q-heads per TG)
// - Both canonical large head dimensions:
//   - `HD = 128`: `4` simdgroups x `SliceD = 32`, `BK = 32` keys/tile,
//     `9,584 B` (`9.36 KiB <= 10.00 KiB`) TG SRAM -> `3` TGs/core (`120` TGs/wave)
//   - `HD = 256`: `4` simdgroups x `SliceD = 64`, `BK = 16` keys/tile,
//     `8,704 B` (`8.50 KiB <= 10.00 KiB`) TG SRAM -> `3-4` TGs/core (`120-160` TGs/wave)
// - Both paged KV formats directly over `KvPagePool`: `Bf16` and per-token/
//   per-KV-head symmetric `Int8` (exact `int8 -> bfloat` staging with `k_scale`
//   and `v_scale` folded into FP32 softmax / `smem_p`)
// - Both dense causal (`use_indices == 0 || seq_len <= topk`) and sparse causal
//   (`use_indices == 1 && seq_len > topk`), supporting shared (`index_kv_stride == 0`)
//   and per-KV-head (`index_kv_stride == topk`) `topk_indices`, optional
//   `key_counts`, `-1` sentinels, causal `uint(pos) < seq_len` masking, and
//   all-masked tile `-INFINITY` NaN guards
// - Both single-lane (`p0 + tok`) and multi-lane ragged (`PagedGqaSparseRowDesc`)
// - Direct normalized FP32 epilogue (`num_splits == 1`) and Split-KV partial +
//   base-2 `(m, l)` combine (`num_splits > 1`, up to `64` splits warp-reduced)
//
// Register & zero-spill contract (`THREADS = 128`, `4` simdgroups, `execution_simdgroup`):
// - Input `cooperative_tensor` requires `execution_simdgroup` in Metal 4 MPP;
//   splitting `HD` across the `4` simdgroups gives each simdgroup `1` `ct_q`
//   (`8-16` VGPRs) and `1` `ct_o` (`16-32` VGPRs) -> `< 80` total VGPRs.
// - All `cooperative_tensor` accesses use compile-time literal indexing
//   (`NN_PGQA_CT16` / `NN_PGQA_CT32`) -> `0` LLVM `alloca` stack spills.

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

constant constexpr uint PGQA_FMT_BF16 = 1u;
constant constexpr uint PGQA_FMT_INT8 = 2u;
constant constexpr float PGQA_LOG2E = 1.4426950408889634f;

struct PagedGqaSparseRowDesc {
    uint seq_len;
    uint page_table_offset;
    uint topk_row;
    uint pad0;
};

struct PagedGqaSparseTensorParams {
    ulong slot_bytes;
    uint k_offset;
    uint v_offset;
    uint k_scale_offset;
    uint v_scale_offset;
    uint q_heads;
    uint kv_heads;
    uint group_size;
    uint groups_per_kv;
    uint q_stride;
    uint out_stride;
    uint page_size;
    uint p0;
    float scale;
    uint topk;
    uint tokens;
    uint use_indices;
    uint use_key_counts;
    uint index_kv_stride;
    uint num_splits;
    uint split_keys;
    uint use_row_descs;
    uint pad0;
};

struct PagedGqaSparseCombineParams {
    uint q_heads;
    uint tokens;
    uint num_splits;
    uint out_stride;
};

template <ushort HD, ushort BK>
struct alignas(16) PagedGqaSparseTgMem {
    union Stage {
        bfloat kv_tile[uint(BK) * uint(HD)];   // 8,192 B for both HD=128 and HD=256
        struct SoftmaxScratch {
            float sc_exch[4u * 16u * uint(BK)]; // 8,192 B (HD=128) or 4,096 B (HD=256)
            float row_alpha[16u];               //    64 B: per-Q-row exp2(m_prev - m_new)
            float k_scale[uint(BK)];            //   128 B (HD=128) or 64 B (HD=256)
            float v_scale[uint(BK)];            //   128 B (HD=128) or 64 B (HD=256)
            uchar key_valid[uint(BK)];          //    32 B (HD=128) or 16 B (HD=256)
            uint tile_has_valid;                //     4 B: non-zero iff any key in tile is valid
        } sm;
    } stage;
    bfloat smem_p[16u * uint(BK)];              // 1,024 B (HD=128) or 512 B (HD=256)
};

static_assert(sizeof(PagedGqaSparseTgMem<128u, 32u>) <= 10240u,
              "HD=128 TG SRAM must stay <= 10,240 B (10.00 KiB) for >= 3 TGs/core");
static_assert(sizeof(PagedGqaSparseTgMem<256u, 16u>) <= 10240u,
              "HD=256 TG SRAM must stay <= 10,240 B (10.00 KiB) for >= 3 TGs/core");

#define NN_PGQA_CT8(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7)

#define NN_PGQA_CT16(OP) \
    NN_PGQA_CT8(OP) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define NN_PGQA_CT32(OP) \
    NN_PGQA_CT16(OP) \
    OP(16) OP(17) OP(18) OP(19) OP(20) OP(21) OP(22) OP(23) \
    OP(24) OP(25) OP(26) OP(27) OP(28) OP(29) OP(30) OP(31)

template <uint FMT>
static inline __attribute__((always_inline)) void pgqa_stage_chunk32(
    device const uchar* pool,
    bool valid,
    ulong row_byte,
    uint d0,
    threadgroup bfloat* dst_row) {
    threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(dst_row + d0);
    if (!valid) {
        dst4[0] = uint4(0u);
        dst4[1] = uint4(0u);
        dst4[2] = uint4(0u);
        dst4[3] = uint4(0u);
        return;
    }
    if constexpr (FMT == PGQA_FMT_BF16) {
        device const uint4* src4 =
            reinterpret_cast<device const uint4*>(pool + row_byte + ulong(d0) * 2ul);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
        dst4[2] = src4[2];
        dst4[3] = src4[3];
    } else {
        // Exact integer conversion: `int8_t` in `[-127, 127]` represents bit-exactly
        // in `bfloat` (7 mantissa bits); `k_scale` / `v_scale` are folded in FP32 softmax.
        device const uint4* src4 =
            reinterpret_cast<device const uint4*>(pool + row_byte + ulong(d0));
        const uint4 r0 = src4[0];
        const uint4 r1 = src4[1];
        threadgroup bfloat4* dst_bf4 = reinterpret_cast<threadgroup bfloat4*>(dst_row + d0);
        dst_bf4[0] = bfloat4(float4(as_type<char4>(r0.x)));
        dst_bf4[1] = bfloat4(float4(as_type<char4>(r0.y)));
        dst_bf4[2] = bfloat4(float4(as_type<char4>(r0.z)));
        dst_bf4[3] = bfloat4(float4(as_type<char4>(r0.w)));
        dst_bf4[4] = bfloat4(float4(as_type<char4>(r1.x)));
        dst_bf4[5] = bfloat4(float4(as_type<char4>(r1.y)));
        dst_bf4[6] = bfloat4(float4(as_type<char4>(r1.z)));
        dst_bf4[7] = bfloat4(float4(as_type<char4>(r1.w)));
    }
}

template <ushort HD, uint FMT>
kernel void attn_paged_gqa_sparse_tensor_impl(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device const int* topk_indices [[buffer(3)]],
    device const uint* key_counts [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float2* partial_stats [[buffer(6)]],
    constant PagedGqaSparseTensorParams& p [[buffer(7)]],
    device const PagedGqaSparseRowDesc* row_descs [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    static_assert(HD == 128u || HD == 256u, "HD must be 128 or 256");

    constexpr ushort SliceD = HD / 4u;             // 32 (HD=128) or 64 (HD=256)
    constexpr ushort BK = (HD == 128u) ? 32u : 16u;
    constexpr uint ChunksPerRow = uint(HD) / 32u;  // 4 (HD=128) or 8 (HD=256)
    constexpr uint ScSliceElems = 16u * uint(BK);  // 512 (HD=128) or 256 (HD=256)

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

    uint seq_len;
    uint pt_off;
    uint topk_row;
    if (p.use_row_descs != 0u) {
        const PagedGqaSparseRowDesc rd = row_descs[tok];
        seq_len = rd.seq_len;
        pt_off = rd.page_table_offset;
        topk_row = rd.topk_row;
    } else {
        seq_len = p.p0 + tok + 1u;
        pt_off = 0u;
        topk_row = tok;
    }

    const bool is_sparse = (p.use_indices != 0u) && (seq_len > p.topk);
    const ulong count_idx = (p.index_kv_stride != 0u)
        ? (ulong(topk_row) * ulong(p.kv_heads) + ulong(kv_head))
        : ulong(topk_row);
    const uint attend_len = is_sparse
        ? ((p.use_key_counts != 0u) ? min(p.topk, key_counts[count_idx]) : p.topk)
        : seq_len;

    const uint k_start = split_idx * p.split_keys;
    const uint k_end = min(k_start + p.split_keys, attend_len);

    const ulong split_head_base =
        (ulong(tok) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.q_heads) + ulong(q_head_base);

    // Early split exit when this split owns zero keys.
    if (k_start >= attend_len) {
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

    threadgroup PagedGqaSparseTgMem<HD, BK> tg_mem;
    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p = tg_mem.smem_p;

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

    // Load `Q [valid_q_rows, SliceD]` into per-simdgroup cooperative tensor registers.
    const ulong q_tok_base = ulong(tok) * ulong(p.q_stride);
    auto ct_q = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    #define NN_PGQA_LOAD_Q(I) \
        { \
            auto idx = ct_q.get_multidimensional_index(ushort(I)); \
            const uint rq = uint(idx[1]); \
            if (rq < valid_q_rows) { \
                const uint dq = ch_d_start + uint(idx[0]); \
                const ulong q_off = q_tok_base + ulong(q_head_base + rq) * ulong(HD) + ulong(dq); \
                ct_q[ushort(I)] = bfloat(q[q_off]); \
            } else { \
                ct_q[ushort(I)] = bfloat(0.0f); \
            } \
        }
    if constexpr (HD == 128u) {
        NN_PGQA_CT16(NN_PGQA_LOAD_Q)
    } else {
        NN_PGQA_CT32(NN_PGQA_LOAD_Q)
    }
    #undef NN_PGQA_LOAD_Q

    // Zero per-simdgroup FP32 output accumulator in registers (`16` or `32` VGPRs).
    auto ct_o = pv_op.template get_destination_cooperative_tensor<decltype(p_t), decltype(kv_slice), float>();
    #define NN_PGQA_ZERO_O(I) ct_o[ushort(I)] = 0.0f;
    if constexpr (HD == 128u) {
        NN_PGQA_CT16(NN_PGQA_ZERO_O)
    } else {
        NN_PGQA_CT32(NN_PGQA_ZERO_O)
    }
    #undef NN_PGQA_ZERO_O

    // Cooperative KV staging coordinates: each thread owns 1 key row and 32 contiguous dims.
    const uint load_key = tid / ChunksPerRow;          // 0..BK-1
    const uint load_chunk = tid % ChunksPerRow;        // 0..ChunksPerRow-1
    const uint load_d0 = load_chunk * 32u;

    // Softmax coordinates: 8 threads per Q-row (`16` Q-rows across `128` threads).
    const uint sm_row = tid >> 3u;                     // 0..15
    const uint sm_sub = tid & 7u;                      // 0..7

    device const uint* pt = page_table + ulong(pt_off);
    const ulong idx_base = (p.index_kv_stride != 0u)
        ? ((ulong(topk_row) * ulong(p.kv_heads) + ulong(kv_head)) * ulong(p.topk))
        : (ulong(topk_row) * ulong(p.topk));
    const ulong hbytes = (FMT == PGQA_FMT_BF16) ? (ulong(HD) * 2ul) : ulong(HD);
    const float scale_log2 = p.scale * PGQA_LOG2E;

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint k_tile = k_start; k_tile < k_end; k_tile += uint(BK)) {
        const uint k_idx = k_tile + load_key;
        int raw_pos = -1;
        if (k_idx < k_end) {
            raw_pos = is_sparse ? topk_indices[idx_base + ulong(k_idx)] : int(k_idx);
        }
        const bool key_valid = (raw_pos >= 0) && (uint(raw_pos) < seq_len);

        ulong k_row_byte = 0ul;
        ulong v_row_byte = 0ul;
        float k_sc = 1.0f;
        float v_sc = 1.0f;
        if (key_valid) {
            const uint upos = uint(raw_pos);
            const uint phys = pt[upos / p.page_size];
            const uint in_page = upos % p.page_size;
            const ulong slot_base = ulong(phys) * p.slot_bytes;
            const ulong head_slot = ulong(in_page * p.kv_heads + kv_head);
            const ulong kv_row_off = head_slot * hbytes;
            k_row_byte = slot_base + ulong(p.k_offset) + kv_row_off;
            v_row_byte = slot_base + ulong(p.v_offset) + kv_row_off;
            if constexpr (FMT == PGQA_FMT_INT8) {
                k_sc = *reinterpret_cast<device const float*>(
                    pool + slot_base + ulong(p.k_scale_offset) + head_slot * 4ul);
                v_sc = *reinterpret_cast<device const float*>(
                    pool + slot_base + ulong(p.v_scale_offset) + head_slot * 4ul);
            }
        }

        // 1. Stage full `[BK, HD]` K tile in one coalesced pass.
        pgqa_stage_chunk32<FMT>(pool, key_valid, k_row_byte, load_d0, stage.kv_tile + load_key * uint(HD));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute per-slice `QK^T` (`16 x BK`) on Apple10 MXU (`4` parallel slices).
        auto scores_ct =
            qk_op.template get_destination_cooperative_tensor<decltype(ct_q), decltype(kv_slice), float>();
        qk_op.run(ct_q, kv_slice, scores_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Store per-slice scores + per-key validity/scales into aliased `stage.sm`.
        scores_ct.store(sc_slice);
        if (load_chunk == 0u) {
            stage.sm.key_valid[load_key] = key_valid ? 1u : 0u;
            if constexpr (FMT == PGQA_FMT_INT8) {
                stage.sm.k_scale[load_key] = k_sc;
                stage.sm.v_scale[load_key] = v_sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Register-resident 8-thread-per-row FP32 online softmax (`exp2`).
        uint any_valid = 0u;
        float s0 = -INFINITY;
        float s1 = -INFINITY;
        float s2 = -INFINITY;
        float s3 = -INFINITY;

        #define NN_PGQA_REDUCE_SCORE(J, SVAR) \
            { \
                const uint kk = sm_sub + uint(J) * 8u; \
                const uint kv = uint(stage.sm.key_valid[kk]); \
                any_valid |= kv; \
                const uint off = sm_row * uint(BK) + kk; \
                float sc_val = stage.sm.sc_exch[0u * ScSliceElems + off] \
                    + stage.sm.sc_exch[1u * ScSliceElems + off] \
                    + stage.sm.sc_exch[2u * ScSliceElems + off] \
                    + stage.sm.sc_exch[3u * ScSliceElems + off]; \
                if constexpr (FMT == PGQA_FMT_INT8) { \
                    sc_val *= stage.sm.k_scale[kk]; \
                } \
                (SVAR) = (kv != 0u) ? (sc_val * scale_log2) : -INFINITY; \
            }

        NN_PGQA_REDUCE_SCORE(0, s0)
        NN_PGQA_REDUCE_SCORE(1, s1)
        if constexpr (BK == 32u) {
            NN_PGQA_REDUCE_SCORE(2, s2)
            NN_PGQA_REDUCE_SCORE(3, s3)
        }
        #undef NN_PGQA_REDUCE_SCORE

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
                smem_p[sm_row * uint(BK) + sm_sub] = bfloat(0.0f);
                smem_p[sm_row * uint(BK) + sm_sub + 8u] = bfloat(0.0f);
                if constexpr (BK == 32u) {
                    smem_p[sm_row * uint(BK) + sm_sub + 16u] = bfloat(0.0f);
                    smem_p[sm_row * uint(BK) + sm_sub + 24u] = bfloat(0.0f);
                }
                if (sm_sub == 0u) {
                    stage.sm.row_alpha[sm_row] = 1.0f;
                }
            } else {
                const float m_new = max(running_max, m_tile);
                const float alpha = (running_max == -INFINITY) ? 0.0f : exp2(running_max - m_new);
                float psum = 0.0f;

                #define NN_PGQA_EMIT_P(J, SVAR) \
                    { \
                        const uint kk = sm_sub + uint(J) * 8u; \
                        const float pr = ((SVAR) == -INFINITY) ? 0.0f : exp2((SVAR) - m_new); \
                        psum += pr; \
                        if constexpr (FMT == PGQA_FMT_INT8) { \
                            smem_p[sm_row * uint(BK) + kk] = bfloat(pr * stage.sm.v_scale[kk]); \
                        } else { \
                            smem_p[sm_row * uint(BK) + kk] = bfloat(pr); \
                        } \
                    }

                NN_PGQA_EMIT_P(0, s0)
                NN_PGQA_EMIT_P(1, s1)
                if constexpr (BK == 32u) {
                    NN_PGQA_EMIT_P(2, s2)
                    NN_PGQA_EMIT_P(3, s3)
                }
                #undef NN_PGQA_EMIT_P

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
            smem_p[sm_row * uint(BK) + sm_sub] = bfloat(0.0f);
            smem_p[sm_row * uint(BK) + sm_sub + 8u] = bfloat(0.0f);
            if constexpr (BK == 32u) {
                smem_p[sm_row * uint(BK) + sm_sub + 16u] = bfloat(0.0f);
                smem_p[sm_row * uint(BK) + sm_sub + 24u] = bfloat(0.0f);
            }
            if (sm_sub == 0u) {
                stage.sm.row_alpha[sm_row] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Skip rescale, V load, and PV completely on all-masked tiles (e.g. all `-1` sentinels).
        if (stage.sm.tile_has_valid == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // 5. Rescale running FP32 `ct_o` before overwriting `stage.kv_tile` with V.
        #define NN_PGQA_RESCALE_O(I) \
            { \
                auto idx = ct_o.get_multidimensional_index(ushort(I)); \
                const float alpha = stage.sm.row_alpha[uint(idx[1])]; \
                if (alpha != 1.0f) { \
                    ct_o[ushort(I)] *= alpha; \
                } \
            }
        if constexpr (HD == 128u) {
            NN_PGQA_CT16(NN_PGQA_RESCALE_O)
        } else {
            NN_PGQA_CT32(NN_PGQA_RESCALE_O)
        }
        #undef NN_PGQA_RESCALE_O
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Stage full `[BK, HD]` V tile reusing cached `v_row_byte` / `key_valid`.
        pgqa_stage_chunk32<FMT>(pool, key_valid, v_row_byte, load_d0, stage.kv_tile + load_key * uint(HD));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. Accumulate `P @ V` (`16 x SliceD`) in FP32 on Apple10 MXU (`4` parallel slices).
        pv_op.run(p_t, kv_slice, ct_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 8. Epilogue: direct normalized output (`num_splits == 1`) or Split-KV partial + `(m, l)`.
    if (p.num_splits == 1u) {
        if (sm_sub == 0u && sm_row < valid_q_rows) {
            stage.sm.row_alpha[sm_row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong out_tok_base = ulong(tok) * ulong(p.out_stride);
        #define NN_PGQA_STORE_NORM(I) \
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
            NN_PGQA_CT16(NN_PGQA_STORE_NORM)
        } else {
            NN_PGQA_CT32(NN_PGQA_STORE_NORM)
        }
        #undef NN_PGQA_STORE_NORM
    } else {
        if (sm_sub == 0u && sm_row < valid_q_rows) {
            partial_stats[split_head_base + ulong(sm_row)] = float2(running_max, running_sum);
        }

        #define NN_PGQA_STORE_PART(I) \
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
            NN_PGQA_CT16(NN_PGQA_STORE_PART)
        } else {
            NN_PGQA_CT32(NN_PGQA_STORE_PART)
        }
        #undef NN_PGQA_STORE_PART
    }
}

using PagedGqaSparseTensorFn = void(
    device const float*,
    device const uchar*,
    device const uint*,
    device const int*,
    device const uint*,
    device float*,
    device float2*,
    constant PagedGqaSparseTensorParams&,
    device const PagedGqaSparseRowDesc*,
    uint3,
    uint);

template [[host_name("attn_paged_gqa_sparse_tensor_hd128_bf16")]]
kernel PagedGqaSparseTensorFn attn_paged_gqa_sparse_tensor_impl<128u, PGQA_FMT_BF16>;

template [[host_name("attn_paged_gqa_sparse_tensor_hd128_int8")]]
kernel PagedGqaSparseTensorFn attn_paged_gqa_sparse_tensor_impl<128u, PGQA_FMT_INT8>;

template [[host_name("attn_paged_gqa_sparse_tensor_hd256_bf16")]]
kernel PagedGqaSparseTensorFn attn_paged_gqa_sparse_tensor_impl<256u, PGQA_FMT_BF16>;

template [[host_name("attn_paged_gqa_sparse_tensor_hd256_int8")]]
kernel PagedGqaSparseTensorFn attn_paged_gqa_sparse_tensor_impl<256u, PGQA_FMT_INT8>;

// ---------------------------------------------------------------------------
// Split-KV Base-2 Online Softmax Combine (`HD = 128` & `HD = 256`, `splits <= 64`)
// Grid: `(q_heads, tokens)`, `THREADS = 128`.
// ---------------------------------------------------------------------------
template <ushort HD>
kernel void attn_paged_gqa_sparse_split_combine_impl(
    device const float* partial_out [[buffer(0)]],
    device const float2* partial_stats [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PagedGqaSparseCombineParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    static_assert(HD == 128u || HD == 256u, "HD must be 128 or 256");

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

        const float w0 = (s0 < ns && l0 > 0.0f && m0 > -INFINITY && gm > -INFINITY)
            ? exp2(m0 - gm)
            : 0.0f;
        const float w1 = (s1 < ns && l1 > 0.0f && m1 > -INFINITY && gm > -INFINITY)
            ? exp2(m1 - gm)
            : 0.0f;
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
    const ulong out_base = ulong(tok) * ulong(p.out_stride) + ulong(qh) * ulong(HD);

    if constexpr (HD == 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < ns; ++s) {
            const float w = sh_w[s];
            if (w > 0.0f) {
                const ulong p_off =
                    ((tok_split_base + ulong(s)) * ulong(p.q_heads) + ulong(qh)) * 128ul + ulong(tid);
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
                const ulong p_off =
                    ((tok_split_base + ulong(s)) * ulong(p.q_heads) + ulong(qh)) * 256ul;
                acc0 = fma(w, partial_out[p_off + ulong(tid)], acc0);
                acc1 = fma(w, partial_out[p_off + ulong(tid + 128u)], acc1);
            }
        }
        out[out_base + ulong(tid)] = acc0 * inv_l;
        out[out_base + ulong(tid + 128u)] = acc1 * inv_l;
    }
}

using PagedGqaSparseCombineFn = void(
    device const float*,
    device const float2*,
    device float*,
    constant PagedGqaSparseCombineParams&,
    uint2,
    uint);

template [[host_name("attn_paged_gqa_sparse_split_combine_hd128_f32")]]
kernel PagedGqaSparseCombineFn attn_paged_gqa_sparse_split_combine_impl<128u>;

template [[host_name("attn_paged_gqa_sparse_split_combine_hd256_f32")]]
kernel PagedGqaSparseCombineFn attn_paged_gqa_sparse_split_combine_impl<256u>;
