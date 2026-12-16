// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` block-sparse causal GQA kernels
// (`genie-tensor.metallib`), strictly model-agnostic and shape-parameterized.
//
// Kernels:
// - `block_sparse_gqa_tensor_hd256_{bf16,int8}` (`DepthSlices = 4`, `SliceD = 64`,
//   `128` threads = `4` warps/TG, `8,704 B` = `8.50 KiB` TG SRAM -> `4` TGs/core)
// - `block_sparse_gqa_tensor_hd256_{bf16,int8}_r8` (`M_tok = 8` tile-union over
//   `8` consecutive query rows x `8` GQA heads = `64` fused Q-rows, `BN = 32`,
//   `execution_simdgroups<8>`, `256` threads = `8` warps/TG, `28.31 KiB` TG SRAM)
// - `block_sparse_gqa_tensor_hd128_{bf16,int8}` (`DepthSlices = 2`, `SliceD = 64`,
//   `64` threads = `2` warps/TG, `4,608 B` = `4.50 KiB` TG SRAM)
// - `block_pool_rmsnorm_mrope_bf16`, `block_indexer_q_{,f32_}rmsnorm_mrope_bf16`,
//   `block_indexer_score_bf16`, `block_indexer_score_tensor_bf16` (BF16 block
//   indexer pooling/norm/MRoPE and scoring pipeline)
//
// Each threadgroup processes up to `16` query heads sharing one `(token, kv_head)`
// (so every GQA head shares the exact same selected block indices and K/V tile
// loads), keeps `Q` and FP32 `out_acc` strictly in `32`-element cooperative
// tensor registers (`NN_BS_CT32` constant-index unrolling avoids the Metal 4
// `get_capacity()` loop trap), performs 16-lane `simd_shuffle_xor` FP32 online
// softmax (`exp2`), and supports both `splits == 1` (direct normalized output)
// and `splits > 1` (writing unnormalized partials + base-2 `(max, sum)` for
// `block_sparse_gqa_split_combine`).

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

constant uint BS_TENSOR_FMT_BF16 = 1u;
constant uint BS_TENSOR_FMT_INT8 = 2u;
constant float BS_TENSOR_LOG2E = 1.4426950408889634f;

struct BlockSparseGqaSplitParams {
    uint tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint topk_blocks;
    uint block_size;
    uint cache_len;
    uint kv_row_bytes;
    uint kv_scales_offset;
    uint splits;
    uint blocks_per_split;
    float scale;
};

struct BlockSparseGqaTreeParams {
    BlockSparseGqaSplitParams base;
    uint tree_base;
    uint anc_masks[16];
};

#define NN_BS_CT8(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7)

#define NN_BS_CT16(OP) \
    NN_BS_CT8(OP) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define NN_BS_CT32(OP) \
    NN_BS_CT16(OP) \
    OP(16) OP(17) OP(18) OP(19) OP(20) OP(21) OP(22) OP(23) \
    OP(24) OP(25) OP(26) OP(27) OP(28) OP(29) OP(30) OP(31)

#define NN_BS_CT64(OP) \
    NN_BS_CT32(OP) \
    OP(32) OP(33) OP(34) OP(35) OP(36) OP(37) OP(38) OP(39) \
    OP(40) OP(41) OP(42) OP(43) OP(44) OP(45) OP(46) OP(47) \
    OP(48) OP(49) OP(50) OP(51) OP(52) OP(53) OP(54) OP(55) \
    OP(56) OP(57) OP(58) OP(59) OP(60) OP(61) OP(62) OP(63)

template <ushort HD>
struct BlockSparseTensorTgMem {
    union Stage {
        bfloat kv_tile[16u * uint(HD)];
        struct {
            float sc_exch[(uint(HD) / 64u) * 16u * 16u];
            float row_meta[16u];
        } sm;
    } stage;
    bfloat smem_p[16u * 16u];
};

static inline float bs_tensor_bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline int bs_resolve_key_pos(
    uint k_idx,
    uint sel_keys,
    uint total_keys,
    uint blk_start,
    uint block_size,
    int tail_start,
    int valid_end,
    device const int* tok_blocks) {
    if (k_idx < sel_keys) {
        const uint slot = (block_size == 4u)
            ? (blk_start + (k_idx >> 2u))
            : (blk_start + (k_idx / block_size));
        const uint in_blk = (block_size == 4u)
            ? (k_idx & 3u)
            : (k_idx % block_size);
        const int b = tok_blocks[slot];
        if (b < 0) {
            return -1;
        }
        const int kp = b * int(block_size) + int(in_blk);
        return (kp >= 0 && kp < valid_end) ? kp : -1;
    }
    if (k_idx < total_keys) {
        const int kp = tail_start + int(k_idx - sel_keys);
        return (kp >= 0 && kp < valid_end) ? kp : -1;
    }
    return -1;
}

template <uint FMT, ushort HD>
static inline __attribute__((always_inline)) void bs_stage_kv_chunk32(
    device const uchar* cache,
    int kp,
    ulong row_stride,
    uint scales_off,
    uint kv_head,
    uint d0,
    threadgroup bfloat* dst_row) {
    threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(dst_row + d0);
    if (kp < 0) {
        dst4[0] = uint4(0u);
        dst4[1] = uint4(0u);
        dst4[2] = uint4(0u);
        dst4[3] = uint4(0u);
        return;
    }
    const ulong row_byte = ulong(kp) * row_stride;
    if constexpr (FMT == BS_TENSOR_FMT_BF16) {
        device const uint4* src4 = reinterpret_cast<device const uint4*>(
            cache + row_byte + ulong(kv_head * uint(HD) + d0) * 2ul);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
        dst4[2] = src4[2];
        dst4[3] = src4[3];
    } else {
        // Block-32 Int8: `d0` is aligned to 32 so all 32 elements share 1 bf16 scale.
        const uint scale_idx = (kv_head * uint(HD) + d0) >> 5u;
        const ushort sbits =
            reinterpret_cast<device const ushort*>(cache + row_byte + ulong(scales_off))[scale_idx];
        const float sc = bs_tensor_bf16_bits_to_f32(sbits);
        device const uint4* src4 = reinterpret_cast<device const uint4*>(
            cache + row_byte + ulong(kv_head * uint(HD) + d0));
        const uint4 r0 = src4[0];
        const uint4 r1 = src4[1];
        threadgroup bfloat4* dst_bf4 = reinterpret_cast<threadgroup bfloat4*>(dst_row + d0);
        dst_bf4[0] = bfloat4(float4(as_type<char4>(r0.x)) * sc);
        dst_bf4[1] = bfloat4(float4(as_type<char4>(r0.y)) * sc);
        dst_bf4[2] = bfloat4(float4(as_type<char4>(r0.z)) * sc);
        dst_bf4[3] = bfloat4(float4(as_type<char4>(r0.w)) * sc);
        dst_bf4[4] = bfloat4(float4(as_type<char4>(r1.x)) * sc);
        dst_bf4[5] = bfloat4(float4(as_type<char4>(r1.y)) * sc);
        dst_bf4[6] = bfloat4(float4(as_type<char4>(r1.z)) * sc);
        dst_bf4[7] = bfloat4(float4(as_type<char4>(r1.w)) * sc);
    }
}

template <ushort HD, uint FMT, bool IS_TREE = false>
static inline void block_sparse_gqa_tensor_core(
    device const float* q,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const int* block_indices,
    device const int* query_ends,
    device float* out_or_partial,
    device float* meta,
    constant BlockSparseGqaSplitParams& p,
    uint tree_base,
    uint anc_mask,
    threadgroup BlockSparseTensorTgMem<HD>& tg_mem,
    uint2 group,
    uint tid) {
    constexpr ushort SliceD = 64u;
    constexpr ushort DepthSlices = HD / SliceD;
    constexpr ushort ChunksPerRow = HD / 32u; // 8 (HD=256) or 4 (HD=128)
    constexpr ushort RowsPerSoftmaxPass = (DepthSlices * 32u) / 16u; // 8 (HD=256) or 4 (HD=128)
    constexpr ushort SoftmaxPasses = 16u / RowsPerSoftmaxPass;       // 2 (HD=256) or 4 (HD=128)

    static_assert(sizeof(BlockSparseTensorTgMem<256u>) <= 8720u,
                  "HD=256 TG SRAM must stay <= 8,720 B (8.52 KiB) for 4 TGs/core on Apple10");

    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint q_groups = (gqa + 15u) >> 4u;
    const uint kv_head = group.x / q_groups;
    const uint qg = group.x % q_groups;
    const uint splits = max(p.splits, 1u);
    const uint t = group.y / splits;
    const uint split = group.y % splits;

    if (kv_head >= p.num_kv_heads || t >= p.tokens || split >= splits || p.head_dim != uint(HD)) {
        return;
    }

    const uint q_head_base = kv_head * gqa + qg * 16u;
    const uint q_valid = min(16u, (kv_head + 1u) * gqa - q_head_base);
    if (q_valid == 0u) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint ch_d_start = sg * uint(SliceD);
    const int query_end = query_ends[t];
    const int valid_end = min(query_end, int(p.cache_len));
    const uint blk_start = split * p.blocks_per_split;
    const uint blk_end = min(p.topk_blocks, blk_start + p.blocks_per_split);
    const uint sel_keys = (blk_end > blk_start) ? ((blk_end - blk_start) * p.block_size) : 0u;
    const int bs_i = int(p.block_size);
    const int tail_start = IS_TREE ? ((int(tree_base) / bs_i) * bs_i) : ((query_end / bs_i) * bs_i);
    const uint tail_len = (split + 1u == splits)
        ? uint(max(0, valid_end - tail_start))
        : 0u;
    const uint total_keys = sel_keys + tail_len;

    const ulong row_stride_slots = ulong(p.tokens) * ulong(p.num_q_heads);
    const ulong split_base_slot = ulong(split) * row_stride_slots + ulong(t) * ulong(p.num_q_heads)
        + ulong(q_head_base);

    // Early exit when this split owns zero keys.
    if (total_keys == 0u) {
        if (splits == 1u) {
            const uint total_elems = q_valid * uint(HD);
            const ulong out_base = (ulong(t) * ulong(p.num_q_heads) + ulong(q_head_base)) * ulong(HD);
            for (uint e = tid; e < total_elems; e += uint(DepthSlices) * 32u) {
                out_or_partial[out_base + ulong(e)] = 0.0f;
            }
        } else if (tid < q_valid) {
            *reinterpret_cast<device float2*>(meta + (split_base_slot + ulong(tid)) * 2ul) =
                float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p = tg_mem.smem_p;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, SliceD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, SliceD, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pt_t = tensor(smem_p, extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto kv_slice = tensor(
        &stage.kv_tile[ch_d_start],
        extents<int, SliceD, 16>{},
        array<int, 2>{1, int(HD)});
    auto sc_slice = tensor(
        &stage.sm.sc_exch[sg * 256u],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});

    // Load `Q [q_valid, HD]` into per-slice cooperative tensor registers (`32` elements/lane).
    auto q_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    #define NN_BS_LOAD_Q(I) \
        { \
            auto idx = q_ct.get_multidimensional_index(ushort(I)); \
            const uint r_q = uint(idx[1]); \
            if (r_q < q_valid) { \
                const uint d_q = ch_d_start + uint(idx[0]); \
                const ulong q_off = (ulong(t) * ulong(p.num_q_heads) + ulong(q_head_base + r_q)) * ulong(HD) + ulong(d_q); \
                q_ct[ushort(I)] = bfloat(q[q_off]); \
            } else { \
                q_ct[ushort(I)] = bfloat(0.0f); \
            } \
        }
    NN_BS_CT32(NN_BS_LOAD_Q)
    #undef NN_BS_LOAD_Q

    auto out_acc = pv_op.template get_destination_cooperative_tensor<decltype(pt_t), decltype(kv_slice), float>();
    #define NN_BS_ZERO_OUT(I) out_acc[ushort(I)] = 0.0f;
    NN_BS_CT32(NN_BS_ZERO_OUT)
    #undef NN_BS_ZERO_OUT

    float running_max[SoftmaxPasses];
    float running_sum[SoftmaxPasses];
    #pragma unroll
    for (uint sp = 0u; sp < SoftmaxPasses; ++sp) {
        running_max[sp] = -INFINITY;
        running_sum[sp] = 0.0f;
    }

    device const int* tok_blocks = block_indices + ulong(t) * ulong(p.topk_blocks);
    const ulong kv_row_stride = ulong(p.kv_row_bytes);
    const float scale_log2 = p.scale * BS_TENSOR_LOG2E;

    // Cooperative KV staging coordinates: each thread owns 1 row and 32 contiguous dims.
    const uint load_row = tid / uint(ChunksPerRow);
    const uint load_d0 = (tid % uint(ChunksPerRow)) * 32u;

    // Softmax coordinates: 16 threads per row (`c = tid & 15`, `r_base = tid >> 4`).
    const uint sm_col = tid & 15u;
    const uint sm_row_base = tid >> 4u;

    for (uint k_off = 0u; k_off < total_keys; k_off += 16u) {
        // Uniform fast-skip when an entire 16-key tile falls in `-1`-padded slots
        // (common in dense regime when `complete_blocks < topk_blocks`).
        if (k_off + 16u <= sel_keys) {
            bool any_blk = false;
            const uint first_slot = blk_start + (k_off / p.block_size);
            const uint last_slot = blk_start + ((k_off + 15u) / p.block_size);
            for (uint s = first_slot; s <= last_slot; ++s) {
                if (tok_blocks[s] >= 0) {
                    any_blk = true;
                    break;
                }
            }
            if (!any_blk) {
                continue;
            }
        }

        const int kp_load = bs_resolve_key_pos(
            k_off + load_row,
            sel_keys,
            total_keys,
            blk_start,
            p.block_size,
            tail_start,
            valid_end,
            tok_blocks);

        // 1. Stage 16 K rows into `stage.kv_tile` (BF16 direct or Int8->BF16 dequant).
        bs_stage_kv_chunk32<FMT, HD>(
            k_cache,
            kp_load,
            kv_row_stride,
            p.kv_scales_offset,
            kv_head,
            load_d0,
            stage.kv_tile + load_row * uint(HD));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute `QK^T` (`16 x 16`) per 64-dim depth slice on TensorOps MXU.
        auto scores_ct = qk_op.template get_destination_cooperative_tensor<decltype(q_ct), decltype(kv_slice), float>();
        qk_op.run(q_ct, kv_slice, scores_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Store per-slice partial scores into aliased `stage.sm.sc_exch`.
        scores_ct.store(sc_slice);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online FP32 softmax (`16` threads per Q-head row, `simd_shuffle_xor` reduce).
        const int kp_sm = bs_resolve_key_pos(
            k_off + sm_col,
            sel_keys,
            total_keys,
            blk_start,
            p.block_size,
            tail_start,
            valid_end,
            tok_blocks);
        bool k_valid = (kp_sm >= 0);
        if constexpr (IS_TREE) {
            if (k_valid && kp_sm >= int(tree_base)) {
                const uint rel = uint(kp_sm) - tree_base;
                k_valid = (rel < 16u) && (((anc_mask >> rel) & 1u) != 0u);
            }
        }

        #pragma unroll
        for (uint pass = 0u; pass < SoftmaxPasses; ++pass) {
            const uint r = sm_row_base + pass * uint(RowsPerSoftmaxPass);
            if (r < q_valid) {
                float dot_sum = stage.sm.sc_exch[0u * 256u + r * 16u + sm_col]
                    + stage.sm.sc_exch[1u * 256u + r * 16u + sm_col];
                if constexpr (DepthSlices == 4u) {
                    dot_sum += stage.sm.sc_exch[2u * 256u + r * 16u + sm_col]
                        + stage.sm.sc_exch[3u * 256u + r * 16u + sm_col];
                }
                const float s = k_valid ? (dot_sum * scale_log2) : -INFINITY;

                float tmax = s;
                tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
                tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
                tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
                tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));

                const float prev_m = running_max[pass];
                const float new_m = max(prev_m, tmax);
                const float rsc = (prev_m == -INFINITY) ? 0.0f : exp2(prev_m - new_m);
                const float prob = (s == -INFINITY || new_m == -INFINITY) ? 0.0f : exp2(s - new_m);

                float tsum = prob;
                tsum += simd_shuffle_xor(tsum, ushort(1));
                tsum += simd_shuffle_xor(tsum, ushort(2));
                tsum += simd_shuffle_xor(tsum, ushort(4));
                tsum += simd_shuffle_xor(tsum, ushort(8));

                running_max[pass] = new_m;
                running_sum[pass] = running_sum[pass] * rsc + tsum;
                smem_p[r * 16u + sm_col] = bfloat(prob);
                if (sm_col == 0u) {
                    stage.sm.row_meta[r] = rsc;
                }
            } else {
                smem_p[r * 16u + sm_col] = bfloat(0.0f);
                if (sm_col == 0u) {
                    stage.sm.row_meta[r] = 1.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale running FP32 `out_acc` before overwriting `stage.kv_tile` with V.
        #define NN_BS_RESCALE_OUT(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const float rsc = stage.sm.row_meta[uint(idx[1])]; \
                if (rsc != 1.0f) { \
                    out_acc[ushort(I)] *= rsc; \
                } \
            }
        NN_BS_CT32(NN_BS_RESCALE_OUT)
        #undef NN_BS_RESCALE_OUT
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Stage 16 V rows into `stage.kv_tile` using the same `kp_load` register.
        bs_stage_kv_chunk32<FMT, HD>(
            v_cache,
            kp_load,
            kv_row_stride,
            p.kv_scales_offset,
            kv_head,
            load_d0,
            stage.kv_tile + load_row * uint(HD));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. Accumulate `P @ V` (`16 x 64` per depth slice) in FP32 on TensorOps MXU.
        pv_op.run(pt_t, kv_slice, out_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: normalize directly (`splits == 1`) or emit Split-KV `(partial, meta)`.
    if (splits == 1u) {
        #pragma unroll
        for (uint pass = 0u; pass < SoftmaxPasses; ++pass) {
            const uint r = sm_row_base + pass * uint(RowsPerSoftmaxPass);
            if (sm_col == 0u && r < q_valid) {
                stage.sm.row_meta[r] = (running_sum[pass] > 0.0f)
                    ? (1.0f / running_sum[pass])
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #define NN_BS_STORE_OUT(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint r_o = uint(idx[1]); \
                if (r_o < q_valid) { \
                    const uint d_o = ch_d_start + uint(idx[0]); \
                    const ulong o_off = (ulong(t) * ulong(p.num_q_heads) + ulong(q_head_base + r_o)) * ulong(HD) + ulong(d_o); \
                    out_or_partial[o_off] = out_acc[ushort(I)] * stage.sm.row_meta[r_o]; \
                } \
            }
        NN_BS_CT32(NN_BS_STORE_OUT)
        #undef NN_BS_STORE_OUT
    } else {
        #pragma unroll
        for (uint pass = 0u; pass < SoftmaxPasses; ++pass) {
            const uint r = sm_row_base + pass * uint(RowsPerSoftmaxPass);
            if (sm_col == 0u && r < q_valid) {
                *reinterpret_cast<device float2*>(meta + (split_base_slot + ulong(r)) * 2ul) =
                    float2(running_max[pass], running_sum[pass]);
            }
        }
        #define NN_BS_STORE_PARTIAL(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint r_o = uint(idx[1]); \
                if (r_o < q_valid) { \
                    const uint d_o = ch_d_start + uint(idx[0]); \
                    const ulong p_off = (split_base_slot + ulong(r_o)) * ulong(HD) + ulong(d_o); \
                    out_or_partial[p_off] = out_acc[ushort(I)]; \
                } \
            }
        NN_BS_CT32(NN_BS_STORE_PARTIAL)
        #undef NN_BS_STORE_PARTIAL
    }
}

template <ushort HD, uint FMT>
kernel void block_sparse_gqa_tensor_impl(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaSplitParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup BlockSparseTensorTgMem<HD> tg_mem;
    block_sparse_gqa_tensor_core<HD, FMT, false>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, p,
        0u, 0u, tg_mem, group, tid);
}

using BlockSparseTensorFn = void(
    device const float*,
    device const uchar*,
    device const uchar*,
    device const int*,
    device const int*,
    device float*,
    device float*,
    constant BlockSparseGqaSplitParams&,
    uint2,
    uint);

template [[host_name("block_sparse_gqa_tensor_hd256_bf16")]]
kernel BlockSparseTensorFn block_sparse_gqa_tensor_impl<256u, BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tensor_hd256_int8")]]
kernel BlockSparseTensorFn block_sparse_gqa_tensor_impl<256u, BS_TENSOR_FMT_INT8>;

template [[host_name("block_sparse_gqa_tensor_hd128_bf16")]]
kernel BlockSparseTensorFn block_sparse_gqa_tensor_impl<128u, BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tensor_hd128_int8")]]
kernel BlockSparseTensorFn block_sparse_gqa_tensor_impl<128u, BS_TENSOR_FMT_INT8>;

template <ushort HD, uint FMT>
kernel void block_sparse_gqa_tree_tensor_impl(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeParams& tp [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint splits = max(tp.base.splits, 1u);
    const uint t = group.y / splits;
    const uint mask = (t < 16u) ? tp.anc_masks[t] : 0u;
    threadgroup BlockSparseTensorTgMem<HD> tg_mem;
    block_sparse_gqa_tensor_core<HD, FMT, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_mem, group, tid);
}

using BlockSparseTreeTensorFn = void(
    device const float*,
    device const uchar*,
    device const uchar*,
    device const int*,
    device const int*,
    device float*,
    device float*,
    constant BlockSparseGqaTreeParams&,
    uint2,
    uint);

template [[host_name("block_sparse_gqa_tree_tensor_hd256_bf16")]]
kernel BlockSparseTreeTensorFn block_sparse_gqa_tree_tensor_impl<256u, BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tree_tensor_hd256_int8")]]
kernel BlockSparseTreeTensorFn block_sparse_gqa_tree_tensor_impl<256u, BS_TENSOR_FMT_INT8>;

template [[host_name("block_sparse_gqa_tree_tensor_hd128_bf16")]]
kernel BlockSparseTreeTensorFn block_sparse_gqa_tree_tensor_impl<128u, BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tree_tensor_hd128_int8")]]
kernel BlockSparseTreeTensorFn block_sparse_gqa_tree_tensor_impl<128u, BS_TENSOR_FMT_INT8>;

struct BlockSparseGqaTreeBufParams {
    BlockSparseGqaSplitParams base;
    uint tree_base;
    uint anc_mask_offset;
    uint _pad0;
    uint _pad1;
};

template <ushort HD, uint FMT>
kernel void block_sparse_gqa_tree_buf_tensor_impl(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeBufParams& tp [[buffer(7)]],
    device const uint* anc_masks_buf [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint splits = max(tp.base.splits, 1u);
    const uint t = group.y / splits;
    const uint mask = (t < 16u) ? anc_masks_buf[tp.anc_mask_offset + t] : 0u;
    threadgroup BlockSparseTensorTgMem<HD> tg_mem;
    block_sparse_gqa_tensor_core<HD, FMT, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_mem, group, tid);
}

using BlockSparseTreeBufTensorFn = void(
    device const float*,
    device const uchar*,
    device const uchar*,
    device const int*,
    device const int*,
    device float*,
    device float*,
    constant BlockSparseGqaTreeBufParams&,
    device const uint*,
    uint2,
    uint);

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd256_bf16")]]
kernel BlockSparseTreeBufTensorFn block_sparse_gqa_tree_buf_tensor_impl<256u, BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd256_int8")]]
kernel BlockSparseTreeBufTensorFn block_sparse_gqa_tree_buf_tensor_impl<256u, BS_TENSOR_FMT_INT8>;

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd128_bf16")]]
kernel BlockSparseTreeBufTensorFn block_sparse_gqa_tree_buf_tensor_impl<128u, BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd128_int8")]]
kernel BlockSparseTreeBufTensorFn block_sparse_gqa_tree_buf_tensor_impl<128u, BS_TENSOR_FMT_INT8>;

// ---------------------------------------------------------------------------
// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` ReLU-summed block indexer score
// (`block_indexer_score_tensor_f32`, `num_heads == 4`, `head_dim == 128`).
//
// Replaces O(tokens) DRAM re-reads of `pooled_k` in scalar `block_indexer_score_f32`
// with `BT = 16` tokens (`BM = 64` query rows) x `BN = 64` blocks tiled on
// `32x32x32` BF16->FP32 TensorOps (`4` warps = `128` threads, `8.0 KiB` TG SRAM).
// ---------------------------------------------------------------------------
struct BlockIndexerScoreTensorParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    uint num_blocks;
    uint block_size;
    uint query_offset;
    float inv_sqrt_dim;
};

struct alignas(16) BlockIndexerTensorTgMem {
    union {
        struct {
            bfloat q_tile[64u * 32u];
            bfloat k_tile[64u * 32u];
        } ab;
        float c_tile[2u * 32u * 32u];
    } u;
};

kernel void block_indexer_score_tensor_f32(
    device const float* q [[buffer(0)]],
    device const float* pooled_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant BlockIndexerScoreTensorParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint b_base = group.x * 64u;
    const uint t_base = group.y * 16u;
    if (b_base >= p.num_blocks || t_base >= p.tokens) {
        return;
    }

    const uint t_end = min(t_base + 16u, p.tokens);
    const uint b_end = min(b_base + 64u, p.num_blocks);
    const uint t_valid = t_end - t_base;
    const uint b_valid = b_end - b_base;
    const uint max_complete_blocks = (p.query_offset + t_end) / p.block_size;

    // Causal upper-triangle fast skip: every `(t, b)` in this tile is masked.
    if (b_base >= max_complete_blocks) {
        const uint total_out = t_valid * b_valid;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            const uint lt = idx / b_valid;
            const uint lb = idx % b_valid;
            scores[ulong(t_base + lt) * ulong(p.num_blocks) + ulong(b_base + lb)] = -INFINITY;
        }
        return;
    }

    threadgroup BlockIndexerTensorTgMem tg_mem;
    const uint sg = tid >> 5u;
    const uint sg_m = sg >> 1u; // 0..1 (32 rows = 8 tokens each)
    const uint sg_n = sg & 1u;  // 0..1 (32 blocks each)

    constexpr auto desc_set = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    auto q_t = tensor(
        &tg_mem.u.ab.q_tile[sg_m * 32u * 32u],
        extents<int, 32, 32>{},
        array<int, 2>{1, 32});
    auto k_t = tensor(
        &tg_mem.u.ab.k_tile[sg_n * 32u * 32u],
        extents<int, 32, 32>{},
        array<int, 2>{1, 32});
    auto acc = op_set.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();

    const uint m_valid = t_valid * 4u;
    const uint load_row_base = tid >> 3u;     // 0..15 (16 rows per iteration, 4 iterations = 64 rows)
    const uint load_col = (tid & 7u) * 4u;    // 0, 4, 8, ..., 28 (float4 per thread)

    for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint r = step * 16u + load_row_base;
            threadgroup bfloat* q_dst = tg_mem.u.ab.q_tile + r * 32u + load_col;
            if (r < m_valid) {
                const ulong q_off = (ulong(t_base) * 4ul + ulong(r)) * 128ul + ulong(k0 + load_col);
                const float4 qv = *reinterpret_cast<device const float4*>(q + q_off);
                q_dst[0] = bfloat(qv.x);
                q_dst[1] = bfloat(qv.y);
                q_dst[2] = bfloat(qv.z);
                q_dst[3] = bfloat(qv.w);
            } else {
                q_dst[0] = bfloat(0.0f);
                q_dst[1] = bfloat(0.0f);
                q_dst[2] = bfloat(0.0f);
                q_dst[3] = bfloat(0.0f);
            }

            threadgroup bfloat* k_dst = tg_mem.u.ab.k_tile + r * 32u + load_col;
            if (r < b_valid) {
                const ulong k_off = ulong(b_base + r) * 128ul + ulong(k0 + load_col);
                const float4 kv = *reinterpret_cast<device const float4*>(pooled_k + k_off);
                k_dst[0] = bfloat(kv.x);
                k_dst[1] = bfloat(kv.y);
                k_dst[2] = bfloat(kv.z);
                k_dst[3] = bfloat(kv.w);
            } else {
                k_dst[0] = bfloat(0.0f);
                k_dst[1] = bfloat(0.0f);
                k_dst[2] = bfloat(0.0f);
                k_dst[3] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 == 0u) {
            op_set.run(q_t, k_t, acc);
        } else {
            op_acc.run(q_t, k_t, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_slice = tensor(
        &tg_mem.u.c_tile[sg_m * 32u * 32u],
        extents<int, 32, 32>{},
        array<int, 2>{1, 32});

    // Two-phase epilogue aliases `c_tile[2][32][32]` over `q_tile + k_tile` (`8 KiB` total).
    #pragma unroll
    for (uint phase = 0u; phase < 2u; ++phase) {
        if (sg_n == phase) {
            acc.store(c_slice);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b_sub_base = b_base + phase * 32u;
        const uint b_sub_valid = (b_sub_base < p.num_blocks)
            ? min(32u, p.num_blocks - b_sub_base)
            : 0u;
        // 16 tokens x 32 blocks = 512 outputs -> 4 contiguous blocks/token across 128 threads.
        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint lt = idx >> 5u;      // 0..15
            const uint lb = idx & 31u;      // 0..31
            if (lt < t_valid && lb < b_sub_valid) {
                const uint t = t_base + lt;
                const uint b = b_sub_base + lb;
                const uint complete = (p.query_offset + t + 1u) / p.block_size;
                float out_val;
                if (b >= complete) {
                    out_val = -INFINITY;
                } else {
                    const uint m0 = lt * 4u;
                    const float d0 = tg_mem.u.c_tile[(m0 + 0u) * 32u + lb];
                    const float d1 = tg_mem.u.c_tile[(m0 + 1u) * 32u + lb];
                    const float d2 = tg_mem.u.c_tile[(m0 + 2u) * 32u + lb];
                    const float d3 = tg_mem.u.c_tile[(m0 + 3u) * 32u + lb];
                    float total = 0.0f;
                    if (d0 > 0.0f) total += d0;
                    if (d1 > 0.0f) total += d1;
                    if (d2 > 0.0f) total += d2;
                    if (d3 > 0.0f) total += d3;
                    out_val = total * p.inv_sqrt_dim;
                }
                scores[ulong(t) * ulong(p.num_blocks) + ulong(b)] = out_val;
            }
        }
        if (phase == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 8-row tile-union Metal 4 `mpp::tensor_ops::matmul2d` block-sparse causal GQA
// (`block_sparse_q_bf16_r8`, `block_sparse_tile_list_r8`,
//  `block_sparse_gqa_tensor_hd256_{bf16,int8}_r8`).
//
// Physical dataflow:
// 1. `block_sparse_q_bf16_r8` packs FP32 `q [tokens, num_q_heads, 256]` once per
//    layer into tile-contiguous RNE BF16 `[num_tiles, kv_groups, 64, 256]`
//    (zero-padding tail rows `r_tok >= r_valid` and `qh_l >= q_valid`) so the
//    attention kernel consumes `Q` directly as a `device bfloat` tensor operand
//    with `0` register-resident `q_ct` VGPRs.
// 2. `block_sparse_tile_list_r8` unions top-k block selections + partial causal
//    tail blocks once per 8-row tile across unbounded context lengths (31,744
//    blocks = 126.9K tokens per single-pass TG bitmap window, looping cleanly
//    beyond 127K) into `(block_id << 9) | (unmasked << 8) | row_mask` with
//    worst-case stride `8 * (topk_blocks + 1)` (zero union overflow).
// 3. `block_sparse_gqa_tensor_hd256_{bf16,int8}_r8` executes `64 x 32 x 256`
//    `execution_simdgroups<8>` hardware cooperative TensorOps at `28,992 B`
//    (`28.31 KiB <= 32.0 KiB`) with disjoint `kv_tile` (`16 KiB`), `scores`
//    (`8 KiB`), and `smem_p` (`4 KiB`) so `V` staging overlaps softmax with
//    `4` barriers per `32` keys (`8` blocks) and 1:1 `chunk32` Int8 scale
//    dequantization, partitioning Split-KV evenly in whole `32`-key step units
//    across the compacted tile list and masking non-selected blocks per query
//    row inside FP32 online softmax for numerical equivalence to `M_tok = 1`.
// ---------------------------------------------------------------------------
constant uint BS_R8_TILE_ROWS = 8u;
constant uint BS_R8_GQA_GROUP = 8u;
constant uint BS_R8_BN = 32u;
constant uint BS_R8_ENTRY_UNMASKED_BIT = 0x100u;
constant uint BS_LIST_R8_MASK_WORDS = 7936u; // 31,744 blocks (126,976 tokens @ block_size=4) per pass
constant uint BS_LIST_R8_MASK_BLOCKS = BS_LIST_R8_MASK_WORDS * 4u;

struct BlockSparseQPackR8Params {
    uint tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint q_groups;
};

kernel void block_sparse_q_bf16_r8(
    device const float* q [[buffer(0)]],
    device bfloat* tile_q [[buffer(1)]],
    constant BlockSparseQPackR8Params& p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint kv_groups = p.num_kv_heads * p.q_groups;
    const uint tile_idx = group.y;
    const uint t_base = tile_idx * BS_R8_TILE_ROWS;
    if (group.x >= kv_groups || t_base >= p.tokens || p.head_dim != 256u) {
        return;
    }
    const uint kv_head = group.x / p.q_groups;
    const uint qg = group.x % p.q_groups;
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint q_head_base = kv_head * gqa + qg * BS_R8_GQA_GROUP;
    const uint q_valid = min(BS_R8_GQA_GROUP, (kv_head + 1u) * gqa - q_head_base);
    const uint r_valid = min(BS_R8_TILE_ROWS, p.tokens - t_base);

    const uint m = tid >> 2u;          // 0..63
    const uint d0 = (tid & 3u) * 64u;  // 0, 64, 128, 192
    const uint r_tok = m >> 3u;
    const uint qh_l = m & 7u;

    device bfloat* dst_tile = tile_q + ulong(tile_idx * kv_groups + group.x) * (64ul * 256ul);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst_tile + m * 256u + d0);
    if (r_tok < r_valid && qh_l < q_valid) {
        device const float4* src4 = reinterpret_cast<device const float4*>(
            q + ((ulong(t_base + r_tok) * ulong(p.num_q_heads) + ulong(q_head_base + qh_l)) * 256ul + ulong(d0)));
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) {
            dst4[u] = bfloat4(src4[u]);
        }
    } else {
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) {
            dst4[u] = bfloat4(bfloat(0.0f));
        }
    }
}

struct BlockSparseTileListR8Params {
    uint tokens;
    uint topk_blocks;
    uint block_size;
    uint cache_len;
    uint list_stride;
    // 0 -> causal single-tail-block mode; >0 -> tree mode with `tree_base = tree_base_plus1 - 1`.
    uint tree_base_plus1;
};

struct BlockSparseTileListR8TgMem {
    alignas(16) atomic_uint win_mask[BS_LIST_R8_MASK_WORDS]; // 31,744 B
    int valid_ends[BS_R8_TILE_ROWS];                         //     32 B
    int tail_blks[BS_R8_TILE_ROWS];                          //     32 B
    uint simd_counts[8u];                                    //     32 B
};

inline void block_sparse_tile_list_r8_core(
    device const int* block_indices,
    device const int* query_ends,
    device uint* tile_lists,
    device uint* tile_counts,
    BlockSparseTileListR8Params p,
    uint topk_stride,
    uint tile_idx,
    uint tid,
    threadgroup BlockSparseTileListR8TgMem& tg) {
    static_assert(sizeof(BlockSparseTileListR8TgMem) <= 32768u,
                  "block_sparse_tile_list_r8 TG SRAM must stay <= 32,768 B on Apple10");

    const uint t_base = tile_idx * BS_R8_TILE_ROWS;
    if (t_base >= p.tokens || p.block_size == 0u) {
        return;
    }

    const uint r_valid = min(BS_R8_TILE_ROWS, p.tokens - t_base);
    const uint sg = tid >> 5u;   // 0..7
    const uint lane = tid & 31u; // 0..31
    const bool is_tree = (p.tree_base_plus1 != 0u);
    const uint tree_base = is_tree ? (p.tree_base_plus1 - 1u) : 0u;

    if (tid < BS_R8_TILE_ROWS) {
        if (tid < r_valid) {
            const int qe = query_ends[t_base + tid];
            const int ve = max(0, min(qe, int(p.cache_len)));
            const int bs_i = int(p.block_size);
            const int tail_start = is_tree
                ? ((int(tree_base) / bs_i) * bs_i)
                : ((max(0, qe) / bs_i) * bs_i);
            tg.valid_ends[tid] = ve;
            tg.tail_blks[tid] = (ve > tail_start) ? (tail_start / bs_i) : -1;
        } else {
            tg.valid_ends[tid] = 0;
            tg.tail_blks[tid] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_ve = 0;
    int min_ve = 0x7FFFFFFF;
    #pragma unroll
    for (uint r = 0u; r < BS_R8_TILE_ROWS; ++r) {
        const int ve_r = tg.valid_ends[r];
        max_ve = max(max_ve, ve_r);
        if (r < r_valid) {
            min_ve = min(min_ve, ve_r);
        }
    }
    const uint max_active_blocks = (max_ve > 0)
        ? ((uint(max_ve) + p.block_size - 1u) / p.block_size)
        : 0u;
    if (max_active_blocks == 0u) {
        if (tid == 0u) {
            tile_counts[tile_idx] = 0u;
        }
        return;
    }

    const uint full_row_mask = (1u << r_valid) - 1u;
    const bool bs_is_4 = (p.block_size == 4u);
    device uint* dst_list = tile_lists + ulong(tile_idx) * ulong(p.list_stride);
    uint total_unioned = 0u;

    threadgroup uint4* mask_u4 = reinterpret_cast<threadgroup uint4*>(tg.win_mask);

    for (uint pass_b0 = 0u; pass_b0 < max_active_blocks; pass_b0 += BS_LIST_R8_MASK_BLOCKS) {
        const uint win_blocks = min(BS_LIST_R8_MASK_BLOCKS, max_active_blocks - pass_b0);
        const uint pass_b1 = pass_b0 + win_blocks;
        const uint mask_words = (win_blocks + 3u) >> 2u;
        const uint mask_quads = (mask_words + 3u) >> 2u;

        for (uint q4 = tid; q4 < mask_quads; q4 += 256u) {
            mask_u4[q4] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < r_valid) {
            const uint row_bit = 1u << sg;
            const int ve_r = tg.valid_ends[sg];
            device const int* row_blks = block_indices + ulong(t_base + sg) * ulong(topk_stride);
            for (uint slot = lane; slot < p.topk_blocks; slot += 32u) {
                const int b = row_blks[slot];
                if (b >= 0 && uint(b) >= pass_b0 && uint(b) < pass_b1
                    && int(uint(b) * p.block_size) < ve_r) {
                    const uint rel = uint(b) - pass_b0;
                    atomic_fetch_or_explicit(
                        &tg.win_mask[rel >> 2u],
                        row_bit << ((rel & 3u) * 8u),
                        memory_order_relaxed);
                }
            }
            if (is_tree) {
                const int tb_begin = tg.tail_blks[sg];
                if (tb_begin >= 0) {
                    const uint tb_end = (uint(ve_r) + p.block_size - 1u) / p.block_size;
                    for (uint tb = uint(tb_begin) + lane; tb < tb_end; tb += 32u) {
                        if (tb >= pass_b0 && tb < pass_b1) {
                            const uint rel = tb - pass_b0;
                            atomic_fetch_or_explicit(
                                &tg.win_mask[rel >> 2u],
                                row_bit << ((rel & 3u) * 8u),
                                memory_order_relaxed);
                        }
                    }
                }
            } else if (lane == 0u) {
                const int tb = tg.tail_blks[sg];
                if (tb >= 0 && uint(tb) >= pass_b0 && uint(tb) < pass_b1) {
                    const uint rel = uint(tb) - pass_b0;
                    atomic_fetch_or_explicit(
                        &tg.win_mask[rel >> 2u],
                        row_bit << ((rel & 3u) * 8u),
                        memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint words_per_thread = (mask_words + 255u) >> 8u;
        const uint w0 = min(tid * words_per_thread, mask_words);
        const uint w1 = min(w0 + words_per_thread, mask_words);
        uint my_cnt = 0u;
        for (uint w = w0; w < w1; ++w) {
            const uint wm = atomic_load_explicit(&tg.win_mask[w], memory_order_relaxed);
            if (wm != 0u) {
                my_cnt += uint((wm & 0xFFu) != 0u)
                    + uint(((wm >> 8u) & 0xFFu) != 0u)
                    + uint(((wm >> 16u) & 0xFFu) != 0u)
                    + uint(((wm >> 24u) & 0xFFu) != 0u);
            }
        }
        const uint inc = simd_prefix_inclusive_sum(my_cnt);
        if (lane == 31u) {
            tg.simd_counts[sg] = inc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_prefix = 0u;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            if (g < sg) {
                sg_prefix += tg.simd_counts[g];
            }
        }
        const uint pass_unioned = tg.simd_counts[0] + tg.simd_counts[1]
            + tg.simd_counts[2] + tg.simd_counts[3] + tg.simd_counts[4]
            + tg.simd_counts[5] + tg.simd_counts[6] + tg.simd_counts[7];

        uint out_idx = total_unioned + sg_prefix + (inc - my_cnt);
        if (my_cnt > 0u && out_idx < p.list_stride) {
            for (uint w = w0; w < w1; ++w) {
                const uint wm = atomic_load_explicit(&tg.win_mask[w], memory_order_relaxed);
                if (wm == 0u) {
                    continue;
                }
                const uint m0 = wm & 0xFFu;
                const uint m1 = (wm >> 8u) & 0xFFu;
                const uint m2 = (wm >> 16u) & 0xFFu;
                const uint m3 = (wm >> 24u) & 0xFFu;
                const uint b4 = pass_b0 + w * 4u;
                #define NN_BS_LIST_EMIT(SUB, MV) \
                    if ((MV) != 0u && out_idx < p.list_stride) { \
                        const uint bid = b4 + (SUB); \
                        const bool unm = bs_is_4 && ((MV) == full_row_mask) \
                            && (int((bid << 2u) + 3u) < min_ve) \
                            && (((bid << 2u) + 3u) < p.cache_len) \
                            && (!is_tree || (((bid << 2u) + 3u) < tree_base)); \
                        dst_list[out_idx++] = (bid << 9u) \
                            | (unm ? BS_R8_ENTRY_UNMASKED_BIT : 0u) | (MV); \
                    }
                NN_BS_LIST_EMIT(0u, m0)
                NN_BS_LIST_EMIT(1u, m1)
                NN_BS_LIST_EMIT(2u, m2)
                NN_BS_LIST_EMIT(3u, m3)
                #undef NN_BS_LIST_EMIT
            }
        }
        total_unioned = min(total_unioned + pass_unioned, p.list_stride);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        tile_counts[tile_idx] = total_unioned;
    }
}

kernel void block_sparse_tile_list_r8(
    device const int* block_indices [[buffer(0)]],
    device const int* query_ends [[buffer(1)]],
    device uint* tile_lists [[buffer(2)]],
    device uint* tile_counts [[buffer(3)]],
    constant BlockSparseTileListR8Params& p [[buffer(4)]],
    uint tile_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup BlockSparseTileListR8TgMem tg;
    block_sparse_tile_list_r8_core(
        block_indices, query_ends, tile_lists, tile_counts, p, p.topk_blocks, tile_idx, tid, tg);
}

struct BlockSparseGqaR8Params {
    uint tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint cache_len;
    uint kv_row_bytes;
    uint kv_scales_offset;
    uint splits;
    uint q_groups;
    uint list_stride;
    float scale;
};

struct BlockSparseGqaTreeBufR8Params {
    BlockSparseGqaR8Params base;
    uint tree_base;
    uint anc_mask_offset;
    uint _pad0;
    uint _pad1;
};

struct BlockSparseTensorR8TgMem {
    alignas(16) bfloat kv_tile[BS_R8_BN * 256u]; // 16,384 B: 32 keys x 256 bfloat (K or V)
    alignas(16) float scores[64u * BS_R8_BN];    //  8,192 B: 64 x 32 FP32 QK^T scores
    alignas(16) bfloat smem_p[64u * BS_R8_BN];   //  4,096 B: 64 x 32 BF16 probabilities
    float row_meta[64u];                         //    256 B: per-row rescale / inv_sum
    int valid_ends[BS_R8_TILE_ROWS];             //     32 B: per-row clamped query_end
    uint anc_masks[BS_R8_TILE_ROWS];             //     32 B: per-row tree ancestor bitmasks
    atomic_uint any_rescale;                     //      4 B
    uint _pad[7u];                               //     28 B
};

template <uint FMT, bool IS_TREE>
static inline __attribute__((always_inline)) void block_sparse_gqa_tensor_hd256_r8_core(
    device const bfloat* tile_q_all,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const uint* tile_lists,
    device const uint* tile_counts,
    device const int* query_ends,
    device float* out_or_partial,
    device float* meta,
    BlockSparseGqaR8Params p,
    uint tree_base,
    uint anc_mask_offset,
    device const uint* anc_masks_buf,
    threadgroup BlockSparseTensorR8TgMem& tg_mem,
    uint2 group,
    uint tid) {
    constexpr ushort HD = 256u;
    constexpr ushort M = 64u;
    constexpr ushort N = ushort(BS_R8_BN);
    static_assert(sizeof(BlockSparseTensorR8TgMem) <= 32768u,
                  "HD=256 r8 TG SRAM must stay <= 32,768 B on Apple10");

    const uint kv_groups = p.num_kv_heads * p.q_groups;
    const uint splits = max(p.splits, 1u);
    const uint split = group.x / kv_groups;
    const uint kvg = group.x % kv_groups;
    const uint kv_head = kvg / p.q_groups;
    const uint qg = kvg % p.q_groups;
    const uint tile_idx = group.y;
    const uint t_base = tile_idx * BS_R8_TILE_ROWS;

    if (split >= splits || kv_head >= p.num_kv_heads || t_base >= p.tokens || p.head_dim != uint(HD)) {
        return;
    }

    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint q_head_base = kv_head * gqa + qg * BS_R8_GQA_GROUP;
    const uint q_valid = min(BS_R8_GQA_GROUP, (kv_head + 1u) * gqa - q_head_base);
    if (q_valid == 0u) {
        return;
    }

    const uint r_valid = min(BS_R8_TILE_ROWS, p.tokens - t_base);
    const ulong row_stride_slots = ulong(p.tokens) * ulong(p.num_q_heads);

    const uint count = min(tile_counts[tile_idx], p.list_stride);
    const bool bs_is_4 = (p.block_size == 4u);
    const uint total_keys = bs_is_4 ? (count << 2u) : (count * p.block_size);
    const uint total_steps = (total_keys + uint(N) - 1u) / uint(N);
    const uint steps_per_split = (total_steps + splits - 1u) / splits;
    const uint step_begin = split * steps_per_split;
    const uint step_end = min(total_steps, step_begin + steps_per_split);

    if (step_begin >= step_end) {
        if (splits == 1u) {
            const uint total_rows_valid = r_valid * q_valid;
            const uint total_elems = total_rows_valid * uint(HD);
            for (uint e = tid; e < total_elems; e += 256u) {
                const uint rq = e / uint(HD);
                const uint d = e % uint(HD);
                const uint r_tok = rq / q_valid;
                const uint qh_l = rq % q_valid;
                const ulong o_off = (ulong(t_base + r_tok) * ulong(p.num_q_heads)
                    + ulong(q_head_base + qh_l)) * ulong(HD) + ulong(d);
                out_or_partial[o_off] = 0.0f;
            }
        } else {
            const uint total_rows_valid = r_valid * q_valid;
            if (tid < total_rows_valid) {
                const uint r_tok = tid / q_valid;
                const uint qh_l = tid % q_valid;
                const ulong slot = ulong(split) * row_stride_slots
                    + ulong(t_base + r_tok) * ulong(p.num_q_heads)
                    + ulong(q_head_base + qh_l);
                *reinterpret_cast<device float2*>(meta + slot * 2ul) = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    if (tid < BS_R8_TILE_ROWS) {
        tg_mem.valid_ends[tid] = (tid < r_valid)
            ? max(0, min(query_ends[t_base + tid], int(p.cache_len)))
            : 0;
        if constexpr (IS_TREE) {
            tg_mem.anc_masks[tid] = (tid < r_valid && (t_base + tid) < 16u)
                ? anc_masks_buf[anc_mask_offset + t_base + tid]
                : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* tile_q = const_cast<device bfloat*>(
        tile_q_all + ulong(tile_idx * kv_groups + kvg) * (64ul * 256ul));
    device const uint* tile_list = tile_lists + ulong(tile_idx) * ulong(p.list_stride);

    auto qt = tensor(const_cast<device bfloat*>(tile_q), dextents<int, 2>{int(HD), int(M)}, array<int, 2>{1, int(HD)});
    auto q0 = qt.template slice<int(HD), int(M)>(0, 0);
    auto kv_st = tensor(tg_mem.kv_tile, dextents<int, 2>{int(HD), int(N)}, array<int, 2>{1, int(HD)});
    auto stage0 = kv_st.template slice<int(HD), int(N)>(0, 0);
    auto st = tensor(tg_mem.scores, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto s0 = st.template slice<int(N), int(M)>(0, 0);
    auto pt = tensor(tg_mem.smem_p, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto p0 = pt.template slice<int(N), int(M)>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(
        int(M), int(N), int(HD), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        int(M), int(HD), int(N), false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    matmul2d<pv_desc, execution_simdgroups<8>> pv;

    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(stage0), float>();
    #define NN_BS_R8_ZERO(I) running[ushort(I)] = 0.0f;
    NN_BS_CT64(NN_BS_R8_ZERO)
    #undef NN_BS_R8_ZERO

    const uint sm_row = tid >> 2u;   // 0..63
    const uint sm_part = tid & 3u;   // 0..3 (8 keys = 2 blocks per thread)
    const uint sm_rtok = sm_row >> 3u;
    const uint sm_qhl = sm_row & 7u;
    const bool my_qval = (sm_rtok < r_valid) && (sm_qhl < q_valid);
    const int sm_ve = tg_mem.valid_ends[sm_rtok];
    const uint sm_anc = IS_TREE ? tg_mem.anc_masks[sm_rtok] : 0u;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint load_row = tid >> 3u;       // 0..31 (32 keys)
    const uint load_d0 = (tid & 7u) * 32u; // 0, 32, ..., 224 (1:1 Int8 block-32)
    const ulong kv_row_stride = ulong(p.kv_row_bytes);
    const float scale_log2 = p.scale * BS_TENSOR_LOG2E;
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(tg_mem.smem_p);

    auto resolve_kp = [&](uint k_idx) -> int {
        if (k_idx >= total_keys) {
            return -1;
        }
        const uint e_slot = bs_is_4 ? (k_idx >> 2u) : (k_idx / p.block_size);
        const uint in_blk = bs_is_4 ? (k_idx & 3u) : (k_idx % p.block_size);
        const uint blk_id = tile_list[e_slot] >> 9u;
        const uint kp_u = blk_id * p.block_size + in_blk;
        return (kp_u < p.cache_len) ? int(kp_u) : -1;
    };

    int kp_cur = resolve_kp(step_begin * uint(N) + load_row);
    bs_stage_kv_chunk32<FMT, HD>(
        k_cache,
        kp_cur,
        kv_row_stride,
        p.kv_scales_offset,
        kv_head,
        load_d0,
        tg_mem.kv_tile + load_row * uint(HD));
    if (tid == 0u) {
        atomic_store_explicit(&tg_mem.any_rescale, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = step_begin; step < step_end; ++step) {
        const uint k_off = step * uint(N);
        {
            auto step_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(stage0), float>();
            qk.run(q0, stage0, step_scores);
            step_scores.store(s0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // `kv_tile`, `scores`, and `smem_p` are disjoint: overlap V staging with softmax.
        bs_stage_kv_chunk32<FMT, HD>(
            v_cache,
            kp_cur,
            kv_row_stride,
            p.kv_scales_offset,
            kv_head,
            load_d0,
            tg_mem.kv_tile + load_row * uint(HD));

        if (my_qval) {
            const uint c0 = sm_part * 8u;
            const threadgroup float4* row_s4 = reinterpret_cast<threadgroup const float4*>(
                &tg_mem.scores[sm_row * uint(N) + c0]);
            const float4 raw_a = row_s4[0] * scale_log2;
            const float4 raw_b = row_s4[1] * scale_log2;

            const uint e_slot_a = (k_off >> 2u) + sm_part * 2u;
            const uint e_slot_b = e_slot_a + 1u;
            const uint ent_a = (bs_is_4 && e_slot_a < count) ? tile_list[e_slot_a] : 0u;
            const uint ent_b = (bs_is_4 && e_slot_b < count) ? tile_list[e_slot_b] : 0u;
            const bool unm_a = (ent_a & BS_R8_ENTRY_UNMASKED_BIT) != 0u;
            const bool unm_b = (ent_b & BS_R8_ENTRY_UNMASKED_BIT) != 0u;

            float4 s_a = raw_a;
            if (!unm_a) {
                s_a = float4(-INFINITY);
                if (bs_is_4) {
                    if (((ent_a >> sm_rtok) & 1u) != 0u) {
                        const int kp_b = int((ent_a >> 9u) << 2u);
                        if constexpr (!IS_TREE) {
                            if (kp_b + 3 < sm_ve) {
                                s_a = raw_a;
                            } else {
                                if (kp_b + 0 < sm_ve) s_a.x = raw_a.x;
                                if (kp_b + 1 < sm_ve) s_a.y = raw_a.y;
                                if (kp_b + 2 < sm_ve) s_a.z = raw_a.z;
                            }
                        } else {
                            if (kp_b + 3 < sm_ve && kp_b + 3 < int(tree_base)) {
                                s_a = raw_a;
                            } else {
                                #define NN_BS_TREE_KEY_OK(KP) \
                                    ((KP) < sm_ve && ((KP) < int(tree_base) \
                                        || (uint((KP) - int(tree_base)) < 16u \
                                            && (((sm_anc >> uint((KP) - int(tree_base))) & 1u) != 0u))))
                                if (NN_BS_TREE_KEY_OK(kp_b + 0)) s_a.x = raw_a.x;
                                if (NN_BS_TREE_KEY_OK(kp_b + 1)) s_a.y = raw_a.y;
                                if (NN_BS_TREE_KEY_OK(kp_b + 2)) s_a.z = raw_a.z;
                                if (NN_BS_TREE_KEY_OK(kp_b + 3)) s_a.w = raw_a.w;
                                #undef NN_BS_TREE_KEY_OK
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint k0 = k_off + c0 + j;
                        if (k0 < total_keys) {
                            const uint e0 = tile_list[k0 / p.block_size];
                            const int kp0 = int((e0 >> 9u) * p.block_size + (k0 % p.block_size));
                            if (((e0 >> sm_rtok) & 1u) != 0u && kp0 < sm_ve) {
                                if constexpr (!IS_TREE) {
                                    s_a[j] = raw_a[j];
                                } else if (kp0 < int(tree_base)
                                           || (uint(kp0 - int(tree_base)) < 16u
                                               && (((sm_anc >> uint(kp0 - int(tree_base))) & 1u) != 0u))) {
                                    s_a[j] = raw_a[j];
                                }
                            }
                        }
                    }
                }
            }

            float4 s_b = raw_b;
            if (!unm_b) {
                s_b = float4(-INFINITY);
                if (bs_is_4) {
                    if (((ent_b >> sm_rtok) & 1u) != 0u) {
                        const int kp_b = int((ent_b >> 9u) << 2u);
                        if constexpr (!IS_TREE) {
                            if (kp_b + 3 < sm_ve) {
                                s_b = raw_b;
                            } else {
                                if (kp_b + 0 < sm_ve) s_b.x = raw_b.x;
                                if (kp_b + 1 < sm_ve) s_b.y = raw_b.y;
                                if (kp_b + 2 < sm_ve) s_b.z = raw_b.z;
                            }
                        } else {
                            if (kp_b + 3 < sm_ve && kp_b + 3 < int(tree_base)) {
                                s_b = raw_b;
                            } else {
                                #define NN_BS_TREE_KEY_OK(KP) \
                                    ((KP) < sm_ve && ((KP) < int(tree_base) \
                                        || (uint((KP) - int(tree_base)) < 16u \
                                            && (((sm_anc >> uint((KP) - int(tree_base))) & 1u) != 0u))))
                                if (NN_BS_TREE_KEY_OK(kp_b + 0)) s_b.x = raw_b.x;
                                if (NN_BS_TREE_KEY_OK(kp_b + 1)) s_b.y = raw_b.y;
                                if (NN_BS_TREE_KEY_OK(kp_b + 2)) s_b.z = raw_b.z;
                                if (NN_BS_TREE_KEY_OK(kp_b + 3)) s_b.w = raw_b.w;
                                #undef NN_BS_TREE_KEY_OK
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint k0 = k_off + c0 + 4u + j;
                        if (k0 < total_keys) {
                            const uint e0 = tile_list[k0 / p.block_size];
                            const int kp0 = int((e0 >> 9u) * p.block_size + (k0 % p.block_size));
                            if (((e0 >> sm_rtok) & 1u) != 0u && kp0 < sm_ve) {
                                if constexpr (!IS_TREE) {
                                    s_b[j] = raw_b[j];
                                } else if (kp0 < int(tree_base)
                                           || (uint(kp0 - int(tree_base)) < 16u
                                               && (((sm_anc >> uint(kp0 - int(tree_base))) & 1u) != 0u))) {
                                    s_b[j] = raw_b[j];
                                }
                            }
                        }
                    }
                }
            }

            const float4 m4 = max(s_a, s_b);
            float tmax = max(max(m4.x, m4.y), max(m4.z, m4.w));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));

            const float prev_m = running_max;
            const float new_m = max(prev_m, tmax);
            const bool has_new_max = (prev_m != -INFINITY) && (new_m > prev_m);
            const float rsc = (prev_m == -INFINITY)
                ? 0.0f
                : (has_new_max ? fast::exp2(prev_m - new_m) : 1.0f);

            float4 p_a;
            if (unm_a) {
                p_a = fast::exp2(s_a - new_m);
            } else {
                p_a = (new_m == -INFINITY) ? float4(0.0f) : float4(
                    (s_a.x == -INFINITY) ? 0.0f : fast::exp2(s_a.x - new_m),
                    (s_a.y == -INFINITY) ? 0.0f : fast::exp2(s_a.y - new_m),
                    (s_a.z == -INFINITY) ? 0.0f : fast::exp2(s_a.z - new_m),
                    (s_a.w == -INFINITY) ? 0.0f : fast::exp2(s_a.w - new_m));
            }
            float4 p_b;
            if (unm_b) {
                p_b = fast::exp2(s_b - new_m);
            } else {
                p_b = (new_m == -INFINITY) ? float4(0.0f) : float4(
                    (s_b.x == -INFINITY) ? 0.0f : fast::exp2(s_b.x - new_m),
                    (s_b.y == -INFINITY) ? 0.0f : fast::exp2(s_b.y - new_m),
                    (s_b.z == -INFINITY) ? 0.0f : fast::exp2(s_b.z - new_m),
                    (s_b.w == -INFINITY) ? 0.0f : fast::exp2(s_b.w - new_m));
            }

            const float4 ps = p_a + p_b;
            float tsum = (ps.x + ps.y) + (ps.z + ps.w);
            tsum += simd_shuffle_xor(tsum, ushort(1));
            tsum += simd_shuffle_xor(tsum, ushort(2));

            running_max = new_m;
            running_sum = running_sum * rsc + tsum;
            smem_p4[sm_row * 8u + sm_part * 2u + 0u] = bfloat4(p_a);
            smem_p4[sm_row * 8u + sm_part * 2u + 1u] = bfloat4(p_b);
            if (sm_part == 0u) {
                tg_mem.row_meta[sm_row] = has_new_max ? rsc : 1.0f;
                if (has_new_max) {
                    atomic_store_explicit(&tg_mem.any_rescale, 1u, memory_order_relaxed);
                }
            }
        } else {
            smem_p4[sm_row * 8u + sm_part * 2u + 0u] = bfloat4(bfloat(0.0f));
            smem_p4[sm_row * 8u + sm_part * 2u + 1u] = bfloat4(bfloat(0.0f));
            if (sm_part == 0u) {
                tg_mem.row_meta[sm_row] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&tg_mem.any_rescale, memory_order_relaxed) != 0u) {
            #define NN_BS_R8_RESCALE(I) \
                { \
                    auto idx = running.get_multidimensional_index(ushort(I)); \
                    const float rsc = tg_mem.row_meta[uint(idx[1])]; \
                    if (rsc != 1.0f) { \
                        running[ushort(I)] *= rsc; \
                    } \
                }
            NN_BS_CT64(NN_BS_R8_RESCALE)
            #undef NN_BS_R8_RESCALE
        }
        pv.run(p0, stage0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (step + 1u < step_end) {
            kp_cur = resolve_kp((step + 1u) * uint(N) + load_row);
            bs_stage_kv_chunk32<FMT, HD>(
                k_cache,
                kp_cur,
                kv_row_stride,
                p.kv_scales_offset,
                kv_head,
                load_d0,
                tg_mem.kv_tile + load_row * uint(HD));
            if (tid == 0u) {
                atomic_store_explicit(&tg_mem.any_rescale, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (splits == 1u) {
        if (sm_part == 0u) {
            tg_mem.row_meta[sm_row] = (my_qval && running_sum > 0.0f)
                ? (1.0f / running_sum)
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #define NN_BS_R8_STORE_OUT(I) \
            if (ushort(I) < running.get_capacity() && running.is_valid_element(ushort(I))) { \
                auto idx = running.get_multidimensional_index(ushort(I)); \
                const uint m_o = uint(idx[1]); \
                const uint d_o = uint(idx[0]); \
                const uint r_tok_o = m_o >> 3u; \
                const uint qh_l_o = m_o & 7u; \
                if (r_tok_o < r_valid && qh_l_o < q_valid) { \
                    const ulong o_off = (ulong(t_base + r_tok_o) * ulong(p.num_q_heads) \
                        + ulong(q_head_base + qh_l_o)) * ulong(HD) + ulong(d_o); \
                    out_or_partial[o_off] = running[ushort(I)] * tg_mem.row_meta[m_o]; \
                } \
            }
        NN_BS_CT64(NN_BS_R8_STORE_OUT)
        #undef NN_BS_R8_STORE_OUT
    } else {
        if (sm_part == 0u && my_qval) {
            const ulong slot = ulong(split) * row_stride_slots
                + ulong(t_base + sm_rtok) * ulong(p.num_q_heads)
                + ulong(q_head_base + sm_qhl);
            *reinterpret_cast<device float2*>(meta + slot * 2ul) =
                float2(running_max, running_sum);
        }
        #define NN_BS_R8_STORE_PARTIAL(I) \
            if (ushort(I) < running.get_capacity() && running.is_valid_element(ushort(I))) { \
                auto idx = running.get_multidimensional_index(ushort(I)); \
                const uint m_o = uint(idx[1]); \
                const uint d_o = uint(idx[0]); \
                const uint r_tok_o = m_o >> 3u; \
                const uint qh_l_o = m_o & 7u; \
                if (r_tok_o < r_valid && qh_l_o < q_valid) { \
                    const ulong slot = ulong(split) * row_stride_slots \
                        + ulong(t_base + r_tok_o) * ulong(p.num_q_heads) \
                        + ulong(q_head_base + qh_l_o); \
                    out_or_partial[slot * ulong(HD) + ulong(d_o)] = running[ushort(I)]; \
                } \
            }
        NN_BS_CT64(NN_BS_R8_STORE_PARTIAL)
        #undef NN_BS_R8_STORE_PARTIAL
    }
}

using BlockSparseTensorR8Fn = void(
    device const bfloat*,
    device const uchar*,
    device const uchar*,
    device const uint*,
    device const uint*,
    device const int*,
    device float*,
    device float*,
    constant BlockSparseGqaR8Params&,
    uint2,
    uint);

template <uint FMT>
kernel void block_sparse_gqa_tensor_hd256_r8_impl(
    device const bfloat* tile_q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* tile_counts [[buffer(4)]],
    device const int* query_ends [[buffer(5)]],
    device float* out_or_partial [[buffer(6)]],
    device float* meta [[buffer(7)]],
    constant BlockSparseGqaR8Params& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup BlockSparseTensorR8TgMem tg_mem;
    block_sparse_gqa_tensor_hd256_r8_core<FMT, false>(
        tile_q, k_cache, v_cache, tile_lists, tile_counts, query_ends,
        out_or_partial, meta, p, 0u, 0u, nullptr, tg_mem, group, tid);
}

template [[host_name("block_sparse_gqa_tensor_hd256_bf16_r8")]]
kernel BlockSparseTensorR8Fn block_sparse_gqa_tensor_hd256_r8_impl<BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tensor_hd256_int8_r8")]]
kernel BlockSparseTensorR8Fn block_sparse_gqa_tensor_hd256_r8_impl<BS_TENSOR_FMT_INT8>;

using BlockSparseTreeBufTensorR8Fn = void(
    device const bfloat*,
    device const uchar*,
    device const uchar*,
    device const uint*,
    device const uint*,
    device const int*,
    device float*,
    device float*,
    constant BlockSparseGqaTreeBufR8Params&,
    device const uint*,
    uint2,
    uint);

template <uint FMT>
kernel void block_sparse_gqa_tree_buf_tensor_hd256_r8_impl(
    device const bfloat* tile_q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* tile_counts [[buffer(4)]],
    device const int* query_ends [[buffer(5)]],
    device float* out_or_partial [[buffer(6)]],
    device float* meta [[buffer(7)]],
    constant BlockSparseGqaTreeBufR8Params& tp [[buffer(8)]],
    device const uint* anc_masks_buf [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup BlockSparseTensorR8TgMem tg_mem;
    block_sparse_gqa_tensor_hd256_r8_core<FMT, true>(
        tile_q, k_cache, v_cache, tile_lists, tile_counts, query_ends,
        out_or_partial, meta, tp.base, tp.tree_base, tp.anc_mask_offset,
        anc_masks_buf, tg_mem, group, tid);
}

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8")]]
kernel BlockSparseTreeBufTensorR8Fn
    block_sparse_gqa_tree_buf_tensor_hd256_r8_impl<BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd256_int8_r8")]]
kernel BlockSparseTreeBufTensorR8Fn
    block_sparse_gqa_tree_buf_tensor_hd256_r8_impl<BS_TENSOR_FMT_INT8>;

// ---------------------------------------------------------------------------
// BF16 Block Indexer Pooling + RMSNorm + Interleaved 3D MRoPE & Scoring
// (`block_pool_rmsnorm_mrope_bf16`, `block_indexer_q_{,f32_}rmsnorm_mrope_bf16`,
//  `block_indexer_score_bf16`, `block_indexer_score_tensor_bf16`).
// ---------------------------------------------------------------------------
static inline bfloat bs_f32_to_bf16_rne(float v) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return as_type<bfloat>(ushort(0x7FC0u));
    }
    const uint lsb = (bits >> 16u) & 1u;
    return as_type<bfloat>(ushort((bits + 0x7FFFu + lsb) >> 16u));
}

constant uint BS_IDX_MAX_HEAD_DIM = 256u;

struct BlockPoolRmsNormMropeParams {
    uint num_blocks;
    uint block_size;
    uint head_dim;
    uint rotary_dim;
    uint raw_start_token;
    uint dst_start_block;
    uint pos_start_block;
    float eps;
    float theta_base;
    uint _pad0;
};

kernel void block_pool_rmsnorm_mrope_bf16(
    device const bfloat* raw_keys [[buffer(0)]],
    device const float* k_norm_weight [[buffer(1)]],
    device const int* block_positions [[buffer(2)]],
    device const uchar* selector [[buffer(3)]],
    device bfloat* pooled_keys [[buffer(4)]],
    constant BlockPoolRmsNormMropeParams& p [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (b >= p.num_blocks || p.head_dim == 0u || p.head_dim > BS_IDX_MAX_HEAD_DIM) {
        return;
    }

    threadgroup float smem_val[BS_IDX_MAX_HEAD_DIM];
    threadgroup float smem_red[8u];

    const ulong base_tok = ulong(p.raw_start_token) + ulong(b) * ulong(p.block_size);
    const float inv_bs = 1.0f / float(p.block_size);
    float sq_sum = 0.0f;
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        float acc = 0.0f;
        for (uint j = 0u; j < p.block_size; ++j) {
            acc += float(raw_keys[(base_tok + ulong(j)) * ulong(p.head_dim) + ulong(d)]);
        }
        const float mean = acc * inv_bs;
        smem_val[d] = mean;
        sq_sum = fma(mean, mean, sq_sum);
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint num_sgs = (tg_size + 31u) >> 5u;
    const float sg_sq = simd_sum(sq_sum);
    if (lane == 0u) {
        smem_red[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint g = 0u; g < num_sgs; ++g) {
        total_sq += smem_red[g];
    }
    const float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.eps);
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        smem_val[d] = smem_val[d] * inv_rms * k_norm_weight[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rot_half = p.rotary_dim >> 1u;
    const ulong pos_row = ulong(p.pos_start_block + b) * 3ul;
    device bfloat* dst = pooled_keys + ulong(p.dst_start_block + b) * ulong(p.head_dim);
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        if (d < rot_half) {
            const uint axis = uint(selector[d]);
            const float coord = float(block_positions[pos_row + ulong(axis)]);
            const float freq = coord * pow(p.theta_base, -2.0f * float(d) / float(p.rotary_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = smem_val[d];
            const float x1 = smem_val[d + rot_half];
            dst[d] = bs_f32_to_bf16_rne(x0 * c - x1 * s);
            dst[d + rot_half] = bs_f32_to_bf16_rne(x0 * s + x1 * c);
        } else if (d >= p.rotary_dim) {
            dst[d] = bs_f32_to_bf16_rne(smem_val[d]);
        }
    }
}

struct BlockIndexerQPrepParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    uint weight_head_stride;
    uint apply_norm;
    float eps;
    float theta_base;
    uint _pad0;
};

template <typename SrcT>
kernel void block_indexer_q_rmsnorm_mrope_bf16_impl(
    device const SrcT* q_in [[buffer(0)]],
    device const float* q_norm_weight [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    device const uchar* selector [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    constant BlockIndexerQPrepParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dim [[threads_per_threadgroup]]) {
    const uint tg_size = tg_dim.x;
    const uint h = group.x;
    const uint t = group.y;
    if (h >= p.num_heads || t >= p.tokens || p.head_dim == 0u || p.head_dim > BS_IDX_MAX_HEAD_DIM) {
        return;
    }

    threadgroup float smem_val[BS_IDX_MAX_HEAD_DIM];
    threadgroup float smem_red[8u];

    const ulong head_base = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
    if (p.apply_norm != 0u) {
        float sq_sum = 0.0f;
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            const float v = float(q_in[head_base + ulong(d)]);
            smem_val[d] = v;
            sq_sum = fma(v, v, sq_sum);
        }
        const uint sg = tid >> 5u;
        const uint lane = tid & 31u;
        const uint num_sgs = (tg_size + 31u) >> 5u;
        const float sg_sq = simd_sum(sq_sum);
        if (lane == 0u) {
            smem_red[sg] = sg_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        for (uint g = 0u; g < num_sgs; ++g) {
            total_sq += smem_red[g];
        }
        const float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.eps);
        const ulong w_base = ulong(h) * ulong(p.weight_head_stride);
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            smem_val[d] = smem_val[d] * inv_rms * q_norm_weight[w_base + ulong(d)];
        }
    } else {
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            smem_val[d] = float(q_in[head_base + ulong(d)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rot_half = p.rotary_dim >> 1u;
    const ulong pos_row = ulong(p.pos_offset + t) * 3ul;
    device bfloat* dst = q_out + head_base;
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        if (d < rot_half) {
            const uint axis = uint(selector[d]);
            const float coord = float(positions[pos_row + ulong(axis)]);
            const float freq = coord * pow(p.theta_base, -2.0f * float(d) / float(p.rotary_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = smem_val[d];
            const float x1 = smem_val[d + rot_half];
            dst[d] = bs_f32_to_bf16_rne(x0 * c - x1 * s);
            dst[d + rot_half] = bs_f32_to_bf16_rne(x0 * s + x1 * c);
        } else if (d >= p.rotary_dim) {
            dst[d] = bs_f32_to_bf16_rne(smem_val[d]);
        }
    }
}

using BlockIndexerQPrepBf16Fn = void(
    device const bfloat*,
    device const float*,
    device const int*,
    device const uchar*,
    device bfloat*,
    constant BlockIndexerQPrepParams&,
    uint2,
    uint,
    uint2);

using BlockIndexerQPrepF32Fn = void(
    device const float*,
    device const float*,
    device const int*,
    device const uchar*,
    device bfloat*,
    constant BlockIndexerQPrepParams&,
    uint2,
    uint,
    uint2);

template [[host_name("block_indexer_q_rmsnorm_mrope_bf16")]]
kernel BlockIndexerQPrepBf16Fn block_indexer_q_rmsnorm_mrope_bf16_impl<bfloat>;

template [[host_name("block_indexer_q_f32_rmsnorm_mrope_bf16")]]
kernel BlockIndexerQPrepF32Fn block_indexer_q_rmsnorm_mrope_bf16_impl<float>;

// Simdgroup BF16 block indexer scorer (`1` simdgroup = `32` threads scores up to
// `4` consecutive blocks while keeping `Q` in FP32 registers; handles `tokens == 1`,
// `num_blocks < 64`, and non-128 head dimensions).
kernel void block_indexer_score_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* pooled_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant BlockIndexerScoreTensorParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint b0 = tg_pos.x * 4u;
    const uint t = tg_pos.y;
    if (b0 >= p.num_blocks || t >= p.tokens) {
        return;
    }
    const uint query_end = p.query_offset + t + 1u;
    const uint complete_blocks = query_end / p.block_size;
    const uint b_end = min(b0 + 4u, p.num_blocks);
    device float* score_row = scores + ulong(t) * ulong(p.num_blocks);

    if (p.num_heads == 4u && p.head_dim == 128u) {
        const ulong q_t_base = ulong(t) * 512ul;
        const float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + ulong(simd_lid) * 4ul));
        const float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + 128ul + ulong(simd_lid) * 4ul));
        const float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + 256ul + ulong(simd_lid) * 4ul));
        const float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + 384ul + ulong(simd_lid) * 4ul));
        for (uint b = b0; b < b_end; ++b) {
            if (b >= complete_blocks) {
                if (simd_lid == 0u) {
                    score_row[b] = -INFINITY;
                }
                continue;
            }
            const float4 kv = float4(*reinterpret_cast<device const bfloat4*>(
                pooled_k + ulong(b) * 128ul + ulong(simd_lid) * 4ul));
            const float d0 = simd_sum(dot(q0, kv));
            const float d1 = simd_sum(dot(q1, kv));
            const float d2 = simd_sum(dot(q2, kv));
            const float d3 = simd_sum(dot(q3, kv));
            if (simd_lid == 0u) {
                float total = 0.0f;
                if (d0 > 0.0f) total += d0;
                if (d1 > 0.0f) total += d1;
                if (d2 > 0.0f) total += d2;
                if (d3 > 0.0f) total += d3;
                score_row[b] = total * p.inv_sqrt_dim;
            }
        }
        return;
    }

    for (uint b = b0; b < b_end; ++b) {
        if (b >= complete_blocks) {
            if (simd_lid == 0u) {
                score_row[b] = -INFINITY;
            }
            continue;
        }
        device const bfloat* k_row = pooled_k + ulong(b) * ulong(p.head_dim);
        float total_score = 0.0f;
        for (uint h = 0u; h < p.num_heads; ++h) {
            device const bfloat* q_row =
                q + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
            float dsum = 0.0f;
            for (uint d = simd_lid; d < p.head_dim; d += 32u) {
                dsum = fma(float(q_row[d]), float(k_row[d]), dsum);
            }
            dsum = simd_sum(dsum);
            if (dsum > 0.0f) {
                total_score += dsum;
            }
        }
        if (simd_lid == 0u) {
            score_row[b] = total_score * p.inv_sqrt_dim;
        }
    }
}

// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` BF16 ReLU-summed block indexer score
// (`block_indexer_score_tensor_bf16`, `num_heads == 4`, `head_dim == 128`).
//
// Reads BF16 `q` and BF16 `pooled_k` directly via 128-bit `uint4` (`8 x bfloat`)
// vector loads (`2x` less DRAM traffic than FP32 `block_indexer_score_tensor_f32`).
kernel void block_indexer_score_tensor_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* pooled_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant BlockIndexerScoreTensorParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint b_base = group.x * 64u;
    const uint t_base = group.y * 16u;
    if (b_base >= p.num_blocks || t_base >= p.tokens) {
        return;
    }

    const uint t_end = min(t_base + 16u, p.tokens);
    const uint b_end = min(b_base + 64u, p.num_blocks);
    const uint t_valid = t_end - t_base;
    const uint b_valid = b_end - b_base;
    const uint max_complete_blocks = (p.query_offset + t_end) / p.block_size;

    if (b_base >= max_complete_blocks) {
        const uint total_out = t_valid * b_valid;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            const uint lt = idx / b_valid;
            const uint lb = idx % b_valid;
            scores[ulong(t_base + lt) * ulong(p.num_blocks) + ulong(b_base + lb)] = -INFINITY;
        }
        return;
    }

    threadgroup BlockIndexerTensorTgMem tg_mem;
    const uint sg = tid >> 5u;
    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;

    constexpr auto desc_set = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    auto q_t = tensor(
        &tg_mem.u.ab.q_tile[sg_m * 32u * 32u],
        extents<int, 32, 32>{},
        array<int, 2>{1, 32});
    auto k_t = tensor(
        &tg_mem.u.ab.k_tile[sg_n * 32u * 32u],
        extents<int, 32, 32>{},
        array<int, 2>{1, 32});
    auto acc = op_set.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();

    const uint m_valid = t_valid * 4u;
    const uint load_row_base = tid >> 2u;     // 0..31 (32 rows per step, 2 steps = 64 rows)
    const uint load_col = (tid & 3u) * 8u;    // 0, 8, 16, 24 (uint4 = 8 bfloats per thread)

    for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            const uint r = step * 32u + load_row_base;
            threadgroup bfloat* q_dst = tg_mem.u.ab.q_tile + r * 32u + load_col;
            if (r < m_valid) {
                const ulong q_off = (ulong(t_base) * 4ul + ulong(r)) * 128ul + ulong(k0 + load_col);
                *reinterpret_cast<threadgroup uint4*>(q_dst) =
                    *reinterpret_cast<device const uint4*>(q + q_off);
            } else {
                *reinterpret_cast<threadgroup uint4*>(q_dst) = uint4(0u);
            }

            threadgroup bfloat* k_dst = tg_mem.u.ab.k_tile + r * 32u + load_col;
            if (r < b_valid) {
                const ulong k_off = ulong(b_base + r) * 128ul + ulong(k0 + load_col);
                *reinterpret_cast<threadgroup uint4*>(k_dst) =
                    *reinterpret_cast<device const uint4*>(pooled_k + k_off);
            } else {
                *reinterpret_cast<threadgroup uint4*>(k_dst) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 == 0u) {
            op_set.run(q_t, k_t, acc);
        } else {
            op_acc.run(q_t, k_t, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_slice = tensor(
        &tg_mem.u.c_tile[sg_m * 32u * 32u],
        extents<int, 32, 32>{},
        array<int, 2>{1, 32});

    #pragma unroll
    for (uint phase = 0u; phase < 2u; ++phase) {
        if (sg_n == phase) {
            acc.store(c_slice);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b_sub_base = b_base + phase * 32u;
        const uint b_sub_valid = (b_sub_base < p.num_blocks)
            ? min(32u, p.num_blocks - b_sub_base)
            : 0u;
        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint lt = idx >> 5u;
            const uint lb = idx & 31u;
            if (lt < t_valid && lb < b_sub_valid) {
                const uint t = t_base + lt;
                const uint b = b_sub_base + lb;
                const uint complete = (p.query_offset + t + 1u) / p.block_size;
                float out_val;
                if (b >= complete) {
                    out_val = -INFINITY;
                } else {
                    const uint m0 = lt * 4u;
                    const float d0 = tg_mem.u.c_tile[(m0 + 0u) * 32u + lb];
                    const float d1 = tg_mem.u.c_tile[(m0 + 1u) * 32u + lb];
                    const float d2 = tg_mem.u.c_tile[(m0 + 2u) * 32u + lb];
                    const float d3 = tg_mem.u.c_tile[(m0 + 3u) * 32u + lb];
                    float total = 0.0f;
                    if (d0 > 0.0f) total += d0;
                    if (d1 > 0.0f) total += d1;
                    if (d2 > 0.0f) total += d2;
                    if (d3 > 0.0f) total += d3;
                    out_val = total * p.inv_sqrt_dim;
                }
                scores[ulong(t) * ulong(p.num_blocks) + ulong(b)] = out_val;
            }
        }
        if (phase == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Lane (`<= 8` lanes) Batched QSA Verify Kernels
// (`block_indexer_q_f32_mrope_bf16_batched8`, `block_indexer_score_bf16_batched8`,
//  `block_sparse_q_bf16_r8_batched8`, `block_sparse_tile_list_r8_batched8`,
//  `block_sparse_gqa_tree_buf_tensor_hd256_{bf16,int8}_r8_batched8`)
// ---------------------------------------------------------------------------

struct BlockIndexerQPrepLaneDesc {
    uint row_offset;
    uint tokens;
    uint pos_offset;
    uint _pad0;
};

struct BlockIndexerQPrepBatched8Params {
    uint num_lanes;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    float theta_base;
    uint _pad0;
    BlockIndexerQPrepLaneDesc lanes[8];
};

// Multi-lane (up to 8 lanes) prenormed FP32 -> BF16 interleaved 3D MRoPE for
// block-indexer queries. Grid: `(num_heads, max_lane_tokens, num_lanes)`, TG: `(64, 1, 1)`.
kernel void block_indexer_q_f32_mrope_bf16_batched8(
    device const float* q_in [[buffer(0)]],
    device const uchar* selector [[buffer(1)]],
    device bfloat* q_out [[buffer(2)]],
    device const int* pos0 [[buffer(3)]],
    device const int* pos1 [[buffer(4)]],
    device const int* pos2 [[buffer(5)]],
    device const int* pos3 [[buffer(6)]],
    device const int* pos4 [[buffer(7)]],
    device const int* pos5 [[buffer(8)]],
    device const int* pos6 [[buffer(9)]],
    device const int* pos7 [[buffer(10)]],
    constant BlockIndexerQPrepBatched8Params& bp [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_dim [[threads_per_threadgroup]]) {
    const uint lane = group.z;
    const uint h = group.x;
    const uint t = group.y;
    if (lane >= bp.num_lanes || lane >= 8u || h >= bp.num_heads
        || bp.head_dim == 0u || bp.head_dim > BS_IDX_MAX_HEAD_DIM) {
        return;
    }
    const BlockIndexerQPrepLaneDesc ld = bp.lanes[lane];
    if (t >= ld.tokens) {
        return;
    }
    device const int* positions = (lane < 4u)
        ? ((lane < 2u) ? ((lane == 0u) ? pos0 : pos1) : ((lane == 2u) ? pos2 : pos3))
        : ((lane < 6u) ? ((lane == 4u) ? pos4 : pos5) : ((lane == 6u) ? pos6 : pos7));

    threadgroup float smem_val[BS_IDX_MAX_HEAD_DIM];
    const uint tg_size = tg_dim.x;
    const ulong head_base =
        (ulong(ld.row_offset + t) * ulong(bp.num_heads) + ulong(h)) * ulong(bp.head_dim);
    for (uint d = tid; d < bp.head_dim; d += tg_size) {
        smem_val[d] = q_in[head_base + ulong(d)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rot_half = bp.rotary_dim >> 1u;
    const ulong pos_row = ulong(ld.pos_offset + t) * 3ul;
    device bfloat* dst = q_out + head_base;
    for (uint d = tid; d < bp.head_dim; d += tg_size) {
        if (d < rot_half) {
            const uint axis = uint(selector[d]);
            const float coord = float(positions[pos_row + ulong(axis)]);
            const float freq = coord * pow(bp.theta_base, -2.0f * float(d) / float(bp.rotary_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = smem_val[d];
            const float x1 = smem_val[d + rot_half];
            dst[d] = bs_f32_to_bf16_rne(x0 * c - x1 * s);
            dst[d + rot_half] = bs_f32_to_bf16_rne(x0 * s + x1 * c);
        } else if (d >= bp.rotary_dim) {
            dst[d] = bs_f32_to_bf16_rne(smem_val[d]);
        }
    }
}

struct BlockIndexerScoreLaneDesc {
    uint row_offset;
    uint tokens;
    uint num_blocks;
    uint query_offset;
};

struct BlockIndexerScoreBatched8Params {
    uint num_lanes;
    uint num_heads;
    uint head_dim;
    uint block_size;
    uint score_stride;
    float inv_sqrt_dim;
    BlockIndexerScoreLaneDesc lanes[8];
};

// Multi-lane (up to 8 lanes) BF16 block indexer scorer (`1` simdgroup scores up to
// `4` consecutive blocks per lane, matching `block_indexer_score_bf16` bit-for-bit).
// Grid: `(ceil_div(max_lane_blocks, 4), max_lane_tokens, num_lanes)`, TG: `(32, 1, 1)`.
kernel void block_indexer_score_bf16_batched8(
    device const bfloat* q [[buffer(0)]],
    device float* scores [[buffer(1)]],
    device const bfloat* pk0 [[buffer(2)]],
    device const bfloat* pk1 [[buffer(3)]],
    device const bfloat* pk2 [[buffer(4)]],
    device const bfloat* pk3 [[buffer(5)]],
    device const bfloat* pk4 [[buffer(6)]],
    device const bfloat* pk5 [[buffer(7)]],
    device const bfloat* pk6 [[buffer(8)]],
    device const bfloat* pk7 [[buffer(9)]],
    constant BlockIndexerScoreBatched8Params& bp [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint lane = tg_pos.z;
    const uint b0 = tg_pos.x * 4u;
    const uint t = tg_pos.y;
    if (lane >= bp.num_lanes || lane >= 8u) {
        return;
    }
    const BlockIndexerScoreLaneDesc ld = bp.lanes[lane];
    if (b0 >= ld.num_blocks || t >= ld.tokens) {
        return;
    }
    device const bfloat* pooled_k = (lane < 4u)
        ? ((lane < 2u) ? ((lane == 0u) ? pk0 : pk1) : ((lane == 2u) ? pk2 : pk3))
        : ((lane < 6u) ? ((lane == 4u) ? pk4 : pk5) : ((lane == 6u) ? pk6 : pk7));

    const uint query_end = ld.query_offset + t + 1u;
    const uint complete_blocks = query_end / bp.block_size;
    const uint b_end = min(b0 + 4u, ld.num_blocks);
    device float* score_row = scores + ulong(ld.row_offset + t) * ulong(bp.score_stride);

    if (bp.num_heads == 4u && bp.head_dim == 128u) {
        const ulong q_t_base = ulong(ld.row_offset + t) * 512ul;
        const float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + ulong(simd_lid) * 4ul));
        const float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + 128ul + ulong(simd_lid) * 4ul));
        const float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + 256ul + ulong(simd_lid) * 4ul));
        const float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(q + q_t_base + 384ul + ulong(simd_lid) * 4ul));
        for (uint b = b0; b < b_end; ++b) {
            if (b >= complete_blocks) {
                if (simd_lid == 0u) {
                    score_row[b] = -INFINITY;
                }
                continue;
            }
            const float4 kv = float4(*reinterpret_cast<device const bfloat4*>(
                pooled_k + ulong(b) * 128ul + ulong(simd_lid) * 4ul));
            const float d0 = simd_sum(dot(q0, kv));
            const float d1 = simd_sum(dot(q1, kv));
            const float d2 = simd_sum(dot(q2, kv));
            const float d3 = simd_sum(dot(q3, kv));
            if (simd_lid == 0u) {
                float total = 0.0f;
                if (d0 > 0.0f) total += d0;
                if (d1 > 0.0f) total += d1;
                if (d2 > 0.0f) total += d2;
                if (d3 > 0.0f) total += d3;
                score_row[b] = total * bp.inv_sqrt_dim;
            }
        }
        return;
    }

    for (uint b = b0; b < b_end; ++b) {
        if (b >= complete_blocks) {
            if (simd_lid == 0u) {
                score_row[b] = -INFINITY;
            }
            continue;
        }
        device const bfloat* k_row = pooled_k + ulong(b) * ulong(bp.head_dim);
        float total_score = 0.0f;
        for (uint h = 0u; h < bp.num_heads; ++h) {
            device const bfloat* q_row =
                q + (ulong(ld.row_offset + t) * ulong(bp.num_heads) + ulong(h)) * ulong(bp.head_dim);
            float dsum = 0.0f;
            for (uint d = simd_lid; d < bp.head_dim; d += 32u) {
                dsum = fma(float(q_row[d]), float(k_row[d]), dsum);
            }
            dsum = simd_sum(dsum);
            if (dsum > 0.0f) {
                total_score += dsum;
            }
        }
        if (simd_lid == 0u) {
            score_row[b] = total_score * bp.inv_sqrt_dim;
        }
    }
}

struct BlockSparseQPackR8LaneDesc {
    uint row_offset;
    uint tokens;
};

struct BlockSparseQPackR8Batched8Params {
    uint num_lanes;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint q_groups;
    uint lane_tile_q_elems;
    BlockSparseQPackR8LaneDesc lanes[8];
};

// Multi-lane (up to 8 lanes) RNE BF16 query packing for `r8` block-sparse GQA.
// Grid: `(kv_groups, max_tiles, num_lanes)`, TG: `(256, 1, 1)`.
kernel void block_sparse_q_bf16_r8_batched8(
    device const float* q [[buffer(0)]],
    device bfloat* tile_q [[buffer(1)]],
    constant BlockSparseQPackR8Batched8Params& bp [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = group.z;
    const uint kv_groups = bp.num_kv_heads * bp.q_groups;
    const uint tile_idx = group.y;
    if (lane >= bp.num_lanes || lane >= 8u || group.x >= kv_groups || bp.head_dim != 256u) {
        return;
    }
    const BlockSparseQPackR8LaneDesc ld = bp.lanes[lane];
    const uint t_base = tile_idx * BS_R8_TILE_ROWS;
    if (t_base >= ld.tokens) {
        return;
    }
    const uint kv_head = group.x / bp.q_groups;
    const uint qg = group.x % bp.q_groups;
    const uint gqa = bp.num_q_heads / bp.num_kv_heads;
    const uint q_head_base = kv_head * gqa + qg * BS_R8_GQA_GROUP;
    const uint q_valid = min(BS_R8_GQA_GROUP, (kv_head + 1u) * gqa - q_head_base);
    const uint r_valid = min(BS_R8_TILE_ROWS, ld.tokens - t_base);

    const uint m = tid >> 2u;          // 0..63
    const uint d0 = (tid & 3u) * 64u;  // 0, 64, 128, 192
    const uint r_tok = m >> 3u;
    const uint qh_l = m & 7u;

    device bfloat* dst_tile = tile_q
        + ulong(lane) * ulong(bp.lane_tile_q_elems)
        + ulong(tile_idx * kv_groups + group.x) * (64ul * 256ul);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst_tile + m * 256u + d0);
    if (r_tok < r_valid && qh_l < q_valid) {
        device const float4* src4 = reinterpret_cast<device const float4*>(
            q + ((ulong(ld.row_offset + t_base + r_tok) * ulong(bp.num_q_heads)
                + ulong(q_head_base + qh_l)) * 256ul + ulong(d0)));
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) {
            dst4[u] = bfloat4(src4[u]);
        }
    } else {
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) {
            dst4[u] = bfloat4(bfloat(0.0f));
        }
    }
}

struct BlockSparseTileListR8LaneDesc {
    uint row_offset;
    uint tokens;
    uint topk_blocks;
    uint cache_len;
    uint tree_base_plus1;
    uint _pad0;
};

struct BlockSparseTileListR8Batched8Params {
    uint num_lanes;
    uint topk_stride;
    uint block_size;
    uint list_stride;
    uint max_tiles_per_lane;
    uint _pad0;
    BlockSparseTileListR8LaneDesc lanes[8];
};

// Multi-lane (up to 8 lanes) `r8` block-list union for speculative tree / causal verify.
// Grid: `(max_tiles_per_lane, num_lanes, 1)`, TG: `(256, 1, 1)`.
kernel void block_sparse_tile_list_r8_batched8(
    device const int* block_indices [[buffer(0)]],
    device const int* query_ends [[buffer(1)]],
    device uint* tile_lists [[buffer(2)]],
    device uint* tile_counts [[buffer(3)]],
    constant BlockSparseTileListR8Batched8Params& bp [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup BlockSparseTileListR8TgMem tg;
    const uint lane = tg_pos.y;
    const uint tile_idx = tg_pos.x;
    if (lane >= bp.num_lanes || lane >= 8u || tile_idx >= bp.max_tiles_per_lane) {
        return;
    }
    const BlockSparseTileListR8LaneDesc ld = bp.lanes[lane];
    BlockSparseTileListR8Params lp;
    lp.tokens = ld.tokens;
    lp.topk_blocks = ld.topk_blocks;
    lp.block_size = bp.block_size;
    lp.cache_len = ld.cache_len;
    lp.list_stride = bp.list_stride;
    lp.tree_base_plus1 = ld.tree_base_plus1;
    block_sparse_tile_list_r8_core(
        block_indices + ulong(ld.row_offset) * ulong(bp.topk_stride),
        query_ends + ulong(ld.row_offset),
        tile_lists + ulong(lane * bp.max_tiles_per_lane) * ulong(bp.list_stride),
        tile_counts + ulong(lane * bp.max_tiles_per_lane),
        lp, bp.topk_stride, tile_idx, tid, tg);
}

struct BlockSparseGqaTreeBufR8LaneDesc {
    uint row_offset;
    uint tokens;
    uint cache_len;
    uint tree_base;
    uint anc_mask_offset;
    uint partial_slot_base;
};

struct BlockSparseGqaTreeBufR8Batched8Params {
    uint num_lanes;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint kv_row_bytes;
    uint kv_scales_offset;
    uint splits;
    uint q_groups;
    uint list_stride;
    uint max_tiles_per_lane;
    uint lane_tile_q_elems;
    float scale;
    uint _pad0;
    BlockSparseGqaTreeBufR8LaneDesc lanes[8];
};

using BlockSparseTreeBufTensorR8Batched8Fn = void(
    device const bfloat*,
    device const uint*,
    device const uint*,
    device const int*,
    device float*,
    device float*,
    constant BlockSparseGqaTreeBufR8Batched8Params&,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    uint3,
    uint);

// Multi-lane (up to 8 lanes) Metal 4 TensorOps `r8` tree-masked block-sparse GQA (`HD = 256`).
// Grid: `(splits * kv_groups, max_tiles_per_lane, num_lanes)`, TG: `(256, 1, 1)`.
template <uint FMT>
kernel void block_sparse_gqa_tree_buf_tensor_hd256_r8_batched8_impl(
    device const bfloat* tile_q_all [[buffer(0)]],
    device const uint* tile_lists_all [[buffer(1)]],
    device const uint* tile_counts_all [[buffer(2)]],
    device const int* query_ends_all [[buffer(3)]],
    device float* out_or_partial_all [[buffer(4)]],
    device float* meta_all [[buffer(5)]],
    constant BlockSparseGqaTreeBufR8Batched8Params& bp [[buffer(6)]],
    device const uchar* k0 [[buffer(7)]],
    device const uchar* k1 [[buffer(8)]],
    device const uchar* k2 [[buffer(9)]],
    device const uchar* k3 [[buffer(10)]],
    device const uchar* k4 [[buffer(11)]],
    device const uchar* k5 [[buffer(12)]],
    device const uchar* k6 [[buffer(13)]],
    device const uchar* k7 [[buffer(14)]],
    device const uchar* v0 [[buffer(15)]],
    device const uchar* v1 [[buffer(16)]],
    device const uchar* v2 [[buffer(17)]],
    device const uchar* v3 [[buffer(18)]],
    device const uchar* v4 [[buffer(19)]],
    device const uchar* v5 [[buffer(20)]],
    device const uchar* v6 [[buffer(21)]],
    device const uchar* v7 [[buffer(22)]],
    device const uint* anc0 [[buffer(23)]],
    device const uint* anc1 [[buffer(24)]],
    device const uint* anc2 [[buffer(25)]],
    device const uint* anc3 [[buffer(26)]],
    device const uint* anc4 [[buffer(27)]],
    device const uint* anc5 [[buffer(28)]],
    device const uint* anc6 [[buffer(29)]],
    device const uint* anc7 [[buffer(30)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup BlockSparseTensorR8TgMem tg_mem;
    const uint lane = group.z;
    if (lane >= bp.num_lanes || lane >= 8u) {
        return;
    }
    const BlockSparseGqaTreeBufR8LaneDesc ld = bp.lanes[lane];
    if (group.y * BS_R8_TILE_ROWS >= ld.tokens) {
        return;
    }
    device const uchar* k_cache = (lane < 4u)
        ? ((lane < 2u) ? ((lane == 0u) ? k0 : k1) : ((lane == 2u) ? k2 : k3))
        : ((lane < 6u) ? ((lane == 4u) ? k4 : k5) : ((lane == 6u) ? k6 : k7));
    device const uchar* v_cache = (lane < 4u)
        ? ((lane < 2u) ? ((lane == 0u) ? v0 : v1) : ((lane == 2u) ? v2 : v3))
        : ((lane < 6u) ? ((lane == 4u) ? v4 : v5) : ((lane == 6u) ? v6 : v7));
    device const uint* anc_masks_buf = (lane < 4u)
        ? ((lane < 2u) ? ((lane == 0u) ? anc0 : anc1) : ((lane == 2u) ? anc2 : anc3))
        : ((lane < 6u) ? ((lane == 4u) ? anc4 : anc5) : ((lane == 6u) ? anc6 : anc7));

    BlockSparseGqaR8Params lp;
    lp.tokens = ld.tokens;
    lp.num_q_heads = bp.num_q_heads;
    lp.num_kv_heads = bp.num_kv_heads;
    lp.head_dim = bp.head_dim;
    lp.block_size = bp.block_size;
    lp.cache_len = ld.cache_len;
    lp.kv_row_bytes = bp.kv_row_bytes;
    lp.kv_scales_offset = bp.kv_scales_offset;
    lp.splits = bp.splits;
    lp.q_groups = bp.q_groups;
    lp.list_stride = bp.list_stride;
    lp.scale = bp.scale;

    device const bfloat* tile_q = tile_q_all + ulong(lane) * ulong(bp.lane_tile_q_elems);
    device const uint* tile_lists =
        tile_lists_all + ulong(lane * bp.max_tiles_per_lane) * ulong(bp.list_stride);
    device const uint* tile_counts = tile_counts_all + ulong(lane * bp.max_tiles_per_lane);
    device const int* query_ends = query_ends_all + ulong(ld.row_offset);
    device float* dst_buf = (bp.splits <= 1u)
        ? (out_or_partial_all + ulong(ld.row_offset) * ulong(bp.num_q_heads) * 256ul)
        : (out_or_partial_all + ulong(ld.partial_slot_base) * 256ul);
    device float* meta_buf = meta_all + ulong(ld.partial_slot_base) * 2ul;

    block_sparse_gqa_tensor_hd256_r8_core<FMT, true>(
        tile_q, k_cache, v_cache, tile_lists, tile_counts, query_ends,
        dst_buf, meta_buf, lp, ld.tree_base, ld.anc_mask_offset,
        anc_masks_buf, tg_mem, uint2(group.x, group.y), tid);
}

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8_batched8")]]
kernel BlockSparseTreeBufTensorR8Batched8Fn
    block_sparse_gqa_tree_buf_tensor_hd256_r8_batched8_impl<BS_TENSOR_FMT_BF16>;

template [[host_name("block_sparse_gqa_tree_buf_tensor_hd256_int8_r8_batched8")]]
kernel BlockSparseTreeBufTensorR8Batched8Fn
    block_sparse_gqa_tree_buf_tensor_hd256_r8_batched8_impl<BS_TENSOR_FMT_INT8>;
