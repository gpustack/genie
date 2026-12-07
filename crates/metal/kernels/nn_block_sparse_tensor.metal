// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` block-sparse causal GQA kernels
// (`genie-tensor.metallib`), strictly model-agnostic and shape-parameterized.
//
// Kernels:
// - `block_sparse_gqa_tensor_hd256_{bf16,int8}` (`DepthSlices = 4`, `SliceD = 64`,
//   `128` threads = `4` warps/TG, `8,704 B` = `8.50 KiB` TG SRAM -> `4` TGs/core)
// - `block_sparse_gqa_tensor_hd128_{bf16,int8}` (`DepthSlices = 2`, `SliceD = 64`,
//   `64` threads = `2` warps/TG, `4,608 B` = `4.50 KiB` TG SRAM)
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

#define NN_BS_CT32(OP) \
    OP(0)  OP(1)  OP(2)  OP(3)  OP(4)  OP(5)  OP(6)  OP(7)  \
    OP(8)  OP(9)  OP(10) OP(11) OP(12) OP(13) OP(14) OP(15) \
    OP(16) OP(17) OP(18) OP(19) OP(20) OP(21) OP(22) OP(23) \
    OP(24) OP(25) OP(26) OP(27) OP(28) OP(29) OP(30) OP(31)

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
static inline void bs_stage_kv_chunk32(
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
        device const uint2* src2 = reinterpret_cast<device const uint2*>(
            cache + row_byte + ulong(kv_head * uint(HD) + d0));
        threadgroup bfloat4* dst_bf4 = reinterpret_cast<threadgroup bfloat4*>(dst_row + d0);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint2 raw = src2[i];
            dst_bf4[i * 2u + 0u] = bfloat4(float4(as_type<char4>(raw.x)) * sc);
            dst_bf4[i * 2u + 1u] = bfloat4(float4(as_type<char4>(raw.y)) * sc);
        }
    }
}

template <ushort HD, uint FMT>
static inline void block_sparse_gqa_tensor_core(
    device const float* q,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const int* block_indices,
    device const int* query_ends,
    device float* out_or_partial,
    device float* meta,
    constant BlockSparseGqaSplitParams& p,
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
    const int tail_start = (query_end / bs_i) * bs_i;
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
        const bool k_valid = (kp_sm >= 0);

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
    block_sparse_gqa_tensor_core<HD, FMT>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, p,
        tg_mem, group, tid);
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
