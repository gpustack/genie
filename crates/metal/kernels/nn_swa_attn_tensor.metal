// Metal 4.0 Apple10+ TensorOps GQA-packed sliding-window ring-KV attention
// (`head_dim = 128`, `bfloat` ring buffers).
//
// - `swa_ring_attn_tensor_hd128_bf16`: `BQ = 64` GQA-packed rows (`4` bands x
//   `1` simdgroup = `128` threads), `BK = 32`, `O(window_size)` direct-DMA
//   non-wrap tiles + `8 KiB` unioned wrap/tail staging (`10.27 KiB` static SRAM).
// - `swa_ring_attn_split_tensor_bq16_hd128_bf16`: `BQ = 16` (`1` simdgroup =
//   `32` threads) Split-KV decode writing `(partial, meta)` compatible with
//   `attention_tensor_split_combine`.
// - `swa_ring_attn_tree_tensor_hd128_bf16`: `BQ = 64` GQA-packed speculative
//   tree attention (`tokens <= 16`) with separate prefix-window and tree-tile
//   passes so ring wraparound across tree slots never aliases prefix slots.
//
// Uses compile-time `NN_SWA_CT64` indices on all `64`-element `cooperative_tensor`
// loops to prevent `!llvm.loop` dynamic indexing and VGPR spills on Metal 4.0.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr ushort SWA_TENSOR_HD = 128u;
constant constexpr ushort SWA_TENSOR_BK = 32u;
constant constexpr uint SWA_MAX_TREE_TOKENS = 16u;
constant constexpr float SWA_TENSOR_LOG2E = 1.44269504088896340736f;

struct SwaRingAttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint tokens;
    uint start_pos;
    uint window_size;
    uint ring_capacity;
    uint q_row_stride;
    uint gate_row_stride;
    uint out_row_stride;
    float scale;
    uint has_gate;
    uint split_kv_tiles;
    uint split_count;
    uint reserved0;
    uint reserved1;
};

struct SwaRingTreeAttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint tokens;
    uint start_pos;
    uint window_size;
    uint ring_capacity;
    uint q_row_stride;
    uint gate_row_stride;
    uint out_row_stride;
    float scale;
    uint has_gate;
};

struct SwaRingTreeMasksParams {
    uint depths[16];
    uint anc_masks[16];
};

struct SwaRingSplitCombineParams {
    uint tokens;
    uint num_q_heads;
    uint head_dim;
    uint splits;
    uint gate_row_stride;
    uint out_row_stride;
    uint has_gate;
    uint reserved0;
};

static inline short2 swa_mxu_coord(ushort lane) {
    const short qid = short(lane >> 2u);
    return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1u) & 3u));
}

#define NN_SWA_CT8(M, B) \
    M((B) + 0) M((B) + 1) M((B) + 2) M((B) + 3) \
    M((B) + 4) M((B) + 5) M((B) + 6) M((B) + 7)
#define NN_SWA_CT64(M) \
    NN_SWA_CT8(M, 0)  NN_SWA_CT8(M, 8)  NN_SWA_CT8(M, 16) NN_SWA_CT8(M, 24) \
    NN_SWA_CT8(M, 32) NN_SWA_CT8(M, 40) NN_SWA_CT8(M, 48) NN_SWA_CT8(M, 56)

template <ushort NumBands>
struct SwaTensorTgMem {
    union Stage {
        alignas(16) bfloat p_hi[uint(NumBands) * 16u * 16u];
        alignas(16) bfloat kv_wrap[uint(SWA_TENSOR_BK) * uint(SWA_TENSOR_HD)]; // 8,192 B
    } stage;
    alignas(16) bfloat smem_p[uint(NumBands) * 16u * 16u];
    alignas(16) float row_meta[uint(NumBands) * 16u];
    alignas(16) float m_init[uint(NumBands) * 16u];
    uint tg_any_rescale;
};

// Stage `tile_len` K rows starting at logical position `k_base` into `kv_wrap`.
template <ushort Threads>
static inline void swa_stage_wrap_k(device const bfloat* k_ring,
                                    threadgroup bfloat* kv_wrap,
                                    uint kvh,
                                    uint num_kv_heads,
                                    uint ring_capacity,
                                    uint k_base,
                                    uint tile_len,
                                    uint tid) {
    constexpr uint TotalChunks = uint(SWA_TENSOR_BK) * (uint(SWA_TENSOR_HD) / 8u);
    ulong row_stride = ulong(num_kv_heads) * ulong(SWA_TENSOR_HD);
    for (uint c = tid; c < TotalChunks; c += uint(Threads)) {
        uint r = c >> 4u;
        uint col = (c & 15u) << 3u;
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&kv_wrap[r * uint(SWA_TENSOR_HD) + col]);
        if (r < tile_len) {
            uint slot = (k_base + r) % ring_capacity;
            device const uint4* src = reinterpret_cast<device const uint4*>(
                k_ring + ulong(slot) * row_stride + ulong(kvh) * ulong(SWA_TENSOR_HD) + ulong(col));
            dst[0] = src[0];
        } else {
            dst[0] = uint4(0u);
        }
    }
}

// Stage up to 16 V rows starting at logical position `k_base + row_off` into `kv_wrap`.
template <ushort Threads>
static inline void swa_stage_wrap_v16(device const bfloat* v_ring,
                                      threadgroup bfloat* kv_wrap,
                                      uint kvh,
                                      uint num_kv_heads,
                                      uint ring_capacity,
                                      uint k_base,
                                      uint row_off,
                                      uint tile_len,
                                      uint tid) {
    constexpr uint TotalChunks = 16u * (uint(SWA_TENSOR_HD) / 8u);
    ulong row_stride = ulong(num_kv_heads) * ulong(SWA_TENSOR_HD);
    for (uint c = tid; c < TotalChunks; c += uint(Threads)) {
        uint r = c >> 4u;
        uint col = (c & 15u) << 3u;
        uint logical_r = row_off + r;
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&kv_wrap[r * uint(SWA_TENSOR_HD) + col]);
        if (logical_r < tile_len) {
            uint slot = (k_base + logical_r) % ring_capacity;
            device const uint4* src = reinterpret_cast<device const uint4*>(
                v_ring + ulong(slot) * row_stride + ulong(kvh) * ulong(SWA_TENSOR_HD) + ulong(col));
            dst[0] = src[0];
        } else {
            dst[0] = uint4(0u);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Causal GQA-packed SWA ring attention (`BQ = 64`, `BK = 32`, `HD = 128`)
// ---------------------------------------------------------------------------

template <ushort NumBands, bool SplitKv>
static inline void swa_ring_attn_tensor_hd128_core(
    device const float* q,
    device const bfloat* k_ring,
    device const bfloat* v_ring,
    device const float* gate,
    device float* out_or_partial,
    device float* meta,
    constant SwaRingAttnParams& p,
    threadgroup SwaTensorTgMem<NumBands>& tg_mem,
    uint3 group,
    uint tid) {
    constexpr ushort BQ = NumBands * 16u;
    constexpr ushort BK = SWA_TENSOR_BK;
    constexpr ushort HD = SWA_TENSOR_HD;
    constexpr ushort Threads = NumBands * 32u;
    static_assert(sizeof(SwaTensorTgMem<NumBands>) <= 10768u,
                  "SwaTensorTgMem must stay <= 10768 B (10.52 KiB)");

    if (p.num_kv_heads == 0u || p.num_q_heads == 0u || (p.num_q_heads % p.num_kv_heads) != 0u
        || p.head_dim != uint(HD) || p.window_size == 0u || p.ring_capacity < p.window_size) {
        return;
    }
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint total_q_rows = p.tokens * gqa;
    const uint qb = group.x;
    const uint kvh = group.y;
    const uint split = SplitKv ? group.z : 0u;
    const uint splits = SplitKv ? max(p.split_count, 1u) : 1u;
    const uint q_start = qb * uint(BQ);
    if (kvh >= p.num_kv_heads || q_start >= total_q_rows || split >= splits) {
        return;
    }
    const uint q_valid_rows = min(uint(BQ), total_q_rows - q_start);
    const uint qi_first = q_start / gqa;
    const uint qi_last = (q_start + q_valid_rows - 1u) / gqa;
    const uint q_pos_first = p.start_pos + qi_first;
    const uint q_pos_last = p.start_pos + qi_last;
    const uint block_k_lo = (q_pos_first + 1u > p.window_size)
        ? (q_pos_first + 1u - p.window_size)
        : 0u;
    const uint block_k_hi = q_pos_last + 1u;

    const uint chunk = SplitKv ? (max(p.split_kv_tiles, 1u) * uint(BK)) : (block_k_hi - block_k_lo);
    const uint k_start = SplitKv ? (block_k_lo + split * chunk) : block_k_lo;
    const uint k_end = SplitKv ? min(block_k_hi, k_start + chunk) : block_k_hi;
    const uint total_qh = p.tokens * p.num_q_heads;
    const ulong split_qh_base = ulong(split) * ulong(total_qh);

    if (k_start >= k_end) {
        if constexpr (SplitKv) {
            if (tid < q_valid_rows) {
                const uint qf = q_start + tid;
                const uint qi = qf / gqa;
                const uint h = kvh * gqa + (qf % gqa);
                const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * 2ul;
                *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    const ushort band = ushort(tid >> 5u);
    const ushort lane = ushort(tid & 31u);
    const bool band_active = (uint(band) * 16u < q_valid_rows);
    const short2 mcoord = swa_mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);

    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p = tg_mem.smem_p;
    threadgroup float* row_meta = tg_mem.row_meta;
    threadgroup uint& tg_any_rescale = tg_mem.tg_any_rescale;
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(smem_p);

    auto pt_band = tensor(&smem_p[uint(band) * 16u * 16u], extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto pt_band_hi = tensor(&stage.p_hi[uint(band) * 16u * 16u], extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto smem_k_wrap = tensor(&stage.kv_wrap[0], extents<int, HD, BK>{}, array<int, 2>{1, int(HD)});
    auto smem_v_wrap = tensor(&stage.kv_wrap[0], extents<int, HD, 16>{}, array<int, 2>{1, int(HD)});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, HD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv16_desc = matmul2d_descriptor(
        16, HD, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_bf16;
    matmul2d<pv16_desc, execution_simdgroup> pv16;

    using q_ct_t = decltype(qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    auto q_ct = qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (band_active) {
        #define NN_SWA_LOAD_Q(I) \
            { \
                auto idx = q_ct.get_multidimensional_index(ushort(I)); \
                const uint q_flat = q_start + uint(band) * 16u + uint(idx[1]); \
                if (q_flat < total_q_rows) { \
                    const uint qi = q_flat / gqa; \
                    const uint h = kvh * gqa + (q_flat % gqa); \
                    const uint d = uint(idx[0]); \
                    q_ct[ushort(I)] = bfloat(q[ulong(qi) * ulong(p.q_row_stride) + ulong(h) * uint(HD) + ulong(d)]); \
                } else { \
                    q_ct[ushort(I)] = bfloat(0.0f); \
                } \
            }
        NN_SWA_CT64(NN_SWA_LOAD_Q)
        #undef NN_SWA_LOAD_Q
    }

    auto out_acc = pv16.template get_destination_cooperative_tensor<decltype(pt_band), decltype(smem_v_wrap), float>();
    #define NN_SWA_ZERO_O(I) out_acc[ushort(I)] = 0.0f;
    NN_SWA_CT64(NN_SWA_ZERO_O)
    #undef NN_SWA_ZERO_O
    #define NN_SWA_RESCALE_O(I) \
        { \
            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
            const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
            if (rsc != 1.0f) { \
                out_acc[ushort(I)] *= rsc; \
            } \
        }

    const uint qr0 = uint(band) * 16u + cy;
    const uint qr1 = qr0 + 8u;
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    const uint q_pos0 = p.start_pos + ((q_start + qr0) / gqa);
    const uint q_pos1 = p.start_pos + ((q_start + qr1) / gqa);
    const uint min_k0 = (q_pos0 + 1u > p.window_size) ? (q_pos0 + 1u - p.window_size) : 0u;
    const uint min_k1 = (q_pos1 + 1u > p.window_size) ? (q_pos1 + 1u - p.window_size) : 0u;

    float running_max[2] = { -INFINITY, -INFINITY };
    float running_sum[2] = { 0.0f, 0.0f };
    const float score_scale = p.scale * SWA_TENSOR_LOG2E;
    const int kv_stride_elems = int(p.num_kv_heads * uint(HD));
    constexpr float LAZY_MAX_STEP = 4.0f;

    for (uint k_base = k_start; k_base < k_end; k_base += uint(BK)) {
        const uint tile_len = min(uint(BK), k_end - k_base);
        const uint slot_start = k_base % p.ring_capacity;
        const bool direct_tile = (tile_len == uint(BK)) && (slot_start + uint(BK) <= p.ring_capacity);

        if (tid == 0u) {
            tg_any_rescale = 0u;
        }

        auto scores_f32 = qk_bf16.template get_destination_cooperative_tensor<q_ct_t, decltype(smem_k_wrap), float>();
        if (direct_tile) {
            if (band_active) {
                device bfloat* k_dev = const_cast<device bfloat*>(
                    k_ring + (ulong(slot_start) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(HD));
                auto dev_k = tensor(k_dev, extents<int, HD, BK>{}, array<int, 2>{1, kv_stride_elems});
                qk_bf16.run(q_ct, dev_k, scores_f32);
            }
        } else {
            swa_stage_wrap_k<Threads>(
                k_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, tile_len, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                qk_bf16.run(q_ct, smem_k_wrap, scores_f32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat4 p_hi_reg[2];
        if (band_active) {
            const float4 sc_quad[4] = {
                float4(scores_f32[0],  scores_f32[1],  scores_f32[2],  scores_f32[3]),
                float4(scores_f32[4],  scores_f32[5],  scores_f32[6],  scores_f32[7]),
                float4(scores_f32[8],  scores_f32[9],  scores_f32[10], scores_f32[11]),
                float4(scores_f32[12], scores_f32[13], scores_f32[14], scores_f32[15]),
            };
            const uint k_lo0 = cx * 4u;
            const uint k_hi0 = 16u + cx * 4u;

            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint qr = (r_sub == 0u) ? qr0 : qr1;
                const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                const uint q_pos = (r_sub == 0u) ? q_pos0 : q_pos1;
                const uint min_k = (r_sub == 0u) ? min_k0 : min_k1;
                const bool row_all_valid = q_val && (tile_len == uint(BK))
                    && (k_base >= min_k) && (k_base + uint(BK) - 1u <= q_pos);

                float4 lv_lo = sc_quad[r_sub] * score_scale;
                float4 lv_hi = sc_quad[2u + r_sub] * score_scale;
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = k_base + k_lo0 + uint(j);
                        const uint key_hi = k_base + k_hi0 + uint(j);
                        if (!q_val || key_lo >= k_end || key_lo < min_k || key_lo > q_pos) {
                            lv_lo[j] = -INFINITY;
                        }
                        if (!q_val || key_hi >= k_end || key_hi < min_k || key_hi > q_pos) {
                            lv_hi[j] = -INFINITY;
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[r_sub];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[r_sub] - next_max);
                    do_rescale = true;
                }

                float4 ex_lo;
                float4 ex_hi;
                if (row_all_valid) {
                    ex_lo = fast::exp2(lv_lo - next_max);
                    ex_hi = fast::exp2(lv_hi - next_max);
                } else {
                    ex_lo = float4(
                        (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                        (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                        (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                        (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                    ex_hi = float4(
                        (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                        (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                        (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                        (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                }
                float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                running_max[r_sub] = next_max;

                smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
                const bfloat4 bhi = bfloat4(ex_hi);
                p_hi_reg[r_sub] = bhi;
                if (direct_tile) {
                    reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
                }
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        tg_any_rescale = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (direct_tile) {
            if (band_active && tg_any_rescale != 0u) {
                NN_SWA_CT64(NN_SWA_RESCALE_O)
            }
            if (band_active) {
                device bfloat* v_dev0 = const_cast<device bfloat*>(
                    v_ring + (ulong(slot_start) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(HD));
                device bfloat* v_dev1 = v_dev0 + 16ul * ulong(kv_stride_elems);
                auto dev_v0 = tensor(v_dev0, extents<int, HD, 16>{}, array<int, 2>{1, kv_stride_elems});
                auto dev_v1 = tensor(v_dev1, extents<int, HD, 16>{}, array<int, 2>{1, kv_stride_elems});
                pv16.run(pt_band, dev_v0, out_acc);
                pv16.run(pt_band_hi, dev_v1, out_acc);
            }
        } else {
            swa_stage_wrap_v16<Threads>(
                v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, 0u, tile_len, tid);
            if (band_active && tg_any_rescale != 0u) {
                NN_SWA_CT64(NN_SWA_RESCALE_O)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                pv16.run(pt_band, smem_v_wrap, out_acc);
            }
            if (tile_len > 16u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    smem_p4[qr0 * 4u + cx] = p_hi_reg[0];
                    smem_p4[qr1 * 4u + cx] = p_hi_reg[1];
                }
                swa_stage_wrap_v16<Threads>(
                    v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, 16u, tile_len, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    pv16.run(pt_band, smem_v_wrap, out_acc);
                }
            }
        }

        if (k_base + uint(BK) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (band_active && (lane & 9u) == 0u) {
        tg_mem.m_init[qr0] = running_max[0];
        row_meta[qr0] = running_sum[0];
        tg_mem.m_init[qr1] = running_max[1];
        row_meta[qr1] = running_sum[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (SplitKv) {
        if (tid < q_valid_rows) {
            const uint qf = q_start + tid;
            const uint qi = qf / gqa;
            const uint h = kvh * gqa + (qf % gqa);
            const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * 2ul;
            *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(tg_mem.m_init[tid], row_meta[tid]);
        }
        if (band_active) {
            #define NN_SWA_STORE_PARTIAL(I) \
                { \
                    auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                    const uint q_flat_i = q_start + uint(band) * 16u + uint(idx[1]); \
                    if (q_flat_i < total_q_rows) { \
                        const uint qi_i = q_flat_i / gqa; \
                        const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                        const uint d_i = uint(idx[0]); \
                        out_or_partial[(split_qh_base + ulong(qi_i) * ulong(p.num_q_heads) + ulong(h_i)) * ulong(HD) + ulong(d_i)] = \
                            out_acc[ushort(I)]; \
                    } \
                }
            NN_SWA_CT64(NN_SWA_STORE_PARTIAL)
            #undef NN_SWA_STORE_PARTIAL
        }
    } else {
        (void)meta;
        if (band_active) {
            #define NN_SWA_STORE_OUT(I) \
                { \
                    auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                    const uint row_i = uint(band) * 16u + uint(idx[1]); \
                    const uint q_flat_i = q_start + row_i; \
                    if (q_flat_i < total_q_rows) { \
                        const uint qi_i = q_flat_i / gqa; \
                        const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                        const uint d_i = uint(idx[0]); \
                        const float denom = row_meta[row_i]; \
                        float val = (denom > 0.0f) ? (out_acc[ushort(I)] / denom) : 0.0f; \
                        if (p.has_gate != 0u) { \
                            const float gv = gate[ulong(qi_i) * ulong(p.gate_row_stride) + ulong(h_i) * uint(HD) + ulong(d_i)]; \
                            val = val / (1.0f + exp(-gv)); \
                        } \
                        out_or_partial[ulong(qi_i) * ulong(p.out_row_stride) + ulong(h_i) * uint(HD) + ulong(d_i)] = val; \
                    } \
                }
            NN_SWA_CT64(NN_SWA_STORE_OUT)
            #undef NN_SWA_STORE_OUT
        }
    }
    #undef NN_SWA_RESCALE_O
}

kernel void swa_ring_attn_tensor_hd128_bf16(device const float* q [[buffer(0)]],
                                            device const bfloat* k_ring [[buffer(1)]],
                                            device const bfloat* v_ring [[buffer(2)]],
                                            device const float* gate [[buffer(3)]],
                                            device float* out [[buffer(4)]],
                                            constant SwaRingAttnParams& p [[buffer(5)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SwaTensorTgMem<4u> tg_mem;
    swa_ring_attn_tensor_hd128_core<4u, false>(
        q, k_ring, v_ring, gate, out, nullptr, p, tg_mem, group, tid);
}

kernel void swa_ring_attn_split_tensor_bq16_hd128_bf16(device const float* q [[buffer(0)]],
                                                       device const bfloat* k_ring [[buffer(1)]],
                                                       device const bfloat* v_ring [[buffer(2)]],
                                                       device float* partial [[buffer(3)]],
                                                       device float* meta [[buffer(4)]],
                                                       constant SwaRingAttnParams& p [[buffer(5)]],
                                                       uint3 group [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SwaTensorTgMem<1u> tg_mem;
    swa_ring_attn_tensor_hd128_core<1u, true>(
        q, k_ring, v_ring, nullptr, partial, meta, p, tg_mem, group, tid);
}

// Causal `BQ = 64` Split-KV SWA ring attention (`head_dim = 128`, `bfloat` rings).
// Fills all GPU cores when `base_tgs < wave_tgs && base_tgs * tiles >= wave_tgs`.
kernel void swa_ring_attn_split_tensor_hd128_bf16(device const float* q [[buffer(0)]],
                                                  device const bfloat* k_ring [[buffer(1)]],
                                                  device const bfloat* v_ring [[buffer(2)]],
                                                  device float* partial [[buffer(3)]],
                                                  device float* meta [[buffer(4)]],
                                                  constant SwaRingAttnParams& p [[buffer(5)]],
                                                  uint3 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SwaTensorTgMem<4u> tg_mem;
    swa_ring_attn_tensor_hd128_core<4u, true>(
        q, k_ring, v_ring, nullptr, partial, meta, p, tg_mem, group, tid);
}

// ---------------------------------------------------------------------------
// 2. Speculative tree-masked GQA-packed SWA ring attention (`BQ = 64`, `tokens <= 16`)
//    Phase 1: retained prefix `[prefix_k_lo, start_pos)` in `32`-key tiles
//             (direct-DMA when non-wrap).
//    Phase 2: single `<= 16`-row tree candidate tile gathered from
//             `(start_pos + j) % ring_capacity` and masked by `anc_masks[qi]`
//             + sliding-window lower bound.
// ---------------------------------------------------------------------------

kernel void swa_ring_attn_tree_tensor_hd128_bf16(device const float* q [[buffer(0)]],
                                                 device const bfloat* k_ring [[buffer(1)]],
                                                 device const bfloat* v_ring [[buffer(2)]],
                                                 device const float* gate [[buffer(3)]],
                                                 device float* out [[buffer(4)]],
                                                 constant SwaRingTreeAttnParams& p [[buffer(5)]],
                                                 constant SwaRingTreeMasksParams& m [[buffer(6)]],
                                                 uint3 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort NumBands = 4u;
    constexpr ushort BQ = NumBands * 16u;
    constexpr ushort BK = SWA_TENSOR_BK;
    constexpr ushort HD = SWA_TENSOR_HD;
    constexpr ushort Threads = NumBands * 32u;

    if (p.num_kv_heads == 0u || p.num_q_heads == 0u || (p.num_q_heads % p.num_kv_heads) != 0u
        || p.head_dim != uint(HD) || p.tokens == 0u || p.tokens > SWA_MAX_TREE_TOKENS
        || p.window_size == 0u || p.ring_capacity < p.window_size) {
        return;
    }
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint total_q_rows = p.tokens * gqa;
    const uint qb = group.x;
    const uint kvh = group.y;
    const uint q_start = qb * uint(BQ);
    if (kvh >= p.num_kv_heads || q_start >= total_q_rows) {
        return;
    }
    const uint q_valid_rows = min(uint(BQ), total_q_rows - q_start);

    // Compute tightest retained-prefix lower bound across active tree nodes in this block.
    uint prefix_k_lo = p.start_pos;
    for (uint qf = q_start; qf < q_start + q_valid_rows; ++qf) {
        uint qi_b = qf / gqa;
        uint qd = p.start_pos + m.depths[qi_b];
        uint mk = (qd + 1u > p.window_size) ? (qd + 1u - p.window_size) : 0u;
        prefix_k_lo = min(prefix_k_lo, mk);
    }

    threadgroup SwaTensorTgMem<NumBands> tg_mem;
    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p = tg_mem.smem_p;
    threadgroup float* row_meta = tg_mem.row_meta;
    threadgroup uint& tg_any_rescale = tg_mem.tg_any_rescale;
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(smem_p);

    const ushort band = ushort(tid >> 5u);
    const ushort lane = ushort(tid & 31u);
    const bool band_active = (uint(band) * 16u < q_valid_rows);
    const short2 mcoord = swa_mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);

    auto pt_band = tensor(&smem_p[uint(band) * 16u * 16u], extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto pt_band_hi = tensor(&stage.p_hi[uint(band) * 16u * 16u], extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto smem_k_wrap = tensor(&stage.kv_wrap[0], extents<int, HD, BK>{}, array<int, 2>{1, int(HD)});
    auto smem_v_wrap = tensor(&stage.kv_wrap[0], extents<int, HD, 16>{}, array<int, 2>{1, int(HD)});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, HD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv16_desc = matmul2d_descriptor(
        16, HD, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_bf16;
    matmul2d<pv16_desc, execution_simdgroup> pv16;

    using q_ct_t = decltype(qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    auto q_ct = qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (band_active) {
        #define NN_SWAT_LOAD_Q(I) \
            { \
                auto idx = q_ct.get_multidimensional_index(ushort(I)); \
                const uint q_flat = q_start + uint(band) * 16u + uint(idx[1]); \
                if (q_flat < total_q_rows) { \
                    const uint qi = q_flat / gqa; \
                    const uint h = kvh * gqa + (q_flat % gqa); \
                    const uint d = uint(idx[0]); \
                    q_ct[ushort(I)] = bfloat(q[ulong(qi) * ulong(p.q_row_stride) + ulong(h) * uint(HD) + ulong(d)]); \
                } else { \
                    q_ct[ushort(I)] = bfloat(0.0f); \
                } \
            }
        NN_SWA_CT64(NN_SWAT_LOAD_Q)
        #undef NN_SWAT_LOAD_Q
    }

    auto out_acc = pv16.template get_destination_cooperative_tensor<decltype(pt_band), decltype(smem_v_wrap), float>();
    #define NN_SWAT_ZERO_O(I) out_acc[ushort(I)] = 0.0f;
    NN_SWA_CT64(NN_SWAT_ZERO_O)
    #undef NN_SWAT_ZERO_O
    #define NN_SWAT_RESCALE_O(I) \
        { \
            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
            const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
            if (rsc != 1.0f) { \
                out_acc[ushort(I)] *= rsc; \
            } \
        }

    const uint qr0 = uint(band) * 16u + cy;
    const uint qr1 = qr0 + 8u;
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    const uint qi0 = (q_start + qr0) / gqa;
    const uint qi1 = (q_start + qr1) / gqa;
    const uint qd0 = (q_val0 && qi0 < SWA_MAX_TREE_TOKENS) ? (p.start_pos + m.depths[qi0]) : 0u;
    const uint qd1 = (q_val1 && qi1 < SWA_MAX_TREE_TOKENS) ? (p.start_pos + m.depths[qi1]) : 0u;
    const uint min_k0 = (qd0 + 1u > p.window_size) ? (qd0 + 1u - p.window_size) : 0u;
    const uint min_k1 = (qd1 + 1u > p.window_size) ? (qd1 + 1u - p.window_size) : 0u;
    const uint mask0 = (q_val0 && qi0 < SWA_MAX_TREE_TOKENS) ? m.anc_masks[qi0] : 0u;
    const uint mask1 = (q_val1 && qi1 < SWA_MAX_TREE_TOKENS) ? m.anc_masks[qi1] : 0u;

    float running_max[2] = { -INFINITY, -INFINITY };
    float running_sum[2] = { 0.0f, 0.0f };
    const float score_scale = p.scale * SWA_TENSOR_LOG2E;
    const int kv_stride_elems = int(p.num_kv_heads * uint(HD));
    constexpr float LAZY_MAX_STEP = 4.0f;

    // Phase 1: retained prefix `[prefix_k_lo, p.start_pos)`.
    for (uint k_base = prefix_k_lo; k_base < p.start_pos; k_base += uint(BK)) {
        const uint tile_len = min(uint(BK), p.start_pos - k_base);
        const uint slot_start = k_base % p.ring_capacity;
        const bool direct_tile = (tile_len == uint(BK)) && (slot_start + uint(BK) <= p.ring_capacity);

        if (tid == 0u) {
            tg_any_rescale = 0u;
        }
        auto scores_f32 = qk_bf16.template get_destination_cooperative_tensor<q_ct_t, decltype(smem_k_wrap), float>();
        if (direct_tile) {
            if (band_active) {
                device bfloat* k_dev = const_cast<device bfloat*>(
                    k_ring + (ulong(slot_start) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(HD));
                auto dev_k = tensor(k_dev, extents<int, HD, BK>{}, array<int, 2>{1, kv_stride_elems});
                qk_bf16.run(q_ct, dev_k, scores_f32);
            }
        } else {
            swa_stage_wrap_k<Threads>(
                k_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, tile_len, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                qk_bf16.run(q_ct, smem_k_wrap, scores_f32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat4 p_hi_reg[2];
        if (band_active) {
            const float4 sc_quad[4] = {
                float4(scores_f32[0],  scores_f32[1],  scores_f32[2],  scores_f32[3]),
                float4(scores_f32[4],  scores_f32[5],  scores_f32[6],  scores_f32[7]),
                float4(scores_f32[8],  scores_f32[9],  scores_f32[10], scores_f32[11]),
                float4(scores_f32[12], scores_f32[13], scores_f32[14], scores_f32[15]),
            };
            const uint k_lo0 = cx * 4u;
            const uint k_hi0 = 16u + cx * 4u;
            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint qr = (r_sub == 0u) ? qr0 : qr1;
                const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                const uint min_k = (r_sub == 0u) ? min_k0 : min_k1;
                const bool row_all_valid = q_val && (tile_len == uint(BK)) && (k_base >= min_k);
                float4 lv_lo = sc_quad[r_sub] * score_scale;
                float4 lv_hi = sc_quad[2u + r_sub] * score_scale;
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = k_base + k_lo0 + uint(j);
                        const uint key_hi = k_base + k_hi0 + uint(j);
                        if (!q_val || key_lo >= p.start_pos || key_lo < min_k) {
                            lv_lo[j] = -INFINITY;
                        }
                        if (!q_val || key_hi >= p.start_pos || key_hi < min_k) {
                            lv_hi[j] = -INFINITY;
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[r_sub];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[r_sub] - next_max);
                    do_rescale = true;
                }
                float4 ex_lo = row_all_valid
                    ? fast::exp2(lv_lo - next_max)
                    : float4(
                        (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                        (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                        (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                        (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                float4 ex_hi = row_all_valid
                    ? fast::exp2(lv_hi - next_max)
                    : float4(
                        (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                        (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                        (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                        (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                running_max[r_sub] = next_max;
                smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
                const bfloat4 bhi = bfloat4(ex_hi);
                p_hi_reg[r_sub] = bhi;
                if (direct_tile) {
                    reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
                }
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        tg_any_rescale = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (direct_tile) {
            if (band_active && tg_any_rescale != 0u) {
                NN_SWA_CT64(NN_SWAT_RESCALE_O)
            }
            if (band_active) {
                device bfloat* v_dev0 = const_cast<device bfloat*>(
                    v_ring + (ulong(slot_start) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(HD));
                device bfloat* v_dev1 = v_dev0 + 16ul * ulong(kv_stride_elems);
                auto dev_v0 = tensor(v_dev0, extents<int, HD, 16>{}, array<int, 2>{1, kv_stride_elems});
                auto dev_v1 = tensor(v_dev1, extents<int, HD, 16>{}, array<int, 2>{1, kv_stride_elems});
                pv16.run(pt_band, dev_v0, out_acc);
                pv16.run(pt_band_hi, dev_v1, out_acc);
            }
        } else {
            swa_stage_wrap_v16<Threads>(
                v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, 0u, tile_len, tid);
            if (band_active && tg_any_rescale != 0u) {
                NN_SWA_CT64(NN_SWAT_RESCALE_O)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                pv16.run(pt_band, smem_v_wrap, out_acc);
            }
            if (tile_len > 16u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    smem_p4[qr0 * 4u + cx] = p_hi_reg[0];
                    smem_p4[qr1 * 4u + cx] = p_hi_reg[1];
                }
                swa_stage_wrap_v16<Threads>(
                    v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, 16u, tile_len, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    pv16.run(pt_band, smem_v_wrap, out_acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: single `<= 16`-node tree candidate tile at `(start_pos + j) % ring_capacity`.
    if (tid == 0u) {
        tg_any_rescale = 0u;
    }
    swa_stage_wrap_k<Threads>(
        k_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, p.start_pos, p.tokens, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tree_scores = qk_bf16.template get_destination_cooperative_tensor<q_ct_t, decltype(smem_k_wrap), float>();
    if (band_active) {
        qk_bf16.run(q_ct, smem_k_wrap, tree_scores);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (band_active) {
        const float4 sc_lo[2] = {
            float4(tree_scores[0], tree_scores[1], tree_scores[2], tree_scores[3]),
            float4(tree_scores[4], tree_scores[5], tree_scores[6], tree_scores[7]),
        };
        const uint k_lo0 = cx * 4u;
        #pragma unroll
        for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
            const uint qr = (r_sub == 0u) ? qr0 : qr1;
            const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
            const uint min_k = (r_sub == 0u) ? min_k0 : min_k1;
            const uint mask = (r_sub == 0u) ? mask0 : mask1;
            float4 lv = sc_lo[r_sub] * score_scale;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const uint idx_t = k_lo0 + uint(j);
                const bool allow = q_val && (idx_t < p.tokens)
                    && (((mask >> idx_t) & 1u) != 0u)
                    && ((p.start_pos + m.depths[idx_t]) >= min_k);
                if (!allow) {
                    lv[j] = -INFINITY;
                }
            }
            float tmax = max(max(lv.x, lv.y), max(lv.z, lv.w));
            tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
            tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
            bool do_rescale = false;
            float rescale = 1.0f;
            float next_max = running_max[r_sub];
            if (next_max == -INFINITY) {
                next_max = tmax;
                rescale = 0.0f;
            } else if (tmax > next_max) {
                next_max = tmax;
                rescale = fast::exp2(running_max[r_sub] - next_max);
                do_rescale = true;
            }
            float4 ex = float4(
                (lv.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.x - next_max),
                (lv.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.y - next_max),
                (lv.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.z - next_max),
                (lv.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.w - next_max));
            float tsum = (ex.x + ex.y) + (ex.z + ex.w);
            tsum += simd_shuffle_xor(tsum, 1u);
            tsum += simd_shuffle_xor(tsum, 8u);
            running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
            running_max[r_sub] = next_max;
            smem_p4[qr * 4u + cx] = bfloat4(ex);
            if ((lane & 9u) == 0u) {
                row_meta[qr] = do_rescale ? rescale : 1.0f;
                if (do_rescale) {
                    tg_any_rescale = 1u;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    swa_stage_wrap_v16<Threads>(
        v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, p.start_pos, 0u, p.tokens, tid);
    if (band_active && tg_any_rescale != 0u) {
        NN_SWA_CT64(NN_SWAT_RESCALE_O)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (band_active) {
        pv16.run(pt_band, smem_v_wrap, out_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (band_active && (lane & 9u) == 0u) {
        row_meta[qr0] = running_sum[0];
        row_meta[qr1] = running_sum[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (band_active) {
        #define NN_SWAT_STORE_OUT(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint row_i = uint(band) * 16u + uint(idx[1]); \
                const uint q_flat_i = q_start + row_i; \
                if (q_flat_i < total_q_rows) { \
                    const uint qi_i = q_flat_i / gqa; \
                    const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                    const uint d_i = uint(idx[0]); \
                    const float denom = row_meta[row_i]; \
                    float val = (denom > 0.0f) ? (out_acc[ushort(I)] / denom) : 0.0f; \
                    if (p.has_gate != 0u) { \
                        const float gv = gate[ulong(qi_i) * ulong(p.gate_row_stride) + ulong(h_i) * uint(HD) + ulong(d_i)]; \
                        val = val / (1.0f + exp(-gv)); \
                    } \
                    out[ulong(qi_i) * ulong(p.out_row_stride) + ulong(h_i) * uint(HD) + ulong(d_i)] = val; \
                } \
            }
        NN_SWA_CT64(NN_SWAT_STORE_OUT)
        #undef NN_SWAT_STORE_OUT
    }
    #undef NN_SWAT_RESCALE_O
}

// ---------------------------------------------------------------------------
// 3. Split-KV speculative tree-masked GQA-packed SWA ring attention
//    (`BQ = 64`, `BK = 32`, `HD = 128`, `tokens <= 16`).
//    Phase 1 prefix tiles `[prefix_k_lo, start_pos)` are partitioned across
//    `split = group.z` in `[0, split_count)`. Phase 2's `<= 16`-node tree tile
//    folds into `split == 0` so each tree node is attended exactly once.
// ---------------------------------------------------------------------------

kernel void swa_ring_attn_tree_split_tensor_hd128_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* k_ring [[buffer(1)]],
    device const bfloat* v_ring [[buffer(2)]],
    device float* partial [[buffer(3)]],
    device float* meta [[buffer(4)]],
    constant SwaRingAttnParams& p [[buffer(5)]],
    constant SwaRingTreeMasksParams& m [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort NumBands = 4u;
    constexpr ushort BQ = NumBands * 16u;
    constexpr ushort BK = SWA_TENSOR_BK;
    constexpr ushort HD = SWA_TENSOR_HD;
    constexpr ushort Threads = NumBands * 32u;

    const uint splits = max(p.split_count, 1u);
    const uint split = group.z;
    if (p.num_kv_heads == 0u || p.num_q_heads == 0u || (p.num_q_heads % p.num_kv_heads) != 0u
        || p.head_dim != uint(HD) || p.tokens == 0u || p.tokens > SWA_MAX_TREE_TOKENS
        || p.window_size == 0u || p.ring_capacity < p.window_size || split >= splits) {
        return;
    }
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint total_q_rows = p.tokens * gqa;
    const uint qb = group.x;
    const uint kvh = group.y;
    const uint q_start = qb * uint(BQ);
    if (kvh >= p.num_kv_heads || q_start >= total_q_rows) {
        return;
    }
    const uint q_valid_rows = min(uint(BQ), total_q_rows - q_start);
    const uint total_qh = p.tokens * p.num_q_heads;
    const ulong split_qh_base = ulong(split) * ulong(total_qh);

    uint prefix_k_lo = p.start_pos;
    for (uint qf = q_start; qf < q_start + q_valid_rows; ++qf) {
        const uint qi_b = qf / gqa;
        const uint qd = p.start_pos + m.depths[qi_b];
        const uint mk = (qd + 1u > p.window_size) ? (qd + 1u - p.window_size) : 0u;
        prefix_k_lo = min(prefix_k_lo, mk);
    }

    const uint chunk = max(p.split_kv_tiles, 1u) * uint(BK);
    const uint k_start = prefix_k_lo + split * chunk;
    const uint k_end = min(p.start_pos, k_start + chunk);
    if (split > 0u && k_start >= k_end) {
        if (tid < q_valid_rows) {
            const uint qf = q_start + tid;
            const uint qi = qf / gqa;
            const uint h = kvh * gqa + (qf % gqa);
            const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * 2ul;
            *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup SwaTensorTgMem<NumBands> tg_mem;
    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p = tg_mem.smem_p;
    threadgroup float* row_meta = tg_mem.row_meta;
    threadgroup uint& tg_any_rescale = tg_mem.tg_any_rescale;
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(smem_p);

    const ushort band = ushort(tid >> 5u);
    const ushort lane = ushort(tid & 31u);
    const bool band_active = (uint(band) * 16u < q_valid_rows);
    const short2 mcoord = swa_mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);

    auto pt_band = tensor(&smem_p[uint(band) * 16u * 16u], extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto pt_band_hi = tensor(&stage.p_hi[uint(band) * 16u * 16u], extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto smem_k_wrap = tensor(&stage.kv_wrap[0], extents<int, HD, BK>{}, array<int, 2>{1, int(HD)});
    auto smem_v_wrap = tensor(&stage.kv_wrap[0], extents<int, HD, 16>{}, array<int, 2>{1, int(HD)});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, HD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv16_desc = matmul2d_descriptor(
        16, HD, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_bf16;
    matmul2d<pv16_desc, execution_simdgroup> pv16;

    using q_ct_t = decltype(qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    auto q_ct = qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (band_active) {
        #define NN_SWATS_LOAD_Q(I) \
            { \
                auto idx = q_ct.get_multidimensional_index(ushort(I)); \
                const uint q_flat = q_start + uint(band) * 16u + uint(idx[1]); \
                if (q_flat < total_q_rows) { \
                    const uint qi = q_flat / gqa; \
                    const uint h = kvh * gqa + (q_flat % gqa); \
                    const uint d = uint(idx[0]); \
                    q_ct[ushort(I)] = bfloat(q[ulong(qi) * ulong(p.q_row_stride) + ulong(h) * uint(HD) + ulong(d)]); \
                } else { \
                    q_ct[ushort(I)] = bfloat(0.0f); \
                } \
            }
        NN_SWA_CT64(NN_SWATS_LOAD_Q)
        #undef NN_SWATS_LOAD_Q
    }

    auto out_acc = pv16.template get_destination_cooperative_tensor<decltype(pt_band), decltype(smem_v_wrap), float>();
    #define NN_SWATS_ZERO_O(I) out_acc[ushort(I)] = 0.0f;
    NN_SWA_CT64(NN_SWATS_ZERO_O)
    #undef NN_SWATS_ZERO_O
    #define NN_SWATS_RESCALE_O(I) \
        { \
            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
            const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
            if (rsc != 1.0f) { \
                out_acc[ushort(I)] *= rsc; \
            } \
        }

    const uint qr0 = uint(band) * 16u + cy;
    const uint qr1 = qr0 + 8u;
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    const uint qi0 = (q_start + qr0) / gqa;
    const uint qi1 = (q_start + qr1) / gqa;
    const uint qd0 = (q_val0 && qi0 < SWA_MAX_TREE_TOKENS) ? (p.start_pos + m.depths[qi0]) : 0u;
    const uint qd1 = (q_val1 && qi1 < SWA_MAX_TREE_TOKENS) ? (p.start_pos + m.depths[qi1]) : 0u;
    const uint min_k0 = (qd0 + 1u > p.window_size) ? (qd0 + 1u - p.window_size) : 0u;
    const uint min_k1 = (qd1 + 1u > p.window_size) ? (qd1 + 1u - p.window_size) : 0u;
    const uint mask0 = (q_val0 && qi0 < SWA_MAX_TREE_TOKENS) ? m.anc_masks[qi0] : 0u;
    const uint mask1 = (q_val1 && qi1 < SWA_MAX_TREE_TOKENS) ? m.anc_masks[qi1] : 0u;

    float running_max[2] = { -INFINITY, -INFINITY };
    float running_sum[2] = { 0.0f, 0.0f };
    const float score_scale = p.scale * SWA_TENSOR_LOG2E;
    const int kv_stride_elems = int(p.num_kv_heads * uint(HD));
    constexpr float LAZY_MAX_STEP = 4.0f;

    // Phase 1: this split's slice of retained prefix `[k_start, k_end)`.
    for (uint k_base = k_start; k_base < k_end; k_base += uint(BK)) {
        const uint tile_len = min(uint(BK), k_end - k_base);
        const uint slot_start = k_base % p.ring_capacity;
        const bool direct_tile = (tile_len == uint(BK)) && (slot_start + uint(BK) <= p.ring_capacity);

        if (tid == 0u) {
            tg_any_rescale = 0u;
        }
        auto scores_f32 = qk_bf16.template get_destination_cooperative_tensor<q_ct_t, decltype(smem_k_wrap), float>();
        if (direct_tile) {
            if (band_active) {
                device bfloat* k_dev = const_cast<device bfloat*>(
                    k_ring + (ulong(slot_start) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(HD));
                auto dev_k = tensor(k_dev, extents<int, HD, BK>{}, array<int, 2>{1, kv_stride_elems});
                qk_bf16.run(q_ct, dev_k, scores_f32);
            }
        } else {
            swa_stage_wrap_k<Threads>(
                k_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, tile_len, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                qk_bf16.run(q_ct, smem_k_wrap, scores_f32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat4 p_hi_reg[2];
        if (band_active) {
            const float4 sc_quad[4] = {
                float4(scores_f32[0],  scores_f32[1],  scores_f32[2],  scores_f32[3]),
                float4(scores_f32[4],  scores_f32[5],  scores_f32[6],  scores_f32[7]),
                float4(scores_f32[8],  scores_f32[9],  scores_f32[10], scores_f32[11]),
                float4(scores_f32[12], scores_f32[13], scores_f32[14], scores_f32[15]),
            };
            const uint k_lo0 = cx * 4u;
            const uint k_hi0 = 16u + cx * 4u;
            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint qr = (r_sub == 0u) ? qr0 : qr1;
                const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                const uint min_k = (r_sub == 0u) ? min_k0 : min_k1;
                const bool row_all_valid = q_val && (tile_len == uint(BK)) && (k_base >= min_k);
                float4 lv_lo = sc_quad[r_sub] * score_scale;
                float4 lv_hi = sc_quad[2u + r_sub] * score_scale;
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = k_base + k_lo0 + uint(j);
                        const uint key_hi = k_base + k_hi0 + uint(j);
                        if (!q_val || key_lo >= k_end || key_lo < min_k) {
                            lv_lo[j] = -INFINITY;
                        }
                        if (!q_val || key_hi >= k_end || key_hi < min_k) {
                            lv_hi[j] = -INFINITY;
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[r_sub];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[r_sub] - next_max);
                    do_rescale = true;
                }
                float4 ex_lo = row_all_valid
                    ? fast::exp2(lv_lo - next_max)
                    : float4(
                        (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                        (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                        (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                        (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                float4 ex_hi = row_all_valid
                    ? fast::exp2(lv_hi - next_max)
                    : float4(
                        (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                        (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                        (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                        (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                running_max[r_sub] = next_max;
                smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
                const bfloat4 bhi = bfloat4(ex_hi);
                p_hi_reg[r_sub] = bhi;
                if (direct_tile) {
                    reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
                }
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        tg_any_rescale = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (direct_tile) {
            if (band_active && tg_any_rescale != 0u) {
                NN_SWA_CT64(NN_SWATS_RESCALE_O)
            }
            if (band_active) {
                device bfloat* v_dev0 = const_cast<device bfloat*>(
                    v_ring + (ulong(slot_start) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(HD));
                device bfloat* v_dev1 = v_dev0 + 16ul * ulong(kv_stride_elems);
                auto dev_v0 = tensor(v_dev0, extents<int, HD, 16>{}, array<int, 2>{1, kv_stride_elems});
                auto dev_v1 = tensor(v_dev1, extents<int, HD, 16>{}, array<int, 2>{1, kv_stride_elems});
                pv16.run(pt_band, dev_v0, out_acc);
                pv16.run(pt_band_hi, dev_v1, out_acc);
            }
        } else {
            swa_stage_wrap_v16<Threads>(
                v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, 0u, tile_len, tid);
            if (band_active && tg_any_rescale != 0u) {
                NN_SWA_CT64(NN_SWATS_RESCALE_O)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                pv16.run(pt_band, smem_v_wrap, out_acc);
            }
            if (tile_len > 16u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    smem_p4[qr0 * 4u + cx] = p_hi_reg[0];
                    smem_p4[qr1 * 4u + cx] = p_hi_reg[1];
                }
                swa_stage_wrap_v16<Threads>(
                    v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, k_base, 16u, tile_len, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    pv16.run(pt_band, smem_v_wrap, out_acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: fold the `<= 16`-node tree candidate tile into `split == 0`.
    if (split == 0u) {
        if (tid == 0u) {
            tg_any_rescale = 0u;
        }
        swa_stage_wrap_k<Threads>(
            k_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, p.start_pos, p.tokens, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tree_scores = qk_bf16.template get_destination_cooperative_tensor<q_ct_t, decltype(smem_k_wrap), float>();
        if (band_active) {
            qk_bf16.run(q_ct, smem_k_wrap, tree_scores);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (band_active) {
            const float4 sc_lo[2] = {
                float4(tree_scores[0], tree_scores[1], tree_scores[2], tree_scores[3]),
                float4(tree_scores[4], tree_scores[5], tree_scores[6], tree_scores[7]),
            };
            const uint k_lo0 = cx * 4u;
            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint qr = (r_sub == 0u) ? qr0 : qr1;
                const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                const uint min_k = (r_sub == 0u) ? min_k0 : min_k1;
                const uint mask = (r_sub == 0u) ? mask0 : mask1;
                float4 lv = sc_lo[r_sub] * score_scale;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint idx_t = k_lo0 + uint(j);
                    const bool allow = q_val && (idx_t < p.tokens)
                        && (((mask >> idx_t) & 1u) != 0u)
                        && ((p.start_pos + m.depths[idx_t]) >= min_k);
                    if (!allow) {
                        lv[j] = -INFINITY;
                    }
                }
                float tmax = max(max(lv.x, lv.y), max(lv.z, lv.w));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[r_sub];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[r_sub] - next_max);
                    do_rescale = true;
                }
                float4 ex = float4(
                    (lv.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.x - next_max),
                    (lv.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.y - next_max),
                    (lv.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.z - next_max),
                    (lv.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv.w - next_max));
                float tsum = (ex.x + ex.y) + (ex.z + ex.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                running_max[r_sub] = next_max;
                smem_p4[qr * 4u + cx] = bfloat4(ex);
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        tg_any_rescale = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        swa_stage_wrap_v16<Threads>(
            v_ring, stage.kv_wrap, kvh, p.num_kv_heads, p.ring_capacity, p.start_pos, 0u, p.tokens, tid);
        if (band_active && tg_any_rescale != 0u) {
            NN_SWA_CT64(NN_SWATS_RESCALE_O)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (band_active) {
            pv16.run(pt_band, smem_v_wrap, out_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (band_active && (lane & 9u) == 0u) {
        tg_mem.m_init[qr0] = running_max[0];
        row_meta[qr0] = running_sum[0];
        tg_mem.m_init[qr1] = running_max[1];
        row_meta[qr1] = running_sum[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < q_valid_rows) {
        const uint qf = q_start + tid;
        const uint qi = qf / gqa;
        const uint h = kvh * gqa + (qf % gqa);
        const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * 2ul;
        *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(tg_mem.m_init[tid], row_meta[tid]);
    }
    if (band_active) {
        #define NN_SWATS_STORE_PARTIAL(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint q_flat_i = q_start + uint(band) * 16u + uint(idx[1]); \
                if (q_flat_i < total_q_rows) { \
                    const uint qi_i = q_flat_i / gqa; \
                    const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                    const uint d_i = uint(idx[0]); \
                    partial[(split_qh_base + ulong(qi_i) * ulong(p.num_q_heads) + ulong(h_i)) * ulong(HD) + ulong(d_i)] = \
                        out_acc[ushort(I)]; \
                } \
            }
        NN_SWA_CT64(NN_SWATS_STORE_PARTIAL)
        #undef NN_SWATS_STORE_PARTIAL
    }
    #undef NN_SWATS_RESCALE_O
}

// ---------------------------------------------------------------------------
// 4. Gated strided Split-KV online-softmax combine (FP32 or FP16 output).
//    Fuses `out = (partial / denom) * sigmoid(gate)` in one pass with explicit
//    `gate_row_stride` and `out_row_stride` so zero-split QKVG buffers need
//    neither an extra `mul_sigmoid` nor an `f32_to_f16` pass.
// ---------------------------------------------------------------------------

template <bool WriteF16>
static inline void swa_ring_attn_split_combine_impl(
    device const float* partial,
    device const float* meta,
    device const float* gate,
    device void* out_raw,
    constant SwaRingSplitCombineParams& p,
    threadgroup float* sh_w,
    threadgroup float& sh_inv_denom,
    uint row_qh,
    uint d) {
    const uint total_qh = p.tokens * p.num_q_heads;
    const uint splits = max(p.splits, 1u);
    if (p.num_q_heads == 0u || row_qh >= total_qh) {
        return;
    }
    const uint qi = row_qh / p.num_q_heads;
    const uint h = row_qh % p.num_q_heads;
    const ulong out_idx = ulong(qi) * ulong(p.out_row_stride) + ulong(h) * ulong(p.head_dim) + ulong(d);
    const ulong gate_idx = ulong(qi) * ulong(p.gate_row_stride) + ulong(h) * ulong(p.head_dim) + ulong(d);

    if (splits <= 128u && p.head_dim >= 32u) {
        if (d < 32u) {
            float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            float local_max = -INFINITY;
            #define NN_SWA_COMB_LOAD(K_IDX, M_REG, L_REG) \
                { \
                    const uint sk = d + (K_IDX) * 32u; \
                    if (sk < splits) { \
                        const ulong idx = (ulong(sk) * ulong(total_qh) + ulong(row_qh)) * 2ul; \
                        const float2 ml = *reinterpret_cast<device const float2*>(&meta[idx]); \
                        if (ml.y > 0.0f && isfinite(ml.x)) { \
                            (M_REG) = ml.x; \
                            (L_REG) = ml.y; \
                            local_max = max(local_max, ml.x); \
                        } \
                    } \
                }
            NN_SWA_COMB_LOAD(0u, m0, l0)
            NN_SWA_COMB_LOAD(1u, m1, l1)
            NN_SWA_COMB_LOAD(2u, m2, l2)
            NN_SWA_COMB_LOAD(3u, m3, l3)
            #undef NN_SWA_COMB_LOAD
            const float m_max = simd_max(local_max);
            float sum_part = 0.0f;
            #define NN_SWA_COMB_W(K_IDX, M_REG, L_REG) \
                { \
                    const uint sk = d + (K_IDX) * 32u; \
                    if (sk < splits) { \
                        const float wk = ((L_REG) > 0.0f && isfinite(m_max)) ? fast::exp2((M_REG) - m_max) : 0.0f; \
                        sh_w[sk] = wk; \
                        sum_part += (L_REG) * wk; \
                    } \
                }
            NN_SWA_COMB_W(0u, m0, l0)
            NN_SWA_COMB_W(1u, m1, l1)
            NN_SWA_COMB_W(2u, m2, l2)
            NN_SWA_COMB_W(3u, m3, l3)
            #undef NN_SWA_COMB_W
            const float denom = simd_sum(sum_part);
            if (d == 0u) {
                sh_inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d >= p.head_dim) {
            return;
        }
        const float inv_denom = sh_inv_denom;
        float val = 0.0f;
        if (inv_denom != 0.0f) {
            float acc = 0.0f;
            for (uint s = 0u; s < splits; ++s) {
                const float w = sh_w[s];
                if (w > 0.0f) {
                    const ulong base_qh = ulong(s) * ulong(total_qh) + ulong(row_qh);
                    acc += partial[base_qh * ulong(p.head_dim) + ulong(d)] * w;
                }
            }
            val = acc * inv_denom;
            if (p.has_gate != 0u) {
                const float gv = gate[gate_idx];
                val = val / (1.0f + exp(-gv));
            }
        }
        if constexpr (WriteF16) {
            reinterpret_cast<device half*>(out_raw)[out_idx] = half(clamp(val, -65504.0f, 65504.0f));
        } else {
            reinterpret_cast<device float*>(out_raw)[out_idx] = val;
        }
        return;
    }

    if (d >= p.head_dim) {
        return;
    }
    float m_max = -INFINITY;
    for (uint s = 0u; s < splits; ++s) {
        const ulong idx = (ulong(s) * ulong(total_qh) + ulong(row_qh)) * 2ul;
        const float2 ml = *reinterpret_cast<device const float2*>(&meta[idx]);
        if (ml.y > 0.0f && isfinite(ml.x)) {
            m_max = max(m_max, ml.x);
        }
    }
    float acc = 0.0f;
    float denom = 0.0f;
    if (isfinite(m_max)) {
        for (uint s = 0u; s < splits; ++s) {
            const ulong base_qh = ulong(s) * ulong(total_qh) + ulong(row_qh);
            const float2 ml = *reinterpret_cast<device const float2*>(&meta[base_qh * 2ul]);
            if (ml.y > 0.0f && isfinite(ml.x)) {
                const float wk = fast::exp2(ml.x - m_max);
                denom += ml.y * wk;
                acc += partial[base_qh * ulong(p.head_dim) + ulong(d)] * wk;
            }
        }
    }
    float val = (denom > 0.0f && isfinite(denom)) ? (acc / denom) : 0.0f;
    if (p.has_gate != 0u && denom > 0.0f && isfinite(denom)) {
        const float gv = gate[gate_idx];
        val = val / (1.0f + exp(-gv));
    }
    if constexpr (WriteF16) {
        reinterpret_cast<device half*>(out_raw)[out_idx] = half(clamp(val, -65504.0f, 65504.0f));
    } else {
        reinterpret_cast<device float*>(out_raw)[out_idx] = val;
    }
}

kernel void swa_ring_attn_split_combine_f32(device const float* partial [[buffer(0)]],
                                            device const float* meta [[buffer(1)]],
                                            device const float* gate [[buffer(2)]],
                                            device float* out [[buffer(3)]],
                                            constant SwaRingSplitCombineParams& p [[buffer(4)]],
                                            uint row_qh [[threadgroup_position_in_grid]],
                                            uint d [[thread_index_in_threadgroup]]) {
    threadgroup float sh_w[128];
    threadgroup float sh_inv_denom;
    swa_ring_attn_split_combine_impl<false>(
        partial, meta, gate, out, p, sh_w, sh_inv_denom, row_qh, d);
}

kernel void swa_ring_attn_split_combine_to_f16(device const float* partial [[buffer(0)]],
                                               device const float* meta [[buffer(1)]],
                                               device const float* gate [[buffer(2)]],
                                               device half* out [[buffer(3)]],
                                               constant SwaRingSplitCombineParams& p [[buffer(4)]],
                                               uint row_qh [[threadgroup_position_in_grid]],
                                               uint d [[thread_index_in_threadgroup]]) {
    threadgroup float sh_w[128];
    threadgroup float sh_inv_denom;
    swa_ring_attn_split_combine_impl<true>(
        partial, meta, gate, out, p, sh_w, sh_inv_denom, row_qh, d);
}
