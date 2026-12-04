// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` Split-KV GQA-shared paged INT8
// relative-position attention (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`,
// `rel_dim <= 32`) and intra-TG Split-K (`SK = 4`) small-batch `Q6G64` / `Q4G64`
// MoE matrix primitives, compiled into `genie-tensor.metallib`.
//
// 1. Paged INT8 RelPos Split-KV Attention (`BQ = 32` / `BQ = 64` fused `(query, GQA)`
//    rows, `2` / `4` simdgroups = `64` / `128` threads/TG):
//    - Covers multi-query decode/verify (`M >= 2`, causal or tree-masked, `1..=8`
//      batched lanes) and long-context prefill chunks.
//    - Full kernels use direct hardware `tensor` DMA for both `qk_i8`
//      (`int8 x int8 -> int32`) and `pv32` (`bfloat x int8 -> float`) with `2`
//      barriers/page (`2.38 KiB` / `4.50 KiB` TG SRAM). Dedicated low-VGPR
//      pure-prefix kernels (`*_split_prefix{,_b8}_hd128`) handle full unmasked
//      prefix pages outside the relative-position window without
//      RelPos/tree/sinks/gate register pressure, using coalesced `128`-bit `int4`
//      `V` staging into `threadgroup int8_t` (`4 KiB`) overlapped with online
//      softmax (`2` barriers/page total), paired with tail splits on the full
//      kernel and unified `4`-warp `attn_relpos_int8_split_reduce_hd128`.
//    - Launches `kvh` fastest when `q_blocks == 1` to share per-page scale cache
//      lines and DRAM bursts across KV heads, and `q_block` fastest in reverse
//      causal order when `q_blocks > 1` so co-scheduled query blocks share KV in SLC.
//    - Supports direct `FP16` output (`RELPOS_SPLIT_FLAG_OUT_F16`) + tail zero-padding
//      in both `splits == 1` epilogue and `attn_relpos_int8_split_reduce_hd128`.
//
// 2. Intra-TG Split-K (`SK = 4`, `BN = 32`, `128` threads/TG, `8.0 KiB` TG SRAM)
//    small-M `Q6G64` (`q6_matmul_sg_tensor_sk4_m32`, `q6_matmul_sg_tensor_split5_sk4_m32`)
//    and `Q4G64` Grouped MoE (`moe_gemm_{w13_situ_q4_idx,w13_situ_q4,w2_q4}_tensor_{bf16_,}sk4_m16`):
//    - `4` warps in one TG stride `g = sg; g < k_groups; g += 4` on the same `32`
//      output rows, coalescing full `128 B` cache lines (`4 x 32 B` for Q4, `4 x 48 B`
//      for Q6) inside a `4 KiB` L1 row footprint while doubling/quadrupling TG count
//      across 40+ GPU cores and evaluating all `128` epilogue lanes in parallel.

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

constant float RELPOS_SPLIT_INV_SQRT_HD = 0.08838834764831845f; // 1 / sqrt(128)
constant float RELPOS_SPLIT_LOG2E = 1.4426950408889634f;
constant float RELPOS_SPLIT_LAZY_MAX_STEP = 4.0f;

constant uint RELPOS_SPLIT_FLAG_SINKS = 1u << 0u;
constant uint RELPOS_SPLIT_FLAG_GATE = 1u << 1u;
constant uint RELPOS_SPLIT_FLAG_Q_CLIP = 1u << 2u;
constant uint RELPOS_SPLIT_FLAG_Q_SCALE = 1u << 3u;
constant uint RELPOS_SPLIT_FLAG_REL_POS = 1u << 4u;
constant uint RELPOS_SPLIT_FLAG_REL_CLIP = 1u << 5u;
constant uint RELPOS_SPLIT_FLAG_REL_SCALE = 1u << 6u;
constant uint RELPOS_SPLIT_FLAG_LOG_SCALE = 1u << 7u;
constant uint RELPOS_SPLIT_FLAG_OUT_F16 = 1u << 16u;
constant uint RELPOS_SPLIT_FLAG_TREE_META = 1u << 17u;

struct RelPosSplitAttnBaseParams {
    uint num_queries;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint window_size;
    uint d_rel;
    uint rel_extent;
    uint flags;
    uint log_n_floor;
    float log_alpha;
    float qk_clip_threshold;
    float rel_clip_threshold;
    float value_rms_eps;
    uint pad0; // total_splits (stride of partial_v / partial_ml)
    uint pad1; // pages_per_split for this dispatch
};

struct RelPosSplitPagedInt8Params {
    RelPosSplitAttnBaseParams base;
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint max_pages;
    uint q_blocks;
    uint pad_align;       // padded_rows when RELPOS_SPLIT_FLAG_OUT_F16 != 0
    uint split_range;     // low 16b = split_offset, high 16b = local_splits
    uint prefix_page_end; // exclusive page bound for prefix dispatch / start page for tail dispatch
};

struct RelPosSplitPagedInt8BatchedParams {
    RelPosSplitPagedInt8Params paged;
    uint num_lanes;
    uint max_q_blocks;
    uint has_tree;
    uint pad;
};

struct RelPosSplitReduceParams {
    RelPosSplitAttnBaseParams base;
    uint padded_rows;
    uint pad0;
    uint pad1;
    uint pad2;
};

static_assert(sizeof(RelPosSplitAttnBaseParams) == 64u, "base params must match 64B reduce layout");
static_assert(sizeof(RelPosSplitPagedInt8Params) == 112u, "paged params must be 112B");
static_assert(sizeof(RelPosSplitPagedInt8BatchedParams) == 128u, "batched params must be 128B");
static_assert(sizeof(RelPosSplitReduceParams) == 80u, "reduce params must be 80B");

inline float relpos_split_sigmoid(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x >= 0.0f) {
        const float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        const float e = precise::exp(x);
        return e / (1.0f + e);
    }
}

inline float relpos_split_tanh_clamped(float x) {
    if (isnan(x)) {
        return x;
    }
    const float ax = fabs(x);
    if (ax < 0.0625f) {
        const float x2 = x * x;
        return fma(x * x2, fma(x2, 2.0f / 15.0f, -1.0f / 3.0f), x);
    }
    if (ax >= 15.0f) {
        return copysign(1.0f, x);
    }
    return precise::tanh(x);
}

constant uint RELPOS_SH_MAX_D = 16u;
constant uint RELPOS_SH_SPAN = 48u;

inline float relpos_eval_single_bias(
    device const float* rrow,
    device const float* rsc,
    device const float* rel_proj,
    threadgroup const float* r_scaled_row,
    threadgroup const float* rel_proj_sh,
    bool use_r_sh,
    bool use_rp_sh,
    uint dist_min,
    ulong rel_stride,
    uint d_rel,
    uint rel_extent,
    bool has_r_scale,
    float r_fac,
    uint key,
    uint tg_k_end,
    uint start_pos,
    uint num_queries,
    uint my_k_start,
    uint pos,
    uint anc_mask,
    bool tree_mode,
    device const uint2* tree_meta
) {
    bool key_ok = false;
    uint dist = 0u;
    if (key < tg_k_end) {
        if (!tree_mode || key < start_pos) {
            if (key >= my_k_start && key <= pos) {
                key_ok = true;
                dist = pos - key;
            }
        } else {
            const uint tj = key - start_pos;
            if (tj < num_queries && ((anc_mask >> tj) & 1u) != 0u) {
                const uint k_log = start_pos + tree_meta[tj].x;
                if (k_log >= my_k_start && k_log <= pos) {
                    key_ok = true;
                    dist = pos - k_log;
                }
            }
        }
    }
    if (!key_ok || dist >= rel_extent) {
        return 0.0f;
    }
    const bool in_rp_sh = use_rp_sh && (dist >= dist_min) && ((dist - dist_min) < RELPOS_SH_SPAN);
    float acc_r = 0.0f;
    if (use_r_sh && in_rp_sh) {
        const uint off = dist - dist_min;
        for (uint rc = 0u; rc < d_rel; ++rc) {
            acc_r = fma(r_scaled_row[rc], rel_proj_sh[rc * RELPOS_SH_SPAN + off], acc_r);
        }
        return acc_r;
    }
    if (use_r_sh) {
        for (uint rc = 0u; rc < d_rel; ++rc) {
            acc_r = fma(r_scaled_row[rc], rel_proj[ulong(rc) * rel_stride + dist], acc_r);
        }
        return acc_r;
    }
    for (uint rc = 0u; rc < d_rel; ++rc) {
        float rv = rrow[rc];
        if (has_r_scale) {
            rv *= rsc[rc];
        }
        acc_r = fma(rv * r_fac, rel_proj[ulong(rc) * rel_stride + dist], acc_r);
    }
    return acc_r;
}

inline void relpos_eval_row_bias(
    device const float* r_queries,
    device const float* r_scale,
    device const float* rel_proj,
    threadgroup const float* r_scaled_row,
    threadgroup const float* rel_proj_sh,
    bool use_r_sh,
    bool use_rp_sh,
    uint dist_min,
    uint qi,
    uint h,
    uint num_q_heads,
    uint d_rel,
    uint rel_extent,
    bool has_r_scale,
    float r_fac,
    uint tile_k_base,
    uint k_lo0,
    uint k_hi0,
    uint tg_k_end,
    uint start_pos,
    uint num_queries,
    uint my_k_start,
    uint pos,
    uint anc_mask,
    bool tree_mode,
    bool all_in_window,
    device const uint2* tree_meta,
    thread float4& lv_lo,
    thread float4& lv_hi
) {
    const ulong rel_stride = ulong(rel_extent);
    const bool tile_all_rel =
        ((d_rel & 3u) == 0u) && all_in_window && ((pos - tile_k_base) < rel_extent);

    if (tile_all_rel && use_r_sh && use_rp_sh
        && (pos >= tile_k_base + k_hi0 + 3u + dist_min)
        && ((pos - (tile_k_base + k_lo0)) < dist_min + RELPOS_SH_SPAN)) {
        const uint off_lo = (pos - (tile_k_base + k_lo0 + 3u)) - dist_min;
        const uint off_hi = (pos - (tile_k_base + k_hi0 + 3u)) - dist_min;
        const uint u_end = d_rel >> 2u;
        float4 sum_lo = float4(0.0f);
        float4 sum_hi = float4(0.0f);
        for (uint u = 0u; u < u_end; ++u) {
            const uint rc0 = u * 4u;
            const float4 rq = *reinterpret_cast<threadgroup const float4*>(r_scaled_row + rc0);
            threadgroup const float* rp0 = rel_proj_sh + (rc0 + 0u) * RELPOS_SH_SPAN;
            threadgroup const float* rp1 = rel_proj_sh + (rc0 + 1u) * RELPOS_SH_SPAN;
            threadgroup const float* rp2 = rel_proj_sh + (rc0 + 2u) * RELPOS_SH_SPAN;
            threadgroup const float* rp3 = rel_proj_sh + (rc0 + 3u) * RELPOS_SH_SPAN;

            sum_lo = fma(rq.x, float4(rp0[off_lo + 3u], rp0[off_lo + 2u], rp0[off_lo + 1u], rp0[off_lo + 0u]), sum_lo);
            sum_lo = fma(rq.y, float4(rp1[off_lo + 3u], rp1[off_lo + 2u], rp1[off_lo + 1u], rp1[off_lo + 0u]), sum_lo);
            sum_lo = fma(rq.z, float4(rp2[off_lo + 3u], rp2[off_lo + 2u], rp2[off_lo + 1u], rp2[off_lo + 0u]), sum_lo);
            sum_lo = fma(rq.w, float4(rp3[off_lo + 3u], rp3[off_lo + 2u], rp3[off_lo + 1u], rp3[off_lo + 0u]), sum_lo);

            sum_hi = fma(rq.x, float4(rp0[off_hi + 3u], rp0[off_hi + 2u], rp0[off_hi + 1u], rp0[off_hi + 0u]), sum_hi);
            sum_hi = fma(rq.y, float4(rp1[off_hi + 3u], rp1[off_hi + 2u], rp1[off_hi + 1u], rp1[off_hi + 0u]), sum_hi);
            sum_hi = fma(rq.z, float4(rp2[off_hi + 3u], rp2[off_hi + 2u], rp2[off_hi + 1u], rp2[off_hi + 0u]), sum_hi);
            sum_hi = fma(rq.w, float4(rp3[off_hi + 3u], rp3[off_hi + 2u], rp3[off_hi + 1u], rp3[off_hi + 0u]), sum_hi);
        }
        lv_lo += sum_lo;
        lv_hi += sum_hi;
        return;
    }

    const ulong r_dim = ulong(num_q_heads) * ulong(d_rel);
    device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
    device const float* rsc = r_scale + ulong(h) * ulong(d_rel);

    if (tile_all_rel) {
        const ulong dlo_lo = ulong(pos - (tile_k_base + k_lo0 + 3u));
        const ulong dlo_hi = ulong(pos - (tile_k_base + k_hi0 + 3u));
        const uint u_end = d_rel >> 2u;
        for (uint u = 0u; u < u_end; ++u) {
            const uint rc0 = u * 4u;
            float4 rq;
            if (use_r_sh) {
                rq = *reinterpret_cast<threadgroup const float4*>(r_scaled_row + rc0);
            } else {
                rq = *reinterpret_cast<device const float4*>(rrow + rc0);
                if (has_r_scale) {
                    rq *= *reinterpret_cast<device const float4*>(rsc + rc0);
                }
                rq *= r_fac;
            }
            device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
            device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
            device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
            device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;

            float4 acc_lo = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo_lo));
            acc_lo = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo_lo)), acc_lo);
            acc_lo = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo_lo)), acc_lo);
            acc_lo = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo_lo)), acc_lo);
            lv_lo += float4(acc_lo.w, acc_lo.z, acc_lo.y, acc_lo.x);

            float4 acc_hi = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo_hi));
            acc_hi = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo_hi)), acc_hi);
            acc_hi = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo_hi)), acc_hi);
            acc_hi = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo_hi)), acc_hi);
            lv_hi += float4(acc_hi.w, acc_hi.z, acc_hi.y, acc_hi.x);
        }
        return;
    }

    float lo_arr[4];
    float hi_arr[4];
    for (uint j = 0u; j < 4u; ++j) {
        lo_arr[j] = relpos_eval_single_bias(
            rrow, rsc, rel_proj, r_scaled_row, rel_proj_sh, use_r_sh, use_rp_sh, dist_min,
            rel_stride, d_rel, rel_extent, has_r_scale, r_fac,
            tile_k_base + k_lo0 + j, tg_k_end, start_pos, num_queries, my_k_start, pos, anc_mask, tree_mode, tree_meta);
        hi_arr[j] = relpos_eval_single_bias(
            rrow, rsc, rel_proj, r_scaled_row, rel_proj_sh, use_r_sh, use_rp_sh, dist_min,
            rel_stride, d_rel, rel_extent, has_r_scale, r_fac,
            tile_k_base + k_hi0 + j, tg_k_end, start_pos, num_queries, my_k_start, pos, anc_mask, tree_mode, tree_meta);
    }
    lv_lo += float4(lo_arr[0], lo_arr[1], lo_arr[2], lo_arr[3]);
    lv_hi += float4(hi_arr[0], hi_arr[1], hi_arr[2], hi_arr[3]);
}

__attribute__((always_inline))
inline bool relpos_key_visible(
    bool q_val,
    uint key,
    uint tg_k_end,
    uint start_pos,
    uint num_queries,
    uint k_start,
    uint pos,
    uint anc,
    bool tree_mode,
    device const uint2* tree_meta
) {
    if (!q_val || key >= tg_k_end) {
        return false;
    }
    if (!tree_mode || key < start_pos) {
        return (key >= k_start) && (key <= pos);
    }
    const uint tj = key - start_pos;
    if (tj >= num_queries || (((anc) >> tj) & 1u) == 0u) {
        return false;
    }
    const uint k_log = start_pos + tree_meta[tj].x;
    return (k_log >= k_start) && (k_log <= pos);
}

template <ushort BQ, bool USE_SMEM_V, bool REL_T16 = false>
struct RelPosSplitInt8Shared {
    float row_meta[BQ];
    union {
        struct {
            union Stage {
                float  q_sc_init[BQ];
                bfloat smem_p[BQ * 32u];
            } stage;
            float  kv_scales_sh[64u];
            alignas(16) int8_t q_tile[BQ * 128u];
            alignas(16) float r_scaled[BQ * RELPOS_SH_MAX_D];
            alignas(16) float rel_proj_sh[RELPOS_SH_MAX_D * RELPOS_SH_SPAN];
        } work;
        alignas(16) float out_tile[16u * 128u];
    } u;
};

template <ushort BQ>
struct RelPosSplitInt8Shared<BQ, false, true> {
    float row_meta[BQ];
    union {
        struct {
            union Stage {
                float  q_sc_init[BQ];
                bfloat smem_p[BQ * 32u];
            } stage;
            // Per-warp scale staging (`64` floats/warp) eliminates all cross-warp TG barriers
            // inside the KV page loop when `REL_T16 == true`.
            float  kv_scales_sh[(BQ / 16u) * 64u];
            alignas(16) int8_t q_tile[BQ * 128u];
            alignas(16) float r_scaled[BQ * RELPOS_SH_MAX_D];
        } work;
        alignas(16) float out_tile[16u * 128u];
    } u;
};

template <ushort BQ, bool REL_T16>
struct RelPosSplitInt8Shared<BQ, true, REL_T16> {
    union Stage {
        float  q_sc_init[BQ];
        bfloat smem_p[BQ * 32u];
    } stage;
    float  kv_scales_sh[64u];
    float  row_meta[BQ];
    alignas(16) int8_t v_i8[32u * 128u];
};

inline uint relpos_safe_prefix_end_pages(uint start_pos, uint flags, uint d_rel, uint rel_extent, uint max_pages) {
    const bool has_rel = ((flags & RELPOS_SPLIT_FLAG_REL_POS) != 0u) && (d_rel > 0u);
    const uint rel_min = has_rel
        ? ((start_pos + 1u > rel_extent) ? (start_pos + 1u - rel_extent) : 0u)
        : start_pos;
    const uint safe_end = min(start_pos, rel_min);
    return min(safe_end >> 5u, max_pages);
}

#define NN_RELPOS_CT8(M, B) \
    M((B) + 0) M((B) + 1) M((B) + 2) M((B) + 3) \
    M((B) + 4) M((B) + 5) M((B) + 6) M((B) + 7)
#define NN_RELPOS_CT64(M) \
    NN_RELPOS_CT8(M, 0)  NN_RELPOS_CT8(M, 8)  NN_RELPOS_CT8(M, 16) NN_RELPOS_CT8(M, 24) \
    NN_RELPOS_CT8(M, 32) NN_RELPOS_CT8(M, 40) NN_RELPOS_CT8(M, 48) NN_RELPOS_CT8(M, 56)

template <bool TREE_MODE, ushort NUM_BANDS, bool REL_T16 = false>
inline void attn_relpos_paged_int8_tensor_gqa_split_hd128_impl(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    device const float* r_queries,
    device const float* rel_proj,
    device const float* q_scale,
    device const float* r_scale,
    device const float* sinks,
    device const float* attn_gate,
    device float* partial_v,
    device float* partial_ml,
    device float* out,
    device const uint2* tree_meta,
    const RelPosSplitPagedInt8Params pp,
    uint kvh,
    uint local_split,
    uint q_block,
    threadgroup RelPosSplitInt8Shared<NUM_BANDS * 16u, false, REL_T16>& sh,
    uint tid
) {
    constexpr ushort M_SG = 16u;
    constexpr ushort BQ = NUM_BANDS * 16u;
    constexpr ushort THREADS = NUM_BANDS * 32u;
    constexpr ushort N = 32u;
    constexpr ushort D = 128u;

    const RelPosSplitAttnBaseParams p = pp.base;
    const uint splits = max(p.pad0, 1u);
    const uint pages_per_split = max(p.pad1, 1u);
    const uint split_offset = pp.split_range & 0xFFFFu;
    const uint slot_split = split_offset + local_split;
    if (p.num_queries == 0u || p.num_kv_heads == 0u || p.head_dim != uint(D) || p.d_rel > 32u || pp.page_size != 32u) {
        return;
    }
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 0u || n_rep > 4u || p.num_q_heads != n_rep * p.num_kv_heads) {
        return;
    }

    const uint total_q_rows = p.num_queries * n_rep;
    const uint q_start = q_block * uint(BQ);
    if (kvh >= p.num_kv_heads || q_start >= total_q_rows || slot_split >= splits) {
        return;
    }

    const bool out_f16 = (p.flags & RELPOS_SPLIT_FLAG_OUT_F16) != 0u;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    // Zero-pad `[num_queries .. pad_align)` once per `kvh` when `splits == 1 && out_f16`.
    if (splits == 1u && out_f16 && q_block == 0u && pp.pad_align > p.num_queries) {
        device half* out_h = reinterpret_cast<device half*>(out);
        const uint head_cols4 = (n_rep * uint(D)) >> 2u;
        const ulong base_h_col = ulong(kvh * n_rep) * ulong(D);
        for (uint pr = p.num_queries; pr < pp.pad_align; ++pr) {
            device half* dst_row = out_h + ulong(pr) * q_dim + base_h_col;
            for (uint c4 = tid; c4 < head_cols4; c4 += uint(THREADS)) {
                reinterpret_cast<device half4*>(dst_row)[c4] = half4(0.0h);
            }
        }
    }

    const uint query_lo = q_start / n_rep;
    const uint q_flat_last = min(q_start + uint(BQ), total_q_rows) - 1u;
    const uint query_hi = (q_flat_last / n_rep) + 1u;

    const uint tg_k_start_raw = TREE_MODE
        ? ((p.window_size > 0u && p.start_pos + 1u > p.window_size)
               ? (p.start_pos + 1u - p.window_size)
               : 0u)
        : ((p.window_size > 0u && p.start_pos + query_lo + 1u > p.window_size)
               ? (p.start_pos + query_lo + 1u - p.window_size)
               : 0u);
    const uint tg_page_start = tg_k_start_raw >> 5u;
    const uint tg_k_end = TREE_MODE ? (p.start_pos + p.num_queries) : (p.start_pos + query_hi);
    const uint tg_page_end = min((tg_k_end + 31u) >> 5u, pp.max_pages);

    const uint range_page_start = (split_offset > 0u) ? max(tg_page_start, pp.prefix_page_end) : tg_page_start;
    const uint page_lo = range_page_start + local_split * pages_per_split;
    const uint page_hi = min(tg_page_end, page_lo + pages_per_split);
    if (page_lo >= page_hi) {
        if (splits > 1u) {
            if (tid < uint(BQ)) {
                const uint qf = q_start + tid;
                if (qf < total_q_rows) {
                    const uint qi = qf / n_rep;
                    const uint h = kvh * n_rep + (qf % n_rep);
                    const ulong slot =
                        (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * ulong(splits) + ulong(slot_split);
                    partial_ml[slot * 2ul + 0ul] = -INFINITY;
                    partial_ml[slot * 2ul + 1ul] = 0.0f;
                }
            }
        } else {
            for (uint idx = tid; idx < uint(BQ) * uint(D); idx += uint(THREADS)) {
                const uint qr = idx >> 7u;
                const uint d_i = idx & 127u;
                const uint qf = q_start + qr;
                if (qf < total_q_rows) {
                    const uint qi = qf / n_rep;
                    const uint h = kvh * n_rep + (qf % n_rep);
                    const ulong out_idx = ulong(qi) * q_dim + ulong(h) * ulong(D) + ulong(d_i);
                    if (out_f16) {
                        reinterpret_cast<device half*>(out)[out_idx] = half(0.0h);
                    } else {
                        out[out_idx] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const uint sg = tid >> 5u;   // 0 .. NUM_BANDS-1
    const uint lane = tid & 31u; // 0 .. 31
    const uint row_base = sg * uint(M_SG);
    const uint qid = lane >> 2u;
    const uint cx = (qid & 2u) | (lane & 1u);          // 0..3
    const uint cy = (qid & 4u) | ((lane >> 1u) & 3u);  // 0..7

    const bool has_q_scale = (p.flags & RELPOS_SPLIT_FLAG_Q_SCALE) != 0u;
    const bool has_q_clip = (p.flags & RELPOS_SPLIT_FLAG_Q_CLIP) != 0u;
    const bool has_rel = ((p.flags & RELPOS_SPLIT_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const bool has_r_scale = (p.flags & RELPOS_SPLIT_FLAG_REL_SCALE) != 0u;
    const bool has_r_clip = (p.flags & RELPOS_SPLIT_FLAG_REL_CLIP) != 0u;
    const bool has_sinks = (p.flags & RELPOS_SPLIT_FLAG_SINKS) != 0u;
    const bool has_gate = (p.flags & RELPOS_SPLIT_FLAG_GATE) != 0u;
    const bool has_log_scale = (p.flags & RELPOS_SPLIT_FLAG_LOG_SCALE) != 0u;

    // Prologue: `2` threads per row across `BQ` rows compute per-row `int8` query quantizer
    // (`q_sc_init` + `q_inv`) and `r_fac` in a single pass over `q`.
    {
        const uint p_row = tid >> 1u;  // 0 .. BQ-1
        const uint p_part = tid & 1u;  // 0 .. 1
        const uint p_qf = q_start + p_row;
        const bool p_valid = (p_qf < total_q_rows);
        const uint p_qi = p_valid ? (p_qf / n_rep) : 0u;
        const uint p_h = kvh * n_rep + (p_valid ? (p_qf % n_rep) : 0u);
        const uint p_dq = (TREE_MODE && p_valid) ? tree_meta[p_qi].x : p_qi;
        const uint p_pos = p.start_pos + p_dq;

        float p_tau = 1.0f;
        if (p_valid && has_log_scale) {
            const float ratio = float(p_pos + 1u) / float(p.log_n_floor);
            p_tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
        }

        float q_sq = 0.0f;
        float q_amax = 0.0f;
        if (p_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(p_qi) * q_dim + ulong(p_h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(p_h) * ulong(D));
            #pragma unroll
            for (uint u = 0u; u < 16u; ++u) {
                const uint v_i = u * 2u + p_part;
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                const float4 av = fabs(val);
                q_amax = max(q_amax, max(max(av.x, av.y), max(av.z, av.w)));
                if (has_q_clip) {
                    q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
                }
            }
        }
        q_amax = max(q_amax, simd_shuffle_xor(q_amax, 1u));
        if (has_q_clip) {
            q_sq += simd_shuffle_xor(q_sq, 1u);
        }
        float q_fac = p_tau * RELPOS_SPLIT_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        const bool q_nz = p_valid && (q_amax > 0x1p-100f) && (q_fac > 0.0f);
        const float q_inv = q_nz ? (127.0f / q_amax) : 0.0f;
        if (p_part == 0u) {
            sh.u.work.stage.q_sc_init[p_row] = q_nz ? ((q_amax * (1.0f / 127.0f)) * q_fac) : 0.0f;
        }
        // Quantize `q` directly into coalesced threadgroup `q_tile[BQ, 128]` (L1 hit from pass 1),
        // freeing all `64` cooperative `q_ct_i8` registers and eliminating `64`-way scalar loads.
        threadgroup char4* q_dst4 = reinterpret_cast<threadgroup char4*>(&sh.u.work.q_tile[p_row * uint(D)]);
        if (q_nz) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(p_qi) * q_dim + ulong(p_h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(p_h) * ulong(D));
            #pragma unroll
            for (uint u = 0u; u < 16u; ++u) {
                const uint v_i = u * 2u + p_part;
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                q_dst4[v_i] = char4(int4(clamp(rint(val * q_inv), float4(-127.0f), float4(127.0f))));
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 16u; ++u) {
                q_dst4[u * 2u + p_part] = char4(0);
            }
        }

        if (has_rel) {
            float r_sq = 0.0f;
            if (p_valid && has_r_clip) {
                const ulong r_dim = ulong(p.num_q_heads) * ulong(p.d_rel);
                device const float* rrow = r_queries + ulong(p_qi) * r_dim + ulong(p_h) * ulong(p.d_rel);
                device const float* rsc_row = r_scale + ulong(p_h) * ulong(p.d_rel);
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    const uint rc0 = u * 4u + p_part * 2u;
                    if (rc0 < p.d_rel) {
                        float v0 = rrow[rc0];
                        if (has_r_scale) {
                            v0 *= rsc_row[rc0];
                        }
                        r_sq = fma(v0, v0, r_sq);
                    }
                    if (rc0 + 1u < p.d_rel) {
                        float v1 = rrow[rc0 + 1u];
                        if (has_r_scale) {
                            v1 *= rsc_row[rc0 + 1u];
                        }
                        r_sq = fma(v1, v1, r_sq);
                    }
                }
            }
            r_sq += simd_shuffle_xor(r_sq, 1u);
            float r_fac = p_tau;
            if (has_r_clip) {
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
            }
            if (p_part == 0u) {
                sh.u.work.kv_scales_sh[p_row] = p_valid ? r_fac : 0.0f;
            }
            if (p.d_rel <= RELPOS_SH_MAX_D) {
                const ulong r_dim = ulong(p.num_q_heads) * ulong(p.d_rel);
                device const float* rrow = r_queries + ulong(p_qi) * r_dim + ulong(p_h) * ulong(p.d_rel);
                device const float* rsc_row = r_scale + ulong(p_h) * ulong(p.d_rel);
                for (uint rc = p_part; rc < RELPOS_SH_MAX_D; rc += 2u) {
                    float val = 0.0f;
                    if (p_valid && rc < p.d_rel) {
                        val = rrow[rc];
                        if (has_r_scale) {
                            val *= rsc_row[rc];
                        }
                        val *= r_fac;
                    }
                    sh.u.work.r_scaled[p_row * RELPOS_SH_MAX_D + rc] = val;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool band_active = (q_start + row_base < total_q_rows);

    auto qt_band = tensor(
        &sh.u.work.q_tile[row_base * uint(D)],
        extents<int, int(D), int(M_SG)>{},
        array<int, 2>{1, int(D)});
    auto pt_band = tensor(
        &sh.u.work.stage.smem_p[row_base * uint(N)],
        extents<int, int(N), int(M_SG)>{},
        array<int, 2>{1, int(N)});
    auto dev_v_type = tensor(
        static_cast<device int8_t*>(nullptr),
        extents<int, int(D), int(N)>{},
        array<int, 2>{1, int(kv_dim)});

    constexpr auto qk_desc = matmul2d_descriptor(
        int(M_SG), int(N), int(D), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv32_desc = matmul2d_descriptor(
        int(M_SG), int(D), int(N), false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_i8;
    matmul2d<pv32_desc, execution_simdgroup> pv32;

    auto out_acc = pv32.template get_destination_cooperative_tensor<decltype(pt_band), decltype(dev_v_type), float>();
    #define NN_RP_ZERO_ACC(I) \
        if (out_acc.is_valid_element(ushort(I))) { \
            out_acc[ushort(I)] = 0.0f; \
        }
    NN_RELPOS_CT64(NN_RP_ZERO_ACC)
    #undef NN_RP_ZERO_ACC

    const uint qr0 = row_base + cy;
    const uint qr1 = qr0 + 8u;
    const float q_sc0 = sh.u.work.stage.q_sc_init[qr0];
    const float q_sc1 = sh.u.work.stage.q_sc_init[qr1];
    const float r_fac0 = has_rel ? sh.u.work.kv_scales_sh[qr0] : 0.0f;
    const float r_fac1 = has_rel ? sh.u.work.kv_scales_sh[qr1] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qf0 = q_start + qr0;
    const uint qf1 = q_start + qr1;
    const bool q_val0 = (qf0 < total_q_rows);
    const bool q_val1 = (qf1 < total_q_rows);
    const uint qi0 = q_val0 ? (qf0 / n_rep) : 0u;
    const uint qi1 = q_val1 ? (qf1 / n_rep) : 0u;
    const uint h0 = kvh * n_rep + (q_val0 ? (qf0 % n_rep) : 0u);
    const uint h1 = kvh * n_rep + (q_val1 ? (qf1 % n_rep) : 0u);

    const uint dq0 = (TREE_MODE && q_val0) ? tree_meta[qi0].x : qi0;
    const uint dq1 = (TREE_MODE && q_val1) ? tree_meta[qi1].x : qi1;
    const uint anc0 = (TREE_MODE && q_val0) ? tree_meta[qi0].y : 0xFFFFFFFFu;
    const uint anc1 = (TREE_MODE && q_val1) ? tree_meta[qi1].y : 0xFFFFFFFFu;
    const uint pos0 = p.start_pos + dq0;
    const uint pos1 = p.start_pos + dq1;
    const uint k_end0 = pos0 + 1u;
    const uint k_end1 = pos1 + 1u;
    const uint k_start0 = (p.window_size > 0u && k_end0 > p.window_size) ? (k_end0 - p.window_size) : 0u;
    const uint k_start1 = (p.window_size > 0u && k_end1 > p.window_size) ? (k_end1 - p.window_size) : 0u;

    const uint pos_min_tg = TREE_MODE ? p.start_pos : (p.start_pos + query_lo);
    const uint pos_max_tg = TREE_MODE ? (p.start_pos + p.num_queries - 1u) : (p.start_pos + query_hi - 1u);
    const uint rel_k_min = (pos_min_tg >= p.rel_extent) ? (pos_min_tg + 1u - p.rel_extent) : 0u;
    const bool use_r_sh = has_rel && (p.d_rel <= RELPOS_SH_MAX_D);
    const bool can_stage_rp = use_r_sh && ((pos_max_tg - pos_min_tg) <= 16u);

    float running_max0 = (splits == 1u && q_val0 && has_sinks)
        ? (sinks[ulong(qi0) * ulong(p.num_q_heads) + ulong(h0)] * RELPOS_SPLIT_LOG2E)
        : -INFINITY;
    float running_sum0 = (splits == 1u && q_val0 && has_sinks) ? 1.0f : 0.0f;

    float running_max1 = (splits == 1u && q_val1 && has_sinks)
        ? (sinks[ulong(qi1) * ulong(p.num_q_heads) + ulong(h1)] * RELPOS_SPLIT_LOG2E)
        : -INFINITY;
    float running_sum1 = (splits == 1u && q_val1 && has_sinks) ? 1.0f : 0.0f;

    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(sh.u.work.stage.smem_p);
    const uint k_lo0 = cx * 4u;
    const uint k_hi0 = 16u + cx * 4u;

    for (uint pg = page_lo; pg < page_hi; ++pg) {
        const uint tile_k_base = pg << 5u;
        const uint tile_len = min(uint(N), tg_k_end - tile_k_base);
        const uint phys = page_table[pg];
        const ulong page_slot = ulong(phys) * pp.slot_bytes;
        const ulong head_slot = page_slot + kvh_off;

        const uint sc_base = REL_T16 ? (sg * 64u) : 0u;
        if constexpr (REL_T16) {
            if (band_active) {
                if (lane < tile_len) {
                    const ulong sc_idx = ulong(lane * p.num_kv_heads + kvh) * 4ul;
                    sh.u.work.kv_scales_sh[sc_base + lane] = *reinterpret_cast<device const float*>(
                        pool + page_slot + ulong(pp.k_scale_offset) + sc_idx);
                    sh.u.work.kv_scales_sh[sc_base + uint(N) + lane] = *reinterpret_cast<device const float*>(
                        pool + page_slot + ulong(pp.v_scale_offset) + sc_idx);
                } else {
                    sh.u.work.kv_scales_sh[sc_base + lane] = 0.0f;
                    sh.u.work.kv_scales_sh[sc_base + uint(N) + lane] = 0.0f;
                }
            }
        } else {
            if (tid < uint(N)) {
                if (tid < tile_len) {
                    const ulong sc_idx = ulong(tid * p.num_kv_heads + kvh) * 4ul;
                    sh.u.work.kv_scales_sh[tid] = *reinterpret_cast<device const float*>(
                        pool + page_slot + ulong(pp.k_scale_offset) + sc_idx);
                    sh.u.work.kv_scales_sh[uint(N) + tid] = *reinterpret_cast<device const float*>(
                        pool + page_slot + ulong(pp.v_scale_offset) + sc_idx);
                } else {
                    sh.u.work.kv_scales_sh[tid] = 0.0f;
                    sh.u.work.kv_scales_sh[uint(N) + tid] = 0.0f;
                }
            }
        }

        const bool near_rb_tg = has_rel && (tile_k_base + tile_len > rel_k_min);
        const uint dist_min_tg = (TREE_MODE && (tile_k_base + uint(N) > p.start_pos))
            ? 0u
            : ((pos_min_tg >= tile_k_base + uint(N) - 1u) ? (pos_min_tg - (tile_k_base + uint(N) - 1u)) : 0u);
        const bool use_rp_sh = !REL_T16 && can_stage_rp && near_rb_tg && (dist_min_tg < p.rel_extent);
        if constexpr (!REL_T16) {
            if (use_rp_sh) {
                const ulong rel_stride = ulong(p.rel_extent);
                const uint avail_span = min(RELPOS_SH_SPAN, p.rel_extent - dist_min_tg);
                if (avail_span == RELPOS_SH_SPAN && ((dist_min_tg & 3u) == 0u) && ((p.rel_extent & 3u) == 0u)) {
                    constexpr uint VEC4_PER_ROW = RELPOS_SH_SPAN >> 2u; // 12
                    const uint total_v4 = p.d_rel * VEC4_PER_ROW;
                    threadgroup float4* rp_sh4 = reinterpret_cast<threadgroup float4*>(sh.u.work.rel_proj_sh);
                    for (uint v = tid; v < total_v4; v += uint(THREADS)) {
                        const uint rc = v / VEC4_PER_ROW;
                        const uint c4 = v - rc * VEC4_PER_ROW;
                        rp_sh4[v] = *reinterpret_cast<device const float4*>(
                            rel_proj + ulong(rc) * rel_stride + ulong(dist_min_tg) + ulong(c4 * 4u));
                    }
                } else {
                    const uint total_elts = p.d_rel * RELPOS_SH_SPAN;
                    for (uint idx = tid; idx < total_elts; idx += uint(THREADS)) {
                        const uint rc = idx / RELPOS_SH_SPAN;
                        const uint off = idx - rc * RELPOS_SH_SPAN;
                        sh.u.work.rel_proj_sh[idx] = (off < avail_span)
                            ? rel_proj[ulong(rc) * rel_stride + ulong(dist_min_tg + off)]
                            : 0.0f;
                    }
                }
            }
        }

        // Step A: direct hardware `tensor` DMA `qk_i8` (`int8 x int8 -> int32`) streaming `K[0..31]` straight from `pool`.
        device int8_t* k_dev = reinterpret_cast<device int8_t*>(
            const_cast<device uchar*>(pool + head_slot + ulong(pp.k_offset)));
        auto dev_k = tensor(k_dev, extents<int, int(D), int(N)>{}, array<int, 2>{1, int(kv_dim)});
        auto scores_i32 = qk_i8.template get_destination_cooperative_tensor<decltype(qt_band), decltype(dev_k), int32_t>();
        if (band_active) {
            qk_i8.run(qt_band, dev_k, scores_i32);
        }
        // Barrier #1: publishes `kv_scales_sh` and guarantees prior page's `pv32` completed reading `smem_p`.
        if constexpr (REL_T16) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step B: register RelPos + causal/tree mask + `LAZY_MAX_STEP = 4.0f` online softmax + folded `v_scale` into `smem_p[BQ, 32]`.
        bool sg_any_rescale = false;
        if (band_active) {
            const float4 ks_lo = *reinterpret_cast<threadgroup const float4*>(&sh.u.work.kv_scales_sh[sc_base + k_lo0]);
            const float4 ks_hi = *reinterpret_cast<threadgroup const float4*>(&sh.u.work.kv_scales_sh[sc_base + k_hi0]);
            const float4 vs_lo = *reinterpret_cast<threadgroup const float4*>(&sh.u.work.kv_scales_sh[sc_base + uint(N) + k_lo0]);
            const float4 vs_hi = *reinterpret_cast<threadgroup const float4*>(&sh.u.work.kv_scales_sh[sc_base + uint(N) + k_hi0]);
            const bool near_rb = has_rel && (tile_k_base + tile_len > rel_k_min);
            bool any_rsc = false;

            #define RELPOS_PROCESS_ROW(QR, Q_VAL, QI, H_IDX, K_START, K_END, POS, ANC, Q_SC, R_FAC, S_LO0, S_HI0, RUN_MAX, RUN_SUM) \
                do {                                                                                                              \
                    float4 lv_lo = float4(int4(scores_i32[S_LO0 + 0], scores_i32[S_LO0 + 1], scores_i32[S_LO0 + 2], scores_i32[S_LO0 + 3])) \
                        * ((Q_SC) * ks_lo);                                                                                       \
                    float4 lv_hi = float4(int4(scores_i32[S_HI0 + 0], scores_i32[S_HI0 + 1], scores_i32[S_HI0 + 2], scores_i32[S_HI0 + 3])) \
                        * ((Q_SC) * ks_hi);                                                                                       \
                    const uint safe_end = TREE_MODE ? min(p.start_pos, tg_k_end) : min((K_END), tg_k_end);                        \
                    const bool all_in_win = (Q_VAL) && (tile_k_base >= (K_START)) && (tile_k_base + uint(N) <= safe_end);         \
                    if (near_rb && (Q_VAL)) {                                                                                     \
                        if constexpr (REL_T16) {                                                                                  \
                            threadgroup const float4* r4 =                                                                        \
                                reinterpret_cast<threadgroup const float4*>(&sh.u.work.r_scaled[(QR) * RELPOS_SH_MAX_D]);         \
                            const float4 rq0 = r4[0];                                                                             \
                            const float4 rq1 = r4[1];                                                                             \
                            const float4 rq2 = r4[2];                                                                             \
                            const float4 rq3 = r4[3];                                                                             \
                            device const bfloat4* rp4 = reinterpret_cast<device const bfloat4*>(rel_proj);                        \
                            if (all_in_win && ((POS) - tile_k_base) < p.rel_extent) {                                             \
                                _Pragma("unroll")                                                                                 \
                                for (uint j = 0u; j < 4u; ++j) {                                                                  \
                                    device const bfloat4* b_lo = rp4 + ulong((POS) - (tile_k_base + k_lo0 + j)) * 4ul;            \
                                    device const bfloat4* b_hi = rp4 + ulong((POS) - (tile_k_base + k_hi0 + j)) * 4ul;            \
                                    lv_lo[j] += dot(rq0, float4(b_lo[0])) + dot(rq1, float4(b_lo[1]))                             \
                                              + dot(rq2, float4(b_lo[2])) + dot(rq3, float4(b_lo[3]));                            \
                                    lv_hi[j] += dot(rq0, float4(b_hi[0])) + dot(rq1, float4(b_hi[1]))                             \
                                              + dot(rq2, float4(b_hi[2])) + dot(rq3, float4(b_hi[3]));                            \
                                }                                                                                                 \
                            } else {                                                                                              \
                                _Pragma("unroll")                                                                                 \
                                for (uint j = 0u; j < 4u; ++j) {                                                                  \
                                    const uint kl = tile_k_base + k_lo0 + j;                                                      \
                                    if (kl < tg_k_end) {                                                                          \
                                        uint dl = p.rel_extent;                                                                   \
                                        if (!TREE_MODE || kl < p.start_pos) {                                                     \
                                            if (kl >= (K_START) && kl <= (POS)) { dl = (POS) - kl; }                              \
                                        } else {                                                                                  \
                                            const uint tj = kl - p.start_pos;                                                     \
                                            if (tj < p.num_queries && (((ANC) >> tj) & 1u) != 0u) {                               \
                                                const uint klog = p.start_pos + tree_meta[tj].x;                                  \
                                                if (klog >= (K_START) && klog <= (POS)) { dl = (POS) - klog; }                    \
                                            }                                                                                     \
                                        }                                                                                         \
                                        if (dl < p.rel_extent) {                                                                  \
                                            device const bfloat4* b_lo = rp4 + ulong(dl) * 4ul;                                   \
                                            lv_lo[j] += dot(rq0, float4(b_lo[0])) + dot(rq1, float4(b_lo[1]))                     \
                                                      + dot(rq2, float4(b_lo[2])) + dot(rq3, float4(b_lo[3]));                    \
                                        }                                                                                         \
                                    }                                                                                             \
                                    const uint kh = tile_k_base + k_hi0 + j;                                                      \
                                    if (kh < tg_k_end) {                                                                          \
                                        uint dh = p.rel_extent;                                                                   \
                                        if (!TREE_MODE || kh < p.start_pos) {                                                     \
                                            if (kh >= (K_START) && kh <= (POS)) { dh = (POS) - kh; }                              \
                                        } else {                                                                                  \
                                            const uint tj = kh - p.start_pos;                                                     \
                                            if (tj < p.num_queries && (((ANC) >> tj) & 1u) != 0u) {                               \
                                                const uint klog = p.start_pos + tree_meta[tj].x;                                  \
                                                if (klog >= (K_START) && klog <= (POS)) { dh = (POS) - klog; }                    \
                                            }                                                                                     \
                                        }                                                                                         \
                                        if (dh < p.rel_extent) {                                                                  \
                                            device const bfloat4* b_hi = rp4 + ulong(dh) * 4ul;                                   \
                                            lv_hi[j] += dot(rq0, float4(b_hi[0])) + dot(rq1, float4(b_hi[1]))                     \
                                                      + dot(rq2, float4(b_hi[2])) + dot(rq3, float4(b_hi[3]));                    \
                                        }                                                                                         \
                                    }                                                                                             \
                                }                                                                                                 \
                            }                                                                                                     \
                        } else {                                                                                                  \
                            relpos_eval_row_bias(                                                                                 \
                                r_queries, r_scale, rel_proj, &sh.u.work.r_scaled[(QR) * RELPOS_SH_MAX_D], sh.u.work.rel_proj_sh, \
                                use_r_sh, use_rp_sh, dist_min_tg, (QI), (H_IDX), p.num_q_heads, p.d_rel, p.rel_extent,            \
                                has_r_scale, (R_FAC), tile_k_base, k_lo0, k_hi0, tg_k_end, p.start_pos, p.num_queries,            \
                                (K_START), (POS), (ANC), TREE_MODE, all_in_win, tree_meta, lv_lo, lv_hi);                         \
                        }                                                                                                         \
                    }                                                                                                             \
                    if (all_in_win) {                                                                                             \
                        lv_lo *= RELPOS_SPLIT_LOG2E;                                                                              \
                        lv_hi *= RELPOS_SPLIT_LOG2E;                                                                              \
                    } else {                                                                                                      \
                        const bool ok_a0 = relpos_key_visible((Q_VAL), tile_k_base + k_lo0 + 0u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_a1 = relpos_key_visible((Q_VAL), tile_k_base + k_lo0 + 1u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_a2 = relpos_key_visible((Q_VAL), tile_k_base + k_lo0 + 2u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_a3 = relpos_key_visible((Q_VAL), tile_k_base + k_lo0 + 3u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_b0 = relpos_key_visible((Q_VAL), tile_k_base + k_hi0 + 0u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_b1 = relpos_key_visible((Q_VAL), tile_k_base + k_hi0 + 1u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_b2 = relpos_key_visible((Q_VAL), tile_k_base + k_hi0 + 2u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        const bool ok_b3 = relpos_key_visible((Q_VAL), tile_k_base + k_hi0 + 3u, tg_k_end, p.start_pos, p.num_queries, (K_START), (POS), (ANC), TREE_MODE, tree_meta); \
                        lv_lo = float4(                                                                                           \
                            ok_a0 ? (lv_lo.x * RELPOS_SPLIT_LOG2E) : -INFINITY,                                                   \
                            ok_a1 ? (lv_lo.y * RELPOS_SPLIT_LOG2E) : -INFINITY,                                                   \
                            ok_a2 ? (lv_lo.z * RELPOS_SPLIT_LOG2E) : -INFINITY,                                                   \
                            ok_a3 ? (lv_lo.w * RELPOS_SPLIT_LOG2E) : -INFINITY);                                                  \
                        lv_hi = float4(                                                                                           \
                            ok_b0 ? (lv_hi.x * RELPOS_SPLIT_LOG2E) : -INFINITY,                                                   \
                            ok_b1 ? (lv_hi.y * RELPOS_SPLIT_LOG2E) : -INFINITY,                                                   \
                            ok_b2 ? (lv_hi.z * RELPOS_SPLIT_LOG2E) : -INFINITY,                                                   \
                            ok_b3 ? (lv_hi.w * RELPOS_SPLIT_LOG2E) : -INFINITY);                                                  \
                    }                                                                                                             \
                    float tmax = max(                                                                                             \
                        max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),                                                        \
                        max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));                                                       \
                    tmax = max(tmax, simd_shuffle_xor(tmax, 1u));                                                                 \
                    tmax = max(tmax, simd_shuffle_xor(tmax, 8u));                                                                 \
                    bool do_rescale = false;                                                                                      \
                    float rescale = 1.0f;                                                                                         \
                    float next_max = (RUN_MAX);                                                                                   \
                    if (tmax > -INFINITY) {                                                                                       \
                        if (next_max == -INFINITY) {                                                                              \
                            next_max = tmax;                                                                                      \
                        } else if (tmax > next_max + RELPOS_SPLIT_LAZY_MAX_STEP) {                                                \
                            next_max = tmax;                                                                                      \
                            rescale = exp2((RUN_MAX) - next_max);                                                                 \
                            do_rescale = true;                                                                                    \
                        }                                                                                                         \
                    }                                                                                                             \
                    const float el0 = (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_lo.x - next_max);          \
                    const float el1 = (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_lo.y - next_max);          \
                    const float el2 = (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_lo.z - next_max);          \
                    const float el3 = (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_lo.w - next_max);          \
                    const float eh0 = (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_hi.x - next_max);          \
                    const float eh1 = (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_hi.y - next_max);          \
                    const float eh2 = (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_hi.z - next_max);          \
                    const float eh3 = (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv_hi.w - next_max);          \
                    const float4 ex_lo = float4(el0, el1, el2, el3);                                                              \
                    const float4 ex_hi = float4(eh0, eh1, eh2, eh3);                                                              \
                    float tsum = (el0 + eh0) + (el1 + eh1) + (el2 + eh2) + (el3 + eh3);                                           \
                    tsum += simd_shuffle_xor(tsum, 1u);                                                                           \
                    tsum += simd_shuffle_xor(tsum, 8u);                                                                           \
                    (RUN_SUM) = (do_rescale ? ((RUN_SUM) * rescale) : (RUN_SUM)) + tsum;                                          \
                    (RUN_MAX) = next_max;                                                                                         \
                    smem_p4[(QR) * 8u + cx] = bfloat4(ex_lo * vs_lo);                                                             \
                    smem_p4[(QR) * 8u + 4u + cx] = bfloat4(ex_hi * vs_hi);                                                        \
                    if ((lane & 9u) == 0u) {                                                                                      \
                        sh.row_meta[(QR)] = do_rescale ? rescale : 1.0f;                                                          \
                    }                                                                                                             \
                    any_rsc = any_rsc || do_rescale;                                                                              \
                } while (false)

            RELPOS_PROCESS_ROW(qr0, q_val0, qi0, h0, k_start0, k_end0, pos0, anc0, q_sc0, r_fac0, 0, 8, running_max0, running_sum0);
            RELPOS_PROCESS_ROW(qr1, q_val1, qi1, h1, k_start1, k_end1, pos1, anc1, q_sc1, r_fac1, 4, 12, running_max1, running_sum1);
            #undef RELPOS_PROCESS_ROW

            sg_any_rescale = simd_any(any_rsc);
        }
        // Barrier #2: publishes `smem_p`/`row_meta` for `pv32` AND completes all reads of `kv_scales_sh`
        // before the next page's Step A overwrites `kv_scales_sh`.
        if constexpr (REL_T16) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step C: lazy rescale + single `pv32` (`[16, 32] bfloat x [32, 128] int8_t -> [16, 128] float`).
        if (band_active) {
            if (sg_any_rescale) {
                #define NN_RP_RESCALE_ACC(I) \
                    if (out_acc.is_valid_element(ushort(I))) { \
                        auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                        const float rsc = sh.row_meta[row_base + uint(idx[1])]; \
                        if (rsc != 1.0f) { \
                            out_acc[ushort(I)] *= rsc; \
                        } \
                    }
                NN_RELPOS_CT64(NN_RP_RESCALE_ACC)
                #undef NN_RP_RESCALE_ACC
            }
            device int8_t* v_dev = reinterpret_cast<device int8_t*>(
                const_cast<device uchar*>(pool + head_slot + ulong(pp.v_offset)));
            auto dev_v = tensor(v_dev, extents<int, int(D), int(N)>{}, array<int, 2>{1, int(kv_dim)});
            pv32.run(pt_band, dev_v, out_acc);
        }
        // Barrier #3 (!REL_T16): drain `pv32` across warps before the next page's
        // cross-warp `kv_scales_sh` / `rel_proj_sh` stores (`REL_T16` uses per-warp staging).
        if constexpr (!REL_T16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Coalesced hardware cooperative epilogue via `sh.u.out_tile[16, 128]` (unioned with `sh.u.work`).
    if (splits > 1u) {
        if ((lane & 9u) == 0u) {
            if (q_val0) {
                const ulong slot0 =
                    (ulong(qi0) * ulong(p.num_q_heads) + ulong(h0)) * ulong(splits) + ulong(slot_split);
                partial_ml[slot0 * 2ul + 0ul] = running_max0;
                partial_ml[slot0 * 2ul + 1ul] = running_sum0;
            }
            if (q_val1) {
                const ulong slot1 =
                    (ulong(qi1) * ulong(p.num_q_heads) + ulong(h1)) * ulong(splits) + ulong(slot_split);
                partial_ml[slot1 * 2ul + 0ul] = running_max1;
                partial_ml[slot1 * 2ul + 1ul] = running_sum1;
            }
        }
    } else {
        if ((lane & 9u) == 0u) {
            sh.row_meta[qr0] = running_sum0;
            sh.row_meta[qr1] = running_sum1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TPR = uint(THREADS) / uint(M_SG); // 4 (`BQ=32`) or 8 (`BQ=64`)
    constexpr uint V4_PER_THREAD = 32u / TPR;        // 8 (`BQ=32`) or 4 (`BQ=64`)
    const uint ep_r = tid / TPR;
    const uint ep_part = tid % TPR;
    device half* out_h = reinterpret_cast<device half*>(out);
    auto out_tile_t = tensor(
        &sh.u.out_tile[0],
        extents<int, int(D), int(M_SG)>{},
        array<int, 2>{1, int(D)});

    for (uint b = 0u; b < uint(NUM_BANDS); ++b) {
        const uint b_row_base = b * uint(M_SG);
        if (q_start + b_row_base >= total_q_rows) {
            break;
        }
        if (sg == b) {
            out_acc.store(out_tile_t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint qr = b_row_base + ep_r;
        const uint qf = q_start + qr;
        if (qf < total_q_rows) {
            const uint qi_i = qf / n_rep;
            const uint h_i = kvh * n_rep + (qf % n_rep);
            threadgroup const float4* src4 =
                reinterpret_cast<threadgroup const float4*>(&sh.u.out_tile[ep_r * uint(D)]);
            if (splits > 1u) {
                const ulong slot =
                    (ulong(qi_i) * ulong(p.num_q_heads) + ulong(h_i)) * ulong(splits) + ulong(slot_split);
                device float4* dst4 = reinterpret_cast<device float4*>(partial_v + slot * ulong(D));
                #pragma unroll
                for (uint u = 0u; u < V4_PER_THREAD; ++u) {
                    const uint c4 = u * TPR + ep_part;
                    dst4[c4] = src4[c4];
                }
            } else {
                const float denom = sh.row_meta[qr];
                const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
                const ulong row_off = ulong(qi_i) * q_dim + ulong(h_i) * ulong(D);
                device const float4* gate4 = reinterpret_cast<device const float4*>(attn_gate + row_off);
                #pragma unroll
                for (uint u = 0u; u < V4_PER_THREAD; ++u) {
                    const uint c4 = u * TPR + ep_part;
                    float4 val = src4[c4] * inv_denom;
                    if (has_gate) {
                        const float4 g = gate4[c4];
                        val *= float4(
                            relpos_split_sigmoid(g.x),
                            relpos_split_sigmoid(g.y),
                            relpos_split_sigmoid(g.z),
                            relpos_split_sigmoid(g.w));
                    }
                    if (out_f16) {
                        reinterpret_cast<device half4*>(out_h + row_off)[c4] =
                            half4(clamp(val, float4(-65504.0f), float4(65504.0f)));
                    } else {
                        reinterpret_cast<device float4*>(out + row_off)[c4] = val;
                    }
                }
            }
        }
        if (b + 1u < uint(NUM_BANDS)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <bool TREE_MODE, ushort NUM_BANDS, bool REL_T16 = false>
inline void attn_relpos_paged_int8_tensor_gqa_split_b8_entry(
    device const float* q,
    device const uchar* pool,
    device const float* r_queries,
    device const float* rel_proj,
    device const float* q_scale,
    device const float* r_scale,
    device const float* sinks,
    device const float* attn_gate,
    device float* partial_v,
    device float* partial_ml,
    device float* out,
    device const uint* page_table0,
    device const uint* page_table1,
    device const uint* page_table2,
    device const uint* page_table3,
    device const uint* page_table4,
    device const uint* page_table5,
    device const uint* page_table6,
    device const uint* page_table7,
    device const uint2* tree_meta,
    constant RelPosSplitPagedInt8BatchedParams& bp,
    constant uint4* lane_meta,
    constant uint* lane_max_pages,
    uint2 group,
    uint tid,
    threadgroup RelPosSplitInt8Shared<NUM_BANDS * 16u, false, REL_T16>& sh
) {
    constexpr uint BQ = uint(NUM_BANDS) * 16u;
    constexpr uint THREADS = uint(NUM_BANDS) * 32u;

    RelPosSplitPagedInt8Params pp = bp.paged;
    const uint splits = max(pp.base.pad0, 1u);
    const uint split_offset = pp.split_range & 0xFFFFu;
    const uint local_splits = max(pp.split_range >> 16u, 1u);
    const uint max_q_blocks = max(bp.max_q_blocks, 1u);
    uint kvh, local_split, q_ord;
    if (max_q_blocks == 1u) {
        kvh = group.x % pp.base.num_kv_heads;
        local_split = group.x / pp.base.num_kv_heads;
        q_ord = 0u;
    } else {
        q_ord = group.x % max_q_blocks;
        const uint ks = group.x / max_q_blocks;
        kvh = ks / local_splits;
        local_split = ks % local_splits;
    }
    const uint lane_idx = group.y;
    if (kvh >= pp.base.num_kv_heads || local_split >= local_splits || lane_idx >= bp.num_lanes || pp.base.head_dim != 128u || pp.base.num_kv_heads == 0u) {
        return;
    }

    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    const uint n_rep = pp.base.num_q_heads / pp.base.num_kv_heads;
    const uint lane_q_blocks = max((lane_rows * n_rep + BQ - 1u) / BQ, 1u);
    if (q_ord >= lane_q_blocks) {
        return;
    }
    const uint q_block = (lane_q_blocks - 1u) - q_ord;

    const uint total_batch_rows = pp.base.num_queries;
    const bool out_f16 = (pp.base.flags & RELPOS_SPLIT_FLAG_OUT_F16) != 0u;
    if (splits == 1u && out_f16 && lane_idx == 0u && q_block == 0u && pp.pad_align > total_batch_rows) {
        device half* out_h = reinterpret_cast<device half*>(out);
        const ulong q_dim = ulong(pp.base.num_q_heads) * 128ul;
        const uint head_cols4 = (n_rep * 128u) >> 2u;
        const ulong base_h_col = ulong(kvh * n_rep) * 128ul;
        for (uint pr = total_batch_rows; pr < pp.pad_align; ++pr) {
            device half* dst_row = out_h + ulong(pr) * q_dim + base_h_col;
            for (uint c4 = tid; c4 < head_cols4; c4 += THREADS) {
                reinterpret_cast<device half4*>(dst_row)[c4] = half4(0.0h);
            }
        }
    }

    pp.base.num_queries = lane_rows;
    pp.base.start_pos = meta.z;
    pp.base.window_size = meta.w;
    pp.max_pages = lane_max_pages[lane_idx];
    pp.pad_align = 0u; // handled at batch tail above
    if (split_offset > 0u) {
        pp.prefix_page_end = relpos_safe_prefix_end_pages(
            pp.base.start_pos, pp.base.flags, pp.base.d_rel, pp.base.rel_extent, pp.max_pages);
    }

    device const uint* pt = page_table0;
    switch (lane_idx) {
        case 1u: pt = page_table1; break;
        case 2u: pt = page_table2; break;
        case 3u: pt = page_table3; break;
        case 4u: pt = page_table4; break;
        case 5u: pt = page_table5; break;
        case 6u: pt = page_table6; break;
        case 7u: pt = page_table7; break;
        default: break;
    }

    const ulong q_dim = ulong(pp.base.num_q_heads) * 128ul;
    const ulong r_dim = ulong(pp.base.num_q_heads) * ulong(pp.base.d_rel);
    const ulong split_slots = ulong(row_off) * ulong(pp.base.num_q_heads) * ulong(splits);

    device const float* q_l = q + ulong(row_off) * q_dim;
    device const float* rq_l = r_queries + ulong(row_off) * r_dim;
    device const float* sk_l = sinks + ulong(row_off) * ulong(pp.base.num_q_heads);
    device const float* gt_l = attn_gate + ulong(row_off) * q_dim;
    device float* pv_l = partial_v + split_slots * 128ul;
    device float* pml_l = partial_ml + split_slots * 2ul;
    device float* out_l = out_f16
        ? reinterpret_cast<device float*>(reinterpret_cast<device half*>(out) + ulong(row_off) * q_dim)
        : (out + ulong(row_off) * q_dim);
    device const uint2* ltree = TREE_MODE ? (tree_meta + ulong(lane_idx) * 32ul) : nullptr;

    attn_relpos_paged_int8_tensor_gqa_split_hd128_impl<TREE_MODE, NUM_BANDS, REL_T16>(
        q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale, sk_l, gt_l,
        pv_l, pml_l, out_l, ltree, pp, kvh, local_split, q_block, sh, tid);
}

// Low-VGPR pure-prefix Split-KV kernel for full unmasked global pages strictly before
// `start_pos` and outside `rel_extent`. Omits RelPos, tree/causal masks, SWA bounds,
// sinks, gating, and single-split epilogues to stay below the hardware VGPR occupancy cliff,
// using 2-barrier overlapped `int4` `V` SRAM staging for `pv32`.
template <ushort NUM_BANDS>
inline void attn_relpos_paged_int8_tensor_gqa_split_prefix_hd128_impl(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    device const float* q_scale,
    device float* partial_v,
    device float* partial_ml,
    device const uint2* tree_meta,
    const RelPosSplitPagedInt8Params pp,
    uint kvh,
    uint local_split,
    uint q_block,
    threadgroup RelPosSplitInt8Shared<NUM_BANDS * 16u, true>& sh,
    uint tid
) {
    constexpr ushort M_SG = 16u;
    constexpr ushort BQ = NUM_BANDS * 16u;
    constexpr ushort THREADS = NUM_BANDS * 32u;
    constexpr ushort N = 32u;
    constexpr ushort D = 128u;

    const RelPosSplitAttnBaseParams p = pp.base;
    const uint total_splits = max(p.pad0, 1u);
    const uint pages_per_split = max(p.pad1, 1u);
    const uint slot_split = (pp.split_range & 0xFFFFu) + local_split;
    if (p.num_queries == 0u || p.num_kv_heads == 0u || p.head_dim != uint(D) || pp.page_size != 32u) {
        return;
    }
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 0u || n_rep > 4u || p.num_q_heads != n_rep * p.num_kv_heads) {
        return;
    }

    const uint total_q_rows = p.num_queries * n_rep;
    const uint q_start = q_block * uint(BQ);
    if (kvh >= p.num_kv_heads || q_start >= total_q_rows || slot_split >= total_splits) {
        return;
    }

    const uint page_lo = local_split * pages_per_split;
    const uint page_hi = min(pp.prefix_page_end, page_lo + pages_per_split);
    if (page_lo >= page_hi) {
        if (tid < uint(BQ)) {
            const uint qf = q_start + tid;
            if (qf < total_q_rows) {
                const uint qi = qf / n_rep;
                const uint h = kvh * n_rep + (qf % n_rep);
                const ulong slot =
                    (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * ulong(total_splits) + ulong(slot_split);
                partial_ml[slot * 2ul + 0ul] = -INFINITY;
                partial_ml[slot * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row_base = sg * uint(M_SG);
    const uint qid = lane >> 2u;
    const uint cx = (qid & 2u) | (lane & 1u);
    const uint cy = (qid & 4u) | ((lane >> 1u) & 3u);

    const bool has_q_scale = (p.flags & RELPOS_SPLIT_FLAG_Q_SCALE) != 0u;
    const bool has_q_clip = (p.flags & RELPOS_SPLIT_FLAG_Q_CLIP) != 0u;
    const bool has_log_scale = (p.flags & RELPOS_SPLIT_FLAG_LOG_SCALE) != 0u;
    const bool has_tree_meta = (p.flags & RELPOS_SPLIT_FLAG_TREE_META) != 0u;

    {
        const uint p_row = tid >> 1u;
        const uint p_part = tid & 1u;
        const uint p_qf = q_start + p_row;
        const bool p_valid = (p_qf < total_q_rows);
        const uint p_qi = p_valid ? (p_qf / n_rep) : 0u;
        const uint p_h = kvh * n_rep + (p_valid ? (p_qf % n_rep) : 0u);
        const uint p_dq = (has_tree_meta && p_valid) ? tree_meta[p_qi].x : p_qi;
        const uint p_pos = p.start_pos + p_dq;

        float p_tau = 1.0f;
        if (p_valid && has_log_scale) {
            const float ratio = float(p_pos + 1u) / float(p.log_n_floor);
            p_tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
        }

        float q_sq = 0.0f;
        float q_amax = 0.0f;
        if (p_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(p_qi) * q_dim + ulong(p_h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(p_h) * ulong(D));
            #pragma unroll
            for (uint u = 0u; u < 16u; ++u) {
                const uint v_i = u * 2u + p_part;
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                const float4 av = fabs(val);
                q_amax = max(q_amax, max(max(av.x, av.y), max(av.z, av.w)));
                if (has_q_clip) {
                    q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
                }
            }
        }
        q_amax = max(q_amax, simd_shuffle_xor(q_amax, 1u));
        if (has_q_clip) {
            q_sq += simd_shuffle_xor(q_sq, 1u);
        }
        float q_fac = p_tau * RELPOS_SPLIT_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        const bool q_nz = p_valid && (q_amax > 0x1p-100f) && (q_fac > 0.0f);
        if (p_part == 0u) {
            sh.stage.q_sc_init[p_row] = q_nz ? ((q_amax * (1.0f / 127.0f)) * q_fac) : 0.0f;
            sh.row_meta[p_row] = q_nz ? (127.0f / q_amax) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool band_active = (q_start + row_base < total_q_rows);
    auto pt_band = tensor(
        &sh.stage.smem_p[row_base * uint(N)],
        extents<int, int(N), int(M_SG)>{},
        array<int, 2>{1, int(N)});
    auto smem_v_t = tensor(
        &sh.v_i8[0],
        extents<int, int(D), int(N)>{},
        array<int, 2>{1, int(D)});

    constexpr auto qk_desc = matmul2d_descriptor(
        int(M_SG), int(N), int(D), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv32_desc = matmul2d_descriptor(
        int(M_SG), int(D), int(N), false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_i8;
    matmul2d<pv32_desc, execution_simdgroup> pv32;

    using q_ct_i8_t = decltype(qk_i8.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto q_ct_i8 = qk_i8.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    if (band_active) {
        #define NN_RPP_LOAD_Q_I8(I) \
            if (q_ct_i8.is_valid_element(ushort(I))) { \
                auto idx = q_ct_i8.get_multidimensional_index(ushort(I)); \
                const uint qr = row_base + uint(idx[1]); \
                const uint qf = q_start + qr; \
                if (qf < total_q_rows) { \
                    const uint qi_c = qf / n_rep; \
                    const uint h_c = kvh * n_rep + (qf % n_rep); \
                    const uint d_c = uint(idx[0]); \
                    float v = q[ulong(qi_c) * q_dim + ulong(h_c) * ulong(D) + ulong(d_c)]; \
                    if (has_q_scale) { \
                        v *= q_scale[ulong(h_c) * ulong(D) + ulong(d_c)]; \
                    } \
                    q_ct_i8[ushort(I)] = int8_t(int(clamp(rint(v * sh.row_meta[qr]), -127.0f, 127.0f))); \
                } else { \
                    q_ct_i8[ushort(I)] = int8_t(0); \
                } \
            } else { \
                q_ct_i8[ushort(I)] = int8_t(0); \
            }
        NN_RELPOS_CT64(NN_RPP_LOAD_Q_I8)
        #undef NN_RPP_LOAD_Q_I8
    }

    auto out_acc = pv32.template get_destination_cooperative_tensor<decltype(pt_band), decltype(smem_v_t), float>();
    #define NN_RPP_ZERO_ACC(I) \
        if (out_acc.is_valid_element(ushort(I))) { \
            out_acc[ushort(I)] = 0.0f; \
        }
    NN_RELPOS_CT64(NN_RPP_ZERO_ACC)
    #undef NN_RPP_ZERO_ACC

    const uint qr0 = row_base + cy;
    const uint qr1 = qr0 + 8u;
    const float q_sc0_l2e = sh.stage.q_sc_init[qr0] * RELPOS_SPLIT_LOG2E;
    const float q_sc1_l2e = sh.stage.q_sc_init[qr1] * RELPOS_SPLIT_LOG2E;
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float running_max0 = -INFINITY;
    float running_sum0 = 0.0f;
    float running_max1 = -INFINITY;
    float running_sum1 = 0.0f;
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(sh.stage.smem_p);
    const uint k_lo0 = cx * 4u;
    const uint k_hi0 = 16u + cx * 4u;

    for (uint pg = page_lo; pg < page_hi; ++pg) {
        const uint phys = page_table[pg];
        const ulong page_slot = ulong(phys) * pp.slot_bytes;
        const ulong head_slot = page_slot + kvh_off;

        if (tid >= uint(THREADS) - uint(N)) {
            const uint s_i = tid - (uint(THREADS) - uint(N));
            const ulong sc_idx = ulong(s_i * p.num_kv_heads + kvh) * 4ul;
            sh.kv_scales_sh[s_i] = *reinterpret_cast<device const float*>(
                pool + page_slot + ulong(pp.k_scale_offset) + sc_idx);
            sh.kv_scales_sh[uint(N) + s_i] = *reinterpret_cast<device const float*>(
                pool + page_slot + ulong(pp.v_scale_offset) + sc_idx);
        }

        device int8_t* k_dev = reinterpret_cast<device int8_t*>(
            const_cast<device uchar*>(pool + head_slot + ulong(pp.k_offset)));
        auto dev_k = tensor(k_dev, extents<int, int(D), int(N)>{}, array<int, 2>{1, int(kv_dim)});
        auto scores_i32 = qk_i8.template get_destination_cooperative_tensor<q_ct_i8_t, decltype(dev_k), int32_t>();
        if (band_active) {
            qk_i8.run(q_ct_i8, dev_k, scores_i32);
        }
        // Barrier #1: publishes `kv_scales_sh` and guarantees prior page's `pv32` completed reading `v_i8`/`smem_p`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const int8_t* v_src = reinterpret_cast<device const int8_t*>(
            pool + head_slot + ulong(pp.v_offset));
        for (uint v4 = tid; v4 < 256u; v4 += uint(THREADS)) {
            const uint tok = v4 >> 3u;
            const uint col4 = v4 & 7u;
            reinterpret_cast<threadgroup int4*>(sh.v_i8)[v4] =
                *reinterpret_cast<device const int4*>(v_src + ulong(tok) * kv_dim + ulong(col4) * 16ul);
        }

        bool sg_any_rescale = false;
        if (band_active) {
            const float4 ks_lo = *reinterpret_cast<threadgroup const float4*>(&sh.kv_scales_sh[k_lo0]);
            const float4 ks_hi = *reinterpret_cast<threadgroup const float4*>(&sh.kv_scales_sh[k_hi0]);
            const float4 vs_lo = *reinterpret_cast<threadgroup const float4*>(&sh.kv_scales_sh[uint(N) + k_lo0]);
            const float4 vs_hi = *reinterpret_cast<threadgroup const float4*>(&sh.kv_scales_sh[uint(N) + k_hi0]);
            bool any_rsc = false;

            #define RELPOS_PREFIX_ROW(QR, Q_VAL, Q_SC_L2E, S_LO0, S_HI0, RUN_MAX, RUN_SUM)                        \
                do {                                                                                              \
                    const float4 lv_lo = float4(int4(                                                             \
                        scores_i32[S_LO0 + 0], scores_i32[S_LO0 + 1],                                             \
                        scores_i32[S_LO0 + 2], scores_i32[S_LO0 + 3])) * ((Q_SC_L2E) * ks_lo);                    \
                    const float4 lv_hi = float4(int4(                                                             \
                        scores_i32[S_HI0 + 0], scores_i32[S_HI0 + 1],                                             \
                        scores_i32[S_HI0 + 2], scores_i32[S_HI0 + 3])) * ((Q_SC_L2E) * ks_hi);                    \
                    float tmax = max(                                                                             \
                        max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),                                        \
                        max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));                                       \
                    tmax = max(tmax, simd_shuffle_xor(tmax, 1u));                                                 \
                    tmax = max(tmax, simd_shuffle_xor(tmax, 8u));                                                 \
                    bool do_rescale = false;                                                                      \
                    float rescale = 1.0f;                                                                         \
                    float next_max = (RUN_MAX);                                                                   \
                    if (next_max == -INFINITY) {                                                                  \
                        next_max = tmax;                                                                          \
                    } else if (tmax > next_max + RELPOS_SPLIT_LAZY_MAX_STEP) {                                    \
                        next_max = tmax;                                                                          \
                        rescale = exp2((RUN_MAX) - next_max);                                                     \
                        do_rescale = true;                                                                        \
                    }                                                                                             \
                    const float4 ex_lo = (Q_VAL) ? exp2(lv_lo - next_max) : float4(0.0f);                         \
                    const float4 ex_hi = (Q_VAL) ? exp2(lv_hi - next_max) : float4(0.0f);                         \
                    float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w); \
                    tsum += simd_shuffle_xor(tsum, 1u);                                                           \
                    tsum += simd_shuffle_xor(tsum, 8u);                                                           \
                    (RUN_SUM) = (do_rescale ? ((RUN_SUM) * rescale) : (RUN_SUM)) + tsum;                          \
                    (RUN_MAX) = next_max;                                                                         \
                    smem_p4[(QR) * 8u + cx] = bfloat4(ex_lo * vs_lo);                                             \
                    smem_p4[(QR) * 8u + 4u + cx] = bfloat4(ex_hi * vs_hi);                                        \
                    if ((lane & 9u) == 0u) {                                                                      \
                        sh.row_meta[(QR)] = do_rescale ? rescale : 1.0f;                                          \
                    }                                                                                             \
                    any_rsc = any_rsc || do_rescale;                                                              \
                } while (false)

            RELPOS_PREFIX_ROW(qr0, q_val0, q_sc0_l2e, 0, 8, running_max0, running_sum0);
            RELPOS_PREFIX_ROW(qr1, q_val1, q_sc1_l2e, 4, 12, running_max1, running_sum1);
            #undef RELPOS_PREFIX_ROW
            sg_any_rescale = simd_any(any_rsc);
        }
        // Barrier #2: publishes `smem_p`/`row_meta`/`v_i8` for `pv32` and completes all reads of `kv_scales_sh`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (band_active) {
            if (sg_any_rescale) {
                #define NN_RPP_RESCALE_ACC(I) \
                    if (out_acc.is_valid_element(ushort(I))) { \
                        auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                        const float rsc = sh.row_meta[row_base + uint(idx[1])]; \
                        if (rsc != 1.0f) { \
                            out_acc[ushort(I)] *= rsc; \
                        } \
                    }
                NN_RELPOS_CT64(NN_RPP_RESCALE_ACC)
                #undef NN_RPP_RESCALE_ACC
            }
            pv32.run(pt_band, smem_v_t, out_acc);
        }
    }

    #define NN_RPP_STORE_PARTIAL(I) \
        if (out_acc.is_valid_element(ushort(I))) { \
            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
            const uint qr = row_base + uint(idx[1]); \
            const uint qf = q_start + qr; \
            if (qf < total_q_rows) { \
                const uint qi_i = qf / n_rep; \
                const uint h_i = kvh * n_rep + (qf % n_rep); \
                const uint d_i = uint(idx[0]); \
                const ulong slot = \
                    (ulong(qi_i) * ulong(p.num_q_heads) + ulong(h_i)) * ulong(total_splits) + ulong(slot_split); \
                partial_v[slot * ulong(D) + ulong(d_i)] = out_acc[ushort(I)]; \
            } \
        }
    NN_RELPOS_CT64(NN_RPP_STORE_PARTIAL)
    #undef NN_RPP_STORE_PARTIAL
    if ((lane & 9u) == 0u) {
        if (q_val0) {
            const uint qf0 = q_start + qr0;
            const uint qi0 = qf0 / n_rep;
            const uint h0 = kvh * n_rep + (qf0 % n_rep);
            const ulong slot0 =
                (ulong(qi0) * ulong(p.num_q_heads) + ulong(h0)) * ulong(total_splits) + ulong(slot_split);
            partial_ml[slot0 * 2ul + 0ul] = running_max0;
            partial_ml[slot0 * 2ul + 1ul] = running_sum0;
        }
        if (q_val1) {
            const uint qf1 = q_start + qr1;
            const uint qi1 = qf1 / n_rep;
            const uint h1 = kvh * n_rep + (qf1 % n_rep);
            const ulong slot1 =
                (ulong(qi1) * ulong(p.num_q_heads) + ulong(h1)) * ulong(total_splits) + ulong(slot_split);
            partial_ml[slot1 * 2ul + 0ul] = running_max1;
            partial_ml[slot1 * 2ul + 1ul] = running_sum1;
        }
    }
}

template <ushort NUM_BANDS>
inline void attn_relpos_paged_int8_tensor_gqa_split_prefix_b8_entry(
    device const float* q,
    device const uchar* pool,
    device const float* q_scale,
    device float* partial_v,
    device float* partial_ml,
    device const uint* page_table0,
    device const uint* page_table1,
    device const uint* page_table2,
    device const uint* page_table3,
    device const uint* page_table4,
    device const uint* page_table5,
    device const uint* page_table6,
    device const uint* page_table7,
    device const uint2* tree_meta,
    constant RelPosSplitPagedInt8BatchedParams& bp,
    constant uint4* lane_meta,
    constant uint* lane_max_pages,
    uint2 group,
    uint tid,
    threadgroup RelPosSplitInt8Shared<NUM_BANDS * 16u, true>& sh
) {
    constexpr uint BQ = uint(NUM_BANDS) * 16u;

    RelPosSplitPagedInt8Params pp = bp.paged;
    const uint total_splits = max(pp.base.pad0, 1u);
    const uint local_splits = max(pp.split_range >> 16u, 1u);
    const uint max_q_blocks = max(bp.max_q_blocks, 1u);
    uint kvh, local_split, q_ord;
    if (max_q_blocks == 1u) {
        kvh = group.x % pp.base.num_kv_heads;
        local_split = group.x / pp.base.num_kv_heads;
        q_ord = 0u;
    } else {
        q_ord = group.x % max_q_blocks;
        const uint ks = group.x / max_q_blocks;
        kvh = ks / local_splits;
        local_split = ks % local_splits;
    }
    const uint lane_idx = group.y;
    if (kvh >= pp.base.num_kv_heads || local_split >= local_splits || lane_idx >= bp.num_lanes || pp.base.head_dim != 128u || pp.base.num_kv_heads == 0u) {
        return;
    }

    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    const uint n_rep = pp.base.num_q_heads / pp.base.num_kv_heads;
    const uint lane_q_blocks = max((lane_rows * n_rep + BQ - 1u) / BQ, 1u);
    if (q_ord >= lane_q_blocks) {
        return;
    }
    const uint q_block = (lane_q_blocks - 1u) - q_ord;

    pp.base.num_queries = lane_rows;
    pp.base.start_pos = meta.z;
    pp.base.window_size = meta.w;
    pp.max_pages = lane_max_pages[lane_idx];
    pp.prefix_page_end = relpos_safe_prefix_end_pages(
        pp.base.start_pos, pp.base.flags, pp.base.d_rel, pp.base.rel_extent, pp.max_pages);
    // Balance each lane's prefix pages evenly across `local_splits` so asymmetric
    // multi-lane KV lengths do not strand the longer lane at half GPU occupancy.
    pp.base.pad1 = max((pp.prefix_page_end + local_splits - 1u) / local_splits, 1u);

    device const uint* pt = page_table0;
    switch (lane_idx) {
        case 1u: pt = page_table1; break;
        case 2u: pt = page_table2; break;
        case 3u: pt = page_table3; break;
        case 4u: pt = page_table4; break;
        case 5u: pt = page_table5; break;
        case 6u: pt = page_table6; break;
        case 7u: pt = page_table7; break;
        default: break;
    }

    const ulong q_dim = ulong(pp.base.num_q_heads) * 128ul;
    const ulong split_slots = ulong(row_off) * ulong(pp.base.num_q_heads) * ulong(total_splits);
    device const float* q_l = q + ulong(row_off) * q_dim;
    device float* pv_l = partial_v + split_slots * 128ul;
    device float* pml_l = partial_ml + split_slots * 2ul;
    const bool has_tree_meta = (pp.base.flags & RELPOS_SPLIT_FLAG_TREE_META) != 0u;
    device const uint2* ltree = has_tree_meta ? (tree_meta + ulong(lane_idx) * 32ul) : tree_meta;

    attn_relpos_paged_int8_tensor_gqa_split_prefix_hd128_impl<NUM_BANDS>(
        q_l, pool, pt, q_scale, pv_l, pml_l, ltree, pp, kvh, local_split, q_block, sh, tid);
}

#define DEFINE_RELPOS_INT8_SPLIT_KERNELS(NUM_BANDS, STEM)                                            \
    kernel void attn_relpos_paged_int8_tensor_##STEM##_split_hd128(                                  \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const uint* page_table [[buffer(2)]],                                                 \
        device const float* r_queries [[buffer(3)]],                                                 \
        device const float* rel_proj [[buffer(4)]],                                                  \
        device const float* q_scale [[buffer(5)]],                                                   \
        device const float* r_scale [[buffer(6)]],                                                   \
        device const float* sinks [[buffer(7)]],                                                     \
        device const float* attn_gate [[buffer(8)]],                                                 \
        device float* partial_v [[buffer(9)]],                                                       \
        device float* partial_ml [[buffer(10)]],                                                     \
        device float* out [[buffer(11)]],                                                            \
        constant RelPosSplitPagedInt8Params& pp [[buffer(12)]],                                      \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false> sh;                  \
        const uint local_splits = max(pp.split_range >> 16u, 1u);                                    \
        const uint q_blocks = max(pp.q_blocks, 1u);                                                  \
        uint kvh, local_split, q_block;                                                              \
        if (q_blocks == 1u) {                                                                        \
            kvh = group.x % pp.base.num_kv_heads;                                                    \
            local_split = group.x / pp.base.num_kv_heads;                                            \
            q_block = 0u;                                                                            \
        } else {                                                                                     \
            const uint q_ord = group.x % q_blocks;                                                   \
            q_block = (q_blocks - 1u) - q_ord;                                                       \
            const uint ks = group.x / q_blocks;                                                      \
            kvh = ks / local_splits;                                                                 \
            local_split = ks % local_splits;                                                         \
        }                                                                                            \
        attn_relpos_paged_int8_tensor_gqa_split_hd128_impl<false, (NUM_BANDS)>(                      \
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,            \
            partial_v, partial_ml, out, nullptr, pp, kvh, local_split, q_block, sh, tid);            \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_tree_int8_tensor_##STEM##_split_hd128(                             \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const uint* page_table [[buffer(2)]],                                                 \
        device const float* r_queries [[buffer(3)]],                                                 \
        device const float* rel_proj [[buffer(4)]],                                                  \
        device const float* q_scale [[buffer(5)]],                                                   \
        device const float* r_scale [[buffer(6)]],                                                   \
        device const float* sinks [[buffer(7)]],                                                     \
        device const float* attn_gate [[buffer(8)]],                                                 \
        device float* partial_v [[buffer(9)]],                                                       \
        device float* partial_ml [[buffer(10)]],                                                     \
        device float* out [[buffer(11)]],                                                            \
        device const uint2* tree_meta [[buffer(12)]],                                                \
        constant RelPosSplitPagedInt8Params& pp [[buffer(13)]],                                      \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false> sh;                  \
        const uint local_splits = max(pp.split_range >> 16u, 1u);                                    \
        const uint q_blocks = max(pp.q_blocks, 1u);                                                  \
        uint kvh, local_split, q_block;                                                              \
        if (q_blocks == 1u) {                                                                        \
            kvh = group.x % pp.base.num_kv_heads;                                                    \
            local_split = group.x / pp.base.num_kv_heads;                                            \
            q_block = 0u;                                                                            \
        } else {                                                                                     \
            const uint q_ord = group.x % q_blocks;                                                   \
            q_block = (q_blocks - 1u) - q_ord;                                                       \
            const uint ks = group.x / q_blocks;                                                      \
            kvh = ks / local_splits;                                                                 \
            local_split = ks % local_splits;                                                         \
        }                                                                                            \
        attn_relpos_paged_int8_tensor_gqa_split_hd128_impl<true, (NUM_BANDS)>(                       \
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,            \
            partial_v, partial_ml, out, tree_meta, pp, kvh, local_split, q_block, sh, tid);          \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_int8_tensor_##STEM##_split_b8_hd128(                               \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const float* r_queries [[buffer(2)]],                                                 \
        device const float* rel_proj [[buffer(3)]],                                                  \
        device const float* q_scale [[buffer(4)]],                                                   \
        device const float* r_scale [[buffer(5)]],                                                   \
        device const float* sinks [[buffer(6)]],                                                     \
        device const float* attn_gate [[buffer(7)]],                                                 \
        device float* partial_v [[buffer(8)]],                                                       \
        device float* partial_ml [[buffer(9)]],                                                      \
        device float* out [[buffer(10)]],                                                            \
        device const uint* page_table0 [[buffer(11)]],                                               \
        device const uint* page_table1 [[buffer(12)]],                                               \
        device const uint* page_table2 [[buffer(13)]],                                               \
        device const uint* page_table3 [[buffer(14)]],                                               \
        device const uint* page_table4 [[buffer(15)]],                                               \
        device const uint* page_table5 [[buffer(16)]],                                               \
        device const uint* page_table6 [[buffer(17)]],                                               \
        device const uint* page_table7 [[buffer(18)]],                                               \
        constant RelPosSplitPagedInt8BatchedParams& bp [[buffer(19)]],                               \
        constant uint4* lane_meta [[buffer(20)]],                                                    \
        constant uint* lane_max_pages [[buffer(21)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false> sh;                  \
        attn_relpos_paged_int8_tensor_gqa_split_b8_entry<false, (NUM_BANDS)>(                        \
            q, pool, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,                        \
            partial_v, partial_ml, out,                                                              \
            page_table0, page_table1, page_table2, page_table3,                                      \
            page_table4, page_table5, page_table6, page_table7,                                      \
            nullptr, bp, lane_meta, lane_max_pages, group, tid, sh);                                 \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_tree_int8_tensor_##STEM##_split_b8_hd128(                          \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const float* r_queries [[buffer(2)]],                                                 \
        device const float* rel_proj [[buffer(3)]],                                                  \
        device const float* q_scale [[buffer(4)]],                                                   \
        device const float* r_scale [[buffer(5)]],                                                   \
        device const float* sinks [[buffer(6)]],                                                     \
        device const float* attn_gate [[buffer(7)]],                                                 \
        device float* partial_v [[buffer(8)]],                                                       \
        device float* partial_ml [[buffer(9)]],                                                      \
        device float* out [[buffer(10)]],                                                            \
        device const uint* page_table0 [[buffer(11)]],                                               \
        device const uint* page_table1 [[buffer(12)]],                                               \
        device const uint* page_table2 [[buffer(13)]],                                               \
        device const uint* page_table3 [[buffer(14)]],                                               \
        device const uint* page_table4 [[buffer(15)]],                                               \
        device const uint* page_table5 [[buffer(16)]],                                               \
        device const uint* page_table6 [[buffer(17)]],                                               \
        device const uint* page_table7 [[buffer(18)]],                                               \
        device const uint2* tree_meta [[buffer(19)]],                                                \
        constant RelPosSplitPagedInt8BatchedParams& bp [[buffer(20)]],                               \
        constant uint4* lane_meta [[buffer(21)]],                                                    \
        constant uint* lane_max_pages [[buffer(22)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false> sh;                  \
        attn_relpos_paged_int8_tensor_gqa_split_b8_entry<true, (NUM_BANDS)>(                         \
            q, pool, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,                        \
            partial_v, partial_ml, out,                                                              \
            page_table0, page_table1, page_table2, page_table3,                                      \
            page_table4, page_table5, page_table6, page_table7,                                      \
            tree_meta, bp, lane_meta, lane_max_pages, group, tid, sh);                               \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_int8_tensor_##STEM##_split_prefix_hd128(                           \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const uint* page_table [[buffer(2)]],                                                 \
        device const float* q_scale [[buffer(3)]],                                                   \
        device float* partial_v [[buffer(4)]],                                                       \
        device float* partial_ml [[buffer(5)]],                                                      \
        device const uint2* tree_meta [[buffer(6)]],                                                 \
        constant RelPosSplitPagedInt8Params& pp [[buffer(7)]],                                       \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, true> sh;                   \
        const uint local_splits = max(pp.split_range >> 16u, 1u);                                    \
        const uint q_blocks = max(pp.q_blocks, 1u);                                                  \
        uint kvh, local_split, q_block;                                                              \
        if (q_blocks == 1u) {                                                                        \
            kvh = group.x % pp.base.num_kv_heads;                                                    \
            local_split = group.x / pp.base.num_kv_heads;                                            \
            q_block = 0u;                                                                            \
        } else {                                                                                     \
            const uint q_ord = group.x % q_blocks;                                                   \
            q_block = (q_blocks - 1u) - q_ord;                                                       \
            const uint ks = group.x / q_blocks;                                                      \
            kvh = ks / local_splits;                                                                 \
            local_split = ks % local_splits;                                                         \
        }                                                                                            \
        attn_relpos_paged_int8_tensor_gqa_split_prefix_hd128_impl<(NUM_BANDS)>(                      \
            q, pool, page_table, q_scale, partial_v, partial_ml, tree_meta,                          \
            pp, kvh, local_split, q_block, sh, tid);                                                 \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_int8_tensor_##STEM##_split_prefix_b8_hd128(                        \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const float* q_scale [[buffer(2)]],                                                   \
        device float* partial_v [[buffer(3)]],                                                       \
        device float* partial_ml [[buffer(4)]],                                                      \
        device const uint* page_table0 [[buffer(5)]],                                                \
        device const uint* page_table1 [[buffer(6)]],                                                \
        device const uint* page_table2 [[buffer(7)]],                                                \
        device const uint* page_table3 [[buffer(8)]],                                                \
        device const uint* page_table4 [[buffer(9)]],                                                \
        device const uint* page_table5 [[buffer(10)]],                                               \
        device const uint* page_table6 [[buffer(11)]],                                               \
        device const uint* page_table7 [[buffer(12)]],                                               \
        device const uint2* tree_meta [[buffer(13)]],                                                \
        constant RelPosSplitPagedInt8BatchedParams& bp [[buffer(14)]],                               \
        constant uint4* lane_meta [[buffer(15)]],                                                    \
        constant uint* lane_max_pages [[buffer(16)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, true> sh;                   \
        attn_relpos_paged_int8_tensor_gqa_split_prefix_b8_entry<(NUM_BANDS)>(                        \
            q, pool, q_scale, partial_v, partial_ml,                                                 \
            page_table0, page_table1, page_table2, page_table3,                                      \
            page_table4, page_table5, page_table6, page_table7,                                      \
            tree_meta, bp, lane_meta, lane_max_pages, group, tid, sh);                               \
    }

// `BQ = 32` (`64` threads/TG = `2` warps): `num_queries * gqa_ratio <= 32`.
DEFINE_RELPOS_INT8_SPLIT_KERNELS(2u, gqa)

// `BQ = 64` (`128` threads/TG = `4` warps): `num_queries * gqa_ratio > 32`.
// Full kernels keep direct-DMA `pv32` (`4.50 KiB` SRAM -> `4` TGs/core) for short/RelPos/SWA
// unified dispatches, while pure-prefix kernels use overlapped `smem_v`.
DEFINE_RELPOS_INT8_SPLIT_KERNELS(4u, gqa64)

#undef DEFINE_RELPOS_INT8_SPLIT_KERNELS

// Transposed `[rel_extent, 16]` `rel_proj` specializations (`REL_T16 = true`):
// eliminates `3 KiB` `rel_proj_sh` staging and 4 KiB-strided distance reads via
// single-cache-line `float4[4]` dot products per key distance.
#define DEFINE_RELPOS_INT8_SPLIT_T16_KERNELS(NUM_BANDS, STEM)                                        \
    kernel void attn_relpos_paged_int8_tensor_##STEM##_split_t16_hd128(                              \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const uint* page_table [[buffer(2)]],                                                 \
        device const float* r_queries [[buffer(3)]],                                                 \
        device const float* rel_proj [[buffer(4)]],                                                  \
        device const float* q_scale [[buffer(5)]],                                                   \
        device const float* r_scale [[buffer(6)]],                                                   \
        device const float* sinks [[buffer(7)]],                                                     \
        device const float* attn_gate [[buffer(8)]],                                                 \
        device float* partial_v [[buffer(9)]],                                                       \
        device float* partial_ml [[buffer(10)]],                                                     \
        device float* out [[buffer(11)]],                                                            \
        constant RelPosSplitPagedInt8Params& pp [[buffer(12)]],                                      \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false, true> sh;            \
        const uint local_splits = max(pp.split_range >> 16u, 1u);                                    \
        const uint q_blocks = max(pp.q_blocks, 1u);                                                  \
        uint kvh, local_split, q_block;                                                              \
        if (q_blocks == 1u) {                                                                        \
            kvh = group.x % pp.base.num_kv_heads;                                                    \
            local_split = group.x / pp.base.num_kv_heads;                                            \
            q_block = 0u;                                                                            \
        } else {                                                                                     \
            const uint q_ord = group.x % q_blocks;                                                   \
            q_block = (q_blocks - 1u) - q_ord;                                                       \
            const uint ks = group.x / q_blocks;                                                      \
            kvh = ks / local_splits;                                                                 \
            local_split = ks % local_splits;                                                         \
        }                                                                                            \
        attn_relpos_paged_int8_tensor_gqa_split_hd128_impl<false, (NUM_BANDS), true>(                \
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,            \
            partial_v, partial_ml, out, nullptr, pp, kvh, local_split, q_block, sh, tid);            \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_tree_int8_tensor_##STEM##_split_t16_hd128(                         \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const uint* page_table [[buffer(2)]],                                                 \
        device const float* r_queries [[buffer(3)]],                                                 \
        device const float* rel_proj [[buffer(4)]],                                                  \
        device const float* q_scale [[buffer(5)]],                                                   \
        device const float* r_scale [[buffer(6)]],                                                   \
        device const float* sinks [[buffer(7)]],                                                     \
        device const float* attn_gate [[buffer(8)]],                                                 \
        device float* partial_v [[buffer(9)]],                                                       \
        device float* partial_ml [[buffer(10)]],                                                     \
        device float* out [[buffer(11)]],                                                            \
        device const uint2* tree_meta [[buffer(12)]],                                                \
        constant RelPosSplitPagedInt8Params& pp [[buffer(13)]],                                      \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false, true> sh;            \
        const uint local_splits = max(pp.split_range >> 16u, 1u);                                    \
        const uint q_blocks = max(pp.q_blocks, 1u);                                                  \
        uint kvh, local_split, q_block;                                                              \
        if (q_blocks == 1u) {                                                                        \
            kvh = group.x % pp.base.num_kv_heads;                                                    \
            local_split = group.x / pp.base.num_kv_heads;                                            \
            q_block = 0u;                                                                            \
        } else {                                                                                     \
            const uint q_ord = group.x % q_blocks;                                                   \
            q_block = (q_blocks - 1u) - q_ord;                                                       \
            const uint ks = group.x / q_blocks;                                                      \
            kvh = ks / local_splits;                                                                 \
            local_split = ks % local_splits;                                                         \
        }                                                                                            \
        attn_relpos_paged_int8_tensor_gqa_split_hd128_impl<true, (NUM_BANDS), true>(                 \
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,            \
            partial_v, partial_ml, out, tree_meta, pp, kvh, local_split, q_block, sh, tid);          \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_int8_tensor_##STEM##_split_b8_t16_hd128(                           \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const float* r_queries [[buffer(2)]],                                                 \
        device const float* rel_proj [[buffer(3)]],                                                  \
        device const float* q_scale [[buffer(4)]],                                                   \
        device const float* r_scale [[buffer(5)]],                                                   \
        device const float* sinks [[buffer(6)]],                                                     \
        device const float* attn_gate [[buffer(7)]],                                                 \
        device float* partial_v [[buffer(8)]],                                                       \
        device float* partial_ml [[buffer(9)]],                                                      \
        device float* out [[buffer(10)]],                                                            \
        device const uint* page_table0 [[buffer(11)]],                                               \
        device const uint* page_table1 [[buffer(12)]],                                               \
        device const uint* page_table2 [[buffer(13)]],                                               \
        device const uint* page_table3 [[buffer(14)]],                                               \
        device const uint* page_table4 [[buffer(15)]],                                               \
        device const uint* page_table5 [[buffer(16)]],                                               \
        device const uint* page_table6 [[buffer(17)]],                                               \
        device const uint* page_table7 [[buffer(18)]],                                               \
        constant RelPosSplitPagedInt8BatchedParams& bp [[buffer(19)]],                               \
        constant uint4* lane_meta [[buffer(20)]],                                                    \
        constant uint* lane_max_pages [[buffer(21)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false, true> sh;            \
        attn_relpos_paged_int8_tensor_gqa_split_b8_entry<false, (NUM_BANDS), true>(                  \
            q, pool, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,                        \
            partial_v, partial_ml, out,                                                              \
            page_table0, page_table1, page_table2, page_table3,                                      \
            page_table4, page_table5, page_table6, page_table7,                                      \
            nullptr, bp, lane_meta, lane_max_pages, group, tid, sh);                                 \
    }                                                                                                \
                                                                                                     \
    kernel void attn_relpos_paged_tree_int8_tensor_##STEM##_split_b8_t16_hd128(                      \
        device const float* q [[buffer(0)]],                                                         \
        device const uchar* pool [[buffer(1)]],                                                      \
        device const float* r_queries [[buffer(2)]],                                                 \
        device const float* rel_proj [[buffer(3)]],                                                  \
        device const float* q_scale [[buffer(4)]],                                                   \
        device const float* r_scale [[buffer(5)]],                                                   \
        device const float* sinks [[buffer(6)]],                                                     \
        device const float* attn_gate [[buffer(7)]],                                                 \
        device float* partial_v [[buffer(8)]],                                                       \
        device float* partial_ml [[buffer(9)]],                                                      \
        device float* out [[buffer(10)]],                                                            \
        device const uint* page_table0 [[buffer(11)]],                                               \
        device const uint* page_table1 [[buffer(12)]],                                               \
        device const uint* page_table2 [[buffer(13)]],                                               \
        device const uint* page_table3 [[buffer(14)]],                                               \
        device const uint* page_table4 [[buffer(15)]],                                               \
        device const uint* page_table5 [[buffer(16)]],                                               \
        device const uint* page_table6 [[buffer(17)]],                                               \
        device const uint* page_table7 [[buffer(18)]],                                               \
        device const uint2* tree_meta [[buffer(19)]],                                                \
        constant RelPosSplitPagedInt8BatchedParams& bp [[buffer(20)]],                               \
        constant uint4* lane_meta [[buffer(21)]],                                                    \
        constant uint* lane_max_pages [[buffer(22)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                                \
        uint tid [[thread_index_in_threadgroup]]                                                     \
    ) {                                                                                              \
        alignas(16) threadgroup RelPosSplitInt8Shared<(NUM_BANDS) * 16u, false, true> sh;            \
        attn_relpos_paged_int8_tensor_gqa_split_b8_entry<true, (NUM_BANDS), true>(                   \
            q, pool, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,                        \
            partial_v, partial_ml, out,                                                              \
            page_table0, page_table1, page_table2, page_table3,                                      \
            page_table4, page_table5, page_table6, page_table7,                                      \
            tree_meta, bp, lane_meta, lane_max_pages, group, tid, sh);                               \
    }

DEFINE_RELPOS_INT8_SPLIT_T16_KERNELS(2u, gqa)
DEFINE_RELPOS_INT8_SPLIT_T16_KERNELS(4u, gqa64)

#undef DEFINE_RELPOS_INT8_SPLIT_T16_KERNELS

// 4-simdgroup (`128` threads/TG, `4` heads/TG, `0 B` TG SRAM) Split-KV reducer
// supporting both `FP32` output and direct `FP16` output + tail row zero-padding.
kernel void attn_relpos_int8_split_reduce_hd128(
    device const float* partial_v [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device const float* attn_gate [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant RelPosSplitReduceParams& rp [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const RelPosSplitAttnBaseParams p = rp.base;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint h = group.x * 4u + sg;
    const uint qi = group.y;
    if (h >= p.num_q_heads || p.head_dim != 128u) {
        return;
    }

    const bool out_f16 = (p.flags & RELPOS_SPLIT_FLAG_OUT_F16) != 0u;
    const ulong out_base = (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * 128ul;
    if (qi >= p.num_queries) {
        if (out_f16 && qi < rp.padded_rows) {
            device half* out_h = reinterpret_cast<device half*>(out);
            reinterpret_cast<device half4*>(out_h + out_base)[lane] = half4(0.0h);
        }
        return;
    }

    const uint splits = max(p.pad0, 1u);
    const ulong base_slot = (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * ulong(splits);
    const bool has_sinks = (p.flags & RELPOS_SPLIT_FLAG_SINKS) != 0u;
    const float sink_m = has_sinks
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * RELPOS_SPLIT_LOG2E)
        : -INFINITY;

    float lane_max = (lane == 0u) ? sink_m : -INFINITY;
    for (uint s = lane; s < splits; s += 32u) {
        lane_max = max(lane_max, partial_ml[(base_slot + ulong(s)) * 2ul]);
    }
    const float m_max = simd_max(lane_max);

    float denom = (has_sinks && m_max > -INFINITY) ? exp2(sink_m - m_max) : 0.0f;
    float4 v_sum = float4(0.0f);
    if (m_max > -INFINITY) {
        for (uint s = 0u; s < splits; ++s) {
            const float2 ml = *reinterpret_cast<device const float2*>(partial_ml + (base_slot + ulong(s)) * 2ul);
            if (ml.x > -INFINITY) {
                const float sc = exp2(ml.x - m_max);
                denom = fma(ml.y, sc, denom);
                const float4 pv = reinterpret_cast<device const float4*>(
                    partial_v + (base_slot + ulong(s)) * 128ul)[lane];
                v_sum = fma(pv, float4(sc), v_sum);
            }
        }
    }

    const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
    float4 val = v_sum * inv_denom;
    if ((p.flags & RELPOS_SPLIT_FLAG_GATE) != 0u) {
        const float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
        val *= float4(
            relpos_split_sigmoid(g4.x),
            relpos_split_sigmoid(g4.y),
            relpos_split_sigmoid(g4.z),
            relpos_split_sigmoid(g4.w));
    }
    if (out_f16) {
        device half* out_h = reinterpret_cast<device half*>(out);
        reinterpret_cast<device half4*>(out_h + out_base)[lane] =
            half4(clamp(val, float4(-65504.0f), float4(65504.0f)));
    } else {
        reinterpret_cast<device float4*>(out + out_base)[lane] = val;
    }
}

// ---------------------------------------------------------------------------
// 2. Intra-TG Split-K (`SK = 4`, `BN = 32`, `128` threads, `8 KiB` TG SRAM)
//    Apple10 Metal 4 `Q6G64` Small-Batch Tensor Matmul (`rows <= 32`)
// ---------------------------------------------------------------------------

inline half4 relpos_tensor_q6_unpack4(uint w, half2 s2, half2 b2) {
#pragma clang fp reassociate(off) contract(off)
    const half2 q02 =
        as_type<half2>(((w & 0x3fu) | ((w << 4u) & 0x003f0000u)) | 0x64006400u) - half2(1024.0h);
    const half2 q13 =
        as_type<half2>((((w >> 4u) & 0xfcu) | (w & 0x00fc0000u)) | 0x5c005c00u) - half2(256.0h);
    const half2 v02 = fma(q02, s2, b2);
    const half2 v13 = fma(q13, s2, b2);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

struct RelPosQ6Split5Params {
    uint rows;
    uint total_out;
    uint in_features;
    uint end0;
    uint end1;
    uint end2;
    uint end3;
    uint end4;
};

template <uint SK, uint M_BLOCKS>
inline void q6_matmul_sg_tensor_sk_core_impl(
    device const half* x,
    device const uint* packed,
    device const ushort* scales,
    device const ushort* biases,
    device float* out_ptr,
    uint rows,
    uint total_out,
    uint in_features,
    uint out_stride,
    uint row_base,
    uint col_base,
    uint tile_cols,
    ushort lane,
    ushort sg,
    threadgroup float4* part4
) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);
    const uint tid = uint(sg) * 32u + uint(lane);

    const uint words_per_row = (in_features * 3u) >> 4u;
    const uint groups_per_row = in_features >> 6u;

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M, FRAG_N, FRAG_K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const uint* w_ptr0 = packed + ulong(min(col_base + cy + 0u, total_out - 1u)) * ulong(words_per_row) + ulong(cx * 3u);
    device const uint* w_ptr1 = packed + ulong(min(col_base + cy + 8u, total_out - 1u)) * ulong(words_per_row) + ulong(cx * 3u);
    device const uint* w_ptr2 = packed + ulong(min(col_base + cy + 16u, total_out - 1u)) * ulong(words_per_row) + ulong(cx * 3u);
    device const uint* w_ptr3 = packed + ulong(min(col_base + cy + 24u, total_out - 1u)) * ulong(words_per_row) + ulong(cx * 3u);

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < total_out);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (total_out - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = scales + sb_off;
    device const ushort* b_lane_ptr = biases + sb_off;

    const bool has_r0 = (row_base + cy < rows);
    const bool has_r1 = (row_base + cy + 8u < rows);
    device const half* a_ptr0 =
        x + ulong(min(row_base + cy, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 =
        x + ulong(min(row_base + cy + 8u, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);
    const bool has_r2 = (M_BLOCKS == 2u) && (row_base + 16u + cy < rows);
    const bool has_r3 = (M_BLOCKS == 2u) && (row_base + 24u + cy < rows);
    device const half* a_ptr2 =
        x + ulong(min(row_base + 16u + cy, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr3 =
        x + ulong(min(row_base + 24u + cy, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
        acc0[i] = 0.0f;
        if constexpr (M_BLOCKS == 2u) {
            acc1[i] = 0.0f;
        }
    }

    #define RELPOS_Q6_SK_STEP(A_BASE, T_IDX, B0, B1, B2, B3, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        {                                                                                             \
            const half4 db0 = relpos_tensor_q6_unpack4((B0), (SC0), (BI0));                           \
            const half4 db1 = relpos_tensor_q6_unpack4((B1), (SC1), (BI1));                           \
            const half4 db2 = relpos_tensor_q6_unpack4((B2), (SC2), (BI2));                           \
            const half4 db3 = relpos_tensor_q6_unpack4((B3), (SC3), (BI3));                           \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w;                   \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w;                   \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w;                   \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w;                   \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u);                                       \
            const half4 a0 = has_r0 ? *reinterpret_cast<device const half4*>(a_ptr0 + a_off) : half4(0.0h); \
            const half4 a1 = has_r1 ? *reinterpret_cast<device const half4*>(a_ptr1 + a_off) : half4(0.0h); \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;                           \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;                           \
            op.run(ct_a, ct_b, acc0);                                                                 \
            if constexpr (M_BLOCKS == 2u) {                                                           \
                const half4 a2 = has_r2 ? *reinterpret_cast<device const half4*>(a_ptr2 + a_off) : half4(0.0h); \
                const half4 a3 = has_r3 ? *reinterpret_cast<device const half4*>(a_ptr3 + a_off) : half4(0.0h); \
                ct_a[0] = a2.x; ct_a[1] = a2.y; ct_a[2] = a2.z; ct_a[3] = a2.w;                       \
                ct_a[4] = a3.x; ct_a[5] = a3.y; ct_a[6] = a3.z; ct_a[7] = a3.w;                       \
                op.run(ct_a, ct_b, acc1);                                                             \
            }                                                                                         \
        }

    #pragma clang loop unroll_count(2)
    for (uint g = uint(sg); g < groups_per_row; g += SK) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));

        const ulong w_off = ulong(g * 12u);
        const uint w00 = w_ptr0[w_off + 0u];
        const uint w01 = w_ptr0[w_off + 1u];
        const uint w02 = w_ptr0[w_off + 2u];
        const uint w10 = w_ptr1[w_off + 0u];
        const uint w11 = w_ptr1[w_off + 1u];
        const uint w12 = w_ptr1[w_off + 2u];
        const uint w20 = w_ptr2[w_off + 0u];
        const uint w21 = w_ptr2[w_off + 1u];
        const uint w22 = w_ptr2[w_off + 2u];
        const uint w30 = w_ptr3[w_off + 0u];
        const uint w31 = w_ptr3[w_off + 1u];
        const uint w32 = w_ptr3[w_off + 2u];

        const ulong a_base = ulong(g * 64u);
        RELPOS_Q6_SK_STEP(a_base, 0u, w00, w10, w20, w30, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        RELPOS_Q6_SK_STEP(a_base, 1u, (w00 >> 24u) | (w01 << 8u), (w10 >> 24u) | (w11 << 8u), (w20 >> 24u) | (w21 << 8u), (w30 >> 24u) | (w31 << 8u), sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        RELPOS_Q6_SK_STEP(a_base, 2u, (w01 >> 16u) | (w02 << 16u), (w11 >> 16u) | (w12 << 16u), (w21 >> 16u) | (w22 << 16u), (w31 >> 16u) | (w32 << 16u), sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        RELPOS_Q6_SK_STEP(a_base, 3u, w02 >> 8u, w12 >> 8u, w22 >> 8u, w32 >> 8u, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef RELPOS_Q6_SK_STEP

    #define RELPOS_Q6_SK_STORE_BLOCK(ACC, MB_ROW_OFF)                                                \
        do {                                                                                         \
            const uint blk_base = row_base + (MB_ROW_OFF);                                           \
            if (blk_base < rows) {                                                                   \
                const uint tile_rows = min(16u, rows - blk_base);                                    \
                device float* blk_out = out_ptr + ulong(MB_ROW_OFF) * ulong(out_stride);             \
                if constexpr (SK == 4u) {                                                            \
                    const uint sg_base = uint(sg) * 128u;                                            \
                    _Pragma("unroll")                                                                \
                    for (uint r = 0u; r < 2u; ++r) {                                                 \
                        const uint r_local = r * 8u + cy;                                            \
                        _Pragma("unroll")                                                            \
                        for (uint half_n = 0u; half_n < 2u; ++half_n) {                              \
                            const uint c_vec = half_n * 4u + cx;                                     \
                            const int e0 = int(half_n * 8u + r * 4u);                                \
                            part4[sg_base + r_local * 8u + c_vec] =                                  \
                                float4((ACC)[e0 + 0], (ACC)[e0 + 1], (ACC)[e0 + 2], (ACC)[e0 + 3]);  \
                        }                                                                            \
                    }                                                                                \
                    threadgroup_barrier(mem_flags::mem_threadgroup);                                 \
                    const uint r_out = tid >> 3u;                                                    \
                    const uint c_out = (tid & 7u) * 4u;                                              \
                    if (r_out < tile_rows) {                                                         \
                        const float4 sum4 =                                                          \
                            (part4[tid] + part4[128u + tid]) + (part4[256u + tid] + part4[384u + tid]); \
                        device float* row_out = blk_out + ulong(r_out) * ulong(out_stride);          \
                        if (((out_stride & 3u) == 0u) && (c_out + 3u < tile_cols)) {                 \
                            *reinterpret_cast<device float4*>(row_out + c_out) = sum4;               \
                        } else {                                                                     \
                            _Pragma("unroll")                                                        \
                            for (uint j = 0u; j < 4u; ++j) {                                         \
                                if (c_out + j < tile_cols) {                                         \
                                    row_out[c_out + j] = sum4[j];                                    \
                                }                                                                    \
                            }                                                                        \
                        }                                                                            \
                    }                                                                                \
                } else {                                                                             \
                    const uint sg_base = uint(sg) * 64u;                                             \
                    _Pragma("unroll")                                                                \
                    for (uint r = 0u; r < 2u; ++r) {                                                 \
                        if (r > 0u) {                                                                \
                            threadgroup_barrier(mem_flags::mem_threadgroup);                         \
                        }                                                                            \
                        _Pragma("unroll")                                                            \
                        for (uint half_n = 0u; half_n < 2u; ++half_n) {                              \
                            const uint c_vec = half_n * 4u + cx;                                     \
                            const int e0 = int(half_n * 8u + r * 4u);                                \
                            part4[sg_base + cy * 8u + c_vec] =                                       \
                                float4((ACC)[e0 + 0], (ACC)[e0 + 1], (ACC)[e0 + 2], (ACC)[e0 + 3]);  \
                        }                                                                            \
                        threadgroup_barrier(mem_flags::mem_threadgroup);                             \
                        if (tid < 64u) {                                                             \
                            const uint r_out = r * 8u + (tid >> 3u);                                 \
                            const uint c_out = (tid & 7u) * 4u;                                      \
                            if (r_out < tile_rows) {                                                 \
                                const float4 sum4 =                                                  \
                                    ((part4[tid] + part4[64u + tid]) + (part4[128u + tid] + part4[192u + tid])) \
                                    + ((part4[256u + tid] + part4[320u + tid]) + (part4[384u + tid] + part4[448u + tid])); \
                                device float* row_out = blk_out + ulong(r_out) * ulong(out_stride);  \
                                if (((out_stride & 3u) == 0u) && (c_out + 3u < tile_cols)) {         \
                                    *reinterpret_cast<device float4*>(row_out + c_out) = sum4;       \
                                } else {                                                             \
                                    _Pragma("unroll")                                                \
                                    for (uint j = 0u; j < 4u; ++j) {                                 \
                                        if (c_out + j < tile_cols) {                                 \
                                            row_out[c_out + j] = sum4[j];                            \
                                        }                                                            \
                                    }                                                                \
                                }                                                                    \
                            }                                                                        \
                        }                                                                            \
                    }                                                                                \
                }                                                                                    \
            }                                                                                        \
        } while (false)

    RELPOS_Q6_SK_STORE_BLOCK(acc0, 0u);
    if constexpr (M_BLOCKS == 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        RELPOS_Q6_SK_STORE_BLOCK(acc1, 16u);
    }
    #undef RELPOS_Q6_SK_STORE_BLOCK
}

kernel void q6_matmul_sg_tensor_sk4_m32(
    device const half* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    if (rows == 0u || out_features == 0u || in_features == 0u || sg >= 4u) {
        return;
    }
    const uint m_tiles = (rows + 15u) >> 4u;
    const uint m_tile = tgpig.x % m_tiles;
    const uint col_tile = tgpig.x / m_tiles;
    const uint row_base = m_tile * 16u;
    const uint col_base = col_tile * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint tile_cols = min(32u, out_features - col_base);
    device float* out_ptr = out + ulong(row_base) * ulong(out_features) + ulong(col_base);
    q6_matmul_sg_tensor_sk_core_impl<4u, 1u>(
        x, packed, scales, biases, out_ptr, rows, out_features, in_features,
        out_features, row_base, col_base, tile_cols, lane, sg, part4);
}

kernel void q6_matmul_sg_tensor_sk8_m16(
    device const half* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[8u * 64u];
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    if (rows == 0u || out_features == 0u || in_features == 0u || sg >= 8u) {
        return;
    }
    const uint col_base = tgpig.x * 32u;
    if (col_base >= out_features) {
        return;
    }
    const uint tile_cols = min(32u, out_features - col_base);
    device float* out_ptr = out + ulong(col_base);
    q6_matmul_sg_tensor_sk_core_impl<8u, 1u>(
        x, packed, scales, biases, out_ptr, rows, out_features, in_features,
        out_features, 0u, col_base, tile_cols, lane, sg, part4);
}

kernel void q6_matmul_sg_tensor_sk4_r32(
    device const half* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    if (rows == 0u || out_features == 0u || in_features == 0u || sg >= 4u) {
        return;
    }
    const uint col_base = tgpig.x * 32u;
    if (col_base >= out_features) {
        return;
    }
    const uint tile_cols = min(32u, out_features - col_base);
    device float* out_ptr = out + ulong(col_base);
    q6_matmul_sg_tensor_sk_core_impl<4u, 2u>(
        x, packed, scales, biases, out_ptr, rows, out_features, in_features,
        out_features, 0u, col_base, tile_cols, lane, sg, part4);
}

kernel void q6_matmul_sg_tensor_sk8_r32(
    device const half* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[8u * 64u];
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    if (rows == 0u || out_features == 0u || in_features == 0u || sg >= 8u) {
        return;
    }
    const uint col_base = tgpig.x * 32u;
    if (col_base >= out_features) {
        return;
    }
    const uint tile_cols = min(32u, out_features - col_base);
    device float* out_ptr = out + ulong(col_base);
    q6_matmul_sg_tensor_sk_core_impl<8u, 2u>(
        x, packed, scales, biases, out_ptr, rows, out_features, in_features,
        out_features, 0u, col_base, tile_cols, lane, sg, part4);
}

kernel void q6_matmul_sg_tensor_split5_sk4_m32(
    device const half* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    device float* out4 [[buffer(8)]],
    constant RelPosQ6Split5Params& p [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    const uint rows = p.rows;
    const uint total_out = p.total_out;
    const uint in_features = p.in_features;
    if (rows == 0u || total_out == 0u || in_features == 0u || sg >= 4u) {
        return;
    }
    const uint m_tiles = (rows + 15u) >> 4u;
    const uint m_tile = tgpig.x % m_tiles;
    const uint col_tile = tgpig.x / m_tiles;
    const uint row_base = m_tile * 16u;
    const uint col_base = col_tile * 32u;
    if (row_base >= rows || col_base >= total_out) {
        return;
    }

    device float* dst_buf = out0;
    uint sub_start = 0u;
    uint sub_end = p.end0;
    if (col_base >= p.end3) {
        dst_buf = out4;
        sub_start = p.end3;
        sub_end = p.end4;
    } else if (col_base >= p.end2) {
        dst_buf = out3;
        sub_start = p.end2;
        sub_end = p.end3;
    } else if (col_base >= p.end1) {
        dst_buf = out2;
        sub_start = p.end1;
        sub_end = p.end2;
    } else if (col_base >= p.end0) {
        dst_buf = out1;
        sub_start = p.end0;
        sub_end = p.end1;
    }
    const uint sub_width = sub_end - sub_start;
    const uint local_col = col_base - sub_start;
    const uint tile_cols = min(32u, sub_end - col_base);
    device float* out_ptr = dst_buf + ulong(row_base) * ulong(sub_width) + ulong(local_col);

    q6_matmul_sg_tensor_sk_core_impl<4u, 1u>(
        x, packed, scales, biases, out_ptr, rows, total_out, in_features,
        sub_width, row_base, col_base, tile_cols, lane, sg, part4);
}

kernel void q6_matmul_sg_tensor_split5_sk4_r32(
    device const half* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    device float* out4 [[buffer(8)]],
    constant RelPosQ6Split5Params& p [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    const uint rows = p.rows;
    const uint total_out = p.total_out;
    const uint in_features = p.in_features;
    if (rows == 0u || total_out == 0u || in_features == 0u || sg >= 4u) {
        return;
    }
    const uint col_base = tgpig.x * 32u;
    if (col_base >= total_out) {
        return;
    }

    device float* dst_buf = out0;
    uint sub_start = 0u;
    uint sub_end = p.end0;
    if (col_base >= p.end3) {
        dst_buf = out4;
        sub_start = p.end3;
        sub_end = p.end4;
    } else if (col_base >= p.end2) {
        dst_buf = out3;
        sub_start = p.end2;
        sub_end = p.end3;
    } else if (col_base >= p.end1) {
        dst_buf = out2;
        sub_start = p.end1;
        sub_end = p.end2;
    } else if (col_base >= p.end0) {
        dst_buf = out1;
        sub_start = p.end0;
        sub_end = p.end1;
    }
    const uint sub_width = sub_end - sub_start;
    const uint local_col = col_base - sub_start;
    const uint tile_cols = min(32u, sub_end - col_base);
    device float* out_ptr = dst_buf + ulong(local_col);

    q6_matmul_sg_tensor_sk_core_impl<4u, 2u>(
        x, packed, scales, biases, out_ptr, rows, total_out, in_features,
        sub_width, 0u, col_base, tile_cols, lane, sg, part4);
}

// ---------------------------------------------------------------------------
// 3. Intra-TG Split-K (`SK = 4`, `BN = 32`, `128` threads, `8 KiB` TG SRAM)
//    Apple10 Metal 4 `Q4G64` Grouped MoE `m16` Kernels
// ---------------------------------------------------------------------------

struct RelPosMoeTensorExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind; // 0 = SwiGLU, 1 = SITU, 2 = ClampedSwiGLU
    float gate_softcap;
    float up_softcap;
    uint pad0;
    uint pad1;
};

inline half4 relpos_tensor_dequant4_h(uint h16, half2 s, half2 b) {
#pragma clang fp reassociate(off) contract(off)
    const uint p2 = (h16 & 0x00ffu) | ((h16 & 0xff00u) << 8u);
    const half2 q02 = as_type<half2>((p2 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q13 = as_type<half2>((p2 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const half2 v02 = fma(q02, s, b);
    const half2 v13 = fma(q13, s, b);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

inline float relpos_moe_eval_pair(
    float gate,
    float up,
    uint act_kind,
    float gate_softcap,
    float up_softcap
) {
    const float sig = relpos_split_sigmoid(gate);
    if (act_kind == 0u) {
        return (gate * sig) * up;
    }
    if (act_kind == 2u) {
        const float lim = gate_softcap;
        const float sg = gate * sig;
        const float silu_clamped = (sg > lim) ? lim : sg;
        const float up_clamped = (up < -lim) ? -lim : ((up > lim) ? lim : up);
        return silu_clamped * up_clamped;
    }
    const float gt = relpos_split_tanh_clamped(gate / gate_softcap);
    const float ut = relpos_split_tanh_clamped(up / up_softcap);
    return (gate_softcap * gt * sig) * (up_softcap * ut);
}

inline void relpos_moe_store_w2_vec4(device float* dst, float4 v) {
    *reinterpret_cast<device float4*>(dst) = v;
}

inline void relpos_moe_store_w2_vec4(device bfloat* dst, float4 v) {
    *reinterpret_cast<device bfloat4*>(dst) =
        bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

template <bool IS_W13, typename OutT, bool IS_INDEXED>
inline void moe_gemm_q4_tensor_sk4_m16_impl(
    device const half* act_in,
    device const uint* packed,
    device const ushort* scales,
    device const ushort* biases,
    device const uint4* tile_descs,
    device const float* grouped_weights,
    device OutT* out,
    constant RelPosMoeTensorExecParams& p,
    uint2 tgpig,
    ushort lane,
    ushort sg,
    threadgroup float4* part4,
    device const uint* grouped_tokens = nullptr
) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint4 desc_row = tile_descs[tgpig.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint col_base = tgpig.x * 32u;
    if (sg >= 4u || row_count == 0u || col_base >= out_features) {
        return;
    }

    const uint words_per_row = in_features >> 3u;
    const uint k_groups = in_features >> 6u;
    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint tid = uint(sg) * 32u + uint(lane);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M, FRAG_N, FRAG_K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const ulong expert_row_base = ulong(eid) * ulong(out_features);
    device const uint* w_ptr0 = packed + (expert_row_base + ulong(min(col_base + cy + 0u, out_features - 1u))) * ulong(words_per_row) + ulong(cx * 2u);
    device const uint* w_ptr1 = packed + (expert_row_base + ulong(min(col_base + cy + 8u, out_features - 1u))) * ulong(words_per_row) + ulong(cx * 2u);
    device const uint* w_ptr2 = packed + (expert_row_base + ulong(min(col_base + cy + 16u, out_features - 1u))) * ulong(words_per_row) + ulong(cx * 2u);
    device const uint* w_ptr3 = packed + (expert_row_base + ulong(min(col_base + cy + 24u, out_features - 1u))) * ulong(words_per_row) + ulong(cx * 2u);

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off =
        (expert_row_base + ulong(valid_col_lane ? col_lane : (out_features - 1u))) * ulong(k_groups);
    device const ushort* s_lane_ptr = scales + sb_off;
    device const ushort* b_lane_ptr = biases + sb_off;

    const bool has_r0 = (cy < row_count);
    const bool has_r1 = (cy + 8u < row_count);
    const uint r0 = min(cy, row_count - 1u);
    const uint r1 = min(cy + 8u, row_count - 1u);
    const uint src_r0 = IS_INDEXED ? grouped_tokens[row_start + r0] : (row_start + r0);
    const uint src_r1 = IS_INDEXED ? grouped_tokens[row_start + r1] : (row_start + r1);
    device const half* a_ptr0 = act_in + ulong(src_r0) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 = act_in + ulong(src_r1) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
        acc[i] = 0.0f;
    }

    #define RELPOS_MOE_SK4_STEP(A_BASE, T_IDX, W0_H16, W1_H16, W2_H16, W3_H16, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        {                                                                                                              \
            const half4 db0 = relpos_tensor_dequant4_h((W0_H16), (SC0), (BI0));                                        \
            const half4 db1 = relpos_tensor_dequant4_h((W1_H16), (SC1), (BI1));                                        \
            const half4 db2 = relpos_tensor_dequant4_h((W2_H16), (SC2), (BI2));                                        \
            const half4 db3 = relpos_tensor_dequant4_h((W3_H16), (SC3), (BI3));                                        \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w;                                    \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w;                                    \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w;                                    \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w;                                    \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u);                                                        \
            const half4 a0 = has_r0 ? *reinterpret_cast<device const half4*>(a_ptr0 + a_off) : half4(0.0h);            \
            const half4 a1 = has_r1 ? *reinterpret_cast<device const half4*>(a_ptr1 + a_off) : half4(0.0h);            \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;                                            \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;                                            \
            op.run(ct_a, ct_b, acc);                                                                                   \
        }

    #pragma clang loop unroll_count(2)
    for (uint g = uint(sg); g < k_groups; g += 4u) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));

        const ulong w_off = ulong(g * 8u);
        const uint2 wv0 = *reinterpret_cast<device const uint2*>(w_ptr0 + w_off);
        const uint2 wv1 = *reinterpret_cast<device const uint2*>(w_ptr1 + w_off);
        const uint2 wv2 = *reinterpret_cast<device const uint2*>(w_ptr2 + w_off);
        const uint2 wv3 = *reinterpret_cast<device const uint2*>(w_ptr3 + w_off);

        const ulong a_base = ulong(g * 64u);
        RELPOS_MOE_SK4_STEP(a_base, 0u, wv0.x & 0xffffu, wv1.x & 0xffffu, wv2.x & 0xffffu, wv3.x & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        RELPOS_MOE_SK4_STEP(a_base, 1u, wv0.x >> 16u,    wv1.x >> 16u,    wv2.x >> 16u,    wv3.x >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        RELPOS_MOE_SK4_STEP(a_base, 2u, wv0.y & 0xffffu, wv1.y & 0xffffu, wv2.y & 0xffffu, wv3.y & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        RELPOS_MOE_SK4_STEP(a_base, 3u, wv0.y >> 16u,    wv1.y >> 16u,    wv2.y >> 16u,    wv3.y >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef RELPOS_MOE_SK4_STEP

    const uint sg_base = uint(sg) * 128u;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint r_local = r * 8u + cy;
        #pragma unroll
        for (uint half_n = 0u; half_n < 2u; ++half_n) {
            const uint c_vec = half_n * 4u + cx;
            const int e0 = int(half_n * 8u + r * 4u);
            part4[sg_base + r_local * 8u + c_vec] =
                float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_out = tid >> 3u;
    const uint n0 = col_base + (tid & 7u) * 4u;
    if (r_out >= row_count || n0 >= out_features) {
        return;
    }

    const float4 sum4 =
        (part4[tid] + part4[128u + tid]) + (part4[256u + tid] + part4[384u + tid]);
    const uint gp = row_start + r_out;

    if constexpr (IS_W13) {
        if (n0 + 3u < out_features) {
            const float a0 = relpos_moe_eval_pair(
                sum4.x, sum4.y, p.act_kind, p.gate_softcap, p.up_softcap);
            const float a1 = relpos_moe_eval_pair(
                sum4.z, sum4.w, p.act_kind, p.gate_softcap, p.up_softcap);
            const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u);
            *reinterpret_cast<device packed_half2*>(out + dst_off) = half2(
                half(clamp(a0, -65504.0f, 65504.0f)),
                half(clamp(a1, -65504.0f, 65504.0f)));
        } else if (n0 + 1u < out_features) {
            const float a0 = relpos_moe_eval_pair(
                sum4.x, sum4.y, p.act_kind, p.gate_softcap, p.up_softcap);
            out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] =
                OutT(half(clamp(a0, -65504.0f, 65504.0f)));
        }
    } else {
        const float rw = grouped_weights[gp];
        const float4 scaled = sum4 * rw;
        if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
            relpos_moe_store_w2_vec4(out + ulong(gp) * ulong(out_features) + ulong(n0), scaled);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (n0 + j < out_features) {
                    out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] = OutT(scaled[j]);
                }
            }
        }
    }
}

kernel void moe_gemm_w13_situ_q4_tensor_sk4_m16(
    device const half* x_grouped_half [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uint4* tile_descs [[buffer(4)]],
    device half* inter_half [[buffer(5)]],
    constant RelPosMoeTensorExecParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moe_gemm_q4_tensor_sk4_m16_impl<true, half, false>(
        x_grouped_half, packed, scales, biases, tile_descs, nullptr,
        inter_half, p, tgpig, lane, sg, part4);
}

kernel void moe_gemm_w13_situ_q4_idx_tensor_sk4_m16(
    device const half* x_half [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uint4* tile_descs [[buffer(4)]],
    device const uint* grouped_tokens [[buffer(5)]],
    device half* inter_half [[buffer(6)]],
    constant RelPosMoeTensorExecParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moe_gemm_q4_tensor_sk4_m16_impl<true, half, true>(
        x_half, packed, scales, biases, tile_descs, nullptr,
        inter_half, p, tgpig, lane, sg, part4, grouped_tokens);
}

kernel void moe_gemm_w2_q4_tensor_sk4_m16(
    device const half* inter_half [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uint4* tile_descs [[buffer(4)]],
    device const float* grouped_weights [[buffer(5)]],
    device float* expert_y [[buffer(6)]],
    constant RelPosMoeTensorExecParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moe_gemm_q4_tensor_sk4_m16_impl<false, float, false>(
        inter_half, packed, scales, biases, tile_descs, grouped_weights,
        expert_y, p, tgpig, lane, sg, part4);
}

kernel void moe_gemm_w2_q4_tensor_bf16_sk4_m16(
    device const half* inter_half [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uint4* tile_descs [[buffer(4)]],
    device const float* grouped_weights [[buffer(5)]],
    device bfloat* expert_y_bf16 [[buffer(6)]],
    constant RelPosMoeTensorExecParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float4 part4[4u * 128u];
    moe_gemm_q4_tensor_sk4_m16_impl<false, bfloat, false>(
        inter_half, packed, scales, biases, tile_descs, grouped_weights,
        expert_y_bf16, p, tgpig, lane, sg, part4);
}

// ============================================================================
// 3. Single-threadgroup GPU tree topology packer (`pack_relpos_gpu_tree_inputs`)
// ============================================================================
//
// Reads `draft_select_tree_gpu` outputs (`verify_tokens`, `verify_parent`,
// `verify_depths`, `verify_anc_masks`, `verify_width`) and packs contiguous
// `token_ids`, `[lanes, max_tree_rows]` `tree_attn_meta` (`uint2(depth, anc_mask)`),
// and `[lanes, max_tree_rows]` `tree_sconv_slots` (`uint4(lag1, lag2, lag3, lag0)`)
// directly on GPU with zero host readback.
//
// Dispatch: `1` threadgroup of `32` threads (`1` simdgroup).
// `lane_params[li] = uint4(fixed_width, row_offset, start_step, ring_slots)`.
// `dispatch_meta = uint4(num_lanes, max_tree_rows, 0, 0)`.

inline uint pack_relpos_tree_lag_slot(
    uint row,
    uint lag,
    threadgroup const int* parent,
    uint start_step,
    uint ring_slots
) {
    int cur = int(row);
    uint rem = lag;
    while (rem > 0u && cur >= 0) {
        cur = parent[cur];
        rem -= 1u;
    }
    if (cur >= 0) {
        return (start_step + uint(cur)) % ring_slots;
    }
    const uint hist_back = rem + 1u;
    if (start_step >= hist_back) {
        return (start_step - hist_back) % ring_slots;
    }
    return 0xFFFFFFFFu;
}

kernel void pack_relpos_gpu_tree_inputs(
    device const uint* verify_tokens [[buffer(0)]],
    device const int* verify_parent [[buffer(1)]],
    device const uint* verify_depths [[buffer(2)]],
    device const uint* verify_anc_masks [[buffer(3)]],
    device const uint* verify_width [[buffer(4)]],
    device uint* token_ids [[buffer(5)]],
    device uint2* tree_attn_meta [[buffer(6)]],
    device uint4* tree_sconv_slots [[buffer(7)]],
    constant uint4* lane_params [[buffer(8)]],
    constant uint4& dispatch_meta [[buffer(9)]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint num_lanes = dispatch_meta.x;
    const uint max_tree_rows = dispatch_meta.y;
    if (lane >= 32u || max_tree_rows == 0u || max_tree_rows > 32u) {
        return;
    }

    threadgroup int tg_parent[16];

    for (uint li = 0u; li < num_lanes; ++li) {
        const uint4 lp = lane_params[li];
        const uint fixed_w = min(lp.x, min(max_tree_rows, 16u));
        const uint row_off = lp.y;
        const uint start_step = lp.z;
        const uint ring_slots = max(lp.w, 1u);
        const uint raw_w = verify_width[li];
        const uint actual_w = (fixed_w == 0u) ? 0u : clamp(raw_w, 1u, fixed_w);
        const uint tree_base = li * 16u;
        const uint root_tok = verify_tokens[tree_base];

        if (lane < 16u) {
            int p = -1;
            if (lane > 0u && lane < actual_w) {
                const int raw_p = verify_parent[tree_base + lane];
                if (raw_p >= 0 && uint(raw_p) < lane) {
                    p = raw_p;
                }
            }
            tg_parent[lane] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < max_tree_rows) {
            const uint dst_meta_idx = li * max_tree_rows + lane;
            if (lane < fixed_w) {
                const bool active = (lane < actual_w);
                const uint tok = active ? verify_tokens[tree_base + lane] : root_tok;
                token_ids[row_off + lane] = tok;

                const uint depth = active ? verify_depths[tree_base + lane] : 1u;
                const uint anc_mask = active ? verify_anc_masks[tree_base + lane] : 1u;
                tree_attn_meta[dst_meta_idx] = uint2(depth, anc_mask);

                const uint s0 =
                    pack_relpos_tree_lag_slot(lane, 1u, tg_parent, start_step, ring_slots);
                const uint s1 =
                    pack_relpos_tree_lag_slot(lane, 2u, tg_parent, start_step, ring_slots);
                const uint s2 =
                    pack_relpos_tree_lag_slot(lane, 3u, tg_parent, start_step, ring_slots);
                const uint s3 = (start_step + lane) % ring_slots;
                tree_sconv_slots[dst_meta_idx] = uint4(s0, s1, s2, s3);
            } else {
                tree_attn_meta[dst_meta_idx] = uint2(0u, 0u);
                tree_sconv_slots[dst_meta_idx] = uint4(0u, 0u, 0u, 0u);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
