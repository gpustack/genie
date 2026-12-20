// Model-agnostic sliding-window ring-KV cache prep, hazard-free speculative
// tree compaction, Split-K online-softmax decode/tree attention, and
// O(window_size) simdgroup_half8x8 FlashAttention-2 prefill (Metal 3.1).
//
// Ring buffer layout: `[ring_capacity, num_kv_heads, head_dim]` in either
// FP32 (`float`) or IEEE BF16 (`ushort`). Logical token `pos` maps to physical
// ring slot `pos % ring_capacity` (arbitrary `ring_capacity >= window_size`).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant constexpr uint SWA_FLAG_ROUND_BF16 = 1u << 0;
constant constexpr uint SWA_FLAG_USE_DEPTHS = 1u << 1;

constant constexpr uint SWA_MAX_HEAD_DIM = 256u;
constant constexpr uint SWA_MAX_TREE_TOKENS = 16u;
constant constexpr uint SWA_ATTN_SG = 8u;
constant constexpr float SWA_LOG2E = 1.44269504088896340736f;

struct SwaRingKvPrepParams {
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint tokens;
    uint k_src_row_stride;
    uint v_src_row_stride;
    uint start_pos;
    uint ring_capacity;
    float eps;
    float k_scale;
    float rope_theta;
    uint flags;
};

struct SwaRingCompactTreeParams {
    uint num_kv_heads;
    uint head_dim;
    uint base_len;
    uint ring_capacity;
    uint kept_count;
    uint reserved0;
    uint reserved1;
    uint reserved2;
    uint kept_indices[16];
};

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

inline ushort swa_f32_to_bf16_rne(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

inline float swa_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float swa_round_bf16_f32(float value) {
    return swa_bf16_to_f32(swa_f32_to_bf16_rne(value));
}

template <typename RingT>
inline float swa_load_ring(device const RingT* ptr);

template <>
inline float swa_load_ring<float>(device const float* ptr) {
    return *ptr;
}

template <>
inline float swa_load_ring<ushort>(device const ushort* ptr) {
    return swa_bf16_to_f32(*ptr);
}

template <typename RingT>
inline float4 swa_load_ring4(device const RingT* ptr);

template <>
inline float4 swa_load_ring4<float>(device const float* ptr) {
    return *reinterpret_cast<device const float4*>(ptr);
}

template <>
inline float4 swa_load_ring4<ushort>(device const ushort* ptr) {
    ushort4 raw = *reinterpret_cast<device const ushort4*>(ptr);
    return float4(
        swa_bf16_to_f32(raw.x),
        swa_bf16_to_f32(raw.y),
        swa_bf16_to_f32(raw.z),
        swa_bf16_to_f32(raw.w));
}

template <typename RingT>
inline void swa_store_ring(device RingT* ptr, float value);

template <>
inline void swa_store_ring<float>(device float* ptr, float value) {
    *ptr = value;
}

template <>
inline void swa_store_ring<ushort>(device ushort* ptr, float value) {
    *ptr = swa_f32_to_bf16_rne(value);
}

inline float swa_rope_elem(threadgroup const float* sh,
                           uint d,
                           uint rotary_dim,
                           float pos,
                           float rope_theta) {
    uint rot_half = rotary_dim >> 1u;
    if (d < rot_half) {
        float freq = pos * precise::pow(rope_theta, -2.0f * float(d) / float(rotary_dim));
        float c = precise::cos(freq);
        float s = precise::sin(freq);
        return sh[d] * c - sh[d + rot_half] * s;
    }
    if (d < rotary_dim) {
        uint pair = d - rot_half;
        float freq = pos * precise::pow(rope_theta, -2.0f * float(pair) / float(rotary_dim));
        float c = precise::cos(freq);
        float s = precise::sin(freq);
        return sh[pair] * s + sh[d] * c;
    }
    return sh[d];
}

// ---------------------------------------------------------------------------
// 1. Fused K weightless RMSNorm + k_scale + optional BF16-round + RoPE & V
//    ring buffer write.
// ---------------------------------------------------------------------------

template <typename RingT>
inline void kv_rmsnorm_unit_scale_rope_ring_impl(device const float* k_src,
                                                 device const float* v_src,
                                                 device RingT* k_ring,
                                                 device RingT* v_ring,
                                                 device const uint* depths,
                                                 constant SwaRingKvPrepParams& p,
                                                 threadgroup float* sh,
                                                 uint2 group,
                                                 uint lane) {
    uint h = group.x;
    uint t = group.y;
    if (h >= p.num_kv_heads || t >= p.tokens || p.head_dim == 0u || p.head_dim > SWA_MAX_HEAD_DIM
        || p.ring_capacity == 0u) {
        return;
    }
    bool round_bf16 = (p.flags & SWA_FLAG_ROUND_BF16) != 0u;
    uint angle_pos = ((p.flags & SWA_FLAG_USE_DEPTHS) != 0u)
        ? (p.start_pos + depths[t])
        : (p.start_pos + t);

    device const float* k_row = k_src + ulong(t) * ulong(p.k_src_row_stride) + ulong(h) * ulong(p.head_dim);
    device const float* v_row = v_src + ulong(t) * ulong(p.v_src_row_stride) + ulong(h) * ulong(p.head_dim);

    float local_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float kv = k_row[d];
        local_sq += kv * kv;
    }
    float total_sq = simd_sum(local_sq);
    float inv = rsqrt(total_sq / float(p.head_dim) + p.eps) * p.k_scale;

    for (uint d = lane; d < p.head_dim; d += 32u) {
        float kv = k_row[d] * inv;
        if (round_bf16) {
            kv = swa_round_bf16_f32(kv);
        }
        sh[d] = kv;
    }
    if (p.rotary_dim != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint slot = (p.start_pos + t) % p.ring_capacity;
    ulong dst_off = (ulong(slot) * ulong(p.num_kv_heads) + ulong(h)) * ulong(p.head_dim);
    device RingT* k_dst = k_ring + dst_off;
    device RingT* v_dst = v_ring + dst_off;

    for (uint d = lane; d < p.head_dim; d += 32u) {
        float out_k = (p.rotary_dim == 0u)
            ? sh[d]
            : swa_rope_elem(sh, d, p.rotary_dim, float(angle_pos), p.rope_theta);
        swa_store_ring<RingT>(k_dst + d, out_k);
        swa_store_ring<RingT>(v_dst + d, v_row[d]);
    }
}

kernel void kv_rmsnorm_unit_scale_rope_ring_f32(device const float* k_src [[buffer(0)]],
                                                device const float* v_src [[buffer(1)]],
                                                device float* k_ring [[buffer(2)]],
                                                device float* v_ring [[buffer(3)]],
                                                device const uint* depths [[buffer(4)]],
                                                constant SwaRingKvPrepParams& p [[buffer(5)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[SWA_MAX_HEAD_DIM];
    kv_rmsnorm_unit_scale_rope_ring_impl<float>(k_src, v_src, k_ring, v_ring, depths, p, sh, group, lane);
}

kernel void kv_rmsnorm_unit_scale_rope_ring_bf16(device const float* k_src [[buffer(0)]],
                                                 device const float* v_src [[buffer(1)]],
                                                 device ushort* k_ring [[buffer(2)]],
                                                 device ushort* v_ring [[buffer(3)]],
                                                 device const uint* depths [[buffer(4)]],
                                                 constant SwaRingKvPrepParams& p [[buffer(5)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[SWA_MAX_HEAD_DIM];
    kv_rmsnorm_unit_scale_rope_ring_impl<ushort>(k_src, v_src, k_ring, v_ring, depths, p, sh, group, lane);
}

// ---------------------------------------------------------------------------
// 2. Hazard-free in-place speculative tree compaction across ring wraparound
// ---------------------------------------------------------------------------

template <typename RingT>
inline void kv_compact_tree_ring_impl(device RingT* k_ring,
                                      device RingT* v_ring,
                                      constant SwaRingCompactTreeParams& p,
                                      threadgroup RingT* stage,
                                      uint kv_head,
                                      uint tid,
                                      uint tg_size) {
    if (kv_head >= p.num_kv_heads || p.kept_count == 0u || p.kept_count > SWA_MAX_TREE_TOKENS
        || p.head_dim == 0u || p.head_dim > SWA_MAX_HEAD_DIM || p.ring_capacity == 0u) {
        return;
    }
    // Stage all `kept_count <= 16` accepted K slots before overwriting (and then
    // V slots), avoiding dynamic thread-local array spills while guaranteeing
    // zero read-after-write hazards across ring wraparound.
    uint stride = p.num_kv_heads * p.head_dim;

    for (uint i = 0u; i < p.kept_count; ++i) {
        uint src_slot = (p.base_len + p.kept_indices[i]) % p.ring_capacity;
        ulong src_off = ulong(src_slot) * ulong(stride) + ulong(kv_head) * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            stage[i * p.head_dim + d] = k_ring[src_off + d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < p.kept_count; ++i) {
        uint dst_slot = (p.base_len + i) % p.ring_capacity;
        ulong dst_off = ulong(dst_slot) * ulong(stride) + ulong(kv_head) * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            k_ring[dst_off + d] = stage[i * p.head_dim + d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < p.kept_count; ++i) {
        uint src_slot = (p.base_len + p.kept_indices[i]) % p.ring_capacity;
        ulong src_off = ulong(src_slot) * ulong(stride) + ulong(kv_head) * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            stage[i * p.head_dim + d] = v_ring[src_off + d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < p.kept_count; ++i) {
        uint dst_slot = (p.base_len + i) % p.ring_capacity;
        ulong dst_off = ulong(dst_slot) * ulong(stride) + ulong(kv_head) * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            v_ring[dst_off + d] = stage[i * p.head_dim + d];
        }
    }
}

kernel void kv_compact_tree_ring_f32(device float* k_ring [[buffer(0)]],
                                     device float* v_ring [[buffer(1)]],
                                     constant SwaRingCompactTreeParams& p [[buffer(2)]],
                                     uint kv_head [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]],
                                     uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float stage[SWA_MAX_TREE_TOKENS * SWA_MAX_HEAD_DIM];
    kv_compact_tree_ring_impl<float>(k_ring, v_ring, p, stage, kv_head, tid, tg_size);
}

kernel void kv_compact_tree_ring_bf16(device ushort* k_ring [[buffer(0)]],
                                      device ushort* v_ring [[buffer(1)]],
                                      constant SwaRingCompactTreeParams& p [[buffer(2)]],
                                      uint kv_head [[threadgroup_position_in_grid]],
                                      uint tid [[thread_position_in_threadgroup]],
                                      uint tg_size [[threads_per_threadgroup]]) {
    threadgroup ushort stage[SWA_MAX_TREE_TOKENS * SWA_MAX_HEAD_DIM];
    kv_compact_tree_ring_impl<ushort>(k_ring, v_ring, p, stage, kv_head, tid, tg_size);
}

// ---------------------------------------------------------------------------
// 3. 8-simdgroup Split-K online-softmax causal SWA ring attention (decode /
//    small-M), with optional fused `sigmoid(gate)`.
// ---------------------------------------------------------------------------

template <typename RingT>
inline void swa_ring_attn_step_hd128(device const RingT* k_ring,
                                     device const RingT* v_ring,
                                     uint slot,
                                     uint kv_head,
                                     uint num_kv_heads,
                                     uint lane,
                                     float4 qv,
                                     float score_scale,
                                     thread float& running_max,
                                     thread float& running_sum,
                                     thread float4& acc) {
    ulong base = (ulong(slot) * ulong(num_kv_heads) + ulong(kv_head)) * 128ul + ulong(lane * 4u);
    float4 kv = swa_load_ring4<RingT>(k_ring + base);
    float4 vv = swa_load_ring4<RingT>(v_ring + base);
    float score = simd_sum(dot(qv, kv)) * score_scale;
    if (score > running_max) {
        float rescale = (running_max == -INFINITY) ? 0.0f : fast::exp2(running_max - score);
        acc = acc * rescale + vv;
        running_sum = running_sum * rescale + 1.0f;
        running_max = score;
    } else {
        float w = fast::exp2(score - running_max);
        acc = acc + vv * w;
        running_sum += w;
    }
}

template <typename RingT>
inline void swa_ring_attn_impl(device const float* q,
                               device const RingT* k_ring,
                               device const RingT* v_ring,
                               device const float* gate,
                               device float* out,
                               constant SwaRingAttnParams& p,
                               threadgroup float* sg_max,
                               threadgroup float* sg_sum,
                               threadgroup float* sg_acc,
                               uint2 group,
                               uint tid) {
    uint qh = group.x;
    uint qi = group.y;
    if (qh >= p.num_q_heads || qi >= p.tokens || p.num_kv_heads == 0u
        || p.window_size == 0u || p.ring_capacity < p.window_size || p.head_dim == 0u
        || p.head_dim > SWA_MAX_HEAD_DIM) {
        return;
    }
    uint heads_per_kv = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / heads_per_kv;
    uint q_pos = p.start_pos + qi;
    uint min_k_pos = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float score_scale = p.scale * SWA_LOG2E;

    device const float* q_row = q + ulong(qi) * ulong(p.q_row_stride) + ulong(qh) * ulong(p.head_dim);
    device float* o_row = out + ulong(qi) * ulong(p.out_row_stride) + ulong(qh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        float4 qv = *reinterpret_cast<device const float4*>(q_row + lane * 4u);
        float running_max = -INFINITY;
        float running_sum = 0.0f;
        float4 acc = float4(0.0f);

        for (uint k_pos = min_k_pos + sg; k_pos <= q_pos; k_pos += SWA_ATTN_SG) {
            uint slot = k_pos % p.ring_capacity;
            swa_ring_attn_step_hd128<RingT>(
                k_ring, v_ring, slot, kvh, p.num_kv_heads, lane, qv,
                score_scale, running_max, running_sum, acc);
        }

        if (lane == 0u) {
            sg_max[sg] = running_max;
            sg_sum[sg] = running_sum;
        }
        *reinterpret_cast<threadgroup float4*>(&sg_acc[sg * 128u + lane * 4u]) = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float g_max = -INFINITY;
            for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                if (sg_sum[s] > 0.0f) {
                    g_max = max(g_max, sg_max[s]);
                }
            }
            float4 final_acc = float4(0.0f);
            float denom = 0.0f;
            if (isfinite(g_max)) {
                for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                    if (sg_sum[s] > 0.0f) {
                        float w = fast::exp2(sg_max[s] - g_max);
                        final_acc += *reinterpret_cast<threadgroup float4*>(&sg_acc[s * 128u + lane * 4u]) * w;
                        denom += sg_sum[s] * w;
                    }
                }
            }
            float4 result = (denom > 0.0f) ? (final_acc * (1.0f / denom)) : float4(0.0f);
            if (p.has_gate != 0u) {
                device const float4* g_row4 = reinterpret_cast<device const float4*>(
                    gate + ulong(qi) * ulong(p.gate_row_stride) + ulong(qh) * 128ul);
                float4 gv = g_row4[lane];
                result = result / (float4(1.0f) + exp(-gv));
            }
            *reinterpret_cast<device float4*>(o_row + lane * 4u) = result;
        }
        return;
    }

    // Generic fallback for arbitrary head_dim <= 256 (uses threadgroup accumulator
    // to avoid dynamic thread-local array stack spills).
    threadgroup float* my_acc = &sg_acc[sg * SWA_MAX_HEAD_DIM];
    for (uint d = lane; d < p.head_dim; d += 32u) {
        my_acc[d] = 0.0f;
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint k_pos = min_k_pos + sg; k_pos <= q_pos; k_pos += SWA_ATTN_SG) {
        uint slot = k_pos % p.ring_capacity;
        ulong base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float partial = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            partial += q_row[d] * swa_load_ring<RingT>(k_ring + base + d);
        }
        float score = simd_sum(partial) * score_scale;
        if (score > running_max) {
            float rescale = (running_max == -INFINITY) ? 0.0f : fast::exp2(running_max - score);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                my_acc[d] = my_acc[d] * rescale + swa_load_ring<RingT>(v_ring + base + d);
            }
            running_sum = running_sum * rescale + 1.0f;
            running_max = score;
        } else {
            float w = fast::exp2(score - running_max);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                my_acc[d] += swa_load_ring<RingT>(v_ring + base + d) * w;
            }
            running_sum += w;
        }
    }
    if (lane == 0u) {
        sg_max[sg] = running_max;
        sg_sum[sg] = running_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = -INFINITY;
        for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
            if (sg_sum[s] > 0.0f) {
                g_max = max(g_max, sg_max[s]);
            }
        }
        float denom = 0.0f;
        if (isfinite(g_max)) {
            for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                if (sg_sum[s] > 0.0f) {
                    denom += sg_sum[s] * fast::exp2(sg_max[s] - g_max);
                }
            }
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float sum = 0.0f;
            if (isfinite(g_max)) {
                for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                    if (sg_sum[s] > 0.0f) {
                        sum += sg_acc[s * SWA_MAX_HEAD_DIM + d] * fast::exp2(sg_max[s] - g_max);
                    }
                }
            }
            float val = sum * inv_denom;
            if (p.has_gate != 0u) {
                float gv = gate[ulong(qi) * ulong(p.gate_row_stride) + ulong(qh) * ulong(p.head_dim) + d];
                val = val / (1.0f + exp(-gv));
            }
            o_row[d] = val;
        }
    }
}

kernel void swa_ring_attn_f32(device const float* q [[buffer(0)]],
                              device const float* k_ring [[buffer(1)]],
                              device const float* v_ring [[buffer(2)]],
                              device const float* gate [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant SwaRingAttnParams& p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg_max[SWA_ATTN_SG];
    threadgroup float sg_sum[SWA_ATTN_SG];
    threadgroup float sg_acc[SWA_ATTN_SG * SWA_MAX_HEAD_DIM];
    swa_ring_attn_impl<float>(q, k_ring, v_ring, gate, out, p, sg_max, sg_sum, sg_acc, group, tid);
}

kernel void swa_ring_attn_bf16(device const float* q [[buffer(0)]],
                               device const ushort* k_ring [[buffer(1)]],
                               device const ushort* v_ring [[buffer(2)]],
                               device const float* gate [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               constant SwaRingAttnParams& p [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg_max[SWA_ATTN_SG];
    threadgroup float sg_sum[SWA_ATTN_SG];
    threadgroup float sg_acc[SWA_ATTN_SG * SWA_MAX_HEAD_DIM];
    swa_ring_attn_impl<ushort>(q, k_ring, v_ring, gate, out, p, sg_max, sg_sum, sg_acc, group, tid);
}

// ---------------------------------------------------------------------------
// 4. 8-simdgroup Split-K speculative tree-masked SWA ring attention
// ---------------------------------------------------------------------------

template <typename RingT>
inline void swa_ring_attn_tree_impl(device const float* q,
                                    device const RingT* k_ring,
                                    device const RingT* v_ring,
                                    device const float* gate,
                                    device float* out,
                                    constant SwaRingTreeAttnParams& p,
                                    constant SwaRingTreeMasksParams& m,
                                    threadgroup float* sg_max,
                                    threadgroup float* sg_sum,
                                    threadgroup float* sg_acc,
                                    uint2 group,
                                    uint tid) {
    uint qh = group.x;
    uint qi = group.y;
    if (qh >= p.num_q_heads || qi >= p.tokens || p.tokens > SWA_MAX_TREE_TOKENS
        || p.num_kv_heads == 0u || p.window_size == 0u || p.ring_capacity < p.window_size
        || p.head_dim == 0u || p.head_dim > SWA_MAX_HEAD_DIM) {
        return;
    }
    uint heads_per_kv = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / heads_per_kv;
    uint q_depth = p.start_pos + m.depths[qi];
    uint min_k_pos = (q_depth + 1u > p.window_size) ? (q_depth + 1u - p.window_size) : 0u;
    uint prefix_lo = min(p.start_pos, min_k_pos);
    uint anc_mask = m.anc_masks[qi];
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float score_scale = p.scale * SWA_LOG2E;

    device const float* q_row = q + ulong(qi) * ulong(p.q_row_stride) + ulong(qh) * ulong(p.head_dim);
    device float* o_row = out + ulong(qi) * ulong(p.out_row_stride) + ulong(qh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        float4 qv = *reinterpret_cast<device const float4*>(q_row + lane * 4u);
        float running_max = -INFINITY;
        float running_sum = 0.0f;
        float4 acc = float4(0.0f);

        for (uint k_pos = prefix_lo + sg; k_pos < p.start_pos; k_pos += SWA_ATTN_SG) {
            uint slot = k_pos % p.ring_capacity;
            swa_ring_attn_step_hd128<RingT>(
                k_ring, v_ring, slot, kvh, p.num_kv_heads, lane, qv,
                score_scale, running_max, running_sum, acc);
        }
        for (uint j = sg; j < p.tokens; j += SWA_ATTN_SG) {
            uint cand_depth = p.start_pos + m.depths[j];
            if (((anc_mask >> j) & 1u) != 0u && cand_depth >= min_k_pos) {
                uint slot = (p.start_pos + j) % p.ring_capacity;
                swa_ring_attn_step_hd128<RingT>(
                    k_ring, v_ring, slot, kvh, p.num_kv_heads, lane, qv,
                    score_scale, running_max, running_sum, acc);
            }
        }

        if (lane == 0u) {
            sg_max[sg] = running_max;
            sg_sum[sg] = running_sum;
        }
        *reinterpret_cast<threadgroup float4*>(&sg_acc[sg * 128u + lane * 4u]) = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float g_max = -INFINITY;
            for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                if (sg_sum[s] > 0.0f) {
                    g_max = max(g_max, sg_max[s]);
                }
            }
            float4 final_acc = float4(0.0f);
            float denom = 0.0f;
            if (isfinite(g_max)) {
                for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                    if (sg_sum[s] > 0.0f) {
                        float w = fast::exp2(sg_max[s] - g_max);
                        final_acc += *reinterpret_cast<threadgroup float4*>(&sg_acc[s * 128u + lane * 4u]) * w;
                        denom += sg_sum[s] * w;
                    }
                }
            }
            float4 result = (denom > 0.0f) ? (final_acc * (1.0f / denom)) : float4(0.0f);
            if (p.has_gate != 0u) {
                device const float4* g_row4 = reinterpret_cast<device const float4*>(
                    gate + ulong(qi) * ulong(p.gate_row_stride) + ulong(qh) * 128ul);
                float4 gv = g_row4[lane];
                result = result / (float4(1.0f) + exp(-gv));
            }
            *reinterpret_cast<device float4*>(o_row + lane * 4u) = result;
        }
        return;
    }

    threadgroup float* my_acc = &sg_acc[sg * SWA_MAX_HEAD_DIM];
    for (uint d = lane; d < p.head_dim; d += 32u) {
        my_acc[d] = 0.0f;
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint k_pos = prefix_lo + sg; k_pos < p.start_pos; k_pos += SWA_ATTN_SG) {
        uint slot = k_pos % p.ring_capacity;
        ulong base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float partial = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            partial += q_row[d] * swa_load_ring<RingT>(k_ring + base + d);
        }
        float score = simd_sum(partial) * score_scale;
        if (score > running_max) {
            float rescale = (running_max == -INFINITY) ? 0.0f : fast::exp2(running_max - score);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                my_acc[d] = my_acc[d] * rescale + swa_load_ring<RingT>(v_ring + base + d);
            }
            running_sum = running_sum * rescale + 1.0f;
            running_max = score;
        } else {
            float w = fast::exp2(score - running_max);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                my_acc[d] += swa_load_ring<RingT>(v_ring + base + d) * w;
            }
            running_sum += w;
        }
    }
    for (uint j = sg; j < p.tokens; j += SWA_ATTN_SG) {
        uint cand_depth = p.start_pos + m.depths[j];
        if (((anc_mask >> j) & 1u) != 0u && cand_depth >= min_k_pos) {
            uint slot = (p.start_pos + j) % p.ring_capacity;
            ulong base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
            float partial = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                partial += q_row[d] * swa_load_ring<RingT>(k_ring + base + d);
            }
            float score = simd_sum(partial) * score_scale;
            if (score > running_max) {
                float rescale = (running_max == -INFINITY) ? 0.0f : fast::exp2(running_max - score);
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    my_acc[d] = my_acc[d] * rescale + swa_load_ring<RingT>(v_ring + base + d);
                }
                running_sum = running_sum * rescale + 1.0f;
                running_max = score;
            } else {
                float w = fast::exp2(score - running_max);
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    my_acc[d] += swa_load_ring<RingT>(v_ring + base + d) * w;
                }
                running_sum += w;
            }
        }
    }
    if (lane == 0u) {
        sg_max[sg] = running_max;
        sg_sum[sg] = running_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = -INFINITY;
        for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
            if (sg_sum[s] > 0.0f) {
                g_max = max(g_max, sg_max[s]);
            }
        }
        float denom = 0.0f;
        if (isfinite(g_max)) {
            for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                if (sg_sum[s] > 0.0f) {
                    denom += sg_sum[s] * fast::exp2(sg_max[s] - g_max);
                }
            }
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float sum = 0.0f;
            if (isfinite(g_max)) {
                for (uint s = 0u; s < SWA_ATTN_SG; ++s) {
                    if (sg_sum[s] > 0.0f) {
                        sum += sg_acc[s * SWA_MAX_HEAD_DIM + d] * fast::exp2(sg_max[s] - g_max);
                    }
                }
            }
            float val = sum * inv_denom;
            if (p.has_gate != 0u) {
                float gv = gate[ulong(qi) * ulong(p.gate_row_stride) + ulong(qh) * ulong(p.head_dim) + d];
                val = val / (1.0f + exp(-gv));
            }
            o_row[d] = val;
        }
    }
}

kernel void swa_ring_attn_tree_f32(device const float* q [[buffer(0)]],
                                   device const float* k_ring [[buffer(1)]],
                                   device const float* v_ring [[buffer(2)]],
                                   device const float* gate [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   constant SwaRingTreeAttnParams& p [[buffer(5)]],
                                   constant SwaRingTreeMasksParams& m [[buffer(6)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg_max[SWA_ATTN_SG];
    threadgroup float sg_sum[SWA_ATTN_SG];
    threadgroup float sg_acc[SWA_ATTN_SG * SWA_MAX_HEAD_DIM];
    swa_ring_attn_tree_impl<float>(q, k_ring, v_ring, gate, out, p, m, sg_max, sg_sum, sg_acc, group, tid);
}

kernel void swa_ring_attn_tree_bf16(device const float* q [[buffer(0)]],
                                    device const ushort* k_ring [[buffer(1)]],
                                    device const ushort* v_ring [[buffer(2)]],
                                    device const float* gate [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant SwaRingTreeAttnParams& p [[buffer(5)]],
                                    constant SwaRingTreeMasksParams& m [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg_max[SWA_ATTN_SG];
    threadgroup float sg_sum[SWA_ATTN_SG];
    threadgroup float sg_acc[SWA_ATTN_SG * SWA_MAX_HEAD_DIM];
    swa_ring_attn_tree_impl<ushort>(q, k_ring, v_ring, gate, out, p, m, sg_max, sg_sum, sg_acc, group, tid);
}

// ---------------------------------------------------------------------------
// 5. Metal 3 simdgroup_half8x8 O(window_size) FlashAttention-2 prefill (HD=128)
//    BQ = 32, BK = 32, 4 simdgroups (128 threads), 20 KiB static TG SRAM.
// ---------------------------------------------------------------------------

union SwaMmaScoreProb {
    float scores[32u * 32u]; // 4,096 B
    half probs[32u * 32u];   // 2,048 B
};

struct SwaMmaTgMem {
    half q_s[32u * 128u];      // 8 KiB
    half kv_s[32u * 128u];     // 8 KiB
    SwaMmaScoreProb sp;        // 4 KiB
    float row_max[32u];
    float row_sum[32u];
    float row_rescale[32u];
    float o_tmp[4u * 64u];     // 1 KiB
};

template <typename RingT>
inline void swa_ring_attn_prefill_mma_hd128_impl(device const float* q,
                                                 device const RingT* k_ring,
                                                 device const RingT* v_ring,
                                                 device const float* gate,
                                                 device float* out,
                                                 constant SwaRingAttnParams& p,
                                                 threadgroup SwaMmaTgMem& tg,
                                                 uint2 group,
                                                 uint tid) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint HD = 128u;
    constexpr uint THREADS = 128u;
    constexpr uint D_TILES = HD / 8u; // 16
    constexpr uint K_TILES = BK / 8u; // 4

    uint q_block = group.x;
    uint qh = group.y;
    uint q_start = q_block * BQ;
    if (qh >= p.num_q_heads || q_start >= p.tokens || p.num_kv_heads == 0u
        || p.head_dim != HD || p.window_size == 0u || p.ring_capacity < p.window_size) {
        return;
    }

    uint heads_per_kv = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / heads_per_kv;
    uint q_valid = min(BQ, p.tokens - q_start);
    uint q_pos_first = p.start_pos + q_start;
    uint q_pos_last = p.start_pos + q_start + q_valid - 1u;
    uint block_k_lo = (q_pos_first + 1u > p.window_size) ? (q_pos_first + 1u - p.window_size) : 0u;
    uint block_k_hi = q_pos_last + 1u;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float score_scale = p.scale * SWA_LOG2E;

    threadgroup half* q_s = tg.q_s;
    threadgroup half* kv_s = tg.kv_s;
    threadgroup SwaMmaScoreProb& sp = tg.sp;
    threadgroup float* row_max = tg.row_max;
    threadgroup float* row_sum = tg.row_sum;
    threadgroup float* row_rescale = tg.row_rescale;
    threadgroup float* o_tmp = tg.o_tmp;

    if (tid < BQ) {
        row_max[tid] = -INFINITY;
        row_sum[tid] = 0.0f;
        row_rescale[tid] = 1.0f;
    }

    // Load Q [32, 128] once into threadgroup half staging.
    for (uint idx = tid; idx < BQ * HD; idx += THREADS) {
        uint r = idx / HD;
        uint d = idx % HD;
        if (r < q_valid) {
            float qv = q[ulong(q_start + r) * ulong(p.q_row_stride) + ulong(qh) * HD + d];
            q_s[idx] = half(clamp(qv, -65504.0f, 65504.0f));
        } else {
            q_s[idx] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> o_mat[D_TILES];
    for (uint dt = 0u; dt < D_TILES; ++dt) {
        o_mat[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    ulong kv_row_stride = ulong(p.num_kv_heads) * HD;
    for (uint k_base = block_k_lo; k_base < block_k_hi; k_base += BK) {
        uint tile_len = min(BK, block_k_hi - k_base);

        // Stage K [32, 128] (wrapping each row independently via `% ring_capacity`).
        for (uint idx = tid; idx < BK * HD; idx += THREADS) {
            uint r = idx / HD;
            uint d = idx % HD;
            if (r < tile_len) {
                uint slot = (k_base + r) % p.ring_capacity;
                float kv = swa_load_ring<RingT>(
                    k_ring + ulong(slot) * kv_row_stride + ulong(kvh) * HD + d);
                kv_s[idx] = half(clamp(kv, -65504.0f, 65504.0f));
            } else {
                kv_s[idx] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q_sg [8, 128] @ K^T [128, 32] -> [8, 32].
        simdgroup_matrix<float, 8, 8> s_mat[K_TILES];
        for (uint kt = 0u; kt < K_TILES; ++kt) {
            s_mat[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dt = 0u; dt < D_TILES; ++dt) {
            simdgroup_matrix<half, 8, 8> qa;
            simdgroup_load(qa, &q_s[(sg * 8u) * HD + dt * 8u], HD);
            for (uint kt = 0u; kt < K_TILES; ++kt) {
                simdgroup_matrix<half, 8, 8> kb;
                simdgroup_load(kb, &kv_s[(kt * 8u) * HD + dt * 8u], HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[kt], qa, kb, s_mat[kt]);
            }
        }
        for (uint kt = 0u; kt < K_TILES; ++kt) {
            simdgroup_store(s_mat[kt], &sp.scores[(sg * 8u) * BK + kt * 8u], BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the 32 keys (4 lanes per query row within each SG).
        uint row_in_sg = lane >> 2u;
        uint col_group = lane & 3u;
        uint qr = sg * 8u + row_in_sg;
        uint q_pos = p.start_pos + q_start + qr;
        uint min_k = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
        bool q_is_valid = (qr < q_valid);

        float vals[8];
        float local_max = -INFINITY;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = col_group * 8u + j;
            uint k_pos = k_base + col;
            bool allow = q_is_valid && (col < tile_len) && (k_pos >= min_k) && (k_pos <= q_pos);
            float v = allow ? (sp.scores[qr * BK + col] * score_scale) : -INFINITY;
            vals[j] = v;
            local_max = max(local_max, v);
        }
        local_max = max(local_max, simd_shuffle_xor(local_max, 1u));
        local_max = max(local_max, simd_shuffle_xor(local_max, 2u));

        float prev_max = row_max[qr];
        float next_max = max(prev_max, local_max);
        float rescale = (prev_max == -INFINITY || !isfinite(next_max))
            ? 0.0f
            : fast::exp2(prev_max - next_max);
        float local_sum = 0.0f;
        float exps[8];
        for (uint j = 0u; j < 8u; ++j) {
            float e = (vals[j] == -INFINITY || !isfinite(next_max))
                ? 0.0f
                : fast::exp2(vals[j] - next_max);
            exps[j] = e;
            local_sum += e;
        }
        local_sum += simd_shuffle_xor(local_sum, 1u);
        local_sum += simd_shuffle_xor(local_sum, 2u);
        if (col_group == 0u) {
            row_max[qr] = next_max;
            row_sum[qr] = row_sum[qr] * rescale + local_sum;
            row_rescale[qr] = rescale;
        }
        // Barrier before overwriting `sp.scores` union with `sp.probs`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 8u; ++j) {
            sp.probs[qr * BK + col_group * 8u + j] = half(exps[j]);
        }

        // Stage V [32, 128] into `kv_s` (reusing K's buffer after `qk` barrier).
        for (uint idx = tid; idx < BK * HD; idx += THREADS) {
            uint r = idx / HD;
            uint d = idx % HD;
            if (r < tile_len) {
                uint slot = (k_base + r) % p.ring_capacity;
                float vv = swa_load_ring<RingT>(
                    v_ring + ulong(slot) * kv_row_stride + ulong(kvh) * HD + d);
                kv_s[idx] = half(clamp(vv, -65504.0f, 65504.0f));
            } else {
                kv_s[idx] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale O_sg [8, 128] via the shared 1 KiB per-SG tile.
        for (uint dt = 0u; dt < D_TILES; ++dt) {
            simdgroup_store(o_mat[dt], &o_tmp[sg * 64u], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint r_sub = e >> 3u;
                o_tmp[sg * 64u + e] *= row_rescale[sg * 8u + r_sub];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o_mat[dt], &o_tmp[sg * 64u], 8u);
            for (uint kt = 0u; kt < K_TILES; ++kt) {
                simdgroup_matrix<half, 8, 8> pm;
                simdgroup_matrix<half, 8, 8> vm;
                simdgroup_load(pm, &sp.probs[(sg * 8u) * BK + kt * 8u], BK);
                simdgroup_load(vm, &kv_s[(kt * 8u) * HD + dt * 8u], HD);
                simdgroup_multiply_accumulate(o_mat[dt], pm, vm, o_mat[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized O_sg [8, 128] with optional fused `sigmoid(gate)`.
    for (uint dt = 0u; dt < D_TILES; ++dt) {
        simdgroup_store(o_mat[dt], &o_tmp[sg * 64u], 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            uint r_sub = e >> 3u;
            uint c_sub = e & 7u;
            uint qr = sg * 8u + r_sub;
            if (qr < q_valid) {
                float denom = row_sum[qr];
                float val = (denom > 0.0f) ? (o_tmp[sg * 64u + e] / denom) : 0.0f;
                uint d = dt * 8u + c_sub;
                if (p.has_gate != 0u) {
                    float gv = gate[ulong(q_start + qr) * ulong(p.gate_row_stride) + ulong(qh) * HD + d];
                    val = val / (1.0f + exp(-gv));
                }
                out[ulong(q_start + qr) * ulong(p.out_row_stride) + ulong(qh) * HD + d] = val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void swa_ring_attn_prefill_mma_hd128_f32(device const float* q [[buffer(0)]],
                                                device const float* k_ring [[buffer(1)]],
                                                device const float* v_ring [[buffer(2)]],
                                                device const float* gate [[buffer(3)]],
                                                device float* out [[buffer(4)]],
                                                constant SwaRingAttnParams& p [[buffer(5)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SwaMmaTgMem tg;
    swa_ring_attn_prefill_mma_hd128_impl<float>(q, k_ring, v_ring, gate, out, p, tg, group, tid);
}

kernel void swa_ring_attn_prefill_mma_hd128_bf16(device const float* q [[buffer(0)]],
                                                 device const ushort* k_ring [[buffer(1)]],
                                                 device const ushort* v_ring [[buffer(2)]],
                                                 device const float* gate [[buffer(3)]],
                                                 device float* out [[buffer(4)]],
                                                 constant SwaRingAttnParams& p [[buffer(5)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SwaMmaTgMem tg;
    swa_ring_attn_prefill_mma_hd128_impl<ushort>(q, k_ring, v_ring, gate, out, p, tg, group, tid);
}
