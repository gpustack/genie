// Model-agnostic weightless FP32 RMSNorm, sandwich post-norm residual-add +
// fused next pre-norm, weightless per-head Q/K RMSNorm + scalar scale +
// NeoX RoPE/NoPE (including paged KvPagePool K writes), and scaled logit
// softcapping kernels (Metal 3.1 universal).

#include <metal_stdlib>

using namespace metal;

constant constexpr uint QK_UNIT_NORM_FLAG_ROUND_BF16 = 1u << 0;
constant constexpr uint QK_UNIT_NORM_FLAG_USE_DEPTHS = 1u << 1;

constant constexpr uint NK_KV_FMT_FP32 = 0u;
constant constexpr uint NK_KV_FMT_BF16 = 1u;
constant constexpr uint NK_KV_FMT_INT8 = 2u;

constant constexpr uint NK_MAX_HEAD_DIM = 256u;

struct RmsNormUnitParams {
    uint width;
    uint rows;
    float eps;
    float scale;
};

struct RmsNormPostAddParams {
    uint width;
    uint rows;
    float post_eps;
    uint reserved;
};

struct RmsNormPostAddPrenormParams {
    uint width;
    uint rows;
    float post_eps;
    float pre_eps;
};

struct QkRmsNormUnitScaleRopeParams {
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    uint tokens;
    uint row_stride;
    uint pos_offset;
    float eps;
    float scale;
    float rope_theta;
    uint flags;
};

struct PagedKRmsNormUnitScaleRopeParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint tokens;
    uint src_row_stride;
    uint start_pos;
    uint page_size;
    float eps;
    float scale;
    float rope_theta;
    uint flags;
    uint reserved;
};

struct LogitScaleSoftcapParams {
    uint count;
    float scale;
    float softcap;
    uint reserved;
};

inline ushort nk_f32_to_bf16_rne(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

inline float nk_round_bf16_f32(float value) {
    return as_type<float>(uint(nk_f32_to_bf16_rne(value)) << 16);
}

inline float nk_tg_sum(float local_sum,
                       threadgroup float* sg_scratch,
                       uint tid,
                       uint tg_size) {
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint num_sg = tg_size >> 5u;
    float s = simd_sum(local_sum);
    if (lane == 0u) {
        sg_scratch[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        float v = (lane < num_sg) ? sg_scratch[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) {
            sg_scratch[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_scratch[0];
}

// ---------------------------------------------------------------------------
// 1. Weightless FP32 RMSNorm with scalar output multiplier
// ---------------------------------------------------------------------------

kernel void rmsnorm_unit_f32(device const float* src [[buffer(0)]],
                             device float* dst [[buffer(1)]],
                             constant RmsNormUnitParams& p [[buffer(2)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows || p.width == 0u) {
        return;
    }
    threadgroup float sg_sq[32];
    device const float* row_src = src + ulong(row) * ulong(p.width);
    device float* row_dst = dst + ulong(row) * ulong(p.width);
    bool use_vec4 = ((p.width & 3u) == 0u)
        && (((reinterpret_cast<ulong>(row_src) | reinterpret_cast<ulong>(row_dst)) & 15ul) == 0ul);

    float local_sq = 0.0f;
    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(row_src);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            float4 v = src4[c4];
            local_sq += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            float v = row_src[c];
            local_sq += v * v;
        }
    }

    float total_sq = nk_tg_sum(local_sq, sg_sq, tid, tg_size);
    float inv = rsqrt(total_sq / float(p.width) + p.eps) * p.scale;

    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(row_src);
        device float4* dst4 = reinterpret_cast<device float4*>(row_dst);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            dst4[c4] = src4[c4] * inv;
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            row_dst[c] = row_src[c] * inv;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Sandwich post-norm + FP32 in-place residual add
// ---------------------------------------------------------------------------

kernel void rmsnorm_post_add_f32(device float* residual_x [[buffer(0)]],
                                 device const float* sub_out [[buffer(1)]],
                                 device const float* post_weight [[buffer(2)]],
                                 constant RmsNormPostAddParams& p [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows || p.width == 0u) {
        return;
    }
    threadgroup float sg_sq[32];
    device float* x_row = residual_x + ulong(row) * ulong(p.width);
    device const float* s_row = sub_out + ulong(row) * ulong(p.width);
    bool use_vec4 = ((p.width & 3u) == 0u)
        && (((reinterpret_cast<ulong>(x_row) | reinterpret_cast<ulong>(s_row)
              | reinterpret_cast<ulong>(post_weight)) & 15ul) == 0ul);

    float local_sq = 0.0f;
    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device const float4* s4 = reinterpret_cast<device const float4*>(s_row);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            float4 v = s4[c4];
            local_sq += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            float v = s_row[c];
            local_sq += v * v;
        }
    }

    float total_sq = nk_tg_sum(local_sq, sg_sq, tid, tg_size);
    float inv_post = rsqrt(total_sq / float(p.width) + p.post_eps);

    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device float4* x4 = reinterpret_cast<device float4*>(x_row);
        device const float4* s4 = reinterpret_cast<device const float4*>(s_row);
        device const float4* w4 = reinterpret_cast<device const float4*>(post_weight);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            x4[c4] = x4[c4] + (s4[c4] * inv_post) * w4[c4];
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            x_row[c] = x_row[c] + (s_row[c] * inv_post) * post_weight[c];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Sandwich post-norm + FP32 residual add + fused next pre-norm
// ---------------------------------------------------------------------------

kernel void rmsnorm_post_add_prenorm_f32(device float* residual_x [[buffer(0)]],
                                         device const float* sub_out [[buffer(1)]],
                                         device const float* post_weight [[buffer(2)]],
                                         device const float* pre_weight [[buffer(3)]],
                                         device float* next_norm_out [[buffer(4)]],
                                         constant RmsNormPostAddPrenormParams& p [[buffer(5)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_position_in_threadgroup]],
                                         uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows || p.width == 0u) {
        return;
    }
    // Distinct scratch arrays eliminate any WAR hazard between reductions.
    threadgroup float sg_post_sq[32];
    threadgroup float sg_pre_sq[32];

    device float* x_row = residual_x + ulong(row) * ulong(p.width);
    device const float* s_row = sub_out + ulong(row) * ulong(p.width);
    device float* o_row = next_norm_out + ulong(row) * ulong(p.width);
    bool use_vec4 = ((p.width & 3u) == 0u)
        && (((reinterpret_cast<ulong>(x_row) | reinterpret_cast<ulong>(s_row)
              | reinterpret_cast<ulong>(post_weight) | reinterpret_cast<ulong>(pre_weight)
              | reinterpret_cast<ulong>(o_row)) & 15ul) == 0ul);

    float local_post_sq = 0.0f;
    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device const float4* s4 = reinterpret_cast<device const float4*>(s_row);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            float4 v = s4[c4];
            local_post_sq += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            float v = s_row[c];
            local_post_sq += v * v;
        }
    }

    float total_post_sq = nk_tg_sum(local_post_sq, sg_post_sq, tid, tg_size);
    float inv_post = rsqrt(total_post_sq / float(p.width) + p.post_eps);

    float local_pre_sq = 0.0f;
    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device float4* x4 = reinterpret_cast<device float4*>(x_row);
        device const float4* s4 = reinterpret_cast<device const float4*>(s_row);
        device const float4* pw4 = reinterpret_cast<device const float4*>(post_weight);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            float4 xn = x4[c4] + (s4[c4] * inv_post) * pw4[c4];
            x4[c4] = xn;
            local_pre_sq += dot(xn, xn);
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            float xn = x_row[c] + (s_row[c] * inv_post) * post_weight[c];
            x_row[c] = xn;
            local_pre_sq += xn * xn;
        }
    }

    float total_pre_sq = nk_tg_sum(local_pre_sq, sg_pre_sq, tid, tg_size);
    float inv_pre = rsqrt(total_pre_sq / float(p.width) + p.pre_eps);

    if (use_vec4) {
        uint width4 = p.width >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const float4* nw4 = reinterpret_cast<device const float4*>(pre_weight);
        device float4* o4 = reinterpret_cast<device float4*>(o_row);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            o4[c4] = (x4[c4] * inv_pre) * nw4[c4];
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            o_row[c] = (x_row[c] * inv_pre) * pre_weight[c];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Weightless per-head FP32 Q/K RMSNorm + scalar scale + NeoX RoPE / NoPE
// ---------------------------------------------------------------------------

// Compute one lane's normalized, scaled, optionally BF16-rounded, and optionally
// NeoX-RoPE-rotated head vector in `sh[0..head_dim]` (32-lane simdgroup).
// Using 1 KiB of threadgroup scratch avoids dynamic thread-local array indexing
// (and stack `alloca` spills) while supporting every `head_dim % 32 == 0 <= 256`
// and every even `rotary_dim <= head_dim`.
inline float nk_norm_and_rope_lane(device const float* src,
                                   threadgroup float* sh,
                                   uint head_dim,
                                   uint rotary_dim,
                                   float pos,
                                   float eps,
                                   float scale,
                                   float rope_theta,
                                   bool round_bf16,
                                   uint lane) {
    float local_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float v = src[d];
        local_sq += v * v;
    }
    float total_sq = simd_sum(local_sq);
    float inv = rsqrt(total_sq / float(head_dim) + eps) * scale;
    float local_amax = 0.0f;

    for (uint d = lane; d < head_dim; d += 32u) {
        float v = src[d] * inv;
        if (round_bf16) {
            v = nk_round_bf16_f32(v);
        }
        sh[d] = v;
        if (rotary_dim == 0u) {
            local_amax = max(local_amax, fabs(v));
        }
    }
    if (rotary_dim == 0u) {
        return local_amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 0.0f;
}

inline float nk_rope_elem(threadgroup const float* sh,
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

kernel void qk_rmsnorm_unit_scale_rope_f32(device float* data [[buffer(0)]],
                                           device const uint* depths [[buffer(1)]],
                                           constant QkRmsNormUnitScaleRopeParams& p [[buffer(2)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    uint h = group.x;
    uint t = group.y;
    if (h >= p.num_heads || t >= p.tokens || p.head_dim == 0u || p.head_dim > NK_MAX_HEAD_DIM) {
        return;
    }
    threadgroup float sh[NK_MAX_HEAD_DIM];
    bool round_bf16 = (p.flags & QK_UNIT_NORM_FLAG_ROUND_BF16) != 0u;
    uint angle_pos = ((p.flags & QK_UNIT_NORM_FLAG_USE_DEPTHS) != 0u)
        ? (p.pos_offset + depths[t])
        : (p.pos_offset + t);

    device float* vec = data + ulong(t) * ulong(p.row_stride) + ulong(h) * ulong(p.head_dim);
    (void)nk_norm_and_rope_lane(
        vec, sh, p.head_dim, p.rotary_dim, float(angle_pos),
        p.eps, p.scale, p.rope_theta, round_bf16, lane);

    if (p.rotary_dim == 0u) {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            vec[d] = sh[d];
        }
        return;
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        vec[d] = nk_rope_elem(sh, d, p.rotary_dim, float(angle_pos), p.rope_theta);
    }
}

// ---------------------------------------------------------------------------
// 5. Weightless per-head FP32 K RMSNorm + scalar scale + NeoX RoPE/NoPE
//    writing directly into Genie's slot-major `KvPagePool`.
// ---------------------------------------------------------------------------

template <uint FMT>
inline ulong nk_kv_head_bytes(uint head_dim) {
    if (FMT == NK_KV_FMT_FP32) return ulong(head_dim) * 4ul;
    if (FMT == NK_KV_FMT_BF16) return ulong(head_dim) * 2ul;
    return ulong(head_dim);
}

template <uint FMT>
inline void k_rmsnorm_unit_scale_rope_paged_impl(
    device const float* k_src,
    device uchar* pool,
    device const uint* page_table,
    device const uint* depths,
    constant PagedKRmsNormUnitScaleRopeParams& p,
    threadgroup float* sh,
    uint2 group,
    uint lane) {
    uint h = group.x;
    uint t = group.y;
    if (h >= p.num_kv_heads || t >= p.tokens || p.head_dim == 0u || p.head_dim > NK_MAX_HEAD_DIM
        || p.page_size == 0u) {
        return;
    }
    bool round_bf16 = (p.flags & QK_UNIT_NORM_FLAG_ROUND_BF16) != 0u;
    uint angle_pos = ((p.flags & QK_UNIT_NORM_FLAG_USE_DEPTHS) != 0u)
        ? (p.start_pos + depths[t])
        : (p.start_pos + t);

    device const float* src = k_src + ulong(t) * ulong(p.src_row_stride) + ulong(h) * ulong(p.head_dim);
    float local_amax = nk_norm_and_rope_lane(
        src, sh, p.head_dim, p.rotary_dim, float(angle_pos),
        p.eps, p.scale, p.rope_theta, round_bf16, lane);

    uint logical_pos = p.start_pos + t;
    uint phys = page_table[logical_pos / p.page_size];
    uint in_page = logical_pos % p.page_size;
    ulong row_byte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
        + ulong(in_page * p.num_kv_heads + h) * nk_kv_head_bytes<FMT>(p.head_dim);

    if constexpr (FMT == NK_KV_FMT_INT8) {
        if (p.rotary_dim != 0u) {
            local_amax = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                float out_v = nk_rope_elem(sh, d, p.rotary_dim, float(angle_pos), p.rope_theta);
                local_amax = max(local_amax, fabs(out_v));
            }
        }
        float amax = simd_max(local_amax);
        float k_scale = max(amax, 1e-8f) / 127.0f;
        float inv_scale = 1.0f / k_scale;
        if (lane == 0u) {
            ulong scale_byte = ulong(phys) * p.slot_bytes + ulong(p.k_scale_offset)
                + ulong(in_page * p.num_kv_heads + h) * 4ul;
            *reinterpret_cast<device float*>(pool + scale_byte) = k_scale;
        }
        device char* dst = reinterpret_cast<device char*>(pool + row_byte);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float out_v = (p.rotary_dim == 0u)
                ? sh[d]
                : nk_rope_elem(sh, d, p.rotary_dim, float(angle_pos), p.rope_theta);
            dst[d] = char(clamp(rint(out_v * inv_scale), -127.0f, 127.0f));
        }
    } else if constexpr (FMT == NK_KV_FMT_BF16) {
        device ushort* dst = reinterpret_cast<device ushort*>(pool + row_byte);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float out_v = (p.rotary_dim == 0u)
                ? sh[d]
                : nk_rope_elem(sh, d, p.rotary_dim, float(angle_pos), p.rope_theta);
            dst[d] = nk_f32_to_bf16_rne(out_v);
        }
    } else {
        device float* dst = reinterpret_cast<device float*>(pool + row_byte);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float out_v = (p.rotary_dim == 0u)
                ? sh[d]
                : nk_rope_elem(sh, d, p.rotary_dim, float(angle_pos), p.rope_theta);
            dst[d] = out_v;
        }
    }
}

kernel void k_rmsnorm_unit_scale_rope_paged_f32(
    device const float* k_src [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device const uint* depths [[buffer(3)]],
    constant PagedKRmsNormUnitScaleRopeParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[NK_MAX_HEAD_DIM];
    k_rmsnorm_unit_scale_rope_paged_impl<NK_KV_FMT_FP32>(
        k_src, pool, page_table, depths, p, sh, group, lane);
}

kernel void k_rmsnorm_unit_scale_rope_paged_bf16(
    device const float* k_src [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device const uint* depths [[buffer(3)]],
    constant PagedKRmsNormUnitScaleRopeParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[NK_MAX_HEAD_DIM];
    k_rmsnorm_unit_scale_rope_paged_impl<NK_KV_FMT_BF16>(
        k_src, pool, page_table, depths, p, sh, group, lane);
}

kernel void k_rmsnorm_unit_scale_rope_paged_i8(
    device const float* k_src [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device const uint* depths [[buffer(3)]],
    constant PagedKRmsNormUnitScaleRopeParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[NK_MAX_HEAD_DIM];
    k_rmsnorm_unit_scale_rope_paged_impl<NK_KV_FMT_INT8>(
        k_src, pool, page_table, depths, p, sh, group, lane);
}

// ---------------------------------------------------------------------------
// 6. Output multiplier + final logit softcapping
// ---------------------------------------------------------------------------

kernel void logit_scale_softcap_f32(device const float* src [[buffer(0)]],
                                    device float* dst [[buffer(1)]],
                                    constant LogitScaleSoftcapParams& p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    float z = src[gid] * p.scale;
    dst[gid] = (p.softcap > 0.0f)
        ? p.softcap * precise::tanh(clamp(z / p.softcap, -15.0f, 15.0f))
        : z;
}

kernel void logit_scale_softcap_vec4_f32(device const float4* src [[buffer(0)]],
                                         device float4* dst [[buffer(1)]],
                                         constant LogitScaleSoftcapParams& p [[buffer(2)]],
                                         uint gid [[thread_position_in_grid]]) {
    uint count4 = p.count >> 2u;
    if (gid >= count4) {
        return;
    }
    float4 z = src[gid] * p.scale;
    if (p.softcap > 0.0f) {
        float inv_cap = 1.0f / p.softcap;
        float4 t = clamp(z * inv_cap, float4(-15.0f), float4(15.0f));
        dst[gid] = p.softcap * float4(
            precise::tanh(t.x),
            precise::tanh(t.y),
            precise::tanh(t.z),
            precise::tanh(t.w));
    } else {
        dst[gid] = z;
    }
}
