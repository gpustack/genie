// Model-agnostic weightless FP32 RMSNorm, sandwich post-norm residual-add +
// fused next pre-norm, weightless per-head Q/K RMSNorm + scalar scale +
// NeoX RoPE/NoPE (including paged KvPagePool K writes), and scaled logit
// softcapping kernels (Metal 3.1 universal).

#include <metal_stdlib>

using namespace metal;

constant constexpr uint QK_UNIT_NORM_FLAG_ROUND_BF16 = 1u << 0;
constant constexpr uint QK_UNIT_NORM_FLAG_USE_DEPTHS = 1u << 1;
constant constexpr uint QK_UNIT_NORM_FLAG_USE_POSITIONS = 1u << 2;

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

struct RmsNormPostAddPrenormF16Params {
    uint width;
    uint rows;
    uint padded_rows;
    float post_eps;
    float pre_eps;
    uint reserved;
};

struct RmsNormPostAddPrenormG64Params {
    uint width;
    uint rows;
    uint storage_rows;
    uint flags;
    float post_eps;
    float pre_eps;
    uint reserved0;
    uint reserved1;
};

struct MulSigmoidStridedParams {
    uint rows;
    uint cols;
    uint padded_rows;
    uint attn_row_stride;
    uint gate_row_stride;
    uint gate_col_offset;
    uint out_row_stride;
    uint reserved0;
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
// 3b. Sandwich post-norm + FP32 residual add + pre-norm FP16 / G64 epilogues
//     (exact FP32 reductions for both `post_eps` and `pre_eps`).
// ---------------------------------------------------------------------------

static inline void nk_mxu_quantize_g64_sub16(float4 xv,
                                             uint row,
                                             uint cols,
                                             uint storage_rows,
                                             uint g,
                                             ushort sub,
                                             device char* codes,
                                             device float2* scales) {
#pragma clang fp reassociate(off)
    uint non_finite = any((as_type<uint4>(xv) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
    float sum_x = (xv.x + xv.y) + (xv.z + xv.w);

    #pragma unroll
    for (ushort mask = 1u; mask <= 8u; mask <<= 1u) {
        m = max(m, simd_shuffle_xor(m, mask));
        sum_x += simd_shuffle_xor(sum_x, mask);
        non_finite |= simd_shuffle_xor(non_finite, mask);
    }

    const bool coded = (m > 0x1p-100f) && (non_finite == 0u);
    const float inv = coded ? (127.0f / m) : 0.0f;
    const int4 q = int4(clamp(rint(xv * inv), float4(-127.0f), float4(127.0f)));
    const uint ev = uint(uchar(char(q.x))) | (uint(uchar(char(q.z))) << 8u);
    const uint od = uint(uchar(char(q.y))) | (uint(uchar(char(q.w))) << 8u);
    const uint send = ((sub & 1u) == 0u) ? od : ev;
    const uint peer = simd_shuffle_xor(send, 1u);
    const uint packed_q = ((sub & 1u) == 0u) ? (ev | (peer << 16u)) : (peer | (od << 16u));
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u + uint(sub) * 4u);
    *reinterpret_cast<device uint*>(codes + base) = packed_q;

    if (sub == 0u) {
        const float s_x = coded ? (m * (1.0f / 127.0f)) : 0.0f;
        device uint2* dst = reinterpret_cast<device uint2*>(scales);
        dst[ulong(g) * ulong(storage_rows) + ulong(row)] =
            (non_finite == 0u)
                ? uint2(as_type<uint>(s_x), as_type<uint>(sum_x))
                : uint2(0x7fc00000u, 0x7fc00000u);
    }
}

static inline void nk_mxu_store_f16_g64_sub16(float4 xv,
                                              uint row,
                                              uint cols,
                                              uint storage_rows,
                                              uint g,
                                              ushort sub,
                                              device half* x_half,
                                              device float2* scales) {
    const half4 hv = half4(xv);
    const uint ev_bits = as_type<uint>(half2(hv.x, hv.z));
    const uint od_bits = as_type<uint>(half2(hv.y, hv.w));
    const uint peer_ev = simd_shuffle_xor(ev_bits, 1u);
    const uint peer_od = simd_shuffle_xor(od_bits, 1u);
    const bool is_hi = (sub & 1u) != 0u;
    const uint tile = uint(sub >> 2u);
    const uint pair = uint((sub >> 1u) & 1u);
    const uint2 packed4 = is_hi ? uint2(peer_od, od_bits) : uint2(ev_bits, peer_ev);
    const ulong dst = ulong(row) * ulong(cols)
        + ulong(g * 64u + tile * 16u + (is_hi ? 8u : 0u) + pair * 4u);
    *reinterpret_cast<device uint2*>(x_half + dst) = packed4;
    float s = float(hv.x) + float(hv.y) + float(hv.z) + float(hv.w);
    #pragma unroll
    for (ushort delta = 8u; delta > 0u; delta >>= 1u) {
        s += simd_shuffle_xor(s, delta);
    }
    if (sub == 0u) {
        scales[ulong(g) * ulong(storage_rows) + ulong(row)] = float2(1.0f, s);
    }
}

kernel void rmsnorm_post_add_prenorm_to_f16_f32(
    device float* residual_x [[buffer(0)]],
    device const float* sub_out [[buffer(1)]],
    device const float* post_weight [[buffer(2)]],
    device const float* pre_weight [[buffer(3)]],
    device half* normed_f16 [[buffer(4)]],
    constant RmsNormPostAddPrenormF16Params& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.padded_rows || p.width == 0u) {
        return;
    }
    device half* o_row = normed_f16 + ulong(row) * ulong(p.width);
    const bool half4_ok = ((p.width & 3u) == 0u) && ((reinterpret_cast<ulong>(o_row) & 7ul) == 0ul);
    if (row >= p.rows) {
        if (half4_ok) {
            const uint width4 = p.width >> 2u;
            device half4* o4 = reinterpret_cast<device half4*>(o_row);
            for (uint c4 = tid; c4 < width4; c4 += tg_size) {
                o4[c4] = half4(0.0h);
            }
        } else {
            for (uint c = tid; c < p.width; c += tg_size) {
                o_row[c] = half(0.0h);
            }
        }
        return;
    }

    threadgroup float sg_post_sq[32];
    threadgroup float sg_pre_sq[32];

    device float* x_row = residual_x + ulong(row) * ulong(p.width);
    device const float* s_row = sub_out + ulong(row) * ulong(p.width);
    const bool use_vec4 = half4_ok
        && (((reinterpret_cast<ulong>(x_row) | reinterpret_cast<ulong>(s_row)
              | reinterpret_cast<ulong>(post_weight) | reinterpret_cast<ulong>(pre_weight)) & 15ul) == 0ul);

    float local_post_sq = 0.0f;
    if (use_vec4) {
        const uint width4 = p.width >> 2u;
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
        const uint width4 = p.width >> 2u;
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
        const uint width4 = p.width >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const float4* nw4 = reinterpret_cast<device const float4*>(pre_weight);
        device half4* o4 = reinterpret_cast<device half4*>(o_row);
        for (uint c4 = tid; c4 < width4; c4 += tg_size) {
            float4 nv = (x4[c4] * inv_pre) * nw4[c4];
            o4[c4] = half4(clamp(nv, float4(-65504.0f), float4(65504.0f)));
        }
    } else {
        for (uint c = tid; c < p.width; c += tg_size) {
            float nv = (x_row[c] * inv_pre) * pre_weight[c];
            o_row[c] = half(clamp(nv, -65504.0f, 65504.0f));
        }
    }
}

// Dispatched as `(rows, 1, 256)` (`8` simdgroups, `16` sub-groups of `16` lanes per row).
// Matches `rmsnorm_to_i8_g64` bit-for-bit (`nk_mxu_quantize_g64_sub16`).
kernel void rmsnorm_post_add_prenorm_to_i8_g64(
    device float* residual_x [[buffer(0)]],
    device const float* sub_out [[buffer(1)]],
    device const float* post_weight [[buffer(2)]],
    device const float* pre_weight [[buffer(3)]],
    device char* codes [[buffer(4)]],
    device float2* scales [[buffer(5)]],
    device float* normed_out [[buffer(6)]],
    constant RmsNormPostAddPrenormG64Params& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows || p.width == 0u || (p.width & 63u) != 0u) {
        return;
    }
    threadgroup float sg_post_sq[32];
    threadgroup float sg_pre_sq[32];
    const bool write_normed = (p.flags & 1u) != 0u;

    device float* x_row = residual_x + ulong(row) * ulong(p.width);
    device const float* s_row = sub_out + ulong(row) * ulong(p.width);

    float local_post_sq = 0.0f;
    for (uint c = tid * 4u; c < p.width; c += 1024u) {
        const float4 v = *reinterpret_cast<device const float4*>(s_row + c);
        local_post_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_post_sq))));
    }
    const float total_post_sq = nk_tg_sum(local_post_sq, sg_post_sq, tid, 256u);
    const float inv_post = rsqrt(total_post_sq / float(p.width) + p.post_eps);

    float local_pre_sq = 0.0f;
    for (uint c = tid * 4u; c < p.width; c += 1024u) {
        const float4 xv = *reinterpret_cast<device const float4*>(x_row + c);
        const float4 sv = *reinterpret_cast<device const float4*>(s_row + c);
        const float4 pw = *reinterpret_cast<device const float4*>(post_weight + c);
        const float4 xn = xv + (sv * inv_post) * pw;
        *reinterpret_cast<device float4*>(x_row + c) = xn;
        local_pre_sq = fma(xn.x, xn.x, fma(xn.y, xn.y, fma(xn.z, xn.z, fma(xn.w, xn.w, local_pre_sq))));
    }
    const float total_pre_sq = nk_tg_sum(local_pre_sq, sg_pre_sq, tid, 256u);
    const float inv_pre = rsqrt(total_pre_sq / float(p.width) + p.pre_eps);

    const uint sub_group = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = p.width >> 6u;
    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 xn = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 nw = *reinterpret_cast<device const float4*>(pre_weight + col);
        const float4 nv = (xn * inv_pre) * nw;
        if (write_normed) {
            *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(p.width) + col) = nv;
        }
        nk_mxu_quantize_g64_sub16(nv, row, p.width, p.storage_rows, g, sub, codes, scales);
    }
}

// Dispatched as `(rows, 1, 256)` (`8` simdgroups, `16` sub-groups of `16` lanes per row).
// Matches `rmsnorm_to_f16_g64` bit-for-bit (`nk_mxu_store_f16_g64_sub16`).
kernel void rmsnorm_post_add_prenorm_to_f16_g64(
    device float* residual_x [[buffer(0)]],
    device const float* sub_out [[buffer(1)]],
    device const float* post_weight [[buffer(2)]],
    device const float* pre_weight [[buffer(3)]],
    device half* x_half [[buffer(4)]],
    device float2* scales [[buffer(5)]],
    device float* normed_out [[buffer(6)]],
    constant RmsNormPostAddPrenormG64Params& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows || p.width == 0u || (p.width & 63u) != 0u) {
        return;
    }
    threadgroup float sg_post_sq[32];
    threadgroup float sg_pre_sq[32];
    const bool write_normed = (p.flags & 1u) != 0u;

    device float* x_row = residual_x + ulong(row) * ulong(p.width);
    device const float* s_row = sub_out + ulong(row) * ulong(p.width);

    float local_post_sq = 0.0f;
    for (uint c = tid * 4u; c < p.width; c += 1024u) {
        const float4 v = *reinterpret_cast<device const float4*>(s_row + c);
        local_post_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_post_sq))));
    }
    const float total_post_sq = nk_tg_sum(local_post_sq, sg_post_sq, tid, 256u);
    const float inv_post = rsqrt(total_post_sq / float(p.width) + p.post_eps);

    float local_pre_sq = 0.0f;
    for (uint c = tid * 4u; c < p.width; c += 1024u) {
        const float4 xv = *reinterpret_cast<device const float4*>(x_row + c);
        const float4 sv = *reinterpret_cast<device const float4*>(s_row + c);
        const float4 pw = *reinterpret_cast<device const float4*>(post_weight + c);
        const float4 xn = xv + (sv * inv_post) * pw;
        *reinterpret_cast<device float4*>(x_row + c) = xn;
        local_pre_sq = fma(xn.x, xn.x, fma(xn.y, xn.y, fma(xn.z, xn.z, fma(xn.w, xn.w, local_pre_sq))));
    }
    const float total_pre_sq = nk_tg_sum(local_pre_sq, sg_pre_sq, tid, 256u);
    const float inv_pre = rsqrt(total_pre_sq / float(p.width) + p.pre_eps);

    const uint sub_group = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = p.width >> 6u;
    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 xn = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 nw = *reinterpret_cast<device const float4*>(pre_weight + col);
        const float4 nv = (xn * inv_pre) * nw;
        if (write_normed) {
            *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(p.width) + col) = nv;
        }
        nk_mxu_store_f16_g64_sub16(nv, row, p.width, p.storage_rows, g, sub, x_half, scales);
    }
}

// ---------------------------------------------------------------------------
// 3c. Strided attention-output gating (`attn * sigmoid(gate)`) for zero-split QKVG
// ---------------------------------------------------------------------------

kernel void mul_sigmoid_strided_f32(device const float* attn [[buffer(0)]],
                                    device const float* gate [[buffer(1)]],
                                    device float* out [[buffer(2)]],
                                    constant MulSigmoidStridedParams& p [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y;
    const uint col = (group.x * 64u + tid) * 4u;
    if (row >= p.rows || col >= p.cols) {
        return;
    }
    device const float* a_row = attn + ulong(row) * ulong(p.attn_row_stride) + ulong(col);
    device const float* g_row = gate + ulong(row) * ulong(p.gate_row_stride) + ulong(p.gate_col_offset) + ulong(col);
    device float* o_row = out + ulong(row) * ulong(p.out_row_stride) + ulong(col);
    const bool vec4_ok = (col + 3u < p.cols)
        && (((reinterpret_cast<ulong>(a_row) | reinterpret_cast<ulong>(g_row)
              | reinterpret_cast<ulong>(o_row)) & 15ul) == 0ul);
    if (vec4_ok) {
        const float4 av = *reinterpret_cast<device const float4*>(a_row);
        const float4 gv = *reinterpret_cast<device const float4*>(g_row);
        *reinterpret_cast<device float4*>(o_row) = av / (1.0f + exp(-gv));
        return;
    }
    for (uint i = 0u; i < 4u && col + i < p.cols; ++i) {
        o_row[i] = a_row[i] / (1.0f + exp(-g_row[i]));
    }
}

kernel void mul_sigmoid_strided_to_f16(device const float* attn [[buffer(0)]],
                                       device const float* gate [[buffer(1)]],
                                       device half* out [[buffer(2)]],
                                       constant MulSigmoidStridedParams& p [[buffer(3)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y;
    const uint col = (group.x * 64u + tid) * 4u;
    if (row >= p.padded_rows || col >= p.cols) {
        return;
    }
    device half* o_row = out + ulong(row) * ulong(p.out_row_stride) + ulong(col);
    const bool half4_ok = (col + 3u < p.cols) && ((reinterpret_cast<ulong>(o_row) & 7ul) == 0ul);
    if (row >= p.rows) {
        if (half4_ok) {
            *reinterpret_cast<device half4*>(o_row) = half4(0.0h);
        } else {
            for (uint i = 0u; i < 4u && col + i < p.cols; ++i) {
                o_row[i] = half(0.0h);
            }
        }
        return;
    }
    device const float* a_row = attn + ulong(row) * ulong(p.attn_row_stride) + ulong(col);
    device const float* g_row = gate + ulong(row) * ulong(p.gate_row_stride) + ulong(p.gate_col_offset) + ulong(col);
    const bool vec4_ok = half4_ok
        && (((reinterpret_cast<ulong>(a_row) | reinterpret_cast<ulong>(g_row)) & 15ul) == 0ul);
    if (vec4_ok) {
        const float4 av = *reinterpret_cast<device const float4*>(a_row);
        const float4 gv = *reinterpret_cast<device const float4*>(g_row);
        const float4 v = av / (1.0f + exp(-gv));
        *reinterpret_cast<device half4*>(o_row) = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        return;
    }
    for (uint i = 0u; i < 4u && col + i < p.cols; ++i) {
        const float v = a_row[i] / (1.0f + exp(-g_row[i]));
        o_row[i] = half(clamp(v, -65504.0f, 65504.0f));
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
    uint angle_pos = ((p.flags & QK_UNIT_NORM_FLAG_USE_POSITIONS) != 0u)
        ? depths[t]
        : (((p.flags & QK_UNIT_NORM_FLAG_USE_DEPTHS) != 0u)
            ? (p.pos_offset + depths[t])
            : (p.pos_offset + t));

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
