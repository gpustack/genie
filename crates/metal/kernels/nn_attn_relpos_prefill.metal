// Universal Apple7-Apple10+ `simdgroup_half8x8` FlashAttention-2 prefill kernel
// for hybrid SWA-ring / global causal GQA attention with relative-position bias
// (`head_dim = 128`, `rel_dim <= 32`), `q_scale`, `q_clip`, `log_scale`, `sinks`,
// and `sigmoid(attn_gate)` output epilogue.
//
// Dispatched with whole threadgroups of 256 threads (8 simdgroups, `BQ = 64`
// query rows per threadgroup) over grid `(num_q_heads, ceil_div(num_queries, 64), 1)`.
// Each simdgroup owns 8 query rows across all `DT = 16` head tiles (`HD = 128`),
// keeping `Qf[16]` (`half8x8`) and `Of[16]` (`float8x8`) resident in registers
// while streaming `BK = 32` K/V tiles through one `32 * 136` `half` staging
// buffer (`8.5 KiB`) + `64 * 32` `half` `r_queries` staging (`4 KiB`) = `12.5 KiB`
// TG SRAM (`2` TGs/core on Apple8 and Apple10).

#include <metal_stdlib>

using namespace metal;

#define INK2P_INLINE inline __attribute__((always_inline))

constant uint INK2P_ATTN_FLAG_SINKS = 1u << 0u;
constant uint INK2P_ATTN_FLAG_GATE = 1u << 1u;
constant uint INK2P_ATTN_FLAG_Q_CLIP = 1u << 2u;
constant uint INK2P_ATTN_FLAG_Q_SCALE = 1u << 3u;
constant uint INK2P_ATTN_FLAG_REL_POS = 1u << 4u;
constant uint INK2P_ATTN_FLAG_REL_CLIP = 1u << 5u;
constant uint INK2P_ATTN_FLAG_REL_SCALE = 1u << 6u;
constant uint INK2P_ATTN_FLAG_LOG_SCALE = 1u << 7u;
constant uint INK2P_ATTN_FLAG_BF16_KV = 1u << 10u;

constant uint INK2P_MMA_BQ = 64u;
constant uint INK2P_MMA_BK = 32u;
constant uint INK2P_MMA_KTILES = 4u;
constant uint INK2P_HD = 128u;
constant uint INK2P_DT = 16u;
constant uint INK2P_HD_PAD = 136u;
constant uint INK2P_MAX_DREL = 32u;
constant float INK2P_LOG2E = 1.4426950408889634f;
constant float INK2P_INV_SQRT_HD = 0.08838834764831845f; // 1 / sqrt(128)

struct RelPosPrefillAttnParams {
    uint num_queries;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint window_size;  // 0 = global causal, >0 = SWA window_size (ring capacity)
    uint d_rel;
    uint rel_extent;
    uint flags;
    uint log_n_floor;
    float log_alpha;
    float qk_clip_threshold;
    float rel_clip_threshold;
    float v_rms_eps;
    uint pad0;
    uint pad1;
};

INK2P_INLINE float ink2p_sigmoid_f32(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x >= 0.0f) {
        float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = precise::exp(x);
        return e / (1.0f + e);
    }
}

kernel void attn_relpos_mma_hd128(device const float* q [[buffer(0)]],
                                         device const uchar* k_hist [[buffer(1)]],
                                         device const uchar* v_hist [[buffer(2)]],
                                         device const float* k_batch [[buffer(3)]],
                                         device const float* v_batch [[buffer(4)]],
                                         device const float* r_queries [[buffer(5)]],
                                         device const float* rel_proj [[buffer(6)]],
                                         device const float* q_scale [[buffer(7)]],
                                         device const float* r_scale [[buffer(8)]],
                                         device const float* sinks [[buffer(9)]],
                                         device const float* attn_gate [[buffer(10)]],
                                         device float* out [[buffer(11)]],
                                         constant RelPosPrefillAttnParams& p [[buffer(12)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint q_start = group.y * INK2P_MMA_BQ;
    if (h >= p.num_q_heads || q_start >= p.num_queries || p.head_dim != INK2P_HD || p.d_rel > INK2P_MAX_DREL) {
        return;
    }

    // Apple 8x8 simdgroup_matrix fragment coordinates for `lane`.
    // Four lanes share the same `fm` (lanes differing in bit 0 and bit 3 -> `xor 1`, `xor 8`).
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint sub4 = (((lane >> 3u) & 1u) << 1u) | (lane & 1u);
    const uint local_q = sg * 8u + fm;
    const uint qi = q_start + local_q;
    const bool q_valid = (qi < p.num_queries);

    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(INK2P_HD);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(INK2P_HD);
    const ulong kvh_off = ulong(kvh) * ulong(INK2P_HD);

    const uint q_hi = min(q_start + INK2P_MMA_BQ, p.num_queries);
    const uint pos_first = p.start_pos + q_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2P_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    // Prepare Q slice `[8, 128]` into `Qf[16]` registers (0 B TG SRAM).
    // Fold `tau * q_clip * inv_sqrt_hd` directly into `Qf` before FP16 conversion.
    simdgroup_half8x8 Qf[INK2P_DT];
    simdgroup_matrix<float, 8, 8> Of[INK2P_DT];
    if (q_valid) {
        device const float* qrow = q + ulong(qi) * q_dim + ulong(h) * ulong(INK2P_HD);
        device const float* qsc_row = q_scale + ulong(h) * ulong(INK2P_HD);
        const bool has_q_scale = (p.flags & INK2P_ATTN_FLAG_Q_SCALE) != 0u;
        const bool has_q_clip = (p.flags & INK2P_ATTN_FLAG_Q_CLIP) != 0u;

        float2 q_tmp[INK2P_DT];
        float q_sq = 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 v = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            if (has_q_scale) {
                float2 sc = *reinterpret_cast<device const float2*>(qsc_row + dt * 8u + fn);
                v *= sc;
            }
            q_tmp[dt] = v;
            q_sq = fma(v.x, v.x, fma(v.y, v.y, q_sq));
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 8);
        float q_fac = tau * INK2P_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            float2 s = clamp(q_tmp[dt] * q_fac, float2(-65504.0f), float2(65504.0f));
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(s);
        }
    } else {
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    // Optional relative-position query vectors (`[64, 32]` half = `4 KiB` TG SRAM).
    threadgroup half shared_r[INK2P_MMA_BQ * INK2P_MAX_DREL];
    const bool has_rel = ((p.flags & INK2P_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    if (has_rel && q_valid) {
        const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
        device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
        const bool has_r_scale = (p.flags & INK2P_ATTN_FLAG_REL_SCALE) != 0u;
        const bool has_r_clip = (p.flags & INK2P_ATTN_FLAG_REL_CLIP) != 0u;

        float r_loc[8];
        float r_sq = 0.0f;
        uint slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            float rv = rrow[rc];
            if (has_r_scale) {
                rv *= rsc_row[rc];
            }
            r_loc[slot_i] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 8);
        float r_fac = tau;
        if (has_r_clip) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            shared_r[local_q * INK2P_MAX_DREL + rc] =
                half(clamp(r_loc[slot_i] * r_fac, -65504.0f, 65504.0f));
        }
    }

    // Shared staging buffer for one `32 x 128` K or V tile (`8.5 KiB`).
    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];

    const bool has_sinks = (p.flags & INK2P_ATTN_FLAG_SINKS) != 0u;
    float m = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2P_LOG2E)
        : -INFINITY;
    float l = (q_valid && has_sinks) ? 1.0f : 0.0f;

    const ulong rel_stride = ulong(p.rel_extent);
    const uint w_mask = p.window_size - 1u;
    const bool pow2_w = (p.window_size > 0u) && ((p.window_size & w_mask) == 0u);
    const bool hist_bf16 = (p.flags & INK2P_ATTN_FLAG_BF16_KV) != 0u;

    // Map 256 threads -> 32 rows x 8 lanes/row (each lane loads 4 contiguous float4/ushort4s = 16 elems).
    // Computes the row base pointer once per tile instead of 4x per thread!
    const uint kv_r = tid >> 3u;           // 0..31
    const uint kv_v0 = (tid & 7u) * 4u;    // 0, 4, 8, ..., 28

    for (uint kt = tg_k_start; kt < tg_k_end; kt += INK2P_MMA_BK) {
        const uint tile_len = min(INK2P_MMA_BK, tg_k_end - kt);
        const bool kv_row_ok = (kv_r < tile_len);
        const uint kp_load = kt + kv_r;
        const bool row_bf16 = kv_row_ok && hist_bf16 && (kp_load < p.start_pos);
        device const float4* k4_row = nullptr;
        device const float4* v4_row = nullptr;
        device const ushort4* k4_bf16_row = nullptr;
        device const ushort4* v4_bf16_row = nullptr;
        if (kv_row_ok) {
            if (kp_load < p.start_pos) {
                const uint slot = (p.window_size > 0u)
                    ? (pow2_w ? (kp_load & w_mask) : (kp_load % p.window_size))
                    : kp_load;
                const ulong off = ulong(slot) * kv_dim + kvh_off;
                if (hist_bf16) {
                    k4_bf16_row = reinterpret_cast<device const ushort4*>(k_hist + off * 2ul);
                    v4_bf16_row = reinterpret_cast<device const ushort4*>(v_hist + off * 2ul);
                } else {
                    k4_row = reinterpret_cast<device const float4*>(k_hist + off * 4ul);
                    v4_row = reinterpret_cast<device const float4*>(v_hist + off * 4ul);
                }
            } else {
                const ulong off = ulong(kp_load - p.start_pos) * kv_dim + kvh_off;
                k4_row = reinterpret_cast<device const float4*>(k_batch + off);
                v4_row = reinterpret_cast<device const float4*>(v_batch + off);
            }
        }

        // Step A: cooperatively load K tile `[32, 128]` as coalesced float4/ushort4 -> half4.
        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                if (row_bf16) {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        float4 fv = as_type<float4>(uint4(k4_bf16_row[kv_v0 + u]) << 16u);
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        dst4[u] = half4(clamp(k4_row[kv_v0 + u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: S[0..3] = Qf @ K^T via direct-lane-load half8x8 MMA.
        simdgroup_matrix<float, 8, 8> S[INK2P_MMA_KTILES];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            const uint k_col = dt * 8u + fm;
            simdgroup_half8x8 K_frag[INK2P_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                const uint k_row = kb * 8u + fn;
                reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                    shared_kv[k_row * INK2P_HD_PAD + k_col],
                    shared_kv[(k_row + 1u) * INK2P_HD_PAD + k_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
            }
        }

        float s[8];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            s[kb * 2u + 0u] = S[kb].thread_elements()[0];
            s[kb * 2u + 1u] = S[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load V tile into shared_kv and update FP32 online softmax (with rel_pos + causal/SWA mask).
        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                if (row_bf16) {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        float4 fv = as_type<float4>(uint4(v4_bf16_row[kv_v0 + u]) << 16u);
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        dst4[u] = half4(clamp(v4_row[kv_v0 + u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float mx_ = -INFINITY;
        threadgroup const half* r_row_tg = shared_r + local_q * INK2P_MAX_DREL;
        const bool all_in_window = q_valid && (kt >= my_k_start) && (kt + INK2P_MMA_BK <= my_k_end);
        if (all_in_window) {
            if (has_rel && (pos - (kt + fn)) < p.rel_extent) {
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint key0 = kt + kb * 8u + fn;
                    const uint dlo = pos - (key0 + 1u);
                    float2 rb2 = float2(0.0f);
                    for (uint rc = 0u; rc < d_rel; ++rc) {
                        const float rv = float(r_row_tg[rc]);
                        const float2 rp2 = float2(*reinterpret_cast<device const packed_float2*>(
                            rel_proj + ulong(rc) * rel_stride + ulong(dlo)));
                        rb2 = fma(float2(rv), rp2, rb2);
                    }
                    const float s0 = (s[kb * 2u + 0u] + rb2.y) * INK2P_LOG2E;
                    const float s1 = (s[kb * 2u + 1u] + rb2.x) * INK2P_LOG2E;
                    s[kb * 2u + 0u] = s0;
                    s[kb * 2u + 1u] = s1;
                    mx_ = max(mx_, max(s0, s1));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float sc = s[j];
                    if (has_rel) {
                        const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                        const uint dist = pos - key;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                            }
                            sc += rb;
                        }
                    }
                    sc *= INK2P_LOG2E;
                    s[j] = sc;
                    mx_ = max(mx_, sc);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                if (q_valid && key >= my_k_start && key <= pos) {
                    float sc = s[j];
                    if (has_rel) {
                        const uint dist = pos - key;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                            }
                            sc += rb;
                        }
                    }
                    sc *= INK2P_LOG2E;
                    s[j] = sc;
                    mx_ = max(mx_, sc);
                } else {
                    s[j] = -INFINITY;
                }
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
        float ps = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: rescale Of and accumulate P @ V via half8x8 MMA.
        simdgroup_half8x8 P[INK2P_MMA_KTILES];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            const uint v_col = dt * 8u + fn;
            simdgroup_half8x8 V_frag[INK2P_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                const uint v_row = kb * 8u + fm;
                reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                    *reinterpret_cast<const threadgroup half2*>(
                        &shared_kv[v_row * INK2P_HD_PAD + v_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!q_valid) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    const ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(INK2P_HD);
    device float* orow = out + out_base;
    const bool has_gate = (p.flags & INK2P_ATTN_FLAG_GATE) != 0u;
    device const float* gate_row = attn_gate + out_base;

    #pragma unroll
    for (uint dt = 0u; dt < INK2P_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        if (has_gate) {
            float2 g2 = *reinterpret_cast<device const float2*>(gate_row + dt * 8u + fn);
            res *= float2(ink2p_sigmoid_f32(g2.x), ink2p_sigmoid_f32(g2.y));
        }
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

struct RelPosPrefillBatchedAttnParams {
    RelPosPrefillAttnParams base;
    uint num_lanes;
    uint max_q_blocks8;
    uint pad_b0;
    uint pad_b1;
};

// Universal Apple7-Apple10+ GQA-shared `BQ = 8` multi-lane (`1..=8`) `simdgroup_half8x8`
// FlashAttention-2 kernel (`128` threads = `4` simdgroups per `(kvh, lane_idx, q_block8)`).
// Simdgroups `0..n_rep-1` (`1 <= n_rep <= 4`) own Q-heads `kvh * n_rep + sg` over the same
// `8` query rows, while all `128` threads cooperatively stage `[BK=32, HD=128]` K/V tiles
// into `8.5 KiB` TG SRAM (`up to 32x` KV reuse across `8` queries x `4` GQA heads!).
kernel void attn_relpos_mma_gqa_bq8_b8_hd128(device const float* q [[buffer(0)]],
                                             device const float* k_batch [[buffer(1)]],
                                             device const float* v_batch [[buffer(2)]],
                                             device const float* r_queries [[buffer(3)]],
                                             device const float* rel_proj [[buffer(4)]],
                                             device const float* q_scale [[buffer(5)]],
                                             device const float* r_scale [[buffer(6)]],
                                             device const float* sinks [[buffer(7)]],
                                             device const float* attn_gate [[buffer(8)]],
                                             device float* out [[buffer(9)]],
                                             device const uchar* k_hist0 [[buffer(10)]],
                                             device const uchar* k_hist1 [[buffer(11)]],
                                             device const uchar* k_hist2 [[buffer(12)]],
                                             device const uchar* k_hist3 [[buffer(13)]],
                                             device const uchar* k_hist4 [[buffer(14)]],
                                             device const uchar* k_hist5 [[buffer(15)]],
                                             device const uchar* k_hist6 [[buffer(16)]],
                                             device const uchar* k_hist7 [[buffer(17)]],
                                             device const uchar* v_hist0 [[buffer(18)]],
                                             device const uchar* v_hist1 [[buffer(19)]],
                                             device const uchar* v_hist2 [[buffer(20)]],
                                             device const uchar* v_hist3 [[buffer(21)]],
                                             device const uchar* v_hist4 [[buffer(22)]],
                                             device const uchar* v_hist5 [[buffer(23)]],
                                             device const uchar* v_hist6 [[buffer(24)]],
                                             device const uchar* v_hist7 [[buffer(25)]],
                                             constant RelPosPrefillBatchedAttnParams& bp [[buffer(26)]],
                                             constant uint4* lane_meta [[buffer(27)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const RelPosPrefillAttnParams p = bp.base;
    const uint kvh = group.x;
    const uint lane_idx = group.y / bp.max_q_blocks8;
    const uint q_block8 = group.y % bp.max_q_blocks8;
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (kvh >= p.num_kv_heads
        || lane_idx >= bp.num_lanes
        || n_rep == 0u
        || n_rep > 4u
        || p.head_dim != INK2P_HD
        || p.d_rel > INK2P_MAX_DREL) {
        return;
    }

    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    const uint start_pos = meta.z;
    const uint window_size = meta.w;
    const uint q_start = q_block8 * 8u;
    if (q_start >= lane_rows) {
        return;
    }

    device const uchar* k_hist = k_hist0;
    device const uchar* v_hist = v_hist0;
    switch (lane_idx) {
        case 1u: k_hist = k_hist1; v_hist = v_hist1; break;
        case 2u: k_hist = k_hist2; v_hist = v_hist2; break;
        case 3u: k_hist = k_hist3; v_hist = v_hist3; break;
        case 4u: k_hist = k_hist4; v_hist = v_hist4; break;
        case 5u: k_hist = k_hist5; v_hist = v_hist5; break;
        case 6u: k_hist = k_hist6; v_hist = v_hist6; break;
        case 7u: k_hist = k_hist7; v_hist = v_hist7; break;
        default: break;
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint sub4 = (((lane >> 3u) & 1u) << 1u) | (lane & 1u);
    const uint qi_in_lane = q_start + fm;
    const uint global_qi = row_off + qi_in_lane;
    const bool sg_active = (sg < n_rep);
    const uint h = kvh * n_rep + sg;
    const bool q_valid = sg_active && (qi_in_lane < lane_rows);

    const ulong q_dim = ulong(p.num_q_heads) * ulong(INK2P_HD);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(INK2P_HD);
    const ulong kvh_off = ulong(kvh) * ulong(INK2P_HD);

    const uint q_hi = min(q_start + 8u, lane_rows);
    const uint pos_first = start_pos + q_start;
    const uint pos_last = start_pos + (q_hi - 1u);
    const uint tg_k_start = (window_size > 0u && pos_first + 1u > window_size)
        ? (pos_first + 1u - window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = start_pos + qi_in_lane;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (window_size > 0u && my_k_end > window_size)
        ? (my_k_end - window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2P_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    simdgroup_half8x8 Qf[INK2P_DT];
    simdgroup_matrix<float, 8, 8> Of[INK2P_DT];
    if (q_valid) {
        device const float* qrow = q + ulong(global_qi) * q_dim + ulong(h) * ulong(INK2P_HD);
        device const float* qsc_row = q_scale + ulong(h) * ulong(INK2P_HD);
        const bool has_q_scale = (p.flags & INK2P_ATTN_FLAG_Q_SCALE) != 0u;
        const bool has_q_clip = (p.flags & INK2P_ATTN_FLAG_Q_CLIP) != 0u;

        float2 q_tmp[INK2P_DT];
        float q_sq = 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 v = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            if (has_q_scale) {
                float2 sc = *reinterpret_cast<device const float2*>(qsc_row + dt * 8u + fn);
                v *= sc;
            }
            q_tmp[dt] = v;
            q_sq = fma(v.x, v.x, fma(v.y, v.y, q_sq));
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 8);
        float q_fac = tau * INK2P_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            float2 s = clamp(q_tmp[dt] * q_fac, float2(-65504.0f), float2(65504.0f));
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(s);
        }
    } else if (sg_active) {
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    // Relative-position query vectors (`[4 * 8, 32]` half = `2 KiB` TG SRAM).
    threadgroup half shared_r[32u * INK2P_MAX_DREL];
    const bool has_rel = ((p.flags & INK2P_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    const uint r_slot_row = sg * 8u + fm;
    if (has_rel && q_valid) {
        const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        device const float* rrow = r_queries + ulong(global_qi) * r_dim + ulong(h) * ulong(d_rel);
        device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
        const bool has_r_scale = (p.flags & INK2P_ATTN_FLAG_REL_SCALE) != 0u;
        const bool has_r_clip = (p.flags & INK2P_ATTN_FLAG_REL_CLIP) != 0u;

        float r_loc[8];
        float r_sq = 0.0f;
        uint slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            float rv = rrow[rc];
            if (has_r_scale) {
                rv *= rsc_row[rc];
            }
            r_loc[slot_i] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 8);
        float r_fac = tau;
        if (has_r_clip) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            shared_r[r_slot_row * INK2P_MAX_DREL + rc] =
                half(clamp(r_loc[slot_i] * r_fac, -65504.0f, 65504.0f));
        }
    }

    // Shared staging buffer for one `32 x 128` K or V tile (`8.5 KiB` TG SRAM).
    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];

    const bool has_sinks = (p.flags & INK2P_ATTN_FLAG_SINKS) != 0u;
    float m = (q_valid && has_sinks)
        ? (sinks[ulong(global_qi) * ulong(p.num_q_heads) + ulong(h)] * INK2P_LOG2E)
        : -INFINITY;
    float l = (q_valid && has_sinks) ? 1.0f : 0.0f;

    const ulong rel_stride = ulong(p.rel_extent);
    const uint w_mask = window_size - 1u;
    const bool pow2_w = (window_size > 0u) && ((window_size & w_mask) == 0u);
    const bool hist_bf16 = (p.flags & INK2P_ATTN_FLAG_BF16_KV) != 0u;

    // Map all 128 threads -> 32 rows x 4 lanes/row (each lane loads 8 contiguous float4/ushort4s = 32 elems).
    const uint kv_r = tid >> 2u;          // 0..31
    const uint kv_v0 = (tid & 3u) * 8u;   // 0, 8, 16, 24

    for (uint kt = tg_k_start; kt < tg_k_end; kt += INK2P_MMA_BK) {
        const uint tile_len = min(INK2P_MMA_BK, tg_k_end - kt);
        const bool kv_row_ok = (kv_r < tile_len);
        const uint kp_load = kt + kv_r;
        const bool row_bf16 = kv_row_ok && hist_bf16 && (kp_load < start_pos);
        device const float4* k4_row = nullptr;
        device const float4* v4_row = nullptr;
        device const ushort4* k4_bf16_row = nullptr;
        device const ushort4* v4_bf16_row = nullptr;
        if (kv_row_ok) {
            if (kp_load < start_pos) {
                const uint slot = (window_size > 0u)
                    ? (pow2_w ? (kp_load & w_mask) : (kp_load % window_size))
                    : kp_load;
                const ulong off = ulong(slot) * kv_dim + kvh_off;
                if (hist_bf16) {
                    k4_bf16_row = reinterpret_cast<device const ushort4*>(k_hist + off * 2ul);
                    v4_bf16_row = reinterpret_cast<device const ushort4*>(v_hist + off * 2ul);
                } else {
                    k4_row = reinterpret_cast<device const float4*>(k_hist + off * 4ul);
                    v4_row = reinterpret_cast<device const float4*>(v_hist + off * 4ul);
                }
            } else {
                const ulong off = ulong(row_off + (kp_load - start_pos)) * kv_dim + kvh_off;
                k4_row = reinterpret_cast<device const float4*>(k_batch + off);
                v4_row = reinterpret_cast<device const float4*>(v_batch + off);
            }
        }

        // Step A: all 128 threads cooperatively load K tile `[32, 128]`.
        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                if (row_bf16) {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        float4 fv = as_type<float4>(uint4(k4_bf16_row[kv_v0 + u]) << 16u);
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        dst4[u] = half4(clamp(k4_row[kv_v0 + u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: active GQA simdgroups compute S[0..3] = Qf @ K^T via half8x8 MMA.
        float s[8];
        if (sg_active) {
            simdgroup_matrix<float, 8, 8> S[INK2P_MMA_KTILES];
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma unroll
            for (uint dt = 0u; dt < INK2P_DT; ++dt) {
                const uint k_col = dt * 8u + fm;
                simdgroup_half8x8 K_frag[INK2P_MMA_KTILES];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint k_row = kb * 8u + fn;
                    reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                        shared_kv[k_row * INK2P_HD_PAD + k_col],
                        shared_kv[(k_row + 1u) * INK2P_HD_PAD + k_col]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
                }
            }
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                s[kb * 2u + 0u] = S[kb].thread_elements()[0];
                s[kb * 2u + 1u] = S[kb].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: all 128 threads cooperatively load V tile while active simdgroups run online softmax.
        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                if (row_bf16) {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        float4 fv = as_type<float4>(uint4(v4_bf16_row[kv_v0 + u]) << 16u);
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        dst4[u] = half4(clamp(v4_row[kv_v0 + u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float f = 0.0f;
        if (sg_active) {
            float mx_ = -INFINITY;
            threadgroup const half* r_row_tg = shared_r + r_slot_row * INK2P_MAX_DREL;
            const bool all_in_window = q_valid && (kt >= my_k_start) && (kt + INK2P_MMA_BK <= my_k_end);
            if (all_in_window) {
                if (has_rel && (pos - (kt + fn)) < p.rel_extent) {
                    #pragma unroll
                    for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                        const uint key0 = kt + kb * 8u + fn;
                        const uint dlo = pos - (key0 + 1u);
                        float2 rb2 = float2(0.0f);
                        for (uint rc = 0u; rc < d_rel; ++rc) {
                            const float rv = float(r_row_tg[rc]);
                            const float2 rp2 = float2(*reinterpret_cast<device const packed_float2*>(
                                rel_proj + ulong(rc) * rel_stride + ulong(dlo)));
                            rb2 = fma(float2(rv), rp2, rb2);
                        }
                        const float s0 = (s[kb * 2u + 0u] + rb2.y) * INK2P_LOG2E;
                        const float s1 = (s[kb * 2u + 1u] + rb2.x) * INK2P_LOG2E;
                        s[kb * 2u + 0u] = s0;
                        s[kb * 2u + 1u] = s1;
                        mx_ = max(mx_, max(s0, s1));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        float sc = s[j];
                        if (has_rel) {
                            const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                            const uint dist = pos - key;
                            if (dist < p.rel_extent) {
                                float rb = 0.0f;
                                for (uint rc = 0u; rc < d_rel; ++rc) {
                                    rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                                }
                                sc += rb;
                            }
                        }
                        sc *= INK2P_LOG2E;
                        s[j] = sc;
                        mx_ = max(mx_, sc);
                    }
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                    if (q_valid && key >= my_k_start && key <= pos) {
                        float sc = s[j];
                        if (has_rel) {
                            const uint dist = pos - key;
                            if (dist < p.rel_extent) {
                                float rb = 0.0f;
                                for (uint rc = 0u; rc < d_rel; ++rc) {
                                    rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                                }
                                sc += rb;
                            }
                        }
                        sc *= INK2P_LOG2E;
                        s[j] = sc;
                        mx_ = max(mx_, sc);
                    } else {
                        s[j] = -INFINITY;
                    }
                }
            }
            mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
            mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

            const float mn = max(m, mx_);
            f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
            float ps = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
                ps += s[j];
            }
            ps += simd_shuffle_xor(ps, 1);
            ps += simd_shuffle_xor(ps, 8);
            l = l * f + ps;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: active GQA simdgroups rescale Of and accumulate P @ V via half8x8 MMA.
        if (sg_active) {
            simdgroup_half8x8 P[INK2P_MMA_KTILES];
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                    half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
            }
            #pragma unroll
            for (uint dt = 0u; dt < INK2P_DT; ++dt) {
                Of[dt].thread_elements()[0] *= f;
                Of[dt].thread_elements()[1] *= f;
                const uint v_col = dt * 8u + fn;
                simdgroup_half8x8 V_frag[INK2P_MMA_KTILES];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint v_row = kb * 8u + fm;
                    reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                        *reinterpret_cast<const threadgroup half2*>(
                            &shared_kv[v_row * INK2P_HD_PAD + v_col]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!q_valid) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    const ulong out_base = ulong(global_qi) * q_dim + ulong(h) * ulong(INK2P_HD);
    device float* orow = out + out_base;
    const bool has_gate = (p.flags & INK2P_ATTN_FLAG_GATE) != 0u;
    device const float* gate_row = attn_gate + out_base;

    #pragma unroll
    for (uint dt = 0u; dt < INK2P_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        if (has_gate) {
            float2 g2 = *reinterpret_cast<device const float2*>(gate_row + dt * 8u + fn);
            res *= float2(ink2p_sigmoid_f32(g2.x), ink2p_sigmoid_f32(g2.y));
        }
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

struct RelPosPrefillPagedAttnParams {
    RelPosPrefillAttnParams base;
    ulong slot_bytes;
    uint k_offset;
    uint v_offset;
    uint page_size;
    uint max_pages;
};

struct RelPosPrefillPagedBatchedAttnParams {
    RelPosPrefillPagedAttnParams paged;
    uint num_lanes;
    uint max_q_blocks8;
};

// Universal Apple7-Apple10+ `simdgroup_half8x8` FlashAttention-2 prefill kernel (`BQ = 64`, `BK = 32`)
// reading pre-written BF16 K/V directly from `KvPagePool` (`pool` + `page_table`).
kernel void attn_relpos_paged_mma_hd128(device const float* q [[buffer(0)]],
                                        device const uchar* pool [[buffer(1)]],
                                        device const uint* page_table [[buffer(2)]],
                                        device const float* r_queries [[buffer(3)]],
                                        device const float* rel_proj [[buffer(4)]],
                                        device const float* q_scale [[buffer(5)]],
                                        device const float* r_scale [[buffer(6)]],
                                        device const float* sinks [[buffer(7)]],
                                        device const float* attn_gate [[buffer(8)]],
                                        device float* out [[buffer(9)]],
                                        constant RelPosPrefillPagedAttnParams& pp [[buffer(10)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const RelPosPrefillAttnParams p = pp.base;
    const uint h = group.x;
    const uint q_start = group.y * INK2P_MMA_BQ;
    if (h >= p.num_q_heads || q_start >= p.num_queries || p.head_dim != INK2P_HD || p.d_rel > INK2P_MAX_DREL) {
        return;
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint sub4 = (((lane >> 3u) & 1u) << 1u) | (lane & 1u);
    const uint local_q = sg * 8u + fm;
    const uint qi = q_start + local_q;
    const bool q_valid = (qi < p.num_queries);

    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(INK2P_HD);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(INK2P_HD);
    const ulong kvh_off = ulong(kvh) * ulong(INK2P_HD);

    const uint q_hi = min(q_start + INK2P_MMA_BQ, p.num_queries);
    const uint pos_first = p.start_pos + q_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2P_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    simdgroup_half8x8 Qf[INK2P_DT];
    simdgroup_matrix<float, 8, 8> Of[INK2P_DT];
    if (q_valid) {
        device const float* qrow = q + ulong(qi) * q_dim + ulong(h) * ulong(INK2P_HD);
        device const float* qsc_row = q_scale + ulong(h) * ulong(INK2P_HD);
        const bool has_q_scale = (p.flags & INK2P_ATTN_FLAG_Q_SCALE) != 0u;
        const bool has_q_clip = (p.flags & INK2P_ATTN_FLAG_Q_CLIP) != 0u;

        float2 q_tmp[INK2P_DT];
        float q_sq = 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 v = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            if (has_q_scale) {
                float2 sc = *reinterpret_cast<device const float2*>(qsc_row + dt * 8u + fn);
                v *= sc;
            }
            q_tmp[dt] = v;
            q_sq = fma(v.x, v.x, fma(v.y, v.y, q_sq));
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 8);
        float q_fac = tau * INK2P_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            float2 s = clamp(q_tmp[dt] * q_fac, float2(-65504.0f), float2(65504.0f));
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(s);
        }
    } else {
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    threadgroup half shared_r[INK2P_MMA_BQ * INK2P_MAX_DREL];
    const bool has_rel = ((p.flags & INK2P_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    if (has_rel && q_valid) {
        const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
        device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
        const bool has_r_scale = (p.flags & INK2P_ATTN_FLAG_REL_SCALE) != 0u;
        const bool has_r_clip = (p.flags & INK2P_ATTN_FLAG_REL_CLIP) != 0u;

        float r_loc[8];
        float r_sq = 0.0f;
        uint slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            float rv = rrow[rc];
            if (has_r_scale) {
                rv *= rsc_row[rc];
            }
            r_loc[slot_i] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 8);
        float r_fac = tau;
        if (has_r_clip) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            shared_r[local_q * INK2P_MAX_DREL + rc] =
                half(clamp(r_loc[slot_i] * r_fac, -65504.0f, 65504.0f));
        }
    }

    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];

    const bool has_sinks = (p.flags & INK2P_ATTN_FLAG_SINKS) != 0u;
    float m = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2P_LOG2E)
        : -INFINITY;
    float l = (q_valid && has_sinks) ? 1.0f : 0.0f;

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;
    const uint kv_r = tid >> 3u;
    const uint kv_v0 = (tid & 7u) * 4u;

    for (uint kt = tg_k_start; kt < tg_k_end; kt += INK2P_MMA_BK) {
        const uint tile_len = min(INK2P_MMA_BK, tg_k_end - kt);
        const uint kp_load = kt + kv_r;
        const uint page_idx = (page_size == 32u) ? (kp_load >> 5u) : (kp_load / page_size);
        const uint in_page = (page_size == 32u) ? (kp_load & 31u) : (kp_load % page_size);
        const bool kv_row_ok = (kv_r < tile_len) && (page_idx < pp.max_pages);

        device const ushort4* k4_bf16_row = nullptr;
        device const ushort4* v4_bf16_row = nullptr;
        if (kv_row_ok) {
            const uint slot_id = page_table[page_idx];
            const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
            const ulong elem_bytes = (ulong(in_page) * kv_dim + kvh_off) * 2ul;
            k4_bf16_row = reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.k_offset) + elem_bytes);
            v4_bf16_row = reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.v_offset) + elem_bytes);
        }

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float4 fv = as_type<float4>(uint4(k4_bf16_row[kv_v0 + u]) << 16u);
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S[INK2P_MMA_KTILES];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            const uint k_col = dt * 8u + fm;
            simdgroup_half8x8 K_frag[INK2P_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                const uint k_row = kb * 8u + fn;
                reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                    shared_kv[k_row * INK2P_HD_PAD + k_col],
                    shared_kv[(k_row + 1u) * INK2P_HD_PAD + k_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
            }
        }

        float s[8];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            s[kb * 2u + 0u] = S[kb].thread_elements()[0];
            s[kb * 2u + 1u] = S[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float4 fv = as_type<float4>(uint4(v4_bf16_row[kv_v0 + u]) << 16u);
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float mx_ = -INFINITY;
        threadgroup const half* r_row_tg = shared_r + local_q * INK2P_MAX_DREL;
        const bool all_in_window = q_valid && (kt >= my_k_start) && (kt + INK2P_MMA_BK <= my_k_end);
        if (all_in_window) {
            if (has_rel && (pos - (kt + fn)) < p.rel_extent) {
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint key0 = kt + kb * 8u + fn;
                    const uint dlo = pos - (key0 + 1u);
                    float2 rb2 = float2(0.0f);
                    for (uint rc = 0u; rc < d_rel; ++rc) {
                        const float rv = float(r_row_tg[rc]);
                        const float2 rp2 = float2(*reinterpret_cast<device const packed_float2*>(
                            rel_proj + ulong(rc) * rel_stride + ulong(dlo)));
                        rb2 = fma(float2(rv), rp2, rb2);
                    }
                    const float s0 = (s[kb * 2u + 0u] + rb2.y) * INK2P_LOG2E;
                    const float s1 = (s[kb * 2u + 1u] + rb2.x) * INK2P_LOG2E;
                    s[kb * 2u + 0u] = s0;
                    s[kb * 2u + 1u] = s1;
                    mx_ = max(mx_, max(s0, s1));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float sc = s[j];
                    if (has_rel) {
                        const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                        const uint dist = pos - key;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                            }
                            sc += rb;
                        }
                    }
                    sc *= INK2P_LOG2E;
                    s[j] = sc;
                    mx_ = max(mx_, sc);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                if (q_valid && key >= my_k_start && key <= pos) {
                    float sc = s[j];
                    if (has_rel) {
                        const uint dist = pos - key;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                            }
                            sc += rb;
                        }
                    }
                    sc *= INK2P_LOG2E;
                    s[j] = sc;
                    mx_ = max(mx_, sc);
                } else {
                    s[j] = -INFINITY;
                }
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
        float ps = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 P[INK2P_MMA_KTILES];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            const uint v_col = dt * 8u + fn;
            simdgroup_half8x8 V_frag[INK2P_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                const uint v_row = kb * 8u + fm;
                reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                    *reinterpret_cast<const threadgroup half2*>(
                        &shared_kv[v_row * INK2P_HD_PAD + v_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!q_valid) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    const ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(INK2P_HD);
    device float* orow = out + out_base;
    const bool has_gate = (p.flags & INK2P_ATTN_FLAG_GATE) != 0u;
    device const float* gate_row = attn_gate + out_base;

    #pragma unroll
    for (uint dt = 0u; dt < INK2P_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        if (has_gate) {
            float2 g2 = *reinterpret_cast<device const float2*>(gate_row + dt * 8u + fn);
            res *= float2(ink2p_sigmoid_f32(g2.x), ink2p_sigmoid_f32(g2.y));
        }
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

// Multi-lane (`1..=8`) GQA-shared `BQ = 8` `simdgroup_half8x8` FlashAttention-2 kernel
// reading pre-written BF16 K/V directly from `KvPagePool` (`pool` + `page_table0..7`).
kernel void attn_relpos_paged_mma_gqa_bq8_b8_hd128(device const float* q [[buffer(0)]],
                                                   device const uchar* pool [[buffer(1)]],
                                                   device const float* r_queries [[buffer(2)]],
                                                   device const float* rel_proj [[buffer(3)]],
                                                   device const float* q_scale [[buffer(4)]],
                                                   device const float* r_scale [[buffer(5)]],
                                                   device const float* sinks [[buffer(6)]],
                                                   device const float* attn_gate [[buffer(7)]],
                                                   device float* out [[buffer(8)]],
                                                   device const uint* page_table0 [[buffer(9)]],
                                                   device const uint* page_table1 [[buffer(10)]],
                                                   device const uint* page_table2 [[buffer(11)]],
                                                   device const uint* page_table3 [[buffer(12)]],
                                                   device const uint* page_table4 [[buffer(13)]],
                                                   device const uint* page_table5 [[buffer(14)]],
                                                   device const uint* page_table6 [[buffer(15)]],
                                                   device const uint* page_table7 [[buffer(16)]],
                                                   constant RelPosPrefillPagedBatchedAttnParams& bp [[buffer(17)]],
                                                   constant uint4* lane_meta [[buffer(18)]],
                                                   constant uint* lane_max_pages [[buffer(19)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    const RelPosPrefillPagedAttnParams pp = bp.paged;
    const RelPosPrefillAttnParams p = pp.base;
    const uint kvh = group.x;
    const uint lane_idx = group.y / bp.max_q_blocks8;
    const uint q_block8 = group.y % bp.max_q_blocks8;
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (kvh >= p.num_kv_heads
        || lane_idx >= bp.num_lanes
        || n_rep == 0u
        || n_rep > 4u
        || p.head_dim != INK2P_HD
        || p.d_rel > INK2P_MAX_DREL) {
        return;
    }

    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    const uint start_pos = meta.z;
    const uint window_size = meta.w;
    const uint max_pages = lane_max_pages[lane_idx];
    const uint q_start = q_block8 * 8u;
    if (q_start >= lane_rows) {
        return;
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

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint sub4 = (((lane >> 3u) & 1u) << 1u) | (lane & 1u);
    const uint qi_in_lane = q_start + fm;
    const uint global_qi = row_off + qi_in_lane;
    const bool sg_active = (sg < n_rep);
    const uint h = kvh * n_rep + sg;
    const bool q_valid = sg_active && (qi_in_lane < lane_rows);

    const ulong q_dim = ulong(p.num_q_heads) * ulong(INK2P_HD);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(INK2P_HD);
    const ulong kvh_off = ulong(kvh) * ulong(INK2P_HD);

    const uint q_hi = min(q_start + 8u, lane_rows);
    const uint pos_first = start_pos + q_start;
    const uint pos_last = start_pos + (q_hi - 1u);
    const uint tg_k_start = (window_size > 0u && pos_first + 1u > window_size)
        ? (pos_first + 1u - window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = start_pos + qi_in_lane;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (window_size > 0u && my_k_end > window_size)
        ? (my_k_end - window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2P_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    simdgroup_half8x8 Qf[INK2P_DT];
    simdgroup_matrix<float, 8, 8> Of[INK2P_DT];
    if (q_valid) {
        device const float* qrow = q + ulong(global_qi) * q_dim + ulong(h) * ulong(INK2P_HD);
        device const float* qsc_row = q_scale + ulong(h) * ulong(INK2P_HD);
        const bool has_q_scale = (p.flags & INK2P_ATTN_FLAG_Q_SCALE) != 0u;
        const bool has_q_clip = (p.flags & INK2P_ATTN_FLAG_Q_CLIP) != 0u;

        float2 q_tmp[INK2P_DT];
        float q_sq = 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 v = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            if (has_q_scale) {
                float2 sc = *reinterpret_cast<device const float2*>(qsc_row + dt * 8u + fn);
                v *= sc;
            }
            q_tmp[dt] = v;
            q_sq = fma(v.x, v.x, fma(v.y, v.y, q_sq));
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 8);
        float q_fac = tau * INK2P_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            float2 s = clamp(q_tmp[dt] * q_fac, float2(-65504.0f), float2(65504.0f));
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(s);
        }
    } else if (sg_active) {
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    threadgroup half shared_r[32u * INK2P_MAX_DREL];
    const bool has_rel = ((p.flags & INK2P_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    const uint r_slot_row = sg * 8u + fm;
    if (has_rel && q_valid) {
        const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        device const float* rrow = r_queries + ulong(global_qi) * r_dim + ulong(h) * ulong(d_rel);
        device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
        const bool has_r_scale = (p.flags & INK2P_ATTN_FLAG_REL_SCALE) != 0u;
        const bool has_r_clip = (p.flags & INK2P_ATTN_FLAG_REL_CLIP) != 0u;

        float r_loc[8];
        float r_sq = 0.0f;
        uint slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            float rv = rrow[rc];
            if (has_r_scale) {
                rv *= rsc_row[rc];
            }
            r_loc[slot_i] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 8);
        float r_fac = tau;
        if (has_r_clip) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            shared_r[r_slot_row * INK2P_MAX_DREL + rc] =
                half(clamp(r_loc[slot_i] * r_fac, -65504.0f, 65504.0f));
        }
    }

    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];

    const bool has_sinks = (p.flags & INK2P_ATTN_FLAG_SINKS) != 0u;
    float m = (q_valid && has_sinks)
        ? (sinks[ulong(global_qi) * ulong(p.num_q_heads) + ulong(h)] * INK2P_LOG2E)
        : -INFINITY;
    float l = (q_valid && has_sinks) ? 1.0f : 0.0f;

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;
    const uint kv_r = tid >> 2u;
    const uint kv_v0 = (tid & 3u) * 8u;

    for (uint kt = tg_k_start; kt < tg_k_end; kt += INK2P_MMA_BK) {
        const uint tile_len = min(INK2P_MMA_BK, tg_k_end - kt);
        const uint kp_load = kt + kv_r;
        const uint page_idx = (page_size == 32u) ? (kp_load >> 5u) : (kp_load / page_size);
        const uint in_page = (page_size == 32u) ? (kp_load & 31u) : (kp_load % page_size);
        const bool kv_row_ok = (kv_r < tile_len) && (page_idx < max_pages);

        device const ushort4* k4_bf16_row = nullptr;
        device const ushort4* v4_bf16_row = nullptr;
        if (kv_row_ok) {
            const uint slot_id = pt[page_idx];
            const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
            const ulong elem_bytes = (ulong(in_page) * kv_dim + kvh_off) * 2ul;
            k4_bf16_row = reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.k_offset) + elem_bytes);
            v4_bf16_row = reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.v_offset) + elem_bytes);
        }

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    float4 fv = as_type<float4>(uint4(k4_bf16_row[kv_v0 + u]) << 16u);
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[8];
        if (sg_active) {
            simdgroup_matrix<float, 8, 8> S[INK2P_MMA_KTILES];
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma unroll
            for (uint dt = 0u; dt < INK2P_DT; ++dt) {
                const uint k_col = dt * 8u + fm;
                simdgroup_half8x8 K_frag[INK2P_MMA_KTILES];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint k_row = kb * 8u + fn;
                    reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                        shared_kv[k_row * INK2P_HD_PAD + k_col],
                        shared_kv[(k_row + 1u) * INK2P_HD_PAD + k_col]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
                }
            }
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                s[kb * 2u + 0u] = S[kb].thread_elements()[0];
                s[kb * 2u + 1u] = S[kb].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    float4 fv = as_type<float4>(uint4(v4_bf16_row[kv_v0 + u]) << 16u);
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float f = 0.0f;
        if (sg_active) {
            float mx_ = -INFINITY;
            threadgroup const half* r_row_tg = shared_r + r_slot_row * INK2P_MAX_DREL;
            const bool all_in_window = q_valid && (kt >= my_k_start) && (kt + INK2P_MMA_BK <= my_k_end);
            if (all_in_window) {
                if (has_rel && (pos - (kt + fn)) < p.rel_extent) {
                    #pragma unroll
                    for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                        const uint key0 = kt + kb * 8u + fn;
                        const uint dlo = pos - (key0 + 1u);
                        float2 rb2 = float2(0.0f);
                        for (uint rc = 0u; rc < d_rel; ++rc) {
                            const float rv = float(r_row_tg[rc]);
                            const float2 rp2 = float2(*reinterpret_cast<device const packed_float2*>(
                                rel_proj + ulong(rc) * rel_stride + ulong(dlo)));
                            rb2 = fma(float2(rv), rp2, rb2);
                        }
                        const float s0 = (s[kb * 2u + 0u] + rb2.y) * INK2P_LOG2E;
                        const float s1 = (s[kb * 2u + 1u] + rb2.x) * INK2P_LOG2E;
                        s[kb * 2u + 0u] = s0;
                        s[kb * 2u + 1u] = s1;
                        mx_ = max(mx_, max(s0, s1));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        float sc = s[j];
                        if (has_rel) {
                            const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                            const uint dist = pos - key;
                            if (dist < p.rel_extent) {
                                float rb = 0.0f;
                                for (uint rc = 0u; rc < d_rel; ++rc) {
                                    rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                                }
                                sc += rb;
                            }
                        }
                        sc *= INK2P_LOG2E;
                        s[j] = sc;
                        mx_ = max(mx_, sc);
                    }
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                    if (q_valid && key >= my_k_start && key <= pos) {
                        float sc = s[j];
                        if (has_rel) {
                            const uint dist = pos - key;
                            if (dist < p.rel_extent) {
                                float rb = 0.0f;
                                for (uint rc = 0u; rc < d_rel; ++rc) {
                                    rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                                }
                                sc += rb;
                            }
                        }
                        sc *= INK2P_LOG2E;
                        s[j] = sc;
                        mx_ = max(mx_, sc);
                    } else {
                        s[j] = -INFINITY;
                    }
                }
            }
            mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
            mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

            const float mn = max(m, mx_);
            f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
            float ps = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
                ps += s[j];
            }
            ps += simd_shuffle_xor(ps, 1);
            ps += simd_shuffle_xor(ps, 8);
            l = l * f + ps;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            simdgroup_half8x8 P[INK2P_MMA_KTILES];
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                    half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
            }
            #pragma unroll
            for (uint dt = 0u; dt < INK2P_DT; ++dt) {
                Of[dt].thread_elements()[0] *= f;
                Of[dt].thread_elements()[1] *= f;
                const uint v_col = dt * 8u + fn;
                simdgroup_half8x8 V_frag[INK2P_MMA_KTILES];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint v_row = kb * 8u + fm;
                    reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                        *reinterpret_cast<const threadgroup half2*>(
                            &shared_kv[v_row * INK2P_HD_PAD + v_col]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!q_valid) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    const ulong out_base = ulong(global_qi) * q_dim + ulong(h) * ulong(INK2P_HD);
    device float* orow = out + out_base;
    const bool has_gate = (p.flags & INK2P_ATTN_FLAG_GATE) != 0u;
    device const float* gate_row = attn_gate + out_base;

    #pragma unroll
    for (uint dt = 0u; dt < INK2P_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        if (has_gate) {
            float2 g2 = *reinterpret_cast<device const float2*>(gate_row + dt * 8u + fn);
            res *= float2(ink2p_sigmoid_f32(g2.x), ink2p_sigmoid_f32(g2.y));
        }
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

struct RelPosPrefillPagedFmtAttnParams {
    RelPosPrefillAttnParams base;
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint max_pages;
};

struct RelPosPrefillPagedFmtBatchedAttnParams {
    RelPosPrefillPagedFmtAttnParams paged;
    uint num_lanes;
    uint max_q_blocks8;
};

template <bool IS_INT8>
inline void relpos_paged_mma_fmt_hd128_impl(device const float* q,
                                            device const uchar* pool,
                                            device const uint* page_table,
                                            device const float* r_queries,
                                            device const float* rel_proj,
                                            device const float* q_scale,
                                            device const float* r_scale,
                                            device const float* sinks,
                                            device const float* attn_gate,
                                            device float* out,
                                            constant RelPosPrefillPagedFmtAttnParams& pp,
                                            uint2 group,
                                            uint tid,
                                            uint sg,
                                            uint lane,
                                            threadgroup half* shared_r,
                                            threadgroup half* shared_kv) {
    const RelPosPrefillAttnParams p = pp.base;
    const uint h = group.x;
    const uint q_start = group.y * INK2P_MMA_BQ;
    if (h >= p.num_q_heads || q_start >= p.num_queries || p.head_dim != INK2P_HD || p.d_rel > INK2P_MAX_DREL) {
        return;
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint sub4 = (((lane >> 3u) & 1u) << 1u) | (lane & 1u);
    const uint local_q = sg * 8u + fm;
    const uint qi = q_start + local_q;
    const bool q_valid = (qi < p.num_queries);

    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(INK2P_HD);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(INK2P_HD);
    const ulong kvh_off = ulong(kvh) * ulong(INK2P_HD);

    const uint q_hi = min(q_start + INK2P_MMA_BQ, p.num_queries);
    const uint pos_first = p.start_pos + q_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2P_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    simdgroup_half8x8 Qf[INK2P_DT];
    simdgroup_matrix<float, 8, 8> Of[INK2P_DT];
    if (q_valid) {
        device const float* qrow = q + ulong(qi) * q_dim + ulong(h) * ulong(INK2P_HD);
        device const float* qsc_row = q_scale + ulong(h) * ulong(INK2P_HD);
        const bool has_q_scale = (p.flags & INK2P_ATTN_FLAG_Q_SCALE) != 0u;
        const bool has_q_clip = (p.flags & INK2P_ATTN_FLAG_Q_CLIP) != 0u;

        float2 q_tmp[INK2P_DT];
        float q_sq = 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 v = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            if (has_q_scale) {
                float2 sc = *reinterpret_cast<device const float2*>(qsc_row + dt * 8u + fn);
                v *= sc;
            }
            q_tmp[dt] = v;
            q_sq = fma(v.x, v.x, fma(v.y, v.y, q_sq));
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 8);
        float q_fac = tau * INK2P_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            float2 s = clamp(q_tmp[dt] * q_fac, float2(-65504.0f), float2(65504.0f));
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(s);
        }
    } else {
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    const bool has_rel = ((p.flags & INK2P_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    if (has_rel && q_valid) {
        const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
        device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
        const bool has_r_scale = (p.flags & INK2P_ATTN_FLAG_REL_SCALE) != 0u;
        const bool has_r_clip = (p.flags & INK2P_ATTN_FLAG_REL_CLIP) != 0u;

        float r_loc[8];
        float r_sq = 0.0f;
        uint slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            float rv = rrow[rc];
            if (has_r_scale) {
                rv *= rsc_row[rc];
            }
            r_loc[slot_i] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 8);
        float r_fac = tau;
        if (has_r_clip) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            shared_r[local_q * INK2P_MAX_DREL + rc] =
                half(clamp(r_loc[slot_i] * r_fac, -65504.0f, 65504.0f));
        }
    }

    const bool has_sinks = (p.flags & INK2P_ATTN_FLAG_SINKS) != 0u;
    float m = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2P_LOG2E)
        : -INFINITY;
    float l = (q_valid && has_sinks) ? 1.0f : 0.0f;

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;
    const uint kv_r = tid >> 3u;
    const uint kv_v0 = (tid & 7u) * 4u;

    for (uint kt = tg_k_start; kt < tg_k_end; kt += INK2P_MMA_BK) {
        const uint tile_len = min(INK2P_MMA_BK, tg_k_end - kt);
        const uint kp_load = kt + kv_r;
        const uint page_idx = (page_size == 32u) ? (kp_load >> 5u) : (kp_load / page_size);
        const uint in_page = (page_size == 32u) ? (kp_load & 31u) : (kp_load % page_size);
        const bool kv_row_ok = (kv_r < tile_len) && (page_idx < pp.max_pages);

        ulong slot_base = 0ul;
        ulong elem_off = 0ul;
        float k_qsc = 1.0f;
        float v_qsc = 1.0f;
        if (kv_row_ok) {
            const uint slot_id = page_table[page_idx];
            slot_base = ulong(slot_id) * pp.slot_bytes;
            elem_off = ulong(in_page) * kv_dim + kvh_off;
            if constexpr (IS_INT8) {
                ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                k_qsc = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
                v_qsc = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
            }
        }

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                if constexpr (IS_INT8) {
                    device const char4* k4 =
                        reinterpret_cast<device const char4*>(pool + slot_base + ulong(pp.k_offset) + elem_off);
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        float4 fv = float4(k4[kv_v0 + u]) * k_qsc;
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    device const float4* k4 =
                        reinterpret_cast<device const float4*>(pool + slot_base + ulong(pp.k_offset) + elem_off * 4ul);
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        dst4[u] = half4(clamp(k4[kv_v0 + u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S[INK2P_MMA_KTILES];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            const uint k_col = dt * 8u + fm;
            simdgroup_half8x8 K_frag[INK2P_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                const uint k_row = kb * 8u + fn;
                reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                    shared_kv[k_row * INK2P_HD_PAD + k_col],
                    shared_kv[(k_row + 1u) * INK2P_HD_PAD + k_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
            }
        }

        float s[8];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            s[kb * 2u + 0u] = S[kb].thread_elements()[0];
            s[kb * 2u + 1u] = S[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                if constexpr (IS_INT8) {
                    device const char4* v4 =
                        reinterpret_cast<device const char4*>(pool + slot_base + ulong(pp.v_offset) + elem_off);
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        float4 fv = float4(v4[kv_v0 + u]) * v_qsc;
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    device const float4* v4 =
                        reinterpret_cast<device const float4*>(pool + slot_base + ulong(pp.v_offset) + elem_off * 4ul);
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        dst4[u] = half4(clamp(v4[kv_v0 + u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float mx_ = -INFINITY;
        threadgroup const half* r_row_tg = shared_r + local_q * INK2P_MAX_DREL;
        const bool all_in_window = q_valid && (kt >= my_k_start) && (kt + INK2P_MMA_BK <= my_k_end);
        if (all_in_window) {
            if (has_rel && (pos - (kt + fn)) < p.rel_extent) {
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint key0 = kt + kb * 8u + fn;
                    const uint dlo = pos - (key0 + 1u);
                    float2 rb2 = float2(0.0f);
                    for (uint rc = 0u; rc < d_rel; ++rc) {
                        const float rv = float(r_row_tg[rc]);
                        const float2 rp2 = float2(*reinterpret_cast<device const packed_float2*>(
                            rel_proj + ulong(rc) * rel_stride + ulong(dlo)));
                        rb2 = fma(float2(rv), rp2, rb2);
                    }
                    const float s0 = (s[kb * 2u + 0u] + rb2.y) * INK2P_LOG2E;
                    const float s1 = (s[kb * 2u + 1u] + rb2.x) * INK2P_LOG2E;
                    s[kb * 2u + 0u] = s0;
                    s[kb * 2u + 1u] = s1;
                    mx_ = max(mx_, max(s0, s1));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float sc = s[j];
                    if (has_rel) {
                        const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                        const uint dist = pos - key;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                            }
                            sc += rb;
                        }
                    }
                    sc *= INK2P_LOG2E;
                    s[j] = sc;
                    mx_ = max(mx_, sc);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                if (q_valid && key >= my_k_start && key <= pos) {
                    float sc = s[j];
                    if (has_rel) {
                        const uint dist = pos - key;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                            }
                            sc += rb;
                        }
                    }
                    sc *= INK2P_LOG2E;
                    s[j] = sc;
                    mx_ = max(mx_, sc);
                } else {
                    s[j] = -INFINITY;
                }
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
        float ps = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 P[INK2P_MMA_KTILES];
        #pragma unroll
        for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
            reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            const uint v_col = dt * 8u + fn;
            simdgroup_half8x8 V_frag[INK2P_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                const uint v_row = kb * 8u + fm;
                reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                    *reinterpret_cast<const threadgroup half2*>(
                        &shared_kv[v_row * INK2P_HD_PAD + v_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!q_valid) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    const ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(INK2P_HD);
    device float* orow = out + out_base;
    const bool has_gate = (p.flags & INK2P_ATTN_FLAG_GATE) != 0u;
    device const float* gate_row = attn_gate + out_base;

    #pragma unroll
    for (uint dt = 0u; dt < INK2P_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        if (has_gate) {
            float2 g2 = *reinterpret_cast<device const float2*>(gate_row + dt * 8u + fn);
            res *= float2(ink2p_sigmoid_f32(g2.x), ink2p_sigmoid_f32(g2.y));
        }
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

kernel void attn_relpos_paged_mma_int8_hd128(device const float* q [[buffer(0)]],
                                             device const uchar* pool [[buffer(1)]],
                                             device const uint* page_table [[buffer(2)]],
                                             device const float* r_queries [[buffer(3)]],
                                             device const float* rel_proj [[buffer(4)]],
                                             device const float* q_scale [[buffer(5)]],
                                             device const float* r_scale [[buffer(6)]],
                                             device const float* sinks [[buffer(7)]],
                                             device const float* attn_gate [[buffer(8)]],
                                             device float* out [[buffer(9)]],
                                             constant RelPosPrefillPagedFmtAttnParams& pp [[buffer(10)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half shared_r[INK2P_MMA_BQ * INK2P_MAX_DREL];
    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];
    relpos_paged_mma_fmt_hd128_impl<true>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
        sinks, attn_gate, out, pp, group, tid, sg, lane, shared_r, shared_kv
    );
}

kernel void attn_relpos_paged_mma_fp32_hd128(device const float* q [[buffer(0)]],
                                             device const uchar* pool [[buffer(1)]],
                                             device const uint* page_table [[buffer(2)]],
                                             device const float* r_queries [[buffer(3)]],
                                             device const float* rel_proj [[buffer(4)]],
                                             device const float* q_scale [[buffer(5)]],
                                             device const float* r_scale [[buffer(6)]],
                                             device const float* sinks [[buffer(7)]],
                                             device const float* attn_gate [[buffer(8)]],
                                             device float* out [[buffer(9)]],
                                             constant RelPosPrefillPagedFmtAttnParams& pp [[buffer(10)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half shared_r[INK2P_MMA_BQ * INK2P_MAX_DREL];
    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];
    relpos_paged_mma_fmt_hd128_impl<false>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
        sinks, attn_gate, out, pp, group, tid, sg, lane, shared_r, shared_kv
    );
}

kernel void attn_relpos_paged_mma_gqa_bq8_b8_int8_hd128(device const float* q [[buffer(0)]],
                                                        device const uchar* pool [[buffer(1)]],
                                                        device const float* r_queries [[buffer(2)]],
                                                        device const float* rel_proj [[buffer(3)]],
                                                        device const float* q_scale [[buffer(4)]],
                                                        device const float* r_scale [[buffer(5)]],
                                                        device const float* sinks [[buffer(6)]],
                                                        device const float* attn_gate [[buffer(7)]],
                                                        device float* out [[buffer(8)]],
                                                        device const uint* page_table0 [[buffer(9)]],
                                                        device const uint* page_table1 [[buffer(10)]],
                                                        device const uint* page_table2 [[buffer(11)]],
                                                        device const uint* page_table3 [[buffer(12)]],
                                                        device const uint* page_table4 [[buffer(13)]],
                                                        device const uint* page_table5 [[buffer(14)]],
                                                        device const uint* page_table6 [[buffer(15)]],
                                                        device const uint* page_table7 [[buffer(16)]],
                                                        constant RelPosPrefillPagedFmtBatchedAttnParams& bp [[buffer(17)]],
                                                        constant uint4* lane_meta [[buffer(18)]],
                                                        constant uint* lane_max_pages [[buffer(19)]],
                                                        uint2 group [[threadgroup_position_in_grid]],
                                                        uint tid [[thread_index_in_threadgroup]],
                                                        uint sg [[simdgroup_index_in_threadgroup]],
                                                        uint lane [[thread_index_in_simdgroup]]) {
    const RelPosPrefillPagedFmtAttnParams pp = bp.paged;
    const RelPosPrefillAttnParams p = pp.base;
    const uint kvh = group.x;
    const uint lane_idx = group.y / bp.max_q_blocks8;
    const uint q_block8 = group.y % bp.max_q_blocks8;
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (kvh >= p.num_kv_heads
        || lane_idx >= bp.num_lanes
        || n_rep == 0u
        || n_rep > 4u
        || p.head_dim != INK2P_HD
        || p.d_rel > INK2P_MAX_DREL) {
        return;
    }

    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    const uint start_pos = meta.z;
    const uint window_size = meta.w;
    const uint max_pages = lane_max_pages[lane_idx];
    const uint q_start = q_block8 * 8u;
    if (q_start >= lane_rows) {
        return;
    }

    device const uint* page_table = page_table0;
    switch (lane_idx) {
        case 1u: page_table = page_table1; break;
        case 2u: page_table = page_table2; break;
        case 3u: page_table = page_table3; break;
        case 4u: page_table = page_table4; break;
        case 5u: page_table = page_table5; break;
        case 6u: page_table = page_table6; break;
        case 7u: page_table = page_table7; break;
        default: break;
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint sub4 = (((lane >> 3u) & 1u) << 1u) | (lane & 1u);
    const uint qi_in_lane = q_start + fm;
    const uint global_qi = row_off + qi_in_lane;
    const bool sg_active = (sg < n_rep);
    const uint h = kvh * n_rep + sg;
    const bool q_valid = sg_active && (qi_in_lane < lane_rows);

    const ulong q_dim = ulong(p.num_q_heads) * ulong(INK2P_HD);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(INK2P_HD);
    const ulong kvh_off = ulong(kvh) * ulong(INK2P_HD);

    const uint q_hi = min(q_start + 8u, lane_rows);
    const uint pos_first = start_pos + q_start;
    const uint pos_last = start_pos + (q_hi - 1u);
    const uint tg_k_start = (window_size > 0u && pos_first + 1u > window_size)
        ? (pos_first + 1u - window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = start_pos + qi_in_lane;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (window_size > 0u && my_k_end > window_size)
        ? (my_k_end - window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2P_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    simdgroup_half8x8 Qf[INK2P_DT];
    simdgroup_matrix<float, 8, 8> Of[INK2P_DT];
    if (q_valid) {
        device const float* qrow = q + ulong(global_qi) * q_dim + ulong(h) * ulong(INK2P_HD);
        device const float* qsc_row = q_scale + ulong(h) * ulong(INK2P_HD);
        const bool has_q_scale = (p.flags & INK2P_ATTN_FLAG_Q_SCALE) != 0u;
        const bool has_q_clip = (p.flags & INK2P_ATTN_FLAG_Q_CLIP) != 0u;

        float2 q_tmp[INK2P_DT];
        float q_sq = 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 v = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            if (has_q_scale) {
                float2 sc = *reinterpret_cast<device const float2*>(qsc_row + dt * 8u + fn);
                v *= sc;
            }
            q_tmp[dt] = v;
            q_sq = fma(v.x, v.x, fma(v.y, v.y, q_sq));
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 8);
        float q_fac = tau * INK2P_INV_SQRT_HD;
        if (has_q_clip) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            float2 s = clamp(q_tmp[dt] * q_fac, float2(-65504.0f), float2(65504.0f));
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(s);
        }
    } else if (sg_active) {
        #pragma unroll
        for (uint dt = 0u; dt < INK2P_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    threadgroup half shared_r[32u * INK2P_MAX_DREL];
    const bool has_rel = ((p.flags & INK2P_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    const uint r_slot_row = sg * 8u + fm;
    if (has_rel && q_valid) {
        const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        device const float* rrow = r_queries + ulong(global_qi) * r_dim + ulong(h) * ulong(d_rel);
        device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
        const bool has_r_scale = (p.flags & INK2P_ATTN_FLAG_REL_SCALE) != 0u;
        const bool has_r_clip = (p.flags & INK2P_ATTN_FLAG_REL_CLIP) != 0u;

        float r_loc[8];
        float r_sq = 0.0f;
        uint slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            float rv = rrow[rc];
            if (has_r_scale) {
                rv *= rsc_row[rc];
            }
            r_loc[slot_i] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 8);
        float r_fac = tau;
        if (has_r_clip) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        slot_i = 0u;
        for (uint rc = sub4; rc < d_rel; rc += 4u, ++slot_i) {
            shared_r[r_slot_row * INK2P_MAX_DREL + rc] =
                half(clamp(r_loc[slot_i] * r_fac, -65504.0f, 65504.0f));
        }
    }

    threadgroup half shared_kv[INK2P_MMA_BK * INK2P_HD_PAD];

    const bool has_sinks = (p.flags & INK2P_ATTN_FLAG_SINKS) != 0u;
    float m = (q_valid && has_sinks)
        ? (sinks[ulong(global_qi) * ulong(p.num_q_heads) + ulong(h)] * INK2P_LOG2E)
        : -INFINITY;
    float l = (q_valid && has_sinks) ? 1.0f : 0.0f;

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;
    const uint kv_r = tid >> 2u;
    const uint kv_v0 = (tid & 3u) * 8u;

    for (uint kt = tg_k_start; kt < tg_k_end; kt += INK2P_MMA_BK) {
        const uint tile_len = min(INK2P_MMA_BK, tg_k_end - kt);
        const uint kp_load = kt + kv_r;
        const uint page_idx = (page_size == 32u) ? (kp_load >> 5u) : (kp_load / page_size);
        const uint in_page = (page_size == 32u) ? (kp_load & 31u) : (kp_load % page_size);
        const bool kv_row_ok = (kv_r < tile_len) && (page_idx < max_pages);

        device const char4* k4_row = nullptr;
        device const char4* v4_row = nullptr;
        float k_qsc = 1.0f;
        float v_qsc = 1.0f;
        if (kv_row_ok) {
            const uint slot_id = page_table[page_idx];
            const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
            const ulong elem_off = ulong(in_page) * kv_dim + kvh_off;
            const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
            k4_row = reinterpret_cast<device const char4*>(pool + slot_base + ulong(pp.k_offset) + elem_off);
            v4_row = reinterpret_cast<device const char4*>(pool + slot_base + ulong(pp.v_offset) + elem_off);
            k_qsc = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
            v_qsc = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
        }

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    float4 fv = float4(k4_row[kv_v0 + u]) * k_qsc;
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[8];
        if (sg_active) {
            simdgroup_matrix<float, 8, 8> S[INK2P_MMA_KTILES];
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma unroll
            for (uint dt = 0u; dt < INK2P_DT; ++dt) {
                const uint k_col = dt * 8u + fm;
                simdgroup_half8x8 K_frag[INK2P_MMA_KTILES];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint k_row = kb * 8u + fn;
                    reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                        shared_kv[k_row * INK2P_HD_PAD + k_col],
                        shared_kv[(k_row + 1u) * INK2P_HD_PAD + k_col]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
                }
            }
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                s[kb * 2u + 0u] = S[kb].thread_elements()[0];
                s[kb * 2u + 1u] = S[kb].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&shared_kv[kv_r * INK2P_HD_PAD + kv_v0 * 4u]);
            if (kv_row_ok) {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    float4 fv = float4(v4_row[kv_v0 + u]) * v_qsc;
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float f = 0.0f;
        if (sg_active) {
            float mx_ = -INFINITY;
            threadgroup const half* r_row_tg = shared_r + r_slot_row * INK2P_MAX_DREL;
            const bool all_in_window = q_valid && (kt >= my_k_start) && (kt + INK2P_MMA_BK <= my_k_end);
            if (all_in_window) {
                if (has_rel && (pos - (kt + fn)) < p.rel_extent) {
                    #pragma unroll
                    for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                        const uint key0 = kt + kb * 8u + fn;
                        const uint dlo = pos - (key0 + 1u);
                        float2 rb2 = float2(0.0f);
                        for (uint rc = 0u; rc < d_rel; ++rc) {
                            const float rv = float(r_row_tg[rc]);
                            const float2 rp2 = float2(*reinterpret_cast<device const packed_float2*>(
                                rel_proj + ulong(rc) * rel_stride + ulong(dlo)));
                            rb2 = fma(float2(rv), rp2, rb2);
                        }
                        const float s0 = (s[kb * 2u + 0u] + rb2.y) * INK2P_LOG2E;
                        const float s1 = (s[kb * 2u + 1u] + rb2.x) * INK2P_LOG2E;
                        s[kb * 2u + 0u] = s0;
                        s[kb * 2u + 1u] = s1;
                        mx_ = max(mx_, max(s0, s1));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        float sc = s[j];
                        if (has_rel) {
                            const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                            const uint dist = pos - key;
                            if (dist < p.rel_extent) {
                                float rb = 0.0f;
                                for (uint rc = 0u; rc < d_rel; ++rc) {
                                    rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                                }
                                sc += rb;
                            }
                        }
                        sc *= INK2P_LOG2E;
                        s[j] = sc;
                        mx_ = max(mx_, sc);
                    }
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                    if (q_valid && key >= my_k_start && key <= pos) {
                        float sc = s[j];
                        if (has_rel) {
                            const uint dist = pos - key;
                            if (dist < p.rel_extent) {
                                float rb = 0.0f;
                                for (uint rc = 0u; rc < d_rel; ++rc) {
                                    rb = fma(float(r_row_tg[rc]), rel_proj[ulong(rc) * rel_stride + ulong(dist)], rb);
                                }
                                sc += rb;
                            }
                        }
                        sc *= INK2P_LOG2E;
                        s[j] = sc;
                        mx_ = max(mx_, sc);
                    } else {
                        s[j] = -INFINITY;
                    }
                }
            }
            mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
            mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

            const float mn = max(m, mx_);
            f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
            float ps = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(s[j] - mn);
                ps += s[j];
            }
            ps += simd_shuffle_xor(ps, 1);
            ps += simd_shuffle_xor(ps, 8);
            l = l * f + ps;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            simdgroup_half8x8 P[INK2P_MMA_KTILES];
            #pragma unroll
            for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                    half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
            }
            #pragma unroll
            for (uint dt = 0u; dt < INK2P_DT; ++dt) {
                Of[dt].thread_elements()[0] *= f;
                Of[dt].thread_elements()[1] *= f;
                const uint v_col = dt * 8u + fn;
                simdgroup_half8x8 V_frag[INK2P_MMA_KTILES];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    const uint v_row = kb * 8u + fm;
                    reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                        *reinterpret_cast<const threadgroup half2*>(
                            &shared_kv[v_row * INK2P_HD_PAD + v_col]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint kb = 0u; kb < INK2P_MMA_KTILES; ++kb) {
                    simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!q_valid) {
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    const ulong out_base = ulong(global_qi) * q_dim + ulong(h) * ulong(INK2P_HD);
    device float* orow = out + out_base;
    const bool has_gate = (p.flags & INK2P_ATTN_FLAG_GATE) != 0u;
    device const float* gate_row = attn_gate + out_base;

    #pragma unroll
    for (uint dt = 0u; dt < INK2P_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        if (has_gate) {
            float2 g2 = *reinterpret_cast<device const float2*>(gate_row + dt * 8u + fn);
            res *= float2(ink2p_sigmoid_f32(g2.x), ink2p_sigmoid_f32(g2.y));
        }
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}
