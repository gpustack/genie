// Model-agnostic mask-aware and ragged bidirectional multi-head / GQA attention.
//
// Tensors (contiguous row-major, zero head-major plane transposes):
//   Q, out: `[total_rows, num_q_heads, head_dim]`  (`float` or `bfloat`)
//   K, V:   `[total_rows, num_kv_heads, head_dim]` (`float` or `bfloat`)
//
// Dual batch addressing:
//   - Padded (`!(flags & BIDIR_ATTN_FLAG_RAGGED)`):
//     `total_rows = batch_size * seq_len`; segment `b` spans `[b*seq_len, (b+1)*seq_len)`.
//   - Ragged (`flags & BIDIR_ATTN_FLAG_RAGGED`):
//     `total_rows = seq_len`; segment `b` spans `[cu_seqlens[b], cu_seqlens[b+1])`.
//
// Exact masking invariants:
//   1. Queries with `t_q >= valid_len` (including `valid_len == 0`) output exact 0
//      and never read `Q[t_q]`.
//   2. Keys with `t_k >= valid_len` are never read from `K`/`V` so NaN or large
//      garbage in padded rows cannot leak into valid query outputs.
//
// Baseline Metal 3.1 compute + simdgroup_half8x8 (Apple7-Apple11, Mac2).

#include <metal_stdlib>

using namespace metal;

constant uint BIDIR_ATTN_FLAG_HAS_VALID_LEN = 1u << 0;
constant uint BIDIR_ATTN_FLAG_RAGGED = 1u << 1;

constexpr constant uint BIDIR_NUM_SG = 8u;
constexpr constant uint BIDIR_MAX_FAST_DIM = 256u;
constexpr constant uint BIDIR_MMA_BQ = 32u;
constexpr constant uint BIDIR_MMA_BK = 32u;
constexpr constant uint BIDIR_MMA_KTILES = 4u;
constexpr constant float BIDIR_LOG2E = 1.44269504088896340736f;

struct BidirAttnParams {
    uint batch_size;
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
    uint flags;
    uint max_seq_len;
};

static inline float bidir_exp(float diff) {
    const float scaled = diff * BIDIR_LOG2E;
    return (scaled > -126.0f) ? exp2(scaled) : 0.0f;
}

static inline half bidir_to_half_clamped(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline void bidir_resolve_segment(device const uint* valid_lens,
                                         device const uint* cu_seqlens,
                                         constant BidirAttnParams& p,
                                         uint b,
                                         thread uint& seg_start,
                                         thread uint& seg_cap,
                                         thread uint& valid_len) {
    const bool ragged = (p.flags & BIDIR_ATTN_FLAG_RAGGED) != 0u;
    if (ragged) {
        const uint lo = cu_seqlens[b];
        const uint hi = cu_seqlens[b + 1u];
        seg_start = lo;
        seg_cap = (hi >= lo && hi <= p.seq_len) ? (hi - lo) : 0u;
    } else {
        seg_start = b * p.seq_len;
        seg_cap = p.seq_len;
    }
    valid_len = ((p.flags & BIDIR_ATTN_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], seg_cap)
        : seg_cap;
}

// ---------------------------------------------------------------------------
// 1. Exact FP32-accumulated online-softmax baseline (`bidir_attn_{f32,bf16}`)
// ---------------------------------------------------------------------------

template <typename T>
static inline void bidir_attn_online_impl(device const T* q,
                                          device const T* k,
                                          device const T* v,
                                          device const uint* valid_lens,
                                          device const uint* cu_seqlens,
                                          device T* out,
                                          constant BidirAttnParams& p,
                                          threadgroup float* tg_m,
                                          threadgroup float* tg_l,
                                          threadgroup float (*tg_acc)[BIDIR_MAX_FAST_DIM],
                                          uint3 group,
                                          uint tid,
                                          uint sg,
                                          uint lane) {
    const uint q_head = group.x;
    const uint q_local_t = group.y;
    const uint b = group.z;
    if (b >= p.batch_size || q_head >= p.num_q_heads || p.num_kv_heads == 0u
        || (p.num_q_heads % p.num_kv_heads) != 0u || p.head_dim == 0u
        || p.head_dim > BIDIR_MAX_FAST_DIM) {
        return;
    }

    uint seg_start = 0u;
    uint seg_cap = 0u;
    uint valid_len = 0u;
    bidir_resolve_segment(valid_lens, cu_seqlens, p, b, seg_start, seg_cap, valid_len);
    if (q_local_t >= seg_cap) {
        return;
    }

    const uint head_dim = p.head_dim;
    const ulong q_row_stride = ulong(p.num_q_heads) * ulong(head_dim);
    const ulong kv_row_stride = ulong(p.num_kv_heads) * ulong(head_dim);
    const uint q_group_size = p.num_q_heads / p.num_kv_heads;
    const uint kv_head = q_head / q_group_size;
    const ulong q_row = ulong(seg_start) + ulong(q_local_t);
    device T* out_ptr = out + q_row * q_row_stride + ulong(q_head) * ulong(head_dim);

    // Out-of-range queries write exact zero and never read Q/K/V.
    if (q_local_t >= valid_len) {
        if (tid < head_dim) {
            out_ptr[tid] = T(0.0f);
        }
        return;
    }

    device const T* q_ptr = q + q_row * q_row_stride + ulong(q_head) * ulong(head_dim);
    device const T* k_base = k + ulong(seg_start) * kv_row_stride + ulong(kv_head) * ulong(head_dim);
    device const T* v_base = v + ulong(seg_start) * kv_row_stride + ulong(kv_head) * ulong(head_dim);

    const uint chunk = (valid_len + BIDIR_NUM_SG - 1u) / BIDIR_NUM_SG;
    const uint k_start = sg * chunk;
    const uint k_end = min(valid_len, k_start + chunk);
    const float scale = p.scale;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    if (head_dim == 96u) {
        const float q0 = float(q_ptr[lane]);
        const float q1 = float(q_ptr[lane + 32u]);
        const float q2 = float(q_ptr[lane + 64u]);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;

        uint t = k_start;
        for (; t + 3u < k_end; t += 4u) {
            device const T* k0 = k_base + ulong(t + 0u) * kv_row_stride;
            device const T* k1 = k_base + ulong(t + 1u) * kv_row_stride;
            device const T* k2 = k_base + ulong(t + 2u) * kv_row_stride;
            device const T* k3 = k_base + ulong(t + 3u) * kv_row_stride;

            const float s0 = simd_sum(fma(q0, float(k0[lane]), fma(q1, float(k0[lane + 32u]), q2 * float(k0[lane + 64u])))) * scale;
            const float s1 = simd_sum(fma(q0, float(k1[lane]), fma(q1, float(k1[lane + 32u]), q2 * float(k1[lane + 64u])))) * scale;
            const float s2 = simd_sum(fma(q0, float(k2[lane]), fma(q1, float(k2[lane + 32u]), q2 * float(k2[lane + 64u])))) * scale;
            const float s3 = simd_sum(fma(q0, float(k3[lane]), fma(q1, float(k3[lane + 32u]), q2 * float(k3[lane + 64u])))) * scale;

            const float m_blk = max(max(s0, s1), max(s2, s3));
            const float m_new = max(m_sg, m_blk);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
            }
            m_sg = m_new;

            const float w0 = bidir_exp(s0 - m_sg);
            const float w1 = bidir_exp(s1 - m_sg);
            const float w2 = bidir_exp(s2 - m_sg);
            const float w3 = bidir_exp(s3 - m_sg);
            l_sg += (w0 + w1) + (w2 + w3);

            device const T* v0 = v_base + ulong(t + 0u) * kv_row_stride;
            device const T* v1 = v_base + ulong(t + 1u) * kv_row_stride;
            device const T* v2 = v_base + ulong(t + 2u) * kv_row_stride;
            device const T* v3 = v_base + ulong(t + 3u) * kv_row_stride;

            acc0 = fma(w3, float(v3[lane]), fma(w2, float(v2[lane]), fma(w1, float(v1[lane]), fma(w0, float(v0[lane]), acc0))));
            acc1 = fma(w3, float(v3[lane + 32u]), fma(w2, float(v2[lane + 32u]), fma(w1, float(v1[lane + 32u]), fma(w0, float(v0[lane + 32u]), acc1))));
            acc2 = fma(w3, float(v3[lane + 64u]), fma(w2, float(v2[lane + 64u]), fma(w1, float(v1[lane + 64u]), fma(w0, float(v0[lane + 64u]), acc2))));
        }
        for (; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * kv_row_stride;
            device const T* vt = v_base + ulong(t) * kv_row_stride;
            const float s = simd_sum(fma(q0, float(kt[lane]), fma(q1, float(kt[lane + 32u]), q2 * float(kt[lane + 64u])))) * scale;
            const float m_new = max(m_sg, s);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
            }
            m_sg = m_new;
            const float w = bidir_exp(s - m_sg);
            l_sg += w;
            acc0 = fma(w, float(vt[lane]), acc0);
            acc1 = fma(w, float(vt[lane + 32u]), acc1);
            acc2 = fma(w, float(vt[lane + 64u]), acc2);
        }
        tg_acc[sg][lane] = acc0;
        tg_acc[sg][lane + 32u] = acc1;
        tg_acc[sg][lane + 64u] = acc2;
    } else if (head_dim == 128u) {
        const float q0 = float(q_ptr[lane]);
        const float q1 = float(q_ptr[lane + 32u]);
        const float q2 = float(q_ptr[lane + 64u]);
        const float q3 = float(q_ptr[lane + 96u]);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        uint t = k_start;
        for (; t + 3u < k_end; t += 4u) {
            device const T* k0 = k_base + ulong(t + 0u) * kv_row_stride;
            device const T* k1 = k_base + ulong(t + 1u) * kv_row_stride;
            device const T* k2 = k_base + ulong(t + 2u) * kv_row_stride;
            device const T* k3 = k_base + ulong(t + 3u) * kv_row_stride;

            const float s0 = simd_sum(fma(q0, float(k0[lane]), fma(q1, float(k0[lane + 32u]), fma(q2, float(k0[lane + 64u]), q3 * float(k0[lane + 96u]))))) * scale;
            const float s1 = simd_sum(fma(q0, float(k1[lane]), fma(q1, float(k1[lane + 32u]), fma(q2, float(k1[lane + 64u]), q3 * float(k1[lane + 96u]))))) * scale;
            const float s2 = simd_sum(fma(q0, float(k2[lane]), fma(q1, float(k2[lane + 32u]), fma(q2, float(k2[lane + 64u]), q3 * float(k2[lane + 96u]))))) * scale;
            const float s3 = simd_sum(fma(q0, float(k3[lane]), fma(q1, float(k3[lane + 32u]), fma(q2, float(k3[lane + 64u]), q3 * float(k3[lane + 96u]))))) * scale;

            const float m_blk = max(max(s0, s1), max(s2, s3));
            const float m_new = max(m_sg, m_blk);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
            }
            m_sg = m_new;

            const float w0 = bidir_exp(s0 - m_sg);
            const float w1 = bidir_exp(s1 - m_sg);
            const float w2 = bidir_exp(s2 - m_sg);
            const float w3 = bidir_exp(s3 - m_sg);
            l_sg += (w0 + w1) + (w2 + w3);

            device const T* v0 = v_base + ulong(t + 0u) * kv_row_stride;
            device const T* v1 = v_base + ulong(t + 1u) * kv_row_stride;
            device const T* v2 = v_base + ulong(t + 2u) * kv_row_stride;
            device const T* v3 = v_base + ulong(t + 3u) * kv_row_stride;

            acc0 = fma(w3, float(v3[lane]), fma(w2, float(v2[lane]), fma(w1, float(v1[lane]), fma(w0, float(v0[lane]), acc0))));
            acc1 = fma(w3, float(v3[lane + 32u]), fma(w2, float(v2[lane + 32u]), fma(w1, float(v1[lane + 32u]), fma(w0, float(v0[lane + 32u]), acc1))));
            acc2 = fma(w3, float(v3[lane + 64u]), fma(w2, float(v2[lane + 64u]), fma(w1, float(v1[lane + 64u]), fma(w0, float(v0[lane + 64u]), acc2))));
            acc3 = fma(w3, float(v3[lane + 96u]), fma(w2, float(v2[lane + 96u]), fma(w1, float(v1[lane + 96u]), fma(w0, float(v0[lane + 96u]), acc3))));
        }
        for (; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * kv_row_stride;
            device const T* vt = v_base + ulong(t) * kv_row_stride;
            const float s = simd_sum(fma(q0, float(kt[lane]), fma(q1, float(kt[lane + 32u]), fma(q2, float(kt[lane + 64u]), q3 * float(kt[lane + 96u]))))) * scale;
            const float m_new = max(m_sg, s);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
            }
            m_sg = m_new;
            const float w = bidir_exp(s - m_sg);
            l_sg += w;
            acc0 = fma(w, float(vt[lane]), acc0);
            acc1 = fma(w, float(vt[lane + 32u]), acc1);
            acc2 = fma(w, float(vt[lane + 64u]), acc2);
            acc3 = fma(w, float(vt[lane + 96u]), acc3);
        }
        tg_acc[sg][lane] = acc0;
        tg_acc[sg][lane + 32u] = acc1;
        tg_acc[sg][lane + 64u] = acc2;
        tg_acc[sg][lane + 96u] = acc3;
    } else if (head_dim == 160u) {
        const float q0 = float(q_ptr[lane]);
        const float q1 = float(q_ptr[lane + 32u]);
        const float q2 = float(q_ptr[lane + 64u]);
        const float q3 = float(q_ptr[lane + 96u]);
        const float q4 = float(q_ptr[lane + 128u]);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        float acc4 = 0.0f;

        uint t = k_start;
        for (; t + 3u < k_end; t += 4u) {
            device const T* k0 = k_base + ulong(t + 0u) * kv_row_stride;
            device const T* k1 = k_base + ulong(t + 1u) * kv_row_stride;
            device const T* k2 = k_base + ulong(t + 2u) * kv_row_stride;
            device const T* k3 = k_base + ulong(t + 3u) * kv_row_stride;

            const float s0 = simd_sum(fma(q0, float(k0[lane]), fma(q1, float(k0[lane + 32u]), fma(q2, float(k0[lane + 64u]), fma(q3, float(k0[lane + 96u]), q4 * float(k0[lane + 128u])))))) * scale;
            const float s1 = simd_sum(fma(q0, float(k1[lane]), fma(q1, float(k1[lane + 32u]), fma(q2, float(k1[lane + 64u]), fma(q3, float(k1[lane + 96u]), q4 * float(k1[lane + 128u])))))) * scale;
            const float s2 = simd_sum(fma(q0, float(k2[lane]), fma(q1, float(k2[lane + 32u]), fma(q2, float(k2[lane + 64u]), fma(q3, float(k2[lane + 96u]), q4 * float(k2[lane + 128u])))))) * scale;
            const float s3 = simd_sum(fma(q0, float(k3[lane]), fma(q1, float(k3[lane + 32u]), fma(q2, float(k3[lane + 64u]), fma(q3, float(k3[lane + 96u]), q4 * float(k3[lane + 128u])))))) * scale;

            const float m_blk = max(max(s0, s1), max(s2, s3));
            const float m_new = max(m_sg, m_blk);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
                acc4 *= alpha;
            }
            m_sg = m_new;

            const float w0 = bidir_exp(s0 - m_sg);
            const float w1 = bidir_exp(s1 - m_sg);
            const float w2 = bidir_exp(s2 - m_sg);
            const float w3 = bidir_exp(s3 - m_sg);
            l_sg += (w0 + w1) + (w2 + w3);

            device const T* v0 = v_base + ulong(t + 0u) * kv_row_stride;
            device const T* v1 = v_base + ulong(t + 1u) * kv_row_stride;
            device const T* v2 = v_base + ulong(t + 2u) * kv_row_stride;
            device const T* v3 = v_base + ulong(t + 3u) * kv_row_stride;

            acc0 = fma(w3, float(v3[lane]), fma(w2, float(v2[lane]), fma(w1, float(v1[lane]), fma(w0, float(v0[lane]), acc0))));
            acc1 = fma(w3, float(v3[lane + 32u]), fma(w2, float(v2[lane + 32u]), fma(w1, float(v1[lane + 32u]), fma(w0, float(v0[lane + 32u]), acc1))));
            acc2 = fma(w3, float(v3[lane + 64u]), fma(w2, float(v2[lane + 64u]), fma(w1, float(v1[lane + 64u]), fma(w0, float(v0[lane + 64u]), acc2))));
            acc3 = fma(w3, float(v3[lane + 96u]), fma(w2, float(v2[lane + 96u]), fma(w1, float(v1[lane + 96u]), fma(w0, float(v0[lane + 96u]), acc3))));
            acc4 = fma(w3, float(v3[lane + 128u]), fma(w2, float(v2[lane + 128u]), fma(w1, float(v1[lane + 128u]), fma(w0, float(v0[lane + 128u]), acc4))));
        }
        for (; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * kv_row_stride;
            device const T* vt = v_base + ulong(t) * kv_row_stride;
            const float s = simd_sum(fma(q0, float(kt[lane]), fma(q1, float(kt[lane + 32u]), fma(q2, float(kt[lane + 64u]), fma(q3, float(kt[lane + 96u]), q4 * float(kt[lane + 128u])))))) * scale;
            const float m_new = max(m_sg, s);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
                acc4 *= alpha;
            }
            m_sg = m_new;
            const float w = bidir_exp(s - m_sg);
            l_sg += w;
            acc0 = fma(w, float(vt[lane]), acc0);
            acc1 = fma(w, float(vt[lane + 32u]), acc1);
            acc2 = fma(w, float(vt[lane + 64u]), acc2);
            acc3 = fma(w, float(vt[lane + 96u]), acc3);
            acc4 = fma(w, float(vt[lane + 128u]), acc4);
        }
        tg_acc[sg][lane] = acc0;
        tg_acc[sg][lane + 32u] = acc1;
        tg_acc[sg][lane + 64u] = acc2;
        tg_acc[sg][lane + 96u] = acc3;
        tg_acc[sg][lane + 128u] = acc4;
    } else {
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
            acc[j] = 0.0f;
        }
        for (uint t = k_start; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * kv_row_stride;
            device const T* vt = v_base + ulong(t) * kv_row_stride;
            float dot = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < head_dim) {
                    dot = fma(q_reg[j], float(kt[d]), dot);
                }
            }
            const float s = simd_sum(dot) * scale;
            const float m_new = max(m_sg, s);
            if (l_sg > 0.0f && m_new > m_sg) {
                const float alpha = bidir_exp(m_sg - m_new);
                l_sg *= alpha;
                for (uint j = 0u; j < 8u; ++j) {
                    acc[j] *= alpha;
                }
            }
            m_sg = m_new;
            const float w = bidir_exp(s - m_sg);
            l_sg += w;
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = lane + j * 32u;
                if (d < head_dim) {
                    acc[j] = fma(w, float(vt[d]), acc[j]);
                }
            }
        }
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                tg_acc[sg][d] = acc[j];
            }
        }
    }

    if (lane == 0u) {
        tg_m[sg] = m_sg;
        tg_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_tot = -INFINITY;
    for (uint s = 0u; s < BIDIR_NUM_SG; ++s) {
        if (tg_l[s] > 0.0f) {
            m_tot = max(m_tot, tg_m[s]);
        }
    }
    float l_tot = 0.0f;
    float alpha_sg[BIDIR_NUM_SG];
    for (uint s = 0u; s < BIDIR_NUM_SG; ++s) {
        if (tg_l[s] > 0.0f) {
            const float a = bidir_exp(tg_m[s] - m_tot);
            alpha_sg[s] = a;
            l_tot += tg_l[s] * a;
        } else {
            alpha_sg[s] = 0.0f;
        }
    }
    const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    if (tid < head_dim) {
        float sum = 0.0f;
        for (uint s = 0u; s < BIDIR_NUM_SG; ++s) {
            if (alpha_sg[s] > 0.0f) {
                sum = fma(tg_acc[s][tid], alpha_sg[s], sum);
            }
        }
        out_ptr[tid] = T(sum * inv_l);
    }
}

// Grid: `(num_q_heads, max_seq_len, batch_size)`, 256 threads/TG (8 SG x 32).
// Static TG SRAM: 8,256 B (8.06 KiB).
kernel void bidir_attn_f32(device const float* q [[buffer(0)]],
                           device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]],
                           device const uint* valid_lens [[buffer(3)]],
                           device const uint* cu_seqlens [[buffer(4)]],
                           device float* out [[buffer(5)]],
                           constant BidirAttnParams& p [[buffer(6)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[BIDIR_NUM_SG];
    threadgroup float tg_l[BIDIR_NUM_SG];
    threadgroup float tg_acc[BIDIR_NUM_SG][BIDIR_MAX_FAST_DIM];
    bidir_attn_online_impl<float>(
        q, k, v, valid_lens, cu_seqlens, out, p, tg_m, tg_l, tg_acc, group, tid, sg, lane);
}

// Grid: `(num_q_heads, max_seq_len, batch_size)`, 256 threads/TG (8 SG x 32).
// Static TG SRAM: 8,256 B (8.06 KiB).
kernel void bidir_attn_bf16(device const bfloat* q [[buffer(0)]],
                            device const bfloat* k [[buffer(1)]],
                            device const bfloat* v [[buffer(2)]],
                            device const uint* valid_lens [[buffer(3)]],
                            device const uint* cu_seqlens [[buffer(4)]],
                            device bfloat* out [[buffer(5)]],
                            constant BidirAttnParams& p [[buffer(6)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[BIDIR_NUM_SG];
    threadgroup float tg_l[BIDIR_NUM_SG];
    threadgroup float tg_acc[BIDIR_NUM_SG][BIDIR_MAX_FAST_DIM];
    bidir_attn_online_impl<bfloat>(
        q, k, v, valid_lens, cu_seqlens, out, p, tg_m, tg_l, tg_acc, group, tid, sg, lane);
}

// ---------------------------------------------------------------------------
// 2. Tiled `simdgroup_half8x8` FlashAttention-2 (`BQ = 32, BK = 32`, 128 threads)
// ---------------------------------------------------------------------------

template <uint HEAD_DIM, typename IoT>
static inline void bidir_attn_mma_impl(device const IoT* q,
                                       device const IoT* k,
                                       device const IoT* v,
                                       device const uint* valid_lens,
                                       device const uint* cu_seqlens,
                                       device IoT* out,
                                       constant BidirAttnParams& p,
                                       threadgroup half* shared_kv,
                                       uint3 group,
                                       uint tid,
                                       uint sg,
                                       uint lane) {
    constexpr uint DT = HEAD_DIM / 8u;
    constexpr uint HD_PAD = HEAD_DIM + 8u;
    constexpr uint ROW_VECS = HEAD_DIM / 4u;

    const uint q_head = group.x;
    const uint q_start = group.y * BIDIR_MMA_BQ;
    const uint b = group.z;
    if (b >= p.batch_size || q_head >= p.num_q_heads || p.num_kv_heads == 0u
        || (p.num_q_heads % p.num_kv_heads) != 0u) {
        return;
    }

    uint seg_start = 0u;
    uint seg_cap = 0u;
    uint valid_len = 0u;
    bidir_resolve_segment(valid_lens, cu_seqlens, p, b, seg_start, seg_cap, valid_len);
    if (q_start >= seg_cap) {
        return;
    }

    const ulong q_row_stride = ulong(p.num_q_heads) * ulong(HEAD_DIM);
    const ulong kv_row_stride = ulong(p.num_kv_heads) * ulong(HEAD_DIM);
    const uint q_group_size = p.num_q_heads / p.num_kv_heads;
    const uint kv_head = q_head / q_group_size;

    // Fast exit: cooperatively zero out-of-range query blocks without touching K/V.
    if (q_start >= valid_len) {
        const uint q_rows_out = min(BIDIR_MMA_BQ, seg_cap - q_start);
        const uint total_elems = q_rows_out * HEAD_DIM;
        for (uint idx = tid; idx < total_elems; idx += 128u) {
            const uint r = idx / HEAD_DIM;
            const uint d = idx % HEAD_DIM;
            const ulong out_row = ulong(seg_start) + ulong(q_start + r);
            out[out_row * q_row_stride + ulong(q_head) * ulong(HEAD_DIM) + ulong(d)] = IoT(0.0f);
        }
        return;
    }

    // Apple 8x8 simdgroup_matrix fragment coordinates for `lane`.
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint q_local = q_start + sg * 8u + fm;

    simdgroup_half8x8 Qf[DT];
    simdgroup_matrix<float, 8, 8> Of[DT];
    if (q_local < valid_len) {
        device const IoT* q_row =
            q + (ulong(seg_start) + ulong(q_local)) * q_row_stride + ulong(q_head) * ulong(HEAD_DIM);
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            const float q0 = float(q_row[dt * 8u + fn + 0u]);
            const float q1 = float(q_row[dt * 8u + fn + 1u]);
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) =
                half2(bidir_to_half_clamped(q0), bidir_to_half_clamped(q1));
        }
    } else {
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    // Static TG SRAM passed from kernel entry: 6.50 KiB (d96) / 8.50 KiB (d128) / 10.50 KiB (d160).
    const float scale_log2 = p.scale * BIDIR_LOG2E;

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = 0u; kt < valid_len; kt += BIDIR_MMA_BK) {
        const uint tile_len = min(BIDIR_MMA_BK, valid_len - kt);

        // Step A: load K tile [32, HEAD_DIM] (zero-fill r >= tile_len).
        for (uint idx = tid; idx < BIDIR_MMA_BK * ROW_VECS; idx += 128u) {
            const uint r = idx / ROW_VECS;
            const uint v_i = idx % ROW_VECS;
            half4 val = half4(0.0h);
            if (r < tile_len) {
                device const IoT* k_ptr = k
                    + (ulong(seg_start) + ulong(kt + r)) * kv_row_stride
                    + ulong(kv_head) * ulong(HEAD_DIM)
                    + ulong(v_i * 4u);
                val = half4(bidir_to_half_clamped(float(k_ptr[0])),
                            bidir_to_half_clamped(float(k_ptr[1])),
                            bidir_to_half_clamped(float(k_ptr[2])),
                            bidir_to_half_clamped(float(k_ptr[3])));
            }
            *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + v_i * 4u]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: S[0..3] = Qf @ K^T via direct-lane-load half8x8 MMA.
        simdgroup_matrix<float, 8, 8> S[BIDIR_MMA_KTILES];
        for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
            S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dt = 0u; dt < DT; ++dt) {
            const uint k_col = dt * 8u + fm;
            simdgroup_half8x8 K_frag[BIDIR_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
                const uint k_row = kb * 8u + fn;
                reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                    shared_kv[k_row * HD_PAD + k_col],
                    shared_kv[(k_row + 1u) * HD_PAD + k_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
            }
        }

        float s[8];
        for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
            s[kb * 2u + 0u] = S[kb].thread_elements()[0];
            s[kb * 2u + 1u] = S[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load V tile [32, HEAD_DIM] (zero-fill r >= tile_len) and update softmax.
        for (uint idx = tid; idx < BIDIR_MMA_BK * ROW_VECS; idx += 128u) {
            const uint r = idx / ROW_VECS;
            const uint v_i = idx % ROW_VECS;
            half4 val = half4(0.0h);
            if (r < tile_len) {
                device const IoT* v_ptr = v
                    + (ulong(seg_start) + ulong(kt + r)) * kv_row_stride
                    + ulong(kv_head) * ulong(HEAD_DIM)
                    + ulong(v_i * 4u);
                val = half4(bidir_to_half_clamped(float(v_ptr[0])),
                            bidir_to_half_clamped(float(v_ptr[1])),
                            bidir_to_half_clamped(float(v_ptr[2])),
                            bidir_to_half_clamped(float(v_ptr[3])));
            }
            *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + v_i * 4u]) = val;
        }

        float mx_ = -INFINITY;
        if (kt + BIDIR_MMA_BK <= valid_len) {
            for (uint j = 0u; j < 8u; ++j) {
                s[j] *= scale_log2;
                mx_ = max(mx_, s[j]);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                s[j] = (key < valid_len) ? (s[j] * scale_log2) : -INFINITY;
                mx_ = max(mx_, s[j]);
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m - mn);
        float ps = 0.0f;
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
        simdgroup_half8x8 P[BIDIR_MMA_KTILES];
        for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
            reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
        }
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            const uint v_col = dt * 8u + fn;
            simdgroup_half8x8 V_frag[BIDIR_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
                const uint v_row = kb * 8u + fm;
                reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                    *reinterpret_cast<const threadgroup half2*>(
                        &shared_kv[v_row * HD_PAD + v_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < BIDIR_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_local >= seg_cap) {
        return;
    }
    device IoT* out_row =
        out + (ulong(seg_start) + ulong(q_local)) * q_row_stride + ulong(q_head) * ulong(HEAD_DIM);
    if (q_local >= valid_len) {
        for (uint dt = 0u; dt < DT; ++dt) {
            out_row[dt * 8u + fn + 0u] = IoT(0.0f);
            out_row[dt * 8u + fn + 1u] = IoT(0.0f);
        }
        return;
    }

    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    for (uint dt = 0u; dt < DT; ++dt) {
        out_row[dt * 8u + fn + 0u] = IoT(Of[dt].thread_elements()[0] * inv_l);
        out_row[dt * 8u + fn + 1u] = IoT(Of[dt].thread_elements()[1] * inv_l);
    }
}

#define DEFINE_BIDIR_MMA_KERNEL(NAME, HEAD_DIM, IOT)                                           \
    kernel void NAME(device const IOT* q [[buffer(0)]],                                        \
                     device const IOT* k [[buffer(1)]],                                        \
                     device const IOT* v [[buffer(2)]],                                        \
                     device const uint* valid_lens [[buffer(3)]],                              \
                     device const uint* cu_seqlens [[buffer(4)]],                              \
                     device IOT* out [[buffer(5)]],                                            \
                     constant BidirAttnParams& p [[buffer(6)]],                                \
                     uint3 group [[threadgroup_position_in_grid]],                             \
                     uint tid [[thread_index_in_threadgroup]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                               \
                     uint lane [[thread_index_in_simdgroup]]) {                                \
        threadgroup half shared_kv[BIDIR_MMA_BK * (HEAD_DIM + 8u)];                            \
        bidir_attn_mma_impl<HEAD_DIM, IOT>(                                                    \
            q, k, v, valid_lens, cu_seqlens, out, p, shared_kv, group, tid, sg, lane);         \
    }

DEFINE_BIDIR_MMA_KERNEL(bidir_attn_mma_d96_f32, 96u, float)
DEFINE_BIDIR_MMA_KERNEL(bidir_attn_mma_d128_f32, 128u, float)
DEFINE_BIDIR_MMA_KERNEL(bidir_attn_mma_d160_f32, 160u, float)
DEFINE_BIDIR_MMA_KERNEL(bidir_attn_mma_d96_bf16, 96u, bfloat)
DEFINE_BIDIR_MMA_KERNEL(bidir_attn_mma_d128_bf16, 128u, bfloat)
DEFINE_BIDIR_MMA_KERNEL(bidir_attn_mma_d160_bf16, 160u, bfloat)
