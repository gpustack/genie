// Model-agnostic bidirectional multi-head scaled dot-product cross-attention.
//
// Computes unmasked attention for arbitrary `q_rows >= 1`, `kv_rows >= 1`
// (`q_rows != kv_rows` cross-attention as well as `q_rows == kv_rows`
// bidirectional self-attention), `num_heads >= 1`, and `head_dim >= 1`:
//   Q, out: contiguous `[q_rows,  num_heads, head_dim]`
//   K, V:   contiguous `[kv_rows, num_heads, head_dim]`
//
// Execution model:
// - One 256-thread threadgroup (8 simdgroups x 32 lanes) per `(head, q_row)`.
// - The 8 simdgroups split `kv_rows` into contiguous slices and run a
//   numerically stable single-pass online softmax (FP32 accumulation for both
//   `f32` and `bf16` I/O) with 4-key loop pipelining on the `head_dim == 64`
//   and `head_dim == 128` fast paths, plus general `head_dim <= 256` single-pass
//   and `head_dim > 256` chunked fallback.
// - No `[q_rows, kv_rows]` score matrix is ever materialized in device memory.
// - Uses only baseline Metal 3.1 compute features (runs identically on Apple7–
//   Apple11 and Mac2).

#include <metal_stdlib>

using namespace metal;

struct CrossAttnParams {
    uint q_rows;
    uint kv_rows;
    uint num_heads;
    uint head_dim;
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

constexpr constant uint CROSS_ATTN_NUM_SG = 8u;
constexpr constant uint CROSS_ATTN_SIMD_WIDTH = 32u;
constexpr constant uint CROSS_ATTN_MAX_FAST_DIM = 256u;
constexpr constant float CROSS_ATTN_LOG2E = 1.44269504088896340736f;

// Safe base-2 exponential for non-positive shifted logits `diff <= 0.0f` under
// `-ffast-math`. Clamping below -126 avoids subnormal/NaN traps at extreme
// logit scales while preserving full FP32 accuracy for all active weights.
inline float cross_attn_exp(float diff) {
    const float scaled = diff * CROSS_ATTN_LOG2E;
    return (scaled > -126.0f) ? exp2(scaled) : 0.0f;
}

template <typename T>
inline void cross_attn_impl(device const T* q,
                            device const T* k,
                            device const T* v,
                            device T* out,
                            constant CrossAttnParams& params,
                            threadgroup float* tg_m,
                            threadgroup float* tg_l,
                            threadgroup float (*tg_acc)[CROSS_ATTN_MAX_FAST_DIM],
                            uint2 gid,
                            uint tid,
                            uint sg,
                            uint lane) {
    const uint head = gid.x;
    const uint q_row = gid.y;
    const uint q_rows = params.q_rows;
    const uint kv_rows = params.kv_rows;
    const uint num_heads = params.num_heads;
    const uint head_dim = params.head_dim;
    const float scale = params.scale;

    if (q_row >= q_rows || head >= num_heads || kv_rows == 0u || head_dim == 0u) {
        return;
    }

    const ulong row_stride = ulong(num_heads) * ulong(head_dim);
    const ulong head_off = ulong(head) * ulong(head_dim);
    device const T* q_ptr = q + ulong(q_row) * row_stride + head_off;
    device const T* k_base = k + head_off;
    device const T* v_base = v + head_off;
    device T* out_ptr = out + ulong(q_row) * row_stride + head_off;

    const uint chunk = (kv_rows + CROSS_ATTN_NUM_SG - 1u) / CROSS_ATTN_NUM_SG;
    const uint k_start = sg * chunk;
    const uint k_end = min(kv_rows, k_start + chunk);

    // -----------------------------------------------------------------------
    // Primary fast path: `head_dim == 64` (2 elements/lane, 4-key unroll)
    // -----------------------------------------------------------------------
    if (head_dim == 64u) {
        const float q0 = float(q_ptr[lane]);
        const float q1 = float(q_ptr[lane + 32u]);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float m_sg = 0.0f;
        float l_sg = 0.0f;
        bool first = true;

        uint t = k_start;
        for (; t + 3u < k_end; t += 4u) {
            device const T* k0 = k_base + ulong(t + 0u) * row_stride;
            device const T* k1 = k_base + ulong(t + 1u) * row_stride;
            device const T* k2 = k_base + ulong(t + 2u) * row_stride;
            device const T* k3 = k_base + ulong(t + 3u) * row_stride;

            const float d0 = fma(q0, float(k0[lane]), q1 * float(k0[lane + 32u]));
            const float d1 = fma(q0, float(k1[lane]), q1 * float(k1[lane + 32u]));
            const float d2 = fma(q0, float(k2[lane]), q1 * float(k2[lane + 32u]));
            const float d3 = fma(q0, float(k3[lane]), q1 * float(k3[lane + 32u]));

            const float s0 = simd_sum(d0) * scale;
            const float s1 = simd_sum(d1) * scale;
            const float s2 = simd_sum(d2) * scale;
            const float s3 = simd_sum(d3) * scale;

            const float m_blk = max(max(s0, s1), max(s2, s3));
            if (first) {
                m_sg = m_blk;
                first = false;
            } else if (m_blk > m_sg) {
                const float alpha = cross_attn_exp(m_sg - m_blk);
                m_sg = m_blk;
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
            }

            const float w0 = cross_attn_exp(s0 - m_sg);
            const float w1 = cross_attn_exp(s1 - m_sg);
            const float w2 = cross_attn_exp(s2 - m_sg);
            const float w3 = cross_attn_exp(s3 - m_sg);
            l_sg += (w0 + w1) + (w2 + w3);

            device const T* v0 = v_base + ulong(t + 0u) * row_stride;
            device const T* v1 = v_base + ulong(t + 1u) * row_stride;
            device const T* v2 = v_base + ulong(t + 2u) * row_stride;
            device const T* v3 = v_base + ulong(t + 3u) * row_stride;

            acc0 = fma(w0, float(v0[lane]),
                       fma(w1, float(v1[lane]),
                           fma(w2, float(v2[lane]), fma(w3, float(v3[lane]), acc0))));
            acc1 = fma(w0, float(v0[lane + 32u]),
                       fma(w1, float(v1[lane + 32u]),
                           fma(w2, float(v2[lane + 32u]), fma(w3, float(v3[lane + 32u]), acc1))));
        }

        for (; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * row_stride;
            const float dot = fma(q0, float(kt[lane]), q1 * float(kt[lane + 32u]));
            const float s = simd_sum(dot) * scale;
            if (first) {
                m_sg = s;
                first = false;
            } else if (s > m_sg) {
                const float alpha = cross_attn_exp(m_sg - s);
                m_sg = s;
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
            }
            const float w = cross_attn_exp(s - m_sg);
            l_sg += w;
            device const T* vt = v_base + ulong(t) * row_stride;
            acc0 = fma(w, float(vt[lane]), acc0);
            acc1 = fma(w, float(vt[lane + 32u]), acc1);
        }

        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = first ? 0.0f : l_sg;
        }
        if (!first) {
            tg_acc[sg][lane] = acc0;
            tg_acc[sg][lane + 32u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            bool have_max = false;
            float m_global = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    m_global = have_max ? max(m_global, tg_m[s]) : tg_m[s];
                    have_max = true;
                }
            }
            float l_global = 0.0f;
            float out_val = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    const float alpha = cross_attn_exp(tg_m[s] - m_global);
                    l_global += tg_l[s] * alpha;
                    out_val = fma(tg_acc[s][tid], alpha, out_val);
                }
            }
            out_ptr[tid] = T((l_global > 0.0f) ? (out_val / l_global) : 0.0f);
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Fast path: `head_dim == 128` (4 elements/lane, 4-key unroll)
    // -----------------------------------------------------------------------
    if (head_dim == 128u) {
        const float q0 = float(q_ptr[lane]);
        const float q1 = float(q_ptr[lane + 32u]);
        const float q2 = float(q_ptr[lane + 64u]);
        const float q3 = float(q_ptr[lane + 96u]);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        float m_sg = 0.0f;
        float l_sg = 0.0f;
        bool first = true;

        uint t = k_start;
        for (; t + 3u < k_end; t += 4u) {
            device const T* k0 = k_base + ulong(t + 0u) * row_stride;
            device const T* k1 = k_base + ulong(t + 1u) * row_stride;
            device const T* k2 = k_base + ulong(t + 2u) * row_stride;
            device const T* k3 = k_base + ulong(t + 3u) * row_stride;

            const float d0 = fma(q0, float(k0[lane]),
                                 fma(q1, float(k0[lane + 32u]),
                                     fma(q2, float(k0[lane + 64u]), q3 * float(k0[lane + 96u]))));
            const float d1 = fma(q0, float(k1[lane]),
                                 fma(q1, float(k1[lane + 32u]),
                                     fma(q2, float(k1[lane + 64u]), q3 * float(k1[lane + 96u]))));
            const float d2 = fma(q0, float(k2[lane]),
                                 fma(q1, float(k2[lane + 32u]),
                                     fma(q2, float(k2[lane + 64u]), q3 * float(k2[lane + 96u]))));
            const float d3 = fma(q0, float(k3[lane]),
                                 fma(q1, float(k3[lane + 32u]),
                                     fma(q2, float(k3[lane + 64u]), q3 * float(k3[lane + 96u]))));

            const float s0 = simd_sum(d0) * scale;
            const float s1 = simd_sum(d1) * scale;
            const float s2 = simd_sum(d2) * scale;
            const float s3 = simd_sum(d3) * scale;

            const float m_blk = max(max(s0, s1), max(s2, s3));
            if (first) {
                m_sg = m_blk;
                first = false;
            } else if (m_blk > m_sg) {
                const float alpha = cross_attn_exp(m_sg - m_blk);
                m_sg = m_blk;
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
            }

            const float w0 = cross_attn_exp(s0 - m_sg);
            const float w1 = cross_attn_exp(s1 - m_sg);
            const float w2 = cross_attn_exp(s2 - m_sg);
            const float w3 = cross_attn_exp(s3 - m_sg);
            l_sg += (w0 + w1) + (w2 + w3);

            device const T* v0 = v_base + ulong(t + 0u) * row_stride;
            device const T* v1 = v_base + ulong(t + 1u) * row_stride;
            device const T* v2 = v_base + ulong(t + 2u) * row_stride;
            device const T* v3 = v_base + ulong(t + 3u) * row_stride;

            acc0 = fma(w0, float(v0[lane]),
                       fma(w1, float(v1[lane]),
                           fma(w2, float(v2[lane]), fma(w3, float(v3[lane]), acc0))));
            acc1 = fma(w0, float(v0[lane + 32u]),
                       fma(w1, float(v1[lane + 32u]),
                           fma(w2, float(v2[lane + 32u]), fma(w3, float(v3[lane + 32u]), acc1))));
            acc2 = fma(w0, float(v0[lane + 64u]),
                       fma(w1, float(v1[lane + 64u]),
                           fma(w2, float(v2[lane + 64u]), fma(w3, float(v3[lane + 64u]), acc2))));
            acc3 = fma(w0, float(v0[lane + 96u]),
                       fma(w1, float(v1[lane + 96u]),
                           fma(w2, float(v2[lane + 96u]), fma(w3, float(v3[lane + 96u]), acc3))));
        }

        for (; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * row_stride;
            const float dot = fma(q0, float(kt[lane]),
                                  fma(q1, float(kt[lane + 32u]),
                                      fma(q2, float(kt[lane + 64u]), q3 * float(kt[lane + 96u]))));
            const float s = simd_sum(dot) * scale;
            if (first) {
                m_sg = s;
                first = false;
            } else if (s > m_sg) {
                const float alpha = cross_attn_exp(m_sg - s);
                m_sg = s;
                l_sg *= alpha;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
            }
            const float w = cross_attn_exp(s - m_sg);
            l_sg += w;
            device const T* vt = v_base + ulong(t) * row_stride;
            acc0 = fma(w, float(vt[lane]), acc0);
            acc1 = fma(w, float(vt[lane + 32u]), acc1);
            acc2 = fma(w, float(vt[lane + 64u]), acc2);
            acc3 = fma(w, float(vt[lane + 96u]), acc3);
        }

        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = first ? 0.0f : l_sg;
        }
        if (!first) {
            tg_acc[sg][lane] = acc0;
            tg_acc[sg][lane + 32u] = acc1;
            tg_acc[sg][lane + 64u] = acc2;
            tg_acc[sg][lane + 96u] = acc3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            bool have_max = false;
            float m_global = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    m_global = have_max ? max(m_global, tg_m[s]) : tg_m[s];
                    have_max = true;
                }
            }
            float l_global = 0.0f;
            float out_val = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    const float alpha = cross_attn_exp(tg_m[s] - m_global);
                    l_global += tg_l[s] * alpha;
                    out_val = fma(tg_acc[s][tid], alpha, out_val);
                }
            }
            out_ptr[tid] = T((l_global > 0.0f) ? (out_val / l_global) : 0.0f);
        }
        return;
    }

    // -----------------------------------------------------------------------
    // General single-pass path: arbitrary `1 <= head_dim <= 256`
    // -----------------------------------------------------------------------
    if (head_dim <= CROSS_ATTN_MAX_FAST_DIM) {
        const uint n_chunks = (head_dim + CROSS_ATTN_SIMD_WIDTH - 1u) / CROSS_ATTN_SIMD_WIDTH;
        float q_reg[8];
        float acc[8];
        for (uint i = 0u; i < n_chunks; ++i) {
            const uint d = i * CROSS_ATTN_SIMD_WIDTH + lane;
            q_reg[i] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
            acc[i] = 0.0f;
        }

        float m_sg = 0.0f;
        float l_sg = 0.0f;
        bool first = true;

        for (uint t = k_start; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * row_stride;
            float dot = 0.0f;
            for (uint i = 0u; i < n_chunks; ++i) {
                const uint d = i * CROSS_ATTN_SIMD_WIDTH + lane;
                if (d < head_dim) {
                    dot = fma(q_reg[i], float(kt[d]), dot);
                }
            }
            const float s = simd_sum(dot) * scale;
            if (first) {
                m_sg = s;
                first = false;
            } else if (s > m_sg) {
                const float alpha = cross_attn_exp(m_sg - s);
                m_sg = s;
                l_sg *= alpha;
                for (uint i = 0u; i < n_chunks; ++i) {
                    acc[i] *= alpha;
                }
            }
            const float w = cross_attn_exp(s - m_sg);
            l_sg += w;
            device const T* vt = v_base + ulong(t) * row_stride;
            for (uint i = 0u; i < n_chunks; ++i) {
                const uint d = i * CROSS_ATTN_SIMD_WIDTH + lane;
                if (d < head_dim) {
                    acc[i] = fma(w, float(vt[d]), acc[i]);
                }
            }
        }

        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = first ? 0.0f : l_sg;
        }
        if (!first) {
            for (uint i = 0u; i < n_chunks; ++i) {
                const uint d = i * CROSS_ATTN_SIMD_WIDTH + lane;
                if (d < head_dim) {
                    tg_acc[sg][d] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < head_dim) {
            bool have_max = false;
            float m_global = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    m_global = have_max ? max(m_global, tg_m[s]) : tg_m[s];
                    have_max = true;
                }
            }
            float l_global = 0.0f;
            float out_val = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    const float alpha = cross_attn_exp(tg_m[s] - m_global);
                    l_global += tg_l[s] * alpha;
                    out_val = fma(tg_acc[s][tid], alpha, out_val);
                }
            }
            out_ptr[tid] = T((l_global > 0.0f) ? (out_val / l_global) : 0.0f);
        }
        return;
    }

    // -----------------------------------------------------------------------
    // General fallback: `head_dim > 256` (O(1) memory, chunked V accumulation)
    // -----------------------------------------------------------------------
    float m_sg = 0.0f;
    float l_sg = 0.0f;
    bool first = true;
    for (uint t = k_start; t < k_end; ++t) {
        device const T* kt = k_base + ulong(t) * row_stride;
        float dot = 0.0f;
        for (uint d = lane; d < head_dim; d += CROSS_ATTN_SIMD_WIDTH) {
            dot = fma(float(q_ptr[d]), float(kt[d]), dot);
        }
        const float s = simd_sum(dot) * scale;
        if (first) {
            m_sg = s;
            first = false;
        } else if (s > m_sg) {
            const float alpha = cross_attn_exp(m_sg - s);
            m_sg = s;
            l_sg *= alpha;
        }
        l_sg += cross_attn_exp(s - m_sg);
    }

    if (lane == 0u) {
        tg_m[sg] = m_sg;
        tg_l[sg] = first ? 0.0f : l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool have_max = false;
    float m_global = 0.0f;
    for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
        if (tg_l[s] > 0.0f) {
            m_global = have_max ? max(m_global, tg_m[s]) : tg_m[s];
            have_max = true;
        }
    }
    float l_global = 0.0f;
    for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
        if (tg_l[s] > 0.0f) {
            l_global += tg_l[s] * cross_attn_exp(tg_m[s] - m_global);
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    for (uint d_base = 0u; d_base < head_dim; d_base += CROSS_ATTN_MAX_FAST_DIM) {
        const uint tile_d = min(CROSS_ATTN_MAX_FAST_DIM, head_dim - d_base);
        const uint tile_chunks = (tile_d + CROSS_ATTN_SIMD_WIDTH - 1u) / CROSS_ATTN_SIMD_WIDTH;
        float acc[8];
        for (uint i = 0u; i < tile_chunks; ++i) {
            acc[i] = 0.0f;
        }
        for (uint t = k_start; t < k_end; ++t) {
            device const T* kt = k_base + ulong(t) * row_stride;
            float dot = 0.0f;
            for (uint d = lane; d < head_dim; d += CROSS_ATTN_SIMD_WIDTH) {
                dot = fma(float(q_ptr[d]), float(kt[d]), dot);
            }
            const float s = simd_sum(dot) * scale;
            const float w = cross_attn_exp(s - m_global);
            device const T* vt = v_base + ulong(t) * row_stride + d_base;
            for (uint i = 0u; i < tile_chunks; ++i) {
                const uint idx = i * CROSS_ATTN_SIMD_WIDTH + lane;
                if (idx < tile_d) {
                    acc[i] = fma(w, float(vt[idx]), acc[i]);
                }
            }
        }
        if (!first) {
            for (uint i = 0u; i < tile_chunks; ++i) {
                const uint idx = i * CROSS_ATTN_SIMD_WIDTH + lane;
                if (idx < tile_d) {
                    tg_acc[sg][idx] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < tile_d) {
            float sum = 0.0f;
            for (uint s = 0u; s < CROSS_ATTN_NUM_SG; ++s) {
                if (tg_l[s] > 0.0f) {
                    sum += tg_acc[s][tid];
                }
            }
            out_ptr[d_base + tid] = T(sum * inv_l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void cross_attn_f32(device const float* q [[buffer(0)]],
                           device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant CrossAttnParams& params [[buffer(4)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[CROSS_ATTN_NUM_SG];
    threadgroup float tg_l[CROSS_ATTN_NUM_SG];
    threadgroup float tg_acc[CROSS_ATTN_NUM_SG][CROSS_ATTN_MAX_FAST_DIM];
    cross_attn_impl<float>(q, k, v, out, params, tg_m, tg_l, tg_acc, gid, tid, sg, lane);
}

kernel void cross_attn_bf16(device const bfloat* q [[buffer(0)]],
                            device const bfloat* k [[buffer(1)]],
                            device const bfloat* v [[buffer(2)]],
                            device bfloat* out [[buffer(3)]],
                            constant CrossAttnParams& params [[buffer(4)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[CROSS_ATTN_NUM_SG];
    threadgroup float tg_l[CROSS_ATTN_NUM_SG];
    threadgroup float tg_acc[CROSS_ATTN_NUM_SG][CROSS_ATTN_MAX_FAST_DIM];
    cross_attn_impl<bfloat>(q, k, v, out, params, tg_m, tg_l, tg_acc, gid, tid, sg, lane);
}
