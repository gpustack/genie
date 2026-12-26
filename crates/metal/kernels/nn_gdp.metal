// Model-agnostic Rank-H Gated DeltaProduct (GDP) linear-attention kernels
// (`genie.metallib`, Apple7-Apple11).
//
// Kernels:
// 1. `gdp_conv1d_silu_f32`: causal depthwise conv1d (kernel_size parameterized,
//    fast unrolled path for kernel_size == 4) + SiLU + optional transactional
//    snapshot recording for deferred speculative rollback. Works on either
//    separate Q/K/V buffers or packed `[Q, K, V]` buffers via explicit strides.
// 2. `gdp_step_f32`: decode (`M = 1`) and small-batch (`M >= 1`) non-commutative
//    rank-H Householder recurrence (softplus decay `g_t` applied once per token,
//    sequential `h = 0..H-1` L2-normed key updates, L2-normed query read, and
//    Mamba2 output gate `silu(gate)` preceding per-head `o_norm` RMSNorm),
//    plus optional per-token state snapshot capture.
// 3. `gdp_wy_prefill_f32`: chunked WY-form prefill (`M >= 2`, `L = C * H <= 24`
//    micro-steps/chunk in <= 22 KiB TG SRAM) algebraically equivalent to
//    sequential rank-H Householder updates.
// 4. `gdp_step_tree_f32` & `gdp_commit_state_f32`: non-destructive speculative
//    tree verification (`num_nodes <= 16`) and zero-sync GPU state commit.

#include <metal_stdlib>

using namespace metal;

#define GDP_INLINE inline __attribute__((always_inline))

constant float GDP_L2_EPS = 1e-6f;
constant uint GDP_WY_MAX_STEPS = 24u;
constant uint GDP_TREE_MAX_NODES = 16u;

GDP_INLINE float gdp_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = precise::exp(x);
        return e / (1.0f + e);
    }
}

GDP_INLINE float gdp_silu(float x) {
    return x * gdp_sigmoid(x);
}

// Compute log(g_t) = max(-exp(a_log) * softplus(a_logit + dt_bias), -104.0f).
// Clamping at -104.0f (where exp(-104) == 0.0f in FP32) prevents -Inf - (-Inf) = NaN
// in WY cumulative log-decay differences `g_cum[i] - g_cum[j]`.
GDP_INLINE float gdp_log_decay(float a_logit, float dt_bias, float a_log) {
    float dt = a_logit + dt_bias;
    float sp = max(dt, 0.0f) + log(1.0f + precise::exp(-fabs(dt)));
    return max(-precise::exp(a_log) * sp, -104.0f);
}

// ---------------------------------------------------------------------------
// 1. Causal Depthwise Conv1d + SiLU (`gdp_conv1d_silu_f32`)
// ---------------------------------------------------------------------------

struct GdpConv1dParams {
    uint channels;
    uint tokens;
    uint kernel_size;
    uint input_stride;
    uint output_stride;
    uint snap_stride; // 0 = no snapshots; >0 = floats per token snapshot in `snap_history`
    uint pad0;
    uint pad1;
};

kernel void gdp_conv1d_silu_f32(device const float* input [[buffer(0)]],
                                device const float* weight [[buffer(1)]],
                                device float* history [[buffer(2)]],
                                device float* output [[buffer(3)]],
                                device float* snap_history [[buffer(4)]],
                                constant GdpConv1dParams& p [[buffer(5)]],
                                device const uint* abort_flag [[buffer(6)]],
                                uint ch [[thread_position_in_grid]]) {
    if (*abort_flag != 0u) {
        return;
    }
    if (ch >= p.channels) {
        return;
    }
    uint past = p.kernel_size - 1u;
    device const float* w = weight + ulong(ch) * ulong(p.kernel_size);
    device float* h = history + ulong(ch) * ulong(past);

    if (past == 3u) {
        float h0 = h[0];
        float h1 = h[1];
        float h2 = h[2];
        float w0 = w[0];
        float w1 = w[1];
        float w2 = w[2];
        float w3 = w[3];
        if (p.snap_stride > 0u) {
            device float* s0 = snap_history + ulong(ch) * 3ul;
            s0[0] = h0;
            s0[1] = h1;
            s0[2] = h2;
        }
        for (uint t = 0u; t < p.tokens; ++t) {
            float x = input[ulong(t) * ulong(p.input_stride) + ulong(ch)];
            float y = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
            h0 = h1;
            h1 = h2;
            h2 = x;
            if (p.snap_stride > 0u) {
                device float* sn = snap_history + ulong(t + 1u) * ulong(p.snap_stride) + ulong(ch) * 3ul;
                sn[0] = h0;
                sn[1] = h1;
                sn[2] = h2;
            }
            output[ulong(t) * ulong(p.output_stride) + ulong(ch)] = gdp_silu(y);
        }
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    } else {
        if (p.snap_stride > 0u) {
            device float* s0 = snap_history + ulong(ch) * ulong(past);
            for (uint k = 0u; k < past; ++k) {
                s0[k] = h[k];
            }
        }
        for (uint t = 0u; t < p.tokens; ++t) {
            float x = input[ulong(t) * ulong(p.input_stride) + ulong(ch)];
            float y = x * w[past];
            for (uint k = 0u; k < past; ++k) {
                y = fma(h[k], w[k], y);
            }
            if (past > 0u) {
                for (uint k = 0u; k + 1u < past; ++k) {
                    h[k] = h[k + 1u];
                }
                h[past - 1u] = x;
            }
            if (p.snap_stride > 0u) {
                device float* sn = snap_history + ulong(t + 1u) * ulong(p.snap_stride) + ulong(ch) * ulong(past);
                for (uint k = 0u; k < past; ++k) {
                    sn[k] = h[k];
                }
            }
            output[ulong(t) * ulong(p.output_stride) + ulong(ch)] = gdp_silu(y);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Rank-H Gated DeltaProduct Decode / Sequential Step (`gdp_step_f32`)
// ---------------------------------------------------------------------------

struct GdpStepParams {
    uint num_heads;
    uint dk;
    uint dv;
    uint num_householder;
    uint tokens;
    uint q_stride;
    uint k_stride;
    uint v_stride;
    uint gate_stride;
    uint decay_stride;
    uint beta_stride;
    uint out_stride;
    float eps;
    uint snap_stride; // 0 = no snapshots; >0 = floats per token snapshot in `snap_states`
    uint pad0;
    uint pad1;
};

// 1 threadgroup (`256` threads = 8 simdgroups) per head.
// Fast register-resident path for canonical `dk == 128, dv == 64` (each SG owns
// 8 rows of `S[64, 128]`, each lane holds `8 x float4` = 32 floats in registers);
// general fallback supports arbitrary `dk, dv <= 256`.
kernel void gdp_step_f32(device const float* q_buf [[buffer(0)]],
                         device const float* k_buf [[buffer(1)]],
                         device const float* v_buf [[buffer(2)]],
                         device const float* gate_buf [[buffer(3)]],
                         device const float* decay_buf [[buffer(4)]],
                         device const float* beta_buf [[buffer(5)]],
                         device const float* a_log_buf [[buffer(6)]],
                         device const float* dt_bias_buf [[buffer(7)]],
                         device const float* o_norm_buf [[buffer(8)]],
                         device float* state_buf [[buffer(9)]],
                         device float* out_buf [[buffer(10)]],
                         device float* snap_states [[buffer(11)]],
                         constant GdpStepParams& p [[buffer(12)]],
                         device const uint* abort_flag [[buffer(13)]],
                         uint head [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    if (head >= p.num_heads) {
        return;
    }
    float a_log = a_log_buf[head];
    float dt_bias = dt_bias_buf[head];
    device const float* o_norm = o_norm_buf + ulong(head) * ulong(p.dv);
    ulong head_state_elems = ulong(p.dv) * ulong(p.dk);

    if (p.dk == 128u && p.dv == 64u) {
        threadgroup float tg_y[64];
        device float4* state4 = reinterpret_cast<device float4*>(state_buf + ulong(head) * head_state_elems);
        uint r_base = sg * 8u;
        float4 st0 = state4[(r_base + 0u) * 32u + lane];
        float4 st1 = state4[(r_base + 1u) * 32u + lane];
        float4 st2 = state4[(r_base + 2u) * 32u + lane];
        float4 st3 = state4[(r_base + 3u) * 32u + lane];
        float4 st4 = state4[(r_base + 4u) * 32u + lane];
        float4 st5 = state4[(r_base + 5u) * 32u + lane];
        float4 st6 = state4[(r_base + 6u) * 32u + lane];
        float4 st7 = state4[(r_base + 7u) * 32u + lane];
        if (p.snap_stride > 0u) {
            device float4* sn0 = reinterpret_cast<device float4*>(snap_states + ulong(head) * head_state_elems);
            sn0[(r_base + 0u) * 32u + lane] = st0;
            sn0[(r_base + 1u) * 32u + lane] = st1;
            sn0[(r_base + 2u) * 32u + lane] = st2;
            sn0[(r_base + 3u) * 32u + lane] = st3;
            sn0[(r_base + 4u) * 32u + lane] = st4;
            sn0[(r_base + 5u) * 32u + lane] = st5;
            sn0[(r_base + 6u) * 32u + lane] = st6;
            sn0[(r_base + 7u) * 32u + lane] = st7;
        }

        for (uint t = 0u; t < p.tokens; ++t) {
            float log_g = gdp_log_decay(decay_buf[ulong(t) * ulong(p.decay_stride) + ulong(head)], dt_bias, a_log);
            float dec = precise::exp(log_g);
            st0 *= dec; st1 *= dec; st2 *= dec; st3 *= dec;
            st4 *= dec; st5 *= dec; st6 *= dec; st7 *= dec;

            device const float* kt_head = k_buf + ulong(t) * ulong(p.k_stride) + ulong(head) * ulong(p.num_householder) * 128ul;
            device const float* vt_head = v_buf + ulong(t) * ulong(p.v_stride) + ulong(head) * ulong(p.num_householder) * 64ul;
            device const float* bt_head = beta_buf + ulong(t) * ulong(p.beta_stride) + ulong(head) * ulong(p.num_householder);

            for (uint h = 0u; h < p.num_householder; ++h) {
                device const float4* k4p = reinterpret_cast<device const float4*>(kt_head + ulong(h) * 128ul);
                float4 k4 = k4p[lane];
                float kn2 = simd_sum(dot(k4, k4));
                k4 *= rsqrt(kn2 + GDP_L2_EPS);
                float beta = gdp_sigmoid(bt_head[h]);
                device const float* vp = vt_head + ulong(h) * 64ul;
                st0 = fma(k4, beta * (vp[r_base + 0u] - simd_sum(dot(st0, k4))), st0);
                st1 = fma(k4, beta * (vp[r_base + 1u] - simd_sum(dot(st1, k4))), st1);
                st2 = fma(k4, beta * (vp[r_base + 2u] - simd_sum(dot(st2, k4))), st2);
                st3 = fma(k4, beta * (vp[r_base + 3u] - simd_sum(dot(st3, k4))), st3);
                st4 = fma(k4, beta * (vp[r_base + 4u] - simd_sum(dot(st4, k4))), st4);
                st5 = fma(k4, beta * (vp[r_base + 5u] - simd_sum(dot(st5, k4))), st5);
                st6 = fma(k4, beta * (vp[r_base + 6u] - simd_sum(dot(st6, k4))), st6);
                st7 = fma(k4, beta * (vp[r_base + 7u] - simd_sum(dot(st7, k4))), st7);
            }

            if (p.snap_stride > 0u) {
                device float4* snt = reinterpret_cast<device float4*>(
                    snap_states + ulong(t + 1u) * ulong(p.snap_stride) + ulong(head) * head_state_elems);
                snt[(r_base + 0u) * 32u + lane] = st0;
                snt[(r_base + 1u) * 32u + lane] = st1;
                snt[(r_base + 2u) * 32u + lane] = st2;
                snt[(r_base + 3u) * 32u + lane] = st3;
                snt[(r_base + 4u) * 32u + lane] = st4;
                snt[(r_base + 5u) * 32u + lane] = st5;
                snt[(r_base + 6u) * 32u + lane] = st6;
                snt[(r_base + 7u) * 32u + lane] = st7;
            }

            device const float4* q4p = reinterpret_cast<device const float4*>(
                q_buf + ulong(t) * ulong(p.q_stride) + ulong(head) * 128ul);
            float4 q4 = q4p[lane];
            float qn2 = simd_sum(dot(q4, q4));
            float q_scale = rsqrt((qn2 + GDP_L2_EPS) * 128.0f);
            device const float* gp = gate_buf + ulong(t) * ulong(p.gate_stride) + ulong(head) * 64ul;
            float y0 = simd_sum(dot(st0, q4)) * q_scale;
            float y1 = simd_sum(dot(st1, q4)) * q_scale;
            float y2 = simd_sum(dot(st2, q4)) * q_scale;
            float y3 = simd_sum(dot(st3, q4)) * q_scale;
            float y4 = simd_sum(dot(st4, q4)) * q_scale;
            float y5 = simd_sum(dot(st5, q4)) * q_scale;
            float y6 = simd_sum(dot(st6, q4)) * q_scale;
            float y7 = simd_sum(dot(st7, q4)) * q_scale;
            if (lane == 0u) {
                tg_y[r_base + 0u] = y0 * gdp_silu(gp[r_base + 0u]);
                tg_y[r_base + 1u] = y1 * gdp_silu(gp[r_base + 1u]);
                tg_y[r_base + 2u] = y2 * gdp_silu(gp[r_base + 2u]);
                tg_y[r_base + 3u] = y3 * gdp_silu(gp[r_base + 3u]);
                tg_y[r_base + 4u] = y4 * gdp_silu(gp[r_base + 4u]);
                tg_y[r_base + 5u] = y5 * gdp_silu(gp[r_base + 5u]);
                tg_y[r_base + 6u] = y6 * gdp_silu(gp[r_base + 6u]);
                tg_y[r_base + 7u] = y7 * gdp_silu(gp[r_base + 7u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float o0 = tg_y[lane];
                float o1 = tg_y[lane + 32u];
                float sq = simd_sum(o0 * o0 + o1 * o1);
                float inv = rsqrt(sq / 64.0f + p.eps);
                device float* op = out_buf + ulong(t) * ulong(p.out_stride) + ulong(head) * 64ul;
                op[lane] = o0 * inv * o_norm[lane];
                op[lane + 32u] = o1 * inv * o_norm[lane + 32u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        state4[(r_base + 0u) * 32u + lane] = st0;
        state4[(r_base + 1u) * 32u + lane] = st1;
        state4[(r_base + 2u) * 32u + lane] = st2;
        state4[(r_base + 3u) * 32u + lane] = st3;
        state4[(r_base + 4u) * 32u + lane] = st4;
        state4[(r_base + 5u) * 32u + lane] = st5;
        state4[(r_base + 6u) * 32u + lane] = st6;
        state4[(r_base + 7u) * 32u + lane] = st7;
        return;
    }

    // General `(dk, dv)` fallback (`dk <= 256, dv <= 256`) for arbitrary test/model shapes.
    threadgroup float tg_k[256];
    threadgroup float tg_y[256];
    threadgroup float tg_red[8];
    device float* state = state_buf + ulong(head) * head_state_elems;

    if (p.snap_stride > 0u) {
        device float* sn0 = snap_states + ulong(head) * head_state_elems;
        for (ulong idx = tid; idx < head_state_elems; idx += 256ul) {
            sn0[idx] = state[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint t = 0u; t < p.tokens; ++t) {
        float log_g = gdp_log_decay(decay_buf[ulong(t) * ulong(p.decay_stride) + ulong(head)], dt_bias, a_log);
        float dec = precise::exp(log_g);
        for (ulong idx = tid; idx < head_state_elems; idx += 256ul) {
            state[idx] *= dec;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* kt_head = k_buf + ulong(t) * ulong(p.k_stride) + ulong(head) * ulong(p.num_householder) * ulong(p.dk);
        device const float* vt_head = v_buf + ulong(t) * ulong(p.v_stride) + ulong(head) * ulong(p.num_householder) * ulong(p.dv);
        device const float* bt_head = beta_buf + ulong(t) * ulong(p.beta_stride) + ulong(head) * ulong(p.num_householder);

        for (uint h = 0u; h < p.num_householder; ++h) {
            device const float* kp = kt_head + ulong(h) * ulong(p.dk);
            float local_sq = 0.0f;
            if (tid < p.dk) {
                float kv = kp[tid];
                tg_k[tid] = kv;
                local_sq = kv * kv;
            }
            float sg_sq = simd_sum(local_sq);
            if (lane == 0u) {
                tg_red[sg] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kn2 = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                      + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
            float inv_k = rsqrt(kn2 + GDP_L2_EPS);
            if (tid < p.dk) {
                tg_k[tid] *= inv_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = gdp_sigmoid(bt_head[h]);
            device const float* vp = vt_head + ulong(h) * ulong(p.dv);
            for (uint vi = sg; vi < p.dv; vi += 8u) {
                device float* s_row = state + ulong(vi) * ulong(p.dk);
                float d = 0.0f;
                for (uint ki = lane; ki < p.dk; ki += 32u) {
                    d = fma(s_row[ki], tg_k[ki], d);
                }
                float pred = simd_sum(d);
                float delta = beta * (vp[vi] - pred);
                for (uint ki = lane; ki < p.dk; ki += 32u) {
                    s_row[ki] = fma(delta, tg_k[ki], s_row[ki]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.snap_stride > 0u) {
            device float* snt = snap_states + ulong(t + 1u) * ulong(p.snap_stride) + ulong(head) * head_state_elems;
            for (ulong idx = tid; idx < head_state_elems; idx += 256ul) {
                snt[idx] = state[idx];
            }
        }

        device const float* qp = q_buf + ulong(t) * ulong(p.q_stride) + ulong(head) * ulong(p.dk);
        float q_sq = 0.0f;
        if (tid < p.dk) {
            float qv = qp[tid];
            tg_k[tid] = qv;
            q_sq = qv * qv;
        }
        float sg_qsq = simd_sum(q_sq);
        if (lane == 0u) {
            tg_red[sg] = sg_qsq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float qn2 = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                  + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        float q_scale = rsqrt((qn2 + GDP_L2_EPS) * float(p.dk));

        device const float* gp = gate_buf + ulong(t) * ulong(p.gate_stride) + ulong(head) * ulong(p.dv);
        for (uint vi = sg; vi < p.dv; vi += 8u) {
            device const float* s_row = state + ulong(vi) * ulong(p.dk);
            float d = 0.0f;
            for (uint ki = lane; ki < p.dk; ki += 32u) {
                d = fma(s_row[ki], tg_k[ki], d);
            }
            float yv = simd_sum(d) * q_scale;
            if (lane == 0u) {
                tg_y[vi] = yv * gdp_silu(gp[vi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float y_sq = 0.0f;
        if (tid < p.dv) {
            float yv = tg_y[tid];
            y_sq = yv * yv;
        }
        float sg_ysq = simd_sum(y_sq);
        if (lane == 0u) {
            tg_red[sg] = sg_ysq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ysq = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                      + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        float inv_y = rsqrt(tot_ysq / float(p.dv) + p.eps);
        if (tid < p.dv) {
            out_buf[ulong(t) * ulong(p.out_stride) + ulong(head) * ulong(p.dv) + ulong(tid)] =
                tg_y[tid] * inv_y * o_norm[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 3. Chunked WY-Form Rank-H GDP Prefill (`gdp_wy_prefill_f32`)
// ---------------------------------------------------------------------------
// Processes `chunk_tokens = max(1, 24 / num_householder)` tokens per chunk
// (`L = chunk_tokens * num_householder <= 24` micro-steps).
// Algebraically identical to `gdp_step_f32`:
//   - micro-step `s = t * H + h` carries `log_g[s] = (h == 0) ? log(g_t) : 0`.
//   - TG SRAM footprint for `dk = 128, dv = 64, L <= 24`:
//     `k_sh[24][128]` (12 KiB) + `v_sh[24][64]` (6 KiB) + `a_sh[24][24]` (2.25 KiB)
//     + scalars (~0.5 KiB) = `20.75 KiB < 32 KiB`.

kernel void gdp_wy_prefill_f32(device const float* q_buf [[buffer(0)]],
                               device const float* k_buf [[buffer(1)]],
                               device const float* v_buf [[buffer(2)]],
                               device const float* gate_buf [[buffer(3)]],
                               device const float* decay_buf [[buffer(4)]],
                               device const float* beta_buf [[buffer(5)]],
                               device const float* a_log_buf [[buffer(6)]],
                               device const float* dt_bias_buf [[buffer(7)]],
                               device const float* o_norm_buf [[buffer(8)]],
                               device float* state_buf [[buffer(9)]],
                               device float* out_buf [[buffer(10)]],
                               constant GdpStepParams& p [[buffer(11)]],
                               uint head [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (head >= p.num_heads || p.tokens == 0u || p.num_householder == 0u) {
        return;
    }
    if (p.dk != 128u || p.dv != 64u || p.num_householder > GDP_WY_MAX_STEPS) {
        return;
    }

    float a_log = a_log_buf[head];
    float dt_bias = dt_bias_buf[head];
    device const float* o_norm = o_norm_buf + ulong(head) * 64ul;
    ulong head_state_elems = 64ul * 128ul;
    device float4* state4 = reinterpret_cast<device float4*>(state_buf + ulong(head) * head_state_elems);
    uint r_base = sg * 8u;
    float4 st0 = state4[(r_base + 0u) * 32u + lane];
    float4 st1 = state4[(r_base + 1u) * 32u + lane];
    float4 st2 = state4[(r_base + 2u) * 32u + lane];
    float4 st3 = state4[(r_base + 3u) * 32u + lane];
    float4 st4 = state4[(r_base + 4u) * 32u + lane];
    float4 st5 = state4[(r_base + 5u) * 32u + lane];
    float4 st6 = state4[(r_base + 6u) * 32u + lane];
    float4 st7 = state4[(r_base + 7u) * 32u + lane];

    threadgroup float k_sh[GDP_WY_MAX_STEPS * 128u];      // 12 KiB
    threadgroup float v_sh[GDP_WY_MAX_STEPS * 64u];       // 6 KiB
    threadgroup float a_sh[GDP_WY_MAX_STEPS * GDP_WY_MAX_STEPS]; // 2.25 KiB
    threadgroup float g_cum[GDP_WY_MAX_STEPS];            // 96 B
    threadgroup float beta_sh[GDP_WY_MAX_STEPS];          // 96 B
    threadgroup float kq_sh[GDP_WY_MAX_STEPS];            // 96 B
    threadgroup float tg_y[64];                           // 256 B

    uint chunk_max_toks = GDP_WY_MAX_STEPS / p.num_householder;
    uint H = p.num_householder;

    for (uint t_base = 0u; t_base < p.tokens; t_base += chunk_max_toks) {
        uint c_toks = min(chunk_max_toks, p.tokens - t_base);
        uint L = c_toks * H;

        // 1. Load & L2-normalize K[0..L-1], load V[0..L-1], beta[0..L-1], and compute cumulative log-decay G[0..L-1].
        if (tid == 0u) {
            float running_g = 0.0f;
            for (uint t = 0u; t < c_toks; ++t) {
                float lg = gdp_log_decay(
                    decay_buf[ulong(t_base + t) * ulong(p.decay_stride) + ulong(head)],
                    dt_bias,
                    a_log);
                running_g += lg;
                device const float* bt = beta_buf + ulong(t_base + t) * ulong(p.beta_stride) + ulong(head) * ulong(H);
                for (uint h = 0u; h < H; ++h) {
                    uint s = t * H + h;
                    g_cum[s] = running_g;
                    beta_sh[s] = gdp_sigmoid(bt[h]);
                }
            }
        }
        // Normalize each micro-step key using 1 simdgroup per micro-step (`8` SGs in parallel).
        for (uint s = sg; s < L; s += 8u) {
            uint t = s / H;
            uint h = s - t * H;
            device const float4* kp = reinterpret_cast<device const float4*>(
                k_buf + ulong(t_base + t) * ulong(p.k_stride) + (ulong(head) * ulong(H) + ulong(h)) * 128ul);
            float4 kv = kp[lane];
            float inv = rsqrt(simd_sum(dot(kv, kv)) + GDP_L2_EPS);
            kv *= inv;
            reinterpret_cast<threadgroup float4*>(k_sh + s * 128u)[lane] = kv;
        }
        // Load V[0..L-1] (each step has 64 floats).
        for (uint idx = tid; idx < L * 64u; idx += 256u) {
            uint s = idx >> 6u;
            uint vi = idx & 63u;
            uint t = s / H;
            uint h = s - t * H;
            v_sh[idx] = v_buf[ulong(t_base + t) * ulong(p.v_stride) + (ulong(head) * ulong(H) + ulong(h)) * 64ul + ulong(vi)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Build strictly lower-triangular WY matrix `A[i, j] = beta[i] * exp(G[i] - G[j]) * dot(k[i], k[j])`.
        for (uint pair = sg; pair < L * L; pair += 8u) {
            uint i = pair / L;
            uint j = pair - i * L;
            if (i > j) {
                float4 ki = reinterpret_cast<threadgroup const float4*>(k_sh + i * 128u)[lane];
                float4 kj = reinterpret_cast<threadgroup const float4*>(k_sh + j * 128u)[lane];
                float d = simd_sum(dot(ki, kj));
                if (lane == 0u) {
                    a_sh[i * GDP_WY_MAX_STEPS + j] = beta_sh[i] * precise::exp(g_cum[i] - g_cum[j]) * d;
                }
            } else if (lane == 0u) {
                a_sh[i * GDP_WY_MAX_STEPS + j] = 0.0f;
            }
        }

        // 3. Compute initial RHS `v_sh[i, row] = beta[i] * (v[i, row] - exp(G[i]) * dot(S_0[row], k[i]))`.
        for (uint i = 0u; i < L; ++i) {
            float4 ki = reinterpret_cast<threadgroup const float4*>(k_sh + i * 128u)[lane];
            float bi = beta_sh[i];
            float eg = precise::exp(g_cum[i]);
            float d0 = simd_sum(dot(st0, ki));
            float d1 = simd_sum(dot(st1, ki));
            float d2 = simd_sum(dot(st2, ki));
            float d3 = simd_sum(dot(st3, ki));
            float d4 = simd_sum(dot(st4, ki));
            float d5 = simd_sum(dot(st5, ki));
            float d6 = simd_sum(dot(st6, ki));
            float d7 = simd_sum(dot(st7, ki));
            if (lane == 0u) {
                uint base_v = i * 64u + r_base;
                v_sh[base_v + 0u] = bi * (v_sh[base_v + 0u] - eg * d0);
                v_sh[base_v + 1u] = bi * (v_sh[base_v + 1u] - eg * d1);
                v_sh[base_v + 2u] = bi * (v_sh[base_v + 2u] - eg * d2);
                v_sh[base_v + 3u] = bi * (v_sh[base_v + 3u] - eg * d3);
                v_sh[base_v + 4u] = bi * (v_sh[base_v + 4u] - eg * d4);
                v_sh[base_v + 5u] = bi * (v_sh[base_v + 5u] - eg * d5);
                v_sh[base_v + 6u] = bi * (v_sh[base_v + 6u] - eg * d6);
                v_sh[base_v + 7u] = bi * (v_sh[base_v + 7u] - eg * d7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Forward substitution `(I + A) V_new = RHS`, parallel across all `64` value rows!
        if (tid < 64u) {
            uint r = tid;
            for (uint i = 1u; i < L; ++i) {
                float sum = v_sh[i * 64u + r];
                for (uint j = 0u; j < i; ++j) {
                    sum = fma(-a_sh[i * GDP_WY_MAX_STEPS + j], v_sh[j * 64u + r], sum);
                }
                v_sh[i * 64u + r] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Emit outputs for all `c_toks` tokens in this chunk.
        for (uint t = 0u; t < c_toks; ++t) {
            uint s_end = t * H + (H - 1u);
            float g_end = g_cum[s_end];
            device const float4* qp = reinterpret_cast<device const float4*>(
                q_buf + ulong(t_base + t) * ulong(p.q_stride) + ulong(head) * 128ul);
            float4 q4 = qp[lane];
            float q_scale = rsqrt((simd_sum(dot(q4, q4)) + GDP_L2_EPS) * 128.0f);

            // Compute `kq_sh[i] = exp(G[s_end] - G[i]) * dot(k[i], q[t])` across 8 SGs.
            for (uint i = sg; i <= s_end; i += 8u) {
                float4 ki = reinterpret_cast<threadgroup const float4*>(k_sh + i * 128u)[lane];
                float d = simd_sum(dot(ki, q4));
                if (lane == 0u) {
                    kq_sh[i] = precise::exp(g_end - g_cum[i]) * d;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float eg_end = precise::exp(g_end);
            device const float* gp = gate_buf + ulong(t_base + t) * ulong(p.gate_stride) + ulong(head) * 64ul;
            float s0q0 = simd_sum(dot(st0, q4));
            float s0q1 = simd_sum(dot(st1, q4));
            float s0q2 = simd_sum(dot(st2, q4));
            float s0q3 = simd_sum(dot(st3, q4));
            float s0q4 = simd_sum(dot(st4, q4));
            float s0q5 = simd_sum(dot(st5, q4));
            float s0q6 = simd_sum(dot(st6, q4));
            float s0q7 = simd_sum(dot(st7, q4));
            if (lane == 0u) {
                float a0 = eg_end * s0q0, a1 = eg_end * s0q1, a2 = eg_end * s0q2, a3 = eg_end * s0q3;
                float a4 = eg_end * s0q4, a5 = eg_end * s0q5, a6 = eg_end * s0q6, a7 = eg_end * s0q7;
                for (uint i = 0u; i <= s_end; ++i) {
                    float kqi = kq_sh[i];
                    uint vb = i * 64u + r_base;
                    a0 = fma(kqi, v_sh[vb + 0u], a0);
                    a1 = fma(kqi, v_sh[vb + 1u], a1);
                    a2 = fma(kqi, v_sh[vb + 2u], a2);
                    a3 = fma(kqi, v_sh[vb + 3u], a3);
                    a4 = fma(kqi, v_sh[vb + 4u], a4);
                    a5 = fma(kqi, v_sh[vb + 5u], a5);
                    a6 = fma(kqi, v_sh[vb + 6u], a6);
                    a7 = fma(kqi, v_sh[vb + 7u], a7);
                }
                tg_y[r_base + 0u] = (a0 * q_scale) * gdp_silu(gp[r_base + 0u]);
                tg_y[r_base + 1u] = (a1 * q_scale) * gdp_silu(gp[r_base + 1u]);
                tg_y[r_base + 2u] = (a2 * q_scale) * gdp_silu(gp[r_base + 2u]);
                tg_y[r_base + 3u] = (a3 * q_scale) * gdp_silu(gp[r_base + 3u]);
                tg_y[r_base + 4u] = (a4 * q_scale) * gdp_silu(gp[r_base + 4u]);
                tg_y[r_base + 5u] = (a5 * q_scale) * gdp_silu(gp[r_base + 5u]);
                tg_y[r_base + 6u] = (a6 * q_scale) * gdp_silu(gp[r_base + 6u]);
                tg_y[r_base + 7u] = (a7 * q_scale) * gdp_silu(gp[r_base + 7u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float y0 = tg_y[lane];
                float y1 = tg_y[lane + 32u];
                float sq = simd_sum(y0 * y0 + y1 * y1);
                float inv = rsqrt(sq / 64.0f + p.eps);
                device float* op = out_buf + ulong(t_base + t) * ulong(p.out_stride) + ulong(head) * 64ul;
                op[lane] = y0 * inv * o_norm[lane];
                op[lane + 32u] = y1 * inv * o_norm[lane + 32u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 6. Single chunk-end state update: `S_end = exp(G[L-1]) * S_0 + sum_i exp(G[L-1] - G[i]) * V_new[i] * k[i]^T`.
        float g_last = g_cum[L - 1u];
        float dec_last = precise::exp(g_last);
        st0 *= dec_last; st1 *= dec_last; st2 *= dec_last; st3 *= dec_last;
        st4 *= dec_last; st5 *= dec_last; st6 *= dec_last; st7 *= dec_last;
        for (uint i = 0u; i < L; ++i) {
            float4 ki = reinterpret_cast<threadgroup const float4*>(k_sh + i * 128u)[lane];
            float w_decay = precise::exp(g_last - g_cum[i]);
            uint vb = i * 64u + r_base;
            st0 = fma(ki, w_decay * v_sh[vb + 0u], st0);
            st1 = fma(ki, w_decay * v_sh[vb + 1u], st1);
            st2 = fma(ki, w_decay * v_sh[vb + 2u], st2);
            st3 = fma(ki, w_decay * v_sh[vb + 3u], st3);
            st4 = fma(ki, w_decay * v_sh[vb + 4u], st4);
            st5 = fma(ki, w_decay * v_sh[vb + 5u], st5);
            st6 = fma(ki, w_decay * v_sh[vb + 6u], st6);
            st7 = fma(ki, w_decay * v_sh[vb + 7u], st7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    state4[(r_base + 0u) * 32u + lane] = st0;
    state4[(r_base + 1u) * 32u + lane] = st1;
    state4[(r_base + 2u) * 32u + lane] = st2;
    state4[(r_base + 3u) * 32u + lane] = st3;
    state4[(r_base + 4u) * 32u + lane] = st4;
    state4[(r_base + 5u) * 32u + lane] = st5;
    state4[(r_base + 6u) * 32u + lane] = st6;
    state4[(r_base + 7u) * 32u + lane] = st7;
}

// ---------------------------------------------------------------------------
// 4. Speculative / Deferred Tree-Verify (`gdp_step_tree_f32` & `gdp_commit_state_f32`)
// ---------------------------------------------------------------------------

struct GdpTreeParams {
    uint num_heads;
    uint dk;
    uint dv;
    uint num_householder;
    uint num_nodes;
    uint q_stride;
    uint k_stride;
    uint v_stride;
    uint gate_stride;
    uint decay_stride;
    uint beta_stride;
    uint out_stride;
    float eps;
    uint snap_stride; // floats per node snapshot (`num_heads * dv * dk`)
    uint pad0;
    uint pad1;
    int parent[GDP_TREE_MAX_NODES]; // -1 = root (reads live `state_buf`), else `0..node-1`
};

// Non-destructive topological tree verification over `num_nodes <= 16`.
// Reads initial state from `state_buf` (never mutating it!) and writes each
// node's post-step state into `snap_states[node * snap_stride..]`.
kernel void gdp_step_tree_f32(device const float* q_buf [[buffer(0)]],
                              device const float* k_buf [[buffer(1)]],
                              device const float* v_buf [[buffer(2)]],
                              device const float* gate_buf [[buffer(3)]],
                              device const float* decay_buf [[buffer(4)]],
                              device const float* beta_buf [[buffer(5)]],
                              device const float* a_log_buf [[buffer(6)]],
                              device const float* dt_bias_buf [[buffer(7)]],
                              device const float* o_norm_buf [[buffer(8)]],
                              device const float* state_buf [[buffer(9)]],
                              device float* snap_states [[buffer(10)]],
                              device float* out_buf [[buffer(11)]],
                              constant GdpTreeParams& p [[buffer(12)]],
                              device const uint* abort_flag [[buffer(13)]],
                              uint head [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    if (head >= p.num_heads || p.num_nodes == 0u || p.num_nodes > GDP_TREE_MAX_NODES) {
        return;
    }
    float a_log = a_log_buf[head];
    float dt_bias = dt_bias_buf[head];
    device const float* o_norm = o_norm_buf + ulong(head) * ulong(p.dv);
    ulong head_state_elems = ulong(p.dv) * ulong(p.dk);

    if (p.dk == 128u && p.dv == 64u) {
        threadgroup float tg_y[64];
        const uint r_base = sg * 8u;
        float4 st0 = float4(0.0f);
        float4 st1 = float4(0.0f);
        float4 st2 = float4(0.0f);
        float4 st3 = float4(0.0f);
        float4 st4 = float4(0.0f);
        float4 st5 = float4(0.0f);
        float4 st6 = float4(0.0f);
        float4 st7 = float4(0.0f);
        // Track which node's post-update state currently lives in `st0..st7` (`-2` = none,
        // `-1` = root `state_buf`, `>= 0` = snapshot index) so linear chains skip DRAM reloads.
        int loaded_id = -2;

        for (uint node = 0u; node < p.num_nodes; ++node) {
            const int par = p.parent[node];
            if (par != loaded_id) {
                device const float4* src4 = reinterpret_cast<device const float4*>(
                    (par < 0)
                        ? (state_buf + ulong(head) * head_state_elems)
                        : (snap_states + ulong(uint(par)) * ulong(p.snap_stride)
                           + ulong(head) * head_state_elems));
                st0 = src4[(r_base + 0u) * 32u + lane];
                st1 = src4[(r_base + 1u) * 32u + lane];
                st2 = src4[(r_base + 2u) * 32u + lane];
                st3 = src4[(r_base + 3u) * 32u + lane];
                st4 = src4[(r_base + 4u) * 32u + lane];
                st5 = src4[(r_base + 5u) * 32u + lane];
                st6 = src4[(r_base + 6u) * 32u + lane];
                st7 = src4[(r_base + 7u) * 32u + lane];
            }

            float log_g = gdp_log_decay(
                decay_buf[ulong(node) * ulong(p.decay_stride) + ulong(head)], dt_bias, a_log);
            float dec = precise::exp(log_g);
            st0 *= dec; st1 *= dec; st2 *= dec; st3 *= dec;
            st4 *= dec; st5 *= dec; st6 *= dec; st7 *= dec;

            device const float* kt_head = k_buf + ulong(node) * ulong(p.k_stride)
                + ulong(head) * ulong(p.num_householder) * 128ul;
            device const float* vt_head = v_buf + ulong(node) * ulong(p.v_stride)
                + ulong(head) * ulong(p.num_householder) * 64ul;
            device const float* bt_head = beta_buf + ulong(node) * ulong(p.beta_stride)
                + ulong(head) * ulong(p.num_householder);

            for (uint h = 0u; h < p.num_householder; ++h) {
                device const float4* k4p = reinterpret_cast<device const float4*>(
                    kt_head + ulong(h) * 128ul);
                float4 k4 = k4p[lane];
                float kn2 = simd_sum(dot(k4, k4));
                k4 *= rsqrt(kn2 + GDP_L2_EPS);
                float beta = gdp_sigmoid(bt_head[h]);
                device const float* vp = vt_head + ulong(h) * 64ul;
                st0 = fma(k4, beta * (vp[r_base + 0u] - simd_sum(dot(st0, k4))), st0);
                st1 = fma(k4, beta * (vp[r_base + 1u] - simd_sum(dot(st1, k4))), st1);
                st2 = fma(k4, beta * (vp[r_base + 2u] - simd_sum(dot(st2, k4))), st2);
                st3 = fma(k4, beta * (vp[r_base + 3u] - simd_sum(dot(st3, k4))), st3);
                st4 = fma(k4, beta * (vp[r_base + 4u] - simd_sum(dot(st4, k4))), st4);
                st5 = fma(k4, beta * (vp[r_base + 5u] - simd_sum(dot(st5, k4))), st5);
                st6 = fma(k4, beta * (vp[r_base + 6u] - simd_sum(dot(st6, k4))), st6);
                st7 = fma(k4, beta * (vp[r_base + 7u] - simd_sum(dot(st7, k4))), st7);
            }

            device float4* dst4 = reinterpret_cast<device float4*>(
                snap_states + ulong(node) * ulong(p.snap_stride)
                + ulong(head) * head_state_elems);
            dst4[(r_base + 0u) * 32u + lane] = st0;
            dst4[(r_base + 1u) * 32u + lane] = st1;
            dst4[(r_base + 2u) * 32u + lane] = st2;
            dst4[(r_base + 3u) * 32u + lane] = st3;
            dst4[(r_base + 4u) * 32u + lane] = st4;
            dst4[(r_base + 5u) * 32u + lane] = st5;
            dst4[(r_base + 6u) * 32u + lane] = st6;
            dst4[(r_base + 7u) * 32u + lane] = st7;
            loaded_id = int(node);

            device const float4* q4p = reinterpret_cast<device const float4*>(
                q_buf + ulong(node) * ulong(p.q_stride) + ulong(head) * 128ul);
            float4 q4 = q4p[lane];
            float qn2 = simd_sum(dot(q4, q4));
            float q_scale = rsqrt((qn2 + GDP_L2_EPS) * 128.0f);
            device const float* gp = gate_buf + ulong(node) * ulong(p.gate_stride)
                + ulong(head) * 64ul;
            float y0 = simd_sum(dot(st0, q4)) * q_scale;
            float y1 = simd_sum(dot(st1, q4)) * q_scale;
            float y2 = simd_sum(dot(st2, q4)) * q_scale;
            float y3 = simd_sum(dot(st3, q4)) * q_scale;
            float y4 = simd_sum(dot(st4, q4)) * q_scale;
            float y5 = simd_sum(dot(st5, q4)) * q_scale;
            float y6 = simd_sum(dot(st6, q4)) * q_scale;
            float y7 = simd_sum(dot(st7, q4)) * q_scale;
            if (lane == 0u) {
                tg_y[r_base + 0u] = y0 * gdp_silu(gp[r_base + 0u]);
                tg_y[r_base + 1u] = y1 * gdp_silu(gp[r_base + 1u]);
                tg_y[r_base + 2u] = y2 * gdp_silu(gp[r_base + 2u]);
                tg_y[r_base + 3u] = y3 * gdp_silu(gp[r_base + 3u]);
                tg_y[r_base + 4u] = y4 * gdp_silu(gp[r_base + 4u]);
                tg_y[r_base + 5u] = y5 * gdp_silu(gp[r_base + 5u]);
                tg_y[r_base + 6u] = y6 * gdp_silu(gp[r_base + 6u]);
                tg_y[r_base + 7u] = y7 * gdp_silu(gp[r_base + 7u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float o0 = tg_y[lane];
                float o1 = tg_y[lane + 32u];
                float sq = simd_sum(o0 * o0 + o1 * o1);
                float inv = rsqrt(sq / 64.0f + p.eps);
                device float* op = out_buf + ulong(node) * ulong(p.out_stride)
                    + ulong(head) * 64ul;
                op[lane] = o0 * inv * o_norm[lane];
                op[lane + 32u] = o1 * inv * o_norm[lane + 32u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    threadgroup float tg_k[256];
    threadgroup float tg_y[256];
    threadgroup float tg_red[8];

    for (uint node = 0u; node < p.num_nodes; ++node) {
        int par = p.parent[node];
        device const float* src_state = (par < 0)
            ? (state_buf + ulong(head) * head_state_elems)
            : (snap_states + ulong(uint(par)) * ulong(p.snap_stride) + ulong(head) * head_state_elems);
        device float* dst_state = snap_states + ulong(node) * ulong(p.snap_stride) + ulong(head) * head_state_elems;

        float log_g = gdp_log_decay(decay_buf[ulong(node) * ulong(p.decay_stride) + ulong(head)], dt_bias, a_log);
        float dec = precise::exp(log_g);
        for (ulong idx = tid; idx < head_state_elems; idx += 256ul) {
            dst_state[idx] = src_state[idx] * dec;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* kt_head = k_buf + ulong(node) * ulong(p.k_stride) + ulong(head) * ulong(p.num_householder) * ulong(p.dk);
        device const float* vt_head = v_buf + ulong(node) * ulong(p.v_stride) + ulong(head) * ulong(p.num_householder) * ulong(p.dv);
        device const float* bt_head = beta_buf + ulong(node) * ulong(p.beta_stride) + ulong(head) * ulong(p.num_householder);

        for (uint h = 0u; h < p.num_householder; ++h) {
            device const float* kp = kt_head + ulong(h) * ulong(p.dk);
            float local_sq = 0.0f;
            if (tid < p.dk) {
                float kv = kp[tid];
                tg_k[tid] = kv;
                local_sq = kv * kv;
            }
            float sg_sq = simd_sum(local_sq);
            if (lane == 0u) {
                tg_red[sg] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kn2 = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                      + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
            float inv_k = rsqrt(kn2 + GDP_L2_EPS);
            if (tid < p.dk) {
                tg_k[tid] *= inv_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = gdp_sigmoid(bt_head[h]);
            device const float* vp = vt_head + ulong(h) * ulong(p.dv);
            for (uint vi = sg; vi < p.dv; vi += 8u) {
                device float* s_row = dst_state + ulong(vi) * ulong(p.dk);
                float d = 0.0f;
                for (uint ki = lane; ki < p.dk; ki += 32u) {
                    d = fma(s_row[ki], tg_k[ki], d);
                }
                float pred = simd_sum(d);
                float delta = beta * (vp[vi] - pred);
                for (uint ki = lane; ki < p.dk; ki += 32u) {
                    s_row[ki] = fma(delta, tg_k[ki], s_row[ki]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* qp = q_buf + ulong(node) * ulong(p.q_stride) + ulong(head) * ulong(p.dk);
        float q_sq = 0.0f;
        if (tid < p.dk) {
            float qv = qp[tid];
            tg_k[tid] = qv;
            q_sq = qv * qv;
        }
        float sg_qsq = simd_sum(q_sq);
        if (lane == 0u) {
            tg_red[sg] = sg_qsq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float qn2 = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                  + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        float q_scale = rsqrt((qn2 + GDP_L2_EPS) * float(p.dk));

        device const float* gp = gate_buf + ulong(node) * ulong(p.gate_stride) + ulong(head) * ulong(p.dv);
        for (uint vi = sg; vi < p.dv; vi += 8u) {
            device const float* s_row = dst_state + ulong(vi) * ulong(p.dk);
            float d = 0.0f;
            for (uint ki = lane; ki < p.dk; ki += 32u) {
                d = fma(s_row[ki], tg_k[ki], d);
            }
            float yv = simd_sum(d) * q_scale;
            if (lane == 0u) {
                tg_y[vi] = yv * gdp_silu(gp[vi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float y_sq = 0.0f;
        if (tid < p.dv) {
            float yv = tg_y[tid];
            y_sq = yv * yv;
        }
        float sg_ysq = simd_sum(y_sq);
        if (lane == 0u) {
            tg_red[sg] = sg_ysq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_ysq = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                      + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        float inv_y = rsqrt(tot_ysq / float(p.dv) + p.eps);
        if (tid < p.dv) {
            out_buf[ulong(node) * ulong(p.out_stride) + ulong(head) * ulong(p.dv) + ulong(tid)] =
                tg_y[tid] * inv_y * o_norm[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct GdpCommitParams {
    uint elem_count;
    uint snap_stride;
    uint snap_index;
    uint pad0;
};

kernel void gdp_commit_state_f32(device const float* snap_buf [[buffer(0)]],
                                 device float* dst_buf [[buffer(1)]],
                                 constant GdpCommitParams& p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elem_count) {
        return;
    }
    dst_buf[gid] = snap_buf[ulong(p.snap_index) * ulong(p.snap_stride) + ulong(gid)];
}
