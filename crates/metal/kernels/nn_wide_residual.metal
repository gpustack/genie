// Model-agnostic N-Stream Wide Residual kernels (`genie.metallib`, Apple7-Apple11).
//
// Mathematical contract:
// - Read:  `out[t, d] = sum_{s=0..S-1} sigmoid(read_logit[s]) * streams[t, s, d]`
//   (with optional fused RMSNorm: `out = rms_norm(out, norm_weight, eps)`).
// - Write: for each stream `s = 0..S-1`:
//     `keep[s] = 1.0 - max_forget * sigmoid(-retention_logit[s])`
//     `gain[s] = 2.0 * sigmoid(write_logit[s])`
//     `streams[t, s, d] = keep[s] * streams[t, s, d] + gain[s] * (update[t, d] + extra[t, d])`
// - Fused Write + Read + RMSNorm eliminates one full stream DRAM round-trip and
//   GPU barrier between consecutive sublayers.

#include <metal_stdlib>

using namespace metal;

#define WRES_INLINE inline __attribute__((always_inline))

WRES_INLINE float wres_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = precise::exp(x);
        return e / (1.0f + e);
    }
}

struct WideResidualReadParams {
    uint hidden_size;
    uint tokens;
    uint num_streams;
    float eps;
};

struct WideResidualWriteParams {
    uint hidden_size;
    uint tokens;
    uint num_streams;
    uint has_extra;
    float max_forget;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct WideResidualWriteReadNormParams {
    uint hidden_size;
    uint tokens;
    uint num_streams;
    uint has_extra;
    float max_forget;
    float eps;
    uint pad0;
    uint pad1;
};

struct WideResidualReadToF16Params {
    uint hidden_size;
    uint tokens;
    uint num_streams;
    uint padded_rows;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

// ---------------------------------------------------------------------------
// 1. Standalone Wide Residual Read (`wide_residual_read_f32`)
// ---------------------------------------------------------------------------

kernel void wide_residual_read_f32(device const float* streams [[buffer(0)]],
                                   device const float* read_logit [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant WideResidualReadParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint total = p.tokens * p.hidden_size;
    if (gid >= total) {
        return;
    }
    uint tok = gid / p.hidden_size;
    uint d = gid - tok * p.hidden_size;
    device const float* st = streams + ulong(tok) * ulong(p.num_streams) * ulong(p.hidden_size);
    float acc = 0.0f;
    for (uint s = 0u; s < p.num_streams; ++s) {
        float g = wres_sigmoid(read_logit[s]);
        acc = fma(g, st[ulong(s) * ulong(p.hidden_size) + ulong(d)], acc);
    }
    out[gid] = acc;
}

// ---------------------------------------------------------------------------
// 2. Fused Wide Residual Read + RMSNorm (`wide_residual_read_rmsnorm_f32`)
// ---------------------------------------------------------------------------
// 1 threadgroup (`256` threads = 8 simdgroups) per token.

kernel void wide_residual_read_rmsnorm_f32(device const float* streams [[buffer(0)]],
                                           device const float* read_logit [[buffer(1)]],
                                           device const float* norm_weight [[buffer(2)]],
                                           device float* out [[buffer(3)]],
                                           constant WideResidualReadParams& p [[buffer(4)]],
                                           uint tok [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (tok >= p.tokens) {
        return;
    }
    threadgroup float partials[8];
    threadgroup float inv_sh[1];
    device const float* st = streams + ulong(tok) * ulong(p.num_streams) * ulong(p.hidden_size);
    device float* dst = out + ulong(tok) * ulong(p.hidden_size);

    float sum_sq = 0.0f;
    if (p.num_streams == 3u && (p.hidden_size & 3u) == 0u) {
        float g0 = wres_sigmoid(read_logit[0]);
        float g1 = wres_sigmoid(read_logit[1]);
        float g2 = wres_sigmoid(read_logit[2]);
        uint h4 = p.hidden_size >> 2u;
        device const float4* s0 = reinterpret_cast<device const float4*>(st);
        device const float4* s1 = s0 + h4;
        device const float4* s2 = s1 + h4;
        device const float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
        device float4* o4 = reinterpret_cast<device float4*>(dst);

        for (uint i = tid; i < h4; i += 256u) {
            float4 v = fma(float4(g0), s0[i], fma(float4(g1), s1[i], float4(g2) * s2[i]));
            o4[i] = v;
            sum_sq += dot(v, v);
        }
        float sg_sum = simd_sum(sum_sq);
        if (lane == 0u) {
            partials[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0u) {
                inv_sh[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_sh[0];
        for (uint i = tid; i < h4; i += 256u) {
            o4[i] = o4[i] * inv * w4[i];
        }
        return;
    }

    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = 0.0f;
        for (uint s = 0u; s < p.num_streams; ++s) {
            v = fma(wres_sigmoid(read_logit[s]), st[ulong(s) * ulong(p.hidden_size) + ulong(d)], v);
        }
        dst[d] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partials[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            inv_sh[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_sh[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        dst[d] = dst[d] * inv * norm_weight[d];
    }
}

// ---------------------------------------------------------------------------
// 3. Wide Residual Write (`wide_residual_write_f32`)
// ---------------------------------------------------------------------------

kernel void wide_residual_write_f32(device float* streams [[buffer(0)]],
                                    device const float* update [[buffer(1)]],
                                    device const float* extra [[buffer(2)]],
                                    device const float* write_logit [[buffer(3)]],
                                    device const float* retention_logit [[buffer(4)]],
                                    constant WideResidualWriteParams& p [[buffer(5)]],
                                    device const uint* abort_flag [[buffer(6)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (*abort_flag != 0u) {
        return;
    }
    uint total = p.tokens * p.hidden_size;
    if (gid >= total) {
        return;
    }
    uint tok = gid / p.hidden_size;
    uint d = gid - tok * p.hidden_size;
    float u = update[gid];
    if (p.has_extra != 0u) {
        u += extra[gid];
    }
    device float* st = streams + ulong(tok) * ulong(p.num_streams) * ulong(p.hidden_size);
    for (uint s = 0u; s < p.num_streams; ++s) {
        float keep = 1.0f - p.max_forget * wres_sigmoid(-retention_logit[s]);
        float gain = 2.0f * wres_sigmoid(write_logit[s]);
        ulong idx = ulong(s) * ulong(p.hidden_size) + ulong(d);
        st[idx] = fma(keep, st[idx], gain * u);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Write + Next-Sublayer Read + RMSNorm (`wide_residual_write_read_rmsnorm_f32`)
// ---------------------------------------------------------------------------

kernel void wide_residual_write_read_rmsnorm_f32(device float* streams [[buffer(0)]],
                                                 device const float* update [[buffer(1)]],
                                                 device const float* extra [[buffer(2)]],
                                                 device const float* write_logit [[buffer(3)]],
                                                 device const float* retention_logit [[buffer(4)]],
                                                 device const float* read_logit [[buffer(5)]],
                                                 device const float* norm_weight [[buffer(6)]],
                                                 device float* out [[buffer(7)]],
                                                 constant WideResidualWriteReadNormParams& p [[buffer(8)]],
                                                 device const uint* abort_flag [[buffer(9)]],
                                                 uint tok [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    if (tok >= p.tokens) {
        return;
    }
    threadgroup float partials[8];
    threadgroup float inv_sh[1];
    device float* st = streams + ulong(tok) * ulong(p.num_streams) * ulong(p.hidden_size);
    device const float* u_ptr = update + ulong(tok) * ulong(p.hidden_size);
    device const float* e_ptr = extra + ulong(tok) * ulong(p.hidden_size);
    device float* dst = out + ulong(tok) * ulong(p.hidden_size);

    float sum_sq = 0.0f;
    if (p.num_streams == 3u && (p.hidden_size & 3u) == 0u) {
        const float keep0 = 1.0f - p.max_forget * wres_sigmoid(-retention_logit[0]);
        const float keep1 = 1.0f - p.max_forget * wres_sigmoid(-retention_logit[1]);
        const float keep2 = 1.0f - p.max_forget * wres_sigmoid(-retention_logit[2]);
        const float gain0 = 2.0f * wres_sigmoid(write_logit[0]);
        const float gain1 = 2.0f * wres_sigmoid(write_logit[1]);
        const float gain2 = 2.0f * wres_sigmoid(write_logit[2]);
        const float rg0 = wres_sigmoid(read_logit[0]);
        const float rg1 = wres_sigmoid(read_logit[1]);
        const float rg2 = wres_sigmoid(read_logit[2]);
        const uint h4 = p.hidden_size >> 2u;
        device float4* s0 = reinterpret_cast<device float4*>(st);
        device float4* s1 = s0 + h4;
        device float4* s2 = s1 + h4;
        device const float4* u4 = reinterpret_cast<device const float4*>(u_ptr);
        device const float4* e4 = reinterpret_cast<device const float4*>(e_ptr);
        device const float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
        device float4* o4 = reinterpret_cast<device float4*>(dst);
        const bool has_extra = (p.has_extra != 0u);

        for (uint i = tid; i < h4; i += 256u) {
            float4 u = u4[i];
            if (has_extra) {
                u += e4[i];
            }
            float4 ns0 = fma(float4(keep0), s0[i], float4(gain0) * u);
            float4 ns1 = fma(float4(keep1), s1[i], float4(gain1) * u);
            float4 ns2 = fma(float4(keep2), s2[i], float4(gain2) * u);
            s0[i] = ns0;
            s1[i] = ns1;
            s2[i] = ns2;
            float4 v = fma(float4(rg0), ns0, fma(float4(rg1), ns1, float4(rg2) * ns2));
            o4[i] = v;
            sum_sq += dot(v, v);
        }
        float sg_sum = simd_sum(sum_sq);
        if (lane == 0u) {
            partials[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0u) {
                inv_sh[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_sh[0];
        for (uint i = tid; i < h4; i += 256u) {
            o4[i] = o4[i] * inv * w4[i];
        }
        return;
    }

    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float u = u_ptr[d];
        if (p.has_extra != 0u) {
            u += e_ptr[d];
        }
        float v = 0.0f;
        for (uint s = 0u; s < p.num_streams; ++s) {
            float keep = 1.0f - p.max_forget * wres_sigmoid(-retention_logit[s]);
            float gain = 2.0f * wres_sigmoid(write_logit[s]);
            float rg = wres_sigmoid(read_logit[s]);
            ulong idx = ulong(s) * ulong(p.hidden_size) + ulong(d);
            float ns = fma(keep, st[idx], gain * u);
            st[idx] = ns;
            v = fma(rg, ns, v);
        }
        dst[d] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partials[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            inv_sh[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_sh[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        dst[d] = dst[d] * inv * norm_weight[d];
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Wide Residual Read + RMSNorm -> FP32 + Zero-Padded FP16 (`wide_residual_read_rmsnorm_to_f16`)
// ---------------------------------------------------------------------------
// 1 threadgroup (`256` threads = 8 simdgroups) per row up to `padded_rows`.
// Rows `tokens .. padded_rows` zero-pad `out_f16` for Metal 4 TensorOps matmul2d.

kernel void wide_residual_read_rmsnorm_to_f16(device const float* streams [[buffer(0)]],
                                              device const float* read_logit [[buffer(1)]],
                                              device const float* norm_weight [[buffer(2)]],
                                              device float* out_f32 [[buffer(3)]],
                                              device half* out_f16 [[buffer(4)]],
                                              constant WideResidualReadToF16Params& p [[buffer(5)]],
                                              uint tok [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (tok >= p.padded_rows) {
        return;
    }
    device half* dst_f16 = out_f16 + ulong(tok) * ulong(p.hidden_size);
    if (tok >= p.tokens) {
        if ((p.hidden_size & 3u) == 0u) {
            uint h4 = p.hidden_size >> 2u;
            device half4* o16_4 = reinterpret_cast<device half4*>(dst_f16);
            for (uint i = tid; i < h4; i += 256u) {
                o16_4[i] = half4(0.0h);
            }
        } else {
            for (uint d = tid; d < p.hidden_size; d += 256u) {
                dst_f16[d] = half(0.0f);
            }
        }
        return;
    }

    threadgroup float partials[8];
    threadgroup float inv_sh[1];
    device const float* st = streams + ulong(tok) * ulong(p.num_streams) * ulong(p.hidden_size);
    device float* dst_f32 = out_f32 + ulong(tok) * ulong(p.hidden_size);

    float sum_sq = 0.0f;
    if (p.num_streams == 3u && (p.hidden_size & 3u) == 0u) {
        float g0 = wres_sigmoid(read_logit[0]);
        float g1 = wres_sigmoid(read_logit[1]);
        float g2 = wres_sigmoid(read_logit[2]);
        uint h4 = p.hidden_size >> 2u;
        device const float4* s0 = reinterpret_cast<device const float4*>(st);
        device const float4* s1 = s0 + h4;
        device const float4* s2 = s1 + h4;
        device const float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
        device float4* o32_4 = reinterpret_cast<device float4*>(dst_f32);
        device half4* o16_4 = reinterpret_cast<device half4*>(dst_f16);

        for (uint i = tid; i < h4; i += 256u) {
            float4 v = fma(float4(g0), s0[i], fma(float4(g1), s1[i], float4(g2) * s2[i]));
            o32_4[i] = v;
            sum_sq += dot(v, v);
        }
        float sg_sum = simd_sum(sum_sq);
        if (lane == 0u) {
            partials[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0u) {
                inv_sh[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_sh[0];
        for (uint i = tid; i < h4; i += 256u) {
            float4 y = o32_4[i] * inv * w4[i];
            o32_4[i] = y;
            o16_4[i] = half4(y);
        }
        return;
    }

    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = 0.0f;
        for (uint s = 0u; s < p.num_streams; ++s) {
            v = fma(wres_sigmoid(read_logit[s]), st[ulong(s) * ulong(p.hidden_size) + ulong(d)], v);
        }
        dst_f32[d] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partials[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            inv_sh[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_sh[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float y = dst_f32[d] * inv * norm_weight[d];
        dst_f32[d] = y;
        dst_f16[d] = half(y);
    }
}
