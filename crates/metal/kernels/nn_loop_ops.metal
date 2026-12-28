// Metal GPU kernels for looped-block, ShortConv, RelPos attention, and SITU ops (`nn_loop_ops.metal`):
// - Softcapped `SITU` activation (`beta * tanh(clamp(g/beta, -15, 15)) * sigmoid(g) * lb * tanh(clamp(u/lb, -15, 15))`)
//   and final logit softcapping (`cap * tanh(z / cap)`).
// - Parallel causal depthwise `ShortConv` (static + optional head-shared dynamic taps)
//   with an `O(1)` speculative verify ring.
// - Per-head `K` L2 clipping + headless `V` RMSNorm, SWA ring update, and global KV append.
// - Hybrid SWA-1024 ring + global causal GQA attention with `Q`/`R` L2 clipping,
//   `d_rel` relative positional bias, attention sinks, log-position scaling, and sigmoid gate.
// - Rank-`R` tanh gain/forget cross-pass loop controllers (`rms_concat`, fused dense
//   FP32/BF16 mix, and elementwise `apply`).
// - Block depth Attention-Residuals (`AttnRes`) softmax mixing.
// - General-shape `Q4G64`, `BF16`, and `F32` 2D linear projections.

#include <metal_stdlib>

using namespace metal;

#define INK2_INLINE inline __attribute__((always_inline))

INK2_INLINE float ink2_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

INK2_INLINE float4 ink2_bf16x4_to_f32x4(ushort4 raw) {
    return as_type<float4>(uint4(raw) << 16u);
}

// IEEE round-to-nearest-even FP32 -> BF16 (matching `kv_f32_to_bf16` and Rust `f32_to_bf16`).
INK2_INLINE ushort ink2_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

// IEEE-safe clamped `tanh` matching `blocks::moe::SITU_TANH_CLAMP = 15.0`:
// - Preserves `NaN`, `+-0.0f`, and subnormals (`< 0.5 ULP` Taylor below `1/16`).
// - Saturates cleanly to `+-1.0f` for `|x| >= 15.0f` without `exp(2x)` overflow.
INK2_INLINE float ink2_tanh_clamped(float x) {
    if (isnan(x)) {
        return x;
    }
    float ax = fabs(x);
    if (ax < 0.0625f) {
        float x2 = x * x;
        return fma(x * x2, fma(x2, 2.0f / 15.0f, -1.0f / 3.0f), x);
    }
    if (ax >= 15.0f) {
        return copysign(1.0f, x);
    }
    return precise::tanh(x);
}

// IEEE-safe `tanh` without pre-clamping (still saturates to `+-1.0f` for `|x| >= 15.0f`
// because `tanh(15.0) == 1.0f` in binary32).
INK2_INLINE float ink2_tanh_f32(float x) {
    return ink2_tanh_clamped(x);
}

INK2_INLINE float ink2_sigmoid_f32(float x) {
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

INK2_INLINE float ink2_situ_pair(float gate, float up, float gate_softcap, float up_softcap) {
    float sig = ink2_sigmoid_f32(gate);
    float gt = ink2_tanh_clamped(gate / gate_softcap);
    float ut = ink2_tanh_clamped(up / up_softcap);
    return (gate_softcap * gt * sig) * (up_softcap * ut);
}

// ---------------------------------------------------------------------------
// 1. Softcapped SITU Activation & Final Logit Softcap
// ---------------------------------------------------------------------------

struct SituParams {
    uint rows;
    uint cols;
    float gate_softcap;
    float up_softcap;
};

// Interleaved `[rows, 2 * cols]` (`even = gate`, `odd = up`) -> `[rows, cols]`.
kernel void situ_gate_up_f32(device const float* gate_up [[buffer(0)]],
                                      device float* out [[buffer(1)]],
                                      constant SituParams& p [[buffer(2)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.cols || row >= p.rows) {
        return;
    }
    ulong in_idx = (ulong(row) * ulong(p.cols) + ulong(col)) * 2ul;
    float g = gate_up[in_idx];
    float u = gate_up[in_idx + 1ul];
    out[ulong(row) * ulong(p.cols) + ulong(col)] =
        ink2_situ_pair(g, u, p.gate_softcap, p.up_softcap);
}

// Separate `gate[count]` and `up[count]` -> `out[count]`.
kernel void situ_f32(device const float* gate [[buffer(0)]],
                              device const float* up [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant SituParams& p [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    ulong total = ulong(p.rows) * ulong(p.cols);
    if (ulong(tid) >= total) {
        return;
    }
    out[tid] = ink2_situ_pair(gate[tid], up[tid], p.gate_softcap, p.up_softcap);
}

struct LogitSoftcapParams {
    uint count;
    float cap;
    uint pad0;
    uint pad1;
};

kernel void logit_softcap_f32(device const float* src [[buffer(0)]],
                                       device float* dst [[buffer(1)]],
                                       constant LogitSoftcapParams& p [[buffer(2)]],
                                       uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) {
        return;
    }
    float z = src[tid];
    dst[tid] = p.cap * ink2_tanh_f32(z / p.cap);
}

kernel void logit_softcap_vec4_f32(device const float4* src [[buffer(0)]],
                                   device float4* dst [[buffer(1)]],
                                   constant LogitSoftcapParams& p [[buffer(2)]],
                                   uint tid [[thread_position_in_grid]]) {
    uint n4 = p.count >> 2u;
    if (tid >= n4) {
        return;
    }
    float inv_cap = 1.0f / p.cap;
    float4 z = src[tid] * inv_cap;
    dst[tid] = float4(
        p.cap * ink2_tanh_f32(z.x),
        p.cap * ink2_tanh_f32(z.y),
        p.cap * ink2_tanh_f32(z.z),
        p.cap * ink2_tanh_f32(z.w)
    );
}

kernel void add_f32(device const float* a [[buffer(0)]],
                             device const float* b [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& count [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= count) {
        return;
    }
    out[tid] = a[tid] + b[tid];
}

kernel void add_vec4_f32(device const float4* a [[buffer(0)]],
                         device const float4* b [[buffer(1)]],
                         device float4* out [[buffer(2)]],
                         constant uint& count4 [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= count4) {
        return;
    }
    out[tid] = a[tid] + b[tid];
}

kernel void copy_f32(device const float* src [[buffer(0)]],
                     device float* dst [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid >= count) {
        return;
    }
    dst[tid] = src[tid];
}

kernel void copy_vec4_f32(device const float4* src [[buffer(0)]],
                          device float4* dst [[buffer(1)]],
                          constant uint& count4 [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= count4) {
        return;
    }
    dst[tid] = src[tid];
}

// Unpadded IEEE round-to-nearest-even `FP32 -> BF16` copy (`[0..count)` elements, zero tail padding).
kernel void copy_f32_to_bf16_vec4(device const float* src [[buffer(0)]],
                                  device ushort* dst [[buffer(1)]],
                                  constant uint& count [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
    uint base = tid * 4u;
    if (base >= count) {
        return;
    }
    if (base + 3u < count) {
        float4 v = *reinterpret_cast<device const float4*>(src + base);
        *reinterpret_cast<device ushort4*>(dst + base) = ushort4(
            ink2_f32_to_bf16(v.x),
            ink2_f32_to_bf16(v.y),
            ink2_f32_to_bf16(v.z),
            ink2_f32_to_bf16(v.w)
        );
    } else {
        for (uint i = 0u; i < 4u && (base + i) < count; ++i) {
            dst[base + i] = ink2_f32_to_bf16(src[base + i]);
        }
    }
}

// Half-bandwidth `BF16` (`ushort4`) buffer copy (`[0..count)` elements).
kernel void copy_bf16_vec4(device const ushort* src [[buffer(0)]],
                           device ushort* dst [[buffer(1)]],
                           constant uint& count [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    uint base = tid * 4u;
    if (base >= count) {
        return;
    }
    if (base + 3u < count) {
        *reinterpret_cast<device ushort4*>(dst + base) =
            *reinterpret_cast<device const ushort4*>(src + base);
    } else {
        for (uint i = 0u; i < 4u && (base + i) < count; ++i) {
            dst[base + i] = src[base + i];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Parallel Causal Depthwise ShortConv + O(1) Speculative Ring Update
// ---------------------------------------------------------------------------

struct ShortConvParams {
    uint tokens;
    uint channels;
    uint kernel_size;
    uint ring_slots;
    uint step_offset;
    uint num_heads;
    uint has_dyn;
    uint plain_scale;
};

kernel void shortconv_f32(device const float* x [[buffer(0)]],
                                   device float* ring [[buffer(1)]],
                                   device const float* static_w [[buffer(2)]],
                                   device const float* dyn_taps [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   constant ShortConvParams& p [[buffer(5)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    uint ch = gid.x;
    uint b = gid.y;
    if (ch >= p.channels || b >= p.tokens) {
        return;
    }

    uint c = p.channels;
    uint k = p.kernel_size;
    uint t = p.step_offset + b;
    device const float* sw = static_w + ulong(ch) * ulong(k);
    float cur = x[ulong(b) * ulong(c) + ulong(ch)];
    float acc = 0.0f;

    uint head_dim = (p.has_dyn != 0u) ? (c / p.num_heads) : c;
    uint hd_idx = (p.has_dyn != 0u) ? (ch / head_dim) : 0u;
    device const float* dt = (p.has_dyn != 0u)
        ? (dyn_taps + (ulong(b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k))
        : nullptr;

    if (k == 4u) {
        #pragma unroll
        for (uint lag = 0u; lag < 4u; ++lag) {
            float sample = 0.0f;
            if (lag == 0u) {
                sample = cur;
            } else if (b >= lag) {
                sample = x[ulong(b - lag) * ulong(c) + ulong(ch)];
            } else if (t >= lag) {
                uint slot = (t - lag) % p.ring_slots;
                sample = ring[ulong(slot) * ulong(c) + ulong(ch)];
            }
            float w_tap = sw[3u - lag];
            if (p.has_dyn != 0u) {
                w_tap += dt[lag];
            }
            acc = fma(sample, w_tap, acc);
        }
    } else {
        for (uint lag = 0u; lag < k; ++lag) {
            float sample = 0.0f;
            if (lag == 0u) {
                sample = cur;
            } else if (b >= lag) {
                sample = x[ulong(b - lag) * ulong(c) + ulong(ch)];
            } else if (t >= lag) {
                uint slot = (t - lag) % p.ring_slots;
                sample = ring[ulong(slot) * ulong(c) + ulong(ch)];
            }
            float w_tap = sw[k - 1u - lag];
            if (p.has_dyn != 0u) {
                w_tap += dt[lag];
            }
            acc = fma(sample, w_tap, acc);
        }
    }

    float val = acc;
    if (p.plain_scale == 0u) {
        uint terms = (p.has_dyn != 0u) ? (2u * k + 1u) : (k + 1u);
        val = (cur + acc) * rsqrt(float(terms));
    }
    out[ulong(b) * ulong(c) + ulong(ch)] = val;

    // Single-token decode fast path: fuse ring write directly (safe because each
    // channel is owned by one thread and lags `1..k-1` read distinct slots).
    if (p.tokens == 1u) {
        uint dst_slot = t % p.ring_slots;
        ring[ulong(dst_slot) * ulong(c) + ulong(ch)] = cur;
    }
}

struct ShortConvRingUpdateParams {
    uint tokens;
    uint channels;
    uint ring_slots;
    uint step_offset;
};

kernel void shortconv_update_ring_f32(device const float* x [[buffer(0)]],
                                               device float* ring [[buffer(1)]],
                                               constant ShortConvRingUpdateParams& p [[buffer(2)]],
                                               uint2 gid [[thread_position_in_grid]]) {
    uint ch = gid.x;
    uint tail_len = min(p.tokens, p.ring_slots);
    uint idx = gid.y;
    if (ch >= p.channels || idx >= tail_len) {
        return;
    }
    uint b = (p.tokens - tail_len) + idx;
    uint slot = (p.step_offset + b) % p.ring_slots;
    ring[ulong(slot) * ulong(p.channels) + ulong(ch)] =
        x[ulong(b) * ulong(p.channels) + ulong(ch)];
}

kernel void shortconv_update_ring_vec4_f32(device const float4* x4 [[buffer(0)]],
                                           device float4* ring4 [[buffer(1)]],
                                           constant ShortConvRingUpdateParams& p [[buffer(2)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x;
    uint d4_total = p.channels >> 2u;
    uint tail_len = min(p.tokens, p.ring_slots);
    uint idx = gid.y;
    if (d4 >= d4_total || idx >= tail_len) {
        return;
    }
    uint b = (p.tokens - tail_len) + idx;
    uint slot = (p.step_offset + b) % p.ring_slots;
    ulong stride4 = ulong(d4_total);
    ring4[ulong(slot) * stride4 + ulong(d4)] = x4[ulong(b) * stride4 + ulong(d4)];
}

// Coalesced float4 causal ShortConv (`channels % 4 == 0 && kernel_size == 4 && has_dyn == 0`)
// for multi-row prefill (`tokens > 1`), cutting thread count and global transactions 4x.
kernel void shortconv_vec4_f32(device const float4* x4 [[buffer(0)]],
                               device const float4* ring4 [[buffer(1)]],
                               device const float4* static_w4 [[buffer(2)]],
                               device float4* out4 [[buffer(4)]],
                               constant ShortConvParams& p [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x;
    uint b = gid.y;
    uint d4_total = p.channels >> 2u;
    if (d4 >= d4_total || b >= p.tokens) {
        return;
    }
    ulong stride4 = ulong(d4_total);
    ulong col4 = ulong(d4);
    uint t = p.step_offset + b;

    device const float4* sw4 = static_w4 + col4 * 4ul;
    float4 c0 = sw4[0], c1 = sw4[1], c2 = sw4[2], c3 = sw4[3];
    float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
    float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

    float4 cur4 = x4[ulong(b) * stride4 + col4];
    float4 s1 = (b >= 1u) ? x4[ulong(b - 1u) * stride4 + col4]
              : ((t >= 1u) ? ring4[ulong((t - 1u) % p.ring_slots) * stride4 + col4] : float4(0.0f));
    float4 s2 = (b >= 2u) ? x4[ulong(b - 2u) * stride4 + col4]
              : ((t >= 2u) ? ring4[ulong((t - 2u) % p.ring_slots) * stride4 + col4] : float4(0.0f));
    float4 s3 = (b >= 3u) ? x4[ulong(b - 3u) * stride4 + col4]
              : ((t >= 3u) ? ring4[ulong((t - 3u) % p.ring_slots) * stride4 + col4] : float4(0.0f));

    float4 acc4 = fma(cur4, sw0, fma(s1, sw1, fma(s2, sw2, s3 * sw3)));
    float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * rsqrt(5.0f)) : acc4;
    out4[ulong(b) * stride4 + col4] = val4;
}

kernel void shortconv_residual_vec4_f32(device const float4* x4 [[buffer(0)]],
                                        device const float4* ring4 [[buffer(1)]],
                                        device const float4* static_w4 [[buffer(2)]],
                                        device const float4* residual4 [[buffer(4)]],
                                        device float4* out4 [[buffer(5)]],
                                        constant ShortConvParams& p [[buffer(6)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x;
    uint b = gid.y;
    uint d4_total = p.channels >> 2u;
    if (d4 >= d4_total || b >= p.tokens) {
        return;
    }
    ulong stride4 = ulong(d4_total);
    ulong col4 = ulong(d4);
    uint t = p.step_offset + b;

    device const float4* sw4 = static_w4 + col4 * 4ul;
    float4 c0 = sw4[0], c1 = sw4[1], c2 = sw4[2], c3 = sw4[3];
    float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
    float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

    ulong idx4 = ulong(b) * stride4 + col4;
    float4 cur4 = x4[idx4];
    float4 s1 = (b >= 1u) ? x4[ulong(b - 1u) * stride4 + col4]
              : ((t >= 1u) ? ring4[ulong((t - 1u) % p.ring_slots) * stride4 + col4] : float4(0.0f));
    float4 s2 = (b >= 2u) ? x4[ulong(b - 2u) * stride4 + col4]
              : ((t >= 2u) ? ring4[ulong((t - 2u) % p.ring_slots) * stride4 + col4] : float4(0.0f));
    float4 s3 = (b >= 3u) ? x4[ulong(b - 3u) * stride4 + col4]
              : ((t >= 3u) ? ring4[ulong((t - 3u) % p.ring_slots) * stride4 + col4] : float4(0.0f));

    float4 acc4 = fma(cur4, sw0, fma(s1, sw1, fma(s2, sw2, s3 * sw3)));
    float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * rsqrt(5.0f)) : acc4;
    out4[idx4] = residual4[idx4] + val4;
}

// Fused ShortConv + residual add (`out = residual + shortconv(x)`) for multi-row prefill.
kernel void shortconv_residual_f32(device const float* x [[buffer(0)]],
                                   device float* ring [[buffer(1)]],
                                   device const float* static_w [[buffer(2)]],
                                   device const float* dyn_taps [[buffer(3)]],
                                   device const float* residual [[buffer(4)]],
                                   device float* out [[buffer(5)]],
                                   constant ShortConvParams& p [[buffer(6)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    uint ch = gid.x;
    uint b = gid.y;
    if (ch >= p.channels || b >= p.tokens) {
        return;
    }

    uint c = p.channels;
    uint k = p.kernel_size;
    uint t = p.step_offset + b;
    device const float* sw = static_w + ulong(ch) * ulong(k);
    float cur = x[ulong(b) * ulong(c) + ulong(ch)];
    float acc = 0.0f;

    uint head_dim = (p.has_dyn != 0u) ? (c / p.num_heads) : c;
    uint hd_idx = (p.has_dyn != 0u) ? (ch / head_dim) : 0u;
    device const float* dt = (p.has_dyn != 0u)
        ? (dyn_taps + (ulong(b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k))
        : nullptr;

    if (k == 4u) {
        #pragma unroll
        for (uint lag = 0u; lag < 4u; ++lag) {
            float sample = 0.0f;
            if (lag == 0u) {
                sample = cur;
            } else if (b >= lag) {
                sample = x[ulong(b - lag) * ulong(c) + ulong(ch)];
            } else if (t >= lag) {
                uint slot = (t - lag) % p.ring_slots;
                sample = ring[ulong(slot) * ulong(c) + ulong(ch)];
            }
            float w_tap = sw[3u - lag];
            if (p.has_dyn != 0u) {
                w_tap += dt[lag];
            }
            acc = fma(sample, w_tap, acc);
        }
    } else {
        for (uint lag = 0u; lag < k; ++lag) {
            float sample = 0.0f;
            if (lag == 0u) {
                sample = cur;
            } else if (b >= lag) {
                sample = x[ulong(b - lag) * ulong(c) + ulong(ch)];
            } else if (t >= lag) {
                uint slot = (t - lag) % p.ring_slots;
                sample = ring[ulong(slot) * ulong(c) + ulong(ch)];
            }
            float w_tap = sw[k - 1u - lag];
            if (p.has_dyn != 0u) {
                w_tap += dt[lag];
            }
            acc = fma(sample, w_tap, acc);
        }
    }

    float val = acc;
    if (p.plain_scale == 0u) {
        uint terms = (p.has_dyn != 0u) ? (2u * k + 1u) : (k + 1u);
        val = (cur + acc) * rsqrt(float(terms));
    }
    ulong idx = ulong(b) * ulong(c) + ulong(ch);
    out[idx] = residual[idx] + val;

    if (p.tokens == 1u) {
        uint dst_slot = t % p.ring_slots;
        ring[ulong(dst_slot) * ulong(c) + ulong(ch)] = cur;
    }
}

struct ShortConvBatchedParams {
    uint channels;
    uint kernel_size;
    uint num_heads;
    uint has_dyn;
    uint plain_scale;
    uint add_residual;
    uint num_lanes;
    uint use_vec4;
};

// Multi-lane (`1..=8`) shift-register causal ShortConv + fused ring state update
// + optional residual add for small-batch decode and speculative verification (`rows <= 16`).
// Preloads historical lags from `ring` into registers before writing any new ring slots,
// eliminating `shortconv_update_ring_f32` and per-lane dispatch loops without data races.
kernel void shortconv_batched_f32(device const float* x [[buffer(0)]],
                                  device const float* static_w [[buffer(1)]],
                                  device const float* dyn_taps [[buffer(2)]],
                                  device const float* residual [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  device float* ring0 [[buffer(5)]],
                                  device float* ring1 [[buffer(6)]],
                                  device float* ring2 [[buffer(7)]],
                                  device float* ring3 [[buffer(8)]],
                                  device float* ring4 [[buffer(9)]],
                                  device float* ring5 [[buffer(10)]],
                                  device float* ring6 [[buffer(11)]],
                                  device float* ring7 [[buffer(12)]],
                                  constant ShortConvBatchedParams& p [[buffer(13)]],
                                  constant uint4* lane_meta [[buffer(14)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tg_size [[threads_per_threadgroup]]) {
    uint lane_idx = group.y;
    if (lane_idx >= p.num_lanes) {
        return;
    }
    // Fast float4 path when `p.use_vec4 != 0` (`channels % 4 == 0 && kernel_size == 4 && has_dyn == 0`).
    if (p.use_vec4 != 0u) {
        uint d4 = group.x * tg_size.x + tid;
        uint d4_total = p.channels >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        uint4 meta = lane_meta[lane_idx];
        uint row_off = meta.x;
        uint rows = meta.y;
        uint ring_slots = meta.z;
        uint step_off = meta.w;
        if (rows == 0u) {
            return;
        }
        device float* ring = ring0;
        switch (lane_idx) {
            case 1u: ring = ring1; break;
            case 2u: ring = ring2; break;
            case 3u: ring = ring3; break;
            case 4u: ring = ring4; break;
            case 5u: ring = ring5; break;
            case 6u: ring = ring6; break;
            case 7u: ring = ring7; break;
            default: break;
        }
        device const float4* sw4 = reinterpret_cast<device const float4*>(static_w) + ulong(d4) * 4ul;
        float4 c0 = sw4[0], c1 = sw4[1], c2 = sw4[2], c3 = sw4[3];
        float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
        float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
        float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
        float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);
        float norm_scale = (p.plain_scale == 0u) ? rsqrt(5.0f) : 1.0f;

        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        device const float4* res4 = reinterpret_cast<device const float4*>(residual);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        device float4* ring4 = reinterpret_cast<device float4*>(ring);
        ulong stride4 = ulong(d4_total);
        ulong col4 = ulong(d4);

        float4 prev1 = (step_off >= 1u) ? ring4[ulong((step_off - 1u) % ring_slots) * stride4 + col4] : float4(0.0f);
        float4 prev2 = (step_off >= 2u) ? ring4[ulong((step_off - 2u) % ring_slots) * stride4 + col4] : float4(0.0f);
        float4 prev3 = (step_off >= 3u) ? ring4[ulong((step_off - 3u) % ring_slots) * stride4 + col4] : float4(0.0f);

        for (uint b = 0u; b < rows; ++b) {
            ulong idx4 = ulong(row_off + b) * stride4 + col4;
            float4 cur4 = x4[idx4];
            float4 acc4 = fma(cur4, sw0, fma(prev1, sw1, fma(prev2, sw2, prev3 * sw3)));
            float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;
            if (p.add_residual != 0u) {
                val4 += res4[idx4];
            }
            out4[idx4] = val4;
            if (b + ring_slots >= rows) {
                uint dst_slot = (step_off + b) % ring_slots;
                ring4[ulong(dst_slot) * stride4 + col4] = cur4;
            }
            prev3 = prev2;
            prev2 = prev1;
            prev1 = cur4;
        }
        return;
    }

    uint ch = group.x * 256u + tid;
    if (ch >= p.channels) {
        return;
    }
    uint4 meta = lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    uint ring_slots = meta.z;
    uint step_off = meta.w;
    if (rows == 0u) {
        return;
    }

    device float* ring = ring0;
    switch (lane_idx) {
        case 1u: ring = ring1; break;
        case 2u: ring = ring2; break;
        case 3u: ring = ring3; break;
        case 4u: ring = ring4; break;
        case 5u: ring = ring5; break;
        case 6u: ring = ring6; break;
        case 7u: ring = ring7; break;
        default: break;
    }

    uint c = p.channels;
    uint k = p.kernel_size;
    device const float* sw = static_w + ulong(ch) * ulong(k);
    uint head_dim = (p.has_dyn != 0u) ? (c / p.num_heads) : c;
    uint hd_idx = (p.has_dyn != 0u) ? (ch / head_dim) : 0u;
    float norm_scale = (p.plain_scale == 0u)
        ? rsqrt(float((p.has_dyn != 0u) ? (2u * k + 1u) : (k + 1u)))
        : 1.0f;

    if (k == 4u) {
        float sw0 = sw[3u];
        float sw1 = sw[2u];
        float sw2 = sw[1u];
        float sw3 = sw[0u];
        float prev1 = (step_off >= 1u)
            ? ring[ulong((step_off - 1u) % ring_slots) * ulong(c) + ulong(ch)]
            : 0.0f;
        float prev2 = (step_off >= 2u)
            ? ring[ulong((step_off - 2u) % ring_slots) * ulong(c) + ulong(ch)]
            : 0.0f;
        float prev3 = (step_off >= 3u)
            ? ring[ulong((step_off - 3u) % ring_slots) * ulong(c) + ulong(ch)]
            : 0.0f;

        for (uint b = 0u; b < rows; ++b) {
            ulong idx = ulong(row_off + b) * ulong(c) + ulong(ch);
            float cur = x[idx];
            float w0 = sw0;
            float w1 = sw1;
            float w2 = sw2;
            float w3 = sw3;
            if (p.has_dyn != 0u) {
                device const float* dt =
                    dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * 4ul;
                w0 += dt[0u];
                w1 += dt[1u];
                w2 += dt[2u];
                w3 += dt[3u];
            }
            float acc = fma(cur, w0, fma(prev1, w1, fma(prev2, w2, prev3 * w3)));
            float val = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
            if (p.add_residual != 0u) {
                val += residual[idx];
            }
            out[idx] = val;
            if (b + ring_slots >= rows) {
                uint dst_slot = (step_off + b) % ring_slots;
                ring[ulong(dst_slot) * ulong(c) + ulong(ch)] = cur;
            }
            prev3 = prev2;
            prev2 = prev1;
            prev1 = cur;
        }
        return;
    }

    float hist[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint max_lag = min(k - 1u, 8u);
    for (uint lag = 1u; lag <= max_lag; ++lag) {
        if (step_off >= lag) {
            hist[lag - 1u] = ring[ulong((step_off - lag) % ring_slots) * ulong(c) + ulong(ch)];
        }
    }
    for (uint b = 0u; b < rows; ++b) {
        ulong idx = ulong(row_off + b) * ulong(c) + ulong(ch);
        float cur = x[idx];
        device const float* dt = (p.has_dyn != 0u)
            ? (dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k))
            : nullptr;
        float acc = 0.0f;
        for (uint lag = 0u; lag < k; ++lag) {
            float sample = (lag == 0u) ? cur : hist[lag - 1u];
            float w_tap = sw[k - 1u - lag] + ((p.has_dyn != 0u) ? dt[lag] : 0.0f);
            acc = fma(sample, w_tap, acc);
        }
        float val = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
        if (p.add_residual != 0u) {
            val += residual[idx];
        }
        out[idx] = val;
        if (b + ring_slots >= rows) {
            uint dst_slot = (step_off + b) % ring_slots;
            ring[ulong(dst_slot) * ulong(c) + ulong(ch)] = cur;
        }
        for (uint lag = max_lag; lag >= 2u; --lag) {
            hist[lag - 1u] = hist[lag - 2u];
        }
        if (max_lag >= 1u) {
            hist[0u] = cur;
        }
    }
}

// Paired `K + V` multi-lane (`1..=8`) shift-register `ShortConv` (`rows <= 16`):
// `group.y in 0 .. num_lanes` executes `K`; `group.y in num_lanes .. 2 * num_lanes` executes `V`,
// cutting 48 kernel launches per step while doubling/quadrupling GPU core occupancy via `float4` 32-lane TGs.
kernel void shortconv_kv_pair_batched_f32(device const float* k_in [[buffer(0)]],
                                          device const float* v_in [[buffer(1)]],
                                          device const float* k_static_w [[buffer(2)]],
                                          device const float* v_static_w [[buffer(3)]],
                                          device const float* k_dyn [[buffer(4)]],
                                          device const float* v_dyn [[buffer(5)]],
                                          device float* k_out [[buffer(6)]],
                                          device float* v_out [[buffer(7)]],
                                          device float* k_ring0 [[buffer(8)]],
                                          device float* k_ring1 [[buffer(9)]],
                                          device float* k_ring2 [[buffer(10)]],
                                          device float* k_ring3 [[buffer(11)]],
                                          device float* k_ring4 [[buffer(12)]],
                                          device float* k_ring5 [[buffer(13)]],
                                          device float* k_ring6 [[buffer(14)]],
                                          device float* k_ring7 [[buffer(15)]],
                                          device float* v_ring0 [[buffer(16)]],
                                          device float* v_ring1 [[buffer(17)]],
                                          device float* v_ring2 [[buffer(18)]],
                                          device float* v_ring3 [[buffer(19)]],
                                          device float* v_ring4 [[buffer(20)]],
                                          device float* v_ring5 [[buffer(21)]],
                                          device float* v_ring6 [[buffer(22)]],
                                          device float* v_ring7 [[buffer(23)]],
                                          constant ShortConvBatchedParams& p [[buffer(24)]],
                                          constant uint4* k_lane_meta [[buffer(25)]],
                                          constant uint4* v_lane_meta [[buffer(26)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint2 tg_size [[threads_per_threadgroup]]) {
    uint total_y = p.num_lanes * 2u;
    if (group.y >= total_y) {
        return;
    }
    bool is_v = (group.y >= p.num_lanes);
    uint lane_idx = is_v ? (group.y - p.num_lanes) : group.y;
    uint4 meta = is_v ? v_lane_meta[lane_idx] : k_lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    uint ring_slots = meta.z;
    uint step_off = meta.w;
    if (rows == 0u) {
        return;
    }

    device const float* x = is_v ? v_in : k_in;
    device const float* static_w = is_v ? v_static_w : k_static_w;
    device const float* dyn_taps = is_v ? v_dyn : k_dyn;
    device float* out = is_v ? v_out : k_out;
    device float* ring = is_v ? v_ring0 : k_ring0;
    if (is_v) {
        switch (lane_idx) {
            case 1u: ring = v_ring1; break;
            case 2u: ring = v_ring2; break;
            case 3u: ring = v_ring3; break;
            case 4u: ring = v_ring4; break;
            case 5u: ring = v_ring5; break;
            case 6u: ring = v_ring6; break;
            case 7u: ring = v_ring7; break;
            default: break;
        }
    } else {
        switch (lane_idx) {
            case 1u: ring = k_ring1; break;
            case 2u: ring = k_ring2; break;
            case 3u: ring = k_ring3; break;
            case 4u: ring = k_ring4; break;
            case 5u: ring = k_ring5; break;
            case 6u: ring = k_ring6; break;
            case 7u: ring = k_ring7; break;
            default: break;
        }
    }

    uint c = p.channels;
    uint k = p.kernel_size;
    float norm_scale = (p.plain_scale == 0u)
        ? rsqrt(float((p.has_dyn != 0u) ? (2u * k + 1u) : (k + 1u)))
        : 1.0f;

    if (p.use_vec4 != 0u) {
        uint d4 = group.x * tg_size.x + tid;
        uint d4_total = c >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        uint head_dim4 = (p.has_dyn != 0u) ? (d4_total / p.num_heads) : d4_total;
        uint hd_idx = (p.has_dyn != 0u) ? (d4 / head_dim4) : 0u;

        device const float4* sw4 = reinterpret_cast<device const float4*>(static_w) + ulong(d4) * 4ul;
        float4 c0 = sw4[0], c1 = sw4[1], c2 = sw4[2], c3 = sw4[3];
        float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
        float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
        float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
        float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        device float4* ring4 = reinterpret_cast<device float4*>(ring);
        ulong stride4 = ulong(d4_total);
        ulong col4 = ulong(d4);

        float4 prev1 = (step_off >= 1u) ? ring4[ulong((step_off - 1u) % ring_slots) * stride4 + col4] : float4(0.0f);
        float4 prev2 = (step_off >= 2u) ? ring4[ulong((step_off - 2u) % ring_slots) * stride4 + col4] : float4(0.0f);
        float4 prev3 = (step_off >= 3u) ? ring4[ulong((step_off - 3u) % ring_slots) * stride4 + col4] : float4(0.0f);

        for (uint b = 0u; b < rows; ++b) {
            ulong idx4 = ulong(row_off + b) * stride4 + col4;
            float4 cur4 = x4[idx4];
            float4 w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
            if (p.has_dyn != 0u) {
                float4 dt = *reinterpret_cast<device const float4*>(
                    dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * 4ul
                );
                w0 += dt.x;
                w1 += dt.y;
                w2 += dt.z;
                w3 += dt.w;
            }
            float4 acc4 = fma(cur4, w0, fma(prev1, w1, fma(prev2, w2, prev3 * w3)));
            out4[idx4] = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;
            if (b + ring_slots >= rows) {
                uint dst_slot = (step_off + b) % ring_slots;
                ring4[ulong(dst_slot) * stride4 + col4] = cur4;
            }
            prev3 = prev2;
            prev2 = prev1;
            prev1 = cur4;
        }
        return;
    }

    uint ch = group.x * tg_size.x + tid;
    if (ch >= c) {
        return;
    }
    device const float* sw = static_w + ulong(ch) * ulong(k);
    uint head_dim = (p.has_dyn != 0u) ? (c / p.num_heads) : c;
    uint hd_idx = (p.has_dyn != 0u) ? (ch / head_dim) : 0u;
    float hist[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint max_lag = min(k - 1u, 8u);
    for (uint lag = 1u; lag <= max_lag; ++lag) {
        if (step_off >= lag) {
            hist[lag - 1u] = ring[ulong((step_off - lag) % ring_slots) * ulong(c) + ulong(ch)];
        }
    }
    for (uint b = 0u; b < rows; ++b) {
        ulong idx = ulong(row_off + b) * ulong(c) + ulong(ch);
        float cur = x[idx];
        device const float* dt = (p.has_dyn != 0u)
            ? (dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k))
            : nullptr;
        float acc = 0.0f;
        for (uint lag = 0u; lag < k; ++lag) {
            float sample = (lag == 0u) ? cur : hist[lag - 1u];
            float w_tap = sw[k - 1u - lag] + ((p.has_dyn != 0u) ? dt[lag] : 0.0f);
            acc = fma(sample, w_tap, acc);
        }
        out[idx] = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
        if (b + ring_slots >= rows) {
            uint dst_slot = (step_off + b) % ring_slots;
            ring[ulong(dst_slot) * ulong(c) + ulong(ch)] = cur;
        }
        for (uint lag = max_lag; lag >= 2u; --lag) {
            hist[lag - 1u] = hist[lag - 2u];
        }
        if (max_lag >= 1u) {
            hist[0u] = cur;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. KV Post-ShortConv L2 Clip + Headless V RMSNorm & Cache Write
// ---------------------------------------------------------------------------

struct KvPrepParams {
    uint tokens;
    uint num_kv_heads;
    uint head_dim;
    float k_clip_threshold;
    float v_rms_eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void kv_prep_f32(device const float* k_in [[buffer(0)]],
                                 device const float* v_in [[buffer(1)]],
                                 device float* k_out [[buffer(2)]],
                                 device float* v_out [[buffer(3)]],
                                 constant KvPrepParams& p [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    uint kh = group.x;
    uint b = group.y;
    if (kh >= p.num_kv_heads || b >= p.tokens) {
        return;
    }
    uint hd = p.head_dim;
    ulong base = (ulong(b) * ulong(p.num_kv_heads) + ulong(kh)) * ulong(hd);

    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (uint j = lane; j < hd; j += 32u) {
        float kv = k_in[base + ulong(j)];
        float vv = v_in[base + ulong(j)];
        k_sq = fma(kv, kv, k_sq);
        v_sq = fma(vv, vv, v_sq);
    }
    float k_sum = simd_sum(k_sq);
    float v_sum = simd_sum(v_sq);

    float k_factor = min(1.0f, p.k_clip_threshold / (sqrt(k_sum) + 1.0e-6f));
    float v_factor = rsqrt(v_sum / float(hd) + p.v_rms_eps);

    for (uint j = lane; j < hd; j += 32u) {
        k_out[base + ulong(j)] = k_in[base + ulong(j)] * k_factor;
        v_out[base + ulong(j)] = v_in[base + ulong(j)] * v_factor;
    }
}

struct KvWriteParams {
    uint tokens;
    uint kv_dim;
    uint capacity;
    uint start_pos;
};

kernel void swa_ring_update_f32(device const float* k_in [[buffer(0)]],
                                         device const float* v_in [[buffer(1)]],
                                         device float* k_ring [[buffer(2)]],
                                         device float* v_ring [[buffer(3)]],
                                         constant KvWriteParams& p [[buffer(4)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint tail_len = min(p.tokens, p.capacity);
    uint idx = gid.y;
    if (d >= p.kv_dim || idx >= tail_len) {
        return;
    }
    uint b = (p.tokens - tail_len) + idx;
    uint slot = (p.start_pos + b) % p.capacity;
    ulong src_off = ulong(b) * ulong(p.kv_dim) + ulong(d);
    ulong dst_off = ulong(slot) * ulong(p.kv_dim) + ulong(d);
    k_ring[dst_off] = k_in[src_off];
    v_ring[dst_off] = v_in[src_off];
}

kernel void kv_global_append_f32(device const float* k_in [[buffer(0)]],
                                          device const float* v_in [[buffer(1)]],
                                          device float* k_cache [[buffer(2)]],
                                          device float* v_cache [[buffer(3)]],
                                          constant KvWriteParams& p [[buffer(4)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint b = gid.y;
    if (d >= p.kv_dim || b >= p.tokens || (p.start_pos + b) >= p.capacity) {
        return;
    }
    ulong src_off = ulong(b) * ulong(p.kv_dim) + ulong(d);
    ulong dst_off = ulong(p.start_pos + b) * ulong(p.kv_dim) + ulong(d);
    k_cache[dst_off] = k_in[src_off];
    v_cache[dst_off] = v_in[src_off];
}

kernel void swa_ring_update_bf16(device const float* k_in [[buffer(0)]],
                                          device const float* v_in [[buffer(1)]],
                                          device ushort* k_ring [[buffer(2)]],
                                          device ushort* v_ring [[buffer(3)]],
                                          constant KvWriteParams& p [[buffer(4)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint tail_len = min(p.tokens, p.capacity);
    uint idx = gid.y;
    if (d >= p.kv_dim || idx >= tail_len) {
        return;
    }
    uint b = (p.tokens - tail_len) + idx;
    uint slot = (p.start_pos + b) % p.capacity;
    ulong src_off = ulong(b) * ulong(p.kv_dim) + ulong(d);
    ulong dst_off = ulong(slot) * ulong(p.kv_dim) + ulong(d);
    k_ring[dst_off] = ink2_f32_to_bf16(k_in[src_off]);
    v_ring[dst_off] = ink2_f32_to_bf16(v_in[src_off]);
}

kernel void kv_global_append_bf16(device const float* k_in [[buffer(0)]],
                                           device const float* v_in [[buffer(1)]],
                                           device ushort* k_cache [[buffer(2)]],
                                           device ushort* v_cache [[buffer(3)]],
                                           constant KvWriteParams& p [[buffer(4)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint b = gid.y;
    if (d >= p.kv_dim || b >= p.tokens || (p.start_pos + b) >= p.capacity) {
        return;
    }
    ulong src_off = ulong(b) * ulong(p.kv_dim) + ulong(d);
    ulong dst_off = ulong(p.start_pos + b) * ulong(p.kv_dim) + ulong(d);
    k_cache[dst_off] = ink2_f32_to_bf16(k_in[src_off]);
    v_cache[dst_off] = ink2_f32_to_bf16(v_in[src_off]);
}

struct KvPrepCacheBatchedParams {
    uint num_kv_heads;
    uint head_dim;
    float k_clip_threshold;
    float v_rms_eps;
    uint is_ring;
    uint num_lanes;
    uint max_lane_rows;
    uint write_cache; // 1 = write BF16 cache simultaneously (safe when attention reads only < start_pos from cache)
};

// Multi-lane (`1..=8`) fused `kv_prep_f32` (`K` L2 clip + `V` RMSNorm) + optional
// BF16 KV cache/ring write (`is_ring == 0` global append; `is_ring == 1` SWA ring when
// `rows <= capacity` and attention only reads `[start_pos, start_pos + rows)` from `k_out`/`v_out`).
// Wait: for SWA ring wraparound (`start_pos >= window_size`), slot `(start_pos + b) % window_size`
// aliases historical position `start_pos + b - window_size` which IS still inside query `0`'s
// window `[start_pos + 1 - window_size, start_pos]` when `b == 0`?
// Let's check: query `0` at `pos = start_pos` reads `[start_pos + 1 - W, start_pos]`.
// Slot `start_pos % W` holds position `start_pos - W`, which is `< start_pos + 1 - W` (EVICTED!).
// What about `b = 1` at slot `(start_pos + 1) % W`? Position `start_pos + 1 - W` IS read by
// query `0` (`pos = start_pos`)!!
// Therefore, `write_cache` is ONLY enabled before attention when `is_ring == 0` (global append never
// overwrites `< start_pos`!) OR `rows == 1` (at `rows == 1`, `b == 0` writes ONLY `start_pos % W`,
// which holds `start_pos - W`, strictly outside `[start_pos + 1 - W, start_pos]`!) OR `start_pos + rows <= capacity`!
kernel void kv_prep_cache_batched_bf16(device const float* k_in [[buffer(0)]],
                                       device const float* v_in [[buffer(1)]],
                                       device float* k_out [[buffer(2)]],
                                       device float* v_out [[buffer(3)]],
                                       device ushort* k_cache0 [[buffer(4)]],
                                       device ushort* k_cache1 [[buffer(5)]],
                                       device ushort* k_cache2 [[buffer(6)]],
                                       device ushort* k_cache3 [[buffer(7)]],
                                       device ushort* k_cache4 [[buffer(8)]],
                                       device ushort* k_cache5 [[buffer(9)]],
                                       device ushort* k_cache6 [[buffer(10)]],
                                       device ushort* k_cache7 [[buffer(11)]],
                                       device ushort* v_cache0 [[buffer(12)]],
                                       device ushort* v_cache1 [[buffer(13)]],
                                       device ushort* v_cache2 [[buffer(14)]],
                                       device ushort* v_cache3 [[buffer(15)]],
                                       device ushort* v_cache4 [[buffer(16)]],
                                       device ushort* v_cache5 [[buffer(17)]],
                                       device ushort* v_cache6 [[buffer(18)]],
                                       device ushort* v_cache7 [[buffer(19)]],
                                       constant KvPrepCacheBatchedParams& p [[buffer(20)]],
                                       constant uint4* lane_meta [[buffer(21)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    uint kh = group.x;
    uint lane_idx = group.y / p.max_lane_rows;
    uint b = group.y % p.max_lane_rows;
    if (kh >= p.num_kv_heads || lane_idx >= p.num_lanes) {
        return;
    }
    uint4 meta = lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    uint capacity = meta.z;
    uint start_pos = meta.w;
    if (b >= rows) {
        return;
    }

    uint hd = p.head_dim;
    uint kv_dim = p.num_kv_heads * hd;
    ulong base = ulong(row_off + b) * ulong(kv_dim) + ulong(kh) * ulong(hd);

    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (uint j = lane; j < hd; j += 32u) {
        float kv = k_in[base + ulong(j)];
        float vv = v_in[base + ulong(j)];
        k_sq = fma(kv, kv, k_sq);
        v_sq = fma(vv, vv, v_sq);
    }
    float k_sum = simd_sum(k_sq);
    float v_sum = simd_sum(v_sq);
    float k_factor = min(1.0f, p.k_clip_threshold / (sqrt(k_sum) + 1.0e-6f));
    float v_factor = rsqrt(v_sum / float(hd) + p.v_rms_eps);

    bool do_cache = (p.write_cache != 0u);
    ulong cache_head_base = 0ul;
    device ushort* kc = k_cache0;
    device ushort* vc = v_cache0;
    if (do_cache) {
        switch (lane_idx) {
            case 1u: kc = k_cache1; vc = v_cache1; break;
            case 2u: kc = k_cache2; vc = v_cache2; break;
            case 3u: kc = k_cache3; vc = v_cache3; break;
            case 4u: kc = k_cache4; vc = v_cache4; break;
            case 5u: kc = k_cache5; vc = v_cache5; break;
            case 6u: kc = k_cache6; vc = v_cache6; break;
            case 7u: kc = k_cache7; vc = v_cache7; break;
            default: break;
        }
        if (p.is_ring != 0u) {
            if (b + capacity >= rows) {
                uint slot = (start_pos + b) % capacity;
                cache_head_base = ulong(slot) * ulong(kv_dim) + ulong(kh) * ulong(hd);
            } else {
                do_cache = false;
            }
        } else {
            if (start_pos + b < capacity) {
                cache_head_base = ulong(start_pos + b) * ulong(kv_dim) + ulong(kh) * ulong(hd);
            } else {
                do_cache = false;
            }
        }
    }

    for (uint j = lane; j < hd; j += 32u) {
        float ko = k_in[base + ulong(j)] * k_factor;
        float vo = v_in[base + ulong(j)] * v_factor;
        k_out[base + ulong(j)] = ko;
        v_out[base + ulong(j)] = vo;
        if (do_cache) {
            kc[cache_head_base + ulong(j)] = ink2_f32_to_bf16(ko);
            vc[cache_head_base + ulong(j)] = ink2_f32_to_bf16(vo);
        }
    }
}

struct KvWriteBatchedParams {
    uint kv_dim;
    uint is_ring;
    uint num_lanes;
    uint max_tail_rows;
};

// Multi-lane (`1..=8`) post-attention BF16 SWA ring update (`rows > 1` wraparound-safe).
kernel void kv_cache_update_batched_bf16(device const float* k_in [[buffer(0)]],
                                         device const float* v_in [[buffer(1)]],
                                         device ushort* k_cache0 [[buffer(2)]],
                                         device ushort* k_cache1 [[buffer(3)]],
                                         device ushort* k_cache2 [[buffer(4)]],
                                         device ushort* k_cache3 [[buffer(5)]],
                                         device ushort* k_cache4 [[buffer(6)]],
                                         device ushort* k_cache5 [[buffer(7)]],
                                         device ushort* k_cache6 [[buffer(8)]],
                                         device ushort* k_cache7 [[buffer(9)]],
                                         device ushort* v_cache0 [[buffer(10)]],
                                         device ushort* v_cache1 [[buffer(11)]],
                                         device ushort* v_cache2 [[buffer(12)]],
                                         device ushort* v_cache3 [[buffer(13)]],
                                         device ushort* v_cache4 [[buffer(14)]],
                                         device ushort* v_cache5 [[buffer(15)]],
                                         device ushort* v_cache6 [[buffer(16)]],
                                         device ushort* v_cache7 [[buffer(17)]],
                                         constant KvWriteBatchedParams& p [[buffer(18)]],
                                         constant uint4* lane_meta [[buffer(19)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    uint d = group.x * 256u + tid;
    uint lane_idx = group.y / p.max_tail_rows;
    uint idx = group.y % p.max_tail_rows;
    if (d >= p.kv_dim || lane_idx >= p.num_lanes) {
        return;
    }
    uint4 meta = lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    uint capacity = meta.z;
    uint start_pos = meta.w;
    uint tail_len = (p.is_ring != 0u) ? min(rows, capacity) : rows;
    if (idx >= tail_len) {
        return;
    }

    device ushort* kc = k_cache0;
    device ushort* vc = v_cache0;
    switch (lane_idx) {
        case 1u: kc = k_cache1; vc = v_cache1; break;
        case 2u: kc = k_cache2; vc = v_cache2; break;
        case 3u: kc = k_cache3; vc = v_cache3; break;
        case 4u: kc = k_cache4; vc = v_cache4; break;
        case 5u: kc = k_cache5; vc = v_cache5; break;
        case 6u: kc = k_cache6; vc = v_cache6; break;
        case 7u: kc = k_cache7; vc = v_cache7; break;
        default: break;
    }

    uint b = (p.is_ring != 0u) ? ((rows - tail_len) + idx) : idx;
    if (p.is_ring == 0u && (start_pos + b) >= capacity) {
        return;
    }
    uint slot = (p.is_ring != 0u) ? ((start_pos + b) % capacity) : (start_pos + b);
    ulong src_off = ulong(row_off + b) * ulong(p.kv_dim) + ulong(d);
    ulong dst_off = ulong(slot) * ulong(p.kv_dim) + ulong(d);
    kc[dst_off] = ink2_f32_to_bf16(k_in[src_off]);
    vc[dst_off] = ink2_f32_to_bf16(v_in[src_off]);
}

// ---------------------------------------------------------------------------
// 4. Unified SWA-1024 Ring & Global Causal GQA Attention
// ---------------------------------------------------------------------------

constant uint INK2_ATTN_SIMDGROUPS = 8u;
constant uint INK2_ATTN_MAX_HD = 256u;
constant uint INK2_ATTN_MAX_DREL = 64u;
constant float INK2_LOG2E = 1.4426950408889634f;

constant uint INK2_ATTN_FLAG_SINKS = 1u << 0u;
constant uint INK2_ATTN_FLAG_GATE = 1u << 1u;
constant uint INK2_ATTN_FLAG_Q_CLIP = 1u << 2u;
constant uint INK2_ATTN_FLAG_Q_SCALE = 1u << 3u;
constant uint INK2_ATTN_FLAG_REL_POS = 1u << 4u;
constant uint INK2_ATTN_FLAG_REL_CLIP = 1u << 5u;
constant uint INK2_ATTN_FLAG_REL_SCALE = 1u << 6u;
constant uint INK2_ATTN_FLAG_LOG_SCALE = 1u << 7u;
constant uint INK2_ATTN_FLAG_CLIP_KEYS = 1u << 8u;
constant uint INK2_ATTN_FLAG_NORM_V = 1u << 9u;
// Bit 10 (`ATTN_FLAG_BF16_KV`) is consumed by the FlashAttention-2 prefill kernels.
// Bit 16 (`ATTN_FLAG_OUT_F16`) writes half output (+ optional zero-padding up to `p.pad1` rows).
constant uint INK2_ATTN_FLAG_OUT_F16 = 1u << 16u;
constant float INK2_INV_SQRT_128 = 0.08838834764831845f;

struct RelPosAttnParams {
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

// One 256-thread (`8`-simdgroup) threadgroup computes one `(qi, q_head)` output vector.
// Dual KV source:
// - `kp < start_pos`: reads from `k_hist` / `v_hist` (`kp % window_size` for SWA, `kp` for global).
// - `kp >= start_pos`: reads from `k_batch` / `v_batch` at `kp - start_pos` (so `T > window_size`
//   prefill never clobbers earlier keys in the SWA ring).
kernel void attn_relpos_f32(device const float* q [[buffer(0)]],
                                   device const float* k_hist [[buffer(1)]],
                                   device const float* v_hist [[buffer(2)]],
                                   device const float* k_batch [[buffer(3)]],
                                   device const float* v_batch [[buffer(4)]],
                                   device const float* r_queries [[buffer(5)]],
                                   device const float* rel_proj [[buffer(6)]],
                                   device const float* q_scale [[buffer(7)]],
                                   device const float* r_scale [[buffer(8)]],
                                   device const float* sinks [[buffer(9)]],
                                   device const float* attn_gate [[buffer(10)]],
                                   device float* out [[buffer(11)]],
                                   constant RelPosAttnParams& p [[buffer(12)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint h = group.x;
    uint qi = group.y;
    if (h >= p.num_q_heads || qi >= p.num_queries) {
        return;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hd = p.head_dim;
    uint d_rel = p.d_rel;
    uint n_rep = p.num_q_heads / p.num_kv_heads;
    uint kvh = h / n_rep;
    uint pos = p.start_pos + qi;
    ulong q_dim = ulong(p.num_q_heads) * ulong(hd);
    ulong kv_dim = ulong(p.num_kv_heads) * ulong(hd);

    threadgroup float shared_q[INK2_ATTN_MAX_HD];
    threadgroup float shared_r[INK2_ATTN_MAX_DREL];
    threadgroup float shared_m[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_d[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_v[INK2_ATTN_SIMDGROUPS * INK2_ATTN_MAX_HD];

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    // Simdgroup 0 prepares `shared_q[0..hd]` and `shared_r[0..d_rel]`.
    if (sg == 0u) {
        ulong q_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        ulong qsc_base = ulong(h) * ulong(hd);
        float q_sq = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float val = q[q_base + ulong(j)];
            if ((p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u) {
                val *= q_scale[qsc_base + ulong(j)];
            }
            shared_q[j] = val;
            q_sq = fma(val, val, q_sq);
        }
        float q_norm_sq = simd_sum(q_sq);
        float q_fac = tau;
        if ((p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        for (uint j = lane; j < hd; j += 32u) {
            shared_q[j] *= q_fac;
        }

        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && d_rel > 0u) {
            ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if ((p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_norm_sq = simd_sum(r_sq);
            float r_fac = tau;
            if ((p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u) {
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[rc] *= r_fac;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_end = pos + 1u;
    uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    uint visible = k_end - k_start;
    float inv_sqrt_hd = rsqrt(float(hd));

    float m_sg = -INFINITY;
    float d_sg = 0.0f;
    if (sg == 0u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
        m_sg = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)];
        d_sg = 1.0f;
    }

    bool fast_hd128 = (hd == 128u)
        && ((p.flags & (INK2_ATTN_FLAG_CLIP_KEYS | INK2_ATTN_FLAG_NORM_V)) == 0u);

    if (fast_hd128) {
        float4 qv = reinterpret_cast<threadgroup const float4*>(shared_q)[lane] * inv_sqrt_hd;
        float4 v_acc4 = float4(0.0f);
        bool has_rel = ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u) && (d_rel > 0u);
        ulong kvh_off = ulong(kvh) * 128ul;

        // Each simdgroup processes 32-key contiguous blocks so `rel_proj[rc * rel_extent + dist]`
        // loads are 100% coalesced across all 32 lanes (one 128 B cache line per `rc`) and
        // broadcast via 1-cycle register `simd_shuffle` with zero threadgroup SRAM overhead.
        for (uint blk = sg * 32u; blk < visible; blk += INK2_ATTN_SIMDGROUPS * 32u) {
            uint count = min(32u, visible - blk);
            float rb = 0.0f;
            if (has_rel && lane < count) {
                uint kp_t = k_start + blk + lane;
                uint dist_t = pos - kp_t;
                if (dist_t < p.rel_extent) {
                    ulong rel_col = ulong(dist_t);
                    ulong rel_stride = ulong(p.rel_extent);
                    for (uint rc = 0u; rc < d_rel; ++rc) {
                        rb = fma(shared_r[rc], rel_proj[ulong(rc) * rel_stride + rel_col], rb);
                    }
                }
            }

            for (uint j = 0u; j < count; ++j) {
                uint kp = k_start + blk + j;
                device const float4* kh4;
                device const float4* vh4;
                if (kp < p.start_pos) {
                    uint slot = (p.window_size > 0u) ? (kp % p.window_size) : kp;
                    ulong off = ulong(slot) * kv_dim + kvh_off;
                    kh4 = reinterpret_cast<device const float4*>(k_hist + off);
                    vh4 = reinterpret_cast<device const float4*>(v_hist + off);
                } else {
                    uint b_idx = kp - p.start_pos;
                    ulong off = ulong(b_idx) * kv_dim + kvh_off;
                    kh4 = reinterpret_cast<device const float4*>(k_batch + off);
                    vh4 = reinterpret_cast<device const float4*>(v_batch + off);
                }

                float4 kv = kh4[lane];
                float4 vv = vh4[lane];
                float rel_bias = has_rel ? simd_shuffle(rb, j) : 0.0f;
                float score = simd_sum(dot(qv, kv)) + rel_bias;

                float new_m = max(m_sg, score);
                float rescale = (m_sg == -INFINITY) ? 0.0f : exp2((m_sg - new_m) * INK2_LOG2E);
                float w = (new_m == -INFINITY) ? 0.0f : exp2((score - new_m) * INK2_LOG2E);
                d_sg = fma(d_sg, rescale, w);
                m_sg = new_m;
                v_acc4 = fma(float4(w), vv, v_acc4 * rescale);
            }
        }

        if (lane == 0u) {
            shared_m[sg] = m_sg;
            shared_d[sg] = d_sg;
        }
        reinterpret_cast<threadgroup float4*>(shared_v + sg * INK2_ATTN_MAX_HD)[lane] = v_acc4;
    } else {
        float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint step = sg; step < visible; step += INK2_ATTN_SIMDGROUPS) {
            uint kp = k_start + step;
            device const float* kh_ptr;
            device const float* vh_ptr;
            if (kp < p.start_pos) {
                uint slot = (p.window_size > 0u) ? (kp % p.window_size) : kp;
                ulong off = ulong(slot) * kv_dim + ulong(kvh) * ulong(hd);
                kh_ptr = k_hist + off;
                vh_ptr = v_hist + off;
            } else {
                uint b_idx = kp - p.start_pos;
                ulong off = ulong(b_idx) * kv_dim + ulong(kvh) * ulong(hd);
                kh_ptr = k_batch + off;
                vh_ptr = v_batch + off;
            }

            float k_fac = 1.0f;
            if ((p.flags & INK2_ATTN_FLAG_CLIP_KEYS) != 0u) {
                float k_sq = 0.0f;
                for (uint j = lane; j < hd; j += 32u) {
                    float kv = kh_ptr[j];
                    k_sq = fma(kv, kv, k_sq);
                }
                k_fac = min(1.0f, p.qk_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
            }

            float dot_part = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                dot_part = fma(shared_q[j], kh_ptr[j] * k_fac, dot_part);
            }

            float rel_part = 0.0f;
            uint dist = pos - kp;
            if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && dist < p.rel_extent) {
                for (uint rc = lane; rc < d_rel; rc += 32u) {
                    rel_part = fma(
                        shared_r[rc],
                        rel_proj[ulong(rc) * ulong(p.rel_extent) + ulong(dist)],
                        rel_part
                    );
                }
            }

            float score = simd_sum(dot_part * inv_sqrt_hd + rel_part);

            float v_fac = 1.0f;
            if ((p.flags & INK2_ATTN_FLAG_NORM_V) != 0u) {
                float v_sq = 0.0f;
                for (uint j = lane; j < hd; j += 32u) {
                    float vv = vh_ptr[j];
                    v_sq = fma(vv, vv, v_sq);
                }
                v_fac = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);
            }

            float new_m = max(m_sg, score);
            float rescale = (m_sg == -INFINITY) ? 0.0f : precise::exp(m_sg - new_m);
            float w = (new_m == -INFINITY) ? 0.0f : precise::exp(score - new_m);
            d_sg = fma(d_sg, rescale, w);
            m_sg = new_m;

            uint slot_idx = 0u;
            for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
                v_acc[slot_idx] = fma(w, vh_ptr[j] * v_fac, v_acc[slot_idx] * rescale);
            }
        }

        if (lane == 0u) {
            shared_m[sg] = m_sg;
            shared_d[sg] = d_sg;
        }
        {
            uint slot_idx = 0u;
            for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
                shared_v[sg * INK2_ATTN_MAX_HD + j] = v_acc[slot_idx];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = shared_m[0];
        for (uint s = 1u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            m_max = max(m_max, shared_m[s]);
        }
        float scales[INK2_ATTN_SIMDGROUPS];
        float denom = 0.0f;
        for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            float sc = (shared_m[s] == -INFINITY || m_max == -INFINITY)
                ? 0.0f
                : exp2((shared_m[s] - m_max) * INK2_LOG2E);
            scales[s] = sc;
            denom = fma(shared_d[s], sc, denom);
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        for (uint j = lane; j < hd; j += 32u) {
            float v_sum = 0.0f;
            for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
                v_sum = fma(shared_v[s * INK2_ATTN_MAX_HD + j], scales[s], v_sum);
            }
            float val = v_sum * inv_denom;
            if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
                val *= ink2_sigmoid_f32(attn_gate[out_base + ulong(j)]);
            }
            out[out_base + ulong(j)] = val;
        }
    }
}

// Single-pass 8-simdgroup (`256`-thread) attention with **BF16** `k_hist` / `v_hist`
// (`ushort`, 2 B/elem) and FP32 `k_batch` / `v_batch`, accumulating scores, online
// softmax, and value sums in FP32. Supports all `head_dim <= 256` and all flags.
kernel void attn_relpos_bf16_kv(device const float* q [[buffer(0)]],
                                       device const ushort* k_hist [[buffer(1)]],
                                       device const ushort* v_hist [[buffer(2)]],
                                       device const float* k_batch [[buffer(3)]],
                                       device const float* v_batch [[buffer(4)]],
                                       device const float* r_queries [[buffer(5)]],
                                       device const float* rel_proj [[buffer(6)]],
                                       device const float* q_scale [[buffer(7)]],
                                       device const float* r_scale [[buffer(8)]],
                                       device const float* sinks [[buffer(9)]],
                                       device const float* attn_gate [[buffer(10)]],
                                       device float* out [[buffer(11)]],
                                       constant RelPosAttnParams& p [[buffer(12)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint h = group.x;
    uint qi = group.y;
    if (h >= p.num_q_heads || qi >= p.num_queries) {
        return;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hd = p.head_dim;
    uint d_rel = p.d_rel;
    uint n_rep = p.num_q_heads / p.num_kv_heads;
    uint kvh = h / n_rep;
    uint pos = p.start_pos + qi;
    ulong q_dim = ulong(p.num_q_heads) * ulong(hd);
    ulong kv_dim = ulong(p.num_kv_heads) * ulong(hd);

    threadgroup float shared_q[INK2_ATTN_MAX_HD];
    threadgroup float shared_r[INK2_ATTN_MAX_DREL];
    threadgroup float shared_m[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_d[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_v[INK2_ATTN_SIMDGROUPS * INK2_ATTN_MAX_HD];

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    if (sg == 0u) {
        ulong q_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        ulong qsc_base = ulong(h) * ulong(hd);
        float q_sq = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float val = q[q_base + ulong(j)];
            if ((p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u) {
                val *= q_scale[qsc_base + ulong(j)];
            }
            shared_q[j] = val;
            q_sq = fma(val, val, q_sq);
        }
        float q_norm_sq = simd_sum(q_sq);
        float q_fac = tau;
        if ((p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        for (uint j = lane; j < hd; j += 32u) {
            shared_q[j] *= q_fac;
        }

        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && d_rel > 0u) {
            ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if ((p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_norm_sq = simd_sum(r_sq);
            float r_fac = tau;
            if ((p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u) {
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[rc] *= r_fac;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_end = pos + 1u;
    uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    uint visible = k_end - k_start;
    float inv_sqrt_hd = rsqrt(float(hd));
    bool fast_hd128 = (hd == 128u)
        && ((p.flags & (INK2_ATTN_FLAG_CLIP_KEYS | INK2_ATTN_FLAG_NORM_V)) == 0u);

    if (fast_hd128) {
        // Pre-scale `qv`, `rb`, and `sinks` by `log2(e)` so inner-loop `exp2` needs no multiply.
        float m_sg = -INFINITY;
        float d_sg = 0.0f;
        if (sg == 0u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
            m_sg = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2_LOG2E;
            d_sg = 1.0f;
        }

        float4 qv = reinterpret_cast<threadgroup const float4*>(shared_q)[lane]
            * (INK2_INV_SQRT_128 * INK2_LOG2E);
        float4 v_acc4 = float4(0.0f);
        bool has_rel = ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u) && (d_rel > 0u);
        ulong kvh_off = ulong(kvh) * 128ul;
        ulong stride4 = kv_dim >> 2u;
        uint w_mask = p.window_size - 1u;
        bool pow2_w = (p.window_size > 0u) && ((p.window_size & w_mask) == 0u);

        for (uint blk = sg * 32u; blk < visible; blk += INK2_ATTN_SIMDGROUPS * 32u) {
            uint count = min(32u, visible - blk);
            uint kp0 = k_start + blk;
            float rb = 0.0f;
            if (has_rel && lane < count) {
                uint dist_t = pos - (kp0 + lane);
                if (dist_t < p.rel_extent) {
                    ulong rel_col = ulong(dist_t);
                    ulong rel_stride = ulong(p.rel_extent);
                    for (uint rc = 0u; rc < d_rel; ++rc) {
                        rb = fma(shared_r[rc], rel_proj[ulong(rc) * rel_stride + rel_col], rb);
                    }
                    rb *= INK2_LOG2E;
                }
            }

            if (kp0 + count <= p.start_pos) {
                uint slot0 = (p.window_size > 0u)
                    ? (pow2_w ? (kp0 & w_mask) : (kp0 % p.window_size))
                    : kp0;
                if (p.window_size == 0u || (slot0 + count <= p.window_size)) {
                    device const ushort4* kh4 =
                        reinterpret_cast<device const ushort4*>(k_hist + ulong(slot0) * kv_dim + kvh_off) + lane;
                    device const ushort4* vh4 =
                        reinterpret_cast<device const ushort4*>(v_hist + ulong(slot0) * kv_dim + kvh_off) + lane;
                    for (uint j = 0u; j < count; ++j) {
                        float4 kv = ink2_bf16x4_to_f32x4(*kh4);
                        float4 vv = ink2_bf16x4_to_f32x4(*vh4);
                        kh4 += stride4;
                        vh4 += stride4;
                        float rel_bias = has_rel ? simd_shuffle(rb, j) : 0.0f;
                        float score = simd_sum(dot(qv, kv)) + rel_bias;
                        if (score > m_sg) {
                            float factor = (m_sg == -INFINITY) ? 0.0f : exp2(m_sg - score);
                            m_sg = score;
                            d_sg = fma(d_sg, factor, 1.0f);
                            v_acc4 = fma(v_acc4, float4(factor), vv);
                        } else if (score > -INFINITY) {
                            float w = exp2(score - m_sg);
                            d_sg += w;
                            v_acc4 = fma(float4(w), vv, v_acc4);
                        }
                    }
                } else {
                    uint slot = slot0;
                    for (uint j = 0u; j < count; ++j) {
                        ulong off = ulong(slot) * kv_dim + kvh_off;
                        float4 kv = ink2_bf16x4_to_f32x4(
                            reinterpret_cast<device const ushort4*>(k_hist + off)[lane]);
                        float4 vv = ink2_bf16x4_to_f32x4(
                            reinterpret_cast<device const ushort4*>(v_hist + off)[lane]);
                        slot = (slot + 1u == p.window_size) ? 0u : (slot + 1u);
                        float rel_bias = has_rel ? simd_shuffle(rb, j) : 0.0f;
                        float score = simd_sum(dot(qv, kv)) + rel_bias;
                        if (score > m_sg) {
                            float factor = (m_sg == -INFINITY) ? 0.0f : exp2(m_sg - score);
                            m_sg = score;
                            d_sg = fma(d_sg, factor, 1.0f);
                            v_acc4 = fma(v_acc4, float4(factor), vv);
                        } else if (score > -INFINITY) {
                            float w = exp2(score - m_sg);
                            d_sg += w;
                            v_acc4 = fma(float4(w), vv, v_acc4);
                        }
                    }
                }
            } else {
                for (uint j = 0u; j < count; ++j) {
                    uint kp = kp0 + j;
                    float4 kv;
                    float4 vv;
                    if (kp < p.start_pos) {
                        uint slot = (p.window_size > 0u)
                            ? (pow2_w ? (kp & w_mask) : (kp % p.window_size))
                            : kp;
                        ulong off = ulong(slot) * kv_dim + kvh_off;
                        kv = ink2_bf16x4_to_f32x4(
                            reinterpret_cast<device const ushort4*>(k_hist + off)[lane]);
                        vv = ink2_bf16x4_to_f32x4(
                            reinterpret_cast<device const ushort4*>(v_hist + off)[lane]);
                    } else {
                        ulong off = ulong(kp - p.start_pos) * kv_dim + kvh_off;
                        kv = reinterpret_cast<device const float4*>(k_batch + off)[lane];
                        vv = reinterpret_cast<device const float4*>(v_batch + off)[lane];
                    }
                    float rel_bias = has_rel ? simd_shuffle(rb, j) : 0.0f;
                    float score = simd_sum(dot(qv, kv)) + rel_bias;
                    if (score > m_sg) {
                        float factor = (m_sg == -INFINITY) ? 0.0f : exp2(m_sg - score);
                        m_sg = score;
                        d_sg = fma(d_sg, factor, 1.0f);
                        v_acc4 = fma(v_acc4, float4(factor), vv);
                    } else if (score > -INFINITY) {
                        float w = exp2(score - m_sg);
                        d_sg += w;
                        v_acc4 = fma(float4(w), vv, v_acc4);
                    }
                }
            }
        }

        if (lane == 0u) {
            shared_m[sg] = m_sg;
            shared_d[sg] = d_sg;
        }
        reinterpret_cast<threadgroup float4*>(shared_v + sg * INK2_ATTN_MAX_HD)[lane] = v_acc4;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float m_max = shared_m[0];
            for (uint s = 1u; s < INK2_ATTN_SIMDGROUPS; ++s) {
                m_max = max(m_max, shared_m[s]);
            }
            float denom = 0.0f;
            float4 v_sum = float4(0.0f);
            for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
                float ms = shared_m[s];
                if (ms > -INFINITY && m_max > -INFINITY) {
                    float sc = exp2(ms - m_max);
                    denom = fma(shared_d[s], sc, denom);
                    float4 sv = reinterpret_cast<threadgroup const float4*>(
                        shared_v + s * INK2_ATTN_MAX_HD)[lane];
                    v_sum = fma(sv, float4(sc), v_sum);
                }
            }
            float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float4 val = v_sum * inv_denom;
            ulong out_base = ulong(qi) * q_dim + ulong(h) * 128ul;
            if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
                float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
                val *= float4(
                    ink2_sigmoid_f32(g4.x),
                    ink2_sigmoid_f32(g4.y),
                    ink2_sigmoid_f32(g4.z),
                    ink2_sigmoid_f32(g4.w)
                );
            }
            reinterpret_cast<device float4*>(out + out_base)[lane] = val;
        }
        return;
    }

    float m_sg = -INFINITY;
    float d_sg = 0.0f;
    if (sg == 0u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
        m_sg = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)];
        d_sg = 1.0f;
    }
    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint step = sg; step < visible; step += INK2_ATTN_SIMDGROUPS) {
        uint kp = k_start + step;
        bool from_hist = (kp < p.start_pos);
        ulong off;
        if (from_hist) {
            uint slot = (p.window_size > 0u) ? (kp % p.window_size) : kp;
            off = ulong(slot) * kv_dim + ulong(kvh) * ulong(hd);
        } else {
            off = ulong(kp - p.start_pos) * kv_dim + ulong(kvh) * ulong(hd);
        }

        float k_fac = 1.0f;
        if ((p.flags & INK2_ATTN_FLAG_CLIP_KEYS) != 0u) {
            float k_sq = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                float kv = from_hist ? ink2_bf16_to_f32(k_hist[off + ulong(j)]) : k_batch[off + ulong(j)];
                k_sq = fma(kv, kv, k_sq);
            }
            k_fac = min(1.0f, p.qk_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
        }

        float dot_part = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float kv = from_hist ? ink2_bf16_to_f32(k_hist[off + ulong(j)]) : k_batch[off + ulong(j)];
            dot_part = fma(shared_q[j], kv * k_fac, dot_part);
        }

        float rel_part = 0.0f;
        uint dist = pos - kp;
        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && dist < p.rel_extent) {
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                rel_part = fma(
                    shared_r[rc],
                    rel_proj[ulong(rc) * ulong(p.rel_extent) + ulong(dist)],
                    rel_part
                );
            }
        }

        float score = simd_sum(dot_part * inv_sqrt_hd + rel_part);

        float v_fac = 1.0f;
        if ((p.flags & INK2_ATTN_FLAG_NORM_V) != 0u) {
            float v_sq = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                float vv = from_hist ? ink2_bf16_to_f32(v_hist[off + ulong(j)]) : v_batch[off + ulong(j)];
                v_sq = fma(vv, vv, v_sq);
            }
            v_fac = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);
        }

        float new_m = max(m_sg, score);
        float rescale = (m_sg == -INFINITY) ? 0.0f : precise::exp(m_sg - new_m);
        float w = (new_m == -INFINITY) ? 0.0f : precise::exp(score - new_m);
        d_sg = fma(d_sg, rescale, w);
        m_sg = new_m;

        uint slot_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
            float vv = from_hist ? ink2_bf16_to_f32(v_hist[off + ulong(j)]) : v_batch[off + ulong(j)];
            v_acc[slot_idx] = fma(w, vv * v_fac, v_acc[slot_idx] * rescale);
        }
    }

    if (lane == 0u) {
        shared_m[sg] = m_sg;
        shared_d[sg] = d_sg;
    }
    {
        uint slot_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
            shared_v[sg * INK2_ATTN_MAX_HD + j] = v_acc[slot_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = shared_m[0];
        for (uint s = 1u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            m_max = max(m_max, shared_m[s]);
        }
        float scales[INK2_ATTN_SIMDGROUPS];
        float denom = 0.0f;
        for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            float sc = (shared_m[s] == -INFINITY || m_max == -INFINITY)
                ? 0.0f
                : exp2((shared_m[s] - m_max) * INK2_LOG2E);
            scales[s] = sc;
            denom = fma(shared_d[s], sc, denom);
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        for (uint j = lane; j < hd; j += 32u) {
            float v_sum = 0.0f;
            for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
                v_sum = fma(shared_v[s * INK2_ATTN_MAX_HD + j], scales[s], v_sum);
            }
            float val = v_sum * inv_denom;
            if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
                val *= ink2_sigmoid_f32(attn_gate[out_base + ulong(j)]);
            }
            out[out_base + ulong(j)] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. GQA-Shared Split-KV BF16 Attention (`HD = 128`, `1 <= GQA <= 4`)
// ---------------------------------------------------------------------------
//
// `p.pad0` = `splits` (>= 1), `p.pad1` = `chunk_keys` (> 0).
// - `attn_relpos_bf16_kv_gqa_split`: 1 simdgroup (`32` threads) per
//   `(kvh, split, qi)`. Loads each BF16 K/V vector (4-key pipelined `ushort4`)
//   and `rel_proj` row ONCE and reuses it across all `GQA` query heads in
//   registers (zero TG barriers, high GPU occupancy across 40-76+ cores for
//   both `M = 1` decode and `M = 2..=15` L2-cached speculative verify).
// - `attn_relpos_bf16_kv_reduce`: 1 simdgroup per `(q_head, qi)` merging
//   `splits` partials + optional `sinks` + optional `sigmoid(attn_gate)`.

template <uint GQA>
INK2_INLINE void ink2_gqa_split_body(device const float* q,
                                     device const ushort* k_hist,
                                     device const ushort* v_hist,
                                     device const float* k_batch,
                                     device const float* v_batch,
                                     device const float* r_queries,
                                     device const float* rel_proj,
                                     device const float* q_scale,
                                     device const float* r_scale,
                                     device const float* sinks,
                                     device const float* attn_gate,
                                     device float* partial_v,
                                     device float* partial_ml,
                                     device float* out,
                                     RelPosAttnParams p,
                                     uint kvh,
                                     uint split,
                                     uint qi,
                                     uint lane,
                                     threadgroup float* shared_r) {
    const uint splits = p.pad0;
    const uint chunk_keys = p.pad1;
    const uint h0 = kvh * GQA;
    const uint pos = p.start_pos + qi;
    const uint k_end = pos + 1u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    const uint visible = k_end - k_start;
    const uint slice_lo = split * chunk_keys;
    const uint slice_hi = min(visible, slice_lo + chunk_keys);

    if (slice_lo >= slice_hi) {
        if (splits > 1u && lane == 0u) {
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                ulong slot_idx = (ulong(qi) * ulong(p.num_q_heads) + ulong(h0 + g)) * ulong(splits) + ulong(split);
                partial_ml[slot_idx * 2ul + 0ul] = -INFINITY;
                partial_ml[slot_idx * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

    const ulong q_dim = ulong(p.num_q_heads) * 128ul;
    const ulong kv_dim = ulong(p.num_kv_heads) * 128ul;
    const ulong kvh_off = ulong(kvh) * 128ul;
    const ulong stride4 = kv_dim >> 2u;
    const uint d_rel = p.d_rel;
    const bool has_rel = ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u) && (d_rel > 0u);
    const bool has_q_scale = (p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u;
    const bool has_q_clip = (p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u;
    const bool has_r_scale = (p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u;
    const bool has_r_clip = (p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u;

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    float4 qv[GQA];
    float4 vacc[GQA];
    float m[GQA];
    float d[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        uint h = h0 + g;
        ulong q_base = ulong(qi) * q_dim + ulong(h) * 128ul;
        float4 val = reinterpret_cast<device const float4*>(q + q_base)[lane];
        if (has_q_scale) {
            val *= reinterpret_cast<device const float4*>(q_scale + ulong(h) * 128ul)[lane];
        }
        float q_fac = tau * (INK2_INV_SQRT_128 * INK2_LOG2E);
        if (has_q_clip) {
            float q_norm_sq = simd_sum(dot(val, val));
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        qv[g] = val * q_fac;
        vacc[g] = float4(0.0f);
        if (splits == 1u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
            m[g] = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2_LOG2E;
            d[g] = 1.0f;
        } else {
            m[g] = -INFINITY;
            d[g] = 0.0f;
        }
    }

    if (has_rel) {
        ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            uint h = h0 + g;
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if (has_r_scale) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[g * INK2_ATTN_MAX_DREL + rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_fac = tau * INK2_LOG2E;
            if (has_r_clip) {
                float r_norm_sq = simd_sum(r_sq);
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[g * INK2_ATTN_MAX_DREL + rc] *= r_fac;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint w_mask = p.window_size - 1u;
    const bool pow2_w = (p.window_size > 0u) && ((p.window_size & w_mask) == 0u);
    const ulong rel_stride = ulong(p.rel_extent);

    for (uint blk = slice_lo; blk < slice_hi; blk += 32u) {
        uint count = min(32u, slice_hi - blk);
        uint kp0 = k_start + blk;
        float rb[GQA];
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            rb[g] = 0.0f;
        }
        if (has_rel && lane < count) {
            uint dist_t = pos - (kp0 + lane);
            if (dist_t < p.rel_extent) {
                ulong rel_col = ulong(dist_t);
                for (uint rc = 0u; rc < d_rel; ++rc) {
                    float rp = rel_proj[ulong(rc) * rel_stride + rel_col];
                    #pragma unroll
                    for (uint g = 0u; g < GQA; ++g) {
                        rb[g] = fma(shared_r[g * INK2_ATTN_MAX_DREL + rc], rp, rb[g]);
                    }
                }
            }
        }

        if (kp0 + count <= p.start_pos) {
            uint slot0 = (p.window_size > 0u)
                ? (pow2_w ? (kp0 & w_mask) : (kp0 % p.window_size))
                : kp0;
            if (p.window_size == 0u || (slot0 + count <= p.window_size)) {
                device const ushort4* kh4 =
                    reinterpret_cast<device const ushort4*>(k_hist + ulong(slot0) * kv_dim + kvh_off) + lane;
                device const ushort4* vh4 =
                    reinterpret_cast<device const ushort4*>(v_hist + ulong(slot0) * kv_dim + kvh_off) + lane;
                uint j = 0u;
                for (; j + 3u < count; j += 4u) {
                    float4 kv0 = ink2_bf16x4_to_f32x4(kh4[0]);
                    float4 kv1 = ink2_bf16x4_to_f32x4(kh4[stride4]);
                    float4 kv2 = ink2_bf16x4_to_f32x4(kh4[stride4 * 2ul]);
                    float4 kv3 = ink2_bf16x4_to_f32x4(kh4[stride4 * 3ul]);
                    kh4 += stride4 * 4ul;

                    float s0[GQA], s1[GQA], s2[GQA], s3[GQA];
                    #pragma unroll
                    for (uint g = 0u; g < GQA; ++g) {
                        s0[g] = simd_sum(dot(qv[g], kv0)) + (has_rel ? simd_shuffle(rb[g], j + 0u) : 0.0f);
                        s1[g] = simd_sum(dot(qv[g], kv1)) + (has_rel ? simd_shuffle(rb[g], j + 1u) : 0.0f);
                        s2[g] = simd_sum(dot(qv[g], kv2)) + (has_rel ? simd_shuffle(rb[g], j + 2u) : 0.0f);
                        s3[g] = simd_sum(dot(qv[g], kv3)) + (has_rel ? simd_shuffle(rb[g], j + 3u) : 0.0f);
                    }

                    float4 vv0 = ink2_bf16x4_to_f32x4(vh4[0]);
                    float4 vv1 = ink2_bf16x4_to_f32x4(vh4[stride4]);
                    float4 vv2 = ink2_bf16x4_to_f32x4(vh4[stride4 * 2ul]);
                    float4 vv3 = ink2_bf16x4_to_f32x4(vh4[stride4 * 3ul]);
                    vh4 += stride4 * 4ul;

                    #pragma unroll
                    for (uint g = 0u; g < GQA; ++g) {
                        float m4 = max(max(s0[g], s1[g]), max(s2[g], s3[g]));
                        float new_m = max(m[g], m4);
                        if (new_m > -INFINITY) {
                            if (new_m > m[g]) {
                                float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - new_m);
                                m[g] = new_m;
                                d[g] *= factor;
                                vacc[g] *= factor;
                            }
                            float w0 = exp2(s0[g] - m[g]);
                            float w1 = exp2(s1[g] - m[g]);
                            float w2 = exp2(s2[g] - m[g]);
                            float w3 = exp2(s3[g] - m[g]);
                            d[g] += (w0 + w1) + (w2 + w3);
                            vacc[g] = fma(float4(w0), vv0, vacc[g]);
                            vacc[g] = fma(float4(w1), vv1, vacc[g]);
                            vacc[g] = fma(float4(w2), vv2, vacc[g]);
                            vacc[g] = fma(float4(w3), vv3, vacc[g]);
                        }
                    }
                }
                for (; j < count; ++j) {
                    float4 kv = ink2_bf16x4_to_f32x4(*kh4);
                    float4 vv = ink2_bf16x4_to_f32x4(*vh4);
                    kh4 += stride4;
                    vh4 += stride4;
                    #pragma unroll
                    for (uint g = 0u; g < GQA; ++g) {
                        float score = simd_sum(dot(qv[g], kv))
                            + (has_rel ? simd_shuffle(rb[g], j) : 0.0f);
                        if (score > m[g]) {
                            float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                            m[g] = score;
                            d[g] = fma(d[g], factor, 1.0f);
                            vacc[g] = fma(vacc[g], float4(factor), vv);
                        } else if (score > -INFINITY) {
                            float w = exp2(score - m[g]);
                            d[g] += w;
                            vacc[g] = fma(float4(w), vv, vacc[g]);
                        }
                    }
                }
            } else {
                uint slot = slot0;
                for (uint j = 0u; j < count; ++j) {
                    ulong off = ulong(slot) * kv_dim + kvh_off;
                    float4 kv = ink2_bf16x4_to_f32x4(
                        reinterpret_cast<device const ushort4*>(k_hist + off)[lane]);
                    float4 vv = ink2_bf16x4_to_f32x4(
                        reinterpret_cast<device const ushort4*>(v_hist + off)[lane]);
                    slot = (slot + 1u == p.window_size) ? 0u : (slot + 1u);
                    #pragma unroll
                    for (uint g = 0u; g < GQA; ++g) {
                        float score = simd_sum(dot(qv[g], kv))
                            + (has_rel ? simd_shuffle(rb[g], j) : 0.0f);
                        if (score > m[g]) {
                            float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                            m[g] = score;
                            d[g] = fma(d[g], factor, 1.0f);
                            vacc[g] = fma(vacc[g], float4(factor), vv);
                        } else if (score > -INFINITY) {
                            float w = exp2(score - m[g]);
                            d[g] += w;
                            vacc[g] = fma(float4(w), vv, vacc[g]);
                        }
                    }
                }
            }
        } else {
            for (uint j = 0u; j < count; ++j) {
                uint kp = kp0 + j;
                float4 kv;
                float4 vv;
                if (kp < p.start_pos) {
                    uint slot = (p.window_size > 0u)
                        ? (pow2_w ? (kp & w_mask) : (kp % p.window_size))
                        : kp;
                    ulong off = ulong(slot) * kv_dim + kvh_off;
                    kv = ink2_bf16x4_to_f32x4(
                        reinterpret_cast<device const ushort4*>(k_hist + off)[lane]);
                    vv = ink2_bf16x4_to_f32x4(
                        reinterpret_cast<device const ushort4*>(v_hist + off)[lane]);
                } else {
                    ulong off = ulong(kp - p.start_pos) * kv_dim + kvh_off;
                    kv = reinterpret_cast<device const float4*>(k_batch + off)[lane];
                    vv = reinterpret_cast<device const float4*>(v_batch + off)[lane];
                }
                #pragma unroll
                for (uint g = 0u; g < GQA; ++g) {
                    float score = simd_sum(dot(qv[g], kv))
                        + (has_rel ? simd_shuffle(rb[g], j) : 0.0f);
                    if (score > m[g]) {
                        float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                        m[g] = score;
                        d[g] = fma(d[g], factor, 1.0f);
                        vacc[g] = fma(vacc[g], float4(factor), vv);
                    } else if (score > -INFINITY) {
                        float w = exp2(score - m[g]);
                        d[g] += w;
                        vacc[g] = fma(float4(w), vv, vacc[g]);
                    }
                }
            }
        }
    }

    if (splits == 1u) {
        const bool has_gate = (p.flags & INK2_ATTN_FLAG_GATE) != 0u;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float inv_d = (d[g] > 0.0f) ? (1.0f / d[g]) : 0.0f;
            float4 val = vacc[g] * inv_d;
            ulong out_base = ulong(qi) * q_dim + ulong(h0 + g) * 128ul;
            if (has_gate) {
                float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
                val *= float4(
                    ink2_sigmoid_f32(g4.x),
                    ink2_sigmoid_f32(g4.y),
                    ink2_sigmoid_f32(g4.z),
                    ink2_sigmoid_f32(g4.w)
                );
            }
            reinterpret_cast<device float4*>(out + out_base)[lane] = val;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            ulong slot_idx = (ulong(qi) * ulong(p.num_q_heads) + ulong(h0 + g)) * ulong(splits) + ulong(split);
            reinterpret_cast<device float4*>(partial_v + slot_idx * 128ul)[lane] = vacc[g];
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m[g];
                partial_ml[slot_idx * 2ul + 1ul] = d[g];
            }
        }
    }
}

kernel void attn_relpos_bf16_kv_gqa_split(device const float* q [[buffer(0)]],
                                                 device const ushort* k_hist [[buffer(1)]],
                                                 device const ushort* v_hist [[buffer(2)]],
                                                 device const float* k_batch [[buffer(3)]],
                                                 device const float* v_batch [[buffer(4)]],
                                                 device const float* r_queries [[buffer(5)]],
                                                 device const float* rel_proj [[buffer(6)]],
                                                 device const float* q_scale [[buffer(7)]],
                                                 device const float* r_scale [[buffer(8)]],
                                                 device const float* sinks [[buffer(9)]],
                                                 device const float* attn_gate [[buffer(10)]],
                                                 device float* partial_v [[buffer(11)]],
                                                 device float* partial_ml [[buffer(12)]],
                                                 device float* out [[buffer(13)]],
                                                 constant RelPosAttnParams& p [[buffer(14)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint splits = p.pad0;
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    const uint qi = group.y;
    if (kvh >= p.num_kv_heads || qi >= p.num_queries || p.head_dim != 128u) {
        return;
    }
    threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 3u) {
        ink2_gqa_split_body<3u>(
            q, k_hist, v_hist, k_batch, v_batch, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, p, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 4u) {
        ink2_gqa_split_body<4u>(
            q, k_hist, v_hist, k_batch, v_batch, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, p, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 2u) {
        ink2_gqa_split_body<2u>(
            q, k_hist, v_hist, k_batch, v_batch, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, p, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 1u) {
        ink2_gqa_split_body<1u>(
            q, k_hist, v_hist, k_batch, v_batch, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, p, kvh, split, qi, lane, shared_r
        );
    }
}

struct RelPosAttnBatchedParams {
    RelPosAttnParams base;
    uint num_lanes;
    uint max_lane_rows;
    uint pad_b0;
    uint pad_b1;
};

// Multi-lane (`1..=8`) GQA-shared Split-KV BF16 attention across isolated per-lane KV caches
// (`k_hist0..7`, `v_hist0..7`) in ONE kernel dispatch per virtual visit.
kernel void attn_relpos_bf16_kv_gqa_split_b8(device const float* q [[buffer(0)]],
                                             device const float* k_batch [[buffer(1)]],
                                             device const float* v_batch [[buffer(2)]],
                                             device const float* r_queries [[buffer(3)]],
                                             device const float* rel_proj [[buffer(4)]],
                                             device const float* q_scale [[buffer(5)]],
                                             device const float* r_scale [[buffer(6)]],
                                             device const float* sinks [[buffer(7)]],
                                             device const float* attn_gate [[buffer(8)]],
                                             device float* partial_v [[buffer(9)]],
                                             device float* partial_ml [[buffer(10)]],
                                             device float* out [[buffer(11)]],
                                             device const ushort* k_hist0 [[buffer(12)]],
                                             device const ushort* k_hist1 [[buffer(13)]],
                                             device const ushort* k_hist2 [[buffer(14)]],
                                             device const ushort* k_hist3 [[buffer(15)]],
                                             device const ushort* k_hist4 [[buffer(16)]],
                                             device const ushort* k_hist5 [[buffer(17)]],
                                             device const ushort* k_hist6 [[buffer(18)]],
                                             device const ushort* k_hist7 [[buffer(19)]],
                                             device const ushort* v_hist0 [[buffer(20)]],
                                             device const ushort* v_hist1 [[buffer(21)]],
                                             device const ushort* v_hist2 [[buffer(22)]],
                                             device const ushort* v_hist3 [[buffer(23)]],
                                             device const ushort* v_hist4 [[buffer(24)]],
                                             device const ushort* v_hist5 [[buffer(25)]],
                                             device const ushort* v_hist6 [[buffer(26)]],
                                             device const ushort* v_hist7 [[buffer(27)]],
                                             constant RelPosAttnBatchedParams& bp [[buffer(28)]],
                                             constant uint4* lane_meta [[buffer(29)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    RelPosAttnParams p = bp.base;
    const uint splits = p.pad0;
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    const uint lane_idx = group.y / bp.max_lane_rows;
    const uint local_qi = group.y % bp.max_lane_rows;
    if (kvh >= p.num_kv_heads || lane_idx >= bp.num_lanes || p.head_dim != 128u) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    if (local_qi >= lane_rows) {
        return;
    }
    p.num_queries = lane_rows;
    p.start_pos = meta.z;
    p.window_size = meta.w;

    device const ushort* k_hist = k_hist0;
    device const ushort* v_hist = v_hist0;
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

    const ulong q_dim = ulong(p.num_q_heads) * 128ul;
    const ulong kv_dim = ulong(p.num_kv_heads) * 128ul;
    const ulong r_dim = ulong(p.num_q_heads) * ulong(p.d_rel);
    const ulong split_slots = ulong(row_off) * ulong(p.num_q_heads) * ulong(splits);

    device const float* q_l = q + ulong(row_off) * q_dim;
    device const float* kb_l = k_batch + ulong(row_off) * kv_dim;
    device const float* vb_l = v_batch + ulong(row_off) * kv_dim;
    device const float* rq_l = r_queries + ulong(row_off) * r_dim;
    device const float* sk_l = sinks + ulong(row_off) * ulong(p.num_q_heads);
    device const float* gt_l = attn_gate + ulong(row_off) * q_dim;
    device float* pv_l = partial_v + split_slots * 128ul;
    device float* pml_l = partial_ml + split_slots * 2ul;
    device float* out_l = out + ulong(row_off) * q_dim;

    threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 3u) {
        ink2_gqa_split_body<3u>(
            q_l, k_hist, v_hist, kb_l, vb_l, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, p, kvh, split, local_qi, lane, shared_r
        );
    } else if (n_rep == 4u) {
        ink2_gqa_split_body<4u>(
            q_l, k_hist, v_hist, kb_l, vb_l, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, p, kvh, split, local_qi, lane, shared_r
        );
    } else if (n_rep == 2u) {
        ink2_gqa_split_body<2u>(
            q_l, k_hist, v_hist, kb_l, vb_l, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, p, kvh, split, local_qi, lane, shared_r
        );
    } else if (n_rep == 1u) {
        ink2_gqa_split_body<1u>(
            q_l, k_hist, v_hist, kb_l, vb_l, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, p, kvh, split, local_qi, lane, shared_r
        );
    }
}

// Merge `splits` split-KV partials (`HD = 128`) + optional `sinks` + optional `sigmoid(attn_gate)`.
// Grid `(num_q_heads, num_queries, 1)`, `32` threads (1 simdgroup) per threadgroup.
kernel void attn_relpos_bf16_kv_reduce(device const float* partial_v [[buffer(0)]],
                                              device const float* partial_ml [[buffer(1)]],
                                              device const float* sinks [[buffer(2)]],
                                              device const float* attn_gate [[buffer(3)]],
                                              device float* out [[buffer(4)]],
                                              constant RelPosAttnParams& p [[buffer(5)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint qi = group.y;
    if (h >= p.num_q_heads || qi >= p.num_queries || p.head_dim != 128u) {
        return;
    }

    const uint splits = p.pad0;
    const ulong base_slot = (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * ulong(splits);
    const bool has_sinks = (p.flags & INK2_ATTN_FLAG_SINKS) != 0u;
    const float sink_m = has_sinks
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2_LOG2E)
        : -INFINITY;

    float lane_max = (lane == 0u) ? sink_m : -INFINITY;
    for (uint s = lane; s < splits; s += 32u) {
        lane_max = max(lane_max, partial_ml[(base_slot + ulong(s)) * 2ul]);
    }
    float m_max = simd_max(lane_max);

    float denom = (has_sinks && m_max > -INFINITY) ? exp2(sink_m - m_max) : 0.0f;
    float4 v_sum = float4(0.0f);
    if (m_max > -INFINITY) {
        for (uint s = 0u; s < splits; ++s) {
            float2 ml = *reinterpret_cast<device const float2*>(partial_ml + (base_slot + ulong(s)) * 2ul);
            if (ml.x > -INFINITY) {
                float sc = exp2(ml.x - m_max);
                denom = fma(ml.y, sc, denom);
                float4 pv = reinterpret_cast<device const float4*>(
                    partial_v + (base_slot + ulong(s)) * 128ul)[lane];
                v_sum = fma(pv, float4(sc), v_sum);
            }
        }
    }

    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 val = v_sum * inv_denom;
    ulong out_base = (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * 128ul;
    if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
        float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
        val *= float4(
            ink2_sigmoid_f32(g4.x),
            ink2_sigmoid_f32(g4.y),
            ink2_sigmoid_f32(g4.z),
            ink2_sigmoid_f32(g4.w)
        );
    }
    if ((p.flags & INK2_ATTN_FLAG_OUT_F16) != 0u) {
        device half* out_h = reinterpret_cast<device half*>(out);
        reinterpret_cast<device half4*>(out_h + out_base)[lane] =
            half4(clamp(val, float4(-65504.0f), float4(65504.0f)));
        if (qi == 0u && p.pad1 > p.num_queries) {
            const ulong q_dim = ulong(p.num_q_heads) * 128ul;
            const ulong h_off = ulong(h) * 128ul;
            for (uint pr = p.num_queries; pr < p.pad1; ++pr) {
                reinterpret_cast<device half4*>(out_h + ulong(pr) * q_dim + h_off)[lane] = half4(0.0h);
            }
        }
    } else {
        reinterpret_cast<device float4*>(out + out_base)[lane] = val;
    }
}

// ---------------------------------------------------------------------------
// 5. Rank-R Tanh Loop Message Controllers
// ---------------------------------------------------------------------------

struct LoopConcatParams {
    uint rows;
    uint hidden_size;
    float eps;
    uint pad0;
};

// Headless RMSNorm of `cur` and `msg` concatenated into `[rows, 2 * D]`.
kernel void loop_rms_concat_f32(device const float* cur [[buffer(0)]],
                                         device const float* msg [[buffer(1)]],
                                         device float* out [[buffer(2)]],
                                         constant LoopConcatParams& p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint threads [[threads_per_threadgroup]]) {
    if (row >= p.rows) {
        return;
    }
    uint d = p.hidden_size;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;

    threadgroup float shared_cur[32];
    threadgroup float shared_msg[32];

    device const float* c_row = cur + ulong(row) * ulong(d);
    device const float* m_row = msg + ulong(row) * ulong(d);
    device float* dst = out + ulong(row) * ulong(2u * d);

    float c_sq = 0.0f;
    float m_sq = 0.0f;
    for (uint i = tid; i < d; i += threads) {
        float cv = c_row[i];
        float mv = m_row[i];
        c_sq = fma(cv, cv, c_sq);
        m_sq = fma(mv, mv, m_sq);
    }
    float c_part = simd_sum(c_sq);
    float m_part = simd_sum(m_sq);
    if (lane == 0u) {
        shared_cur[sg] = c_part;
        shared_msg[sg] = m_part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_total = simd_sum(lane < num_sg ? shared_cur[lane] : 0.0f);
    float m_total = simd_sum(lane < num_sg ? shared_msg[lane] : 0.0f);
    if (sg == 0u && lane == 0u) {
        shared_cur[0] = rsqrt(c_total / float(d) + p.eps);
        shared_msg[0] = rsqrt(m_total / float(d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_scale = shared_cur[0];
    float m_scale = shared_msg[0];
    for (uint i = tid; i < d; i += threads) {
        dst[i] = c_row[i] * c_scale;
        dst[d + i] = m_row[i] * m_scale;
    }
}

struct LoopControllerMixParams {
    uint rows;
    uint hidden_size;
    uint rank;
    uint pad0;
};

constant uint INK2_MAX_CTRL_RANK = 256u;

// Fused `forget` + `gain` low-rank projections (`R <= 256`) + tanh gated mix
// over dense FP32 or BF16 `[D, R]` controller weights.
template <bool W_BF16, typename WT>
INK2_INLINE void ink2_loop_controller_mix_impl(device const float* cur,
                                               device const float* msg,
                                               device const float* gate,
                                               device const WT* w_forget,
                                               device const WT* w_gain,
                                               device float* out,
                                               constant LoopControllerMixParams& p,
                                               uint2 group,
                                               uint tid,
                                               threadgroup float* shared_gate) {
    uint row = group.y;
    if (row >= p.rows) {
        return;
    }
    uint r_len = p.rank;
    device const float* g_row = gate + ulong(row) * ulong(r_len);
    for (uint r = tid; r < r_len; r += 64u) {
        shared_gate[r] = g_row[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col = group.x * 64u + tid;
    if (col >= p.hidden_size) {
        return;
    }
    device const WT* wf_row = w_forget + ulong(col) * ulong(r_len);
    device const WT* wg_row = w_gain + ulong(col) * ulong(r_len);

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (uint r = 0u; r < r_len; ++r) {
        float gv = shared_gate[r];
        float wf;
        float wg;
        if constexpr (W_BF16) {
            wf = ink2_bf16_to_f32(wf_row[r]);
            wg = ink2_bf16_to_f32(wg_row[r]);
        } else {
            wf = wf_row[r];
            wg = wg_row[r];
        }
        f_acc = fma(wf, gv, f_acc);
        g_acc = fma(wg, gv, g_acc);
    }

    ulong idx = ulong(row) * ulong(p.hidden_size) + ulong(col);
    float forget = ink2_tanh_f32(f_acc);
    float gain = ink2_tanh_f32(g_acc);
    out[idx] = fma(1.0f - forget, cur[idx], gain * msg[idx]);
}

kernel void loop_controller_mix_f32(device const float* cur [[buffer(0)]],
                                             device const float* msg [[buffer(1)]],
                                             device const float* gate [[buffer(2)]],
                                             device const float* w_forget [[buffer(3)]],
                                             device const float* w_gain [[buffer(4)]],
                                             device float* out [[buffer(5)]],
                                             constant LoopControllerMixParams& p [[buffer(6)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_gate[INK2_MAX_CTRL_RANK];
    ink2_loop_controller_mix_impl<false>(
        cur, msg, gate, w_forget, w_gain, out, p, group, tid, shared_gate
    );
}

kernel void loop_controller_mix_bf16(device const float* cur [[buffer(0)]],
                                              device const float* msg [[buffer(1)]],
                                              device const float* gate [[buffer(2)]],
                                              device const ushort* w_forget [[buffer(3)]],
                                              device const ushort* w_gain [[buffer(4)]],
                                              device float* out [[buffer(5)]],
                                              constant LoopControllerMixParams& p [[buffer(6)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_gate[INK2_MAX_CTRL_RANK];
    ink2_loop_controller_mix_impl<true>(
        cur, msg, gate, w_forget, w_gain, out, p, group, tid, shared_gate
    );
}

// Coalesced single-row (`rows == 1`, `rank % 8 == 0`) BF16 loop-controller mix:
// `128` threads/TG = `16` output columns/TG x `8` lanes/col, issuing 128-byte coalesced
// `ushort4` x 2 loads per column and reducing via 3-step `simd_shuffle_xor`.
kernel void loop_controller_mix_bf16_r1(device const float* cur [[buffer(0)]],
                                        device const float* msg [[buffer(1)]],
                                        device const float* gate [[buffer(2)]],
                                        device const ushort* w_forget [[buffer(3)]],
                                        device const ushort* w_gain [[buffer(4)]],
                                        device float* out [[buffer(5)]],
                                        constant LoopControllerMixParams& p [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_gate[INK2_MAX_CTRL_RANK];
    uint r_len = p.rank;
    for (uint r = tid; r < r_len; r += 128u) {
        shared_gate[r] = gate[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = tid & 7u;
    uint col = group.x * 16u + (tid >> 3u);
    if (col >= p.hidden_size) {
        return;
    }

    device const ushort* wf_row = w_forget + ulong(col) * ulong(r_len);
    device const ushort* wg_row = w_gain + ulong(col) * ulong(r_len);
    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (uint r = sub * 8u; r < r_len; r += 64u) {
        float4 g0 = *reinterpret_cast<const threadgroup float4*>(shared_gate + r);
        float4 g1 = *reinterpret_cast<const threadgroup float4*>(shared_gate + r + 4u);
        ushort4 wf0 = *reinterpret_cast<device const packed_ushort4*>(wf_row + r);
        ushort4 wf1 = *reinterpret_cast<device const packed_ushort4*>(wf_row + r + 4u);
        ushort4 wg0 = *reinterpret_cast<device const packed_ushort4*>(wg_row + r);
        ushort4 wg1 = *reinterpret_cast<device const packed_ushort4*>(wg_row + r + 4u);
        f_acc += dot(ink2_bf16x4_to_f32x4(wf0), g0) + dot(ink2_bf16x4_to_f32x4(wf1), g1);
        g_acc += dot(ink2_bf16x4_to_f32x4(wg0), g0) + dot(ink2_bf16x4_to_f32x4(wg1), g1);
    }
    f_acc += simd_shuffle_xor(f_acc, 4u);
    f_acc += simd_shuffle_xor(f_acc, 2u);
    f_acc += simd_shuffle_xor(f_acc, 1u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);

    if (sub == 0u) {
        float forget = ink2_tanh_f32(f_acc);
        float gain = ink2_tanh_f32(g_acc);
        out[col] = fma(1.0f - forget, cur[col], gain * msg[col]);
    }
}

// Tiled `8 x 32 x 16` `simdgroup_matrix<float, 8, 8>` fused BF16 loop-controller mix
// (`2 <= rows <= 16`, exact FP32 gate activations x BF16 weights -> register tanh mix).
kernel void loop_controller_mix_bf16_mma_r8(device const float* cur [[buffer(0)]],
                                            device const float* msg [[buffer(1)]],
                                            device const float* gate [[buffer(2)]],
                                            device const ushort* w_forget [[buffer(3)]],
                                            device const ushort* w_gain [[buffer(4)]],
                                            device float* out [[buffer(5)]],
                                            constant LoopControllerMixParams& p [[buffer(6)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint sgi [[simdgroup_index_in_threadgroup]],
                                            uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 8u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    constexpr uint BKP = 20u;

    uint col_base = group.x * BN;
    uint row_base = group.y * BM;
    if (col_base >= p.hidden_size || row_base >= p.rows) {
        return;
    }

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float wf_tile[BN * BKP];
    alignas(16) threadgroup float wg_tile[BN * BKP];

    simdgroup_matrix<float, 8, 8> acc_f(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g(0.0f);

    uint wn = tid >> 2u;          // 0..31
    uint wk4 = (tid & 3u) * 4u;   // 0, 4, 8, 12
    uint wcol = col_base + wn;
    bool valid_col = wcol < p.hidden_size;

    for (uint k0 = 0u; k0 < p.rank; k0 += BK) {
        // 128 threads load 8 x 16 = 128 floats (1 float per thread).
        uint ar = tid >> 4u;
        uint ak = tid & 15u;
        act_tile[ar * BKP + ak] = ((row_base + ar) < p.rows && (k0 + ak) < p.rank)
            ? gate[ulong(row_base + ar) * ulong(p.rank) + ulong(k0 + ak)]
            : 0.0f;

        threadgroup float* fd = &wf_tile[wn * BKP + wk4];
        threadgroup float* gd = &wg_tile[wn * BKP + wk4];
        if (valid_col && (k0 + wk4 + 3u) < p.rank) {
            ulong w_off = ulong(wcol) * ulong(p.rank) + ulong(k0 + wk4);
            ushort4 f_raw = *reinterpret_cast<device const packed_ushort4*>(w_forget + w_off);
            ushort4 g_raw = *reinterpret_cast<device const packed_ushort4*>(w_gain + w_off);
            *reinterpret_cast<threadgroup float4*>(fd) = ink2_bf16x4_to_f32x4(f_raw);
            *reinterpret_cast<threadgroup float4*>(gd) = ink2_bf16x4_to_f32x4(g_raw);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + wk4 + i;
                if (valid_col && ki < p.rank) {
                    ulong w_off = ulong(wcol) * ulong(p.rank) + ulong(ki);
                    fd[i] = ink2_bf16_to_f32(w_forget[w_off]);
                    gd[i] = ink2_bf16_to_f32(w_gain[w_off]);
                } else {
                    fd[i] = 0.0f;
                    gd[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma, mbf, mbg;
            simdgroup_load(ma, &act_tile[ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mbf, &wf_tile[(sgi * 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbg, &wg_tile[(sgi * 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_f, ma, mbf, acc_f);
            simdgroup_multiply_accumulate(acc_g, ma, mbg, acc_g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* f_stage = &wf_tile[sgi * 64u];
    threadgroup float* g_stage = &wg_tile[sgi * 64u];
    simdgroup_store(acc_f, f_stage, 8u, ulong2(0, 0), false);
    simdgroup_store(acc_g, g_stage, 8u, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = slid; idx < 64u; idx += 32u) {
        uint r = row_base + (idx >> 3u);
        uint c = col_base + sgi * 8u + (idx & 7u);
        if (r < p.rows && c < p.hidden_size) {
            ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(c);
            float forget = ink2_tanh_f32(f_stage[idx]);
            float gain = ink2_tanh_f32(g_stage[idx]);
            out[out_idx] = fma(1.0f - forget, cur[out_idx], gain * msg[out_idx]);
        }
    }
}

// Tiled `32 x 32 x 16` `simdgroup_matrix<float, 8, 8>` fused BF16 loop-controller mix
// (`rows > 16` prefill & batched verify, eliminating `ctrl_forget`/`ctrl_gain` DRAM round-trips).
kernel void loop_controller_mix_bf16_mma(device const float* cur [[buffer(0)]],
                                         device const float* msg [[buffer(1)]],
                                         device const float* gate [[buffer(2)]],
                                         device const ushort* w_forget [[buffer(3)]],
                                         device const ushort* w_gain [[buffer(4)]],
                                         device float* out [[buffer(5)]],
                                         constant LoopControllerMixParams& p [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sgi [[simdgroup_index_in_threadgroup]],
                                         uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    constexpr uint BKP = 20u;

    uint grid_cols = (p.hidden_size + BN - 1u) / BN;
    uint grid_rows = (p.rows + BM - 1u) / BM;
    if (group.x >= grid_cols || group.y >= grid_rows) {
        return;
    }
    uint rg_base = (group.y / 8u) * 8u;
    uint rg_len = min(8u, grid_rows - rg_base);
    uint local_id = (group.y - rg_base) * grid_cols + group.x;
    uint col_base = (local_id / rg_len) * BN;
    uint row_base = (rg_base + (local_id % rg_len)) * BM;
    if (col_base >= p.hidden_size || row_base >= p.rows) {
        return;
    }

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float wf_tile[BN * BKP];
    alignas(16) threadgroup float wg_tile[BN * BKP];

    simdgroup_matrix<float, 8, 8> acc_f[4];
    simdgroup_matrix<float, 8, 8> acc_g[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc_f[i] = simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint rc = tid >> 2u;          // 0..31
    uint k4 = (tid & 3u) * 4u;    // 0, 4, 8, 12
    uint r_glob = row_base + rc;
    uint c_glob = col_base + rc;
    bool valid_r = r_glob < p.rows;
    bool valid_c = c_glob < p.hidden_size;

    uint sg_m = (sgi >> 1u) * 16u;
    uint sg_n = (sgi & 1u) * 16u;

    for (uint k0 = 0u; k0 < p.rank; k0 += BK) {
        threadgroup float* ad = &act_tile[rc * BKP + k4];
        if (valid_r && (k0 + k4 + 3u) < p.rank) {
            *reinterpret_cast<threadgroup float4*>(ad) = *reinterpret_cast<device const packed_float4*>(
                gate + ulong(r_glob) * ulong(p.rank) + ulong(k0 + k4)
            );
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                ad[i] = (valid_r && ki < p.rank)
                    ? gate[ulong(r_glob) * ulong(p.rank) + ulong(ki)]
                    : 0.0f;
            }
        }

        threadgroup float* fd = &wf_tile[rc * BKP + k4];
        threadgroup float* gd = &wg_tile[rc * BKP + k4];
        if (valid_c && (k0 + k4 + 3u) < p.rank) {
            ulong w_off = ulong(c_glob) * ulong(p.rank) + ulong(k0 + k4);
            ushort4 f_raw = *reinterpret_cast<device const packed_ushort4*>(w_forget + w_off);
            ushort4 g_raw = *reinterpret_cast<device const packed_ushort4*>(w_gain + w_off);
            *reinterpret_cast<threadgroup float4*>(fd) = ink2_bf16x4_to_f32x4(f_raw);
            *reinterpret_cast<threadgroup float4*>(gd) = ink2_bf16x4_to_f32x4(g_raw);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                if (valid_c && ki < p.rank) {
                    ulong w_off = ulong(c_glob) * ulong(p.rank) + ulong(ki);
                    fd[i] = ink2_bf16_to_f32(w_forget[w_off]);
                    gd[i] = ink2_bf16_to_f32(w_gain[w_off]);
                } else {
                    fd[i] = 0.0f;
                    gd[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma0, ma1, mbf0, mbf1, mbg0, mbg1;
            simdgroup_load(ma0, &act_tile[(sg_m + 0u) * BKP + ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(ma1, &act_tile[(sg_m + 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mbf0, &wf_tile[(sg_n + 0u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbf1, &wf_tile[(sg_n + 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbg0, &wg_tile[(sg_n + 0u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbg1, &wg_tile[(sg_n + 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_f[0], ma0, mbf0, acc_f[0]);
            simdgroup_multiply_accumulate(acc_f[1], ma0, mbf1, acc_f[1]);
            simdgroup_multiply_accumulate(acc_f[2], ma1, mbf0, acc_f[2]);
            simdgroup_multiply_accumulate(acc_f[3], ma1, mbf1, acc_f[3]);
            simdgroup_multiply_accumulate(acc_g[0], ma0, mbg0, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], ma0, mbg1, acc_g[1]);
            simdgroup_multiply_accumulate(acc_g[2], ma1, mbg0, acc_g[2]);
            simdgroup_multiply_accumulate(acc_g[3], ma1, mbg1, acc_g[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* f_stage = &wf_tile[sgi * 64u];
    threadgroup float* g_stage = &wg_tile[sgi * 64u];
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        uint sub_m = (sub >> 1u) * 8u;
        uint sub_n = (sub & 1u) * 8u;
        simdgroup_store(acc_f[sub], f_stage, 8u, ulong2(0, 0), false);
        simdgroup_store(acc_g[sub], g_stage, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = slid; idx < 64u; idx += 32u) {
            uint r = row_base + sg_m + sub_m + (idx >> 3u);
            uint c = col_base + sg_n + sub_n + (idx & 7u);
            if (r < p.rows && c < p.hidden_size) {
                ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(c);
                float forget = ink2_tanh_f32(f_stage[idx]);
                float gain = ink2_tanh_f32(g_stage[idx]);
                out[out_idx] = fma(1.0f - forget, cur[out_idx], gain * msg[out_idx]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Elementwise `(1 - tanh(forget)) * cur + tanh(gain) * msg` when `forget`/`gain`
// were projected by quantized linear layers (`Q4`/`Q5`/`Q6`/`Q8`).
kernel void loop_controller_apply_f32(device const float* cur [[buffer(0)]],
                                               device const float* msg [[buffer(1)]],
                                               device const float* forget_pre [[buffer(2)]],
                                               device const float* gain_pre [[buffer(3)]],
                                               device float* out [[buffer(4)]],
                                               constant uint& count [[buffer(5)]],
                                               uint tid [[thread_position_in_grid]]) {
    if (tid >= count) {
        return;
    }
    float forget = ink2_tanh_f32(forget_pre[tid]);
    float gain = ink2_tanh_f32(gain_pre[tid]);
    out[tid] = fma(1.0f - forget, cur[tid], gain * msg[tid]);
}

// ---------------------------------------------------------------------------
// 6. Block Depth Attention Residuals (`AttnRes`)
// ---------------------------------------------------------------------------

constant uint INK2_MAX_ATTN_RES_STATES = 64u;
constant uint INK2_MAX_ATTN_RES_QUERIES = 8u;

struct AttnResParams {
    uint rows;
    uint hidden_size;
    uint num_blocks;
    uint num_queries;
    uint normalize_values;
    float eps;
    uint q_major;
    uint fuse_flags;
};

// Mixes `blocks[num_blocks, rows, D]` + `cur[rows, D]` against `queries[num_queries, D]`,
// writing `out[rows, num_queries, D]` when `q_major == 0` (legacy) or `out[num_queries, rows, D]`
// when `q_major != 0`. One 256-thread threadgroup per token `row`.
kernel void attn_res_mix_f32(device const float* blocks [[buffer(0)]],
                                      device const float* cur [[buffer(1)]],
                                      device const float* queries [[buffer(2)]],
                                      device float* out [[buffer(3)]],
                                      constant AttnResParams& p [[buffer(4)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint threads [[threads_per_threadgroup]]) {
    if (row >= p.rows) {
        return;
    }

    uint d = p.hidden_size;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    uint n_q = p.num_queries;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;
    bool q_major = (p.q_major != 0u);
    bool vec4_ok = ((d & 3u) == 0u);

    threadgroup float shared_inv_rms[INK2_MAX_ATTN_RES_STATES];
    threadgroup float shared_scores[INK2_MAX_ATTN_RES_QUERIES * INK2_MAX_ATTN_RES_STATES];
    threadgroup float shared_weights[INK2_MAX_ATTN_RES_QUERIES * INK2_MAX_ATTN_RES_STATES];

    float inv_sqrt_d = rsqrt(float(d));

    // Adaptive state reduction:
    // - When `n_states >= num_sg` (`>= 8` states), each simdgroup reduces independent states `s = sg, sg + num_sg, ...`
    //   via `simd_sum` with zero intra-loop barriers.
    // - When `n_states < num_sg` (`1..7` states), all `threads` (`256`) cooperatively reduce each state `s`
    //   so 100% of threads stay active instead of leaving `num_sg - n_states` simdgroups idle.
    if (n_states >= num_sg) {
        for (uint s = sg; s < n_states; s += num_sg) {
            device const float* state_ptr = (s < n_blocks)
                ? (blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d))
                : (cur + ulong(row) * ulong(d));

            float sq = 0.0f;
            float dot_acc[INK2_MAX_ATTN_RES_QUERIES];
            for (uint qi = 0u; qi < n_q; ++qi) {
                dot_acc[qi] = 0.0f;
            }

            if (vec4_ok) {
                uint d4 = d >> 2u;
                device const packed_float4* state4 =
                    reinterpret_cast<device const packed_float4*>(state_ptr);
                for (uint i4 = lane; i4 < d4; i4 += 32u) {
                    float4 v = float4(state4[i4]);
                    sq += dot(v, v);
                    for (uint qi = 0u; qi < n_q; ++qi) {
                        device const packed_float4* q4 =
                            reinterpret_cast<device const packed_float4*>(
                                queries + ulong(qi) * ulong(d)
                            );
                        dot_acc[qi] += dot(v, float4(q4[i4]));
                    }
                }
            } else {
                for (uint i = lane; i < d; i += 32u) {
                    float v = state_ptr[i];
                    sq = fma(v, v, sq);
                    for (uint qi = 0u; qi < n_q; ++qi) {
                        dot_acc[qi] = fma(v, queries[ulong(qi) * ulong(d) + ulong(i)], dot_acc[qi]);
                    }
                }
            }

            float sum_sq = simd_sum(sq);
            float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
            float score_scale = inv_rms * inv_sqrt_d;
            if (lane == 0u) {
                shared_inv_rms[s] = inv_rms;
            }
            for (uint qi = 0u; qi < n_q; ++qi) {
                float dot_total = simd_sum(dot_acc[qi]);
                if (lane == 0u) {
                    shared_scores[qi * INK2_MAX_ATTN_RES_STATES + s] = dot_total * score_scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup float sg_sq[8];
        threadgroup float sg_dot[INK2_MAX_ATTN_RES_QUERIES * 8u];
        for (uint s = 0u; s < n_states; ++s) {
            device const float* state_ptr = (s < n_blocks)
                ? (blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d))
                : (cur + ulong(row) * ulong(d));
            float sq = 0.0f;
            float dot_acc[INK2_MAX_ATTN_RES_QUERIES];
            for (uint qi = 0u; qi < n_q; ++qi) {
                dot_acc[qi] = 0.0f;
            }
            if (vec4_ok) {
                uint d4 = d >> 2u;
                device const packed_float4* state4 =
                    reinterpret_cast<device const packed_float4*>(state_ptr);
                for (uint i4 = tid; i4 < d4; i4 += threads) {
                    float4 v = float4(state4[i4]);
                    sq += dot(v, v);
                    for (uint qi = 0u; qi < n_q; ++qi) {
                        device const packed_float4* q4 =
                            reinterpret_cast<device const packed_float4*>(
                                queries + ulong(qi) * ulong(d)
                            );
                        dot_acc[qi] += dot(v, float4(q4[i4]));
                    }
                }
            } else {
                for (uint i = tid; i < d; i += threads) {
                    float v = state_ptr[i];
                    sq = fma(v, v, sq);
                    for (uint qi = 0u; qi < n_q; ++qi) {
                        dot_acc[qi] = fma(v, queries[ulong(qi) * ulong(d) + ulong(i)], dot_acc[qi]);
                    }
                }
            }
            float sq_p = simd_sum(sq);
            if (lane == 0u) {
                sg_sq[sg] = sq_p;
            }
            for (uint qi = 0u; qi < n_q; ++qi) {
                float dp = simd_sum(dot_acc[qi]);
                if (lane == 0u) {
                    sg_dot[qi * 8u + sg] = dp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float sum_sq = simd_sum(lane < num_sg ? sg_sq[lane] : 0.0f);
                float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
                float score_scale = inv_rms * inv_sqrt_d;
                if (lane == 0u) {
                    shared_inv_rms[s] = inv_rms;
                }
                for (uint qi = 0u; qi < n_q; ++qi) {
                    float dt = simd_sum(lane < num_sg ? sg_dot[qi * 8u + lane] : 0.0f);
                    if (lane == 0u) {
                        shared_scores[qi * INK2_MAX_ATTN_RES_STATES + s] = dt * score_scale;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg == 0u && lane < n_q) {
        uint base = lane * INK2_MAX_ATTN_RES_STATES;
        float max_sc = -INFINITY;
        for (uint s = 0u; s < n_states; ++s) {
            max_sc = max(max_sc, shared_scores[base + s]);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < n_states; ++s) {
            float e = precise::exp(shared_scores[base + s] - max_sc);
            shared_weights[base + s] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (uint s = 0u; s < n_states; ++s) {
            shared_weights[base + s] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vec4_ok) {
        uint d4 = d >> 2u;
        for (uint i4 = tid; i4 < d4; i4 += threads) {
            float4 acc[INK2_MAX_ATTN_RES_QUERIES];
            for (uint qi = 0u; qi < n_q; ++qi) {
                acc[qi] = float4(0.0f);
            }
            for (uint s = 0u; s < n_states; ++s) {
                device const packed_float4* state4 =
                    reinterpret_cast<device const packed_float4*>(
                        (s < n_blocks)
                            ? (blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d))
                            : (cur + ulong(row) * ulong(d))
                    );
                float4 val = float4(state4[i4]);
                if (p.normalize_values != 0u) {
                    val *= shared_inv_rms[s];
                }
                for (uint qi = 0u; qi < n_q; ++qi) {
                    acc[qi] = fma(
                        float4(shared_weights[qi * INK2_MAX_ATTN_RES_STATES + s]),
                        val,
                        acc[qi]
                    );
                }
            }
            if (q_major) {
                for (uint qi = 0u; qi < n_q; ++qi) {
                    device packed_float4* out4 = reinterpret_cast<device packed_float4*>(
                        out + (ulong(qi) * ulong(p.rows) + ulong(row)) * ulong(d)
                    );
                    out4[i4] = acc[qi];
                }
            } else {
                ulong out_row_base = ulong(row) * ulong(n_q) * ulong(d);
                for (uint qi = 0u; qi < n_q; ++qi) {
                    device packed_float4* out4 = reinterpret_cast<device packed_float4*>(
                        out + out_row_base + ulong(qi) * ulong(d)
                    );
                    out4[i4] = acc[qi];
                }
            }
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            float acc[INK2_MAX_ATTN_RES_QUERIES] = {
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
            };
            for (uint s = 0u; s < n_states; ++s) {
                device const float* state_ptr = (s < n_blocks)
                    ? (blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d))
                    : (cur + ulong(row) * ulong(d));
                float val = state_ptr[i];
                if (p.normalize_values != 0u) {
                    val *= shared_inv_rms[s];
                }
                for (uint qi = 0u; qi < n_q; ++qi) {
                    acc[qi] = fma(
                        shared_weights[qi * INK2_MAX_ATTN_RES_STATES + s],
                        val,
                        acc[qi]
                    );
                }
            }
            if (q_major) {
                for (uint qi = 0u; qi < n_q; ++qi) {
                    out[(ulong(qi) * ulong(p.rows) + ulong(row)) * ulong(d) + ulong(i)] = acc[qi];
                }
            } else {
                ulong out_row_base = ulong(row) * ulong(n_q) * ulong(d);
                for (uint qi = 0u; qi < n_q; ++qi) {
                    out[out_row_base + ulong(qi) * ulong(d) + ulong(i)] = acc[qi];
                }
            }
        }
    }
}

// Multi-core 2-pass `AttnRes` for small-batch decode/verify (`rows <= 16`):
// - `attn_res_scores_f32`: grid `(n_states, rows, 1)` (`128` threads/TG) computes `inv_rms[row, s]`
//   and `score[row, qi, s]` across all depth states concurrently across GPU cores.
// - `attn_res_combine_f32`: grid `(ceil(d / 256), rows, 1)` (`64` threads/TG, `float4` per thread)
//   computes softmax weights and blends 256-channel slices across GPU cores.
// Scratch layout per row (`stride = (INK2_MAX_ATTN_RES_QUERIES + 1) * INK2_MAX_ATTN_RES_STATES`):
//   `[0 .. 64)`: `inv_rms[s]`, `[(qi + 1) * 64 .. + 64)`: `scores[qi, s]`.
kernel void attn_res_scores_f32(device const float* blocks [[buffer(0)]],
                                device const float* cur [[buffer(1)]],
                                device const float* queries [[buffer(2)]],
                                device float* scratch [[buffer(3)]],
                                constant AttnResParams& p [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint s = group.x;
    uint row = group.y;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    if (s >= n_states || row >= p.rows) {
        return;
    }

    uint d = p.hidden_size;
    uint d4 = d >> 2u;
    uint n_q = p.num_queries;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup float sg_sq[4];
    threadgroup float sg_dot[INK2_MAX_ATTN_RES_QUERIES * 4u];

    device const packed_float4* state4 = reinterpret_cast<device const packed_float4*>(
        (s < n_blocks)
            ? (blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d))
            : (cur + ulong(row) * ulong(d))
    );

    float sq = 0.0f;
    float dot_acc[INK2_MAX_ATTN_RES_QUERIES];
    for (uint qi = 0u; qi < n_q; ++qi) {
        dot_acc[qi] = 0.0f;
    }
    for (uint i4 = tid; i4 < d4; i4 += 128u) {
        float4 v = float4(state4[i4]);
        sq += dot(v, v);
        for (uint qi = 0u; qi < n_q; ++qi) {
            device const packed_float4* q4 =
                reinterpret_cast<device const packed_float4*>(queries + ulong(qi) * ulong(d));
            dot_acc[qi] += dot(v, float4(q4[i4]));
        }
    }

    float sq_part = simd_sum(sq);
    if (lane == 0u) {
        sg_sq[sg] = sq_part;
    }
    for (uint qi = 0u; qi < n_q; ++qi) {
        float dp = simd_sum(dot_acc[qi]);
        if (lane == 0u) {
            sg_dot[qi * 4u + sg] = dp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]);
        float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
        float score_scale = inv_rms * rsqrt(float(d));
        ulong row_stride = ulong(INK2_MAX_ATTN_RES_QUERIES + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
        device float* dst = scratch + ulong(row) * row_stride;
        dst[s] = inv_rms;
        for (uint qi = 0u; qi < n_q; ++qi) {
            uint b0 = qi * 4u;
            float dot_tot = (sg_dot[b0 + 0u] + sg_dot[b0 + 1u]) + (sg_dot[b0 + 2u] + sg_dot[b0 + 3u]);
            dst[ulong(qi + 1u) * ulong(INK2_MAX_ATTN_RES_STATES) + ulong(s)] = dot_tot * score_scale;
        }
    }
}

kernel void attn_res_combine_f32(device const float* blocks [[buffer(0)]],
                                 device const float* cur [[buffer(1)]],
                                 device const float* scratch [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant AttnResParams& p [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.y;
    if (row >= p.rows) {
        return;
    }
    uint d = p.hidden_size;
    uint d4 = d >> 2u;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    uint n_q = p.num_queries;
    bool q_major = (p.q_major != 0u);

    threadgroup float shared_inv_rms[INK2_MAX_ATTN_RES_STATES];
    threadgroup float shared_weights[INK2_MAX_ATTN_RES_QUERIES * INK2_MAX_ATTN_RES_STATES];

    ulong row_stride = ulong(INK2_MAX_ATTN_RES_QUERIES + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
    device const float* src = scratch + ulong(row) * row_stride;

    for (uint s = tid; s < n_states; s += 64u) {
        shared_inv_rms[s] = src[s];
    }
    if (tid < n_q) {
        device const float* sc = src + ulong(tid + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
        uint w_base = tid * INK2_MAX_ATTN_RES_STATES;
        float max_sc = -INFINITY;
        for (uint s = 0u; s < n_states; ++s) {
            max_sc = max(max_sc, sc[s]);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < n_states; ++s) {
            float e = precise::exp(sc[s] - max_sc);
            shared_weights[w_base + s] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (uint s = 0u; s < n_states; ++s) {
            shared_weights[w_base + s] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i4 = group.x * 64u + tid;
    if (i4 >= d4) {
        return;
    }

    float4 acc[INK2_MAX_ATTN_RES_QUERIES];
    for (uint qi = 0u; qi < n_q; ++qi) {
        acc[qi] = float4(0.0f);
    }
    for (uint s = 0u; s < n_states; ++s) {
        device const packed_float4* state4 = reinterpret_cast<device const packed_float4*>(
            (s < n_blocks)
                ? (blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d))
                : (cur + ulong(row) * ulong(d))
        );
        float4 val = float4(state4[i4]);
        if (p.normalize_values != 0u) {
            val *= shared_inv_rms[s];
        }
        for (uint qi = 0u; qi < n_q; ++qi) {
            acc[qi] = fma(
                float4(shared_weights[qi * INK2_MAX_ATTN_RES_STATES + s]),
                val,
                acc[qi]
            );
        }
    }

    if (q_major) {
        for (uint qi = 0u; qi < n_q; ++qi) {
            device packed_float4* out4 = reinterpret_cast<device packed_float4*>(
                out + (ulong(qi) * ulong(p.rows) + ulong(row)) * ulong(d)
            );
            out4[i4] = acc[qi];
        }
    } else {
        ulong out_row_base = ulong(row) * ulong(n_q) * ulong(d);
        for (uint qi = 0u; qi < n_q; ++qi) {
            device packed_float4* out4 = reinterpret_cast<device packed_float4*>(
                out + out_row_base + ulong(qi) * ulong(d)
            );
            out4[i4] = acc[qi];
        }
    }
}

static __attribute__((noinline)) void attn_res_mix_bf16_f32_fallback(
    device const ushort* blocks,
    device const float* cur,
    device const float* queries,
    device float* out,
    device const float* gamma,
    constant AttnResParams& p,
    uint row,
    uint tid,
    uint threads,
    threadgroup float* shared_inv_rms,
    threadgroup float* shared_scores,
    threadgroup float* shared_weights,
    threadgroup float* sg_sq
) {
    uint d = p.hidden_size;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    uint n_q = p.num_queries;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;
    bool q_major = (p.q_major != 0u);
    bool fuse_rms = ((p.fuse_flags & 1u) != 0u) && (n_q == 1u);
    bool fp32_blocks = ((p.fuse_flags & 2u) != 0u);
    bool vec4_ok = ((d & 3u) == 0u);
    device const float* blocks_f32 = reinterpret_cast<device const float*>(blocks);
    float inv_sqrt_d = rsqrt(float(d));

    if (n_states >= num_sg) {
        for (uint s = sg; s < n_states; s += num_sg) {
            float sq = 0.0f;
            float dot_acc[INK2_MAX_ATTN_RES_QUERIES];
            for (uint qi = 0u; qi < n_q; ++qi) {
                dot_acc[qi] = 0.0f;
            }
            if (vec4_ok) {
                uint d4 = d >> 2u;
                if (s < n_blocks) {
                    ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
                    device const float4* bf4 = reinterpret_cast<device const float4*>(blocks_f32 + base_el);
                    device const ushort4* b4 = reinterpret_cast<device const ushort4*>(blocks + base_el);
                    for (uint i4 = lane; i4 < d4; i4 += 32u) {
                        float4 v = fp32_blocks ? bf4[i4] : ink2_bf16x4_to_f32x4(b4[i4]);
                        sq += dot(v, v);
                        for (uint qi = 0u; qi < n_q; ++qi) {
                            device const float4* q4 = reinterpret_cast<device const float4*>(
                                queries + ulong(qi) * ulong(d)
                            );
                            dot_acc[qi] += dot(v, q4[i4]);
                        }
                    }
                } else {
                    device const float4* c4 = reinterpret_cast<device const float4*>(
                        cur + ulong(row) * ulong(d)
                    );
                    for (uint i4 = lane; i4 < d4; i4 += 32u) {
                        float4 v = c4[i4];
                        sq += dot(v, v);
                        for (uint qi = 0u; qi < n_q; ++qi) {
                            device const float4* q4 = reinterpret_cast<device const float4*>(
                                queries + ulong(qi) * ulong(d)
                            );
                            dot_acc[qi] += dot(v, q4[i4]);
                        }
                    }
                }
            } else {
                for (uint i = lane; i < d; i += 32u) {
                    ulong idx_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d) + ulong(i);
                    float v = (s < n_blocks)
                        ? (fp32_blocks ? blocks_f32[idx_el] : ink2_bf16_to_f32(blocks[idx_el]))
                        : cur[ulong(row) * ulong(d) + ulong(i)];
                    sq = fma(v, v, sq);
                    for (uint qi = 0u; qi < n_q; ++qi) {
                        dot_acc[qi] = fma(v, queries[ulong(qi) * ulong(d) + ulong(i)], dot_acc[qi]);
                    }
                }
            }
            float sum_sq = simd_sum(sq);
            float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
            float score_scale = inv_rms * inv_sqrt_d;
            if (lane == 0u) {
                shared_inv_rms[s] = inv_rms;
            }
            for (uint qi = 0u; qi < n_q; ++qi) {
                float dot_total = simd_sum(dot_acc[qi]);
                if (lane == 0u) {
                    shared_scores[qi * INK2_MAX_ATTN_RES_STATES + s] = dot_total * score_scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup float* sg_dot = shared_weights;
        for (uint s = 0u; s < n_states; ++s) {
            float sq = 0.0f;
            float dot_acc[INK2_MAX_ATTN_RES_QUERIES];
            for (uint qi = 0u; qi < n_q; ++qi) {
                dot_acc[qi] = 0.0f;
            }
            if (vec4_ok) {
                uint d4 = d >> 2u;
                if (s < n_blocks) {
                    ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
                    device const float4* bf4 = reinterpret_cast<device const float4*>(blocks_f32 + base_el);
                    device const ushort4* b4 = reinterpret_cast<device const ushort4*>(blocks + base_el);
                    for (uint i4 = tid; i4 < d4; i4 += threads) {
                        float4 v = fp32_blocks ? bf4[i4] : ink2_bf16x4_to_f32x4(b4[i4]);
                        sq += dot(v, v);
                        for (uint qi = 0u; qi < n_q; ++qi) {
                            device const float4* q4 = reinterpret_cast<device const float4*>(
                                queries + ulong(qi) * ulong(d)
                            );
                            dot_acc[qi] += dot(v, q4[i4]);
                        }
                    }
                } else {
                    device const float4* c4 = reinterpret_cast<device const float4*>(
                        cur + ulong(row) * ulong(d)
                    );
                    for (uint i4 = tid; i4 < d4; i4 += threads) {
                        float4 v = c4[i4];
                        sq += dot(v, v);
                        for (uint qi = 0u; qi < n_q; ++qi) {
                            device const float4* q4 = reinterpret_cast<device const float4*>(
                                queries + ulong(qi) * ulong(d)
                            );
                            dot_acc[qi] += dot(v, q4[i4]);
                        }
                    }
                }
            } else {
                for (uint i = tid; i < d; i += threads) {
                    ulong idx_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d) + ulong(i);
                    float v = (s < n_blocks)
                        ? (fp32_blocks ? blocks_f32[idx_el] : ink2_bf16_to_f32(blocks[idx_el]))
                        : cur[ulong(row) * ulong(d) + ulong(i)];
                    sq = fma(v, v, sq);
                    for (uint qi = 0u; qi < n_q; ++qi) {
                        dot_acc[qi] = fma(v, queries[ulong(qi) * ulong(d) + ulong(i)], dot_acc[qi]);
                    }
                }
            }
            float sq_p = simd_sum(sq);
            if (lane == 0u) {
                sg_sq[sg] = sq_p;
            }
            for (uint qi = 0u; qi < n_q; ++qi) {
                float dp = simd_sum(dot_acc[qi]);
                if (lane == 0u) {
                    sg_dot[qi * 8u + sg] = dp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float sum_sq = simd_sum(lane < num_sg ? sg_sq[lane] : 0.0f);
                float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
                float score_scale = inv_rms * inv_sqrt_d;
                if (lane == 0u) {
                    shared_inv_rms[s] = inv_rms;
                }
                for (uint qi = 0u; qi < n_q; ++qi) {
                    float dt = simd_sum(lane < num_sg ? sg_dot[qi * 8u + lane] : 0.0f);
                    if (lane == 0u) {
                        shared_scores[qi * INK2_MAX_ATTN_RES_STATES + s] = dt * score_scale;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg == 0u) {
        for (uint qi = 0u; qi < n_q; ++qi) {
            uint base = qi * INK2_MAX_ATTN_RES_STATES;
            float max_sc = -INFINITY;
            for (uint s = lane; s < n_states; s += 32u) {
                max_sc = max(max_sc, shared_scores[base + s]);
            }
            max_sc = simd_max(max_sc);
            float sum_e = 0.0f;
            for (uint s = lane; s < n_states; s += 32u) {
                float e = precise::exp(shared_scores[base + s] - max_sc);
                shared_weights[base + s] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / simd_sum(sum_e);
            for (uint s = lane; s < n_states; s += 32u) {
                shared_weights[base + s] *= inv_sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vec4_ok) {
        uint d4 = d >> 2u;
        if (fuse_rms && d4 <= threads * 8u) {
            float4 cached[8];
            float sq_out = 0.0f;
            uint step = 0u;
            for (uint i4 = tid; i4 < d4; i4 += threads, ++step) {
                float4 acc0 = float4(0.0f);
                for (uint s = 0u; s < n_states; ++s) {
                    ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
                    float4 val = (s < n_blocks)
                        ? (fp32_blocks
                               ? reinterpret_cast<device const float4*>(blocks_f32 + base_el)[i4]
                               : ink2_bf16x4_to_f32x4(
                                     reinterpret_cast<device const ushort4*>(blocks + base_el)[i4]
                                 ))
                        : reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d))[i4];
                    if (p.normalize_values != 0u) {
                        val *= shared_inv_rms[s];
                    }
                    acc0 = fma(float4(shared_weights[s]), val, acc0);
                }
                cached[step] = acc0;
                sq_out += dot(acc0, acc0);
            }
            float sq_p = simd_sum(sq_out);
            if (lane == 0u) {
                sg_sq[sg] = sq_p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float total_sq = simd_sum(lane < num_sg ? sg_sq[lane] : 0.0f);
                if (lane == 0u) {
                    sg_sq[0] = rsqrt(total_sq / float(d) + p.eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float out_inv_rms = sg_sq[0];
            device const float4* gamma4 = reinterpret_cast<device const float4*>(gamma);
            device float4* out4 = reinterpret_cast<device float4*>(out + ulong(row) * ulong(d));
            step = 0u;
            for (uint i4 = tid; i4 < d4; i4 += threads, ++step) {
                out4[i4] = cached[step] * out_inv_rms * gamma4[i4];
            }
            return;
        }

        for (uint i4 = tid; i4 < d4; i4 += threads) {
            float4 acc[INK2_MAX_ATTN_RES_QUERIES];
            for (uint qi = 0u; qi < n_q; ++qi) {
                acc[qi] = float4(0.0f);
            }
            for (uint s = 0u; s < n_states; ++s) {
                ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
                float4 val = (s < n_blocks)
                    ? (fp32_blocks
                           ? reinterpret_cast<device const float4*>(blocks_f32 + base_el)[i4]
                           : ink2_bf16x4_to_f32x4(
                                 reinterpret_cast<device const ushort4*>(blocks + base_el)[i4]
                             ))
                    : reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d))[i4];
                if (p.normalize_values != 0u) {
                    val *= shared_inv_rms[s];
                }
                for (uint qi = 0u; qi < n_q; ++qi) {
                    acc[qi] = fma(
                        float4(shared_weights[qi * INK2_MAX_ATTN_RES_STATES + s]),
                        val,
                        acc[qi]
                    );
                }
            }
            if (q_major) {
                for (uint qi = 0u; qi < n_q; ++qi) {
                    device float4* out4 = reinterpret_cast<device float4*>(
                        out + (ulong(qi) * ulong(p.rows) + ulong(row)) * ulong(d)
                    );
                    out4[i4] = acc[qi];
                }
            } else {
                ulong out_row_base = ulong(row) * ulong(n_q) * ulong(d);
                for (uint qi = 0u; qi < n_q; ++qi) {
                    device float4* out4 = reinterpret_cast<device float4*>(
                        out + out_row_base + ulong(qi) * ulong(d)
                    );
                    out4[i4] = acc[qi];
                }
            }
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            float acc[INK2_MAX_ATTN_RES_QUERIES] = {
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
            };
            for (uint s = 0u; s < n_states; ++s) {
                ulong idx_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d) + ulong(i);
                float val = (s < n_blocks)
                    ? (fp32_blocks ? blocks_f32[idx_el] : ink2_bf16_to_f32(blocks[idx_el]))
                    : cur[ulong(row) * ulong(d) + ulong(i)];
                if (p.normalize_values != 0u) {
                    val *= shared_inv_rms[s];
                }
                for (uint qi = 0u; qi < n_q; ++qi) {
                    acc[qi] = fma(
                        shared_weights[qi * INK2_MAX_ATTN_RES_STATES + s],
                        val,
                        acc[qi]
                    );
                }
            }
            if (q_major) {
                for (uint qi = 0u; qi < n_q; ++qi) {
                    out[(ulong(qi) * ulong(p.rows) + ulong(row)) * ulong(d) + ulong(i)] = acc[qi];
                }
            } else {
                ulong out_row_base = ulong(row) * ulong(n_q) * ulong(d);
                for (uint qi = 0u; qi < n_q; ++qi) {
                    out[out_row_base + ulong(qi) * ulong(d) + ulong(i)] = acc[qi];
                }
            }
        }
    }
}

// Half-bandwidth BF16-blocks `AttnRes` (`blocks` stored in `BF16` `ushort`, live `cur` in exact `FP32`),
// plus optional fused post-`AttnRes` `RMSNorm` (`gamma` at `buffer(4)`, active when `(p.fuse_flags & 1) != 0 && num_queries == 1`).
kernel void attn_res_mix_bf16_f32(device const ushort* blocks [[buffer(0)]],
                                  device const float* cur [[buffer(1)]],
                                  device const float* queries [[buffer(2)]],
                                  device float* out [[buffer(3)]],
                                  device const float* gamma [[buffer(4)]],
                                  constant AttnResParams& p [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint threads [[threads_per_threadgroup]]) {
    if (row >= p.rows) {
        return;
    }

    uint d = p.hidden_size;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    uint n_q = p.num_queries;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;
    bool q_major = (p.q_major != 0u);
    bool fuse_rms = ((p.fuse_flags & 1u) != 0u) && (n_q == 1u);
    bool fp32_blocks = ((p.fuse_flags & 2u) != 0u);
    bool vec4_ok = ((d & 3u) == 0u);

    threadgroup float shared_inv_rms[INK2_MAX_ATTN_RES_STATES];
    threadgroup float shared_scores[INK2_MAX_ATTN_RES_QUERIES * INK2_MAX_ATTN_RES_STATES];
    threadgroup float shared_weights[INK2_MAX_ATTN_RES_QUERIES * INK2_MAX_ATTN_RES_STATES];
    threadgroup float sg_sq[8];

    float inv_sqrt_d = rsqrt(float(d));

    // Zero-spill single-query fast path (`!fp32_blocks && vec4_ok && n_states <= 64 && n_q == 1 && d4 <= threads * 3`):
    // reuses `shared_scores` / `shared_weights` (`512` floats each = `64 states * 8 warps`) for
    // per-simdgroup partial reductions before softmax (`0 B` extra SRAM, `0 B` thread-local stack spill),
    // reduces 4 states/iter via quarter-warp shuffles, and runs SIMD-parallel `precise::exp` softmax.
    if (!fp32_blocks && vec4_ok && n_states <= INK2_MAX_ATTN_RES_STATES && n_q == 1u
        && num_sg <= 8u && (d >> 2u) <= threads * 3u) {
        const uint d4 = d >> 2u;
        const uint i0 = tid;
        const uint i1 = tid + threads;
        const uint i2 = tid + threads * 2u;
        const bool v0_ok = i0 < d4;
        const bool v1_ok = i1 < d4;
        const bool v2_ok = i2 < d4;
        device const float4* q0_4 = reinterpret_cast<device const float4*>(queries);
        device const float4* cur4 = reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d));
        const float4 q_0 = v0_ok ? q0_4[i0] : float4(0.0f);
        const float4 q_1 = v1_ok ? q0_4[i1] : float4(0.0f);
        const float4 q_2 = v2_ok ? q0_4[i2] : float4(0.0f);

        for (uint s = 0u; s < n_blocks; ++s) {
            const ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
            device const ushort4* b4 = reinterpret_cast<device const ushort4*>(blocks + base_el);
            float sq_s = 0.0f;
            float dot_s = 0.0f;
            if (v0_ok) {
                float4 v = ink2_bf16x4_to_f32x4(b4[i0]);
                sq_s += dot(v, v);
                dot_s += dot(v, q_0);
            }
            if (v1_ok) {
                float4 v = ink2_bf16x4_to_f32x4(b4[i1]);
                sq_s += dot(v, v);
                dot_s += dot(v, q_1);
            }
            if (v2_ok) {
                float4 v = ink2_bf16x4_to_f32x4(b4[i2]);
                sq_s += dot(v, v);
                dot_s += dot(v, q_2);
            }
            float2 p2 = simd_sum(float2(sq_s, dot_s));
            if (lane == 0u) {
                shared_scores[s * 8u + sg] = p2.x;
                shared_weights[s * 8u + sg] = p2.y;
            }
        }
        const float4 c0 = v0_ok ? cur4[i0] : float4(0.0f);
        const float4 c1 = v1_ok ? cur4[i1] : float4(0.0f);
        const float4 c2 = v2_ok ? cur4[i2] : float4(0.0f);
        {
            float sq_c = dot(c0, c0) + dot(c1, c1) + dot(c2, c2);
            float dot_c = dot(c0, q_0) + dot(c1, q_1) + dot(c2, q_2);
            float2 p2 = simd_sum(float2(sq_c, dot_c));
            if (lane == 0u) {
                shared_scores[n_blocks * 8u + sg] = p2.x;
                shared_weights[n_blocks * 8u + sg] = p2.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint q_grp = lane >> 3u;
            const uint q_lane = lane & 7u;
            float sc_lo = -INFINITY;
            float sc_hi = -INFINITY;
            for (uint base_s = 0u; base_s < n_states; base_s += 4u) {
                const uint s = base_s + q_grp;
                float2 part = (s < n_states && q_lane < num_sg)
                    ? float2(shared_scores[s * 8u + q_lane], shared_weights[s * 8u + q_lane])
                    : float2(0.0f);
                part += simd_shuffle_xor(part, 1);
                part += simd_shuffle_xor(part, 2);
                part += simd_shuffle_xor(part, 4);
                float sc_q = -INFINITY;
                if (q_lane == 0u && s < n_states) {
                    float inv_rms = rsqrt(part.x / float(d) + p.eps);
                    shared_inv_rms[s] = inv_rms;
                    sc_q = part.y * (inv_rms * inv_sqrt_d);
                }
                float sc_bcast = simd_shuffle(sc_q, ushort((lane & 3u) * 8u));
                if ((lane & ~3u) == base_s) {
                    sc_lo = sc_bcast;
                } else if (((lane + 32u) & ~3u) == base_s) {
                    sc_hi = sc_bcast;
                }
            }
            float max_sc = simd_max(max(sc_lo, sc_hi));
            float e_lo = (lane < n_states) ? precise::exp(sc_lo - max_sc) : 0.0f;
            float e_hi = (lane + 32u < n_states) ? precise::exp(sc_hi - max_sc) : 0.0f;
            float inv_sum = 1.0f / simd_sum(e_lo + e_hi);
            if (lane < n_states) {
                float w = e_lo * inv_sum;
                shared_weights[lane] =
                    w * ((p.normalize_values != 0u) ? shared_inv_rms[lane] : 1.0f);
            }
            if (lane + 32u < n_states) {
                float w = e_hi * inv_sum;
                shared_weights[lane + 32u] =
                    w * ((p.normalize_values != 0u) ? shared_inv_rms[lane + 32u] : 1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float w_cur = shared_weights[n_blocks];
        float4 m0 = c0 * w_cur;
        float4 m1 = c1 * w_cur;
        float4 m2 = c2 * w_cur;
        for (uint s = 0u; s < n_blocks; ++s) {
            const float ws = shared_weights[s];
            const ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
            device const ushort4* b4 = reinterpret_cast<device const ushort4*>(blocks + base_el);
            if (v0_ok) {
                m0 = fma(float4(ws), ink2_bf16x4_to_f32x4(b4[i0]), m0);
            }
            if (v1_ok) {
                m1 = fma(float4(ws), ink2_bf16x4_to_f32x4(b4[i1]), m1);
            }
            if (v2_ok) {
                m2 = fma(float4(ws), ink2_bf16x4_to_f32x4(b4[i2]), m2);
            }
        }

        device float4* out4 = reinterpret_cast<device float4*>(out + ulong(row) * ulong(d));
        if (fuse_rms) {
            float sq_out = (v0_ok ? dot(m0, m0) : 0.0f)
                + (v1_ok ? dot(m1, m1) : 0.0f)
                + (v2_ok ? dot(m2, m2) : 0.0f);
            float sq_p = simd_sum(sq_out);
            if (lane == 0u) {
                sg_sq[sg] = sq_p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float total_sq = simd_sum(lane < num_sg ? sg_sq[lane] : 0.0f);
                if (lane == 0u) {
                    sg_sq[0] = rsqrt(total_sq / float(d) + p.eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float out_inv_rms = sg_sq[0];
            device const float4* gamma4 = reinterpret_cast<device const float4*>(gamma);
            if (v0_ok) {
                out4[i0] = m0 * out_inv_rms * gamma4[i0];
            }
            if (v1_ok) {
                out4[i1] = m1 * out_inv_rms * gamma4[i1];
            }
            if (v2_ok) {
                out4[i2] = m2 * out_inv_rms * gamma4[i2];
            }
        } else {
            if (v0_ok) {
                out4[i0] = m0;
            }
            if (v1_ok) {
                out4[i1] = m1;
            }
            if (v2_ok) {
                out4[i2] = m2;
            }
        }
        return;
    }

    // Multi-query (`2 <= n_q <= 4`, `n_states <= 32`) zero-spill fast path:
    // reuses `shared_scores` + `shared_weights` (`1024` floats = `4 * 32 * 8`) for `sg_state_dot`
    // and keeps `cur` + all 4 output accumulators in scalar registers (`0 B` stack spill).
    if (!fp32_blocks && vec4_ok && n_states <= 32u && n_q >= 2u && n_q <= 4u
        && num_sg <= 8u && (d >> 2u) <= threads * 3u) {
        const uint d4 = d >> 2u;
        const uint i0 = tid;
        const uint i1 = tid + threads;
        const uint i2 = tid + threads * 2u;
        const bool v0_ok = i0 < d4;
        const bool v1_ok = i1 < d4;
        const bool v2_ok = i2 < d4;
        threadgroup float sg_state_sq[32u * 8u];
        threadgroup float* sg_dot_lo = shared_scores;  // [2 * 32 * 8 = 512]
        threadgroup float* sg_dot_hi = shared_weights; // [2 * 32 * 8 = 512]
        device const float4* q0_4 = reinterpret_cast<device const float4*>(queries);
        device const float4* q1_4 = reinterpret_cast<device const float4*>(queries + ulong(d));
        device const float4* q2_4 = reinterpret_cast<device const float4*>(queries + ulong(min(2u, n_q - 1u)) * ulong(d));
        device const float4* q3_4 = reinterpret_cast<device const float4*>(queries + ulong(min(3u, n_q - 1u)) * ulong(d));
        device const float4* cur4 = reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d));

        for (uint s = 0u; s < n_blocks; ++s) {
            const ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
            device const ushort4* b4 = reinterpret_cast<device const ushort4*>(blocks + base_el);
            float sq_s = 0.0f;
            float4 dot_s = float4(0.0f);
            for (uint i4 = tid; i4 < d4; i4 += threads) {
                float4 v = ink2_bf16x4_to_f32x4(b4[i4]);
                sq_s += dot(v, v);
                dot_s.x += dot(v, q0_4[i4]);
                dot_s.y += dot(v, q1_4[i4]);
                if (n_q >= 3u) {
                    dot_s.z += dot(v, q2_4[i4]);
                }
                if (n_q >= 4u) {
                    dot_s.w += dot(v, q3_4[i4]);
                }
            }
            float sq_p = simd_sum(sq_s);
            float4 dp_p = simd_sum(dot_s);
            if (lane == 0u) {
                sg_state_sq[s * 8u + sg] = sq_p;
                sg_dot_lo[(0u * 32u + s) * 8u + sg] = dp_p.x;
                sg_dot_lo[(1u * 32u + s) * 8u + sg] = dp_p.y;
                if (n_q >= 3u) {
                    sg_dot_hi[(0u * 32u + s) * 8u + sg] = dp_p.z;
                }
                if (n_q >= 4u) {
                    sg_dot_hi[(1u * 32u + s) * 8u + sg] = dp_p.w;
                }
            }
        }
        const float4 c0 = v0_ok ? cur4[i0] : float4(0.0f);
        const float4 c1 = v1_ok ? cur4[i1] : float4(0.0f);
        const float4 c2 = v2_ok ? cur4[i2] : float4(0.0f);
        {
            float sq_c = dot(c0, c0) + dot(c1, c1) + dot(c2, c2);
            float4 dot_c = float4(0.0f);
            if (v0_ok) {
                dot_c.x += dot(c0, q0_4[i0]);
                dot_c.y += dot(c0, q1_4[i0]);
                if (n_q >= 3u) dot_c.z += dot(c0, q2_4[i0]);
                if (n_q >= 4u) dot_c.w += dot(c0, q3_4[i0]);
            }
            if (v1_ok) {
                dot_c.x += dot(c1, q0_4[i1]);
                dot_c.y += dot(c1, q1_4[i1]);
                if (n_q >= 3u) dot_c.z += dot(c1, q2_4[i1]);
                if (n_q >= 4u) dot_c.w += dot(c1, q3_4[i1]);
            }
            if (v2_ok) {
                dot_c.x += dot(c2, q0_4[i2]);
                dot_c.y += dot(c2, q1_4[i2]);
                if (n_q >= 3u) dot_c.z += dot(c2, q2_4[i2]);
                if (n_q >= 4u) dot_c.w += dot(c2, q3_4[i2]);
            }
            float sq_p = simd_sum(sq_c);
            float4 dp_p = simd_sum(dot_c);
            if (lane == 0u) {
                sg_state_sq[n_blocks * 8u + sg] = sq_p;
                sg_dot_lo[(0u * 32u + n_blocks) * 8u + sg] = dp_p.x;
                sg_dot_lo[(1u * 32u + n_blocks) * 8u + sg] = dp_p.y;
                if (n_q >= 3u) {
                    sg_dot_hi[(0u * 32u + n_blocks) * 8u + sg] = dp_p.z;
                }
                if (n_q >= 4u) {
                    sg_dot_hi[(1u * 32u + n_blocks) * 8u + sg] = dp_p.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint q_grp = lane >> 3u;
            const uint q_lane = lane & 7u;
            float sc0_lane = -INFINITY;
            float sc1_lane = -INFINITY;
            float sc2_lane = -INFINITY;
            float sc3_lane = -INFINITY;
            for (uint base_s = 0u; base_s < n_states; base_s += 4u) {
                const uint s = base_s + q_grp;
                const bool ok = (s < n_states && q_lane < num_sg);
                float sq_v = ok ? sg_state_sq[s * 8u + q_lane] : 0.0f;
                float4 dt_v = ok
                    ? float4(
                          sg_dot_lo[(0u * 32u + s) * 8u + q_lane],
                          sg_dot_lo[(1u * 32u + s) * 8u + q_lane],
                          (n_q >= 3u) ? sg_dot_hi[(0u * 32u + s) * 8u + q_lane] : 0.0f,
                          (n_q >= 4u) ? sg_dot_hi[(1u * 32u + s) * 8u + q_lane] : 0.0f
                      )
                    : float4(0.0f);
                sq_v += simd_shuffle_xor(sq_v, 1);
                sq_v += simd_shuffle_xor(sq_v, 2);
                sq_v += simd_shuffle_xor(sq_v, 4);
                dt_v += simd_shuffle_xor(dt_v, 1);
                dt_v += simd_shuffle_xor(dt_v, 2);
                dt_v += simd_shuffle_xor(dt_v, 4);
                float4 sc_q = float4(-INFINITY);
                if (q_lane == 0u && s < n_states) {
                    float inv_rms = rsqrt(sq_v / float(d) + p.eps);
                    shared_inv_rms[s] = inv_rms;
                    sc_q = dt_v * (inv_rms * inv_sqrt_d);
                }
                float4 sc_bcast = simd_shuffle(sc_q, ushort((lane & 3u) * 8u));
                if ((lane & ~3u) == base_s) {
                    sc0_lane = sc_bcast.x;
                    sc1_lane = sc_bcast.y;
                    sc2_lane = sc_bcast.z;
                    sc3_lane = sc_bcast.w;
                }
            }
            const float norm_s = (lane < n_states && p.normalize_values != 0u)
                ? shared_inv_rms[lane]
                : 1.0f;
            for (uint qi = 0u; qi < n_q; ++qi) {
                float sc = (lane < n_states)
                    ? ((qi == 0u) ? sc0_lane : ((qi == 1u) ? sc1_lane : ((qi == 2u) ? sc2_lane : sc3_lane)))
                    : -INFINITY;
                float max_sc = simd_max(sc);
                float e = (lane < n_states) ? precise::exp(sc - max_sc) : 0.0f;
                float inv_sum = 1.0f / simd_sum(e);
                if (lane < n_states) {
                    shared_weights[qi * INK2_MAX_ATTN_RES_STATES + lane] = (e * inv_sum) * norm_s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Single pass over L1-hot `blocks` accumulating all `n_q` outputs simultaneously!
        float4 m0_q0 = c0 * shared_weights[0u * INK2_MAX_ATTN_RES_STATES + n_blocks];
        float4 m1_q0 = c1 * shared_weights[0u * INK2_MAX_ATTN_RES_STATES + n_blocks];
        float4 m2_q0 = c2 * shared_weights[0u * INK2_MAX_ATTN_RES_STATES + n_blocks];
        float4 m0_q1 = c0 * shared_weights[1u * INK2_MAX_ATTN_RES_STATES + n_blocks];
        float4 m1_q1 = c1 * shared_weights[1u * INK2_MAX_ATTN_RES_STATES + n_blocks];
        float4 m2_q1 = c2 * shared_weights[1u * INK2_MAX_ATTN_RES_STATES + n_blocks];
        float4 m0_q2 = (n_q >= 3u) ? (c0 * shared_weights[2u * INK2_MAX_ATTN_RES_STATES + n_blocks]) : float4(0.0f);
        float4 m1_q2 = (n_q >= 3u) ? (c1 * shared_weights[2u * INK2_MAX_ATTN_RES_STATES + n_blocks]) : float4(0.0f);
        float4 m2_q2 = (n_q >= 3u) ? (c2 * shared_weights[2u * INK2_MAX_ATTN_RES_STATES + n_blocks]) : float4(0.0f);
        float4 m0_q3 = (n_q >= 4u) ? (c0 * shared_weights[3u * INK2_MAX_ATTN_RES_STATES + n_blocks]) : float4(0.0f);
        float4 m1_q3 = (n_q >= 4u) ? (c1 * shared_weights[3u * INK2_MAX_ATTN_RES_STATES + n_blocks]) : float4(0.0f);
        float4 m2_q3 = (n_q >= 4u) ? (c2 * shared_weights[3u * INK2_MAX_ATTN_RES_STATES + n_blocks]) : float4(0.0f);

        for (uint s = 0u; s < n_blocks; ++s) {
            const float w0 = shared_weights[0u * INK2_MAX_ATTN_RES_STATES + s];
            const float w1 = shared_weights[1u * INK2_MAX_ATTN_RES_STATES + s];
            const float w2 = (n_q >= 3u) ? shared_weights[2u * INK2_MAX_ATTN_RES_STATES + s] : 0.0f;
            const float w3 = (n_q >= 4u) ? shared_weights[3u * INK2_MAX_ATTN_RES_STATES + s] : 0.0f;
            const ulong base_el = (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d);
            device const ushort4* b4 = reinterpret_cast<device const ushort4*>(blocks + base_el);
            if (v0_ok) {
                float4 bv = ink2_bf16x4_to_f32x4(b4[i0]);
                m0_q0 = fma(float4(w0), bv, m0_q0);
                m0_q1 = fma(float4(w1), bv, m0_q1);
                if (n_q >= 3u) m0_q2 = fma(float4(w2), bv, m0_q2);
                if (n_q >= 4u) m0_q3 = fma(float4(w3), bv, m0_q3);
            }
            if (v1_ok) {
                float4 bv = ink2_bf16x4_to_f32x4(b4[i1]);
                m1_q0 = fma(float4(w0), bv, m1_q0);
                m1_q1 = fma(float4(w1), bv, m1_q1);
                if (n_q >= 3u) m1_q2 = fma(float4(w2), bv, m1_q2);
                if (n_q >= 4u) m1_q3 = fma(float4(w3), bv, m1_q3);
            }
            if (v2_ok) {
                float4 bv = ink2_bf16x4_to_f32x4(b4[i2]);
                m2_q0 = fma(float4(w0), bv, m2_q0);
                m2_q1 = fma(float4(w1), bv, m2_q1);
                if (n_q >= 3u) m2_q2 = fma(float4(w2), bv, m2_q2);
                if (n_q >= 4u) m2_q3 = fma(float4(w3), bv, m2_q3);
            }
        }

        for (uint qi = 0u; qi < n_q; ++qi) {
            float4 a0 = (qi == 0u) ? m0_q0 : ((qi == 1u) ? m0_q1 : ((qi == 2u) ? m0_q2 : m0_q3));
            float4 a1 = (qi == 0u) ? m1_q0 : ((qi == 1u) ? m1_q1 : ((qi == 2u) ? m1_q2 : m1_q3));
            float4 a2 = (qi == 0u) ? m2_q0 : ((qi == 1u) ? m2_q1 : ((qi == 2u) ? m2_q2 : m2_q3));
            ulong out_row = q_major
                ? (ulong(qi) * ulong(p.rows) + ulong(row))
                : (ulong(row) * ulong(n_q) + ulong(qi));
            device float4* out4_q = reinterpret_cast<device float4*>(out + out_row * ulong(d));
            if (v0_ok) out4_q[i0] = a0;
            if (v1_ok) out4_q[i1] = a1;
            if (v2_ok) out4_q[i2] = a2;
        }
        return;
    }

    attn_res_mix_bf16_f32_fallback(
        blocks,
        cur,
        queries,
        out,
        gamma,
        p,
        row,
        tid,
        threads,
        shared_inv_rms,
        shared_scores,
        shared_weights,
        sg_sq
    );
}

static __attribute__((noinline)) void attn_res_scores_bf16_f32_many_q(
    device const ushort* blocks,
    device const float* cur,
    device const float* queries,
    device float* scratch,
    constant AttnResParams& p,
    uint s,
    uint row,
    uint tid,
    threadgroup float* sg_sq,
    threadgroup float* sg_dot
) {
    uint d = p.hidden_size;
    uint d4 = d >> 2u;
    uint n_q = p.num_queries;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float sq = 0.0f;
    float dot_acc[INK2_MAX_ATTN_RES_QUERIES];
    for (uint qi = 0u; qi < n_q; ++qi) {
        dot_acc[qi] = 0.0f;
    }
    if (s < p.num_blocks) {
        device const ushort4* b4 = reinterpret_cast<device const ushort4*>(
            blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d)
        );
        for (uint i4 = tid; i4 < d4; i4 += 128u) {
            float4 v = ink2_bf16x4_to_f32x4(b4[i4]);
            sq += dot(v, v);
            for (uint qi = 0u; qi < n_q; ++qi) {
                device const float4* q4 =
                    reinterpret_cast<device const float4*>(queries + ulong(qi) * ulong(d));
                dot_acc[qi] += dot(v, q4[i4]);
            }
        }
    } else {
        device const float4* c4 =
            reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d));
        for (uint i4 = tid; i4 < d4; i4 += 128u) {
            float4 v = c4[i4];
            sq += dot(v, v);
            for (uint qi = 0u; qi < n_q; ++qi) {
                device const float4* q4 =
                    reinterpret_cast<device const float4*>(queries + ulong(qi) * ulong(d));
                dot_acc[qi] += dot(v, q4[i4]);
            }
        }
    }
    float sq_part = simd_sum(sq);
    if (lane == 0u) {
        sg_sq[sg] = sq_part;
    }
    for (uint qi = 0u; qi < n_q; ++qi) {
        float dp = simd_sum(dot_acc[qi]);
        if (lane == 0u) {
            sg_dot[qi * 4u + sg] = dp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]);
        float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
        float score_scale = inv_rms * rsqrt(float(d));
        ulong row_stride = ulong(INK2_MAX_ATTN_RES_QUERIES + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
        device float* dst = scratch + ulong(row) * row_stride;
        dst[s] = inv_rms;
        for (uint qi = 0u; qi < n_q; ++qi) {
            uint b0 = qi * 4u;
            float dot_tot = (sg_dot[b0 + 0u] + sg_dot[b0 + 1u]) + (sg_dot[b0 + 2u] + sg_dot[b0 + 3u]);
            dst[ulong(qi + 1u) * ulong(INK2_MAX_ATTN_RES_STATES) + ulong(s)] = dot_tot * score_scale;
        }
    }
}

kernel void attn_res_scores_bf16_f32(device const ushort* blocks [[buffer(0)]],
                                     device const float* cur [[buffer(1)]],
                                     device const float* queries [[buffer(2)]],
                                     device float* scratch [[buffer(3)]],
                                     constant AttnResParams& p [[buffer(4)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint s = group.x;
    uint row = group.y;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    if (s >= n_states || row >= p.rows) {
        return;
    }

    threadgroup float sg_sq[4];
    threadgroup float sg_dot[INK2_MAX_ATTN_RES_QUERIES * 4u];

    uint n_q = p.num_queries;
    if (n_q > 4u) {
        attn_res_scores_bf16_f32_many_q(blocks, cur, queries, scratch, p, s, row, tid, sg_sq, sg_dot);
        return;
    }

    uint d = p.hidden_size;
    uint d4 = d >> 2u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    device const float4* q0_4 = reinterpret_cast<device const float4*>(queries);
    device const float4* q1_4 =
        reinterpret_cast<device const float4*>(queries + ulong(min(1u, n_q - 1u)) * ulong(d));
    device const float4* q2_4 =
        reinterpret_cast<device const float4*>(queries + ulong(min(2u, n_q - 1u)) * ulong(d));
    device const float4* q3_4 =
        reinterpret_cast<device const float4*>(queries + ulong(min(3u, n_q - 1u)) * ulong(d));

    float sq = 0.0f;
    float4 dot_s = float4(0.0f);
    if (s < n_blocks) {
        device const ushort4* b4 = reinterpret_cast<device const ushort4*>(
            blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d)
        );
        for (uint i4 = tid; i4 < d4; i4 += 128u) {
            float4 v = ink2_bf16x4_to_f32x4(b4[i4]);
            sq += dot(v, v);
            dot_s.x += dot(v, q0_4[i4]);
            if (n_q >= 2u) dot_s.y += dot(v, q1_4[i4]);
            if (n_q >= 3u) dot_s.z += dot(v, q2_4[i4]);
            if (n_q >= 4u) dot_s.w += dot(v, q3_4[i4]);
        }
    } else {
        device const float4* c4 =
            reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d));
        for (uint i4 = tid; i4 < d4; i4 += 128u) {
            float4 v = c4[i4];
            sq += dot(v, v);
            dot_s.x += dot(v, q0_4[i4]);
            if (n_q >= 2u) dot_s.y += dot(v, q1_4[i4]);
            if (n_q >= 3u) dot_s.z += dot(v, q2_4[i4]);
            if (n_q >= 4u) dot_s.w += dot(v, q3_4[i4]);
        }
    }

    float sq_part = simd_sum(sq);
    float4 dp = simd_sum(dot_s);
    if (lane == 0u) {
        sg_sq[sg] = sq_part;
        sg_dot[0u * 4u + sg] = dp.x;
        if (n_q >= 2u) sg_dot[1u * 4u + sg] = dp.y;
        if (n_q >= 3u) sg_dot[2u * 4u + sg] = dp.z;
        if (n_q >= 4u) sg_dot[3u * 4u + sg] = dp.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]);
        float inv_rms = rsqrt(sum_sq / float(d) + p.eps);
        float score_scale = inv_rms * rsqrt(float(d));
        ulong row_stride = ulong(INK2_MAX_ATTN_RES_QUERIES + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
        device float* dst = scratch + ulong(row) * row_stride;
        dst[s] = inv_rms;
        for (uint qi = 0u; qi < n_q; ++qi) {
            uint b0 = qi * 4u;
            float dot_tot = (sg_dot[b0 + 0u] + sg_dot[b0 + 1u]) + (sg_dot[b0 + 2u] + sg_dot[b0 + 3u]);
            dst[ulong(qi + 1u) * ulong(INK2_MAX_ATTN_RES_STATES) + ulong(s)] = dot_tot * score_scale;
        }
    }
}

static __attribute__((noinline)) void attn_res_combine_bf16_f32_many_q(
    device const ushort* blocks,
    device const float* cur,
    device float* out,
    constant AttnResParams& p,
    uint row,
    uint i4,
    threadgroup const float* shared_weights
) {
    uint d = p.hidden_size;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    uint n_q = p.num_queries;
    bool q_major = (p.q_major != 0u);
    float4 acc[INK2_MAX_ATTN_RES_QUERIES];
    for (uint qi = 0u; qi < n_q; ++qi) {
        acc[qi] = float4(0.0f);
    }
    for (uint s = 0u; s < n_states; ++s) {
        float4 val = (s < n_blocks)
            ? ink2_bf16x4_to_f32x4(reinterpret_cast<device const ushort4*>(
                  blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d)
              )[i4])
            : reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d))[i4];
        for (uint qi = 0u; qi < n_q; ++qi) {
            acc[qi] = fma(
                float4(shared_weights[qi * INK2_MAX_ATTN_RES_STATES + s]),
                val,
                acc[qi]
            );
        }
    }
    if (q_major) {
        for (uint qi = 0u; qi < n_q; ++qi) {
            device float4* out4 = reinterpret_cast<device float4*>(
                out + (ulong(qi) * ulong(p.rows) + ulong(row)) * ulong(d)
            );
            out4[i4] = acc[qi];
        }
    } else {
        ulong out_row_base = ulong(row) * ulong(n_q) * ulong(d);
        for (uint qi = 0u; qi < n_q; ++qi) {
            device float4* out4 = reinterpret_cast<device float4*>(
                out + out_row_base + ulong(qi) * ulong(d)
            );
            out4[i4] = acc[qi];
        }
    }
}

kernel void attn_res_combine_bf16_f32(device const ushort* blocks [[buffer(0)]],
                                      device const float* cur [[buffer(1)]],
                                      device const float* scratch [[buffer(2)]],
                                      device float* out [[buffer(3)]],
                                      constant AttnResParams& p [[buffer(4)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.y;
    if (row >= p.rows) {
        return;
    }
    uint d = p.hidden_size;
    uint d4 = d >> 2u;
    uint n_blocks = p.num_blocks;
    uint n_states = n_blocks + 1u;
    uint n_q = p.num_queries;
    bool q_major = (p.q_major != 0u);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup float shared_inv_rms[INK2_MAX_ATTN_RES_STATES];
    threadgroup float shared_weights[INK2_MAX_ATTN_RES_QUERIES * INK2_MAX_ATTN_RES_STATES];

    ulong row_stride = ulong(INK2_MAX_ATTN_RES_QUERIES + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
    device const float* src = scratch + ulong(row) * row_stride;

    if (tid < n_states) {
        shared_inv_rms[tid] = src[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = sg; qi < n_q; qi += 2u) {
        device const float* sc = src + ulong(qi + 1u) * ulong(INK2_MAX_ATTN_RES_STATES);
        uint w_base = qi * INK2_MAX_ATTN_RES_STATES;
        float max_sc = -INFINITY;
        for (uint s = lane; s < n_states; s += 32u) {
            max_sc = max(max_sc, sc[s]);
        }
        max_sc = simd_max(max_sc);
        float sum_e = 0.0f;
        for (uint s = lane; s < n_states; s += 32u) {
            float e = precise::exp(sc[s] - max_sc);
            shared_weights[w_base + s] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / simd_sum(sum_e);
        for (uint s = lane; s < n_states; s += 32u) {
            float w = shared_weights[w_base + s] * inv_sum;
            shared_weights[w_base + s] =
                w * ((p.normalize_values != 0u) ? shared_inv_rms[s] : 1.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i4 = group.x * 64u + tid;
    if (i4 >= d4) {
        return;
    }

    if (n_q > 4u) {
        attn_res_combine_bf16_f32_many_q(blocks, cur, out, p, row, i4, shared_weights);
        return;
    }

    const float4 c_v = reinterpret_cast<device const float4*>(cur + ulong(row) * ulong(d))[i4];
    float4 acc0 = c_v * shared_weights[0u * INK2_MAX_ATTN_RES_STATES + n_blocks];
    float4 acc1 = (n_q >= 2u)
        ? (c_v * shared_weights[1u * INK2_MAX_ATTN_RES_STATES + n_blocks])
        : float4(0.0f);
    float4 acc2 = (n_q >= 3u)
        ? (c_v * shared_weights[2u * INK2_MAX_ATTN_RES_STATES + n_blocks])
        : float4(0.0f);
    float4 acc3 = (n_q >= 4u)
        ? (c_v * shared_weights[3u * INK2_MAX_ATTN_RES_STATES + n_blocks])
        : float4(0.0f);

    for (uint s = 0u; s < n_blocks; ++s) {
        float4 val = ink2_bf16x4_to_f32x4(reinterpret_cast<device const ushort4*>(
            blocks + (ulong(s) * ulong(p.rows) + ulong(row)) * ulong(d)
        )[i4]);
        acc0 = fma(float4(shared_weights[0u * INK2_MAX_ATTN_RES_STATES + s]), val, acc0);
        if (n_q >= 2u) {
            acc1 = fma(float4(shared_weights[1u * INK2_MAX_ATTN_RES_STATES + s]), val, acc1);
        }
        if (n_q >= 3u) {
            acc2 = fma(float4(shared_weights[2u * INK2_MAX_ATTN_RES_STATES + s]), val, acc2);
        }
        if (n_q >= 4u) {
            acc3 = fma(float4(shared_weights[3u * INK2_MAX_ATTN_RES_STATES + s]), val, acc3);
        }
    }

    for (uint qi = 0u; qi < n_q; ++qi) {
        float4 v_out = (qi == 0u) ? acc0 : ((qi == 1u) ? acc1 : ((qi == 2u) ? acc2 : acc3));
        ulong out_row = q_major
            ? (ulong(qi) * ulong(p.rows) + ulong(row))
            : (ulong(row) * ulong(n_q) + ulong(qi));
        reinterpret_cast<device float4*>(out + out_row * ulong(d))[i4] = v_out;
    }
}

struct SplitRows5Params {
    uint rows;
    uint total_cols4;
    uint end0_4;
    uint end1_4;
    uint end2_4;
    uint end3_4;
    uint num_outputs;
    uint pad0;
};

// Coalesced `float4` row deinterleaver splitting `[rows, total_cols]` into 1 (leading slice), 3, or 5 contiguous outputs.
kernel void split_rows_5way_f32(device const float4* src [[buffer(0)]],
                                device float4* dst0 [[buffer(1)]],
                                device float4* dst1 [[buffer(2)]],
                                device float4* dst2 [[buffer(3)]],
                                device float4* dst3 [[buffer(4)]],
                                device float4* dst4 [[buffer(5)]],
                                constant SplitRows5Params& p [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint c4 = group.x * 256u + tid;
    uint row = group.y;
    if (c4 >= p.total_cols4 || row >= p.rows || (p.num_outputs == 1u && c4 >= p.end0_4)) {
        return;
    }
    float4 v = src[ulong(row) * ulong(p.total_cols4) + ulong(c4)];
    if (c4 < p.end0_4) {
        dst0[ulong(row) * ulong(p.end0_4) + ulong(c4)] = v;
    } else if (c4 < p.end1_4) {
        uint w1 = p.end1_4 - p.end0_4;
        dst1[ulong(row) * ulong(w1) + ulong(c4 - p.end0_4)] = v;
    } else if (c4 < p.end2_4 || p.num_outputs <= 3u) {
        uint w2 = p.end2_4 - p.end1_4;
        dst2[ulong(row) * ulong(w2) + ulong(c4 - p.end1_4)] = v;
    } else if (c4 < p.end3_4) {
        uint w3 = p.end3_4 - p.end2_4;
        dst3[ulong(row) * ulong(w3) + ulong(c4 - p.end2_4)] = v;
    } else {
        uint w4 = p.total_cols4 - p.end3_4;
        dst4[ulong(row) * ulong(w4) + ulong(c4 - p.end3_4)] = v;
    }
}

// ---------------------------------------------------------------------------
// 7. General-Shape Q4G64, BF16, and F32 2D Linear Projections
// ---------------------------------------------------------------------------

constant uint INK2_ROW_SIMDGROUPS = 4u;
constant uint INK2_ROW_TILE = 8u;

INK2_INLINE float ink2_q4_fold_16_factored(device const float* x_ptr,
                                           uint w0,
                                           uint w1,
                                           float scale,
                                           float bias,
                                           float acc) {
    device const float4* xv = reinterpret_cast<device const float4*>(x_ptr);
    float4 x0 = xv[0];
    float4 x1 = xv[1];
    float4 x2 = xv[2];
    float4 x3 = xv[3];

    float4 q0 = float4(
        float((w0 >> 0u) & 0xFu),
        float((w0 >> 4u) & 0xFu),
        float((w0 >> 8u) & 0xFu),
        float((w0 >> 12u) & 0xFu)
    );
    float4 q1 = float4(
        float((w0 >> 16u) & 0xFu),
        float((w0 >> 20u) & 0xFu),
        float((w0 >> 24u) & 0xFu),
        float((w0 >> 28u) & 0xFu)
    );
    float4 q2 = float4(
        float((w1 >> 0u) & 0xFu),
        float((w1 >> 4u) & 0xFu),
        float((w1 >> 8u) & 0xFu),
        float((w1 >> 12u) & 0xFu)
    );
    float4 q3 = float4(
        float((w1 >> 16u) & 0xFu),
        float((w1 >> 20u) & 0xFu),
        float((w1 >> 24u) & 0xFu),
        float((w1 >> 28u) & 0xFu)
    );

    float4 dq = q0 * x0;
    dq = fma(q1, x1, dq);
    dq = fma(q2, x2, dq);
    dq = fma(q3, x3, dq);
    float4 sx = (x0 + x1) + (x2 + x3);
    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

// Simdgroup-reduced Q4G64 row/skinny matmul handling ANY `in_features % 64 == 0`
// (including `2304`, where `2304 % 256 != 0`) and ANY `out_features >= 1`
// (with 4-way intra-TG split-K when `out_features < 256 && in_features >= 256`).
kernel void q4_matmul_row_f32(device const float* x [[buffer(0)]],
                                   device const uint* packed [[buffer(1)]],
                                   device const ushort* scales [[buffer(2)]],
                                   device const ushort* biases [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   constant uint3& dims [[buffer(5)]],  // (rows, out, in)
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint r0 = group.y * INK2_ROW_TILE;
    if (r0 >= rows) {
        return;
    }
    uint tile_rows = min(rows - r0, INK2_ROW_TILE);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    uint groups_per_row = in_features / 64u;
    uint words_per_row = in_features / 8u;
    uint chunks16 = in_features / 16u;

    threadgroup float shared_part[INK2_ROW_SIMDGROUPS * INK2_ROW_TILE];
    bool split_k = (out_features < 256u) && (in_features >= 256u);

    if (split_k) {
        uint n = group.x;
        if (n >= out_features) {
            return;
        }
        device const uint* wrow = packed + ulong(n) * ulong(words_per_row);
        device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
        device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

        float acc[INK2_ROW_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c16 = tid; c16 < chunks16; c16 += 128u) {
            uint g = c16 >> 2u;
            float sc = ink2_bf16_to_f32(srow[g]);
            float bi = ink2_bf16_to_f32(brow[g]);
            uint w0 = wrow[c16 * 2u];
            uint w1 = wrow[c16 * 2u + 1u];
            uint k_off = c16 * 16u;
            for (uint tr = 0u; tr < tile_rows; ++tr) {
                device const float* xp = x + ulong(r0 + tr) * ulong(in_features) + ulong(k_off);
                acc[tr] = ink2_q4_fold_16_factored(xp, w0, w1, sc, bi, acc[tr]);
            }
        }
        for (uint tr = 0u; tr < tile_rows; ++tr) {
            float s_val = simd_sum(acc[tr]);
            if (lane == 0u) {
                shared_part[tr * INK2_ROW_SIMDGROUPS + sg] = s_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < tile_rows) {
            uint base = lane * INK2_ROW_SIMDGROUPS;
            float sum = (shared_part[base + 0u] + shared_part[base + 1u])
                      + (shared_part[base + 2u] + shared_part[base + 3u]);
            out[ulong(r0 + lane) * ulong(out_features) + ulong(n)] = sum;
        }
        return;
    }

    uint n = group.x * INK2_ROW_SIMDGROUPS + sg;
    if (n >= out_features) {
        return;
    }
    device const uint* wrow = packed + ulong(n) * ulong(words_per_row);
    device const ushort* srow = scales + ulong(n) * ulong(groups_per_row);
    device const ushort* brow = biases + ulong(n) * ulong(groups_per_row);

    float acc[INK2_ROW_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
        uint g = c16 >> 2u;
        float sc = ink2_bf16_to_f32(srow[g]);
        float bi = ink2_bf16_to_f32(brow[g]);
        uint w0 = wrow[c16 * 2u];
        uint w1 = wrow[c16 * 2u + 1u];
        uint k_off = c16 * 16u;
        for (uint tr = 0u; tr < tile_rows; ++tr) {
            device const float* xp = x + ulong(r0 + tr) * ulong(in_features) + ulong(k_off);
            acc[tr] = ink2_q4_fold_16_factored(xp, w0, w1, sc, bi, acc[tr]);
        }
    }
    for (uint tr = 0u; tr < tile_rows; ++tr) {
        float sum = simd_sum(acc[tr]);
        if (lane == 0u) {
            out[ulong(r0 + tr) * ulong(out_features) + ulong(n)] = sum;
        }
    }
}

template <bool W_BF16, bool WIDEN_SPLIT_K, typename WT>
INK2_INLINE void ink2_dense_matmul_row_impl(device const float* x,
                                            device const WT* weight,
                                            device float* out,
                                            uint3 dims,
                                            uint2 group,
                                            uint tid,
                                            threadgroup float* shared_part) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint r0 = group.y * INK2_ROW_TILE;
    if (r0 >= rows) {
        return;
    }
    uint tile_rows = min(rows - r0, INK2_ROW_TILE);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint vec_end = in_features & ~3u;

    bool split_k = ((out_features < 256u) && (in_features >= 256u))
                || (WIDEN_SPLIT_K && (out_features <= 512u) && (in_features >= 4096u));
    if (split_k) {
        uint n = group.x;
        if (n >= out_features) {
            return;
        }
        device const WT* wrow = weight + ulong(n) * ulong(in_features);

        if (tile_rows == 1u) {
            device const float* x0 = x + ulong(r0) * ulong(in_features);
            float acc = 0.0f;
            for (uint k = tid * 4u; k < vec_end; k += 512u) {
                float4 wv;
                if constexpr (W_BF16) {
                    ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                    wv = as_type<float4>(uint4(wb) << 16u);
                } else {
                    wv = *reinterpret_cast<device const packed_float4*>(wrow + k);
                }
                float4 xv = *reinterpret_cast<device const packed_float4*>(x0 + k);
                float4 prod = xv * wv;
                acc += (prod.x + prod.y) + (prod.z + prod.w);
            }
            for (uint k = vec_end + tid; k < in_features; k += 128u) {
                float wv;
                if constexpr (W_BF16) {
                    wv = ink2_bf16_to_f32(wrow[k]);
                } else {
                    wv = wrow[k];
                }
                acc = fma(x0[k], wv, acc);
            }
            float s_val = simd_sum(acc);
            if (lane == 0u) {
                shared_part[sg] = s_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = (shared_part[0u] + shared_part[1u])
                          + (shared_part[2u] + shared_part[3u]);
                out[ulong(r0) * ulong(out_features) + ulong(n)] = sum;
            }
            return;
        }

        if (tile_rows <= 4u) {
            const ulong stride = ulong(in_features);
            device const float* x0 = x + ulong(r0 + 0u) * stride;
            device const float* x1 = x + ulong(r0 + min(1u, tile_rows - 1u)) * stride;
            device const float* x2 = x + ulong(r0 + min(2u, tile_rows - 1u)) * stride;
            device const float* x3 = x + ulong(r0 + min(3u, tile_rows - 1u)) * stride;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint k = tid * 4u; k < vec_end; k += 512u) {
                float4 wv;
                if constexpr (W_BF16) {
                    ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                    wv = as_type<float4>(uint4(wb) << 16u);
                } else {
                    wv = *reinterpret_cast<device const packed_float4*>(wrow + k);
                }
                {
                    float4 prod = (*reinterpret_cast<device const packed_float4*>(x0 + k)) * wv;
                    acc0 += (prod.x + prod.y) + (prod.z + prod.w);
                }
                if (1u < tile_rows) {
                    float4 prod = (*reinterpret_cast<device const packed_float4*>(x1 + k)) * wv;
                    acc1 += (prod.x + prod.y) + (prod.z + prod.w);
                }
                if (2u < tile_rows) {
                    float4 prod = (*reinterpret_cast<device const packed_float4*>(x2 + k)) * wv;
                    acc2 += (prod.x + prod.y) + (prod.z + prod.w);
                }
                if (3u < tile_rows) {
                    float4 prod = (*reinterpret_cast<device const packed_float4*>(x3 + k)) * wv;
                    acc3 += (prod.x + prod.y) + (prod.z + prod.w);
                }
            }
            for (uint k = vec_end + tid; k < in_features; k += 128u) {
                float wv;
                if constexpr (W_BF16) {
                    wv = ink2_bf16_to_f32(wrow[k]);
                } else {
                    wv = wrow[k];
                }
                acc0 = fma(x0[k], wv, acc0);
                if (1u < tile_rows) acc1 = fma(x1[k], wv, acc1);
                if (2u < tile_rows) acc2 = fma(x2[k], wv, acc2);
                if (3u < tile_rows) acc3 = fma(x3[k], wv, acc3);
            }
            {
                float s0 = simd_sum(acc0);
                if (lane == 0u) shared_part[0u * INK2_ROW_SIMDGROUPS + sg] = s0;
            }
            if (1u < tile_rows) {
                float s1 = simd_sum(acc1);
                if (lane == 0u) shared_part[1u * INK2_ROW_SIMDGROUPS + sg] = s1;
            }
            if (2u < tile_rows) {
                float s2 = simd_sum(acc2);
                if (lane == 0u) shared_part[2u * INK2_ROW_SIMDGROUPS + sg] = s2;
            }
            if (3u < tile_rows) {
                float s3 = simd_sum(acc3);
                if (lane == 0u) shared_part[3u * INK2_ROW_SIMDGROUPS + sg] = s3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < tile_rows) {
                uint base = lane * INK2_ROW_SIMDGROUPS;
                float sum = (shared_part[base + 0u] + shared_part[base + 1u])
                          + (shared_part[base + 2u] + shared_part[base + 3u]);
                out[ulong(r0 + lane) * ulong(out_features) + ulong(n)] = sum;
            }
            return;
        }

        device const float* x_rows[INK2_ROW_TILE];
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            x_rows[tr] = x + ulong(r0 + min(tr, tile_rows - 1u)) * ulong(in_features);
        }
        float acc[INK2_ROW_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = tid * 4u; k < vec_end; k += 512u) {
            float4 wv;
            if constexpr (W_BF16) {
                ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                wv = as_type<float4>(uint4(wb) << 16u);
            } else {
                wv = *reinterpret_cast<device const packed_float4*>(wrow + k);
            }
            #pragma unroll
            for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
                float4 xv = *reinterpret_cast<device const packed_float4*>(x_rows[tr] + k);
                float4 prod = xv * wv;
                acc[tr] += (prod.x + prod.y) + (prod.z + prod.w);
            }
        }
        for (uint k = vec_end + tid; k < in_features; k += 128u) {
            float wv;
            if constexpr (W_BF16) {
                wv = ink2_bf16_to_f32(wrow[k]);
            } else {
                wv = wrow[k];
            }
            #pragma unroll
            for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
                if (tr < tile_rows) {
                    acc[tr] = fma(x_rows[tr][k], wv, acc[tr]);
                }
            }
        }
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                float s_val = simd_sum(acc[tr]);
                if (lane == 0u) {
                    shared_part[tr * INK2_ROW_SIMDGROUPS + sg] = s_val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < tile_rows) {
            uint base = lane * INK2_ROW_SIMDGROUPS;
            float sum = (shared_part[base + 0u] + shared_part[base + 1u])
                      + (shared_part[base + 2u] + shared_part[base + 3u]);
            out[ulong(r0 + lane) * ulong(out_features) + ulong(n)] = sum;
        }
        return;
    }

    uint n = group.x * INK2_ROW_SIMDGROUPS + sg;
    if (n >= out_features) {
        return;
    }
    device const WT* wrow = weight + ulong(n) * ulong(in_features);

    if (tile_rows == 1u) {
        device const float* x0 = x + ulong(r0) * ulong(in_features);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint k = lane * 4u;
        for (; k + 128u < vec_end; k += 256u) {
            float4 wv0, wv1;
            if constexpr (W_BF16) {
                ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                ushort4 wb1 = *reinterpret_cast<device const packed_ushort4*>(wrow + k + 128u);
                wv0 = as_type<float4>(uint4(wb0) << 16u);
                wv1 = as_type<float4>(uint4(wb1) << 16u);
            } else {
                wv0 = *reinterpret_cast<device const packed_float4*>(wrow + k);
                wv1 = *reinterpret_cast<device const packed_float4*>(wrow + k + 128u);
            }
            float4 xv0 = *reinterpret_cast<device const packed_float4*>(x0 + k);
            float4 xv1 = *reinterpret_cast<device const packed_float4*>(x0 + k + 128u);
            float4 p0 = xv0 * wv0;
            float4 p1 = xv1 * wv1;
            acc0 += (p0.x + p0.y) + (p0.z + p0.w);
            acc1 += (p1.x + p1.y) + (p1.z + p1.w);
        }
        if (k < vec_end) {
            float4 wv0;
            if constexpr (W_BF16) {
                ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                wv0 = as_type<float4>(uint4(wb0) << 16u);
            } else {
                wv0 = *reinterpret_cast<device const packed_float4*>(wrow + k);
            }
            float4 xv0 = *reinterpret_cast<device const packed_float4*>(x0 + k);
            float4 p0 = xv0 * wv0;
            acc0 += (p0.x + p0.y) + (p0.z + p0.w);
        }
        for (uint kt = vec_end + lane; kt < in_features; kt += 32u) {
            float wv;
            if constexpr (W_BF16) {
                wv = ink2_bf16_to_f32(wrow[kt]);
            } else {
                wv = wrow[kt];
            }
            acc0 = fma(x0[kt], wv, acc0);
        }
        float sum = simd_sum(acc0 + acc1);
        if (lane == 0u) {
            out[ulong(r0) * ulong(out_features) + ulong(n)] = sum;
        }
        return;
    }

    if (tile_rows <= 4u) {
        const ulong stride = ulong(in_features);
        device const float* x0 = x + ulong(r0 + 0u) * stride;
        device const float* x1 = x + ulong(r0 + min(1u, tile_rows - 1u)) * stride;
        device const float* x2 = x + ulong(r0 + min(2u, tile_rows - 1u)) * stride;
        device const float* x3 = x + ulong(r0 + min(3u, tile_rows - 1u)) * stride;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint k = lane * 4u;
        for (; k + 128u < vec_end; k += 256u) {
            float4 wv0, wv1;
            if constexpr (W_BF16) {
                ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                ushort4 wb1 = *reinterpret_cast<device const packed_ushort4*>(wrow + k + 128u);
                wv0 = as_type<float4>(uint4(wb0) << 16u);
                wv1 = as_type<float4>(uint4(wb1) << 16u);
            } else {
                wv0 = *reinterpret_cast<device const packed_float4*>(wrow + k);
                wv1 = *reinterpret_cast<device const packed_float4*>(wrow + k + 128u);
            }
            {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x0 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x0 + k + 128u)) * wv1;
                acc0 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (1u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x1 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x1 + k + 128u)) * wv1;
                acc1 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (2u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x2 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x2 + k + 128u)) * wv1;
                acc2 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (3u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x3 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x3 + k + 128u)) * wv1;
                acc3 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
        }
        for (; k < vec_end; k += 128u) {
            float4 wv;
            if constexpr (W_BF16) {
                ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                wv = as_type<float4>(uint4(wb) << 16u);
            } else {
                wv = *reinterpret_cast<device const packed_float4*>(wrow + k);
            }
            {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x0 + k)) * wv;
                acc0 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (1u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x1 + k)) * wv;
                acc1 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (2u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x2 + k)) * wv;
                acc2 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (3u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x3 + k)) * wv;
                acc3 += (prod.x + prod.y) + (prod.z + prod.w);
            }
        }
        for (uint kt = vec_end + lane; kt < in_features; kt += 32u) {
            float wv;
            if constexpr (W_BF16) {
                wv = ink2_bf16_to_f32(wrow[kt]);
            } else {
                wv = wrow[kt];
            }
            acc0 = fma(x0[kt], wv, acc0);
            if (1u < tile_rows) acc1 = fma(x1[kt], wv, acc1);
            if (2u < tile_rows) acc2 = fma(x2[kt], wv, acc2);
            if (3u < tile_rows) acc3 = fma(x3[kt], wv, acc3);
        }
        {
            float s0 = simd_sum(acc0);
            if (lane == 0u) out[ulong(r0 + 0u) * ulong(out_features) + ulong(n)] = s0;
        }
        if (1u < tile_rows) { float s1 = simd_sum(acc1); if (lane == 0u) out[ulong(r0 + 1u) * ulong(out_features) + ulong(n)] = s1; }
        if (2u < tile_rows) { float s2 = simd_sum(acc2); if (lane == 0u) out[ulong(r0 + 2u) * ulong(out_features) + ulong(n)] = s2; }
        if (3u < tile_rows) { float s3 = simd_sum(acc3); if (lane == 0u) out[ulong(r0 + 3u) * ulong(out_features) + ulong(n)] = s3; }
        return;
    }

    if constexpr (INK2_ROW_TILE == 8u) {
        const ulong stride = ulong(in_features);
        device const float* x0 = x + ulong(r0 + min(0u, tile_rows - 1u)) * stride;
        device const float* x1 = x + ulong(r0 + min(1u, tile_rows - 1u)) * stride;
        device const float* x2 = x + ulong(r0 + min(2u, tile_rows - 1u)) * stride;
        device const float* x3 = x + ulong(r0 + min(3u, tile_rows - 1u)) * stride;
        device const float* x4 = x + ulong(r0 + min(4u, tile_rows - 1u)) * stride;
        device const float* x5 = x + ulong(r0 + min(5u, tile_rows - 1u)) * stride;
        device const float* x6 = x + ulong(r0 + min(6u, tile_rows - 1u)) * stride;
        device const float* x7 = x + ulong(r0 + min(7u, tile_rows - 1u)) * stride;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        uint k = lane * 4u;
        for (; k + 128u < vec_end; k += 256u) {
            float4 wv0, wv1;
            if constexpr (W_BF16) {
                ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                ushort4 wb1 = *reinterpret_cast<device const packed_ushort4*>(wrow + k + 128u);
                wv0 = as_type<float4>(uint4(wb0) << 16u);
                wv1 = as_type<float4>(uint4(wb1) << 16u);
            } else {
                wv0 = *reinterpret_cast<device const packed_float4*>(wrow + k);
                wv1 = *reinterpret_cast<device const packed_float4*>(wrow + k + 128u);
            }
            {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x0 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x0 + k + 128u)) * wv1;
                acc0 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (1u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x1 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x1 + k + 128u)) * wv1;
                acc1 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (2u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x2 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x2 + k + 128u)) * wv1;
                acc2 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (3u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x3 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x3 + k + 128u)) * wv1;
                acc3 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (4u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x4 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x4 + k + 128u)) * wv1;
                acc4 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (5u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x5 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x5 + k + 128u)) * wv1;
                acc5 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (6u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x6 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x6 + k + 128u)) * wv1;
                acc6 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
            if (7u < tile_rows) {
                float4 p0 = (*reinterpret_cast<device const packed_float4*>(x7 + k)) * wv0;
                float4 p1 = (*reinterpret_cast<device const packed_float4*>(x7 + k + 128u)) * wv1;
                acc7 += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
            }
        }
        for (; k < vec_end; k += 128u) {
            float4 wv;
            if constexpr (W_BF16) {
                ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
                wv = as_type<float4>(uint4(wb) << 16u);
            } else {
                wv = *reinterpret_cast<device const packed_float4*>(wrow + k);
            }
            {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x0 + k)) * wv;
                acc0 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (1u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x1 + k)) * wv;
                acc1 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (2u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x2 + k)) * wv;
                acc2 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (3u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x3 + k)) * wv;
                acc3 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (4u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x4 + k)) * wv;
                acc4 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (5u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x5 + k)) * wv;
                acc5 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (6u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x6 + k)) * wv;
                acc6 += (prod.x + prod.y) + (prod.z + prod.w);
            }
            if (7u < tile_rows) {
                float4 prod = (*reinterpret_cast<device const packed_float4*>(x7 + k)) * wv;
                acc7 += (prod.x + prod.y) + (prod.z + prod.w);
            }
        }
        for (uint kt = vec_end + lane; kt < in_features; kt += 32u) {
            float wv;
            if constexpr (W_BF16) {
                wv = ink2_bf16_to_f32(wrow[kt]);
            } else {
                wv = wrow[kt];
            }
            acc0 = fma(x0[kt], wv, acc0);
            if (1u < tile_rows) acc1 = fma(x1[kt], wv, acc1);
            if (2u < tile_rows) acc2 = fma(x2[kt], wv, acc2);
            if (3u < tile_rows) acc3 = fma(x3[kt], wv, acc3);
            if (4u < tile_rows) acc4 = fma(x4[kt], wv, acc4);
            if (5u < tile_rows) acc5 = fma(x5[kt], wv, acc5);
            if (6u < tile_rows) acc6 = fma(x6[kt], wv, acc6);
            if (7u < tile_rows) acc7 = fma(x7[kt], wv, acc7);
        }
        {
            float s0 = simd_sum(acc0);
            if (lane == 0u) out[ulong(r0 + 0u) * ulong(out_features) + ulong(n)] = s0;
        }
        if (1u < tile_rows) { float s1 = simd_sum(acc1); if (lane == 0u) out[ulong(r0 + 1u) * ulong(out_features) + ulong(n)] = s1; }
        if (2u < tile_rows) { float s2 = simd_sum(acc2); if (lane == 0u) out[ulong(r0 + 2u) * ulong(out_features) + ulong(n)] = s2; }
        if (3u < tile_rows) { float s3 = simd_sum(acc3); if (lane == 0u) out[ulong(r0 + 3u) * ulong(out_features) + ulong(n)] = s3; }
        if (4u < tile_rows) { float s4 = simd_sum(acc4); if (lane == 0u) out[ulong(r0 + 4u) * ulong(out_features) + ulong(n)] = s4; }
        if (5u < tile_rows) { float s5 = simd_sum(acc5); if (lane == 0u) out[ulong(r0 + 5u) * ulong(out_features) + ulong(n)] = s5; }
        if (6u < tile_rows) { float s6 = simd_sum(acc6); if (lane == 0u) out[ulong(r0 + 6u) * ulong(out_features) + ulong(n)] = s6; }
        if (7u < tile_rows) { float s7 = simd_sum(acc7); if (lane == 0u) out[ulong(r0 + 7u) * ulong(out_features) + ulong(n)] = s7; }
        return;
    }

    device const float* x_rows[INK2_ROW_TILE];
    #pragma unroll
    for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
        x_rows[tr] = x + ulong(r0 + min(tr, tile_rows - 1u)) * ulong(in_features);
    }
    float acc[INK2_ROW_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint k = lane * 4u;
    for (; k + 128u < vec_end; k += 256u) {
        float4 wv0, wv1;
        if constexpr (W_BF16) {
            ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
            ushort4 wb1 = *reinterpret_cast<device const packed_ushort4*>(wrow + k + 128u);
            wv0 = as_type<float4>(uint4(wb0) << 16u);
            wv1 = as_type<float4>(uint4(wb1) << 16u);
        } else {
            wv0 = *reinterpret_cast<device const packed_float4*>(wrow + k);
            wv1 = *reinterpret_cast<device const packed_float4*>(wrow + k + 128u);
        }
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                float4 xv0 = *reinterpret_cast<device const packed_float4*>(x_rows[tr] + k);
                float4 xv1 = *reinterpret_cast<device const packed_float4*>(x_rows[tr] + k + 128u);
                float4 p0 = xv0 * wv0;
                float4 p1 = xv1 * wv1;
                acc[tr] += (p0.x + p0.y) + (p0.z + p0.w);
                acc[tr] += (p1.x + p1.y) + (p1.z + p1.w);
            }
        }
    }
    for (; k < vec_end; k += 128u) {
        float4 wv;
        if constexpr (W_BF16) {
            ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
            wv = as_type<float4>(uint4(wb) << 16u);
        } else {
            wv = *reinterpret_cast<device const packed_float4*>(wrow + k);
        }
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                float4 xv = *reinterpret_cast<device const packed_float4*>(x_rows[tr] + k);
                float4 prod = xv * wv;
                acc[tr] += (prod.x + prod.y) + (prod.z + prod.w);
            }
        }
    }
    for (uint kt = vec_end + lane; kt < in_features; kt += 32u) {
        float wv;
        if constexpr (W_BF16) {
            wv = ink2_bf16_to_f32(wrow[kt]);
        } else {
            wv = wrow[kt];
        }
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                acc[tr] = fma(x_rows[tr][kt], wv, acc[tr]);
            }
        }
    }

    #pragma unroll
    for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
        if (tr < tile_rows) {
            float sum = simd_sum(acc[tr]);
            if (lane == 0u) {
                out[ulong(r0 + tr) * ulong(out_features) + ulong(n)] = sum;
            }
        }
    }
}

kernel void bf16_matmul_row_f32(device const float* x [[buffer(0)]],
                                     device const ushort* weight [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     constant uint3& dims [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[INK2_ROW_SIMDGROUPS * INK2_ROW_TILE];
    ink2_dense_matmul_row_impl<true, true>(x, weight, out, dims, group, tid, shared_part);
}

kernel void f32_matmul_row(device const float* x [[buffer(0)]],
                                    device const float* weight [[buffer(1)]],
                                    device float* out [[buffer(2)]],
                                    constant uint3& dims [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_part[INK2_ROW_SIMDGROUPS * INK2_ROW_TILE];
    ink2_dense_matmul_row_impl<false, false>(x, weight, out, dims, group, tid, shared_part);
}

// Tiled `64 x 64` `simdgroup_half8x8` MMA for dense BF16 2D projections (`rows > 8`),
// supporting arbitrary `(rows, out_features, in_features)` including unaligned tails.
constant uint INK2_BF16_MMA_BM = 64u;
constant uint INK2_BF16_MMA_BN = 64u;
constant uint INK2_BF16_MMA_BK = 32u;
constant uint INK2_BF16_MMA_BKP = 40u;
constant uint INK2_BF16_MMA_BNP = 72u;

kernel void bf16_matmul_tile_f32(device const float* x [[buffer(0)]],
                                     device const ushort* weight [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     constant uint3& dims [[buffer(3)]],  // (rows, out, in)
                                     uint3 grid [[threadgroup_position_in_grid]],
                                     uint3 tid [[thread_position_in_threadgroup]],
                                     uint sgi [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup half act_tile[INK2_BF16_MMA_BM * INK2_BF16_MMA_BKP];
    alignas(16) threadgroup half w_tile[INK2_BF16_MMA_BK * INK2_BF16_MMA_BNP];

    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint lane = tid.x;
    uint slid = lane & 31u;
    uint col_base = grid.x * INK2_BF16_MMA_BN;
    uint row_base = grid.y * INK2_BF16_MMA_BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;
    short tm = 8 * short(sgi >> 1u);
    short tn = 8 * short(sgi & 1u);

    uint as_base = uint(tm + fm) * INK2_BF16_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * INK2_BF16_MMA_BNP + uint(tn + fn);

    simdgroup_matrix<float, 8, 8> acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint ar0 = lane >> 3u;
    uint ak = (lane & 7u) * 4u;
    uint c = lane & 63u;
    uint w_sub = lane >> 6u;
    uint wcol = col_base + c;
    bool valid_col = wcol < out_features;

    for (uint k0 = 0u; k0 < in_features; k0 += INK2_BF16_MMA_BK) {
        #pragma unroll
        for (uint mr = 0u; mr < 4u; ++mr) {
            uint r = row_base + ar0 + mr * 16u;
            threadgroup half* adst = &act_tile[(ar0 + mr * 16u) * INK2_BF16_MMA_BKP + ak];
            if (r < rows && (k0 + ak + 3u) < in_features) {
                float4 xv = *reinterpret_cast<device const packed_float4*>(
                    x + ulong(r) * ulong(in_features) + ulong(k0 + ak)
                );
                *reinterpret_cast<threadgroup half4*>(adst) =
                    half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    uint ki = k0 + ak + i;
                    float v = (r < rows && ki < in_features)
                        ? clamp(x[ulong(r) * ulong(in_features) + ulong(ki)], -65504.0f, 65504.0f)
                        : 0.0f;
                    adst[i] = half(v);
                }
            }
        }

        uint wk_base = k0 + w_sub * 16u;
        threadgroup half* wdst = w_tile + (w_sub * 16u) * INK2_BF16_MMA_BNP + c;
        if (valid_col && (wk_base + 15u) < in_features) {
            device const ushort* wp = weight + ulong(wcol) * ulong(in_features) + ulong(wk_base);
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                wdst[e * INK2_BF16_MMA_BNP] =
                    half(clamp(ink2_bf16_to_f32(wp[e]), -65504.0f, 65504.0f));
            }
        } else {
            for (uint e = 0u; e < 16u; ++e) {
                uint ki = wk_base + e;
                float v = (valid_col && ki < in_features)
                    ? clamp(ink2_bf16_to_f32(weight[ulong(wcol) * ulong(in_features) + ulong(ki)]), -65504.0f, 65504.0f)
                    : 0.0f;
                wdst[e * INK2_BF16_MMA_BNP] = half(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma[4];
            simdgroup_half8x8 mb[4];
            uint a_off = as_base + ks * 8u;
            uint b_off = bs_base + ks * 8u * INK2_BF16_MMA_BNP;
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                reinterpret_cast<thread uint&>(ma[m].thread_elements()) =
                    *reinterpret_cast<const threadgroup uint*>(&act_tile[a_off + m * 16u * INK2_BF16_MMA_BKP]);
            }
            #pragma unroll
            for (uint n = 0u; n < 4u; ++n) {
                reinterpret_cast<thread uint&>(mb[n].thread_elements()) =
                    *reinterpret_cast<const threadgroup uint*>(&w_tile[b_off + n * 16u]);
            }
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                #pragma unroll
                for (uint n = 0u; n < 4u; ++n) {
                    uint ns = ((m & 1u) != 0u) ? (3u - n) : n;
                    simdgroup_multiply_accumulate(acc[m * 4u + ns], ma[m], mb[ns], acc[m * 4u + ns]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        uint r0 = row_base + uint(tm + fm) + m * 16u;
        if (r0 < rows) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint c0 = col_base + uint(tn + fn) + j * 16u;
                float2 frag = reinterpret_cast<thread float2&>(acc[m * 4u + j].thread_elements());
                if (c0 < out_features) {
                    out[ulong(r0) * ulong(out_features) + ulong(c0)] = frag.x;
                }
                if (c0 + 1u < out_features) {
                    out[ulong(r0) * ulong(out_features) + ulong(c0 + 1u)] = frag.y;
                }
            }
        }
    }
}

// Universal Apple7-Apple10+ exact-FP32-input `simdgroup_matrix<float, 8, 8>` BF16 projections:
// - `bf16_matmul_f32_mma_r8`: `8 x 32 x 32` (`2 <= rows <= 16`), reading BF16 weights once across
//   the small batch without any FP16/BF16 activation truncation.
// - `bf16_matmul_f32_mma`: `32 x 32 x 16` (`rows > 16`) with 8-row-tile SLC swizzling, serving
//   narrow/sensitive BF16 projections (`out <= 128` or `in <= 128`) at ~20+ TFLOPS with exact FP32 inputs.
kernel void bf16_matmul_f32_mma_r8(device const float* x [[buffer(0)]],
                                   device const ushort* weight [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant uint3& dims [[buffer(3)]], // (rows, out, in)
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sgi [[simdgroup_index_in_threadgroup]],
                                   uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 8u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BKP = 36u;

    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint col_base = group.x * BN;
    uint row_base = group.y * BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float w_tile[BN * BKP];

    simdgroup_matrix<float, 8, 8> acc(0.0f);

    uint ar = tid >> 4u;          // 0..7
    uint ak2 = (tid & 15u) * 2u;  // 0..30
    uint wn = tid >> 2u;          // 0..31
    uint wk8 = (tid & 3u) * 8u;   // 0, 8, 16, 24
    uint r_glob = row_base + ar;
    uint c_glob = col_base + wn;
    bool valid_r = r_glob < rows;
    bool valid_c = c_glob < out_features;

    for (uint k0 = 0u; k0 < in_features; k0 += BK) {
        threadgroup float* ad = &act_tile[ar * BKP + ak2];
        if (valid_r && (k0 + ak2 + 1u) < in_features) {
            ulong x_off = ulong(r_glob) * ulong(in_features) + ulong(k0 + ak2);
            ad[0] = x[x_off];
            ad[1] = x[x_off + 1ul];
        } else {
            ad[0] = (valid_r && (k0 + ak2) < in_features)
                ? x[ulong(r_glob) * ulong(in_features) + ulong(k0 + ak2)]
                : 0.0f;
            ad[1] = (valid_r && (k0 + ak2 + 1u) < in_features)
                ? x[ulong(r_glob) * ulong(in_features) + ulong(k0 + ak2 + 1u)]
                : 0.0f;
        }

        threadgroup float* wd = &w_tile[wn * BKP + wk8];
        if (valid_c && (k0 + wk8 + 7u) < in_features) {
            ulong w_off = ulong(c_glob) * ulong(in_features) + ulong(k0 + wk8);
            ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(weight + w_off);
            ushort4 wb1 = *reinterpret_cast<device const packed_ushort4*>(weight + w_off + 4ul);
            *reinterpret_cast<threadgroup float4*>(wd) = ink2_bf16x4_to_f32x4(wb0);
            *reinterpret_cast<threadgroup float4*>(wd + 4u) = ink2_bf16x4_to_f32x4(wb1);
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                uint ki = k0 + wk8 + i;
                wd[i] = (valid_c && ki < in_features)
                    ? ink2_bf16_to_f32(weight[ulong(c_glob) * ulong(in_features) + ulong(ki)])
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma, mb;
            simdgroup_load(ma, &act_tile[ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mb, &w_tile[(sgi * 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint c0 = col_base + sgi * 8u;
    if ((row_base + 8u) <= rows && (c0 + 8u) <= out_features) {
        simdgroup_store(
            acc,
            out + ulong(row_base) * ulong(out_features) + ulong(c0),
            ulong(out_features),
            ulong2(0, 0),
            false
        );
    } else if (c0 < out_features) {
        threadgroup float* stage = &w_tile[sgi * 64u];
        simdgroup_store(acc, stage, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = slid; idx < 64u; idx += 32u) {
            uint r = row_base + (idx >> 3u);
            uint c = c0 + (idx & 7u);
            if (r < rows && c < out_features) {
                out[ulong(r) * ulong(out_features) + ulong(c)] = stage[idx];
            }
        }
    }
}

kernel void bf16_matmul_f32_mma(device const float* x [[buffer(0)]],
                                device const ushort* weight [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint3& dims [[buffer(3)]], // (rows, out, in)
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sgi [[simdgroup_index_in_threadgroup]],
                                uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 32u;
    constexpr uint BKP = 36u;

    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint grid_cols = (out_features + BN - 1u) / BN;
    uint grid_rows = (rows + BM - 1u) / BM;
    if (group.x >= grid_cols || group.y >= grid_rows) {
        return;
    }
    uint rg_base = (group.y / 8u) * 8u;
    uint rg_len = min(8u, grid_rows - rg_base);
    uint local_id = (group.y - rg_base) * grid_cols + group.x;
    uint col_base = (local_id / rg_len) * BN;
    uint row_base = (rg_base + (local_id % rg_len)) * BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float w_tile[BN * BKP];

    simdgroup_matrix<float, 8, 8> acc(0.0f);

    // 128 threads load 16 x 32 = 512 elements (1 float4 + 1 ushort4 per thread!).
    uint rc = tid >> 3u;         // 0..15
    uint k4 = (tid & 7u) * 4u;   // 0, 4, ..., 28
    uint r_glob = row_base + rc;
    uint c_glob = col_base + rc;
    bool valid_r = r_glob < rows;
    bool valid_c = c_glob < out_features;

    uint sg_m = (sgi >> 1u) * 8u;
    uint sg_n = (sgi & 1u) * 8u;

    for (uint k0 = 0u; k0 < in_features; k0 += BK) {
        threadgroup float* ad = &act_tile[rc * BKP + k4];
        if (valid_r && (k0 + k4 + 3u) < in_features) {
            *reinterpret_cast<threadgroup float4*>(ad) = *reinterpret_cast<device const packed_float4*>(
                x + ulong(r_glob) * ulong(in_features) + ulong(k0 + k4)
            );
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                ad[i] = (valid_r && ki < in_features)
                    ? x[ulong(r_glob) * ulong(in_features) + ulong(ki)]
                    : 0.0f;
            }
        }

        threadgroup float* wd = &w_tile[rc * BKP + k4];
        if (valid_c && (k0 + k4 + 3u) < in_features) {
            ulong w_off = ulong(c_glob) * ulong(in_features) + ulong(k0 + k4);
            ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(weight + w_off);
            *reinterpret_cast<threadgroup float4*>(wd) = ink2_bf16x4_to_f32x4(wb);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                wd[i] = (valid_c && ki < in_features)
                    ? ink2_bf16_to_f32(weight[ulong(c_glob) * ulong(in_features) + ulong(ki)])
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma, mb;
            simdgroup_load(ma, &act_tile[sg_m * BKP + ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mb, &w_tile[sg_n * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sub_r = row_base + sg_m;
    uint sub_c = col_base + sg_n;
    if ((sub_r + 8u) <= rows && (sub_c + 8u) <= out_features) {
        simdgroup_store(
            acc,
            out + ulong(sub_r) * ulong(out_features) + ulong(sub_c),
            ulong(out_features),
            ulong2(0, 0),
            false
        );
    } else if (sub_r < rows && sub_c < out_features) {
        threadgroup float* stage = &w_tile[sgi * 64u];
        simdgroup_store(acc, stage, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = slid; idx < 64u; idx += 32u) {
            uint r = sub_r + (idx >> 3u);
            uint c = sub_c + (idx & 7u);
            if (r < rows && c < out_features) {
                out[ulong(r) * ulong(out_features) + ulong(c)] = stage[idx];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Unified Paged BF16 KV Preparation & Relative-Position Paged Attention
// ---------------------------------------------------------------------------

struct KvPrepPagedBatchedParams {
    ulong slot_bytes;
    uint k_offset;
    uint v_offset;
    uint page_size;
    uint num_kv_heads;
    uint head_dim;
    uint num_lanes;
    uint max_lane_rows;
    float k_clip_threshold;
    float v_rms_eps;
    uint pad0;
};

// Multi-lane (`1..=8`) fused `K` L2 clip + `V` RMSNorm + direct BF16 write into
// a unified `KvPagePool` (`pool` + per-lane `page_table0..7`).
// Grid `(num_kv_heads, num_lanes * max_lane_rows, 1)`, `32` threads (1 simdgroup) per TG.
kernel void kv_prep_paged_batched_bf16(device const float* k_in [[buffer(0)]],
                                       device const float* v_in [[buffer(1)]],
                                       device uchar* pool [[buffer(2)]],
                                       device const uint* page_table0 [[buffer(3)]],
                                       device const uint* page_table1 [[buffer(4)]],
                                       device const uint* page_table2 [[buffer(5)]],
                                       device const uint* page_table3 [[buffer(6)]],
                                       device const uint* page_table4 [[buffer(7)]],
                                       device const uint* page_table5 [[buffer(8)]],
                                       device const uint* page_table6 [[buffer(9)]],
                                       device const uint* page_table7 [[buffer(10)]],
                                       constant KvPrepPagedBatchedParams& p [[buffer(11)]],
                                       constant uint4* lane_meta [[buffer(12)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint kh = group.x;
    const uint lane_idx = group.y / p.max_lane_rows;
    const uint b = group.y % p.max_lane_rows;
    if (kh >= p.num_kv_heads || lane_idx >= p.num_lanes) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint rows = meta.y;
    const uint start_pos = meta.z;
    const uint max_pages = meta.w;
    if (b >= rows) {
        return;
    }

    const uint abs_pos = start_pos + b;
    const uint page_idx = (p.page_size == 32u) ? (abs_pos >> 5u) : (abs_pos / p.page_size);
    const uint in_page = (p.page_size == 32u) ? (abs_pos & 31u) : (abs_pos % p.page_size);
    if (page_idx >= max_pages) {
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

    const uint hd = p.head_dim;
    const uint kv_dim = p.num_kv_heads * hd;
    const ulong src_base = ulong(row_off + b) * ulong(kv_dim) + ulong(kh) * ulong(hd);

    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (uint j = lane; j < hd; j += 32u) {
        float kv = k_in[src_base + ulong(j)];
        float vv = v_in[src_base + ulong(j)];
        k_sq = fma(kv, kv, k_sq);
        v_sq = fma(vv, vv, v_sq);
    }
    const float k_factor = min(1.0f, p.k_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
    const float v_factor = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);

    const uint slot_id = pt[page_idx];
    const ulong slot_base = ulong(slot_id) * p.slot_bytes;
    const ulong elem_off = ulong(in_page) * ulong(kv_dim) + ulong(kh) * ulong(hd);
    device ushort* dst_k = reinterpret_cast<device ushort*>(pool + slot_base + ulong(p.k_offset)) + elem_off;
    device ushort* dst_v = reinterpret_cast<device ushort*>(pool + slot_base + ulong(p.v_offset)) + elem_off;

    for (uint j = lane; j < hd; j += 32u) {
        dst_k[j] = ink2_f32_to_bf16(k_in[src_base + ulong(j)] * k_factor);
        dst_v[j] = ink2_f32_to_bf16(v_in[src_base + ulong(j)] * v_factor);
    }
}

struct RelPosPagedAttnParams {
    RelPosAttnParams base;
    ulong slot_bytes;
    uint k_offset;
    uint v_offset;
    uint page_size;
    uint max_pages;
};

struct RelPosPagedAttnBatchedParams {
    RelPosPagedAttnParams paged;
    uint num_lanes;
    uint max_lane_rows;
};

// General 8-simdgroup (`256`-thread) paged BF16 attention (`head_dim <= 256`, all flags)
// reading pre-written BF16 K/V directly from `pool` via `page_table`.
kernel void attn_relpos_paged_bf16_kv(device const float* q [[buffer(0)]],
                                      device const uchar* pool [[buffer(1)]],
                                      device const uint* page_table [[buffer(2)]],
                                      device const float* r_queries [[buffer(3)]],
                                      device const float* rel_proj [[buffer(4)]],
                                      device const float* q_scale [[buffer(5)]],
                                      device const float* r_scale [[buffer(6)]],
                                      device const float* sinks [[buffer(7)]],
                                      device const float* attn_gate [[buffer(8)]],
                                      device float* out [[buffer(9)]],
                                      device const float* k_batch [[buffer(10)]],
                                      device const float* v_batch [[buffer(11)]],
                                      constant RelPosPagedAttnParams& pp [[buffer(12)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const RelPosAttnParams p = pp.base;
    const uint h = group.x;
    const uint qi = group.y;
    if (h >= p.num_q_heads || qi >= p.num_queries) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint hd = p.head_dim;
    const uint d_rel = p.d_rel;
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const uint pos = p.start_pos + qi;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(hd);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(hd);

    threadgroup float shared_q[INK2_ATTN_MAX_HD];
    threadgroup float shared_r[INK2_ATTN_MAX_DREL];
    threadgroup float shared_m[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_d[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_v[INK2_ATTN_SIMDGROUPS * INK2_ATTN_MAX_HD];

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    if (sg == 0u) {
        ulong q_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        ulong qsc_base = ulong(h) * ulong(hd);
        float q_sq = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float val = q[q_base + ulong(j)];
            if ((p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u) {
                val *= q_scale[qsc_base + ulong(j)];
            }
            shared_q[j] = val;
            q_sq = fma(val, val, q_sq);
        }
        float q_norm_sq = simd_sum(q_sq);
        float q_fac = tau;
        if ((p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        for (uint j = lane; j < hd; j += 32u) {
            shared_q[j] *= q_fac;
        }

        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && d_rel > 0u) {
            ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if ((p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_norm_sq = simd_sum(r_sq);
            float r_fac = tau;
            if ((p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u) {
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[rc] *= r_fac;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_end = pos + 1u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    const uint visible = k_end - k_start;
    const float inv_sqrt_hd = rsqrt(float(hd));

    float m_sg = -INFINITY;
    float d_sg = 0.0f;
    if (sg == 0u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
        m_sg = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)];
        d_sg = 1.0f;
    }
    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint step = sg; step < visible; step += INK2_ATTN_SIMDGROUPS) {
        const uint kp = k_start + step;
        const bool use_f32_batch = (p.pad0 != 0u) && (kp >= p.start_pos);
        device const ushort* kh_ptr = nullptr;
        device const ushort* vh_ptr = nullptr;
        device const float* kb_ptr = nullptr;
        device const float* vb_ptr = nullptr;

        if (use_f32_batch) {
            const ulong b_off = ulong(kp - p.start_pos) * kv_dim + ulong(kvh) * ulong(hd);
            kb_ptr = k_batch + b_off;
            vb_ptr = v_batch + b_off;
        } else {
            const uint page_idx = (pp.page_size == 32u) ? (kp >> 5u) : (kp / pp.page_size);
            const uint in_page = (pp.page_size == 32u) ? (kp & 31u) : (kp % pp.page_size);
            if (page_idx >= pp.max_pages) {
                continue;
            }
            const uint slot_id = page_table[page_idx];
            const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
            const ulong elem_off = ulong(in_page) * kv_dim + ulong(kvh) * ulong(hd);
            kh_ptr =
                reinterpret_cast<device const ushort*>(pool + slot_base + ulong(pp.k_offset)) + elem_off;
            vh_ptr =
                reinterpret_cast<device const ushort*>(pool + slot_base + ulong(pp.v_offset)) + elem_off;
        }

        float k_fac = 1.0f;
        if (use_f32_batch || (p.flags & INK2_ATTN_FLAG_CLIP_KEYS) != 0u) {
            float k_sq = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                float kv = use_f32_batch ? kb_ptr[j] : ink2_bf16_to_f32(kh_ptr[j]);
                k_sq = fma(kv, kv, k_sq);
            }
            k_fac = min(1.0f, p.qk_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
        }

        float dot_part = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float kv = use_f32_batch ? kb_ptr[j] : ink2_bf16_to_f32(kh_ptr[j]);
            dot_part = fma(shared_q[j], kv * k_fac, dot_part);
        }

        float rel_part = 0.0f;
        const uint dist = pos - kp;
        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && dist < p.rel_extent) {
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                rel_part = fma(
                    shared_r[rc],
                    rel_proj[ulong(rc) * ulong(p.rel_extent) + ulong(dist)],
                    rel_part
                );
            }
        }

        const float score = simd_sum(dot_part * inv_sqrt_hd + rel_part);

        float v_fac = 1.0f;
        if (use_f32_batch || (p.flags & INK2_ATTN_FLAG_NORM_V) != 0u) {
            float v_sq = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                float vv = use_f32_batch ? vb_ptr[j] : ink2_bf16_to_f32(vh_ptr[j]);
                v_sq = fma(vv, vv, v_sq);
            }
            v_fac = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);
        }

        const float new_m = max(m_sg, score);
        const float rescale = (m_sg == -INFINITY) ? 0.0f : precise::exp(m_sg - new_m);
        const float w = (new_m == -INFINITY) ? 0.0f : precise::exp(score - new_m);
        d_sg = fma(d_sg, rescale, w);
        m_sg = new_m;

        uint slot_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
            float vv = use_f32_batch ? vb_ptr[j] : ink2_bf16_to_f32(vh_ptr[j]);
            v_acc[slot_idx] = fma(w, vv * v_fac, v_acc[slot_idx] * rescale);
        }
    }

    if (lane == 0u) {
        shared_m[sg] = m_sg;
        shared_d[sg] = d_sg;
    }
    {
        uint slot_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
            shared_v[sg * INK2_ATTN_MAX_HD + j] = v_acc[slot_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = shared_m[0];
        for (uint s = 1u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            m_max = max(m_max, shared_m[s]);
        }
        float scales[INK2_ATTN_SIMDGROUPS];
        float denom = 0.0f;
        for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            float sc = (shared_m[s] == -INFINITY || m_max == -INFINITY)
                ? 0.0f
                : exp2((shared_m[s] - m_max) * INK2_LOG2E);
            scales[s] = sc;
            denom = fma(shared_d[s], sc, denom);
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        for (uint j = lane; j < hd; j += 32u) {
            float v_sum = 0.0f;
            for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
                v_sum = fma(shared_v[s * INK2_ATTN_MAX_HD + j], scales[s], v_sum);
            }
            float val = v_sum * inv_denom;
            if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
                val *= ink2_sigmoid_f32(attn_gate[out_base + ulong(j)]);
            }
            out[out_base + ulong(j)] = val;
        }
    }
}

template <uint GQA>
INK2_INLINE void ink2_gqa_split_consume_paged_span(device const ushort4* kh4,
                                                   device const ushort4* vh4,
                                                   ulong stride4,
                                                   uint j_base,
                                                   uint span_len,
                                                   bool has_rel,
                                                   thread const float4* qv,
                                                   thread const float* rb,
                                                   thread float4* vacc,
                                                   thread float* m,
                                                   thread float* d) {
    uint j = 0u;
    for (; j + 3u < span_len; j += 4u) {
        float4 kv0 = ink2_bf16x4_to_f32x4(kh4[0]);
        float4 kv1 = ink2_bf16x4_to_f32x4(kh4[stride4]);
        float4 kv2 = ink2_bf16x4_to_f32x4(kh4[stride4 * 2ul]);
        float4 kv3 = ink2_bf16x4_to_f32x4(kh4[stride4 * 3ul]);
        kh4 += stride4 * 4ul;

        float s0[GQA], s1[GQA], s2[GQA], s3[GQA];
        const uint rj = j_base + j;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            s0[g] = simd_sum(dot(qv[g], kv0)) + (has_rel ? simd_shuffle(rb[g], rj + 0u) : 0.0f);
            s1[g] = simd_sum(dot(qv[g], kv1)) + (has_rel ? simd_shuffle(rb[g], rj + 1u) : 0.0f);
            s2[g] = simd_sum(dot(qv[g], kv2)) + (has_rel ? simd_shuffle(rb[g], rj + 2u) : 0.0f);
            s3[g] = simd_sum(dot(qv[g], kv3)) + (has_rel ? simd_shuffle(rb[g], rj + 3u) : 0.0f);
        }

        float4 vv0 = ink2_bf16x4_to_f32x4(vh4[0]);
        float4 vv1 = ink2_bf16x4_to_f32x4(vh4[stride4]);
        float4 vv2 = ink2_bf16x4_to_f32x4(vh4[stride4 * 2ul]);
        float4 vv3 = ink2_bf16x4_to_f32x4(vh4[stride4 * 3ul]);
        vh4 += stride4 * 4ul;

        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float m4 = max(max(s0[g], s1[g]), max(s2[g], s3[g]));
            float new_m = max(m[g], m4);
            if (new_m > -INFINITY) {
                if (new_m > m[g]) {
                    float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - new_m);
                    m[g] = new_m;
                    d[g] *= factor;
                    vacc[g] *= factor;
                }
                float w0 = exp2(s0[g] - m[g]);
                float w1 = exp2(s1[g] - m[g]);
                float w2 = exp2(s2[g] - m[g]);
                float w3 = exp2(s3[g] - m[g]);
                d[g] += (w0 + w1) + (w2 + w3);
                vacc[g] = fma(float4(w0), vv0, vacc[g]);
                vacc[g] = fma(float4(w1), vv1, vacc[g]);
                vacc[g] = fma(float4(w2), vv2, vacc[g]);
                vacc[g] = fma(float4(w3), vv3, vacc[g]);
            }
        }
    }
    for (; j < span_len; ++j) {
        float4 kv = ink2_bf16x4_to_f32x4(*kh4);
        float4 vv = ink2_bf16x4_to_f32x4(*vh4);
        kh4 += stride4;
        vh4 += stride4;
        const uint rj = j_base + j;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float score = simd_sum(dot(qv[g], kv))
                + (has_rel ? simd_shuffle(rb[g], rj) : 0.0f);
            if (score > m[g]) {
                float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                m[g] = score;
                d[g] = fma(d[g], factor, 1.0f);
                vacc[g] = fma(vacc[g], float4(factor), vv);
            } else if (score > -INFINITY) {
                float w = exp2(score - m[g]);
                d[g] += w;
                vacc[g] = fma(float4(w), vv, vacc[g]);
            }
        }
    }
}

template <uint GQA>
INK2_INLINE void ink2_gqa_split_paged_body(device const float* q,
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
                                           RelPosPagedAttnParams pp,
                                           uint kvh,
                                           uint split,
                                           uint qi,
                                           uint lane,
                                           threadgroup float* shared_r) {
    const RelPosAttnParams p = pp.base;
    const uint splits = p.pad0;
    const uint chunk_keys = p.pad1;
    const uint h0 = kvh * GQA;
    const uint pos = p.start_pos + qi;
    const uint k_end = pos + 1u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    const uint visible = k_end - k_start;
    const uint slice_lo = split * chunk_keys;
    const uint slice_hi = min(visible, slice_lo + chunk_keys);

    if (slice_lo >= slice_hi) {
        if (splits > 1u && lane == 0u) {
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                ulong slot_idx = (ulong(qi) * ulong(p.num_q_heads) + ulong(h0 + g)) * ulong(splits) + ulong(split);
                partial_ml[slot_idx * 2ul + 0ul] = -INFINITY;
                partial_ml[slot_idx * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

    const ulong q_dim = ulong(p.num_q_heads) * 128ul;
    const ulong kv_dim = ulong(p.num_kv_heads) * 128ul;
    const ulong kvh_off = ulong(kvh) * 128ul;
    const ulong stride4 = kv_dim >> 2u;
    const uint d_rel = p.d_rel;
    const bool has_rel = ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u) && (d_rel > 0u);
    const bool has_q_scale = (p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u;
    const bool has_q_clip = (p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u;
    const bool has_r_scale = (p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u;
    const bool has_r_clip = (p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u;

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    float4 qv[GQA];
    float4 vacc[GQA];
    float m[GQA];
    float d[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        uint h = h0 + g;
        ulong q_base = ulong(qi) * q_dim + ulong(h) * 128ul;
        float4 val = reinterpret_cast<device const float4*>(q + q_base)[lane];
        if (has_q_scale) {
            val *= reinterpret_cast<device const float4*>(q_scale + ulong(h) * 128ul)[lane];
        }
        float q_fac = tau * (INK2_INV_SQRT_128 * INK2_LOG2E);
        if (has_q_clip) {
            float q_norm_sq = simd_sum(dot(val, val));
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        qv[g] = val * q_fac;
        vacc[g] = float4(0.0f);
        if (splits == 1u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
            m[g] = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2_LOG2E;
            d[g] = 1.0f;
        } else {
            m[g] = -INFINITY;
            d[g] = 0.0f;
        }
    }

    if (has_rel) {
        ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            uint h = h0 + g;
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if (has_r_scale) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[g * INK2_ATTN_MAX_DREL + rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_fac = tau * INK2_LOG2E;
            if (has_r_clip) {
                float r_norm_sq = simd_sum(r_sq);
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[g * INK2_ATTN_MAX_DREL + rc] *= r_fac;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;

    for (uint blk = slice_lo; blk < slice_hi; blk += 32u) {
        const uint count = min(32u, slice_hi - blk);
        const uint kp0 = k_start + blk;
        float rb[GQA];
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            rb[g] = 0.0f;
        }
        if (has_rel && lane < count) {
            uint dist_t = pos - (kp0 + lane);
            if (dist_t < p.rel_extent) {
                ulong rel_col = ulong(dist_t);
                for (uint rc = 0u; rc < d_rel; ++rc) {
                    float rp = rel_proj[ulong(rc) * rel_stride + rel_col];
                    #pragma unroll
                    for (uint g = 0u; g < GQA; ++g) {
                        rb[g] = fma(shared_r[g * INK2_ATTN_MAX_DREL + rc], rp, rb[g]);
                    }
                }
            }
        }

        // Consume `[kp0 .. kp0 + count)` across contiguous page sub-spans using the
        // 4-key pipelined `ushort4` loop (at most 1-2 page-table lookups per 32 keys!).
        uint consumed = 0u;
        while (consumed < count) {
            const uint kp = kp0 + consumed;
            const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
            const uint span_len = min(count - consumed, page_size - in_page);
            if (page_idx < pp.max_pages) {
                const uint slot_id = page_table[page_idx];
                const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
                const ulong elem_off = ulong(in_page) * kv_dim + kvh_off;
                device const ushort4* kh4 =
                    reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.k_offset) + elem_off * 2ul) + lane;
                device const ushort4* vh4 =
                    reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.v_offset) + elem_off * 2ul) + lane;
                ink2_gqa_split_consume_paged_span<GQA>(
                    kh4, vh4, stride4, consumed, span_len, has_rel, qv, rb, vacc, m, d
                );
            }
            consumed += span_len;
        }
    }

    if (splits == 1u) {
        const bool has_gate = (p.flags & INK2_ATTN_FLAG_GATE) != 0u;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float inv_d = (d[g] > 0.0f) ? (1.0f / d[g]) : 0.0f;
            float4 val = vacc[g] * inv_d;
            ulong out_base = ulong(qi) * q_dim + ulong(h0 + g) * 128ul;
            if (has_gate) {
                float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
                val *= float4(
                    ink2_sigmoid_f32(g4.x),
                    ink2_sigmoid_f32(g4.y),
                    ink2_sigmoid_f32(g4.z),
                    ink2_sigmoid_f32(g4.w)
                );
            }
            reinterpret_cast<device float4*>(out + out_base)[lane] = val;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            ulong slot_idx = (ulong(qi) * ulong(p.num_q_heads) + ulong(h0 + g)) * ulong(splits) + ulong(split);
            reinterpret_cast<device float4*>(partial_v + slot_idx * 128ul)[lane] = vacc[g];
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m[g];
                partial_ml[slot_idx * 2ul + 1ul] = d[g];
            }
        }
    }
}

kernel void attn_relpos_paged_bf16_kv_gqa_split(device const float* q [[buffer(0)]],
                                                device const uchar* pool [[buffer(1)]],
                                                device const uint* page_table [[buffer(2)]],
                                                device const float* r_queries [[buffer(3)]],
                                                device const float* rel_proj [[buffer(4)]],
                                                device const float* q_scale [[buffer(5)]],
                                                device const float* r_scale [[buffer(6)]],
                                                device const float* sinks [[buffer(7)]],
                                                device const float* attn_gate [[buffer(8)]],
                                                device float* partial_v [[buffer(9)]],
                                                device float* partial_ml [[buffer(10)]],
                                                device float* out [[buffer(11)]],
                                                constant RelPosPagedAttnParams& pp [[buffer(12)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    const RelPosAttnParams p = pp.base;
    const uint splits = p.pad0;
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    const uint qi = group.y;
    if (kvh >= p.num_kv_heads || qi >= p.num_queries || p.head_dim != 128u) {
        return;
    }
    threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 3u) {
        ink2_gqa_split_paged_body<3u>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, pp, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 4u) {
        ink2_gqa_split_paged_body<4u>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, pp, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 2u) {
        ink2_gqa_split_paged_body<2u>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, pp, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 1u) {
        ink2_gqa_split_paged_body<1u>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, pp, kvh, split, qi, lane, shared_r
        );
    }
}

// Single-pass 4-simdgroup (`128`-thread) per-Q-head paged BF16 RelPos attention (`head_dim == 128`).
// Eliminates both low-TG core starvation (`8` -> `24` TGs x `4` SGs = `96` warps) and the second
// `attn_relpos_bf16_kv_reduce` kernel + `partial_v`/`partial_ml` DRAM round-trip for `visible <= 1024`.
kernel void attn_relpos_paged_bf16_kv_sg4_hd128(device const float* q [[buffer(0)]],
                                                device const uchar* pool [[buffer(1)]],
                                                device const uint* page_table [[buffer(2)]],
                                                device const float* r_queries [[buffer(3)]],
                                                device const float* rel_proj [[buffer(4)]],
                                                device const float* q_scale [[buffer(5)]],
                                                device const float* r_scale [[buffer(6)]],
                                                device const float* sinks [[buffer(7)]],
                                                device const float* attn_gate [[buffer(8)]],
                                                device float* out [[buffer(9)]],
                                                constant RelPosPagedAttnParams& pp [[buffer(10)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    const RelPosAttnParams p = pp.base;
    const uint h = group.x;
    const uint qi = group.y;
    if (h >= p.num_q_heads || qi >= p.num_queries || p.head_dim != 128u) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const uint pos = p.start_pos + qi;
    const uint k_end = pos + 1u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    const uint visible = k_end - k_start;

    const ulong q_dim = ulong(p.num_q_heads) * 128ul;
    const ulong kv_dim = ulong(p.num_kv_heads) * 128ul;
    const ulong kvh_off = ulong(kvh) * 128ul;
    const ulong stride4 = kv_dim >> 2u;
    const uint d_rel = p.d_rel;
    const bool has_rel = ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u) && (d_rel > 0u);
    const bool has_q_scale = (p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u;
    const bool has_q_clip = (p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u;
    const bool has_r_scale = (p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u;
    const bool has_r_clip = (p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u;

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    threadgroup float shared_r[INK2_ATTN_MAX_DREL];
    threadgroup float shared_m[4];
    threadgroup float shared_d[4];
    threadgroup float4 shared_v[4][32];

    if (has_rel && sg == 0u) {
        ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
        ulong rsc_base = ulong(h) * ulong(d_rel);
        float r_sq = 0.0f;
        for (uint rc = lane; rc < d_rel; rc += 32u) {
            float rv = r_queries[r_base + ulong(rc)];
            if (has_r_scale) {
                rv *= r_scale[rsc_base + ulong(rc)];
            }
            shared_r[rc] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        float r_fac = tau * INK2_LOG2E;
        if (has_r_clip) {
            float r_norm_sq = simd_sum(r_sq);
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
        }
        for (uint rc = lane; rc < d_rel; rc += 32u) {
            shared_r[rc] *= r_fac;
        }
    }

    ulong q_base = ulong(qi) * q_dim + ulong(h) * 128ul;
    float4 val = reinterpret_cast<device const float4*>(q + q_base)[lane];
    if (has_q_scale) {
        val *= reinterpret_cast<device const float4*>(q_scale + ulong(h) * 128ul)[lane];
    }
    float q_fac = tau * (INK2_INV_SQRT_128 * INK2_LOG2E);
    if (has_q_clip) {
        float q_norm_sq = simd_sum(dot(val, val));
        q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
    }
    float4 qv[1] = { val * q_fac };
    float4 vacc[1] = { float4(0.0f) };
    float m[1] = { -INFINITY };
    float d[1] = { 0.0f };

    if (has_rel) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;

    for (uint blk = sg * 32u; blk < visible; blk += 128u) {
        const uint count = min(32u, visible - blk);
        const uint kp0 = k_start + blk;
        float rb[1] = { 0.0f };
        if (has_rel && lane < count) {
            uint dist_t = pos - (kp0 + lane);
            if (dist_t < p.rel_extent) {
                ulong rel_col = ulong(dist_t);
                for (uint rc = 0u; rc < d_rel; ++rc) {
                    rb[0] = fma(shared_r[rc], rel_proj[ulong(rc) * rel_stride + rel_col], rb[0]);
                }
            }
        }
        uint consumed = 0u;
        while (consumed < count) {
            const uint kp = kp0 + consumed;
            const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
            const uint span_len = min(count - consumed, page_size - in_page);
            if (page_idx < pp.max_pages) {
                const uint slot_id = page_table[page_idx];
                const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
                const ulong elem_off = ulong(in_page) * kv_dim + kvh_off;
                device const ushort4* kh4 =
                    reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.k_offset) + elem_off * 2ul) + lane;
                device const ushort4* vh4 =
                    reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.v_offset) + elem_off * 2ul) + lane;
                ink2_gqa_split_consume_paged_span<1u>(
                    kh4, vh4, stride4, consumed, span_len, has_rel, qv, rb, vacc, m, d
                );
            }
            consumed += span_len;
        }
    }

    shared_v[sg][lane] = vacc[0];
    if (lane == 0u) {
        shared_m[sg] = m[0];
        shared_d[sg] = d[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool has_sinks = (p.flags & INK2_ATTN_FLAG_SINKS) != 0u;
        const float sink_m = has_sinks
            ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2_LOG2E)
            : -INFINITY;
        float m_max = max(sink_m, max(max(shared_m[0], shared_m[1]), max(shared_m[2], shared_m[3])));
        float denom = (has_sinks && m_max > -INFINITY) ? exp2(sink_m - m_max) : 0.0f;
        float4 v_sum = float4(0.0f);
        if (m_max > -INFINITY) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                float ms = shared_m[s];
                if (ms > -INFINITY) {
                    float sc = exp2(ms - m_max);
                    denom = fma(shared_d[s], sc, denom);
                    v_sum = fma(shared_v[s][lane], float4(sc), v_sum);
                }
            }
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float4 out_val = v_sum * inv_denom;
        ulong out_base = ulong(qi) * q_dim + ulong(h) * 128ul;
        if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
            float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
            out_val *= float4(
                ink2_sigmoid_f32(g4.x),
                ink2_sigmoid_f32(g4.y),
                ink2_sigmoid_f32(g4.z),
                ink2_sigmoid_f32(g4.w)
            );
        }
        reinterpret_cast<device float4*>(out + out_base)[lane] = out_val;
    }
}

kernel void attn_relpos_paged_bf16_kv_gqa_split_b8(device const float* q [[buffer(0)]],
                                                   device const uchar* pool [[buffer(1)]],
                                                   device const float* r_queries [[buffer(2)]],
                                                   device const float* rel_proj [[buffer(3)]],
                                                   device const float* q_scale [[buffer(4)]],
                                                   device const float* r_scale [[buffer(5)]],
                                                   device const float* sinks [[buffer(6)]],
                                                   device const float* attn_gate [[buffer(7)]],
                                                   device float* partial_v [[buffer(8)]],
                                                   device float* partial_ml [[buffer(9)]],
                                                   device float* out [[buffer(10)]],
                                                   device const uint* page_table0 [[buffer(11)]],
                                                   device const uint* page_table1 [[buffer(12)]],
                                                   device const uint* page_table2 [[buffer(13)]],
                                                   device const uint* page_table3 [[buffer(14)]],
                                                   device const uint* page_table4 [[buffer(15)]],
                                                   device const uint* page_table5 [[buffer(16)]],
                                                   device const uint* page_table6 [[buffer(17)]],
                                                   device const uint* page_table7 [[buffer(18)]],
                                                   constant RelPosPagedAttnBatchedParams& bp [[buffer(19)]],
                                                   constant uint4* lane_meta [[buffer(20)]],
                                                   constant uint* lane_max_pages [[buffer(21)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    RelPosPagedAttnParams pp = bp.paged;
    const uint splits = pp.base.pad0;
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    const uint lane_idx = group.y / bp.max_lane_rows;
    const uint local_qi = group.y % bp.max_lane_rows;
    if (kvh >= pp.base.num_kv_heads || lane_idx >= bp.num_lanes || pp.base.head_dim != 128u) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    if (local_qi >= lane_rows) {
        return;
    }
    pp.base.num_queries = lane_rows;
    pp.base.start_pos = meta.z;
    pp.base.window_size = meta.w;
    pp.max_pages = lane_max_pages[lane_idx];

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
    device float* out_l = out + ulong(row_off) * q_dim;

    threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];
    const uint n_rep = pp.base.num_q_heads / pp.base.num_kv_heads;
    if (n_rep == 3u) {
        ink2_gqa_split_paged_body<3u>(
            q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, pp, kvh, split, local_qi, lane, shared_r
        );
    } else if (n_rep == 4u) {
        ink2_gqa_split_paged_body<4u>(
            q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, pp, kvh, split, local_qi, lane, shared_r
        );
    } else if (n_rep == 2u) {
        ink2_gqa_split_paged_body<2u>(
            q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, pp, kvh, split, local_qi, lane, shared_r
        );
    } else if (n_rep == 1u) {
        ink2_gqa_split_paged_body<1u>(
            q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
            sk_l, gt_l, pv_l, pml_l, out_l, pp, kvh, split, local_qi, lane, shared_r
        );
    }
}

// ---------------------------------------------------------------------------
// 9. Causal Tree ShortConv, Session Ring Compaction, Batched Loop Controllers,
//    and Format-Parameterized (`Fp32`, `Bf16`, `Int8`) Paged RelPos Attention
// ---------------------------------------------------------------------------

struct ShortConvTreeBatchedParams {
    uint channels;
    uint kernel_size;
    uint num_heads;
    uint has_dyn;
    uint plain_scale;
    uint add_residual;
    uint num_lanes;
    uint max_rows_stride;
};

// Multi-lane (`1..=8`) causal tree `ShortConv` (`kernel_size <= 4`) + fused ring update
// + optional dynamic taps + optional residual add.
// `tree_slots[lane_idx * p.max_rows_stride + b]` holds `(slot_lag1, slot_lag2, slot_lag3, dst_slot)`
// where `0xFFFFFFFFu` indicates zero padding before position `0`.
kernel void shortconv_tree_batched_f32(device const float* x [[buffer(0)]],
                                       device const float* static_w [[buffer(1)]],
                                       device const float* dyn_taps [[buffer(2)]],
                                       device const float* residual [[buffer(3)]],
                                       device float* out [[buffer(4)]],
                                       device float* ring0 [[buffer(5)]],
                                       device float* ring1 [[buffer(6)]],
                                       device float* ring2 [[buffer(7)]],
                                       device float* ring3 [[buffer(8)]],
                                       device float* ring4 [[buffer(9)]],
                                       device float* ring5 [[buffer(10)]],
                                       device float* ring6 [[buffer(11)]],
                                       device float* ring7 [[buffer(12)]],
                                       device const uint4* tree_slots [[buffer(13)]],
                                       constant ShortConvTreeBatchedParams& p [[buffer(14)]],
                                       constant uint4* lane_meta [[buffer(15)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint ch = group.x * 256u + tid;
    uint lane_idx = group.y;
    if (ch >= p.channels || lane_idx >= p.num_lanes) {
        return;
    }
    uint4 meta = lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    if (rows == 0u) {
        return;
    }

    device float* ring = ring0;
    switch (lane_idx) {
        case 1u: ring = ring1; break;
        case 2u: ring = ring2; break;
        case 3u: ring = ring3; break;
        case 4u: ring = ring4; break;
        case 5u: ring = ring5; break;
        case 6u: ring = ring6; break;
        case 7u: ring = ring7; break;
        default: break;
    }

    uint c = p.channels;
    uint k = p.kernel_size;
    uint max_rows = p.max_rows_stride;
    device const float* sw = static_w + ulong(ch) * ulong(k);
    uint head_dim = (p.has_dyn != 0u) ? (c / p.num_heads) : c;
    uint hd_idx = (p.has_dyn != 0u) ? (ch / head_dim) : 0u;
    float norm_scale = (p.plain_scale == 0u)
        ? rsqrt(float((p.has_dyn != 0u) ? (2u * k + 1u) : (k + 1u)))
        : 1.0f;
    device const uint4* lslots = tree_slots + ulong(lane_idx) * ulong(max_rows);

    if (k == 4u) {
        float sw0 = sw[3u];
        float sw1 = sw[2u];
        float sw2 = sw[1u];
        float sw3 = sw[0u];
        for (uint b = 0u; b < rows; ++b) {
            ulong idx = ulong(row_off + b) * ulong(c) + ulong(ch);
            float cur = x[idx];
            uint4 sl = lslots[b];
            float prev1 = (sl.x != 0xFFFFFFFFu) ? ring[ulong(sl.x) * ulong(c) + ulong(ch)] : 0.0f;
            float prev2 = (sl.y != 0xFFFFFFFFu) ? ring[ulong(sl.y) * ulong(c) + ulong(ch)] : 0.0f;
            float prev3 = (sl.z != 0xFFFFFFFFu) ? ring[ulong(sl.z) * ulong(c) + ulong(ch)] : 0.0f;
            float w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
            if (p.has_dyn != 0u) {
                device const float* dt =
                    dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * 4ul;
                w0 += dt[0u];
                w1 += dt[1u];
                w2 += dt[2u];
                w3 += dt[3u];
            }
            float acc = fma(cur, w0, fma(prev1, w1, fma(prev2, w2, prev3 * w3)));
            float val = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
            if (p.add_residual != 0u) {
                val += residual[idx];
            }
            out[idx] = val;
            ring[ulong(sl.w) * ulong(c) + ulong(ch)] = cur;
        }
        return;
    }

    for (uint b = 0u; b < rows; ++b) {
        ulong idx = ulong(row_off + b) * ulong(c) + ulong(ch);
        float cur = x[idx];
        uint4 sl = lslots[b];
        float samples[4] = {
            cur,
            (sl.x != 0xFFFFFFFFu) ? ring[ulong(sl.x) * ulong(c) + ulong(ch)] : 0.0f,
            (sl.y != 0xFFFFFFFFu) ? ring[ulong(sl.y) * ulong(c) + ulong(ch)] : 0.0f,
            (sl.z != 0xFFFFFFFFu) ? ring[ulong(sl.z) * ulong(c) + ulong(ch)] : 0.0f,
        };
        device const float* dt = (p.has_dyn != 0u)
            ? (dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k))
            : nullptr;
        float acc = 0.0f;
        for (uint lag = 0u; lag < min(k, 4u); ++lag) {
            float w_tap = sw[k - 1u - lag] + ((p.has_dyn != 0u) ? dt[lag] : 0.0f);
            acc = fma(samples[lag], w_tap, acc);
        }
        float val = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
        if (p.add_residual != 0u) {
            val += residual[idx];
        }
        out[idx] = val;
        ring[ulong(sl.w) * ulong(c) + ulong(ch)] = cur;
    }
}

struct ShortConvTreeCompactParams {
    uint kv_rings;
    uint kv_channels;
    uint d_rings;
    uint d_channels;
    uint ring_slots;
    uint base_step;
    uint accepted_count;
    uint d_section_offset_floats;
};

// Single-dispatch compaction of accepted tree rows `base_step + accepted_rows[i] -> base_step + i`
// across all `kv_rings + d_rings` `ShortConv` rings of a session's contiguous `sconv_arena`.
kernel void shortconv_compact_tree_f32(device float* arena [[buffer(0)]],
                                       constant ShortConvTreeCompactParams& p [[buffer(1)]],
                                       constant uint* accepted_rows [[buffer(2)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint ring_idx = group.y;
    uint total_rings = p.kv_rings + p.d_rings;
    if (ring_idx >= total_rings || p.accepted_count <= 1u) {
        return;
    }
    bool is_kv = (ring_idx < p.kv_rings);
    uint channels = is_kv ? p.kv_channels : p.d_channels;
    uint ch = group.x * 256u + tid;
    if (ch >= channels) {
        return;
    }
    ulong ring_base = is_kv
        ? (ulong(ring_idx) * ulong(p.ring_slots) * ulong(p.kv_channels))
        : (ulong(p.d_section_offset_floats)
           + ulong(ring_idx - p.kv_rings) * ulong(p.ring_slots) * ulong(p.d_channels));
    device float* ring = arena + ring_base;

    uint count = min(p.accepted_count, 32u);
    float vals[32];
    for (uint i = 1u; i < count; ++i) {
        uint src_slot = (p.base_step + accepted_rows[i]) % p.ring_slots;
        vals[i] = ring[ulong(src_slot) * ulong(channels) + ulong(ch)];
    }
    for (uint i = 1u; i < count; ++i) {
        uint dst_slot = (p.base_step + i) % p.ring_slots;
        ring[ulong(dst_slot) * ulong(channels) + ulong(ch)] = vals[i];
    }
}

struct LoopRmsConcatBatchedParams {
    uint rows;
    uint hidden_size;
    uint gates;
    uint shared_cur;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Batched (`gates = 1..=4`) `[rms_no_gamma(cur), rms_no_gamma(msg_g)] -> out[gates, rows, 2 * D]`.
// - `shared_cur == 1`: `grid = (rows, 1)` computes `inv_rms(cur)` once and emits all `gates` rows.
// - `shared_cur == 2`: `grid = (rows, gates)` reads shared `cur[rows, D]` across `g = 0..gates` in parallel.
// - `shared_cur == 0`: `grid = (rows, gates)` reads per-gate `cur[gates, rows, D]`.
template <typename OutT>
inline void loop_rms_concat_batched_impl(device const float* cur,
                                         device const float* msg,
                                         device OutT* out,
                                         constant LoopRmsConcatBatchedParams& p,
                                         threadgroup float* sh_c,
                                         threadgroup float* sh_m,
                                         uint2 group,
                                         uint tid,
                                         uint2 tg_size) {
    uint row = group.x;
    if (row >= p.rows) {
        return;
    }
    uint threads = tg_size.x;
    uint d = p.hidden_size;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;
    bool vec4_ok = ((d & 3u) == 0u);
    uint d4 = d >> 2u;

    if (p.shared_cur == 1u) {
        device const float* c_row = cur + ulong(row) * ulong(d);
        float c_sq = 0.0f;
        float m_sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint g_cnt = min(p.gates, 4u);

        if (vec4_ok && d4 <= 3u * threads) {
            device const float4* c4 = reinterpret_cast<device const float4*>(c_row);
            float4 c_reg[3];
            float4 m_reg[4][3];
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint i4 = tid + u * threads;
                if (i4 < d4) {
                    const float4 cv = c4[i4];
                    c_reg[u] = cv;
                    c_sq += dot(cv, cv);
                    for (uint g = 0u; g < g_cnt; ++g) {
                        device const float4* m4 = reinterpret_cast<device const float4*>(
                            msg + (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d)
                        );
                        const float4 mv = m4[i4];
                        m_reg[g][u] = mv;
                        m_sq[g] += dot(mv, mv);
                    }
                }
            }
            float cp = simd_sum(c_sq);
            if (lane == 0u) {
                sh_c[sg] = cp;
            }
            for (uint g = 0u; g < g_cnt; ++g) {
                float mp = simd_sum(m_sq[g]);
                if (lane == 0u) {
                    sh_m[g * 32u + sg] = mp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float ct = simd_sum(lane < num_sg ? sh_c[lane] : 0.0f);
                if (lane == 0u) {
                    sh_c[0] = rsqrt(ct / float(d) + p.eps);
                }
                for (uint g = 0u; g < g_cnt; ++g) {
                    float mt = simd_sum(lane < num_sg ? sh_m[g * 32u + lane] : 0.0f);
                    if (lane == 0u) {
                        sh_m[g * 32u] = rsqrt(mt / float(d) + p.eps);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float c_sc = sh_c[0];
            const float m_sc[4] = {sh_m[0], sh_m[32], sh_m[64], sh_m[96]};
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint i4 = tid + u * threads;
                if (i4 < d4) {
                    const float4 cs = clamp(c_reg[u] * c_sc, float4(-65504.0f), float4(65504.0f));
                    for (uint g = 0u; g < g_cnt; ++g) {
                        device OutT* dst = out + (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(2u * d);
                        const float4 ms = clamp(m_reg[g][u] * m_sc[g], float4(-65504.0f), float4(65504.0f));
                        if constexpr (metal::is_same_v<OutT, half>) {
                            reinterpret_cast<device half4*>(dst)[i4] = half4(cs);
                            reinterpret_cast<device half4*>(dst + d)[i4] = half4(ms);
                        } else {
                            reinterpret_cast<device float4*>(dst)[i4] = cs;
                            reinterpret_cast<device float4*>(dst + d)[i4] = ms;
                        }
                    }
                }
            }
            return;
        }
        if (vec4_ok) {
            device const float4* c4 = reinterpret_cast<device const float4*>(c_row);
            for (uint i4 = tid; i4 < d4; i4 += threads) {
                float4 cv = c4[i4];
                c_sq += dot(cv, cv);
                for (uint g = 0u; g < g_cnt; ++g) {
                    device const float4* m4 = reinterpret_cast<device const float4*>(
                        msg + (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d)
                    );
                    float4 mv = m4[i4];
                    m_sq[g] += dot(mv, mv);
                }
            }
        } else {
            for (uint i = tid; i < d; i += threads) {
                float cv = c_row[i];
                c_sq = fma(cv, cv, c_sq);
                for (uint g = 0u; g < g_cnt; ++g) {
                    float mv = msg[(ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d) + ulong(i)];
                    m_sq[g] = fma(mv, mv, m_sq[g]);
                }
            }
        }

        float cp = simd_sum(c_sq);
        if (lane == 0u) {
            sh_c[sg] = cp;
        }
        for (uint g = 0u; g < g_cnt; ++g) {
            float mp = simd_sum(m_sq[g]);
            if (lane == 0u) {
                sh_m[g * 32u + sg] = mp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float ct = simd_sum(lane < num_sg ? sh_c[lane] : 0.0f);
            if (lane == 0u) {
                sh_c[0] = rsqrt(ct / float(d) + p.eps);
            }
            for (uint g = 0u; g < g_cnt; ++g) {
                float mt = simd_sum(lane < num_sg ? sh_m[g * 32u + lane] : 0.0f);
                if (lane == 0u) {
                    sh_m[g * 32u] = rsqrt(mt / float(d) + p.eps);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c_sc = sh_c[0];
        float m_sc[4] = {sh_m[0], sh_m[32], sh_m[64], sh_m[96]};
        for (uint i = tid; i < d; i += threads) {
            float cs = c_row[i] * c_sc;
            for (uint g = 0u; g < g_cnt; ++g) {
                device const float* mr = msg + (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d);
                device OutT* dst = out + (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(2u * d);
                float ms = mr[i] * m_sc[g];
                dst[i] = OutT(clamp(cs, -65504.0f, 65504.0f));
                dst[d + i] = OutT(clamp(ms, -65504.0f, 65504.0f));
            }
        }
        return;
    }

    uint g = group.y;
    if (g >= p.gates) {
        return;
    }
    threadgroup float* shared_cur_sq = sh_c;
    threadgroup float* shared_msg_sq = sh_m;
    ulong m_off = (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d);
    ulong c_off = (p.shared_cur == 2u) ? (ulong(row) * ulong(d)) : m_off;
    device const float* c_row = cur + c_off;
    device const float* m_row = msg + m_off;
    device OutT* dst = out + (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(2u * d);

    float c_sq = 0.0f;
    float m_sq = 0.0f;
    if (vec4_ok && d4 <= 3u * threads) {
        device const float4* c4 = reinterpret_cast<device const float4*>(c_row);
        device const float4* m4 = reinterpret_cast<device const float4*>(m_row);
        float4 c_reg[3];
        float4 m_reg[3];
        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            const uint i4 = tid + u * threads;
            if (i4 < d4) {
                const float4 cv = c4[i4];
                const float4 mv = m4[i4];
                c_reg[u] = cv;
                m_reg[u] = mv;
                c_sq += dot(cv, cv);
                m_sq += dot(mv, mv);
            }
        }
        float cp = simd_sum(c_sq);
        float mp = simd_sum(m_sq);
        if (lane == 0u) {
            shared_cur_sq[sg] = cp;
            shared_msg_sq[sg] = mp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ct = simd_sum(lane < num_sg ? shared_cur_sq[lane] : 0.0f);
        float mt = simd_sum(lane < num_sg ? shared_msg_sq[lane] : 0.0f);
        if (sg == 0u && lane == 0u) {
            shared_cur_sq[0] = rsqrt(ct / float(d) + p.eps);
            shared_msg_sq[0] = rsqrt(mt / float(d) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float c_sc = shared_cur_sq[0];
        const float m_sc = shared_msg_sq[0];
        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            const uint i4 = tid + u * threads;
            if (i4 < d4) {
                const float4 cs = c_reg[u] * c_sc;
                const float4 ms = m_reg[u] * m_sc;
                if constexpr (metal::is_same_v<OutT, half>) {
                    reinterpret_cast<device half4*>(dst)[i4] =
                        half4(clamp(cs, float4(-65504.0f), float4(65504.0f)));
                    reinterpret_cast<device half4*>(dst + d)[i4] =
                        half4(clamp(ms, float4(-65504.0f), float4(65504.0f)));
                } else {
                    reinterpret_cast<device float4*>(dst)[i4] = cs;
                    reinterpret_cast<device float4*>(dst + d)[i4] = ms;
                }
            }
        }
        return;
    }
    if (vec4_ok) {
        device const float4* c4 = reinterpret_cast<device const float4*>(c_row);
        device const float4* m4 = reinterpret_cast<device const float4*>(m_row);
        for (uint i4 = tid; i4 < d4; i4 += threads) {
            float4 cv = c4[i4];
            float4 mv = m4[i4];
            c_sq += dot(cv, cv);
            m_sq += dot(mv, mv);
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            float cv = c_row[i];
            float mv = m_row[i];
            c_sq = fma(cv, cv, c_sq);
            m_sq = fma(mv, mv, m_sq);
        }
    }
    float cp = simd_sum(c_sq);
    float mp = simd_sum(m_sq);
    if (lane == 0u) {
        shared_cur_sq[sg] = cp;
        shared_msg_sq[sg] = mp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ct = simd_sum(lane < num_sg ? shared_cur_sq[lane] : 0.0f);
    float mt = simd_sum(lane < num_sg ? shared_msg_sq[lane] : 0.0f);
    if (sg == 0u && lane == 0u) {
        shared_cur_sq[0] = rsqrt(ct / float(d) + p.eps);
        shared_msg_sq[0] = rsqrt(mt / float(d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_sc = shared_cur_sq[0];
    float m_sc = shared_msg_sq[0];
    if ((d & 3u) == 0u) {
        uint d4 = d >> 2u;
        device const float4* c4 = reinterpret_cast<device const float4*>(c_row);
        device const float4* m4 = reinterpret_cast<device const float4*>(m_row);
        if constexpr (is_same_v<OutT, half>) {
            device half4* dst_c4 = reinterpret_cast<device half4*>(dst);
            device half4* dst_m4 = reinterpret_cast<device half4*>(dst + d);
            for (uint i4 = tid; i4 < d4; i4 += threads) {
                dst_c4[i4] = half4(c4[i4] * c_sc);
                dst_m4[i4] = half4(m4[i4] * m_sc);
            }
        } else {
            device float4* dst_c4 = reinterpret_cast<device float4*>(dst);
            device float4* dst_m4 = reinterpret_cast<device float4*>(dst + d);
            for (uint i4 = tid; i4 < d4; i4 += threads) {
                dst_c4[i4] = c4[i4] * c_sc;
                dst_m4[i4] = m4[i4] * m_sc;
            }
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            dst[i] = OutT(c_row[i] * c_sc);
            dst[d + i] = OutT(m_row[i] * m_sc);
        }
    }
}

kernel void loop_rms_concat_batched_f32(device const float* cur [[buffer(0)]],
                                        device const float* msg [[buffer(1)]],
                                        device float* out [[buffer(2)]],
                                        constant LoopRmsConcatBatchedParams& p [[buffer(3)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint2 tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh_c[32];
    threadgroup float sh_m[4u * 32u];
    loop_rms_concat_batched_impl<float>(cur, msg, out, p, sh_c, sh_m, group, tid, tg_size);
}

kernel void loop_rms_concat_batched_f16(device const float* cur [[buffer(0)]],
                                        device const float* msg [[buffer(1)]],
                                        device half* out [[buffer(2)]],
                                        constant LoopRmsConcatBatchedParams& p [[buffer(3)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint2 tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh_c[32];
    threadgroup float sh_m[4u * 32u];
    loop_rms_concat_batched_impl<half>(cur, msg, out, p, sh_c, sh_m, group, tid, tg_size);
}

// Batched (`grid.z = 0..gates`) dense BF16 `down` projection (`rows <= 16`) with exact FP32 inputs.
kernel void loop_down_bf16_batched_row_f32(device const float* x [[buffer(0)]],
                                           device const ushort* weight [[buffer(1)]],
                                           device float* out [[buffer(2)]],
                                           constant uint4& dims [[buffer(3)]], // (rows, out, in, gates)
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    uint g = group.z;
    if (g >= dims.w) {
        return;
    }
    threadgroup float shared_part[INK2_ROW_SIMDGROUPS * INK2_ROW_TILE];
    device const float* xg = x + ulong(g) * ulong(dims.x) * ulong(dims.z);
    device const ushort* wg = weight + ulong(g) * ulong(dims.y) * ulong(dims.z);
    device float* outg = out + ulong(g) * ulong(dims.x) * ulong(dims.y);
    ink2_dense_matmul_row_impl<true, false>(xg, wg, outg, dims.xyz, group.xy, tid, shared_part);
}

// High-occupancy 4-simdgroup split-K batched BF16 `down` projection reading `half`
// `concat_scratch` and writing `half` `gate_scratch` directly into `loop_controller_mix_bf16_f16a_batched_tensor*`.
kernel void loop_down_bf16_f16a_batched_row_f16out(device const half* x [[buffer(0)]],
                                                   device const ushort* weight [[buffer(1)]],
                                                   device half* out [[buffer(2)]],
                                                   constant uint4& dims [[buffer(3)]], // (rows, out, in, gates)
                                                   uint3 group [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]]) {
    uint g = group.z;
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (g >= dims.w) {
        return;
    }
    uint r0 = group.y * INK2_ROW_TILE;
    if (r0 >= rows) {
        return;
    }
    uint tile_rows = min(rows - r0, INK2_ROW_TILE);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint vec_end = in_features & ~3u;
    device const half* xg = x + ulong(g) * ulong(rows) * ulong(in_features);
    device const ushort* wg = weight + ulong(g) * ulong(out_features) * ulong(in_features);
    device half* outg = out + ulong(g) * ulong(rows) * ulong(out_features);

    threadgroup float shared_part[INK2_ROW_SIMDGROUPS * INK2_ROW_TILE];
    device const half* x_rows[INK2_ROW_TILE];
    #pragma unroll
    for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
        x_rows[tr] = xg + ulong(r0 + min(tr, tile_rows - 1u)) * ulong(in_features);
    }
    bool split_k = (out_features < 256u) && (in_features >= 256u);
    if (split_k) {
        uint n = group.x;
        if (n >= out_features) {
            return;
        }
        device const ushort* wrow = wg + ulong(n) * ulong(in_features);
        float acc[INK2_ROW_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = tid * 4u; k < vec_end; k += 512u) {
            ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
            float4 wv = as_type<float4>(uint4(wb) << 16u);
            #pragma unroll
            for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
                if (tr < tile_rows) {
                    float4 xv = float4(*reinterpret_cast<device const packed_half4*>(x_rows[tr] + ulong(k)));
                    float4 prod = xv * wv;
                    acc[tr] += (prod.x + prod.y) + (prod.z + prod.w);
                }
            }
        }
        for (uint k = vec_end + tid; k < in_features; k += 128u) {
            float wv = ink2_bf16_to_f32(wrow[k]);
            #pragma unroll
            for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
                if (tr < tile_rows) {
                    acc[tr] = fma(float(x_rows[tr][k]), wv, acc[tr]);
                }
            }
        }
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                float s_val = simd_sum(acc[tr]);
                if (lane == 0u) {
                    shared_part[tr * INK2_ROW_SIMDGROUPS + sg] = s_val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < tile_rows) {
            uint base = lane * INK2_ROW_SIMDGROUPS;
            float sum = (shared_part[base + 0u] + shared_part[base + 1u])
                      + (shared_part[base + 2u] + shared_part[base + 3u]);
            outg[ulong(r0 + lane) * ulong(out_features) + ulong(n)] = half(clamp(sum, -65504.0f, 65504.0f));
        }
        return;
    }

    uint n = group.x * INK2_ROW_SIMDGROUPS + sg;
    if (n >= out_features) {
        return;
    }
    device const ushort* wrow = wg + ulong(n) * ulong(in_features);
    float acc[INK2_ROW_TILE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 4u; k < vec_end; k += 128u) {
        ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wrow + k);
        float4 wv = as_type<float4>(uint4(wb) << 16u);
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                float4 xv = float4(*reinterpret_cast<device const packed_half4*>(x_rows[tr] + ulong(k)));
                float4 prod = xv * wv;
                acc[tr] += (prod.x + prod.y) + (prod.z + prod.w);
            }
        }
    }
    for (uint k = vec_end + lane; k < in_features; k += 32u) {
        float wv = ink2_bf16_to_f32(wrow[k]);
        #pragma unroll
        for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
            if (tr < tile_rows) {
                acc[tr] = fma(float(x_rows[tr][k]), wv, acc[tr]);
            }
        }
    }
    #pragma unroll
    for (uint tr = 0u; tr < INK2_ROW_TILE; ++tr) {
        if (tr < tile_rows) {
            float s_val = simd_sum(acc[tr]);
            if (lane == 0u) {
                outg[ulong(r0 + tr) * ulong(out_features) + ulong(n)] = half(clamp(s_val, -65504.0f, 65504.0f));
            }
        }
    }
}

// Batched (`grid.z = 0..gates`) `16 x 16 x 32` `simdgroup_matrix<float, 8, 8>` BF16 `down` projection (`rows > 16`).
kernel void loop_down_bf16_batched_f32_mma(device const float* x [[buffer(0)]],
                                           device const ushort* weight [[buffer(1)]],
                                           device float* out [[buffer(2)]],
                                           constant uint4& dims [[buffer(3)]], // (rows, out, in, gates)
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint sgi [[simdgroup_index_in_threadgroup]],
                                           uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 32u;
    constexpr uint BKP = 36u;

    uint g = group.z;
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (g >= dims.w) {
        return;
    }
    uint grid_cols = (out_features + BN - 1u) / BN;
    uint grid_rows = (rows + BM - 1u) / BM;
    if (group.x >= grid_cols || group.y >= grid_rows) {
        return;
    }
    uint rg_base = (group.y / 8u) * 8u;
    uint rg_len = min(8u, grid_rows - rg_base);
    uint local_id = (group.y - rg_base) * grid_cols + group.x;
    uint col_base = (local_id / rg_len) * BN;
    uint row_base = (rg_base + (local_id % rg_len)) * BM;
    if (col_base >= out_features || row_base >= rows) {
        return;
    }

    device const float* xg = x + ulong(g) * ulong(rows) * ulong(in_features);
    device const ushort* wg = weight + ulong(g) * ulong(out_features) * ulong(in_features);
    device float* outg = out + ulong(g) * ulong(rows) * ulong(out_features);

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float w_tile[BN * BKP];
    simdgroup_matrix<float, 8, 8> acc(0.0f);

    uint rc = tid >> 3u;
    uint k4 = (tid & 7u) * 4u;
    uint r_glob = row_base + rc;
    uint c_glob = col_base + rc;
    bool valid_r = r_glob < rows;
    bool valid_c = c_glob < out_features;
    uint sg_m = (sgi >> 1u) * 8u;
    uint sg_n = (sgi & 1u) * 8u;

    for (uint k0 = 0u; k0 < in_features; k0 += BK) {
        threadgroup float* ad = &act_tile[rc * BKP + k4];
        if (valid_r && (k0 + k4 + 3u) < in_features) {
            *reinterpret_cast<threadgroup float4*>(ad) = *reinterpret_cast<device const packed_float4*>(
                xg + ulong(r_glob) * ulong(in_features) + ulong(k0 + k4)
            );
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                ad[i] = (valid_r && ki < in_features)
                    ? xg[ulong(r_glob) * ulong(in_features) + ulong(ki)]
                    : 0.0f;
            }
        }

        threadgroup float* wd = &w_tile[rc * BKP + k4];
        if (valid_c && (k0 + k4 + 3u) < in_features) {
            ulong w_off = ulong(c_glob) * ulong(in_features) + ulong(k0 + k4);
            ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wg + w_off);
            *reinterpret_cast<threadgroup float4*>(wd) = ink2_bf16x4_to_f32x4(wb);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                wd[i] = (valid_c && ki < in_features)
                    ? ink2_bf16_to_f32(wg[ulong(c_glob) * ulong(in_features) + ulong(ki)])
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma, mb;
            simdgroup_load(ma, &act_tile[sg_m * BKP + ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mb, &w_tile[sg_n * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sub_r = row_base + sg_m;
    uint sub_c = col_base + sg_n;
    if ((sub_r + 8u) <= rows && (sub_c + 8u) <= out_features) {
        simdgroup_store(
            acc,
            outg + ulong(sub_r) * ulong(out_features) + ulong(sub_c),
            ulong(out_features),
            ulong2(0, 0),
            false
        );
    } else if (sub_r < rows && sub_c < out_features) {
        threadgroup float* stage = &w_tile[sgi * 64u];
        simdgroup_store(acc, stage, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = slid; idx < 64u; idx += 32u) {
            uint r = sub_r + (idx >> 3u);
            uint c = sub_c + (idx & 7u);
            if (r < rows && c < out_features) {
                outg[ulong(r) * ulong(out_features) + ulong(c)] = stage[idx];
            }
        }
    }
}

struct LoopControllerMixBatchedParams {
    uint rows;
    uint hidden_size;
    uint rank;
    uint gates;
    uint shared_cur;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void loop_controller_mix_bf16_batched_r1(device const float* cur [[buffer(0)]],
                                                device const float* msg [[buffer(1)]],
                                                device const float* gate [[buffer(2)]],
                                                device const ushort* w_forget [[buffer(3)]],
                                                device const ushort* w_gain [[buffer(4)]],
                                                device float* out [[buffer(5)]],
                                                constant LoopControllerMixBatchedParams& p [[buffer(6)]],
                                                uint3 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    uint g = group.z;
    if (g >= p.gates) {
        return;
    }
    threadgroup float shared_gate[INK2_MAX_CTRL_RANK];
    uint r_len = p.rank;
    device const float* gate_g = gate + ulong(g) * ulong(r_len);
    for (uint r = tid; r < r_len; r += 128u) {
        shared_gate[r] = gate_g[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = tid & 7u;
    uint col = group.x * 16u + (tid >> 3u);
    if (col >= p.hidden_size) {
        return;
    }

    ulong w_base = (ulong(g) * ulong(p.hidden_size) + ulong(col)) * ulong(r_len);
    device const ushort* wf_row = w_forget + w_base;
    device const ushort* wg_row = w_gain + w_base;
    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (uint r = sub * 8u; r < r_len; r += 64u) {
        float4 g0 = *reinterpret_cast<const threadgroup float4*>(shared_gate + r);
        float4 g1 = *reinterpret_cast<const threadgroup float4*>(shared_gate + r + 4u);
        ushort4 wf0 = *reinterpret_cast<device const packed_ushort4*>(wf_row + r);
        ushort4 wf1 = *reinterpret_cast<device const packed_ushort4*>(wf_row + r + 4u);
        ushort4 wg0 = *reinterpret_cast<device const packed_ushort4*>(wg_row + r);
        ushort4 wg1 = *reinterpret_cast<device const packed_ushort4*>(wg_row + r + 4u);
        f_acc += dot(ink2_bf16x4_to_f32x4(wf0), g0) + dot(ink2_bf16x4_to_f32x4(wf1), g1);
        g_acc += dot(ink2_bf16x4_to_f32x4(wg0), g0) + dot(ink2_bf16x4_to_f32x4(wg1), g1);
    }
    f_acc += simd_shuffle_xor(f_acc, 4u);
    f_acc += simd_shuffle_xor(f_acc, 2u);
    f_acc += simd_shuffle_xor(f_acc, 1u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);

    if (sub == 0u) {
        float forget = ink2_tanh_f32(f_acc);
        float gain = ink2_tanh_f32(g_acc);
        ulong cur_idx = (p.shared_cur != 0u) ? ulong(col) : (ulong(g) * ulong(p.hidden_size) + ulong(col));
        ulong gm_idx = ulong(g) * ulong(p.hidden_size) + ulong(col);
        out[gm_idx] = fma(1.0f - forget, cur[cur_idx], gain * msg[gm_idx]);
    }
}

kernel void loop_controller_mix_bf16_batched_mma_r8(device const float* cur [[buffer(0)]],
                                                    device const float* msg [[buffer(1)]],
                                                    device const float* gate [[buffer(2)]],
                                                    device const ushort* w_forget [[buffer(3)]],
                                                    device const ushort* w_gain [[buffer(4)]],
                                                    device float* out [[buffer(5)]],
                                                    constant LoopControllerMixBatchedParams& p [[buffer(6)]],
                                                    uint3 group [[threadgroup_position_in_grid]],
                                                    uint tid [[thread_index_in_threadgroup]],
                                                    uint sgi [[simdgroup_index_in_threadgroup]],
                                                    uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 8u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    constexpr uint BKP = 20u;

    uint g = group.z;
    uint col_base = group.x * BN;
    uint row_base = group.y * BM;
    if (g >= p.gates || col_base >= p.hidden_size || row_base >= p.rows) {
        return;
    }

    device const float* cur_g = (p.shared_cur != 0u)
        ? cur
        : (cur + ulong(g) * ulong(p.rows) * ulong(p.hidden_size));
    device const float* msg_g = msg + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);
    device const float* gate_g = gate + ulong(g) * ulong(p.rows) * ulong(p.rank);
    device const ushort* wf_g = w_forget + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device const ushort* wg_g = w_gain + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device float* out_g = out + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float wf_tile[BN * BKP];
    alignas(16) threadgroup float wg_tile[BN * BKP];

    simdgroup_matrix<float, 8, 8> acc_f(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g(0.0f);

    uint wn = tid >> 2u;
    uint wk4 = (tid & 3u) * 4u;
    uint wcol = col_base + wn;
    bool valid_col = wcol < p.hidden_size;

    for (uint k0 = 0u; k0 < p.rank; k0 += BK) {
        uint ar = tid >> 4u;
        uint ak = tid & 15u;
        act_tile[ar * BKP + ak] = ((row_base + ar) < p.rows && (k0 + ak) < p.rank)
            ? gate_g[ulong(row_base + ar) * ulong(p.rank) + ulong(k0 + ak)]
            : 0.0f;

        threadgroup float* fd = &wf_tile[wn * BKP + wk4];
        threadgroup float* gd = &wg_tile[wn * BKP + wk4];
        if (valid_col && (k0 + wk4 + 3u) < p.rank) {
            ulong w_off = ulong(wcol) * ulong(p.rank) + ulong(k0 + wk4);
            ushort4 f_raw = *reinterpret_cast<device const packed_ushort4*>(wf_g + w_off);
            ushort4 g_raw = *reinterpret_cast<device const packed_ushort4*>(wg_g + w_off);
            *reinterpret_cast<threadgroup float4*>(fd) = ink2_bf16x4_to_f32x4(f_raw);
            *reinterpret_cast<threadgroup float4*>(gd) = ink2_bf16x4_to_f32x4(g_raw);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + wk4 + i;
                if (valid_col && ki < p.rank) {
                    ulong w_off = ulong(wcol) * ulong(p.rank) + ulong(ki);
                    fd[i] = ink2_bf16_to_f32(wf_g[w_off]);
                    gd[i] = ink2_bf16_to_f32(wg_g[w_off]);
                } else {
                    fd[i] = 0.0f;
                    gd[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma, mbf, mbg;
            simdgroup_load(ma, &act_tile[ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mbf, &wf_tile[(sgi * 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbg, &wg_tile[(sgi * 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_f, ma, mbf, acc_f);
            simdgroup_multiply_accumulate(acc_g, ma, mbg, acc_g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* f_stage = &wf_tile[sgi * 64u];
    threadgroup float* g_stage = &wg_tile[sgi * 64u];
    simdgroup_store(acc_f, f_stage, 8u, ulong2(0, 0), false);
    simdgroup_store(acc_g, g_stage, 8u, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = slid; idx < 64u; idx += 32u) {
        uint r = row_base + (idx >> 3u);
        uint c = col_base + sgi * 8u + (idx & 7u);
        if (r < p.rows && c < p.hidden_size) {
            ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(c);
            float forget = ink2_tanh_f32(f_stage[idx]);
            float gain = ink2_tanh_f32(g_stage[idx]);
            out_g[out_idx] = fma(1.0f - forget, cur_g[out_idx], gain * msg_g[out_idx]);
        }
    }
}

kernel void loop_controller_mix_bf16_batched_mma(device const float* cur [[buffer(0)]],
                                                 device const float* msg [[buffer(1)]],
                                                 device const float* gate [[buffer(2)]],
                                                 device const ushort* w_forget [[buffer(3)]],
                                                 device const ushort* w_gain [[buffer(4)]],
                                                 device float* out [[buffer(5)]],
                                                 constant LoopControllerMixBatchedParams& p [[buffer(6)]],
                                                 uint3 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint sgi [[simdgroup_index_in_threadgroup]],
                                                 uint slid [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    constexpr uint BKP = 20u;

    uint g = group.z;
    if (g >= p.gates) {
        return;
    }
    uint grid_cols = (p.hidden_size + BN - 1u) / BN;
    uint grid_rows = (p.rows + BM - 1u) / BM;
    if (group.x >= grid_cols || group.y >= grid_rows) {
        return;
    }
    uint rg_base = (group.y / 8u) * 8u;
    uint rg_len = min(8u, grid_rows - rg_base);
    uint local_id = (group.y - rg_base) * grid_cols + group.x;
    uint col_base = (local_id / rg_len) * BN;
    uint row_base = (rg_base + (local_id % rg_len)) * BM;
    if (col_base >= p.hidden_size || row_base >= p.rows) {
        return;
    }

    device const float* cur_g = (p.shared_cur != 0u)
        ? cur
        : (cur + ulong(g) * ulong(p.rows) * ulong(p.hidden_size));
    device const float* msg_g = msg + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);
    device const float* gate_g = gate + ulong(g) * ulong(p.rows) * ulong(p.rank);
    device const ushort* wf_g = w_forget + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device const ushort* wg_g = w_gain + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device float* out_g = out + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);

    alignas(16) threadgroup float act_tile[BM * BKP];
    alignas(16) threadgroup float wf_tile[BN * BKP];
    alignas(16) threadgroup float wg_tile[BN * BKP];

    simdgroup_matrix<float, 8, 8> acc_f[4];
    simdgroup_matrix<float, 8, 8> acc_g[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc_f[i] = simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint rc = tid >> 2u;
    uint k4 = (tid & 3u) * 4u;
    uint r_glob = row_base + rc;
    uint c_glob = col_base + rc;
    bool valid_r = r_glob < p.rows;
    bool valid_c = c_glob < p.hidden_size;
    uint sg_m = (sgi >> 1u) * 16u;
    uint sg_n = (sgi & 1u) * 16u;

    for (uint k0 = 0u; k0 < p.rank; k0 += BK) {
        threadgroup float* ad = &act_tile[rc * BKP + k4];
        if (valid_r && (k0 + k4 + 3u) < p.rank) {
            *reinterpret_cast<threadgroup float4*>(ad) = *reinterpret_cast<device const packed_float4*>(
                gate_g + ulong(r_glob) * ulong(p.rank) + ulong(k0 + k4)
            );
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                ad[i] = (valid_r && ki < p.rank)
                    ? gate_g[ulong(r_glob) * ulong(p.rank) + ulong(ki)]
                    : 0.0f;
            }
        }

        threadgroup float* fd = &wf_tile[rc * BKP + k4];
        threadgroup float* gd = &wg_tile[rc * BKP + k4];
        if (valid_c && (k0 + k4 + 3u) < p.rank) {
            ulong w_off = ulong(c_glob) * ulong(p.rank) + ulong(k0 + k4);
            ushort4 f_raw = *reinterpret_cast<device const packed_ushort4*>(wf_g + w_off);
            ushort4 g_raw = *reinterpret_cast<device const packed_ushort4*>(wg_g + w_off);
            *reinterpret_cast<threadgroup float4*>(fd) = ink2_bf16x4_to_f32x4(f_raw);
            *reinterpret_cast<threadgroup float4*>(gd) = ink2_bf16x4_to_f32x4(g_raw);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                uint ki = k0 + k4 + i;
                if (valid_c && ki < p.rank) {
                    ulong w_off = ulong(c_glob) * ulong(p.rank) + ulong(ki);
                    fd[i] = ink2_bf16_to_f32(wf_g[w_off]);
                    gd[i] = ink2_bf16_to_f32(wg_g[w_off]);
                } else {
                    fd[i] = 0.0f;
                    gd[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma0, ma1, mbf0, mbf1, mbg0, mbg1;
            simdgroup_load(ma0, &act_tile[(sg_m + 0u) * BKP + ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(ma1, &act_tile[(sg_m + 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mbf0, &wf_tile[(sg_n + 0u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbf1, &wf_tile[(sg_n + 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbg0, &wg_tile[(sg_n + 0u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_load(mbg1, &wg_tile[(sg_n + 8u) * BKP + ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_f[0], ma0, mbf0, acc_f[0]);
            simdgroup_multiply_accumulate(acc_f[1], ma0, mbf1, acc_f[1]);
            simdgroup_multiply_accumulate(acc_f[2], ma1, mbf0, acc_f[2]);
            simdgroup_multiply_accumulate(acc_f[3], ma1, mbf1, acc_f[3]);
            simdgroup_multiply_accumulate(acc_g[0], ma0, mbg0, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], ma0, mbg1, acc_g[1]);
            simdgroup_multiply_accumulate(acc_g[2], ma1, mbg0, acc_g[2]);
            simdgroup_multiply_accumulate(acc_g[3], ma1, mbg1, acc_g[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* f_stage = &wf_tile[sgi * 64u];
    threadgroup float* g_stage = &wg_tile[sgi * 64u];
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        uint sub_m = (sub >> 1u) * 8u;
        uint sub_n = (sub & 1u) * 8u;
        simdgroup_store(acc_f[sub], f_stage, 8u, ulong2(0, 0), false);
        simdgroup_store(acc_g[sub], g_stage, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = slid; idx < 64u; idx += 32u) {
            uint r = row_base + sg_m + sub_m + (idx >> 3u);
            uint c = col_base + sg_n + sub_n + (idx & 7u);
            if (r < p.rows && c < p.hidden_size) {
                ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(c);
                float forget = ink2_tanh_f32(f_stage[idx]);
                float gain = ink2_tanh_f32(g_stage[idx]);
                out_g[out_idx] = fma(1.0f - forget, cur_g[out_idx], gain * msg_g[out_idx]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct RmsNormBatchedParams {
    uint rows;
    uint hidden_size;
    uint gates;
    uint shared_gamma;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Batched (`grid = (rows, gates)`) RMSNorm over `x[gates, rows, D]` -> `out[gates, rows, D]`.
kernel void rmsnorm_batched_f32(device const float* x [[buffer(0)]],
                                device const float* gamma [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant RmsNormBatchedParams& p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 tg_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint g = group.y;
    if (row >= p.rows || g >= p.gates) {
        return;
    }
    uint threads = tg_size.x;
    uint d = p.hidden_size;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;
    threadgroup float sh_sq[32];

    ulong row_off = (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d);
    device const float* x_row = x + row_off;
    device const float* g_row = (p.shared_gamma != 0u) ? gamma : (gamma + ulong(g) * ulong(d));
    device float* o_row = out + row_off;

    float sq = 0.0f;
    if ((d & 3u) == 0u) {
        uint d4 = d >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        for (uint i4 = tid; i4 < d4; i4 += threads) {
            float4 v = x4[i4];
            sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            float v = x_row[i];
            sq = fma(v, v, sq);
        }
    }
    float part = simd_sum(sq);
    if (lane == 0u) {
        sh_sq[sg] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = simd_sum(lane < num_sg ? sh_sq[lane] : 0.0f);
    if (sg == 0u && lane == 0u) {
        sh_sq[0] = rsqrt(tot / float(d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sh_sq[0];
    if ((d & 3u) == 0u) {
        uint d4 = d >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const float4* g4 = reinterpret_cast<device const float4*>(g_row);
        device float4* o4 = reinterpret_cast<device float4*>(o_row);
        for (uint i4 = tid; i4 < d4; i4 += threads) {
            o4[i4] = x4[i4] * inv_rms * g4[i4];
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            o_row[i] = x_row[i] * inv_rms * g_row[i];
        }
    }
}

// Batched (`grid = (padded_rows, gates)`) RMSNorm over `x[gates, rows, D]` writing padded `half`
// `out_f16[gates, padded_rows, D]` (zero-filling `row in rows..padded_rows`) and optional `float`
// `out_f32[gates, rows, D]` (`when p.pad1 != 0`), eliminating standalone `f32_to_f16` dispatches.
kernel void rmsnorm_batched_f16_padded(device const float* x [[buffer(0)]],
                                       device const float* gamma [[buffer(1)]],
                                       device half* out_f16 [[buffer(2)]],
                                       device float* out_f32 [[buffer(3)]],
                                       constant RmsNormBatchedParams& p [[buffer(4)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint2 tg_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint g = group.y;
    uint padded_rows = p.pad0;
    if (row >= padded_rows || g >= p.gates) {
        return;
    }
    uint threads = tg_size.x;
    uint d = p.hidden_size;
    device half* h_row = out_f16 + (ulong(g) * ulong(padded_rows) + ulong(row)) * ulong(d);
    if (row >= p.rows) {
        if ((d & 3u) == 0u) {
            uint d4 = d >> 2u;
            device half4* h4 = reinterpret_cast<device half4*>(h_row);
            for (uint i4 = tid; i4 < d4; i4 += threads) {
                h4[i4] = half4(0.0h);
            }
        } else {
            for (uint i = tid; i < d; i += threads) {
                h_row[i] = half(0.0h);
            }
        }
        return;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = threads >> 5u;
    threadgroup float sh_sq[32];

    ulong row_off = (ulong(g) * ulong(p.rows) + ulong(row)) * ulong(d);
    device const float* x_row = x + row_off;
    device const float* g_row = (p.shared_gamma != 0u) ? gamma : (gamma + ulong(g) * ulong(d));

    float sq = 0.0f;
    if ((d & 3u) == 0u) {
        uint d4 = d >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        for (uint i4 = tid; i4 < d4; i4 += threads) {
            float4 v = x4[i4];
            sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            float v = x_row[i];
            sq = fma(v, v, sq);
        }
    }
    float part = simd_sum(sq);
    if (lane == 0u) {
        sh_sq[sg] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = simd_sum(lane < num_sg ? sh_sq[lane] : 0.0f);
    if (sg == 0u && lane == 0u) {
        sh_sq[0] = rsqrt(tot / float(d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sh_sq[0];
    bool emit_f32 = (p.pad1 != 0u);
    device float* o_row = out_f32 + row_off;
    if ((d & 3u) == 0u) {
        uint d4 = d >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const float4* g4 = reinterpret_cast<device const float4*>(g_row);
        device half4* h4 = reinterpret_cast<device half4*>(h_row);
        device float4* o4 = reinterpret_cast<device float4*>(o_row);
        for (uint i4 = tid; i4 < d4; i4 += threads) {
            float4 v = x4[i4] * inv_rms * g4[i4];
            h4[i4] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
            if (emit_f32) {
                o4[i4] = v;
            }
        }
    } else {
        for (uint i = tid; i < d; i += threads) {
            float v = x_row[i] * inv_rms * g_row[i];
            h_row[i] = half(clamp(v, -65504.0f, 65504.0f));
            if (emit_f32) {
                o_row[i] = v;
            }
        }
    }
}

struct KvPrepPagedFmtBatchedParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint num_kv_heads;
    uint head_dim;
    uint num_lanes;
    uint max_lane_rows;
    float k_clip_threshold;
    float v_rms_eps;
    uint pad0;
};

constant uint RELPOS_KV_FMT_FP32 = 0u;
constant uint RELPOS_KV_FMT_BF16 = 1u;
constant uint RELPOS_KV_FMT_INT8 = 2u;

template <uint FMT>
INK2_INLINE void relpos_kv_prep_paged_batched_impl(device const float* k_in,
                                                   device const float* v_in,
                                                   device uchar* pool,
                                                   device const uint* page_table0,
                                                   device const uint* page_table1,
                                                   device const uint* page_table2,
                                                   device const uint* page_table3,
                                                   device const uint* page_table4,
                                                   device const uint* page_table5,
                                                   device const uint* page_table6,
                                                   device const uint* page_table7,
                                                   constant KvPrepPagedFmtBatchedParams& p,
                                                   constant uint4* lane_meta,
                                                   uint2 group,
                                                   uint lane) {
    const uint kh = group.x;
    const uint lane_idx = group.y / p.max_lane_rows;
    const uint b = group.y % p.max_lane_rows;
    if (kh >= p.num_kv_heads || lane_idx >= p.num_lanes) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint rows = meta.y;
    const uint start_pos = meta.z;
    const uint max_pages = meta.w;
    if (b >= rows) {
        return;
    }

    const uint abs_pos = start_pos + b;
    const uint page_idx = (p.page_size == 32u) ? (abs_pos >> 5u) : (abs_pos / p.page_size);
    const uint in_page = (p.page_size == 32u) ? (abs_pos & 31u) : (abs_pos % p.page_size);
    if (page_idx >= max_pages) {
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

    const uint hd = p.head_dim;
    const uint kv_dim = p.num_kv_heads * hd;
    const ulong src_base = ulong(row_off + b) * ulong(kv_dim) + ulong(kh) * ulong(hd);

    const uint slot_id = pt[page_idx];
    const ulong slot_base = ulong(slot_id) * p.slot_bytes;
    const ulong elem_off = ulong(in_page) * ulong(kv_dim) + ulong(kh) * ulong(hd);

    if ((hd & 3u) == 0u && hd <= 256u && ((p.slot_bytes | ulong(p.k_offset) | ulong(p.v_offset)) & 15ul) == 0ul) {
        const uint hd4 = hd >> 2u;
        device const float4* src_k4 = reinterpret_cast<device const float4*>(k_in + src_base);
        device const float4* src_v4 = reinterpret_cast<device const float4*>(v_in + src_base);
        float4 kv_reg[2];
        float4 vv_reg[2];
        float k_sq = 0.0f;
        float v_sq = 0.0f;
        uint c = 0u;
        for (uint j4 = lane; j4 < hd4; j4 += 32u, ++c) {
            float4 kv4 = src_k4[j4];
            float4 vv4 = src_v4[j4];
            kv_reg[c] = kv4;
            vv_reg[c] = vv4;
            k_sq = fma(kv4.w, kv4.w, fma(kv4.z, kv4.z, fma(kv4.y, kv4.y, fma(kv4.x, kv4.x, k_sq))));
            v_sq = fma(vv4.w, vv4.w, fma(vv4.z, vv4.z, fma(vv4.y, vv4.y, fma(vv4.x, vv4.x, v_sq))));
        }
        const float k_factor = min(1.0f, p.k_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
        const float v_factor = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);

        if constexpr (FMT == RELPOS_KV_FMT_FP32) {
            device float4* dst_k4 = reinterpret_cast<device float4*>(pool + slot_base + ulong(p.k_offset)) + (elem_off >> 2u);
            device float4* dst_v4 = reinterpret_cast<device float4*>(pool + slot_base + ulong(p.v_offset)) + (elem_off >> 2u);
            c = 0u;
            for (uint j4 = lane; j4 < hd4; j4 += 32u, ++c) {
                dst_k4[j4] = kv_reg[c] * k_factor;
                dst_v4[j4] = vv_reg[c] * v_factor;
            }
        } else if constexpr (FMT == RELPOS_KV_FMT_INT8) {
            float k_amax = 0.0f;
            float v_amax = 0.0f;
            c = 0u;
            for (uint j4 = lane; j4 < hd4; j4 += 32u, ++c) {
                float4 kv4 = kv_reg[c] * k_factor;
                float4 vv4 = vv_reg[c] * v_factor;
                kv_reg[c] = kv4;
                vv_reg[c] = vv4;
                float4 ka = fabs(kv4);
                float4 va = fabs(vv4);
                k_amax = max(k_amax, max(max(ka.x, ka.y), max(ka.z, ka.w)));
                v_amax = max(v_amax, max(max(va.x, va.y), max(va.z, va.w)));
            }
            const float k_sc = max(simd_max(k_amax), 1.0e-8f) / 127.0f;
            const float v_sc = max(simd_max(v_amax), 1.0e-8f) / 127.0f;
            const float inv_k_sc = 1.0f / k_sc;
            const float inv_v_sc = 1.0f / v_sc;
            if (lane == 0u) {
                const ulong sc_idx = ulong(in_page * p.num_kv_heads + kh) * 4ul;
                *reinterpret_cast<device float*>(pool + slot_base + ulong(p.k_scale_offset) + sc_idx) = k_sc;
                *reinterpret_cast<device float*>(pool + slot_base + ulong(p.v_scale_offset) + sc_idx) = v_sc;
            }
            device char4* dst_k4 = reinterpret_cast<device char4*>(pool + slot_base + ulong(p.k_offset)) + (elem_off >> 2u);
            device char4* dst_v4 = reinterpret_cast<device char4*>(pool + slot_base + ulong(p.v_offset)) + (elem_off >> 2u);
            c = 0u;
            for (uint j4 = lane; j4 < hd4; j4 += 32u, ++c) {
                float4 kq = clamp(rint(kv_reg[c] * inv_k_sc), -127.0f, 127.0f);
                float4 vq = clamp(rint(vv_reg[c] * inv_v_sc), -127.0f, 127.0f);
                dst_k4[j4] = char4(char(kq.x), char(kq.y), char(kq.z), char(kq.w));
                dst_v4[j4] = char4(char(vq.x), char(vq.y), char(vq.z), char(vq.w));
            }
        }
        return;
    }

    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (uint j = lane; j < hd; j += 32u) {
        float kv = k_in[src_base + ulong(j)];
        float vv = v_in[src_base + ulong(j)];
        k_sq = fma(kv, kv, k_sq);
        v_sq = fma(vv, vv, v_sq);
    }
    const float k_factor = min(1.0f, p.k_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
    const float v_factor = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);

    if constexpr (FMT == RELPOS_KV_FMT_FP32) {
        device float* dst_k = reinterpret_cast<device float*>(pool + slot_base + ulong(p.k_offset)) + elem_off;
        device float* dst_v = reinterpret_cast<device float*>(pool + slot_base + ulong(p.v_offset)) + elem_off;
        for (uint j = lane; j < hd; j += 32u) {
            dst_k[j] = k_in[src_base + ulong(j)] * k_factor;
            dst_v[j] = v_in[src_base + ulong(j)] * v_factor;
        }
    } else if constexpr (FMT == RELPOS_KV_FMT_INT8) {
        float k_vals[8];
        float v_vals[8];
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        uint s_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++s_idx) {
            float kv = k_in[src_base + ulong(j)] * k_factor;
            float vv = v_in[src_base + ulong(j)] * v_factor;
            k_vals[s_idx] = kv;
            v_vals[s_idx] = vv;
            k_amax = max(k_amax, fabs(kv));
            v_amax = max(v_amax, fabs(vv));
        }
        float k_sc = max(simd_max(k_amax), 1.0e-8f) / 127.0f;
        float v_sc = max(simd_max(v_amax), 1.0e-8f) / 127.0f;
        float inv_k_sc = 1.0f / k_sc;
        float inv_v_sc = 1.0f / v_sc;
        if (lane == 0u) {
            ulong sc_idx = ulong(in_page * p.num_kv_heads + kh) * 4ul;
            *reinterpret_cast<device float*>(pool + slot_base + ulong(p.k_scale_offset) + sc_idx) = k_sc;
            *reinterpret_cast<device float*>(pool + slot_base + ulong(p.v_scale_offset) + sc_idx) = v_sc;
        }
        device char* dst_k = reinterpret_cast<device char*>(pool + slot_base + ulong(p.k_offset)) + elem_off;
        device char* dst_v = reinterpret_cast<device char*>(pool + slot_base + ulong(p.v_offset)) + elem_off;
        s_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++s_idx) {
            dst_k[j] = char(clamp(rint(k_vals[s_idx] * inv_k_sc), -127.0f, 127.0f));
            dst_v[j] = char(clamp(rint(v_vals[s_idx] * inv_v_sc), -127.0f, 127.0f));
        }
    }
}

kernel void kv_prep_paged_batched_fp32(device const float* k_in [[buffer(0)]],
                                       device const float* v_in [[buffer(1)]],
                                       device uchar* pool [[buffer(2)]],
                                       device const uint* page_table0 [[buffer(3)]],
                                       device const uint* page_table1 [[buffer(4)]],
                                       device const uint* page_table2 [[buffer(5)]],
                                       device const uint* page_table3 [[buffer(6)]],
                                       device const uint* page_table4 [[buffer(7)]],
                                       device const uint* page_table5 [[buffer(8)]],
                                       device const uint* page_table6 [[buffer(9)]],
                                       device const uint* page_table7 [[buffer(10)]],
                                       constant KvPrepPagedFmtBatchedParams& p [[buffer(11)]],
                                       constant uint4* lane_meta [[buffer(12)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    relpos_kv_prep_paged_batched_impl<RELPOS_KV_FMT_FP32>(
        k_in, v_in, pool, page_table0, page_table1, page_table2, page_table3,
        page_table4, page_table5, page_table6, page_table7, p, lane_meta, group, lane
    );
}

kernel void kv_prep_paged_batched_int8(device const float* k_in [[buffer(0)]],
                                       device const float* v_in [[buffer(1)]],
                                       device uchar* pool [[buffer(2)]],
                                       device const uint* page_table0 [[buffer(3)]],
                                       device const uint* page_table1 [[buffer(4)]],
                                       device const uint* page_table2 [[buffer(5)]],
                                       device const uint* page_table3 [[buffer(6)]],
                                       device const uint* page_table4 [[buffer(7)]],
                                       device const uint* page_table5 [[buffer(8)]],
                                       device const uint* page_table6 [[buffer(9)]],
                                       device const uint* page_table7 [[buffer(10)]],
                                       constant KvPrepPagedFmtBatchedParams& p [[buffer(11)]],
                                       constant uint4* lane_meta [[buffer(12)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    relpos_kv_prep_paged_batched_impl<RELPOS_KV_FMT_INT8>(
        k_in, v_in, pool, page_table0, page_table1, page_table2, page_table3,
        page_table4, page_table5, page_table6, page_table7, p, lane_meta, group, lane
    );
}

struct RelPosPagedFmtAttnParams {
    RelPosAttnParams base;
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint max_pages;
};

struct RelPosPagedFmtAttnBatchedParams {
    RelPosPagedFmtAttnParams paged;
    uint num_lanes;
    uint max_lane_rows;
    uint has_tree;
    uint pad0;
};

template <uint FMT>
INK2_INLINE float relpos_paged_load_kv_elem(bool use_f32_batch,
                                            device const float* batch_ptr,
                                            device const uchar* pool,
                                            ulong slot_base,
                                            uint kv_offset,
                                            ulong elem_off,
                                            float qsc,
                                            uint j) {
    if (use_f32_batch) {
        return batch_ptr[j];
    }
    if constexpr (FMT == RELPOS_KV_FMT_FP32) {
        return (reinterpret_cast<device const float*>(pool + slot_base + ulong(kv_offset)) + elem_off)[j];
    } else {
        char qv = (reinterpret_cast<device const char*>(pool + slot_base + ulong(kv_offset)) + elem_off)[j];
        return float(qv) * qsc;
    }
}

template <uint FMT>
INK2_INLINE void relpos_paged_kv_general_impl(device const float* q,
                                              device const uchar* pool,
                                              device const uint* page_table,
                                              device const float* r_queries,
                                              device const float* rel_proj,
                                              device const float* q_scale,
                                              device const float* r_scale,
                                              device const float* sinks,
                                              device const float* attn_gate,
                                              device float* out,
                                              device const float* k_batch,
                                              device const float* v_batch,
                                              constant RelPosPagedFmtAttnParams& pp,
                                              uint2 group,
                                              uint tid,
                                              threadgroup float* shared_q,
                                              threadgroup float* shared_r,
                                              threadgroup float* shared_m,
                                              threadgroup float* shared_d,
                                              threadgroup float* shared_v) {
    const RelPosAttnParams p = pp.base;
    const uint h = group.x;
    const uint qi = group.y;
    if (h >= p.num_q_heads || qi >= p.num_queries) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint hd = p.head_dim;
    const uint d_rel = p.d_rel;
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const uint pos = p.start_pos + qi;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(hd);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(hd);

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    if (sg == 0u) {
        ulong q_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        ulong qsc_base = ulong(h) * ulong(hd);
        float q_sq = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float val = q[q_base + ulong(j)];
            if ((p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u) {
                val *= q_scale[qsc_base + ulong(j)];
            }
            shared_q[j] = val;
            q_sq = fma(val, val, q_sq);
        }
        float q_norm_sq = simd_sum(q_sq);
        float q_fac = tau;
        if ((p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        for (uint j = lane; j < hd; j += 32u) {
            shared_q[j] *= q_fac;
        }

        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && d_rel > 0u) {
            ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if ((p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_norm_sq = simd_sum(r_sq);
            float r_fac = tau;
            if ((p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u) {
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[rc] *= r_fac;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_end = pos + 1u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    const uint visible = k_end - k_start;
    const float inv_sqrt_hd = rsqrt(float(hd));

    float m_sg = -INFINITY;
    float d_sg = 0.0f;
    if (sg == 0u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
        m_sg = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)];
        d_sg = 1.0f;
    }
    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint step = sg; step < visible; step += INK2_ATTN_SIMDGROUPS) {
        const uint kp = k_start + step;
        const bool use_f32_batch = (p.pad0 != 0u) && (kp >= p.start_pos);
        ulong slot_base = 0ul;
        ulong elem_off = 0ul;
        float k_qsc = 1.0f;
        float v_qsc = 1.0f;
        device const float* kb_ptr = nullptr;
        device const float* vb_ptr = nullptr;

        if (use_f32_batch) {
            const ulong b_off = ulong(kp - p.start_pos) * kv_dim + ulong(kvh) * ulong(hd);
            kb_ptr = k_batch + b_off;
            vb_ptr = v_batch + b_off;
        } else {
            const uint page_idx = (pp.page_size == 32u) ? (kp >> 5u) : (kp / pp.page_size);
            const uint in_page = (pp.page_size == 32u) ? (kp & 31u) : (kp % pp.page_size);
            if (page_idx >= pp.max_pages) {
                continue;
            }
            const uint slot_id = page_table[page_idx];
            slot_base = ulong(slot_id) * pp.slot_bytes;
            elem_off = ulong(in_page) * kv_dim + ulong(kvh) * ulong(hd);
            if constexpr (FMT == RELPOS_KV_FMT_INT8) {
                ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                k_qsc = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
                v_qsc = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
            }
        }

        float k_fac = 1.0f;
        if (use_f32_batch || (p.flags & INK2_ATTN_FLAG_CLIP_KEYS) != 0u) {
            float k_sq = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                float kv = relpos_paged_load_kv_elem<FMT>(
                    use_f32_batch, kb_ptr, pool, slot_base, pp.k_offset, elem_off, k_qsc, j);
                k_sq = fma(kv, kv, k_sq);
            }
            k_fac = min(1.0f, p.qk_clip_threshold / (sqrt(simd_sum(k_sq)) + 1.0e-6f));
        }

        float dot_part = 0.0f;
        for (uint j = lane; j < hd; j += 32u) {
            float kv = relpos_paged_load_kv_elem<FMT>(
                use_f32_batch, kb_ptr, pool, slot_base, pp.k_offset, elem_off, k_qsc, j);
            dot_part = fma(shared_q[j], kv * k_fac, dot_part);
        }

        float rel_part = 0.0f;
        const uint dist = pos - kp;
        if ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u && dist < p.rel_extent) {
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                rel_part = fma(
                    shared_r[rc],
                    rel_proj[ulong(rc) * ulong(p.rel_extent) + ulong(dist)],
                    rel_part
                );
            }
        }

        const float score = simd_sum(dot_part * inv_sqrt_hd + rel_part);

        float v_fac = 1.0f;
        if (use_f32_batch || (p.flags & INK2_ATTN_FLAG_NORM_V) != 0u) {
            float v_sq = 0.0f;
            for (uint j = lane; j < hd; j += 32u) {
                float vv = relpos_paged_load_kv_elem<FMT>(
                    use_f32_batch, vb_ptr, pool, slot_base, pp.v_offset, elem_off, v_qsc, j);
                v_sq = fma(vv, vv, v_sq);
            }
            v_fac = rsqrt(simd_sum(v_sq) / float(hd) + p.v_rms_eps);
        }

        const float new_m = max(m_sg, score);
        const float rescale = (m_sg == -INFINITY) ? 0.0f : precise::exp(m_sg - new_m);
        const float w = (new_m == -INFINITY) ? 0.0f : precise::exp(score - new_m);
        d_sg = fma(d_sg, rescale, w);
        m_sg = new_m;

        uint slot_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
            float vv = relpos_paged_load_kv_elem<FMT>(
                use_f32_batch, vb_ptr, pool, slot_base, pp.v_offset, elem_off, v_qsc, j);
            v_acc[slot_idx] = fma(w, vv * v_fac, v_acc[slot_idx] * rescale);
        }
    }

    if (lane == 0u) {
        shared_m[sg] = m_sg;
        shared_d[sg] = d_sg;
    }
    {
        uint slot_idx = 0u;
        for (uint j = lane; j < hd; j += 32u, ++slot_idx) {
            shared_v[sg * INK2_ATTN_MAX_HD + j] = v_acc[slot_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = shared_m[0];
        for (uint s = 1u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            m_max = max(m_max, shared_m[s]);
        }
        float scales[INK2_ATTN_SIMDGROUPS];
        float denom = 0.0f;
        for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
            float sc = (shared_m[s] == -INFINITY || m_max == -INFINITY)
                ? 0.0f
                : exp2((shared_m[s] - m_max) * INK2_LOG2E);
            scales[s] = sc;
            denom = fma(shared_d[s], sc, denom);
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        ulong out_base = ulong(qi) * q_dim + ulong(h) * ulong(hd);
        for (uint j = lane; j < hd; j += 32u) {
            float v_sum = 0.0f;
            for (uint s = 0u; s < INK2_ATTN_SIMDGROUPS; ++s) {
                v_sum = fma(shared_v[s * INK2_ATTN_MAX_HD + j], scales[s], v_sum);
            }
            float val = v_sum * inv_denom;
            if ((p.flags & INK2_ATTN_FLAG_GATE) != 0u) {
                val *= ink2_sigmoid_f32(attn_gate[out_base + ulong(j)]);
            }
            out[out_base + ulong(j)] = val;
        }
    }
}

kernel void attn_relpos_paged_fp32_kv(device const float* q [[buffer(0)]],
                                      device const uchar* pool [[buffer(1)]],
                                      device const uint* page_table [[buffer(2)]],
                                      device const float* r_queries [[buffer(3)]],
                                      device const float* rel_proj [[buffer(4)]],
                                      device const float* q_scale [[buffer(5)]],
                                      device const float* r_scale [[buffer(6)]],
                                      device const float* sinks [[buffer(7)]],
                                      device const float* attn_gate [[buffer(8)]],
                                      device float* out [[buffer(9)]],
                                      device const float* k_batch [[buffer(10)]],
                                      device const float* v_batch [[buffer(11)]],
                                      constant RelPosPagedFmtAttnParams& pp [[buffer(12)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_q[INK2_ATTN_MAX_HD];
    threadgroup float shared_r[INK2_ATTN_MAX_DREL];
    threadgroup float shared_m[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_d[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_v[INK2_ATTN_SIMDGROUPS * INK2_ATTN_MAX_HD];
    relpos_paged_kv_general_impl<RELPOS_KV_FMT_FP32>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
        sinks, attn_gate, out, k_batch, v_batch, pp, group, tid,
        shared_q, shared_r, shared_m, shared_d, shared_v
    );
}

kernel void attn_relpos_paged_int8_kv(device const float* q [[buffer(0)]],
                                      device const uchar* pool [[buffer(1)]],
                                      device const uint* page_table [[buffer(2)]],
                                      device const float* r_queries [[buffer(3)]],
                                      device const float* rel_proj [[buffer(4)]],
                                      device const float* q_scale [[buffer(5)]],
                                      device const float* r_scale [[buffer(6)]],
                                      device const float* sinks [[buffer(7)]],
                                      device const float* attn_gate [[buffer(8)]],
                                      device float* out [[buffer(9)]],
                                      device const float* k_batch [[buffer(10)]],
                                      device const float* v_batch [[buffer(11)]],
                                      constant RelPosPagedFmtAttnParams& pp [[buffer(12)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared_q[INK2_ATTN_MAX_HD];
    threadgroup float shared_r[INK2_ATTN_MAX_DREL];
    threadgroup float shared_m[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_d[INK2_ATTN_SIMDGROUPS];
    threadgroup float shared_v[INK2_ATTN_SIMDGROUPS * INK2_ATTN_MAX_HD];
    relpos_paged_kv_general_impl<RELPOS_KV_FMT_INT8>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
        sinks, attn_gate, out, k_batch, v_batch, pp, group, tid,
        shared_q, shared_r, shared_m, shared_d, shared_v
    );
}

template <uint FMT, uint GQA>
INK2_INLINE void relpos_gqa_split_consume_fmt_span(device const uchar* pool,
                                                   ulong slot_base,
                                                   uint k_offset,
                                                   uint k_scale_offset,
                                                   uint v_offset,
                                                   uint v_scale_offset,
                                                   uint in_page0,
                                                   uint num_kv_heads,
                                                   uint kvh,
                                                   uint lane,
                                                   uint j_base,
                                                   uint span_len,
                                                   bool has_rel,
                                                   thread const float4* qv,
                                                   thread const float* rb,
                                                   thread float4* vacc,
                                                   thread float* m,
                                                   thread float* d) {
    const ulong kv_dim = ulong(num_kv_heads) * 128ul;
    const ulong elem_off0 = ulong(in_page0) * kv_dim + ulong(kvh) * 128ul;
    const ulong stride4 = kv_dim >> 2u;

    if constexpr (FMT == RELPOS_KV_FMT_BF16) {
        (void)k_scale_offset;
        (void)v_scale_offset;
        device const ushort4* kh4 =
            reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(k_offset) + elem_off0 * 2ul) + lane;
        device const ushort4* vh4 =
            reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(v_offset) + elem_off0 * 2ul) + lane;
        ink2_gqa_split_consume_paged_span<GQA>(
            kh4, vh4, stride4, j_base, span_len, has_rel, qv, rb, vacc, m, d
        );
    } else if constexpr (FMT == RELPOS_KV_FMT_INT8) {
        device const char4* kh4 =
            reinterpret_cast<device const char4*>(pool + slot_base + ulong(k_offset) + elem_off0) + lane;
        device const char4* vh4 =
            reinterpret_cast<device const char4*>(pool + slot_base + ulong(v_offset) + elem_off0) + lane;
        device const float* ksc_ptr =
            reinterpret_cast<device const float*>(pool + slot_base + ulong(k_scale_offset))
            + ulong(in_page0 * num_kv_heads + kvh);
        device const float* vsc_ptr =
            reinterpret_cast<device const float*>(pool + slot_base + ulong(v_scale_offset))
            + ulong(in_page0 * num_kv_heads + kvh);
        const ulong sc_stride = ulong(num_kv_heads);
        const float ks_lane = (lane < span_len) ? ksc_ptr[ulong(lane) * sc_stride] : 0.0f;
        const float vs_lane = (lane < span_len) ? vsc_ptr[ulong(lane) * sc_stride] : 0.0f;
        uint j = 0u;
        for (; j + 3u < span_len; j += 4u) {
            const float ks0 = simd_shuffle(ks_lane, j + 0u);
            const float ks1 = simd_shuffle(ks_lane, j + 1u);
            const float ks2 = simd_shuffle(ks_lane, j + 2u);
            const float ks3 = simd_shuffle(ks_lane, j + 3u);
            const float vs0 = simd_shuffle(vs_lane, j + 0u);
            const float vs1 = simd_shuffle(vs_lane, j + 1u);
            const float vs2 = simd_shuffle(vs_lane, j + 2u);
            const float vs3 = simd_shuffle(vs_lane, j + 3u);

            const float4 kv0 = float4(kh4[0]);
            const float4 kv1 = float4(kh4[stride4]);
            const float4 kv2 = float4(kh4[stride4 * 2ul]);
            const float4 kv3 = float4(kh4[stride4 * 3ul]);
            kh4 += stride4 * 4ul;

            const uint rj = j_base + j;
            float s0[GQA], s1[GQA], s2[GQA], s3[GQA];
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                s0[g] = fma(simd_sum(dot(qv[g], kv0)), ks0, has_rel ? simd_shuffle(rb[g], rj + 0u) : 0.0f);
                s1[g] = fma(simd_sum(dot(qv[g], kv1)), ks1, has_rel ? simd_shuffle(rb[g], rj + 1u) : 0.0f);
                s2[g] = fma(simd_sum(dot(qv[g], kv2)), ks2, has_rel ? simd_shuffle(rb[g], rj + 2u) : 0.0f);
                s3[g] = fma(simd_sum(dot(qv[g], kv3)), ks3, has_rel ? simd_shuffle(rb[g], rj + 3u) : 0.0f);
            }

            const float4 vv0 = float4(vh4[0]) * vs0;
            const float4 vv1 = float4(vh4[stride4]) * vs1;
            const float4 vv2 = float4(vh4[stride4 * 2ul]) * vs2;
            const float4 vv3 = float4(vh4[stride4 * 3ul]) * vs3;
            vh4 += stride4 * 4ul;

            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                float m4 = max(max(s0[g], s1[g]), max(s2[g], s3[g]));
                float new_m = max(m[g], m4);
                if (new_m > -INFINITY) {
                    if (new_m > m[g]) {
                        float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - new_m);
                        m[g] = new_m;
                        d[g] *= factor;
                        vacc[g] *= factor;
                    }
                    float w0 = exp2(s0[g] - m[g]);
                    float w1 = exp2(s1[g] - m[g]);
                    float w2 = exp2(s2[g] - m[g]);
                    float w3 = exp2(s3[g] - m[g]);
                    d[g] += (w0 + w1) + (w2 + w3);
                    vacc[g] = fma(float4(w0), vv0, vacc[g]);
                    vacc[g] = fma(float4(w1), vv1, vacc[g]);
                    vacc[g] = fma(float4(w2), vv2, vacc[g]);
                    vacc[g] = fma(float4(w3), vv3, vacc[g]);
                }
            }
        }
        for (; j < span_len; ++j) {
            const float ks = simd_shuffle(ks_lane, j);
            const float vs = simd_shuffle(vs_lane, j);
            const float4 kv = float4(*kh4);
            const float4 vv = float4(*vh4);
            kh4 += stride4;
            vh4 += stride4;
            const uint rj = j_base + j;
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                float score = fma(simd_sum(dot(qv[g], kv)), ks, has_rel ? simd_shuffle(rb[g], rj) : 0.0f);
                if (score > m[g]) {
                    float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                    m[g] = score;
                    d[g] = fma(d[g], factor, 1.0f);
                    vacc[g] = fma(vacc[g], float4(factor), vv * vs);
                } else if (score > -INFINITY) {
                    float w = exp2(score - m[g]);
                    d[g] += w;
                    vacc[g] = fma(float4(w * vs), vv, vacc[g]);
                }
            }
        }
    } else {
        (void)k_scale_offset;
        (void)v_scale_offset;
        device const float4* kh4 =
            reinterpret_cast<device const float4*>(pool + slot_base + ulong(k_offset) + elem_off0 * 4ul) + lane;
        device const float4* vh4 =
            reinterpret_cast<device const float4*>(pool + slot_base + ulong(v_offset) + elem_off0 * 4ul) + lane;
        for (uint j = 0u; j < span_len; ++j) {
            float4 kv = *kh4;
            float4 vv = *vh4;
            kh4 += stride4;
            vh4 += stride4;
            const uint rj = j_base + j;
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                float score = simd_sum(dot(qv[g], kv))
                    + (has_rel ? simd_shuffle(rb[g], rj) : 0.0f);
                if (score > m[g]) {
                    float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                    m[g] = score;
                    d[g] = fma(d[g], factor, 1.0f);
                    vacc[g] = fma(vacc[g], float4(factor), vv);
                } else if (score > -INFINITY) {
                    float w = exp2(score - m[g]);
                    d[g] += w;
                    vacc[g] = fma(float4(w), vv, vacc[g]);
                }
            }
        }
    }
}

template <uint FMT, uint GQA, bool TREE_MODE>
INK2_INLINE void relpos_gqa_split_paged_fmt_body(device const float* q,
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
                                                 device const uint2* lane_tree_meta,
                                                 RelPosPagedFmtAttnParams pp,
                                                 uint kvh,
                                                 uint split,
                                                 uint qi,
                                                 uint lane,
                                                 threadgroup float* shared_r) {
    const RelPosAttnParams p = pp.base;
    const uint splits = p.pad0;
    const uint chunk_keys = p.pad1;
    const uint h0 = kvh * GQA;

    const uint d_q = TREE_MODE ? lane_tree_meta[qi].x : qi;
    const uint anc_mask = TREE_MODE ? lane_tree_meta[qi].y : 0xFFFFFFFFu;
    const uint q_pos = p.start_pos + d_q;
    const uint q_end_logical = q_pos + 1u;
    const uint k_start = (p.window_size > 0u && q_end_logical > p.window_size)
        ? (q_end_logical - p.window_size)
        : 0u;
    // Physical slot range to scan: `[min(k_start, p.start_pos) .. p.start_pos + qi + 1)`.
    const uint scan_start = TREE_MODE ? min(k_start, p.start_pos) : k_start;
    const uint scan_end = p.start_pos + qi + 1u;
    const uint visible = (scan_end > scan_start) ? (scan_end - scan_start) : 0u;
    const uint slice_lo = split * chunk_keys;
    const uint slice_hi = min(visible, slice_lo + chunk_keys);

    if (slice_lo >= slice_hi) {
        if (splits > 1u && lane == 0u) {
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {
                ulong slot_idx = (ulong(qi) * ulong(p.num_q_heads) + ulong(h0 + g)) * ulong(splits) + ulong(split);
                partial_ml[slot_idx * 2ul + 0ul] = -INFINITY;
                partial_ml[slot_idx * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

    const ulong q_dim = ulong(p.num_q_heads) * 128ul;
    const ulong kv_dim = ulong(p.num_kv_heads) * 128ul;
    const uint d_rel = p.d_rel;
    const bool has_rel = ((p.flags & INK2_ATTN_FLAG_REL_POS) != 0u) && (d_rel > 0u);
    const bool has_q_scale = (p.flags & INK2_ATTN_FLAG_Q_SCALE) != 0u;
    const bool has_q_clip = (p.flags & INK2_ATTN_FLAG_Q_CLIP) != 0u;
    const bool has_r_scale = (p.flags & INK2_ATTN_FLAG_REL_SCALE) != 0u;
    const bool has_r_clip = (p.flags & INK2_ATTN_FLAG_REL_CLIP) != 0u;

    float tau = 1.0f;
    if ((p.flags & INK2_ATTN_FLAG_LOG_SCALE) != 0u) {
        float ratio = float(q_pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    float4 qv[GQA];
    float4 vacc[GQA];
    float m[GQA];
    float d[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        uint h = h0 + g;
        ulong q_base = ulong(qi) * q_dim + ulong(h) * 128ul;
        float4 val = reinterpret_cast<device const float4*>(q + q_base)[lane];
        if (has_q_scale) {
            val *= reinterpret_cast<device const float4*>(q_scale + ulong(h) * 128ul)[lane];
        }
        float q_fac = tau * (INK2_INV_SQRT_128 * INK2_LOG2E);
        if (has_q_clip) {
            float q_norm_sq = simd_sum(dot(val, val));
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_norm_sq) + 1.0e-6f));
        }
        qv[g] = val * q_fac;
        vacc[g] = float4(0.0f);
        if (splits == 1u && (p.flags & INK2_ATTN_FLAG_SINKS) != 0u) {
            m[g] = sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2_LOG2E;
            d[g] = 1.0f;
        } else {
            m[g] = -INFINITY;
            d[g] = 0.0f;
        }
    }

    if (has_rel) {
        ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            uint h = h0 + g;
            ulong r_base = ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            ulong rsc_base = ulong(h) * ulong(d_rel);
            float r_sq = 0.0f;
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                float rv = r_queries[r_base + ulong(rc)];
                if (has_r_scale) {
                    rv *= r_scale[rsc_base + ulong(rc)];
                }
                shared_r[g * INK2_ATTN_MAX_DREL + rc] = rv;
                r_sq = fma(rv, rv, r_sq);
            }
            float r_fac = tau * INK2_LOG2E;
            if (has_r_clip) {
                float r_norm_sq = simd_sum(r_sq);
                r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_norm_sq) + 1.0e-6f));
            }
            for (uint rc = lane; rc < d_rel; rc += 32u) {
                shared_r[g * INK2_ATTN_MAX_DREL + rc] *= r_fac;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;

    for (uint blk = slice_lo; blk < slice_hi; blk += 32u) {
        const uint count = min(32u, slice_hi - blk);
        const uint kp0 = scan_start + blk;
        const bool pure_hist = !TREE_MODE || (kp0 + count <= p.start_pos && kp0 >= k_start);

        float rb[GQA];
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            rb[g] = 0.0f;
        }

        if (pure_hist) {
            if (has_rel && lane < count) {
                uint dist_t = q_pos - (kp0 + lane);
                if (dist_t < p.rel_extent) {
                    ulong rel_col = ulong(dist_t);
                    for (uint rc = 0u; rc < d_rel; ++rc) {
                        float rp = rel_proj[ulong(rc) * rel_stride + rel_col];
                        #pragma unroll
                        for (uint g = 0u; g < GQA; ++g) {
                            rb[g] = fma(shared_r[g * INK2_ATTN_MAX_DREL + rc], rp, rb[g]);
                        }
                    }
                }
            }
            uint consumed = 0u;
            while (consumed < count) {
                const uint kp = kp0 + consumed;
                const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
                const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
                const uint span_len = min(count - consumed, page_size - in_page);
                if (page_idx < pp.max_pages) {
                    const uint slot_id = page_table[page_idx];
                    const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
                    relpos_gqa_split_consume_fmt_span<FMT, GQA>(
                        pool, slot_base, pp.k_offset, pp.k_scale_offset, pp.v_offset, pp.v_scale_offset,
                        in_page, p.num_kv_heads, kvh, lane, consumed, span_len, has_rel,
                        qv, rb, vacc, m, d
                    );
                }
                consumed += span_len;
            }
        } else {
            // Causal-tree tail block intersecting `p.start_pos` (at most 1-2 blocks per query).
            uint lane_valid = 0u;
            if (lane < count) {
                const uint kp_t = kp0 + lane;
                uint k_pos_t = kp_t;
                bool ok = true;
                if (kp_t >= p.start_pos) {
                    uint b_t = kp_t - p.start_pos;
                    ok = ((anc_mask & (1u << b_t)) != 0u);
                    k_pos_t = p.start_pos + lane_tree_meta[b_t].x;
                }
                if (ok && k_pos_t >= k_start && k_pos_t <= q_pos) {
                    lane_valid = 1u;
                    if (has_rel) {
                        uint dist_t = q_pos - k_pos_t;
                        if (dist_t < p.rel_extent) {
                            ulong rel_col = ulong(dist_t);
                            for (uint rc = 0u; rc < d_rel; ++rc) {
                                float rp = rel_proj[ulong(rc) * rel_stride + rel_col];
                                #pragma unroll
                                for (uint g = 0u; g < GQA; ++g) {
                                    rb[g] = fma(shared_r[g * INK2_ATTN_MAX_DREL + rc], rp, rb[g]);
                                }
                            }
                        }
                    }
                }
            }
            for (uint j = 0u; j < count; ++j) {
                if (simd_shuffle(lane_valid, j) == 0u) {
                    continue;
                }
                const uint kp = kp0 + j;
                const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
                const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
                if (page_idx >= pp.max_pages) {
                    continue;
                }
                const uint slot_id = page_table[page_idx];
                const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
                const ulong elem_off = ulong(in_page) * kv_dim + ulong(kvh) * 128ul;
                float4 kv;
                float4 vv;
                if constexpr (FMT == RELPOS_KV_FMT_BF16) {
                    kv = ink2_bf16x4_to_f32x4(
                        (reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.k_offset) + elem_off * 2ul))[lane]
                    );
                    vv = ink2_bf16x4_to_f32x4(
                        (reinterpret_cast<device const ushort4*>(pool + slot_base + ulong(pp.v_offset) + elem_off * 2ul))[lane]
                    );
                } else if constexpr (FMT == RELPOS_KV_FMT_INT8) {
                    ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                    float ks = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
                    float vs = *reinterpret_cast<device const float*>(pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
                    kv = float4((reinterpret_cast<device const char4*>(pool + slot_base + ulong(pp.k_offset) + elem_off))[lane]) * ks;
                    vv = float4((reinterpret_cast<device const char4*>(pool + slot_base + ulong(pp.v_offset) + elem_off))[lane]) * vs;
                } else {
                    kv = (reinterpret_cast<device const float4*>(pool + slot_base + ulong(pp.k_offset) + elem_off * 4ul))[lane];
                    vv = (reinterpret_cast<device const float4*>(pool + slot_base + ulong(pp.v_offset) + elem_off * 4ul))[lane];
                }
                #pragma unroll
                for (uint g = 0u; g < GQA; ++g) {
                    float score = simd_sum(dot(qv[g], kv))
                        + (has_rel ? simd_shuffle(rb[g], j) : 0.0f);
                    if (score > m[g]) {
                        float factor = (m[g] == -INFINITY) ? 0.0f : exp2(m[g] - score);
                        m[g] = score;
                        d[g] = fma(d[g], factor, 1.0f);
                        vacc[g] = fma(vacc[g], float4(factor), vv);
                    } else if (score > -INFINITY) {
                        float w = exp2(score - m[g]);
                        d[g] += w;
                        vacc[g] = fma(float4(w), vv, vacc[g]);
                    }
                }
            }
        }
    }

    if (splits == 1u) {
        const bool has_gate = (p.flags & INK2_ATTN_FLAG_GATE) != 0u;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float inv_d = (d[g] > 0.0f) ? (1.0f / d[g]) : 0.0f;
            float4 val = vacc[g] * inv_d;
            ulong out_base = ulong(qi) * q_dim + ulong(h0 + g) * 128ul;
            if (has_gate) {
                float4 g4 = reinterpret_cast<device const float4*>(attn_gate + out_base)[lane];
                val *= float4(
                    ink2_sigmoid_f32(g4.x),
                    ink2_sigmoid_f32(g4.y),
                    ink2_sigmoid_f32(g4.z),
                    ink2_sigmoid_f32(g4.w)
                );
            }
            reinterpret_cast<device float4*>(out + out_base)[lane] = val;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            ulong slot_idx = (ulong(qi) * ulong(p.num_q_heads) + ulong(h0 + g)) * ulong(splits) + ulong(split);
            reinterpret_cast<device float4*>(partial_v + slot_idx * 128ul)[lane] = vacc[g];
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m[g];
                partial_ml[slot_idx * 2ul + 1ul] = d[g];
            }
        }
    }
}

kernel void attn_relpos_paged_int8_kv_gqa_split(device const float* q [[buffer(0)]],
                                                device const uchar* pool [[buffer(1)]],
                                                device const uint* page_table [[buffer(2)]],
                                                device const float* r_queries [[buffer(3)]],
                                                device const float* rel_proj [[buffer(4)]],
                                                device const float* q_scale [[buffer(5)]],
                                                device const float* r_scale [[buffer(6)]],
                                                device const float* sinks [[buffer(7)]],
                                                device const float* attn_gate [[buffer(8)]],
                                                device float* partial_v [[buffer(9)]],
                                                device float* partial_ml [[buffer(10)]],
                                                device float* out [[buffer(11)]],
                                                constant RelPosPagedFmtAttnParams& pp [[buffer(12)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    const RelPosAttnParams p = pp.base;
    const uint splits = p.pad0;
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    const uint qi = group.y;
    if (kvh >= p.num_kv_heads || qi >= p.num_queries || p.head_dim != 128u) {
        return;
    }
    threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 3u) {
        relpos_gqa_split_paged_fmt_body<RELPOS_KV_FMT_INT8, 3u, false>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, nullptr, pp, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 4u) {
        relpos_gqa_split_paged_fmt_body<RELPOS_KV_FMT_INT8, 4u, false>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, nullptr, pp, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 2u) {
        relpos_gqa_split_paged_fmt_body<RELPOS_KV_FMT_INT8, 2u, false>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, nullptr, pp, kvh, split, qi, lane, shared_r
        );
    } else if (n_rep == 1u) {
        relpos_gqa_split_paged_fmt_body<RELPOS_KV_FMT_INT8, 1u, false>(
            q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
            sinks, attn_gate, partial_v, partial_ml, out, nullptr, pp, kvh, split, qi, lane, shared_r
        );
    }
}

template <uint FMT, bool HAS_TREE_ARG>
INK2_INLINE void relpos_paged_gqa_split_b8_fmt_entry(device const float* q,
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
                                                     constant RelPosPagedFmtAttnBatchedParams& bp,
                                                     constant uint4* lane_meta,
                                                     constant uint* lane_max_pages,
                                                     uint2 group,
                                                     uint lane,
                                                     threadgroup float* shared_r) {
    RelPosPagedFmtAttnParams pp = bp.paged;
    const uint splits = pp.base.pad0;
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    const uint lane_idx = group.y / bp.max_lane_rows;
    const uint local_qi = group.y % bp.max_lane_rows;
    if (kvh >= pp.base.num_kv_heads || lane_idx >= bp.num_lanes || pp.base.head_dim != 128u) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint lane_rows = meta.y;
    if (local_qi >= lane_rows) {
        return;
    }
    pp.base.num_queries = lane_rows;
    pp.base.start_pos = meta.z;
    pp.base.window_size = meta.w;
    pp.max_pages = lane_max_pages[lane_idx];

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
    device float* out_l = out + ulong(row_off) * q_dim;
    device const uint2* ltree = (HAS_TREE_ARG && bp.has_tree != 0u)
        ? (tree_meta + ulong(lane_idx) * 32ul)
        : nullptr;

    const uint n_rep = pp.base.num_q_heads / pp.base.num_kv_heads;
    const bool use_tree = HAS_TREE_ARG && (bp.has_tree != 0u);
    if (use_tree) {
        if (n_rep == 3u) {
            relpos_gqa_split_paged_fmt_body<FMT, 3u, true>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, ltree, pp, kvh, split, local_qi, lane, shared_r
            );
        } else if (n_rep == 4u) {
            relpos_gqa_split_paged_fmt_body<FMT, 4u, true>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, ltree, pp, kvh, split, local_qi, lane, shared_r
            );
        } else if (n_rep == 2u) {
            relpos_gqa_split_paged_fmt_body<FMT, 2u, true>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, ltree, pp, kvh, split, local_qi, lane, shared_r
            );
        } else if (n_rep == 1u) {
            relpos_gqa_split_paged_fmt_body<FMT, 1u, true>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, ltree, pp, kvh, split, local_qi, lane, shared_r
            );
        }
    } else {
        if (n_rep == 3u) {
            relpos_gqa_split_paged_fmt_body<FMT, 3u, false>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, nullptr, pp, kvh, split, local_qi, lane, shared_r
            );
        } else if (n_rep == 4u) {
            relpos_gqa_split_paged_fmt_body<FMT, 4u, false>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, nullptr, pp, kvh, split, local_qi, lane, shared_r
            );
        } else if (n_rep == 2u) {
            relpos_gqa_split_paged_fmt_body<FMT, 2u, false>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, nullptr, pp, kvh, split, local_qi, lane, shared_r
            );
        } else if (n_rep == 1u) {
            relpos_gqa_split_paged_fmt_body<FMT, 1u, false>(
                q_l, pool, pt, rq_l, rel_proj, q_scale, r_scale,
                sk_l, gt_l, pv_l, pml_l, out_l, nullptr, pp, kvh, split, local_qi, lane, shared_r
            );
        }
    }
}

kernel void attn_relpos_paged_int8_kv_gqa_split_b8(device const float* q [[buffer(0)]],
                                                   device const uchar* pool [[buffer(1)]],
                                                   device const float* r_queries [[buffer(2)]],
                                                   device const float* rel_proj [[buffer(3)]],
                                                   device const float* q_scale [[buffer(4)]],
                                                   device const float* r_scale [[buffer(5)]],
                                                   device const float* sinks [[buffer(6)]],
                                                   device const float* attn_gate [[buffer(7)]],
                                                   device float* partial_v [[buffer(8)]],
                                                   device float* partial_ml [[buffer(9)]],
                                                   device float* out [[buffer(10)]],
                                                   device const uint* page_table0 [[buffer(11)]],
                                                   device const uint* page_table1 [[buffer(12)]],
                                                   device const uint* page_table2 [[buffer(13)]],
                                                   device const uint* page_table3 [[buffer(14)]],
                                                   device const uint* page_table4 [[buffer(15)]],
                                                   device const uint* page_table5 [[buffer(16)]],
                                                   device const uint* page_table6 [[buffer(17)]],
                                                   device const uint* page_table7 [[buffer(18)]],
                                                   constant RelPosPagedFmtAttnBatchedParams& bp [[buffer(19)]],
                                                   constant uint4* lane_meta [[buffer(20)]],
                                                   constant uint* lane_max_pages [[buffer(21)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];
    relpos_paged_gqa_split_b8_fmt_entry<RELPOS_KV_FMT_INT8, false>(
        q, pool, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,
        partial_v, partial_ml, out,
        page_table0, page_table1, page_table2, page_table3,
        page_table4, page_table5, page_table6, page_table7,
        nullptr, bp, lane_meta, lane_max_pages, group, lane, shared_r
    );
}

#define DEFINE_RELPOS_PAGED_TREE_GQA_SPLIT_B8(SUFFIX, FMT_ENUM)                             \
    kernel void attn_relpos_paged_tree_##SUFFIX##_kv_gqa_split_b8(                          \
        device const float* q [[buffer(0)]],                                                \
        device const uchar* pool [[buffer(1)]],                                             \
        device const float* r_queries [[buffer(2)]],                                        \
        device const float* rel_proj [[buffer(3)]],                                         \
        device const float* q_scale [[buffer(4)]],                                          \
        device const float* r_scale [[buffer(5)]],                                          \
        device const float* sinks [[buffer(6)]],                                            \
        device const float* attn_gate [[buffer(7)]],                                        \
        device float* partial_v [[buffer(8)]],                                              \
        device float* partial_ml [[buffer(9)]],                                             \
        device float* out [[buffer(10)]],                                                   \
        device const uint* page_table0 [[buffer(11)]],                                      \
        device const uint* page_table1 [[buffer(12)]],                                      \
        device const uint* page_table2 [[buffer(13)]],                                      \
        device const uint* page_table3 [[buffer(14)]],                                      \
        device const uint* page_table4 [[buffer(15)]],                                      \
        device const uint* page_table5 [[buffer(16)]],                                      \
        device const uint* page_table6 [[buffer(17)]],                                      \
        device const uint* page_table7 [[buffer(18)]],                                      \
        device const uint2* tree_meta [[buffer(19)]],                                       \
        constant RelPosPagedFmtAttnBatchedParams& bp [[buffer(20)]],                        \
        constant uint4* lane_meta [[buffer(21)]],                                           \
        constant uint* lane_max_pages [[buffer(22)]],                                       \
        uint2 group [[threadgroup_position_in_grid]],                                       \
        uint lane [[thread_index_in_simdgroup]]                                             \
    ) {                                                                                     \
        threadgroup float shared_r[4u * INK2_ATTN_MAX_DREL];                                \
        relpos_paged_gqa_split_b8_fmt_entry<FMT_ENUM, true>(                                \
            q, pool, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,               \
            partial_v, partial_ml, out,                                                     \
            page_table0, page_table1, page_table2, page_table3,                             \
            page_table4, page_table5, page_table6, page_table7,                             \
            tree_meta, bp, lane_meta, lane_max_pages, group, lane, shared_r                 \
        );                                                                                  \
    }

DEFINE_RELPOS_PAGED_TREE_GQA_SPLIT_B8(bf16, RELPOS_KV_FMT_BF16)
DEFINE_RELPOS_PAGED_TREE_GQA_SPLIT_B8(int8, RELPOS_KV_FMT_INT8)
DEFINE_RELPOS_PAGED_TREE_GQA_SPLIT_B8(fp32, RELPOS_KV_FMT_FP32)
